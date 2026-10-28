"""
train_disease_model.py
Plant-disease CNN (ResNet-18 transfer learning) for PlantVillage-style data.

Expected layout (your drive):
    I:\\data\\raw\\color\\<class>\\*.jpg
    I:\\data\\raw\\grayscale\\<class>\\*.jpg
    I:\\data\\raw\\segmented\\<class>\\*.jpg
(point --data at I:\\data\\raw, or at a folder above it)

WHAT IS DIFFERENT FROM THE OLD SCRIPT
  1. NO LEAKAGE. color / grayscale / segmented are the SAME photos. The
     split is made per photo (all 3 views of a photo go to the same split),
     so test accuracy is not inflated by seeing the same leaf in training.
  2. Train / validation / TEST split. The test split is touched once, at
     the end, and is what the report quotes.
  3. Background-robust. PlantVillage photos have plain lab backgrounds, so a
     model can "cheat" on the background. During training the leaf is cut
     out (using the segmented view) and pasted on random backgrounds, plus
     strong colour/blur/crop augmentation. This is what helps on real field
     photos.
  4. Optional --extra folder: your OWN labelled photos (class sub-folders,
     e.g. GreenGram___healthy). PlantVillage has no green gram, so any
     green gram prediction from the base classes is a guess.
  5. Everything is written to txt reports.

OUTPUTS
  ml_models/disease_model.pth, disease_model_best.pth   (same format as before)
  ml_models/disease_classes.txt, disease_model_accuracy.txt
  reports/disease_training_log.txt      live per-epoch log
  reports/latest_disease_report.txt     final test report (+ timestamped copy)
  reports/disease_model_history.txt     one block per run

Examples:
  python train_disease_model.py --data "I:\\data\\raw" --epochs 12 --batch 64
  python train_disease_model.py --data "I:\\data\\raw" --extra "dataset\\my_leaf_photos"
  python train_disease_model.py --data "I:\\data\\raw" --views color,segmented --samples-per-epoch 20000
"""

import argparse
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "ml_models"
REPORT_DIR = BASE_DIR / "reports"
LOG_PATH = REPORT_DIR / "disease_training_log.txt"

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIEW_ORDER = ["color", "grayscale", "segmented"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def log(msg=""):
    print(msg, flush=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ── dataset discovery ────────────────────────────────────────────────────────

def norm_key(path):
    """Same photo -> same key in color / grayscale / segmented."""
    stem = path.stem.lower().strip()
    for suffix in ("_final_masked", "_masked", "-masked"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem.strip()


def find_root(data):
    data = Path(data)
    for cand in (data, data / "raw"):
        if any((cand / v).is_dir() for v in VIEW_ORDER):
            return cand
    for hit in data.rglob("color"):
        if hit.is_dir():
            return hit.parent
    raise SystemExit(
        f"Could not find a 'color' / 'grayscale' / 'segmented' folder under {data}")


def scan_planvillage(root, views):
    """index[class][key][view] = path"""
    index = {}
    present = []
    for view in views:
        vdir = root / view
        if not vdir.is_dir():
            log(f"  (view '{view}' not found, skipped)")
            continue
        present.append(view)
        for cdir in sorted(p for p in vdir.iterdir() if p.is_dir()):
            for f in cdir.iterdir():
                if f.suffix.lower() in IMG_EXT:
                    index.setdefault(cdir.name, {}).setdefault(
                        norm_key(f), {})[view] = f
    return index, present


def scan_extra(extra, index):
    n = 0
    for cdir in sorted(p for p in Path(extra).iterdir() if p.is_dir()):
        for f in cdir.iterdir():
            if f.suffix.lower() in IMG_EXT:
                index.setdefault(cdir.name, {}).setdefault(
                    "extra_" + norm_key(f), {})["extra"] = f
                n += 1
    return n


def split_by_photo(index, classes, seed, val_frac=0.15, test_frac=0.15,
                   max_keys=None):
    """Split PHOTOS (keys), never individual views."""
    rng = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    for ci, cls in enumerate(classes):
        keys = sorted(index.get(cls, {}))
        rng.shuffle(keys)
        if max_keys:
            keys = keys[:max_keys]
        n = len(keys)
        n_test = max(1, int(n * test_frac)) if n >= 5 else 0
        n_val = max(1, int(n * val_frac)) if n >= 5 else 0
        parts = {"test": keys[:n_test],
                 "val": keys[n_test:n_test + n_val],
                 "train": keys[n_test + n_val:]}
        for split, ks in parts.items():
            for k in ks:
                views = index[cls][k]
                for view, path in views.items():
                    out[split].append({
                        "cls": ci, "key": k, "view": view, "path": path,
                        "seg": views.get("segmented") if view == "color" else None,
                    })
    return out


# ── augmentation: random backgrounds ─────────────────────────────────────────

def leaf_mask(img):
    arr = np.asarray(img)
    m = Image.fromarray(((arr.max(axis=2) > 6) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))  # fill pin-holes
    return m.filter(ImageFilter.GaussianBlur(0.8))


def random_background(size):
    w, h = size
    kind = random.choice(["solid", "gradient", "noise", "soil"])
    rng = np.random
    if kind == "solid":
        arr = np.ones((h, w, 3)) * rng.randint(0, 256, 3)
    elif kind == "gradient":
        c1, c2 = rng.randint(0, 256, 3), rng.randint(0, 256, 3)
        t = np.linspace(0, 1, w)[None, :, None]
        arr = np.broadcast_to(c1 * (1 - t) + c2 * t, (h, w, 3))
    elif kind == "noise":
        arr = rng.randint(30, 220, 3) + rng.normal(0, 35, (h, w, 3))
    else:  # soil / foliage-like blotches
        small = rng.rand(max(2, h // 16), max(2, w // 16))
        blot = np.asarray(Image.fromarray((small * 255).astype(np.uint8))
                          .resize((w, h), Image.BICUBIC)) / 255.0
        arr = rng.randint(50, 170, 3) * (0.5 + blot[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def swap_background(img, s):
    try:
        if s["view"] == "segmented":
            mask = leaf_mask(img)
        elif s["view"] == "color" and s["seg"] is not None:
            mask = leaf_mask(Image.open(s["seg"]).convert("RGB").resize(img.size))
        else:
            return img
        cover = np.asarray(mask).mean() / 255.0
        if cover < 0.05 or cover > 0.97:
            return img
        return Image.composite(img, random_background(img.size), mask)
    except Exception:
        return img


def make_transforms(img):
    train = transforms.Compose([
        transforms.RandomResizedCrop(img, scale=(0.45, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),
        transforms.RandomGrayscale(0.1),
        transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])
    # identical to the app's inference transform: Resize((224, 224))
    evalt = transforms.Compose([
        transforms.Resize((img, img)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evalt


class PlantDS(Dataset):
    def __init__(self, samples, tf, train=False, bg_prob=0.5):
        self.samples, self.tf, self.train, self.bg_prob = samples, tf, train, bg_prob

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = Image.open(s["path"]).convert("RGB")
        if self.train and random.random() < self.bg_prob:
            img = swap_background(img, s)
        return self.tf(img), s["cls"]


def worker_init(_):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


# ── model / evaluation ───────────────────────────────────────────────────────

def build_model(n_classes, pretrained=True):
    if pretrained:
        try:
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        except Exception as exc:
            log(f"  could not load ImageNet weights ({exc}); using random init")
            m = models.resnet18(weights=None)
    else:
        m = models.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(m.fc.in_features, n_classes))
    return m


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu()
        probs.append(p)
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def class_stats(y, pred, n):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(n), where=cm.sum(0) > 0)
    rec = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    return cm, prec, rec, f1, support


def balanced_acc(y, pred, n):
    _, _, rec, _, support = class_stats(y, pred, n)
    return 100.0 * float(rec[support > 0].mean())


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return 100.0 * total


# ── main ─────────────────────────────────────────────────────────────────────

def train(a):
    t0 = time.time()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    LOG_PATH.write_text("", encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log(f"DISEASE CNN TRAINING  {datetime.now().isoformat(timespec='seconds')}")
    log(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else
                               "  (CPU is very slow for this dataset; use a GPU or --samples-per-epoch 3000)"))

    root = find_root(a.data)
    views = [v.strip() for v in a.views.split(",") if v.strip()]
    log(f"Dataset root: {root}   views requested: {views}")
    index, present = scan_planvillage(root, views)
    n_extra = scan_extra(a.extra, index) if a.extra else 0
    if not index:
        raise SystemExit("No images found.")
    classes = sorted(index)
    log(f"Views used: {present}   Classes: {len(classes)}   Extra photos: {n_extra}")

    splits = split_by_photo(index, classes, a.seed, max_keys=a.max_keys_per_class)
    for sp in ("train", "val", "test"):
        keys = {(s["cls"], s["key"]) for s in splits[sp]}
        log(f"  {sp:<5}: {len(keys):>6} photos -> {len(splits[sp]):>6} images")
    # leakage guard: no photo may appear in two splits
    seen = {sp: {(s["cls"], s["key"]) for s in splits[sp]} for sp in splits}
    assert not (seen["train"] & seen["val"]) and not (seen["train"] & seen["test"]) \
        and not (seen["val"] & seen["test"]), "photo leaked across splits"
    log("  leakage check: no photo is shared between train / val / test")

    train_tf, eval_tf = make_transforms(a.img)
    train_s = splits["train"]
    counts = Counter(s["cls"] for s in train_s)
    weights = [1.0 / counts[s["cls"]] for s in train_s]
    n_per_epoch = min(a.samples_per_epoch, len(train_s)) if a.samples_per_epoch else len(train_s)
    sampler = WeightedRandomSampler(weights, num_samples=n_per_epoch, replacement=True)

    kw = dict(num_workers=a.workers, pin_memory=use_amp,
              worker_init_fn=worker_init, persistent_workers=a.workers > 0)
    train_loader = DataLoader(PlantDS(train_s, train_tf, True, a.bg_prob),
                              batch_size=a.batch, sampler=sampler, **kw)
    rng = random.Random(a.seed)
    val_s = splits["val"] if len(splits["val"]) <= a.val_cap else rng.sample(splits["val"], a.val_cap)
    val_loader = DataLoader(PlantDS(val_s, eval_tf), batch_size=a.batch * 2, **kw)

    model = build_model(len(classes), not a.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def make_opt(stage):
        if stage == "head":
            for p in model.parameters():
                p.requires_grad = False
            for p in model.fc.parameters():
                p.requires_grad = True
            return torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4), None
        for p in model.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        return opt, torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, a.epochs - a.warm_epochs))

    opt, sched = make_opt("head")
    best, bad, history = -1.0, 0, []
    log(f"\nTraining: {a.epochs} epochs x {n_per_epoch} images "
        f"(batch {a.batch}, img {a.img}, bg_prob {a.bg_prob})\n")

    for epoch in range(a.epochs):
        if epoch == a.warm_epochs:
            log("  -> unfreezing the whole network")
            opt, sched = make_opt("all")
        model.train()
        t_ep, run_loss, n_b = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item(); n_b += 1
        if sched:
            sched.step()

        probs, y_val = predict_all(model, val_loader, device)
        pred = probs.argmax(1)
        acc = 100.0 * float((pred == y_val).mean())
        bal = balanced_acc(y_val, pred, len(classes))
        history.append((epoch + 1, run_loss / max(1, n_b), acc, bal))
        log(f"Epoch {epoch + 1:>2}/{a.epochs}  loss {run_loss / max(1, n_b):.4f}  "
            f"val acc {acc:.2f}%  val balanced acc {bal:.2f}%  ({time.time() - t_ep:.0f}s)")

        if bal > best:
            best, bad = bal, 0
            torch.save(model.state_dict(), MODEL_DIR / "disease_model_best.pth")
        elif epoch >= a.warm_epochs:
            bad += 1
            if bad >= a.patience:
                log("Early stopping.")
                break

    # ── final TEST evaluation with the best checkpoint ───────────────────────
    model.load_state_dict(torch.load(MODEL_DIR / "disease_model_best.pth", map_location=device))
    torch.save(model.state_dict(), MODEL_DIR / "disease_model.pth")
    (MODEL_DIR / "disease_classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    test_s = splits["test"]
    test_loader = DataLoader(PlantDS(test_s, eval_tf), batch_size=a.batch * 2, **kw)
    probs, y = predict_all(model, test_loader, device)
    pred, conf = probs.argmax(1), probs.max(1)
    correct = (pred == y).astype(float)
    n_cls = len(classes)
    cm, prec, rec, f1, support = class_stats(y, pred, n_cls)
    views_arr = np.array([s["view"] for s in test_s])

    overall = 100.0 * correct.mean()
    bal = balanced_acc(y, pred, n_cls)
    macro_f1 = 100.0 * float(f1[support > 0].mean())
    view_acc = {v: 100.0 * correct[views_arr == v].mean() for v in sorted(set(views_arr))}
    headline = view_acc.get("color", overall)

    lines = [
        "PLANT DISEASE CNN - TEST REPORT",
        f"Date: {datetime.now().isoformat(timespec='seconds')}",
        f"Model: ResNet-18 transfer learning, input {a.img}x{a.img}, {n_cls} classes",
        f"Device: {device}   Training time: {(time.time() - t0) / 60:.1f} min",
        "",
        "DATA",
        f"  Root: {root}",
        f"  Views: {', '.join(present)}" + (f"   Extra photos: {n_extra}" if n_extra else ""),
        f"  Split by PHOTO (all views of a photo stay together): "
        f"train {len(seen['train'])} / val {len(seen['val'])} / test {len(seen['test'])} photos",
        f"  Test images evaluated: {len(test_s)}",
        f"  Background replacement during training: {int(a.bg_prob * 100)}% of samples",
        "",
        "TEST RESULTS (held out, used once)",
        f"  Accuracy                 : {overall:.2f}%",
        f"  Balanced accuracy        : {bal:.2f}%   (mean per-class recall)",
        f"  Macro F1                 : {macro_f1:.2f}%",
        f"  Calibration error (ECE)  : {ece(conf, correct):.2f}%   (lower = confidence can be trusted)",
        f"  Mean confidence          : {100 * conf.mean():.2f}%",
        "  Accuracy per image type  : "
        + ", ".join(f"{v} {x:.2f}%" for v, x in view_acc.items()),
        "",
        "CONFIDENCE THRESHOLD (what the app's low-confidence flag should be)",
        "  threshold  coverage  accuracy-above-threshold",
    ]
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        m = conf >= t
        lines.append(f"  {t:>8.2f}  {100 * m.mean():>7.1f}%  "
                     f"{(100 * correct[m].mean() if m.any() else float('nan')):>8.2f}%")

    lines += ["", "PER-CLASS (precision / recall / F1 / test images)"]
    for ci in np.argsort(f1):
        lines.append(f"  {classes[ci][:48]:<48} {100 * prec[ci]:6.1f} {100 * rec[ci]:6.1f} "
                     f"{100 * f1[ci]:6.1f} {int(support[ci]):>6}")

    off = [(cm[i, j], i, j) for i in range(n_cls) for j in range(n_cls) if i != j and cm[i, j]]
    lines += ["", "MOST COMMON MISTAKES (true -> predicted)"]
    for c, i, j in sorted(off, reverse=True)[:10]:
        lines.append(f"  {c:>5}  {classes[i]}  ->  {classes[j]}")

    lines += ["", "TRAINING CURVE (validation)", "  epoch   loss    val acc   val balanced"]
    for e, l, ac, ba in history:
        lines.append(f"  {e:>5}  {l:6.4f}  {ac:7.2f}%  {ba:8.2f}%")
    lines += [
        "",
        "HONEST NOTES",
        "  - PlantVillage = single leaves on plain lab backgrounds. These scores",
        "    describe that kind of image; field photos score lower.",
        "  - Photos of the same physical leaf can still look alike across splits,",
        "    so treat the test number as optimistic.",
        "  - Green gram is NOT a PlantVillage class. For it, add your own labelled",
        "    photos with --extra and retrain; otherwise predictions are guesses.",
    ]

    text = "\n".join(lines)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (REPORT_DIR / f"disease_report_{stamp}.txt").write_text(text, encoding="utf-8")
    (REPORT_DIR / "latest_disease_report.txt").write_text(text, encoding="utf-8")
    with (REPORT_DIR / "disease_model_history.txt").open("a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().isoformat(timespec='seconds')}] classes={n_cls} "
                f"test_acc={overall:.2f}% balanced={bal:.2f}% macroF1={macro_f1:.2f}% "
                f"epochs_run={len(history)}\n")
    (MODEL_DIR / "disease_model_accuracy.txt").write_text(str(round(headline, 2)))

    log("\n" + text)
    log(f"\nSaved: {MODEL_DIR / 'disease_model.pth'}")
    log(f"Report: {REPORT_DIR / 'latest_disease_report.txt'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help=r'e.g. "I:\data\raw"')
    ap.add_argument("--views", default="color,grayscale,segmented")
    ap.add_argument("--extra", default=None, help="folder of your own labelled photos (class sub-folders)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warm-epochs", type=int, default=2, help="epochs training only the final layer")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--samples-per-epoch", type=int, default=40000,
                    help="images drawn per epoch (class-balanced); 0 = all training images")
    ap.add_argument("--val-cap", type=int, default=8000)
    ap.add_argument("--bg-prob", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-keys-per-class", type=int, default=None, help="quick smoke test")
    ap.add_argument("--no-pretrained", action="store_true")
    train(ap.parse_args())