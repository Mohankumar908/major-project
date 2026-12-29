
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix, classification_report

# Reuse the exact split logic from your training script
from train_disease_model import build_splits, stratified_indices

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

DATA_DIR = Path("dataset")
MODEL_DIR = Path("ml_models")

CHECKPOINT = MODEL_DIR / "disease_model_best.pth"
CLASS_FILE = MODEL_DIR / "disease_classes.txt"

OUTPUT_FILE = MODEL_DIR / "disease_confusion_matrix.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Evaluation device:", device)

# ------------------------------------------------
# 2. VALIDATION TRANSFORMS
# Must match train_disease_model.py
# ------------------------------------------------

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ------------------------------------------------
# 3. LOAD VALIDATION DATASET
# ------------------------------------------------

mode, train_src, val_src = build_splits(DATA_DIR)

if mode == "prebuilt":

    val_dataset = datasets.ImageFolder(
        val_src,
        transform=val_transform
    )

else:

    base_dataset = datasets.ImageFolder(train_src)

    _, val_indices = stratified_indices(base_dataset)

    val_dataset = Subset(
        datasets.ImageFolder(
            val_src,
            transform=val_transform
        ),
        val_indices
    )

# Get class names in the same order as training
if isinstance(val_dataset, Subset):
    class_names = val_dataset.dataset.classes
else:
    class_names = val_dataset.classes

# Check against saved training class mapping
saved_classes = [
    line.strip()
    for line in CLASS_FILE.read_text().splitlines()
    if line.strip()
]

if class_names != saved_classes:
    raise ValueError(
        "Dataset class order does not match saved model class order. "
        "Check the dataset and disease_classes.txt."
    )

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

print("Number of classes:", len(class_names))
print("Validation images:", len(val_dataset))

# ------------------------------------------------
# 4. LOAD TRAINED RESNET18 MODEL
# ------------------------------------------------

model = models.resnet18(weights=None)

model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(class_names))
)

state_dict = torch.load(
    CHECKPOINT,
    map_location=device
)

model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

print("Trained ResNet18 model loaded successfully.")

# ------------------------------------------------
# 5. GENERATE PREDICTIONS
# ------------------------------------------------

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# ------------------------------------------------
# 6. CALCULATE CONFUSION MATRIX
# ------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

# ------------------------------------------------
# 7. DISPLAY AND SAVE CONFUSION MATRIX
# ------------------------------------------------

plt.figure(figsize=(24, 20))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=True,
    fmt="d",
    xticklabels=class_names,
    yticklabels=class_names,
    linewidths=0.3
)

plt.title(
    "ResNet18 - Plant Disease Classification Confusion Matrix",
    fontsize=16
)

plt.xlabel("Predicted Class", fontsize=13)
plt.ylabel("Actual Class", fontsize=13)

plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)

plt.tight_layout()

MODEL_DIR.mkdir(exist_ok=True)

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ------------------------------------------------
# 8. CLASSIFICATION REPORT
# ------------------------------------------------

print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)

accuracy = 100 * np.mean(y_true == y_pred)

print(f"\nValidation Accuracy: {accuracy:.2f}%")
print("Confusion matrix saved at:", OUTPUT_FILE)
