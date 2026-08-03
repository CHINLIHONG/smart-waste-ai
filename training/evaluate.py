import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------
# Configuration
# -----------------------------

DATASET_PATH = "training/datasets/trashnet"
MODEL_PATH = "training/models/best_model.pth"
RESULTS_DIR = Path("training/results")

BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Validation Transform
# -----------------------------

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# Dataset
# -----------------------------

dataset = ImageFolder(
    DATASET_PATH,
    transform=val_transform
)

dataset_size = len(dataset)

train_size = int((1 - VALIDATION_SPLIT) * dataset_size)

generator = torch.Generator().manual_seed(RANDOM_SEED)

indices = torch.randperm(
    dataset_size,
    generator=generator
).tolist()

val_indices = indices[train_size:]

val_dataset = Subset(
    dataset,
    val_indices
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# -----------------------------
# Model
# -----------------------------

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(dataset.classes)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu"
    )
)

model.eval()

# -----------------------------
# Evaluation
# -----------------------------

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in val_loader:

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_labels.extend(labels.tolist())
        all_predictions.extend(predictions.tolist())

# -----------------------------
# Overall Metrics
# -----------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

print("\n===================================")
print("       Model Evaluation")
print("===================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

# -----------------------------
# Classification Report
# -----------------------------

report_text = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(dataset.classes))),
    target_names=dataset.classes,
    zero_division=0
)

print("\nClassification Report:\n")
print(report_text)

report_dict = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(dataset.classes))),
    target_names=dataset.classes,
    output_dict=True,
    zero_division=0
)

# -----------------------------
# Save Classification Report
# -----------------------------

report_path = RESULTS_DIR / "classification_report.csv"

with open(report_path, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Precision",
        "Recall",
        "F1 Score",
        "Support"
    ])

    for class_name in dataset.classes:

        metrics = report_dict[class_name]

        writer.writerow([
            class_name,
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1-score']:.4f}",
            int(metrics["support"])
        ])

    writer.writerow([])

    writer.writerow([
        "Overall Accuracy",
        f"{accuracy:.4f}"
    ])

    writer.writerow([
        "Weighted Precision",
        f"{precision:.4f}"
    ])

    writer.writerow([
        "Weighted Recall",
        f"{recall:.4f}"
    ])

    writer.writerow([
        "Weighted F1",
        f"{f1:.4f}"
    ])

print(f"Classification report saved to: {report_path}")

# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(dataset.classes)))
)

print("\nConfusion Matrix:\n")
print(cm)

# -----------------------------
# Save Confusion Matrix Plot
# -----------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=dataset.classes
)

fig, ax = plt.subplots(figsize=(8, 7))

display.plot(
    ax=ax,
    values_format="d"
)

plt.title("Waste Classification Confusion Matrix")
plt.xticks(rotation=45)
plt.tight_layout()

confusion_matrix_path = RESULTS_DIR / "confusion_matrix.png"

plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Confusion matrix saved to: {confusion_matrix_path}")