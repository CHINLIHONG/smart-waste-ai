import torch
from torch import nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from pathlib import Path
from experiment_logger import log_experiment
from torch.optim.lr_scheduler import ReduceLROnPlateau

EXPERIMENT_NAME = "ResNet50"
TRANSFORMS = "Resize + Flip + Rotation + ColorJitter + ToTensor + Normalize"
NORMALIZATION = "Yes"
SCHEDULER = "ReduceLROnPlateau"
EARLY_STOPPING = "Yes"
NOTES = "ResNet50 comparison using same training configuration as ResNet18"

# -----------------------------
# Dataset
# -----------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_full_dataset = ImageFolder(
    "training/datasets/trashnet",
    transform=train_transform
)

val_full_dataset = ImageFolder(
    "training/datasets/trashnet",
    transform=val_transform
)

dataset_size = len(train_full_dataset)

train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    dataset_size,
    generator=generator
).tolist()

train_indices = indices[:train_size]
val_indices = indices[train_size:]

train_dataset = torch.utils.data.Subset(
    train_full_dataset,
    train_indices
)

val_dataset = torch.utils.data.Subset(
    val_full_dataset,
    val_indices
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

# -----------------------------
# Model
# -----------------------------

model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

model.fc = nn.Linear(
    model.fc.in_features,
    6
)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.1,
    patience=2
)

epochs = 20
best_val_accuracy = 0.0

early_stopping_patience = 5
epochs_without_improvement = 0

# -----------------------------
# Training
# -----------------------------

for epoch in range(epochs):

    model.train()

    running_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_accuracy = 100 * train_correct / train_total

    # -----------------------------
    # Validation
    # -----------------------------

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_accuracy = 100 * correct / total

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        epochs_without_improvement = 0
        MODEL_DIR = Path("training/models")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        torch.save(
            model.state_dict(),
            MODEL_DIR / "best_resnet50.pth"
        )

        print("Best model saved!")

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement "
            f"({epochs_without_improvement}/{early_stopping_patience})"
        )

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"LR: {current_lr:.6f} | "
        f"Loss: {running_loss / len(train_loader):.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    if epochs_without_improvement >= early_stopping_patience:
        print("\nEarly stopping triggered.")
        break

    # Step the learning rate scheduler
    scheduler.step(val_accuracy)

print(f"\nBest Validation Accuracy: {best_val_accuracy:.2f}%")

log_experiment(
    experiment=EXPERIMENT_NAME,
    epochs=epochs,
    transforms=TRANSFORMS,
    normalization=NORMALIZATION,
    scheduler=SCHEDULER,
    early_stopping=EARLY_STOPPING,
    best_val_accuracy=best_val_accuracy,
    notes=NOTES
)