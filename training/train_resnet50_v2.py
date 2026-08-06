import torch
from torch import nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset
import torch.optim as optim
from pathlib import Path
from experiment_logger import log_experiment
from torch.optim.lr_scheduler import ReduceLROnPlateau


# -----------------------------
# Experiment Configuration
# -----------------------------

EXPERIMENT_NAME = "ResNet50 Dataset V2"

TRANSFORMS = (
    "RandomResizedCrop + Flip + Rotation + "
    "ColorJitter + GaussianBlur + ToTensor + Normalize"
)

NORMALIZATION = "Yes"
SCHEDULER = "ReduceLROnPlateau"
EARLY_STOPPING = "Yes"

NOTES = (
    "Fine-tuned existing best ResNet50 on expanded garbage dataset "
    "with stronger real-world augmentation and lower learning rate"
)


# -----------------------------
# Paths
# -----------------------------

DATASET_PATH = Path("training/datasets/garbage")

BASE_MODEL_PATH = Path(
    "training/models/best_model.pth"
)

MODEL_DIR = Path("training/models")

V2_MODEL_PATH = MODEL_DIR / "best_resnet50_v2.pth"


# -----------------------------
# Configuration
# -----------------------------

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.0001
RANDOM_SEED = 42

EARLY_STOPPING_PATIENCE = 5


# -----------------------------
# Sanity Checks
# -----------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

if not BASE_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Current best model not found: {BASE_MODEL_PATH}"
    )

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# -----------------------------
# Training Transform
# -----------------------------

train_transform = transforms.Compose([

    # Random crop/zoom to reduce reliance
    # on fixed object positioning/backgrounds
    transforms.RandomResizedCrop(
        224,
        scale=(0.7, 1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        20
    ),

    # Simulate different lighting conditions
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.3,
        hue=0.1
    ),

    # Occasionally simulate blurry images
    transforms.RandomApply(
        [
            transforms.GaussianBlur(
                kernel_size=3,
                sigma=(0.1, 2.0)
            )
        ],
        p=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# Validation Transform
# -----------------------------

# IMPORTANT:
# Validation receives NO random augmentation.

val_transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# Datasets
# -----------------------------

train_full_dataset = ImageFolder(
    DATASET_PATH,
    transform=train_transform
)

val_full_dataset = ImageFolder(
    DATASET_PATH,
    transform=val_transform
)


# -----------------------------
# Verify Classes
# -----------------------------

expected_classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

if train_full_dataset.classes != expected_classes:

    raise ValueError(
        "\nUnexpected dataset classes.\n"
        f"Expected: {expected_classes}\n"
        f"Found:    {train_full_dataset.classes}"
    )


print("\nDataset classes:")
print(train_full_dataset.classes)

print(
    f"Total images: "
    f"{len(train_full_dataset)}"
)


# -----------------------------
# Train / Validation Split
# -----------------------------

dataset_size = len(
    train_full_dataset
)

train_size = int(
    0.8 * dataset_size
)

val_size = (
    dataset_size - train_size
)

generator = torch.Generator().manual_seed(
    RANDOM_SEED
)

indices = torch.randperm(
    dataset_size,
    generator=generator
).tolist()

train_indices = indices[
    :train_size
]

val_indices = indices[
    train_size:
]


train_dataset = Subset(
    train_full_dataset,
    train_indices
)

val_dataset = Subset(
    val_full_dataset,
    val_indices
)


print(
    f"Training images: "
    f"{len(train_dataset)}"
)

print(
    f"Validation images: "
    f"{len(val_dataset)}"
)


# -----------------------------
# Data Loaders
# -----------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------------
# Model
# -----------------------------

# Create ResNet50 architecture.
#
# weights=None because we are NOT starting
# from ImageNet again.
#
# We load our existing trained ResNet50
# checkpoint immediately afterwards.

model = models.resnet50(
    weights=None
)

model.fc = nn.Linear(
    model.fc.in_features,
    len(expected_classes)
)


# -----------------------------
# Load Existing Best Model
# -----------------------------

model.load_state_dict(
    torch.load(
        BASE_MODEL_PATH,
        map_location="cpu"
    )
)

print(
    "\nLoaded existing best model:"
)

print(
    BASE_MODEL_PATH
)

print(
    "Continuing fine-tuning "
    "with expanded dataset.\n"
)


# -----------------------------
# Loss
# -----------------------------

criterion = nn.CrossEntropyLoss()


# -----------------------------
# Optimizer
# -----------------------------

# Lower learning rate because this model
# has already been trained.

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# Learning Rate Scheduler
# -----------------------------

scheduler = ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.1,
    patience=2
)


# -----------------------------
# Early Stopping
# -----------------------------

best_val_accuracy = 0.0

epochs_without_improvement = 0


# -----------------------------
# Training
# -----------------------------

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    train_correct = 0
    train_total = 0


    # -------------------------
    # Training Phase
    # -------------------------

    for images, labels in train_loader:

        optimizer.zero_grad()

        outputs = model(
            images
        )

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
        )

        _, predicted = torch.max(
            outputs,
            1
        )

        train_total += (
            labels.size(0)
        )

        train_correct += (
            predicted == labels
        ).sum().item()


    train_accuracy = (
        100
        * train_correct
        / train_total
    )


    # -------------------------
    # Validation Phase
    # -------------------------

    model.eval()

    val_correct = 0
    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            outputs = model(
                images
            )

            _, predicted = torch.max(
                outputs,
                1
            )

            val_total += (
                labels.size(0)
            )

            val_correct += (
                predicted == labels
            ).sum().item()


    val_accuracy = (
        100
        * val_correct
        / val_total
    )


    # -------------------------
    # Save Best V2 Model
    # -------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = (
            val_accuracy
        )

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            V2_MODEL_PATH
        )

        print(
            "Best V2 model saved!"
        )

    else:

        epochs_without_improvement += 1

        print(
            "No improvement "
            f"({epochs_without_improvement}/"
            f"{EARLY_STOPPING_PATIENCE})"
        )


    # -------------------------
    # Learning Rate Scheduler
    # -------------------------

    scheduler.step(
        val_accuracy
    )


    # -------------------------
    # Epoch Results
    # -------------------------

    current_lr = (
        optimizer
        .param_groups[0]["lr"]
    )

    average_loss = (
        running_loss
        / len(train_loader)
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"LR: {current_lr:.6f} | "
        f"Loss: {average_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Acc: {val_accuracy:.2f}%"
    )


    # -------------------------
    # Early Stopping Check
    # -------------------------

    if (
        epochs_without_improvement
        >= EARLY_STOPPING_PATIENCE
    ):

        print(
            "\nEarly stopping triggered."
        )

        break


# -----------------------------
# Final Result
# -----------------------------

print(
    f"\nBest Validation Accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Best V2 model saved to: "
    f"{V2_MODEL_PATH}"
)


# -----------------------------
# Experiment Logging
# -----------------------------

log_experiment(
    experiment=EXPERIMENT_NAME,
    epochs=EPOCHS,
    transforms=TRANSFORMS,
    normalization=NORMALIZATION,
    scheduler=SCHEDULER,
    early_stopping=EARLY_STOPPING,
    best_val_accuracy=best_val_accuracy,
    notes=NOTES
)