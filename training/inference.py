import sys
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image


# -----------------------------
# Configuration
# -----------------------------

MODEL_PATH = Path("training/models/best_model.pth")

classes = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]


# -----------------------------
# Image Preprocessing
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -----------------------------
# Load Model
# -----------------------------

model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu"
    )
)

model.eval()


# -----------------------------
# Read Image Path
# -----------------------------

if len(sys.argv) < 2:
    print("Usage: python training/inference.py <image_path>")
    sys.exit(1)

image_path = Path(sys.argv[1])

if not image_path.exists():
    print(f"Image not found: {image_path}")
    sys.exit(1)


# -----------------------------
# Load Image
# -----------------------------

image = Image.open(image_path).convert("RGB")

image = transform(image)

image = image.unsqueeze(0)


# -----------------------------
# Prediction
# -----------------------------

with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    confidence, predicted = torch.max(
        probabilities,
        dim=1
    )


# -----------------------------
# Results
# -----------------------------

predicted_class = classes[predicted.item()]
confidence_score = confidence.item() * 100

print("=" * 45)
print(" Waste Classification Result")
print("=" * 45)

print(f"Image      : {image_path}")
print(f"Prediction : {predicted_class}")
print(f"Confidence : {confidence_score:.2f}%")

print("\nAll Predictions:")

sorted_probs, sorted_indices = torch.sort(
    probabilities.squeeze(),
    descending=True
)

for prob, idx in zip(sorted_probs, sorted_indices):

    class_name = classes[idx.item()]
    probability = prob.item() * 100

    print(
        f"{class_name:<12}: "
        f"{probability:.2f}%"
    )

print("=" * 45)