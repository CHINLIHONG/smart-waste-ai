from io import BytesIO
from pathlib import Path

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from torch import nn
from torchvision import models, transforms
from PIL import Image

from fastapi import FastAPI, File, HTTPException, UploadFile


# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "training" / "models" / "best_model.pth"

CLASSES = [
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
    len(CLASSES)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


# -----------------------------
# FastAPI Application
# -----------------------------

app = FastAPI(
    title="Smart Waste AI",
    description="Waste image classification API",
    version="1.0.0"
)


# -----------------------------
# Health Check
# -----------------------------

@app.get("/")
def root():

    return {
        "message": "Smart Waste AI API is running"
    }

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "resnet50",
        "model_loaded": True
    }

# -----------------------------
# Prediction Endpoint
# -----------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must be an image."
        )

    try:

        contents = await file.read()

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = CLASSES[
        predicted.item()
    ]

    confidence_score = confidence.item()

    all_predictions = {
        CLASSES[index]: round(
            probability.item(),
            4
        )
        for index, probability
        in enumerate(probabilities.squeeze())
    }

    return {
        "filename": file.filename,
        "prediction": predicted_class,
        "confidence": round(
            confidence_score,
            4
        ),
        "probabilities": all_predictions
    }