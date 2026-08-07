# Smart Waste AI

An end-to-end waste image classification system built with PyTorch, FastAPI, Docker, and Render.

Smart Waste AI classifies waste images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The project covers the complete machine learning workflow from model training and evaluation to API development, containerization, and cloud deployment.

## Live API

The application is deployed as a Dockerized FastAPI service on Render.

**API Documentation:**  
https://smart-waste-ai-1-jx40.onrender.com/docs

**Health Check:**  
https://smart-waste-ai-1-jx40.onrender.com/health

> The service is hosted on Render's free tier and may require a short cold-start period after inactivity.

---

## Project Architecture

```text
Client
  │
  │ Image Upload
  ▼
FastAPI
  │
  │ Preprocessing
  ▼
ResNet50
  │
  │ PyTorch Inference
  ▼
Prediction + Confidence Scores
```

Deployment:

```text
GitHub
   │
   ▼
Render
   │
   ▼
Docker Image
   │
   ▼
Docker Container
   │
   ▼
FastAPI + PyTorch + ResNet50
```

---

## Model Development

The project initially used a transfer-learning approach for six-class waste classification.

### Initial Model

The first ResNet50 model achieved:

- **Validation Accuracy:** 92.69%

However, a small independently sourced external sanity test revealed poor generalization:

- **External sanity test:** 2 / 12 correctly classified

This exposed a mismatch between the training distribution and images encountered outside the original dataset.

High validation performance alone was therefore not sufficient to determine whether the model generalized well.

---

## Generalization Improvement

To address the domain mismatch, the training pipeline was revised by:

- Expanding the training dataset with more diverse waste images
- Applying stronger image augmentation
- Using random resized cropping
- Applying brightness, contrast, saturation, and hue variation
- Introducing occasional Gaussian blur
- Fine-tuning the existing ResNet50 checkpoint
- Reducing the learning rate during fine-tuning
- Retaining learning-rate scheduling and early stopping

The external images used for comparison were kept outside the training dataset.

### Final Model

The improved model achieved:

| Metric | Result |
|---|---:|
| Validation Accuracy | **94.27%** |
| Weighted Precision | **94.35%** |
| Weighted Recall | **94.27%** |
| Weighted F1 Score | **94.28%** |
| External sanity test | **10 / 13 correct** |

The external test is intentionally reported as a small sanity check rather than a statistically representative measure of real-world accuracy.

### Per-Class Evaluation

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Cardboard | 0.94 | 0.96 | 0.95 |
| Glass | 0.98 | 0.95 | 0.96 |
| Metal | 0.89 | 0.96 | 0.92 |
| Paper | 0.93 | 0.95 | 0.94 |
| Plastic | 0.96 | 0.93 | 0.94 |
| Trash | 0.92 | 0.86 | 0.89 |

Evaluation was performed on 1,554 validation images.

---

## API

The trained model is served using FastAPI.

### `GET /`

Returns basic API status information.

### `GET /health`

Health-check endpoint used by the deployment platform.

Example response:

```json
{
  "status": "healthy",
  "model": "resnet50",
  "model_loaded": true
}
```

### `POST /predict`

Accepts an image and returns the predicted waste class, confidence score, and probabilities for all six classes.

Example:

```json
{
  "filename": "plastic.jpg",
  "prediction": "plastic",
  "confidence": 0.9995,
  "probabilities": {
    "cardboard": 0.0003,
    "glass": 0.0001,
    "metal": 0.0001,
    "paper": 0.0,
    "plastic": 0.9995,
    "trash": 0.0001
  }
}
```

---

## Docker

The inference API is containerized using Docker.

The Docker image contains only the components required for inference:

```text
Python
├── FastAPI
├── Uvicorn
├── PyTorch
├── Torchvision
├── Pillow
├── Application code
└── Trained model
```

Training datasets, virtual environments, test images, and development artifacts are excluded from the Docker build context.

### Build

```bash
docker build -t smart-waste-ai .
```

### Run

```bash
docker run -p 8000:8000 smart-waste-ai
```

The API is then available at:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

---

## Local Development

### 1. Clone the repository

```bash
git clone https://github.com/CHINLIHONG/smart-waste-ai.git
cd smart-waste-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```powershell
venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the API

```bash
python -m uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

---

## Project Structure

```text
smart-waste-ai/
│
├── app/
│   └── main.py
│
├── training/
│   ├── models/
│   ├── results/
│   ├── evaluate.py
│   ├── experiment_logger.py
│   ├── experiments.csv
│   ├── inference.py
│   ├── inspect_dataset.py
│   ├── prep_opt_dataset_v2.py
│   ├── train.py
│   ├── train_resnet50.py
│   └── train_resnet50_v2.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Technologies

**Machine Learning**

- Python
- PyTorch
- Torchvision
- ResNet50
- Transfer Learning
- Image Augmentation
- scikit-learn

**Backend**

- FastAPI
- Uvicorn
- Pillow

**Deployment**

- Docker
- Render
- Git
- GitHub

---

## Key Engineering Lessons

One of the main findings from this project was that strong validation performance does not necessarily imply strong performance outside the source data distribution.

The initial model achieved more than 92% validation accuracy but performed poorly on independently sourced images.

Rather than relying only on the original validation metric, the failure was investigated as a data-distribution problem. Dataset diversity and augmentation were improved before the existing model was fine-tuned at a lower learning rate.

The project also demonstrates the separation between:

- model training and inference
- local and deployed environments
- Docker images and running containers
- application code and runtime dependencies
- internal evaluation and external sanity testing

---

## Limitations

- The external sanity test contains only a small number of images and should not be interpreted as a comprehensive real-world benchmark.
- Waste images containing several different materials can be inherently ambiguous for a single-label classifier.
- Performance may degrade on waste categories or environments not represented in the training data.
- The current system performs classification rather than object detection or material segmentation.

---

## Future Improvements

- Larger independent real-world test set
- Additional training data from diverse environments
- Lightweight web interface for image upload and prediction
- CI testing with GitHub Actions
- API rate limiting and production security controls
- Deployment to AWS or Azure
- Model optimization for lower-memory inference