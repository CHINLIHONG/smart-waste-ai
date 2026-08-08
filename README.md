# Smart Waste AI

An end-to-end waste image classification application built with PyTorch, FastAPI, Docker, GitHub Actions, and Render.

Smart Waste AI classifies waste images into six categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The project covers the complete machine learning engineering workflow from model training and evaluation to API development, automated testing, containerization, CI, and cloud deployment.

---

## Live Demo

The application is deployed as a Dockerized FastAPI service on Render.

**Web Application:**  
https://smart-waste-ai-1-jx40.onrender.com

**API Documentation:**  
https://smart-waste-ai-1-jx40.onrender.com/docs

**Health Check:**  
https://smart-waste-ai-1-jx40.onrender.com/health

> The service is hosted on Render's free tier and may require a short cold-start period after inactivity.

---

## Project Architecture

```text
User
  │
  │ Upload Waste Image
  ▼
Web Interface
  │
  │ POST /predict
  ▼
FastAPI
  │
  │ Image Validation
  │ Image Preprocessing
  ▼
ResNet50
  │
  │ PyTorch Inference
  ▼
Prediction + Confidence Scores
  │
  ▼
Web Interface
```

### Deployment and CI

```text
Developer
    │
    │ git push
    ▼
GitHub
    │
    ├──── GitHub Actions
    │        │
    │        ├── Install dependencies
    │        ├── Check Python syntax
    │        └── Run automated API tests
    │
    ▼
Render
    │
    ▼
Docker Build
    │
    ▼
Docker Container
    │
    ├── Web Interface
    ├── FastAPI
    └── PyTorch + ResNet50
```

---

## Model Development

The project uses transfer learning with ResNet50 for six-class waste classification.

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

## Web Interface

The project includes a lightweight browser interface built with HTML, CSS, and JavaScript.

Users can:

- Select and preview a waste image
- Submit the image to the FastAPI backend
- View the predicted waste category
- View the model confidence
- Compare probability scores across all six classes

The frontend communicates with the backend using the Fetch API and the `/predict` endpoint.

Because the frontend and API are served by the same FastAPI application, the same interface works locally and after deployment without hardcoded API URLs.

---

## API

The trained model is served using FastAPI.

### `GET /`

Serves the Smart Waste AI web interface.

### `GET /health`

Health-check endpoint used to verify that the application and model are available.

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

The endpoint includes validation for:

- Unsupported non-image uploads
- Files larger than 5 MB
- Invalid or corrupted image data

Example response:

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

## Automated Testing and CI

Automated API tests are implemented using `pytest` and FastAPI's `TestClient`.

The current test suite verifies:

- Health endpoint availability
- Rejection of unsupported non-image uploads
- Rejection of corrupted or invalid image data

GitHub Actions runs CI automatically on pushes and pull requests to `main`.

The CI workflow:

1. Creates a clean Ubuntu environment
2. Checks out the repository
3. Configures Python
4. Installs project dependencies
5. Checks Python source syntax
6. Runs the automated API test suite

This provides an automated check that the application can be installed and that core API behavior remains functional after code changes.

---

## Docker

The application is containerized using Docker.

The Docker image contains the components required to serve both the web interface and inference API:

```text
Docker Container
├── Frontend
│   ├── HTML
│   ├── CSS
│   └── JavaScript
│
├── FastAPI
├── Uvicorn
├── PyTorch
├── Torchvision
├── Pillow
└── ResNet50 Model
```

Training datasets, virtual environments, test images, and unnecessary development artifacts are excluded from the Docker build context.

### Build

```bash
docker build -t smart-waste-ai .
```

### Run

```bash
docker run -p 8000:8000 smart-waste-ai
```

The web application is then available at:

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

### 4. Start the application

```bash
python -m uvicorn app.main:app --reload
```

Open the web interface:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5. Run automated tests

```bash
python -m pytest tests/test_api.py -v
```

---

## Project Structure

```text
smart-waste-ai/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── tests/
│   ├── __init__.py
│   └── test_api.py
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

### Machine Learning

- Python
- PyTorch
- Torchvision
- ResNet50
- Transfer Learning
- Image Augmentation
- scikit-learn

### Backend

- FastAPI
- Uvicorn
- Pillow

### Frontend

- HTML
- CSS
- JavaScript
- Fetch API

### Testing and CI

- pytest
- FastAPI TestClient
- GitHub Actions
- Ubuntu CI runner

### Deployment

- Docker
- Render
- Git
- GitHub

---

## Key Engineering Lessons

One of the main findings from this project was that strong validation performance does not necessarily imply strong performance outside the source data distribution.

The initial model achieved more than 92% validation accuracy but performed poorly on independently sourced images.

Rather than relying only on the original validation metric, the failure was investigated as a data-distribution problem. Dataset diversity and augmentation were improved before the existing model was fine-tuned at a lower learning rate.

The project also provided practical experience with the distinction between:

- model training and inference
- validation performance and external sanity testing
- client-side and server-side validation
- frontend and backend responsibilities
- local and deployed environments
- Docker images and running containers
- application and test dependencies
- manual testing and automated testing
- local development and CI environments

---

## Limitations

- The external sanity test contains only a small number of images and should not be interpreted as a comprehensive real-world benchmark.
- Waste images containing several different materials can be inherently ambiguous for a single-label classifier.
- Performance may degrade on waste categories or environments not represented in the training data.
- The current system performs classification rather than object detection or material segmentation.
- The public demo is hosted on a resource-constrained free cloud service and may experience cold starts.

---

## Future Improvements

- Build a larger independent real-world evaluation set
- Collect additional training data from more diverse environments
- Add API rate limiting and stronger production security controls
- Optimize model inference and memory usage
- Deploy the container to AWS or Azure
- Explore object detection or material segmentation for images containing multiple waste objects