from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "model": "resnet50",
        "model_loaded": True
    }


def test_reject_non_image():
    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"this is not an image",
                "text/plain"
            )
        }
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only image files are supported."


def test_reject_fake_image():
    response = client.post(
        "/predict",
        files={
            "file": (
                "fake.jpg",
                b"this is not actually a jpg",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is not a valid image."