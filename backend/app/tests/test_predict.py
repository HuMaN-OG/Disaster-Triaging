import io
import pytest
from PIL import Image


def create_dummy_image_bytes(image_format="JPEG", color="blue"):
    img = Image.new("RGB", (224, 224), color=color)
    buf = io.BytesIO()
    img.save(buf, format=image_format)
    buf.seek(0)
    return buf


def test_predict_text_english(client):
    response = client.post(
        "/predict",
        data={"text_report": "Massive flood waters rising rapidly. Four people trapped on roof!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "priority_score" in data
    assert "priority_level" in data
    assert data["language_detected"] == "English"
    assert "class_probabilities" in data
    # All 6 classes must be present
    for cls in ["Flood", "Earthquake", "Urban Fire", "Wild Fire", "Landslide", "Drought"]:
        assert cls in data["class_probabilities"]


def test_predict_text_hindi(client):
    response = client.post(
        "/predict",
        data={"text_report": "बाढ़ का पानी बहुत बढ़ गया है, तुरंत मदद भेजो!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["language_detected"] == "Hindi"


def test_predict_text_hinglish(client):
    response = client.post(
        "/predict",
        data={"text_report": "Bohot paani aa gaya hai ghar me, emergency rescue team bhejo jaldi!"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["language_detected"] == "Hinglish"


def test_predict_image_only(client):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        files={"image": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert data["disaster_type"] in ["Flood", "Earthquake", "Urban Fire", "Wild Fire", "Landslide", "Drought"]
    assert "confidence" in data
    assert len(data["class_probabilities"]) == 6


def test_predict_multimodal(client):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        data={"text_report": "Building caught urban fire, people stranded on top floors!"},
        files={"image": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert "priority_score" in data
    assert "priority_level" in data
    assert "confidence" in data
    assert data["language_detected"] == "English"
    assert len(data["class_probabilities"]) == 6


def test_life_safety_hinglish_variants_override(client):
    variants = [
        "fire haar jagah h aur ma faas gya hu",
        "baadh me building me fas gaya hoon",
        "ghar me pani ghusa aur bachche phas gye",
        "chhat par log atke hai madad bhejo",
        "flooding occurred and we are stranded upstairs"
    ]
    for text in variants:
        response = client.post("/predict", data={"text_report": text})
        assert response.status_code == 200
        data = response.json()
        assert data["priority_level"] == "Critical"
        assert data["priority_score"] == 95.0


def test_safe_condition_negation_non_override(client):
    response = client.post(
        "/predict",
        data={"text_report": "fire control me hai, koi ghayal nahi hai sab safe hain yahan"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["priority_level"] != "Critical"


@pytest.mark.parametrize(
    ("filename", "image_format", "mime_type"),
    [
        ("sample.jpg", "JPEG", "image/jpeg"),
        ("sample.JPG", "JPEG", "IMAGE/JPEG"),
        ("sample.jpeg", "JPEG", "image/jpeg"),
        ("sample.png", "PNG", "image/png"),
        ("sample.webp", "WEBP", "image/webp"),
    ],
)
def test_predict_accepts_valid_image_formats_without_persisting_upload(
    client, tmp_path, monkeypatch, filename, image_format, mime_type
):
    from app.core.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    img_bytes = create_dummy_image_bytes(image_format=image_format)
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, mime_type)},
    )
    assert response.status_code == 200
    data = response.json()
    assert "disaster_type" in data
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "filename",
    ["malware.exe", "notes.txt", "anim.gif", "noextension"],
)
def test_predict_rejects_invalid_extensions_with_400(client, filename):
    img_bytes = create_dummy_image_bytes()
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, "image/jpeg")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


@pytest.mark.parametrize(
    ("filename", "image_format", "mime_type"),
    [
        ("report.jpg", "JPEG", "text/plain"),
        ("report.jpg", "JPEG", "application/pdf"),
        ("report.jpg", "JPEG", "image/svg+xml"),
        ("report.jpg", "PNG", "image/png"),
        ("report.png", "JPEG", "image/jpeg"),
    ],
)
def test_predict_rejects_mismatched_mime_types_with_400(
    client, filename, image_format, mime_type
):
    img_bytes = create_dummy_image_bytes(image_format=image_format)
    response = client.post(
        "/predict",
        files={"image": (filename, img_bytes, mime_type)},
    )
    assert response.status_code == 400


def test_predict_rejects_corrupt_and_spoofed_image_content_with_400(client):
    valid_jpeg = create_dummy_image_bytes("JPEG").getvalue()
    valid_png = create_dummy_image_bytes("PNG").getvalue()
    cases = [
        ("corrupt.jpg", b"not an image payload", "image/jpeg"),
        ("truncated.jpg", valid_jpeg[: len(valid_jpeg) // 2], "image/jpeg"),
        ("empty.jpg", b"", "image/jpeg"),
        ("spoofed.jpg", valid_png, "image/jpeg"),
    ]
    for filename, payload, mime_type in cases:
        response = client.post(
            "/predict",
            files={"image": (filename, io.BytesIO(payload), mime_type)},
        )
        assert response.status_code == 400, (filename, response.status_code, response.text)


def test_predict_rejects_oversized_image_with_413(client):
    from app.core.config import settings

    oversized = b"0" * (settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 1)
    response = client.post(
        "/predict",
        files={"image": ("oversized.jpg", io.BytesIO(oversized), "image/jpeg")},
    )
    assert response.status_code == 413
    assert "exceeds maximum allowed size" in response.json()["detail"]


def test_incidents_rejects_corrupt_image_content_with_400(client, tmp_path, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    response = client.post(
        "/incidents",
        data={"description": "Corrupt upload probe", "latitude": "28.61", "longitude": "77.20"},
        files={"image": ("corrupt.jpg", io.BytesIO(b"bad image bytes"), "image/jpeg")},
    )
    assert response.status_code == 400
    assert list(tmp_path.iterdir()) == []
