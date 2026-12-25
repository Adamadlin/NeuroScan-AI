import base64
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests


API_URL = os.getenv(
    "NEUROSCAN_API_URL",
    "http://127.0.0.1:8000"
)

DEMO_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts/demo_mri.tif"
)


def decode_png(data_uri, mode):
    prefix, encoded = data_uri.split(",", 1)

    assert prefix == "data:image/png;base64"

    raw = base64.b64decode(encoded)

    return cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8),
        mode
    )


@pytest.fixture(scope="module")
def prediction():
    with DEMO_PATH.open("rb") as file:

        response = requests.post(
            f"{API_URL}/predict",
            files={
                "file": ("demo_mri.tif", file, "image/tiff")
            },
            timeout=30
        )

    assert response.status_code == 200

    return response.json()


def test_health():
    response = requests.get(
        f"{API_URL}/health", timeout=10
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["engine"] == "TensorRT"


def test_prediction_metadata(prediction):
    assert prediction["inference_ms"] > 0
    assert prediction["threshold"] == 0.75
    assert prediction["foreground_pixels"] > 0


def test_image_dimensions(prediction):
    original = decode_png(
        prediction["original"], cv2.IMREAD_COLOR
    )

    mask = decode_png(
        prediction["mask"], cv2.IMREAD_GRAYSCALE
    )

    overlay = decode_png(
        prediction["overlay"], cv2.IMREAD_COLOR
    )

    assert original.shape == (256, 256, 3)
    assert mask.shape == (256, 256)
    assert overlay.shape == (256, 256, 3)


def test_binary_mask(prediction):
    mask = decode_png(
        prediction["mask"], cv2.IMREAD_GRAYSCALE
    )

    assert set(np.unique(mask)).issubset({0, 255})

    assert np.count_nonzero(mask) == (
        prediction["foreground_pixels"]
    )


def test_overlay_preserves_background(prediction):
    original = decode_png(
        prediction["original"], cv2.IMREAD_COLOR
    )

    mask = decode_png(
        prediction["mask"], cv2.IMREAD_GRAYSCALE
    )

    overlay = decode_png(
        prediction["overlay"], cv2.IMREAD_COLOR
    )

    assert np.array_equal(
        original[mask == 0],
        overlay[mask == 0]
    )


def test_invalid_file():
    response = requests.post(
        f"{API_URL}/predict",
        files={
            "file": ("invalid.txt", b"invalid", "text/plain")
        },
        timeout=10
    )

    assert response.status_code == 415


def test_wrong_image_dimensions():
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    success, encoded = cv2.imencode(".tiff", image)

    assert success

    response = requests.post(
        f"{API_URL}/predict",
        files={
            "file": ("wrong.tif", encoded.tobytes(), "image/tiff")
        },
        timeout=10
    )

    assert response.status_code == 422


def test_missing_file():
    response = requests.post(
        f"{API_URL}/predict", timeout=10
    )

    assert response.status_code == 422


def test_oversized_file():
    oversized = b"II*\x00" + b"\x00" * (5 * 1024 * 1024)

    response = requests.post(
        f"{API_URL}/predict",
        files={
            "file": ("large.tif", oversized, "image/tiff")
        },
        timeout=30
    )

    assert response.status_code == 413