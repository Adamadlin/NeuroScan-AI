import base64
from contextlib import asynccontextmanager

import cv2

from fastapi import FastAPI, File, UploadFile
from fastapi import HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from segmentation import SegmentationService


MAX_IMAGE_BYTES = 5 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    app.state.service = SegmentationService()

    try:
        yield
    finally:
        app.state.service.close()


app = FastAPI(
    title="NeuroScan AI API",
    version="1.0.0",
    description="MRI segmentation research prototype",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


def encode_png(image, rgb=False):
    if rgb:
        image = cv2.cvtColor(
            image, cv2.COLOR_RGB2BGR
        )

    success, encoded = cv2.imencode(".png", image)

    if not success:
        raise RuntimeError("Image encoding failed")

    encoded_string = base64.b64encode(
        encoded.tobytes()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded_string}"


@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "engine": "TensorRT",
        "device": "NVIDIA Jetson Orin Nano",
        "threshold": request.app.state.service.threshold
    }


@app.post("/predict")
def predict(
    request: Request,
    file: UploadFile = File(...)
):
    image_bytes = file.file.read(MAX_IMAGE_BYTES + 1)

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 5 MB limit"
        )

    if image_bytes[:4] not in (
        b"II*\x00",
        b"MM\x00*",
        b"II+\x00",
        b"MM\x00+"
    ):
        raise HTTPException(
            status_code=415,
            detail="Expected a TIFF image"
        )

    service = request.app.state.service

    try:
        result = service.predict(image_bytes)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except cv2.error:
        raise HTTPException(
            status_code=422,
            detail="Unable to decode the image"
        )

    return {
        "original": encode_png(
            result["original"], rgb=True
        ),
        "mask": encode_png(result["mask"]),
        "overlay": encode_png(
            result["overlay"], rgb=True
        ),
        "inference_ms": round(result["inference_ms"], 2),
        "foreground_pixels": result["foreground_pixels"],
        "threshold": service.threshold,
        "disclaimer": "Research prototype. Not for medical diagnosis."
    }
