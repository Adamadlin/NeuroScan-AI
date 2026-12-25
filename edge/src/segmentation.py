import json
import time
from pathlib import Path

import cv2
import numpy as np

from inference import TensorRTInference


class SegmentationService:

    def __init__(self):
        metadata = json.loads(
            Path("artifacts/metadata.json").read_text()
        )

        self.threshold = metadata["threshold"]

        self.logit_threshold = np.log(
            self.threshold / (1 - self.threshold)
        )

        self.model = TensorRTInference(
            "artifacts/neuroscan_fp16.engine"
        )

    def preprocess(self, image_bytes):
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise ValueError("Invalid image")

        if image.shape != (256, 256, 3):
            raise ValueError(
                "Expected a 256x256 three-channel MRI image"
            )

        if image.dtype != np.uint8:
            raise ValueError("Expected an 8-bit image")

        image_rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        tensor = image_rgb.astype(np.float32) / 255.0

        tensor = np.transpose(
            tensor, (2, 0, 1)
        )[None, ...]

        return image_rgb, np.ascontiguousarray(tensor)

    def predict(self, image_bytes):
        original, tensor = self.preprocess(image_bytes)

        start = time.perf_counter()

        logits = self.model.predict(tensor)

        inference_ms = (
            time.perf_counter() - start
        ) * 1000

        foreground = logits[0, 0] >= self.logit_threshold

        mask = foreground.astype(np.uint8) * 255

        overlay = original.copy()

        color = np.array([255, 210, 0])

        overlay[foreground] = (
            0.5 * overlay[foreground] + 0.5 * color
        ).astype(np.uint8)

        return {
            "original": original,
            "mask": mask,
            "overlay": overlay,
            "inference_ms": inference_ms,
            "foreground_pixels": int(foreground.sum())
        }

    def close(self):
        self.model.close()


if __name__ == "__main__":
    service = SegmentationService()

    try:
        image_bytes = Path(
            "artifacts/demo_mri.tif"
        ).read_bytes()

        result = service.predict(image_bytes)

        cv2.imwrite(
            "artifacts/demo_mask.png",
            result["mask"]
        )

        cv2.imwrite(
            "artifacts/demo_overlay.png",
            cv2.cvtColor(
                result["overlay"],
                cv2.COLOR_RGB2BGR
            )
        )

        print(
            f"Inference time: {result['inference_ms']:.2f} ms"
        )
        print("Foreground pixels:", result["foreground_pixels"])
        print("Segmentation images saved!")

    finally:
        service.close()
