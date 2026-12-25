import json
from pathlib import Path

import torch
import onnx

from model import UNet


def main():
    checkpoint = torch.load(
        "checkpoints_finetuned/best.pt",
        map_location="cpu"
    )

    model = UNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path("artifacts")
    output_dir.mkdir(exist_ok=True)

    onnx_path = output_dir / "neuroscan.onnx"

    dummy_input = torch.randn(1, 3, 256, 256)

    torch.onnx.export(
        model,
        (dummy_input,),
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=18,
        dynamo=True,
        external_data=False
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    metadata = {
        "architecture": "UNet",
        "input_shape": [1, 3, 256, 256],
        "output_shape": [1, 1, 256, 256],
        "input_dtype": "float32",
        "channel_order": "RGB",
        "normalization": "divide_by_255",
        "threshold": checkpoint["threshold"],
        "validation_dice": checkpoint["val_dice"]
    }

    metadata_path = output_dir / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4)
    )

    print("ONNX validation successful!")
    print("Model path:", onnx_path)
    print("Metadata path:", metadata_path)
    print(f"Model size: {onnx_path.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()