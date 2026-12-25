import numpy as np
import torch
import onnxruntime as ort

from model import UNet
from dataset import (
    DATASET_PATH,
    find_pairs,
    split_pairs,
    MRIDataset
)


def main():
    checkpoint = torch.load(
        "checkpoints_finetuned/best.pt",
        map_location="cpu"
    )

    model = UNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    threshold = checkpoint["threshold"]

    session = ort.InferenceSession(
        "artifacts/neuroscan.onnx",
        providers=["CPUExecutionProvider"]
    )

    pairs = find_pairs(DATASET_PATH)
    splits = split_pairs(pairs)
    dataset = MRIDataset(splits["val"])

    indices = np.linspace(
        0, len(dataset) - 1, 10, dtype=int
    )

    max_difference = 0.0
    total_disagreements = 0

    for index in indices:

        image, _ = dataset[int(index)]
        x = image.unsqueeze(0).contiguous()

        with torch.inference_mode():
            torch_logits = model(x).numpy()

        onnx_logits = session.run(
            ["logits"],
            {"image": x.numpy()}
        )[0]

        difference = np.max(
            np.abs(torch_logits - onnx_logits)
        )

        max_difference = max(max_difference, difference)

        torch_mask = (
            torch.sigmoid(torch.from_numpy(torch_logits))
            >= threshold
        ).numpy()

        onnx_mask = (
            torch.sigmoid(torch.from_numpy(onnx_logits))
            >= threshold
        ).numpy()

        disagreements = np.count_nonzero(
            torch_mask != onnx_mask
        )

        total_disagreements += disagreements

        print(
            f"Sample {index} | "
            f"Max difference: {difference:.8f} | "
            f"Mask disagreements: {disagreements}"
        )

        np.testing.assert_allclose(
            torch_logits,
            onnx_logits,
            rtol=1e-3,
            atol=1e-3
        )

    print("\n--- ONNX VERIFICATION ---")
    print("Samples tested:", len(indices))
    print(f"Maximum difference: {max_difference:.8f}")
    print("Total mask disagreements:", total_disagreements)
    print("Numerical verification passed!")


if __name__ == "__main__":
    main()