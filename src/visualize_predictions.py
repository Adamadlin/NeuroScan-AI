import numpy as np
import torch
import matplotlib.pyplot as plt

from dataset import DATASET_PATH, find_pairs
from dataset import split_pairs, MRIDataset
from model import UNet


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    pairs = find_pairs(DATASET_PATH)
    splits = split_pairs(pairs)

    dataset = MRIDataset(splits["val"])

    # Load our best fine-tuned model
    model = UNet().to(device)

    checkpoint = torch.load(
        "checkpoints_finetuned/best.pt",
        map_location="cpu"
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    threshold = checkpoint["threshold"]

    print("Device:", device)
    print("Loaded fine-tuning epoch:", checkpoint["epoch"])
    print("Validation Dice:", checkpoint["val_dice"])
    print("Prediction threshold:", threshold)

    # Select two positive samples from different patients
    # and one sample containing an empty ground truth mask
    positive = []
    negative = []
    patients = set()

    for i, (image_path, _) in enumerate(splits["val"]):

        image, mask = dataset[i]
        patient = image_path.parent.name

        if mask.any() and patient not in patients:
            if len(positive) < 2:
                positive.append((image, mask))
                patients.add(patient)

        elif not mask.any() and not negative:
            negative.append((image, mask))

        if len(positive) == 2 and negative:
            break

    samples = positive + negative

    fig, axes = plt.subplots(
        len(samples),
        4,
        figsize=(12, 3.5 * len(samples)),
        squeeze=False
    )

    for i, (image, mask) in enumerate(samples):

        # Generate model prediction
        with torch.no_grad():
            logits = model(
                image.unsqueeze(0).to(device)
            )

            prediction = (
                torch.sigmoid(logits) >= threshold
            ).float().cpu().squeeze().numpy()

        # Convert tensors to displayable arrays
        image_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze(0).numpy()

        # Original MRI
        axes[i, 0].imshow(image_np)
        axes[i, 0].set_title("Original MRI")

        # Ground truth mask
        axes[i, 1].imshow(
            mask_np,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[i, 1].set_title("Ground Truth")

        # Model prediction
        axes[i, 2].imshow(
            prediction,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[i, 2].set_title("AI Prediction")

        # Overlay prediction on original MRI
        axes[i, 3].imshow(image_np)

        axes[i, 3].imshow(
            np.ma.masked_where(
                prediction == 0,
                prediction
            ),
            cmap="autumn",
            alpha=0.5,
            vmin=0,
            vmax=1
        )

        axes[i, 3].set_title("AI Overlay")

        for ax in axes[i]:
            ax.axis("off")

    fig.suptitle(
        "NeuroScan AI | Validation Examples\n"
        f"U-Net | Validation Dice: {checkpoint['val_dice']:.4f}",
        fontsize=14
    )

    for ax in axes[1:].flat:
     ax.set_title("")

    fig.subplots_adjust(
    top=0.88,
    bottom=0.02,
    left=0.02,
    right=0.98,
    wspace=0.04,
    hspace=0.10
)

    plt.savefig(
        "validation_preview_final.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved: validation_preview_final.png")


if __name__ == "__main__":
    main()