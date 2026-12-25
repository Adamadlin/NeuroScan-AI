import cv2
import torch

from dataset import DATASET_PATH, find_pairs
from dataset import split_pairs, create_dataloaders
from model import UNet


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    pairs = find_pairs(DATASET_PATH)
    splits = split_pairs(pairs)
    loaders = create_dataloaders(splits)

    # Analyze training dataset imbalance
    foreground = 0
    total_pixels = 0
    positive_slices = 0

    for _, mask_path in splits["train"]:
        mask = cv2.imread(
            str(mask_path), cv2.IMREAD_GRAYSCALE
        )

        count = cv2.countNonZero(mask)

        foreground += count
        total_pixels += mask.size

        if count > 0:
            positive_slices += 1

    print("Device:", device)
    print(f"Foreground pixels: {100 * foreground / total_pixels:.4f}%")
    print(f"Positive slices: {positive_slices}/{len(splits['train'])}")

    # Load the best weighted model
    model = UNet().to(device)

    checkpoint = torch.load(
        "checkpoints_weighted/best.pt",
        map_location="cpu"
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded epoch:", checkpoint["epoch"])
    print("Checkpoint Dice:", checkpoint["val_dice"])

    # Define experimental prediction thresholds
    thresholds = [
        0.25, 0.35, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70,
        0.75, 0.80, 0.85, 0.90
    ]

    stats = {
        t: {"intersection": 0, "predicted": 0}
        for t in thresholds
    }

    target_pixels = 0

    # Evaluate each threshold on the validation dataset
    with torch.no_grad():
        for images, masks in loaders["val"]:

            images = images.to(device)
            masks = masks.to(device)

            probabilities = torch.sigmoid(model(images))

            target_pixels += masks.sum().item()

            for t in thresholds:

                predictions = (
                    probabilities >= t
                ).float()

                stats[t]["intersection"] += (
                    predictions * masks
                ).sum().item()

                stats[t]["predicted"] += (
                    predictions.sum().item()
                )

    # Calculate evaluation metrics
    best_threshold = None
    best_dice = -1.0

    print("\nThreshold evaluation:\n")

    for t, result in stats.items():

        tp = result["intersection"]
        predicted = result["predicted"]

        dice = (2 * tp + 1e-8) / (
            predicted + target_pixels + 1e-8
        )

        precision = tp / max(predicted, 1)
        recall = tp / max(target_pixels, 1)

        print(
            f"Threshold: {t:.2f} | "
            f"Dice: {dice:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f}"
        )

        if dice > best_dice:
            best_dice = dice
            best_threshold = t

    print("\nBest validation configuration:")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()