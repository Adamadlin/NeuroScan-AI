import torch

from collections import defaultdict
from statistics import mean
from torch.utils.data import DataLoader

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

    model = UNet().to(device)

    checkpoint = torch.load(
        "checkpoints_finetuned/best.pt",
        map_location="cpu"
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    threshold = checkpoint["threshold"]

    patients = defaultdict(list)

    for pair in splits["test"]:
        patients[pair[0].parent.name].append(pair)

    total_tp = 0
    total_predicted = 0
    total_target = 0

    patient_scores = []

    print("Device:", device)
    print("Threshold:", threshold)
    print("Test patients:", len(patients))
    print("Test slices:", len(splits["test"]))

    with torch.no_grad():

        for patient, patient_pairs in sorted(patients.items()):

            loader = DataLoader(
                MRIDataset(patient_pairs),
                batch_size=4,
                shuffle=False
            )

            tp = 0
            predicted_pixels = 0
            target_pixels = 0

            for images, masks in loader:

                images = images.to(device)
                masks = masks.to(device)

                probabilities = torch.sigmoid(model(images))

                predictions = (
                    probabilities >= threshold
                ).float()

                tp += (predictions * masks).sum().item()

                predicted_pixels += predictions.sum().item()
                target_pixels += masks.sum().item()

            dice = (2 * tp + 1e-8) / (
                predicted_pixels + target_pixels + 1e-8
            )

            patient_scores.append(dice)

            total_tp += tp
            total_predicted += predicted_pixels
            total_target += target_pixels

            print(f"{patient} | Dice: {dice:.4f}")

    dice = (2 * total_tp + 1e-8) / (
        total_predicted + total_target + 1e-8
    )

    iou = total_tp / max(
        total_predicted + total_target - total_tp, 1
    )

    precision = total_tp / max(total_predicted, 1)
    recall = total_tp / max(total_target, 1)

    print("\n--- FINAL TEST RESULTS ---")

    print(f"Global Dice:       {dice:.4f}")
    print(f"Mean patient Dice: {mean(patient_scores):.4f}")
    print(f"IoU:               {iou:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"Best patient:      {max(patient_scores):.4f}")
    print(f"Worst patient:     {min(patient_scores):.4f}")


if __name__ == "__main__":
    main()