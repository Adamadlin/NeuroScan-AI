import torch

from dataset import DATASET_PATH, find_pairs
from dataset import split_pairs, create_dataloaders
from model import UNet
from losses import BCEDiceLoss
import time
from pathlib import Path
import argparse

def train_one_epoch(
    model, loader, criterion, optimizer,
    device, max_batches=None
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    start = time.perf_counter()

    for step, (images, masks) in enumerate(loader, start=1):

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if step % 50 == 0 or step == len(loader):
            print(
                f"Batch {step}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

        if max_batches is not None and step >= max_batches:
            break

    elapsed = time.perf_counter() - start

    return total_loss / total_samples, elapsed

@torch.no_grad()
def validate(model, loader, criterion, device, threshold=0.5):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    intersection = 0
    predicted_pixels = 0
    target_pixels = 0

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)

        # predictions = (logits >= 0).float()
        predictions = (
        torch.sigmoid(logits) >= threshold
        ).float()

        intersection += (predictions * masks).sum().item()
        predicted_pixels += predictions.sum().item()
        target_pixels += masks.sum().item()

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

    dice = (2 * intersection + 1e-8) / (
        predicted_pixels + target_pixels + 1e-8
    )

    return total_loss / total_samples, dice



def main():
    parser = argparse.ArgumentParser(
        description="NeuroScan AI training pipeline"
    )

    parser.add_argument(
        "--experiment",
        choices=["baseline", "weighted", "finetune"],
        required=True
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("checkpoints_weighted/best.pt")
    )

    args = parser.parse_args()

    configurations = {
        "baseline": {
            "epochs": 10,
            "pos_weight": 1.0,
            "lr": 0.001,
            "threshold": 0.5,
            "directory": "checkpoints"
        },
        "weighted": {
            "epochs": 5,
            "pos_weight": 20.0,
            "lr": 0.001,
            "threshold": 0.5,
            "directory": "checkpoints_weighted"
        },
        "finetune": {
            "epochs": 5,
            "pos_weight": 20.0,
            "lr": 0.0001,
            "threshold": 0.75,
            "directory": "checkpoints_finetuned"
        }
    }

    config = configurations[args.experiment]

    checkpoint_dir = (
        args.output_dir or Path(config["directory"])
    )

    if any(checkpoint_dir.glob("*.pt")):
        raise SystemExit(
            "Checkpoints already exist. "
            "Use --output-dir to select a new directory."
        )

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print("Device:", device)
    print("Experiment:", args.experiment)

    pairs = find_pairs(DATASET_PATH)
    splits = split_pairs(pairs)
    loaders = create_dataloaders(splits)

    model = UNet().to(device)

    if args.experiment == "finetune":
        checkpoint = torch.load(
            args.source,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print("Loaded checkpoint:", args.source)

    criterion = BCEDiceLoss(
        pos_weight=config["pos_weight"]
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"]
    )

    epochs = config["epochs"]
    threshold = config["threshold"]
    best_dice = -1.0

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    start_epoch = (
        0 if args.experiment == "finetune" else 1
    )

    for epoch in range(start_epoch, epochs + 1):

        print(f"\nEpoch {epoch}/{epochs}")

        if epoch > 0:

            train_loss, elapsed = train_one_epoch(
                model,
                loaders["train"],
                criterion,
                optimizer,
                device
            )

            print(f"Training loss: {train_loss:.4f}")
            print(f"Training time: {elapsed:.2f}s")

        val_loss, val_dice = validate(
            model,
            loaders["val"],
            criterion,
            device,
            threshold=threshold
        )

        print(f"Validation loss: {val_loss:.4f}")
        print(f"Validation Dice: {val_dice:.4f}")

        state = {
            "experiment": args.experiment,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_dice": val_dice,
            "threshold": threshold
        }

        torch.save(
            state,
            checkpoint_dir / "last.pt"
        )

        if val_dice > best_dice:

            best_dice = val_dice

            torch.save(
                state,
                checkpoint_dir / "best.pt"
            )

            print("New best model saved!")

    print("\nTraining completed!")
    print(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()