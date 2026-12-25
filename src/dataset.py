import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path
import random
from torch.utils.data import DataLoader

DATASET_PATH = (
    Path.home()
    / ".cache/kagglehub/datasets/mateuszbuda/lgg-mri-segmentation/versions/2/kaggle_3m"
)


def find_pairs(dataset_path):
    pairs = []

    for patient in sorted(dataset_path.iterdir()):
        if not patient.is_dir():
            continue

        for image_path in sorted(patient.glob("*.tif")):
            if image_path.stem.endswith("_mask"):
                continue

            mask_path = image_path.with_name(
                f"{image_path.stem}_mask.tif"
            )

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            pairs.append((image_path, mask_path))

    return pairs

def split_pairs(pairs, seed=42):
    patients = sorted({image.parent.name for image, mask in pairs})

    random.Random(seed).shuffle(patients)

    train_end = int(len(patients) * 0.70)
    val_end = train_end + int(len(patients) * 0.15)

    groups = {
        "train": set(patients[:train_end]),
        "val": set(patients[train_end:val_end]),
        "test": set(patients[val_end:])
    }

    return {
        name: [
            pair for pair in pairs
            if pair[0].parent.name in group
        ]
        for name, group in groups.items()
    }

class MRIDataset(Dataset):

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Failed to load sample: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = (torch.from_numpy(mask) > 0).float().unsqueeze(0)

        return image, mask

def create_dataloaders(splits, batch_size=4):
    return {
        name: DataLoader(
            MRIDataset(pairs),
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=0
        )
        for name, pairs in splits.items()
    }


if __name__ == "__main__":
    pairs = find_pairs(DATASET_PATH)

    patients = {image.parent.name for image, mask in pairs}

    print("Total patients:", len(patients))
    print("Total image-mask pairs:", len(pairs))
    print("First pair:", pairs[0])
    dataset = MRIDataset(pairs)

    image, mask = dataset[0]

    print("Image tensor:", image.shape)
    print("Mask tensor:", mask.shape)
    print("Image dtype:", image.dtype)
    print("Mask values:", torch.unique(mask))
    splits = split_pairs(pairs)

    for name, subset in splits.items():
        patient_count = len({image.parent.name for image, mask in subset})

        print(
            f"{name}: {patient_count} patients, "
            f"{len(subset)} slices"
        )

    loaders = create_dataloaders(splits)

    images, masks = next(iter(loaders["train"]))

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    images = images.to(device)
    masks = masks.to(device)

    print("Image batch:", images.shape)
    print("Mask batch:", masks.shape)
    print("Device:", images.device)
