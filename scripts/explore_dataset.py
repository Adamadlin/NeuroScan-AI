from pathlib import Path

import cv2
import matplotlib.pyplot as plt

DATASET_PATH = (
    Path.home()
    / ".cache/kagglehub/datasets/mateuszbuda/lgg-mri-segmentation/versions/2/kaggle_3m"
)

patient = DATASET_PATH / "TCGA_CS_4941_19960909"

for mask_path in sorted(patient.glob("*_mask.tif")):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is not None and mask.max() > 0:
        image_path = mask_path.with_name(
            mask_path.name.replace("_mask.tif", ".tif")
        )
        break
else:
    raise RuntimeError("No non-empty mask found")

image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image)
axes[0].set_title("Original MRI")

axes[1].imshow(mask, cmap="gray")
axes[1].set_title("Ground Truth Mask")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("mri_preview.png", dpi=150)