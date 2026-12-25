import json
import shutil

import numpy as np
import onnxruntime as ort

from dataset import (
    DATASET_PATH,
    find_pairs,
    split_pairs,
    MRIDataset
)


def main():
    session = ort.InferenceSession(
        "artifacts/neuroscan.onnx",
        providers=["CPUExecutionProvider"]
    )

    with open("artifacts/metadata.json") as file:
        metadata = json.load(file)

    pairs = find_pairs(DATASET_PATH)
    splits = split_pairs(pairs)

    dataset = MRIDataset(splits["val"])

    inputs = []
    outputs = []
    sample_ids = []

    counts = {True: 0, False: 0}
    limits = {True: 3, False: 2}
    patients = {True: set(), False: set()}

    for index, (image_path, _) in enumerate(splits["val"]):

        image, mask = dataset[index]

        positive = bool(mask.any())
        patient = image_path.parent.name

        if counts[positive] >= limits[positive]:
            continue

        if patient in patients[positive]:
            continue

        x = image.unsqueeze(0).contiguous().numpy()

        logits = session.run(
            ["logits"],
            {"image": x}
        )[0]

        inputs.append(x)
        outputs.append(logits)
        sample_ids.append(image_path.name)

        if positive and counts[True] == 0:
            shutil.copyfile(
                image_path,
                "artifacts/demo_mri.tif"
            )

        counts[positive] += 1
        patients[positive].add(patient)

        if counts == limits:
            break

    if counts != limits:
        raise RuntimeError("Insufficient reference samples")

    np.savez_compressed(
        "artifacts/parity_reference.npz",
        inputs=np.stack(inputs),
        logits=np.stack(outputs),
        sample_ids=np.array(sample_ids),
        threshold=metadata["threshold"]
    )

    print("Reference samples:", len(inputs))
    print("Positive samples:", counts[True])
    print("Negative samples:", counts[False])
    print("Reference data saved!")
    print("Demo MRI saved!")


if __name__ == "__main__":
    main()