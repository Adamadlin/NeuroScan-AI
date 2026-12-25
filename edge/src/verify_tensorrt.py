import numpy as np

from inference import TensorRTInference


def main():
    with np.load("artifacts/parity_reference.npz") as reference:

        inputs = reference["inputs"]
        expected_outputs = reference["logits"]
        sample_ids = reference["sample_ids"]
        threshold = float(reference["threshold"].item())

    logit_threshold = np.log(
        threshold / (1 - threshold)
    )

    total_disagreements = 0
    total_pixels = 0

    total_intersection = 0
    total_reference_foreground = 0
    total_tensorrt_foreground = 0

    max_difference = 0.0

    with TensorRTInference(
        "artifacts/neuroscan_fp16.engine"
    ) as model:

        for i, image in enumerate(inputs):

            expected = expected_outputs[i]
            actual = model.predict(image)

            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()

            difference = np.abs(expected - actual)

            max_difference = max(
                max_difference,
                float(difference.max())
            )

            reference_mask = expected >= logit_threshold
            tensorrt_mask = actual >= logit_threshold

            disagreements = np.count_nonzero(
                reference_mask != tensorrt_mask
            )

            intersection = np.count_nonzero(
                reference_mask & tensorrt_mask
            )

            reference_foreground = np.count_nonzero(
                reference_mask
            )

            tensorrt_foreground = np.count_nonzero(
                tensorrt_mask
            )

            total_disagreements += disagreements
            total_pixels += reference_mask.size

            total_intersection += intersection
            total_reference_foreground += reference_foreground
            total_tensorrt_foreground += tensorrt_foreground

            print(f"\nSample {i + 1}: {sample_ids[i]}")
            print(f"Max difference: {difference.max():.6f}")
            print(f"Mean difference: {difference.mean():.6f}")
            print("Mask disagreements:", disagreements)
            print("Reference foreground:", reference_foreground)
            print("TensorRT foreground:", tensorrt_foreground)

    agreement = 1 - total_disagreements / total_pixels

    foreground_dice = (
        2 * total_intersection + 1e-8
    ) / (
        total_reference_foreground
        + total_tensorrt_foreground
        + 1e-8
    )

    print("\n--- TENSORRT PARITY RESULTS ---")
    print("Samples tested:", len(inputs))
    print("Threshold:", threshold)
    print(f"Maximum logit difference: {max_difference:.6f}")
    print("Total mask disagreements:", total_disagreements)
    print(f"Pixel agreement: {agreement * 100:.4f}%")
    print(f"Foreground agreement Dice: {foreground_dice:.6f}")


if __name__ == "__main__":
    main()
