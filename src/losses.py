import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):

    def __init__(self, smooth=1.0, pos_weight=1.0):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                [pos_weight],
                dtype=torch.float32
            )
        )

        self.smooth = smooth

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)

        probabilities = torch.sigmoid(logits)

        dims = (1, 2, 3)

        intersection = (
            probabilities * targets
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1 - dice.mean()

        return bce_loss + dice_loss

if __name__ == "__main__":
    criterion = BCEDiceLoss()

    target = torch.zeros(1, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1

    good_prediction = target * 20 - 10
    bad_prediction = -good_prediction

    print("Good prediction loss:",
          criterion(good_prediction, target).item())

    print("Bad prediction loss:",
          criterion(bad_prediction, target).item())