import torch
import torch.nn as nn


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

class Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)

        self.pool = nn.MaxPool2d(kernel_size=2)

        self.bottleneck = DoubleConv(128, 256)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        bottleneck = self.bottleneck(self.pool(e3))

        return bottleneck, (e1, e2, e3)

class UpBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels * 2, out_channels
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat((x, skip), dim=1)

        return self.conv(x)


class Decoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.dec3 = UpBlock(256, 128)
        self.dec2 = UpBlock(128, 64)
        self.dec1 = UpBlock(64, 32)

    def forward(self, x, skips):
        e1, e2, e3 = skips

        x = self.dec3(x, e3)
        x = self.dec2(x, e2)
        x = self.dec1(x, e1)

        return x

class UNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = Encoder()
        self.decoder = Decoder()

        self.head = nn.Conv2d(
            in_channels=32,
            out_channels=1,
            kernel_size=1
        )

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        x = self.decoder(bottleneck, skips)

        return self.head(x)
 

if __name__ == "__main__":
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    block = DoubleConv(3, 32).to(device)

    x = torch.randn(1, 3, 256, 256, device=device)

    with torch.no_grad():
        output = block(x)

    print("Input:", x.shape)
    print("Output:", output.shape)
    print("Device:", output.device)

    encoder = Encoder().to(device)
    encoder.eval()

    with torch.no_grad():
        bottleneck, skips = encoder(x)

    for i, feature in enumerate(skips, start=1):
        print(f"Encoder {i}:", feature.shape)

    print("Bottleneck:", bottleneck.shape)

    decoder = Decoder().to(device)
    decoder.eval()

    with torch.no_grad():
        decoded = decoder(bottleneck, skips)

    print("Decoder output:", decoded.shape)

    model = UNet().to(device)
    model.eval()

    with torch.no_grad():
        logits = model(x)
        probabilities = torch.sigmoid(logits)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Model output:", logits.shape)
    print("Trainable parameters:", f"{parameters:,}")
    print("Probability min:", probabilities.min().item())
    print("Probability max:", probabilities.max().item())