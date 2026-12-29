"""The two segmentation architectures (paper Section 3.6)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEVICE, N_CLASSES


class _Block(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch normalization and LeakyReLU."""

    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.01, inplace=True))


class UNet(nn.Module):
    """2D U-Net (Ronneberger et al., 2015): five resolution levels, 32-512 channels, batch normalization."""

    def __init__(self, channels=(32, 64, 128, 256, 512), n_classes=N_CLASSES):
        super().__init__()
        self.enc, c = nn.ModuleList(), 1
        for o in channels:
            self.enc.append(_Block(c, o))
            c = o
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for o in reversed(channels[:-1]):
            self.up.append(nn.ConvTranspose2d(c, o, 2, stride=2))
            self.dec.append(_Block(2 * o, o))
            c = o
        self.head = nn.Conv2d(c, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.enc) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.head(x)


def make_model(arch):
    """'unet' or 'nnunet' (the 2D nnU-Net architecture, PlainConvUNet, trained in our own loop)."""
    if arch == "unet":
        return UNet().to(DEVICE)
    if arch == "nnunet":
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        return PlainConvUNet(input_channels=1, n_stages=5, features_per_stage=[32, 64, 128, 256, 512],
                             conv_op=nn.Conv2d, kernel_sizes=3, strides=[1, 2, 2, 2, 2], n_conv_per_stage=2,
                             num_classes=N_CLASSES, n_conv_per_stage_decoder=2, conv_bias=True,
                             norm_op=nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
                             nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
                             deep_supervision=False).to(DEVICE)
    raise ValueError(f"unknown architecture {arch!r}")


def load_model(arch, state_dict):
    model = make_model(arch)
    model.load_state_dict(state_dict)
    return model
