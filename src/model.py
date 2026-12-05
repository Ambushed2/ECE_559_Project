"""A ResNet-18 with four exits.

WHAT AN "EXIT" IS
-----------------
A normal ResNet-18 passes the image through four groups of layers ("stages")
and only then makes a prediction. Here, a small classifier (an "exit head") is
attached after EVERY stage, so the network produces four predictions for each
image: an early, cheap one after stage 1, and progressively later, more
expensive ones, the last being the ordinary full-network prediction.

    image -> stem -> stage 1 -> stage 2 -> stage 3 -> stage 4
                        |          |          |          |
                      head 1     head 2     head 3     head 4
                        |          |          |          |
                     logits 1   logits 2   logits 3   logits 4

Each head is: average the feature map over its height and width (one number
per channel), then one linear layer mapping those numbers to the class scores
("logits"). This is the design in the Sept 24 plan ("pooling plus a linear
classifier after each of its four stages").

At test time an "exit rule" (see routing.py) decides, per image, which of the
four predictions to use. The network itself does not decide anything: it always
computes all four, and we save all four. That is what lets every exit rule be
evaluated afterwards from saved logits without re-running the network.

THE STEM
--------
Dominoes images are 64 x 32 pixels. The standard ImageNet ResNet begins with a
7x7 stride-2 convolution and a max-pool, which shrink the image 4x before the
first stage; on a 32-pixel-wide image that throws away most of the detail. So
by default this uses the usual "CIFAR-style" stem: one 3x3 convolution, no
downsampling. `stem="imagenet"` gives the standard stem for 224-pixel images.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """The standard two-convolution residual block used by ResNet-18.

    Output = relu( F(x) + shortcut(x) ), where F is conv-bn-relu-conv-bn.
    The shortcut is the identity unless the block changes the image size or the
    number of channels, in which case it is a 1x1 convolution that makes the
    shapes match so the two can be added.
    """

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class MultiExitResNet18(nn.Module):
    """ResNet-18 backbone with a linear exit head after each of its 4 stages.

    Arguments
        num_classes: number of output classes (2 for Dominoes).
        stem:        "cifar" (small images) or "imagenet" (224-pixel images).
        width:       channels in stage 1. 64 is the real ResNet-18. Smaller
                     values (e.g. 16) give a much faster network that is only
                     meant for quick tests of the pipeline, not for results.

    forward(x) takes images in [0, 1], shape (batch, 3, H, W), and returns the
    logits of all four exits, shape (batch, 4, num_classes).
    """

    NUM_EXITS = 4

    def __init__(self, num_classes=2, stem="cifar", width=64):
        super().__init__()
        if stem not in ("cifar", "imagenet"):
            raise ValueError(f"stem must be 'cifar' or 'imagenet', got {stem!r}")
        self.num_classes = num_classes

        if stem == "cifar":
            self.stem = nn.Sequential(
                nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv2d(3, width, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(3, stride=2, padding=1),
            )

        # ResNet-18: four stages of two blocks each. Each later stage doubles
        # the channels and (except the first) halves the image height and width.
        widths = [width, 2 * width, 4 * width, 8 * width]
        strides = [1, 2, 2, 2]
        stages, in_channels = [], width
        for w, s in zip(widths, strides):
            stages.append(nn.Sequential(BasicBlock(in_channels, w, s), BasicBlock(w, w, 1)))
            in_channels = w
        self.stages = nn.ModuleList(stages)

        # One exit head per stage: global average pool (done in forward) + linear.
        self.heads = nn.ModuleList([nn.Linear(w, num_classes) for w in widths])

    @staticmethod
    def _normalize(x):
        # Inputs arrive in [0, 1]; shift and scale them to [-1, 1]. A fixed
        # constant is used (not dataset statistics) so there is nothing to fit
        # and nothing that could differ between the train and test sets.
        return (x - 0.5) / 0.5

    def features(self, x, last_stage):
        """Runs the stem and stages 0..last_stage; returns that stage's feature map."""
        h = self.stem(self._normalize(x))
        for stage in self.stages[: last_stage + 1]:
            h = stage(h)
        return h

    def head(self, h, k):
        """Exit head k applied to stage k's feature map: average pool, then linear."""
        return self.heads[k](h.mean(dim=(2, 3)))

    def forward(self, x):
        h = self.stem(self._normalize(x))
        logits = []
        for k, stage in enumerate(self.stages):
            h = stage(h)
            logits.append(self.head(h, k))
        return torch.stack(logits, dim=1)        # (batch, 4, num_classes)
