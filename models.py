"""The baseline CNN and the pretrained ResNet18."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from config import CLASSES


def conv_block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),                 # height and width become 2 times smaller
    )


class SmallCNN(nn.Module):
    """Baseline trained from scratch. Input 3x224x224, output 6 scores (logits)."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),           # 32 x 112 x 112
            conv_block(32, 64),          # 64 x 56 x 56
            conv_block(64, 128),         # 128 x 28 x 28
            conv_block(128, 256),        # 256 x 14 x 14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)   # 256 x 1 x 1: average of each channel
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x)


def build_model(name, pretrained=True):
    if name == "small_cnn":
        return SmallCNN(len(CLASSES))
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    if name == "resnet18_frozen":
        for parameter in model.parameters():
            parameter.requires_grad = False      # these weights will not be updated
    # Replace the ImageNet layer (1000 classes) with a new one for 6 classes
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model
