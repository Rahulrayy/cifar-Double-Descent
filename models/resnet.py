import torch.nn as nn
from torchvision.models import resnet18


def get_resnet18_cifar(num_classes=10):
    model = resnet18(weights=None)

    # standard resnet expects 224x224  the 7x7 conv + maxpool would  destroy a 32x32 image before the residual blocks even start
    # so  swap it for a 3x3 conv and remove the maxpool entirely
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(512, num_classes)

    return model