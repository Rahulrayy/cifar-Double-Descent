import torch
from models.resnet import get_resnet18_cifar

model = get_resnet18_cifar()
x = torch.randn(4, 3, 32, 32)  # batch of 4 CIFAR images
out = model(x)
print(out.shape)  # should be torch.Size([4, 10])