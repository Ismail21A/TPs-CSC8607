
import torch.nn as nn
from torchvision import models

resnet_pretrained = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

cnn_features = nn.Sequential(
    *list(resnet_pretrained.children())[:-2]
)

for param in cnn_features.parameters():
    param.requires_grad = False

