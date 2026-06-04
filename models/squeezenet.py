import torch.nn as nn
from torchvision import models

def get_squeezenet(num_classes: int = 5) -> nn.Module:
    model = models.squeezenet1_1(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
    model.num_classes = num_classes
    return model

def print_model_architecture():
    model = models.squeezenet1_1(weights="IMAGENET1K_V1")
    print(model)

if __name__ == "__main__":
    print_model_architecture()