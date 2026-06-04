import torch.nn as nn
from torchvision import models

def get_efficientnet_b0(num_classes: int = 5) -> nn.Module:
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def print_model_architecture():
    model = models.efficientnet_b0(weights="IMAGENET1K_V1")
    print(model)

if __name__ == "__main__":
    print_model_architecture()