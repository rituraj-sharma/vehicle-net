import torch.nn as nn
from torchvision import models

def get_shufflenet_v2(num_classes: int = 5) -> nn.Module:
    model = models.shufflenet_v2_x1_0(weights="IMAGENET1K_V1")
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def print_model_architecture():
    model = models.shufflenet_v2_x1_0(weights="IMAGENET1K_V1")
    print(model)

if __name__ == "__main__":
    print_model_architecture()