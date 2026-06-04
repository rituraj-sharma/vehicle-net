import torch.nn as nn
from torchvision import models

def get_mobilenet_v3_small(num_classes: int = 5) -> nn.Module:
    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    # model.classifier = nn.Sequential(
    #     nn.Linear(in_features=576, out_features=512,bias=True),
    #     nn.Hardswish(),
    #     nn.Dropout(p=0.2,inplace=True),
    #     nn.Linear(in_features=512, out_features=num_classes)
    # )
    return model

def print_model_architecture():
    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    print(model)

if __name__ == "__main__":
    print_model_architecture()