from .mobilenet_v3 import get_mobilenet_v3_small
from .efficientnet import get_efficientnet_b0
from .squeezenet import get_squeezenet
from .shufflenet_v2 import get_shufflenet_v2

# Registry: add new models here
MODEL_REGISTRY = {
    "mobilenet_v3_small": get_mobilenet_v3_small,
    "efficientnet_b0": get_efficientnet_b0,
    "squeezenet": get_squeezenet,
    "shufflenet_v2": get_shufflenet_v2,
}

def get_model(name: str, num_classes: int = 5):
    assert name in MODEL_REGISTRY, f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY)}"
    return MODEL_REGISTRY[name](num_classes)
