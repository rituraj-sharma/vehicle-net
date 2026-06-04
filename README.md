# Memory-Constrained Vehicle Image Classification

5-class vehicle classifier (Bus, Truck, Car, Bike, None) using **pure transfer learning** on lightweight pretrained backbones. All backbone parameters are frozen; only the classifier head is trained.

## Classes

| Index | Label  |
|-------|--------|
| 0     | Bus    |
| 1     | Truck  |
| 2     | Car    |
| 3     | Bike   |
| 4     | None   |

## Supported Models

| Model              | Key         |
|--------------------|-------------|
| MobileNetV3 Small  | `mobilenet_v3_small` |
| EfficientNet-B0    | `efficientnet_b0`    |
| SqueezeNet 1.0     | `squeezenet`         |
| ShuffleNet V2 x1.0 | `shufflenet_v2`      |

## Project Structure

```
.
├── models/
│   ├── __init__.py          # Model registry
│   ├── mobilenet_v3.py
│   ├── efficientnet.py
│   ├── squeezenet.py
│   └── shufflenet_v2.py
├── data/
│   ├── prepare.py           # Dataset preparation script
│   ├── train/
│   ├── val/
│   └── test/
├── saved_models/            # Best checkpoints + INT8 quantized models
├── results/
│   ├── train_results.json   # Training results per run (keyed by timestamp)
│   └── test_results.json    # Evaluation results per model
├── train.py
├── evaluate.py
└── vehicle_classifier.py    # Inference interface
```

Expected folder names: `0_bus`, `1_truck`, `2_car`, `3_bike`, `4_none`

## Training

Trains one or more models sequentially. For each model, the best validation checkpoint and its INT8 quantized copy are saved under `saved_models/`.

```bash
# Train all models (default: mobilenet_v3_small, efficientnet_b0, squeezenet)
python train.py

# Train specific models
python train.py --models mobilenet_v3_small efficientnet_b0

# Custom hyperparameters
python train.py --models squeezenet --epochs 15 --lr 5e-4 --batch_size 64
```

### Training Arguments

| Argument           | Default                          | Description                        |
|--------------------|----------------------------------|------------------------------------|
| `--models`         | `mobilenet_v3_small efficientnet_b0 squeezenet` | Models to train   |
| `--data_dir`       | *(hardcoded path)*               | Root data directory (train/val/test subdirs) |
| `--epochs`         | `30`                             | Number of training epochs          |
| `--batch_size`     | `32`                             | Batch size                         |
| `--lr`             | `0.0001`                         | Learning rate                      |
| `--saved_model_dir`| `saved_models`                   | Directory to save model checkpoints |
| `--results_dir`    | `results`                        | Directory to save result JSON files |

### Saved Model Naming

```
saved_models/<model>_ep<epochs>_bs<batch_size>_lr<lr>_best.pth
saved_models/<model>_ep<epochs>_bs<batch_size>_lr<lr>_best_quantize8.pth
```

### Training Results (`results/train_results.json`)

Results are appended per run under a timestamp key:

```json
{
  "2025-06-01T12:00:00": {
    "mobilenet_v3_small": {
      "hyperparameters": { "lr": 0.0001, "epochs": 30, "batch_size": 32 },
      "epoch_logs": [{ "epoch": 1, "train_loss": ..., "train_acc": ..., "val_loss": ..., "val_acc": ... }],
      "best_val_acc": 0.95,
      "model_size_mb": 5.8,
      "saved_path": "saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best.pth",
      "quantized_size_mb": 1.8,
      "quantized_path": "saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best_quantize8.pth"
    }
  }
}
```

## Quantizing an Existing Model

To quantize an already-saved checkpoint without retraining:

```python
from train import quantize_model
quantize_model("mobilenet_v3_small", "saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best.pth")
```

## Evaluation

Evaluates a model on the test set and saves results to `results/test_results.json` under the model filename as key.

```bash
python evaluate.py --model_path saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best.pth

# Evaluate quantized model
python evaluate.py --model_path saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best_quantize8.pth
```

### Evaluation Results (`results/test_results.json`)

```json
{
  "mobilenet_v3_small_ep30_bs32_lr0.0001_best": {
    "2025-06-01T13:00:00": {
      "model_path": "saved_models/...",
      "per_class": {
        "0_bus":   { "correct": 90, "total": 100, "accuracy": 0.9 },
        "2_car":   { "correct": 95, "total": 100, "accuracy": 0.95 }
      },
      "overall_correct": 470,
      "overall_total": 500,
      "overall_accuracy": 0.94
    }
  }
}
```

## Inference

```python
from vehicle_classifier import VehicleClassifier, CLASS_IDX

# Standard model
clf = VehicleClassifier("saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best.pth")

# Quantized model (automatically applies INT8 quantization before loading weights)
clf = VehicleClassifier("saved_models/mobilenet_v3_small_ep30_bs32_lr0.0001_best_quantize8.pth")

idx = clf.predict("image.jpg")
print(f"Predicted: {CLASS_IDX[idx]}")
```

## Adding a New Model

1. Create `models/your_model.py` with a `get_your_model(num_classes)` function
2. Register it in `models/__init__.py`:
   ```python
   from .your_model import get_your_model
   MODEL_REGISTRY["your_model"] = get_your_model
   ```
3. Add it to the `--models` choices in `train.py`
4. Add model detection in `VehicleClassifier.__init__` in `vehicle_classifier.py`
5. Run: `python train.py --models your_model`
