"""
Usage:
    python train.py # trains all 3 models
    python train.py --models mobilenet_v3_small efficientnet_b0 --epochs 20
    python train.py --models squeezenet --epochs 15 --lr 5e-4
"""

import argparse, os, torch, json
import torch.nn as nn
from datetime import datetime
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder
from models import get_model

# --------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.4),
])

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# --------------------------------------------------
def get_loaders(data_dir, batch_size):
    train_ds = ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds   = ImageFolder(os.path.join(data_dir, "val"),   transform=val_tf)
    print("Class mapping:", train_ds.class_to_idx)  # verify matches CLASS_IDX
    return (DataLoader(train_ds, batch_size, shuffle=True,  num_workers=2),
            DataLoader(val_ds,   batch_size, shuffle=False, num_workers=2))


def set_backbone_grad(model, requires_grad: bool):
    # "classifier" covers mobilenet/efficientnet; "fc" covers shufflenet_v2
    HEAD_NAMES = ("classifier", "fc")
    for name, param in model.named_parameters():
        if not any(h in name for h in HEAD_NAMES):
            param.requires_grad = requires_grad


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, n = 0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out  = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct    += out.argmax(1).eq(y).sum().item()
            n          += x.size(0)
    return total_loss / n, correct / n


def quantize_model(model_name, model_path):
    """Load a saved checkpoint and save an INT8 dynamically quantized copy next to it."""
    quant_path = model_path.replace(".pth", "_quantize8.pth")
    base_model  = get_model(model_name)
    base_model.load_state_dict(torch.load(model_path, map_location="cpu"))
    base_model.eval()
    quant_model = torch.quantization.quantize_dynamic(base_model, {nn.Linear}, dtype=torch.qint8)
    torch.save(quant_model.state_dict(), quant_path)
    quant_size_mb = os.path.getsize(quant_path) / 1024 / 1024
    print(f"Quantized model size: {quant_size_mb:.2f} MB | Saved: {quant_path}")
    return quant_path, quant_size_mb


def train_one(model_name, args, device, train_dl, val_dl):
    model     = get_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Pure transfer learning: freeze backbone (feature extractor), train head (classifier) only
    set_backbone_grad(model, False)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_tag    = f"{model_name}_ep{args.epochs}_bs{args.batch_size}_lr{args.lr}"
    best_path  = os.path.join(args.saved_model_dir, f"{run_tag}_best.pth")
    quant_path = os.path.join(args.saved_model_dir, f"{run_tag}_best_quantize8.pth")

    print(f"\n=== [{model_name}] Pure transfer learning: classifier-only [{args.epochs} epochs] ===")
    best_val  = 0
    epoch_logs = []
    for ep in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_dl, criterion, optimizer, device, train=True)
        vl, va = run_epoch(model, val_dl,   criterion, optimizer, device, train=False)
        scheduler.step()
        print(f"Ep {ep:02d} | train {ta:.3f} | val {va:.3f}")
        epoch_logs.append({"epoch": ep, "train_loss": round(tl, 6), "train_acc": round(ta, 6),
                                        "val_loss":   round(vl, 6), "val_acc":   round(va, 6)})
        if va > best_val:
            best_val = va
            torch.save(model.state_dict(), best_path)

    size_mb = os.path.getsize(best_path) / 1024 / 1024
    print(f"Best val acc: {best_val:.3f} | Model size: {size_mb:.2f} MB | Saved: {best_path}")

    quant_path, quant_size_mb = quantize_model(model_name, best_path)

    return {
        "hyperparameters":   {"lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size},
        "epoch_logs":         epoch_logs,
        "best_val_acc":       round(best_val, 6),
        "model_size_mb":      round(size_mb, 4),
        "saved_path":         best_path,
        "quantized_size_mb":  round(quant_size_mb, 4),
        "quantized_path":     quant_path,
    }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl = get_loaders(args.data_dir, args.batch_size)
    os.makedirs(args.saved_model_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    timestamp   = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    run_results = {}
    for model_name in args.models:
        run_results[model_name] = train_one(model_name, args, device, train_dl, val_dl)

    # Load existing results file or start fresh
    results_path = os.path.join(args.results_dir, "train_results.json")
    all_results  = {}
    if os.path.exists(results_path):
        with open(results_path, "r") as f:
            all_results = json.load(f)
    all_results[timestamp] = run_results
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path} under timestamp '{timestamp}'")

    print("\n=== Summary ===")
    for model_name, res in run_results.items():
        print(f"{model_name:30s} | best val acc: {res['best_val_acc']:.3f} | {res['model_size_mb']:.2f} MB -> {res['saved_path']}")
        print(f"{'':30s} | quantized (INT8)            | {res['quantized_size_mb']:.2f} MB -> {res['quantized_path']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models",     nargs="+", default=["mobilenet_v3_small", "efficientnet_b0", "squeezenet"],
                                    choices=["mobilenet_v3_small", "efficientnet_b0", "squeezenet", "shufflenet_v2"])
    ap.add_argument("--data_dir",   default="./data/train")
    ap.add_argument("--saved_model_dir", default="saved_models")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--epochs",     type=int,   default=30)
    ap.add_argument("--batch_size", type=int,   default=32)
    ap.add_argument("--lr",         type=float, default=0.0001)
    args = ap.parse_args()
    train(args)

    # quantize_model("mobilenet_v3_small", r"saved_models\mobilenet_v3_small_ep20_bs32_lr0.001_best.pth")
