"""
Usage:
    python evaluate.py --model_path student_model.pth --test_dir ./data/test
    python evaluate.py --model_path saved_models/mobilenet_v3_small_ep20_bs32_lr0.001_best.pth
"""

import os, argparse, json
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from vehicle_classifier import VehicleClassifier, CLASS_IDX

# Inverse map: label name -> index
LABEL_TO_IDX = {
    "0_bus": 0,
    "1_truck": 1,
    "2_car": 2,
    "3_bike": 3,
    "4_none": 4
}


def evaluate(classifier, test_dir: str):
    correct, total = 0, 0
    per_class = defaultdict(lambda: {"correct": 0, "total": 0})

    for label, idx in LABEL_TO_IDX.items():
        class_dir = Path(test_dir) / label
        if not class_dir.exists():
            print(f"not exist: {class_dir}")
            continue
        images = list(class_dir.glob("*"))
        for img in images:
            pred = classifier.predict(str(img))
            per_class[label]["total"]   += 1
            per_class[label]["correct"] += int(pred == idx)
            total   += 1
            correct += int(pred == idx)

    # Per-class accuracy
    print(f"\n{'Class':<8} {'Correct':>8} {'Total':>8} {'Acc':>8}")
    print("-" * 36)
    per_class_results = {}
    for label in LABEL_TO_IDX.keys():
        if per_class[label]["total"] == 0:
            continue
        c, t = per_class[label]["correct"], per_class[label]["total"]
        print(f"{label:<8} {c:>8} {t:>8} {c/t:>8.3f}")
        per_class_results[label] = {"correct": c, "total": t, "accuracy": round(c / t, 6)}

    print("-" * 36)
    overall_acc = correct / total
    print(f"{'Overall':<8} {correct:>8} {total:>8} {overall_acc:>8.3f}")

    return {
        "per_class":      per_class_results,
        "overall_correct": correct,
        "overall_total":   total,
        "overall_accuracy": round(overall_acc, 6),
    }


def save_results(results: dict, model_path: str, results_dir: str):
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, "test_results.json")

    all_results = {}
    if os.path.exists(results_file):
        with open(results_file, "r") as f:
            all_results = json.load(f)

    model_name = Path(model_path).stem
    if model_name not in all_results:
        all_results[model_name] = {}

    timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
    all_results[model_name][timestamp] = {
        "model_path": model_path,
        **results,
    }

    with open(results_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_file} under model '{model_name}'")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path",  default="student_model.pth")
    ap.add_argument("--test_dir",    default="./data/test")
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    classifier = VehicleClassifier(model_path=args.model_path)
    results    = evaluate(classifier, args.test_dir)
    save_results(results, args.model_path, args.results_dir)
