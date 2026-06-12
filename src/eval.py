import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
from config import CLASS_NAMES, NUM_CLASSES
from dataset import LucknowDataset, build_transforms
from metrics import metrics_from_confusion_matrix, update_confusion_matrix
from models import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained segmentation model.")
    p.add_argument("--model", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--masks", required=True)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--architecture", default="segformer-b5", choices=["segformer-b5", "unet", "deeplabv3+"])
    p.add_argument("--out-dir", default="outputs/evaluation")
    return p.parse_args()


def load_model(path, architecture, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        architecture = checkpoint.get("architecture", architecture)
        state = checkpoint["model_state"]
    else:
        state = checkpoint
    model = build_model(architecture, NUM_CLASSES).to(device)
    model_keys = model.state_dict().keys()
    if state and not any(k.startswith("model.") for k in state.keys()) and any(k.startswith("model.") for k in model_keys):
        state = {f"model.{k}": v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = (args.image_size, args.image_size)

    dataset = LucknowDataset(args.images, args.masks, image_size=image_size, transform=build_transforms(image_size, False))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = load_model(args.model, args.architecture, device)

    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            logits = model(images)
            logits = F.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            hist = update_confusion_matrix(hist, masks.numpy(), preds, NUM_CLASSES)

    metrics = metrics_from_confusion_matrix(hist)
    np.savetxt(out_dir / "confusion_matrix.csv", hist, fmt="%d", delimiter=",")
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["pixel_accuracy", metrics["pixel_accuracy"]])
        writer.writerow(["miou", metrics["miou"]])
        writer.writerow(["macro_f1", metrics["macro_f1"]])

    with open(out_dir / "class_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "iou", "precision", "recall", "f1"])
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([i, name, metrics["iou"][i], metrics["precision"][i], metrics["recall"][i], metrics["f1"][i]])

    print(f"Pixel Accuracy: {metrics['pixel_accuracy']:.4f}")
    print(f"mIoU: {metrics['miou']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Saved evaluation outputs to {out_dir}")


if __name__ == "__main__":
    main()
