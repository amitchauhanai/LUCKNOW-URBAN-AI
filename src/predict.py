import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(__file__))
from config import CLASS_COLORS, CLASS_NAMES, NUM_CLASSES
from gis import area_by_class_hectares, export_mask_as_geotiff
from models import build_model
from visualization import colorize_mask


def parse_args():
    p = argparse.ArgumentParser(description="Run LUCKNOW-URBAN-AI inference on one RGB image.")
    p.add_argument("--model", required=True, help="Checkpoint path. Supports new checkpoint dicts and legacy state_dict files.")
    p.add_argument("--image", required=True, help="Input RGB image or GeoTIFF.")
    p.add_argument("--out", default="outputs/prediction_mask.png", help="Raw class-id mask path.")
    p.add_argument("--color-out", default="outputs/prediction_color.png", help="Colorized segmentation map path.")
    p.add_argument("--overlay-out", default="outputs/prediction_overlay.png", help="Image/mask overlay path.")
    p.add_argument("--geotiff-out", help="Optional GIS-compatible mask GeoTIFF path.")
    p.add_argument("--area-csv", default="outputs/prediction_area.csv", help="Per-class area table in hectares.")
    p.add_argument("--architecture", default="segformer-b5", choices=["segformer-b5", "unet", "deeplabv3+"])
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--pixel-area", type=float, default=100.0, help="Square meters per pixel for non-georeferenced images.")
    p.add_argument("--alpha", type=float, default=0.45)
    return p.parse_args()


def load_checkpoint_model(path, architecture, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        architecture = checkpoint.get("architecture", architecture)
        state = checkpoint["model_state"]
    else:
        state = checkpoint

    model = build_model(architecture, NUM_CLASSES)
    model_keys = model.state_dict().keys()
    if state and not any(k.startswith("model.") for k in state.keys()) and any(k.startswith("model.") for k in model_keys):
        state = {f"model.{k}": v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def infer_mask(model, image, device, image_size):
    original_hw = image.shape[:2]
    resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.tensor(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        logits = F.interpolate(logits, size=(image_size, image_size), mode="bilinear", align_corners=False)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    return cv2.resize(pred, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST)


def save_area_csv(path, areas):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "area_ha"])
        for class_id, name in enumerate(CLASS_NAMES):
            writer.writerow([class_id, name, areas.get(class_id, 0.0)])


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint_model(args.model, args.architecture, device)
    image = read_rgb(args.image)
    mask = infer_mask(model, image, device, args.image_size)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), mask)

    color = colorize_mask(mask, CLASS_COLORS)
    color_out = Path(args.color_out)
    color_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(color_out), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))

    overlay = (image * (1 - args.alpha) + color * args.alpha).astype(np.uint8)
    overlay_out = Path(args.overlay_out)
    overlay_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(overlay_out), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    if args.geotiff_out:
        export_mask_as_geotiff(mask, args.image, args.geotiff_out)

    areas = area_by_class_hectares(mask, pixel_area_m2=args.pixel_area)
    save_area_csv(args.area_csv, areas)

    for class_id, name in enumerate(CLASS_NAMES):
        print(f"{name}: {areas[class_id]:.2f} ha")
    print(f"Saved raw mask: {out}")
    print(f"Saved color map: {color_out}")
    print(f"Saved overlay: {overlay_out}")


if __name__ == "__main__":
    main()
