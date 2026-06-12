"""
Compute per-class area time series from dated images and plot growth rates.

Usage example:
  conda activate amitchauhanai
  python src/temporal_analysis.py --images dataset/images --model lucknow_segformer_10ep.pth \
      --pixel-area 100 --out outputs/growth.png

The script expects filenames containing dates (mm:dd:yyyy, mm-dd-yyyy, yyyy-mm-dd, mmddyyyy).
If no date is found it falls back to file modification time.
"""
import argparse
from pathlib import Path
import re
from datetime import datetime
import numpy as np
import cv2
import os
import csv

import torch
import matplotlib.pyplot as plt

from config import CLASS_NAMES


def parse_date_from_name(name):
    # patterns and formats to try
    patterns = [r"(\d{1,2}[:\-]\d{1,2}[:\-]\d{4})",
                r"(\d{4}[:\-]\d{1,2}[:\-]\d{1,2})",
                r"(\d{8})"]

    fmts = ["%m:%d:%Y", "%m-%d-%Y", "%Y-%m-%d", "%Y%m%d", "%m%d%Y"]

    for pat in patterns:
        m = re.search(pat, name)
        if m:
            s = m.group(1)
            for fmt in fmts:
                try:
                    return datetime.strptime(s, fmt)
                except Exception:
                    continue
    return None


def find_images_with_dates(images_dir, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff")):
    p = Path(images_dir)
    files = [f for f in sorted(p.iterdir()) if f.suffix.lower() in exts]
    items = []
    for f in files:
        dt = parse_date_from_name(f.name)
        if dt is None:
            try:
                dt = datetime.fromtimestamp(f.stat().st_mtime)
            except Exception:
                continue
        items.append((dt, f))
    items.sort(key=lambda x: x[0])
    return items


def load_model(checkpoint_path, device, num_labels=6):
    from transformers import SegformerForSemanticSegmentation

    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b5-finetuned-ade-640-640",
        num_labels=num_labels,
        ignore_mismatched_sizes=True,
    )

    if checkpoint_path and Path(checkpoint_path).exists():
        state = torch.load(checkpoint_path, map_location=device)
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        try:
            model.load_state_dict(state)
        except Exception:
            model_state = model.state_dict()
            for k, v in state.items():
                if k in model_state and hasattr(v, "size") and v.size() == model_state[k].size():
                    model_state[k] = v
            model.load_state_dict(model_state)

    model.to(device)
    model.eval()
    return model


def infer_image(model, image_path, device, target_size=(512, 512)):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    img_resized = cv2.resize(img, target_size)
    inp = img_resized.astype('float32') / 255.0
    inp = torch.tensor(inp).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(pixel_values=inp)
        logits = out.logits
        logits = torch.nn.functional.interpolate(logits, size=target_size, mode='bilinear', align_corners=False)
        pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    if pred.shape != (h, w):
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

    return pred


def compute_area_per_class(mask, pixel_area):
    # pixel_area in square meters per pixel
    areas = {}
    for c in range(0, 6):
        count = int((mask == c).sum())
        areas[c] = count * pixel_area / 10000.0  # hectares
    return areas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--model", default="lucknow_segformer_10ep.pth")
    parser.add_argument("--pixel-area", type=float, default=100.0, help="area in square meters per pixel (default 100)")
    parser.add_argument("--out", default="outputs/growth.png")
    parser.add_argument("--csv", default="outputs/growth_timeseries.csv")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    items = find_images_with_dates(args.images)
    if len(items) == 0:
        print("No images found in", args.images)
        return

    device = torch.device(args.device)
    model = load_model(args.model, device)

    times = []
    series = {c: [] for c in range(6)}

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    for dt, fpath in items:
        print("Processing", fpath.name, "->", dt.date())
        pred = infer_image(model, fpath, device)
        areas = compute_area_per_class(pred, args.pixel_area)
        times.append(dt.date())
        for c in range(6):
            series[c].append(areas[c])

    # save csv
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        header = ['date'] + [f'class_{c}_ha' for c in range(6)]
        writer.writerow(header)
        for i, dt in enumerate(times):
            row = [dt.isoformat()] + [series[c][i] for c in range(6)]
            writer.writerow(row)

    # plot
    plt.figure(figsize=(10, 6))
    for c in range(6):
        plt.plot(times, series[c], marker='o', label=f'{CLASS_NAMES[c]}')

    plt.xlabel('Date')
    plt.ylabel('Area (ha)')
    plt.title('Per-class area over time')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print('Saved plot to', args.out)
    print('Saved timeseries to', csv_path)


if __name__ == '__main__':
    main()
