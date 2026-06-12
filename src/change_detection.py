import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from config import CLASS_NAMES
from gis import area_by_class_hectares, write_change_geotiff
from visualization import colorize_change_map


CHANGE_LABELS = {
    0: "No Change",
    1: "New Built-up",
    2: "Vegetation Loss",
    3: "Water Shrinkage",
    4: "Road Growth",
    5: "Bare Land Converted",
}


def read_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask


def compute_change_map(before_mask, after_mask):
    if before_mask.shape != after_mask.shape:
        after_mask = cv2.resize(after_mask, (before_mask.shape[1], before_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

    change = np.zeros(before_mask.shape, dtype=np.uint8)
    change[(before_mask != 1) & (after_mask == 1)] = 1
    change[(before_mask == 4) & (after_mask != 4)] = 2
    change[(before_mask == 3) & (after_mask != 3)] = 3
    change[(before_mask != 2) & (after_mask == 2)] = 4
    change[(before_mask == 5) & np.isin(after_mask, [1, 2])] = 5
    return change


def transition_matrix(before_mask, after_mask, num_classes=6):
    valid = (before_mask >= 0) & (before_mask < num_classes) & (after_mask >= 0) & (after_mask < num_classes)
    mat = np.bincount(num_classes * before_mask[valid].astype(int) + after_mask[valid].astype(int), minlength=num_classes ** 2)
    return mat.reshape(num_classes, num_classes)


def development_hotspots(change_map, grid_size=128):
    hotspots = np.zeros(change_map.shape, dtype=np.uint8)
    h, w = change_map.shape
    for y in range(0, h, grid_size):
        for x in range(0, w, grid_size):
            block = change_map[y:y + grid_size, x:x + grid_size]
            score = float(((block == 1) | (block == 4) | (block == 5)).mean())
            if score >= 0.20:
                hotspots[y:y + grid_size, x:x + grid_size] = 3
            elif score >= 0.10:
                hotspots[y:y + grid_size, x:x + grid_size] = 2
            elif score >= 0.05:
                hotspots[y:y + grid_size, x:x + grid_size] = 1
    return hotspots


def save_change_stats(path, change_map, pixel_area_m2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["change_id", "change_type", "area_ha"])
        for change_id, label in CHANGE_LABELS.items():
            area = float((change_map == change_id).sum() * pixel_area_m2 / 10000.0)
            writer.writerow([change_id, label, area])


def save_transition_table(path, matrix, pixel_area_m2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["from_class", "to_class", "pixels", "area_ha"])
        for i, from_name in enumerate(CLASS_NAMES):
            for j, to_name in enumerate(CLASS_NAMES):
                writer.writerow([from_name, to_name, int(matrix[i, j]), float(matrix[i, j] * pixel_area_m2 / 10000.0)])


def parse_args():
    p = argparse.ArgumentParser(description="Create urban growth, LULC change, vegetation loss, water shrinkage, and hotspot maps.")
    p.add_argument("--before-mask", required=True)
    p.add_argument("--after-mask", required=True)
    p.add_argument("--out-dir", default="outputs/change_detection")
    p.add_argument("--pixel-area", type=float, default=100.0)
    p.add_argument("--reference-raster", help="Optional GeoTIFF used to export GIS-compatible change rasters.")
    p.add_argument("--grid-size", type=int, default=128)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    before = read_mask(args.before_mask)
    after = read_mask(args.after_mask)
    change = compute_change_map(before, after)
    hotspots = development_hotspots(change, args.grid_size)
    transitions = transition_matrix(before, after)

    cv2.imwrite(str(out_dir / "change_map.png"), change)
    cv2.imwrite(str(out_dir / "change_map_color.png"), cv2.cvtColor(colorize_change_map(change), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "development_hotspots.png"), hotspots)
    save_change_stats(out_dir / "change_statistics.csv", change, args.pixel_area)
    save_transition_table(out_dir / "transition_matrix_area.csv", transitions, args.pixel_area)
    np.savetxt(out_dir / "transition_matrix_pixels.csv", transitions, fmt="%d", delimiter=",")

    before_area = area_by_class_hectares(before, pixel_area_m2=args.pixel_area)
    after_area = area_by_class_hectares(after, pixel_area_m2=args.pixel_area)
    with open(out_dir / "before_after_area.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "before_ha", "after_ha", "change_ha", "change_percent"])
        for i, name in enumerate(CLASS_NAMES):
            delta = after_area[i] - before_area[i]
            pct = 100.0 * delta / before_area[i] if before_area[i] else 0.0
            writer.writerow([i, name, before_area[i], after_area[i], delta, pct])

    if args.reference_raster:
        write_change_geotiff(change, args.reference_raster, out_dir / "change_map.tif")
        write_change_geotiff(hotspots, args.reference_raster, out_dir / "development_hotspots.tif")

    print(f"Saved change detection outputs to {out_dir}")


if __name__ == "__main__":
    main()
