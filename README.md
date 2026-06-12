# LUCKNOW-URBAN-AI

Deep learning-based urban growth and LULC change detection for Lucknow, Uttar Pradesh, India, using high-resolution RGB satellite imagery and semantic segmentation.

Target classes:

| ID | Class |
|---:|---|
| 0 | Background |
| 1 | Building |
| 2 | Road |
| 3 | Water Body |
| 4 | Vegetation |
| 5 | Bare Land |

## Project Architecture

```text
Dataset/
├── raw_geotiffs/                 # original multi-temporal scenes
├── images/                       # RGB training tiles
└── masks/                        # single-channel annotation masks
src/
├── tiling.py                     # GeoTIFF tiling
├── dataset.py                    # PyTorch dataset and augmentation
├── models.py                     # SegFormer-B5, U-Net, DeepLabV3+
├── train.py                      # training and validation loop
├── eval.py                       # metrics and confusion matrix
├── predict.py                    # inference, color masks, GeoTIFF export
├── change_detection.py           # urban growth and LULC transition analysis
├── gis.py                        # hectare calculations and raster export
└── visualization.py              # maps, overlays, time-series, growth graphs
docs/
├── architecture.md
├── annotation_strategy.md
└── methodology.md
paper/
└── IEEE_template.tex
outputs/
└── generated maps, tables, and figures
```

## Dataset Preparation Workflow

1. Acquire cloud-free high-resolution RGB satellite imagery for Lucknow for multiple dates.
2. Orthorectify, coregister, and crop all dates to a common Lucknow boundary.
3. Tile each GeoTIFF into 512 x 512 patches with overlap.
4. Annotate masks with class IDs 0-5 using QGIS, CVAT, Label Studio, or ArcGIS Pro.
5. Split tiles into train/validation/test sets by geography or date to avoid spatial leakage.
6. Train SegFormer-B5 as the primary model and compare against U-Net, DeepLabV3+, and Mask2Former.
7. Run inference on each date, export maps, compute area statistics, and perform change detection.

## Source Paper Used

This project uses the supplied paper by Kumar and Rathore (2016), *Urban Spatial Growth and Landuse Change Detection Analysis of Aligarh City, Uttar Pradesh, India Using High Resolution Remote Sensing Data, GIS and GPS Techniques*, as a traditional remote-sensing/GIS reference model.

The paper is useful for this Lucknow study because it demonstrates a Uttar Pradesh urban-growth workflow based on multi-temporal high-resolution imagery, topographic map comparison, GIS overlay analysis, GPS-supported ground truth, built-up growth calculation in hectares, land transformation tables, and planning-oriented interpretation of agricultural land, water body, and open-space conversion.

LUCKNOW-URBAN-AI extends that GIS approach by replacing manual visual interpretation with deep semantic segmentation, automated change detection, reproducible validation metrics, and GIS-ready AI outputs.

Tile GeoTIFF imagery:

```bash
python -c "from src.tiling import tile_raster; tile_raster('Dataset/raw_geotiffs/lucknow_2025.tif', 'Dataset/images_2025', 512, 512, overlap=64)"
```

## Training

Primary SegFormer-B5 experiment:

```bash
python src/train.py \
  --images Dataset/images \
  --masks Dataset/masks \
  --architecture segformer-b5 \
  --epochs 80 \
  --batch-size 2 \
  --lr 6e-5 \
  --save-dir experiments/segformer_b5
```

Baselines:

```bash
python src/train.py --images Dataset/images --masks Dataset/masks --architecture unet --epochs 80 --save-dir experiments/unet
python src/train.py --images Dataset/images --masks Dataset/masks --architecture deeplabv3+ --epochs 80 --save-dir experiments/deeplabv3plus
```

Mask2Former is included as the research comparison target, but it requires the official Detectron2/Mask2Former stack. Keep it as a separate environment for reproducibility.

## Evaluation Metrics

```bash
python src/eval.py \
  --model experiments/segformer_b5/best.pth \
  --images Dataset/test/images \
  --masks Dataset/test/masks \
  --out-dir outputs/evaluation
```

Outputs include pixel accuracy, precision, recall, F1 score, IoU, mIoU, `class_metrics.csv`, and `confusion_matrix.csv`.

## Inference and GIS Export

```bash
python src/predict.py \
  --model experiments/segformer_b5/best.pth \
  --image Dataset/4:20:2025.jpg \
  --out outputs/2025_mask.png \
  --color-out outputs/2025_segmentation_map.png \
  --overlay-out outputs/2025_overlay.png \
  --area-csv outputs/2025_area.csv \
  --pixel-area 100
```

For georeferenced GeoTIFF inputs, add:

```bash
--geotiff-out outputs/2025_mask.tif
```

## Urban Growth and Change Detection

```bash
python src/change_detection.py \
  --before-mask outputs/2015_mask.png \
  --after-mask outputs/2025_mask.png \
  --out-dir outputs/change_2015_2025 \
  --pixel-area 100
```

Generated outputs:

- Building segmentation map
- Road segmentation map
- Water body segmentation map
- Vegetation map
- Urban growth map
- LULC change detection map
- Development hotspot map
- Transition matrix
- Per-class area statistics in hectares

The growth-statistics logic follows the GIS convention used in the supplied Aligarh paper:

```text
percentage_area = class_area_ha / total_area_ha * 100
area_change_ha = later_area_ha - earlier_area_ha
annual_growth_ha = area_change_ha / year_interval
percentage_change = area_change_ha / earlier_area_ha * 100
```

## Growth-Rate Graph for All Classes

Use the existing time-series CSV or create one with `src/temporal_analysis.py`, then plot all class growth rates:

```bash
python src/visualization.py \
  --csv outputs/growth_timeseries.csv \
  --growth-rate outputs/all_class_growth_rate.png \
  --static outputs/all_class_area_timeseries.png \
  --interactive outputs/growth_interactive.html
```

## LUCKNOW-URBAN-AI Framework

LUCKNOW-URBAN-AI combines five modules:

1. SegFormer-B5 semantic segmentation for fine-grained built-up, road, water, vegetation, and bare-land maps.
2. A multi-temporal change-detection layer that converts per-date masks into transition matrices and urban expansion maps.
3. GIS analysis for GeoTIFF export, hectare-level statistics, and map-ready rasters.
4. Urban growth prediction using class-wise historical area trends and hotspot grids.
5. Smart city monitoring dashboards built from segmentation maps, growth rates, vegetation loss, and water shrinkage indicators.

It is more advanced than traditional GIS-only urban growth studies because it does not rely solely on manual digitization or index thresholds. The framework learns spatial context, separates visually similar urban classes, produces repeatable pixel-level maps, quantifies uncertainty through validation metrics, and feeds GIS statistics directly into change analysis and planning outputs.

Target research performance is mIoU greater than 85% and F1 score greater than 90%. These targets require carefully annotated data, spatially independent validation, class balancing, and field/GIS verification.

## Docker & API

Build and run the inference API (FastAPI + Uvicorn):

```bash
# build image
docker build -t lucknow-urban-ai:latest .

# run container (exposes port 80)
docker run -p 8000:80 --rm lucknow-urban-ai:latest
```

API endpoint:

- POST `/predict` — multipart/form-data with `file` field (image). Returns JSON with `areas_ha` and `mask_base64` (PNG bytes, base64 encoded).

Use the API for quick inference from other services or to integrate into a dashboard.

