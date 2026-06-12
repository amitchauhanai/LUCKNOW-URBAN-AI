# LUCKNOW-URBAN-AI Architecture

LUCKNOW-URBAN-AI is a research-to-production workflow for Lucknow urban growth monitoring.

## Core Modules

- Segmentation engine: SegFormer-B5 primary model, with U-Net and DeepLabV3+ baselines.
- Change detection engine: before/after mask differencing, transition matrices, urban expansion, vegetation loss, water shrinkage, road growth, and hotspot grids.
- GIS engine: GeoTIFF mask export, georeferenced area computation, hectare tables, and map-ready rasters.
- Growth analytics: time-series class areas, per-class growth-rate plots, and planning indicators.
- Publication layer: confusion matrix, statistical tables, color maps, overlays, and IEEE paper template.

## End-to-End Pipeline

1. Acquire and preprocess multi-temporal imagery.
2. Coregister all scenes to a common CRS and Lucknow boundary.
3. Tile scenes into fixed-size chips while preserving geospatial metadata.
4. Annotate masks with IDs 0-5.
5. Train SegFormer-B5 and baselines with augmentation.
6. Validate using pixel accuracy, precision, recall, F1, IoU, and mIoU.
7. Infer full-scene segmentation maps.
8. Export raw masks, color maps, overlays, and GIS-compatible GeoTIFFs.
9. Calculate per-class area in hectares.
10. Compare dates to generate urban growth, LULC change, vegetation loss, water shrinkage, and development hotspot maps.

## Link to Supplied GIS Paper

The supplied Aligarh paper by Kumar and Rathore (2016) is treated as the baseline GIS study design. Its main workflow was multi-temporal high-resolution image interpretation, topographic-map comparison, GPS-supported ground validation, ArcGIS overlay, and hectare-based urban growth statistics. LUCKNOW-URBAN-AI keeps the same GIS outputs but automates map production through SegFormer-B5 semantic segmentation and reproducible PyTorch evaluation.
