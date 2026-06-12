# Methodology

## Research Objective

The objective is to segment buildings, roads, water bodies, vegetation, and bare land from high-resolution satellite imagery of Lucknow and convert the segmentation outputs into urban growth and LULC change indicators.

## Methodological Reference Paper

The supplied Kumar and Rathore (2016) paper on Aligarh, Uttar Pradesh, is used as the traditional GIS/remote-sensing baseline for this study. Their work used Survey of India topographic mapping, multi-date IKONOS imagery, ArcGIS overlay, GPS ground truth, hectare-based built-up growth estimates, and land transformation tables for 1971, 2004, 2009, and 2014.

For Lucknow, this project preserves the same planning logic: compare multiple dates, compute class area in hectares, measure built-up expansion, identify conversion of vegetation/open/bare/water classes into urban classes, and prepare maps useful for development authorities. The methodological advance is that class maps are generated automatically through semantic segmentation rather than manual digitization alone.

## Model Design

SegFormer-B5 is the primary model because its hierarchical transformer encoder captures local texture and long-range spatial context without requiring positional encodings. U-Net and DeepLabV3+ provide CNN baselines. Mask2Former is recommended as an advanced transformer comparison when Detectron2 infrastructure is available.

## Training Details

- Input size: 512 x 512 RGB tiles.
- Loss: multi-class cross entropy with optional class weights.
- Optimizer: AdamW.
- Scheduler: cosine annealing.
- Augmentation: flips, rotations, scale/shift, brightness/contrast, hue/saturation, and Gaussian noise.
- Metrics: pixel accuracy, precision, recall, F1 score, IoU, and mIoU.

## GIS and Change Analysis

Predicted masks are exported as raw class-id rasters, color maps, overlays, and GeoTIFFs. Area is calculated as:

```text
area_ha = pixel_count * pixel_area_m2 / 10000
```

Change detection compares two classified masks:

- New built-up: non-building to building.
- Vegetation loss: vegetation to any non-vegetation class.
- Water shrinkage: water to any non-water class.
- Road growth: non-road to road.
- Bare land converted: bare land to building or road.

Development hotspots are grid cells with high proportions of new built-up, road growth, or converted bare land.

## Growth Statistics

Following the area-accounting style of Kumar and Rathore (2016), the project reports:

```text
percentage_area = class_area_ha / total_area_ha * 100
area_change_ha = later_area_ha - earlier_area_ha
annual_growth_ha = area_change_ha / number_of_years
percentage_change = area_change_ha / earlier_area_ha * 100
```

These statistics are exported as CSV tables and plotted as publication-quality time-series and growth-rate graphs.
