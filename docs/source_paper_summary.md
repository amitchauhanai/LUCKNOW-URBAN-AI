# Supplied Source Paper Summary

Source: Virendra Kumar and Vijay Kumar Singh Rathore, "Urban Spatial Growth and Landuse Change Detection Analysis of Aligarh City, Uttar Pradesh, India Using High Resolution Remote Sensing Data, Geographical Information System (GIS) and Global Positioning System (GPS) Techniques," International Journal of Engineering Technologies and Management Research, 2016. DOI: 10.29121/ijetmr.v3.i9.2016.582.

## How This Paper Supports the Lucknow Study

The paper provides a Uttar Pradesh-based remote sensing and GIS precedent for urban growth analysis. It used Survey of India topographic data, multi-date IKONOS imagery, ArcGIS, and GPS field information to quantify urban expansion and land transformation.

## Key Ideas Adapted

- Use multi-temporal high-resolution imagery for urban growth monitoring.
- Compare historic and recent maps to measure built-up expansion.
- Calculate land-use area in hectares.
- Prepare land transformation tables between dates.
- Use GIS overlay to identify conversion from non-urban classes to built-up land.
- Treat water bodies, vegetation/orchard/open land, and agricultural areas as planning-sensitive classes.
- Connect results to urban development authorities and sustainable land-use planning.

## Extension in LUCKNOW-URBAN-AI

The supplied paper relies on manual GIS interpretation and vector overlay. LUCKNOW-URBAN-AI keeps the same planning outputs but automates the mapping stage with SegFormer-B5 semantic segmentation, adds benchmark comparison with U-Net, DeepLabV3+, and Mask2Former, and exports reproducible validation metrics such as IoU, mIoU, precision, recall, F1 score, and confusion matrices.

## Growth Formulas Used

```text
percentage_area = class_area_ha / total_area_ha * 100
area_change_ha = later_area_ha - earlier_area_ha
annual_growth_ha = area_change_ha / year_interval
percentage_change = area_change_ha / earlier_area_ha * 100
```
