# Annotation Strategy

Use polygon annotation in QGIS, ArcGIS Pro, CVAT, or Label Studio. Export masks as single-channel rasters where pixel values are class IDs.

## Class Definitions

- 0 Background: clouds, shadows, outside AOI, uncertain mixed pixels.
- 1 Building: residential, commercial, industrial rooftops and permanent built structures.
- 2 Road: paved roads, highways, major lanes, bridges, and clearly visible paved transport surfaces.
- 3 Water Body: rivers, lakes, ponds, canals, reservoirs, and persistent open water.
- 4 Vegetation: trees, agricultural vegetation, parks, grassland, and dense green cover.
- 5 Bare Land: exposed soil, construction sites, fallow land, sand, dry open ground.

## Quality Rules

- Annotate at native image resolution before resizing.
- Keep class boundaries consistent across dates.
- Use separate validation areas to avoid spatial leakage.
- Mark ambiguous shadow/cloud areas as background.
- Review small roads and narrow water channels at high zoom.
- Use temporal consistency checks: a permanent building should not disappear unless demolition or registration error is verified.

## Recommended Split

- Train: 70% geographically distributed tiles.
- Validation: 15% spatially separate tiles.
- Test: 15% held-out regions or held-out dates.

For publication, report annotator agreement or an expert QA protocol if multiple annotators are involved.
