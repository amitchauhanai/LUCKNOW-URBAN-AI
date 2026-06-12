from pathlib import Path
import rasterio
import numpy as np


def export_mask_as_geotiff(mask_array, reference_raster_path, out_path, dtype=rasterio.uint8):
    """
    Write a mask (2D numpy) to GeoTIFF using georeference from reference_raster_path.
    """
    ref = Path(reference_raster_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(str(ref)) as src:
        meta = src.meta.copy()
        meta.update({
            'count': 1,
            'dtype': dtype
        })

        # If mask size differs, resample externally before calling this function
        with rasterio.open(str(out), 'w', **meta) as dst:
            dst.write(mask_array.astype(dtype), 1)

    return out


def pixel_area_from_raster(raster_path):
    with rasterio.open(str(raster_path)) as src:
        return abs(src.transform.a * src.transform.e)


def area_by_class_hectares(mask_array, pixel_area_m2=None, reference_raster_path=None, num_classes=6):
    if pixel_area_m2 is None:
        if reference_raster_path is None:
            raise ValueError("Provide pixel_area_m2 or reference_raster_path.")
        pixel_area_m2 = pixel_area_from_raster(reference_raster_path)

    return {
        class_id: float((mask_array == class_id).sum() * pixel_area_m2 / 10000.0)
        for class_id in range(num_classes)
    }


def write_change_geotiff(change_array, reference_raster_path, out_path):
    return export_mask_as_geotiff(change_array.astype(np.uint8), reference_raster_path, out_path, dtype=rasterio.uint8)
