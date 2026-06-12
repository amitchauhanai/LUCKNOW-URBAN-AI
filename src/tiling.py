"""
Tile large GeoTIFFs into smaller RGB tiles and save geospatial metadata for reprojection.

Usage (example):
    python -c "from src.tiling import tile_raster; tile_raster('input.tif','outdir',256,256,overlap=32)"

"""
from pathlib import Path
import math
import rasterio
from rasterio.windows import Window


def tile_raster(raster_path, out_dir, tile_width=512, tile_height=512, overlap=0, prefix='tile'):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.open(raster_path) as src:
        meta = src.meta.copy()
        w = src.width
        h = src.height

        stride_x = tile_width - overlap
        stride_y = tile_height - overlap

        nx = math.ceil((w - overlap) / stride_x)
        ny = math.ceil((h - overlap) / stride_y)

        tiles = []
        idx = 0
        for iy in range(ny):
            for ix in range(nx):
                x = ix * stride_x
                y = iy * stride_y
                win = Window(x, y, tile_width, tile_height).intersection(Window(0, 0, w, h))
                if win.width == 0 or win.height == 0:
                    continue

                out_meta = meta.copy()
                out_meta.update({
                    "height": int(win.height),
                    "width": int(win.width),
                    "transform": rasterio.windows.transform(win, src.transform)
                })

                out_path = out_dir / f"{prefix}_{idx:06d}.tif"
                with rasterio.open(out_path, 'w', **out_meta) as dst:
                    dst.write(src.read(window=win))

                tiles.append((out_path, out_meta))
                idx += 1

        return tiles
