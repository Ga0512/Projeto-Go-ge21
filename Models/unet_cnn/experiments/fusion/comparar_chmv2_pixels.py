#!/usr/bin/env python3
"""Compare the three Colinas CHMv2 rasters at every aligned 0.6 m pixel.

Run from Models in WSL:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/comparar_chmv2_pixels.py

Writes signed pairwise difference GeoTIFFs in metres and one PNG. No model
is loaded; this only reads the three completed CHMv2 outputs.

Use --previews-estilo-original to render the existing RGB and canopy rasters
as three side-by-side PNGs in the layout of chmv2_canopy_height_preview.png.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ambiente  # noqa: F401

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw, ImageFont


gdal.UseExceptions()
MODELS = Path(__file__).resolve().parents[3]
OUT = MODELS.parent / "Data/dados/wv1/colinas_do_sul/fusion/alos20070210_piloto/chmv2_compare_192m"
PATHS = {key: OUT / f"canopy_{key}_0p6m.tif"
         for key in ("hpf", "sfim", "tv_he_2012")}
PAIRS = (("sfim", "hpf"), ("tv_he_2012", "hpf"),
         ("tv_he_2012", "sfim"))
PREVIEW = OUT / "comparacao_canopy_pixel_a_pixel.png"
REPORT = OUT / "diferencas_pixel_a_pixel.json"
HEIGHT_COLORS = ((238, 238, 225), (248, 213, 105), (113, 169, 72),
                 (32, 111, 62), (5, 65, 49))


def read_maps():
    arrays = {}
    reference = None
    for key, path in PATHS.items():
        ds = gdal.Open(str(path))
        if ds is None:
            raise FileNotFoundError(path)
        if ds.RasterCount != 1:
            raise ValueError(f"Expected one height band: {path}")
        arr = ds.ReadAsArray().astype(np.float32)
        geom = (arr.shape, ds.GetProjection(), ds.GetGeoTransform())
        if reference is None:
            reference = geom
        elif (geom[0] != reference[0] or geom[1] != reference[1]
              or not np.allclose(geom[2], reference[2], rtol=0, atol=1e-8)):
            raise ValueError(f"Rasters are not on the same grid: {path}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite heights: {path}")
        arrays[key] = arr
    return arrays, reference


def write_difference(path, values, projection, transform):
    height, width = values.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 1, gdal.GDT_Float32,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3"])
    ds.SetProjection(projection)
    ds.SetGeoTransform(transform)
    band = ds.GetRasterBand(1)
    band.WriteArray(values)
    band.SetDescription("CHMv2 signed height difference (m)")
    ds = None


def palette(values, stops, limits):
    lo, hi = limits
    pos = (np.clip(values, lo, hi) - lo) / (hi - lo) * (len(stops) - 1)
    pos = np.minimum(pos, len(stops) - 1 - 1e-6)
    idx = pos.astype(np.int32)
    frac = (pos - idx)[..., None]
    colors = np.asarray(stops, np.float32)
    return ((1 - frac) * colors[idx] + frac * colors[idx + 1]).astype(np.uint8)


def make_preview(maps, differences):
    panel = 640
    row = 680
    canvas = Image.new("RGB", (panel * 3, row * 2 + 54), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 19)
    small = ImageFont.truetype(font_path, 17)
    difference_colors = ((35, 75, 155), (142, 191, 229), (250, 250, 250),
                         (241, 161, 110), (167, 36, 44))
    for i, key in enumerate(PATHS):
        image = palette(maps[key], HEIGHT_COLORS, (0, 15))
        image = Image.fromarray(image, "RGB").resize((panel, panel),
                                                     Image.Resampling.NEAREST)
        canvas.paste(image, (i * panel, 38))
        draw.text((i * panel + 12, 8), f"CHMv2 {key}: altura por pixel (m)",
                  fill="black", font=font)
    for i, (left, right) in enumerate(PAIRS):
        values = differences[f"{left}_minus_{right}"]
        image = palette(values, difference_colors, (-10, 10))
        image = Image.fromarray(image, "RGB").resize((panel, panel),
                                                     Image.Resampling.NEAREST)
        canvas.paste(image, (i * panel, row + 38))
        draw.text((i * panel + 12, row + 8), f"Diferenca: {left} - {right} (m)",
                  fill="black", font=font)
    draw.text((12, row * 2 + 5),
              "Altura: 0 m claro → 15 m verde escuro. Diferenca: -10 m azul | 0 branco | +10 m vermelho.",
              fill="black", font=small)
    canvas.save(PREVIEW)


def make_original_style_previews(maps, reference):
    names = {"hpf": "HPF", "sfim": "SFIM", "tv_he_2012": "TV He 2012"}
    previews = []
    for key, height in maps.items():
        path = OUT / f"rgb_{key}_0p6m.tif"
        ds = gdal.Open(str(path))
        if ds is None:
            raise FileNotFoundError(path)
        rgb = ds.ReadAsArray()
        geom = (rgb.shape[1:], ds.GetProjection(), ds.GetGeoTransform())
        if (rgb.shape[0] != 3 or geom[0] != reference[0]
                or geom[1] != reference[1]
                or not np.allclose(geom[2], reference[2], rtol=0, atol=1e-8)):
            raise ValueError(f"RGB and canopy grids differ: {path}")

        left = Image.fromarray(np.moveaxis(rgb, 0, 2), "RGB")
        right = Image.fromarray(palette(height, HEIGHT_COLORS, (0, 15)), "RGB")
        # Display enlargement only. The GeoTIFFs retain every original 0.6 m value.
        left = left.resize((1000, 1000), Image.Resampling.NEAREST)
        right = right.resize((1000, 1000), Image.Resampling.NEAREST)
        canvas = Image.new("RGB", (2000, 1060), "white")
        canvas.paste(left, (0, 40))
        canvas.paste(right, (1000, 40))
        draw = ImageDraw.Draw(canvas)
        draw.text((15, 10), f"ALOS RGB 10 m + WV PAN 0.5 m | {names[key]} | 0.6 m", fill="black")
        draw.text((1015, 10), "Meta CHMv2 canopy height estimate (metres)", fill="black")
        draw.text((1015, 1040), "0 m pale  |  4 m yellow  |  8 m green  |  15+ m dark green",
                  fill="black")
        output = OUT / f"chmv2_{key}_preview_estilo_original.png"
        canvas.save(output)
        previews.append((key, canvas, output))

    comparison = Image.new("RGB", (2000, 1060 * len(previews)), "white")
    for i, (_, canvas, _) in enumerate(previews):
        comparison.paste(canvas, (0, i * 1060))
    combined = OUT / "chmv2_tres_fusoes_estilo_original.png"
    comparison.save(combined)
    return [str(path) for _, _, path in previews] + [str(combined)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews-estilo-original", action="store_true",
                        help="Render only three RGB + canopy previews using existing TIFFs")
    args = parser.parse_args()
    maps, reference = read_maps()
    if args.previews_estilo_original:
        for path in make_original_style_previews(maps, reference):
            print(path, flush=True)
        return
    _, projection, transform = reference
    differences = {}
    report = {"grid": "identical 320x320 pixels, 0.6m, EPSG:32722",
              "formula": "left method height minus right method height, per pixel, metres",
              "inputs": {key: str(path) for key, path in PATHS.items()},
              "differences": {}}
    for left, right in PAIRS:
        key = f"{left}_minus_{right}"
        values = maps[left] - maps[right]
        path = OUT / f"difference_{key}_0p6m.tif"
        write_difference(path, values, projection, transform)
        differences[key] = values
        report["differences"][key] = {
            "geotiff": str(path), "min_m": float(values.min()),
            "max_m": float(values.max()),
            "pixels_lower_by_at_least_2m": int(np.count_nonzero(values <= -2)),
            "pixels_higher_by_at_least_2m": int(np.count_nonzero(values >= 2)),
            "total_pixels": int(values.size)}
    make_preview(maps, differences)
    report["preview"] = str(PREVIEW)
    report["limitation"] = "Difference between model outputs, not error against measured canopy height."
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
