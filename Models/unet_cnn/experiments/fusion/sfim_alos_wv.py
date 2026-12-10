#!/usr/bin/env python3
"""Apply published SFIM pansharpening to the ALOS/WV Colinas pilot.

Method: Liu (2000), Smoothing Filter-based Intensity Modulation, as written
in Li & Zhang (2008), Eq. (1): F_c = M_c^up * P / mean_box(P).
The box side is the input/output pixel ratio, 10 / 0.5 = 20 pixels.
There is no fitted gain, additive correction, or per-channel tuning.

Input alignment and color stretch are the same as the earlier pilot. The
stretch is applied only to preview/visual TIFF, not the Float32 SFIM raster.
Mirror boundary padding and bilinear RGB interpolation are implementation
choices because the paper does not fully specify these operations.

Run from Models in WSL:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/sfim_alos_wv.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ambiente  # noqa: F401 - redirects project caches before plotting imports

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw


gdal.UseExceptions()
MODELS = Path(__file__).resolve().parents[3]
PILOT = MODELS.parent / "Data/dados/wv1/colinas_do_sul/fusion/alos20070210_piloto"
RGB10 = PILOT / "alos_rgb_10m_aligned.tif"
PAN = PILOT / "worldview_pan_0p5m_crop.tif"
OLD = PILOT / "alos_rgb_wv_pan_0p5m.tif"
FUSED = PILOT / "alos_rgb_wv_pan_0p5m_sfim.tif"
VISUAL = PILOT / "alos_rgb_wv_pan_0p5m_sfim_visual.tif"
COMPARISON = PILOT / "comparacao_sfim.png"
ZOOM = PILOT / "comparacao_sfim_zoom.png"
REPORT = PILOT / "sfim_info.json"
RATIO = 20
SOURCE = "https://www.isprs.org/proceedings/xxxvii/congress/7_pdf/6_wg-vii-6/31.pdf"


def box_mean(image, width):
    # Window is centered with the extra half-pixel on the bottom/right.
    left = (width - 1) // 2
    right = width - 1 - left
    padded = np.pad(image.astype(np.float64), ((left, right), (left, right)),
                    mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    total = (integral[width:, width:] - integral[:-width, width:]
             - integral[width:, :-width] + integral[:-width, :-width])
    return (total / width**2).astype(np.float32)


def upsample(image, shape):
    return np.stack([
        np.asarray(Image.fromarray(channel.astype(np.float32), "F").resize(
            shape[::-1], Image.Resampling.BILINEAR), dtype=np.float32)
        for channel in image
    ])


def write_tiff(path, array, source, dtype, visual=False):
    height, width = array.shape[-2:]
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 3, dtype,
        ["TILED=YES", "COMPRESS=DEFLATE",
         "PREDICTOR=3" if dtype == gdal.GDT_Float32 else "PREDICTOR=2",
         *( ["PHOTOMETRIC=RGB"] if visual else [] )])
    ds.SetProjection(source.GetProjection())
    ds.SetGeoTransform(source.GetGeoTransform())
    for i, name in enumerate(("Red", "Green", "Blue"), 1):
        ds.GetRasterBand(i).WriteArray(array[i - 1])
        ds.GetRasterBand(i).SetDescription(name)
        if visual:
            ds.GetRasterBand(i).SetColorInterpretation(
                (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[i - 1])
    ds = None


def display_rgb(rgb):
    # Exactly the same rendering as the earlier pilot. Not part of SFIM.
    balance = np.array([8, 8, -25], dtype=np.float32)[:, None, None]
    scaled = np.clip((rgb.astype(np.float32) + balance - 35) / 75, 0, 1) ** 0.85
    return Image.fromarray(np.moveaxis((scaled * 255).astype(np.uint8), 0, 2), "RGB")


def make_comparison(rgb_up, previous, sfim, path, zoom):
    images = [display_rgb(v) for v in (rgb_up, previous, sfim)]
    if zoom:
        images = [img.crop((400, 400, 800, 800)).resize((800, 800),
                  Image.Resampling.NEAREST) for img in images]
    else:
        images = [img.resize((800, 800), Image.Resampling.LANCZOS)
                  for img in images]
    canvas = Image.new("RGB", (2400, 845), "white")
    draw = ImageDraw.Draw(canvas)
    titles = ("ALOS RGB 10 m, bilinear", "Piloto anterior: aditivo HPF",
              "SFIM, Liu 2000: multiplicativo")
    for n, (img, title) in enumerate(zip(images, titles)):
        x = n * 800
        canvas.paste(img, (x, 40))
        draw.text((x + 12, 12), title, fill="black")
    draw.text((12, 822), "Same crop and RGB display stretch. SFIM raw values are in a separate Float32 GeoTIFF.", fill="black")
    canvas.save(path)


def main():
    rgb_ds = gdal.Open(str(RGB10))
    pan_ds = gdal.Open(str(PAN))
    old_ds = gdal.Open(str(OLD))
    if any(ds is None for ds in (rgb_ds, pan_ds, old_ds)):
        raise FileNotFoundError("Missing pilot inputs")
    rgb = rgb_ds.ReadAsArray().astype(np.float32)
    pan = pan_ds.ReadAsArray().astype(np.float32)
    old = old_ds.ReadAsArray().astype(np.float32)
    if rgb.shape != (3, 60, 60) or pan.shape != (1200, 1200):
        raise ValueError(f"Expected RGB 3x60x60 and PAN 1200x1200, got {rgb.shape}, {pan.shape}")
    low_pan = box_mean(pan, RATIO)
    if low_pan.min() <= 0:
        raise ValueError("SFIM denominator contains zero or negative values")
    rgb_up = upsample(rgb, pan.shape)
    sfim = rgb_up * (pan / low_pan)[None, :, :]
    if not np.isfinite(sfim).all():
        raise ValueError("SFIM output contains non-finite values")
    write_tiff(FUSED, sfim, pan_ds, gdal.GDT_Float32)
    visual = np.moveaxis(np.asarray(display_rgb(sfim)), 2, 0)
    write_tiff(VISUAL, visual, pan_ds, gdal.GDT_Byte, visual=True)
    make_comparison(rgb_up, old, sfim, COMPARISON, zoom=False)
    make_comparison(rgb_up, old, sfim, ZOOM, zoom=True)
    # Diagnostics only; no reconstruction correction is applied to SFIM.
    coarse = sfim.reshape(3, 60, RATIO, 60, RATIO).mean(axis=(2, 4))
    rmse = np.sqrt(np.mean((coarse - rgb) ** 2, axis=(1, 2)))
    report = {
        "method": "SFIM (Liu 2000), Eq. (1) in Li & Zhang 2008",
        "formula": "F_c = upsample(M_c) * P / box_mean(P, 20x20)",
        "source": SOURCE,
        "inputs": [str(RGB10), str(PAN)],
        "filter": "uniform box, 20x20 pixels, reflected boundary",
        "interpolation": "bilinear RGB 10m to 0.5m",
        "output": str(FUSED), "visual": str(VISUAL),
        "comparison": str(COMPARISON), "zoom": str(ZOOM),
        "coarse_rmse_rgb_dn": rmse.tolist(),
        "note": "Raw output has no color stretch or empirical gain. The visual stretch is identical to the earlier pilot. RGB still contains measured color only at 10m.",
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
