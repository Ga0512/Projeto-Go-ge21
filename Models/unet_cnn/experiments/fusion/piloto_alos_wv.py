#!/usr/bin/env python3
"""Make a small AVNIR-2 RGB + WorldView PAN fusion pilot over Colinas.

The AVNIR-2 source remains 10 m RGB. The output grid is 0.5 m because its
fine spatial detail comes from WorldView PAN. This is an experimental
additive high-pass pilot, not a measured 0.5 m multispectral image.

Run from Models in WSL:
  ../Data/.venv/bin/python unet_cnn/experiments/fusion/piloto_alos_wv.py \
    --archive /mnt/c/Users/gabriel.cicotoste/HDSeagate/Downloads/ALAV2A055793880-OORIRFU.zip \
    --pan ../Data/dados/wv1/colinas_do_sul/colinasdosul_vantor_4674.tif \
    --output ../Data/dados/wv1/colinas_do_sul/fusion/alos20070210_piloto
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ambiente  # noqa: F401 - set project cache locations before plotting

import numpy as np
from osgeo import gdal, osr
from PIL import Image, ImageDraw, ImageFont

gdal.UseExceptions()

SCENE = "ALAV2A055793880-OORIRFU_000"
BOUNDS = (826500, 8447700, 827100, 8448300)  # 600 x 600 m; EPSG:32722
COARSE = 60   # 10 m
FINE = 1200   # 0.5 m
SCALE = FINE // COARSE


def warp_array(source, bounds, size, method="bilinear"):
    ds = gdal.Warp("", source, format="MEM", dstSRS="EPSG:32722",
                   outputBounds=bounds, width=size, height=size,
                   resampleAlg=method, outputType=gdal.GDT_Float32)
    if ds is None:
        raise RuntimeError(f"GDAL failed to warp {source}")
    return ds.ReadAsArray().astype(np.float32)


def upsample(channel, size=FINE):
    im = Image.fromarray(channel.astype(np.float32), mode="F")
    return np.asarray(im.resize((size, size), Image.Resampling.BILINEAR),
                      dtype=np.float32)


def block_mean(channel):
    return channel.reshape(COARSE, SCALE, COARSE, SCALE).mean(axis=(1, 3))


def write_tiff(path, data, bounds, pixel_size, rgb=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    channels = 1 if data.ndim == 2 else data.shape[0]
    height, width = data.shape[-2:]
    options = ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2"]
    if rgb:
        options.append("PHOTOMETRIC=RGB")
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, channels, gdal.GDT_Byte, options)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32722)
    ds.SetProjection(srs.ExportToWkt())
    ds.SetGeoTransform((bounds[0], pixel_size, 0, bounds[3], 0, -pixel_size))
    for i in range(channels):
        band = ds.GetRasterBand(i + 1)
        values = data if channels == 1 else data[i]
        band.WriteArray(np.clip(np.rint(values), 0, 255).astype(np.uint8))
        if rgb:
            band.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand,
                                         gdal.GCI_BlueBand)[i])
            band.SetDescription(("Red", "Green", "Blue")[i])
    ds = None


def display_rgb(rgb):
    # Pilot-only color correction, identical for measured RGB and fusion.
    # Keep raw DN in a separate GeoTIFF so this rendering is never confused
    # with a radiometric measurement.
    balance = np.array([8, 8, -25], dtype=np.float32)[:, None, None]
    display = np.clip((rgb + balance - 35) / 75, 0, 1) ** 0.85
    return Image.fromarray(np.moveaxis((255 * display).astype(np.uint8), 0, 2),
                           "RGB")


def label(panel, title):
    canvas = Image.new("RGB", (panel.width, panel.height + 40), "white")
    canvas.paste(panel, (0, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 11), title, fill="black", font=ImageFont.load_default())
    return canvas


def montage(pan, source, fused, out, zoom=False):
    pan_lo, pan_hi = np.percentile(pan, [1, 99])
    pan_vis = Image.fromarray(
        (255 * np.clip((pan - pan_lo) / (pan_hi - pan_lo), 0, 1))
        .astype(np.uint8), "L").convert("RGB")
    source_vis = display_rgb(source)
    fused_vis = display_rgb(fused)
    panels = [pan_vis, source_vis, fused_vis]
    if zoom:
        # Centered 200 m window, enlarged to show 0.5 m PAN detail.
        panels = [p.crop((400, 400, 800, 800)).resize((800, 800),
                  Image.Resampling.NEAREST) for p in panels]
    titles = ["WorldView PAN 0.5 m", "ALOS RGB 10 m aligned (bilinear)",
              "ALOS RGB + WorldView PAN 0.5 m"]
    marked = [label(p, t) for p, t in zip(panels, titles)]
    combined = Image.new("RGB", (sum(p.width for p in marked),
                                  max(p.height for p in marked)), "white")
    x = 0
    for p in marked:
        combined.paste(p, (x, 0))
        x += p.width
    combined.save(out, optimize=True)
    combined.resize((combined.width // 2, combined.height // 2),
                    Image.Resampling.LANCZOS).save(
        out.with_name(out.stem + "_preview.png"), optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--pan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detail", type=float, default=0.15)
    parser.add_argument("--rgb-source-east-m", type=float, default=7.5)
    parser.add_argument("--rgb-source-north-m", type=float, default=-20)
    args = parser.parse_args()
    if not 0 <= args.detail <= 1:
        parser.error("--detail must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)

    # Source order in ZIP: B1 Blue, B2 Green, B3 Red.
    # Co-registration measured on this crop: RGB at the target position
    # matches PAN ~7.5 m west / 20 m north. Sample RGB to the east/south.
    source_bounds = (BOUNDS[0] + args.rgb_source_east_m,
                     BOUNDS[1] + args.rgb_source_north_m,
                     BOUNDS[2] + args.rgb_source_east_m,
                     BOUNDS[3] + args.rgb_source_north_m)
    rgb_coarse = np.stack([
        warp_array(f"/vsizip/{args.archive}/IMG-{i:02d}-{SCENE}.tif",
                   source_bounds, COARSE)
        for i in (3, 2, 1)
    ])
    pan = warp_array(str(args.pan), BOUNDS, FINE)
    if np.count_nonzero(pan) < pan.size * 0.99 or np.any(rgb_coarse <= 0):
        raise RuntimeError("Pilot crop has missing PAN or RGB coverage")
    print("RGB coarse percentiles:",
          np.percentile(rgb_coarse, [1, 50, 99], axis=(1, 2)).round(2),
          flush=True)
    print("PAN percentiles:", np.percentile(pan, [1, 50, 99]).round(2),
          flush=True)

    rgb_up = np.stack([upsample(c) for c in rgb_coarse])
    pan_base = upsample(block_mean(pan))
    fused = rgb_up + args.detail * (pan - pan_base)[None]

    # Restore the 10 m averages gently, without making 20-pixel steps.
    for _ in range(2):
        coarse_error = rgb_coarse - np.stack([block_mean(c) for c in fused])
        fused += np.stack([upsample(c) for c in coarse_error])
    fused = np.clip(fused, 0, 255)
    recovered = np.stack([block_mean(c) for c in fused])
    rmse = np.sqrt(np.mean((recovered - rgb_coarse) ** 2, axis=(1, 2)))
    print("RMSE at 10 m (RGB DN):", rmse.round(3), flush=True)

    write_tiff(args.output / "alos_rgb_10m_aligned.tif", rgb_coarse, BOUNDS,
               10, rgb=True)
    write_tiff(args.output / "worldview_pan_0p5m_crop.tif", pan, BOUNDS, 0.5)
    write_tiff(args.output / "alos_rgb_wv_pan_0p5m.tif", fused, BOUNDS,
               0.5, rgb=True)
    visual = np.moveaxis(np.asarray(display_rgb(fused)), 2, 0)
    write_tiff(args.output / "alos_rgb_wv_pan_0p5m_visual.tif", visual,
               BOUNDS, 0.5, rgb=True)
    montage(pan, rgb_up, fused, args.output / "comparacao.png")
    montage(pan, rgb_up, fused, args.output / "comparacao_zoom.png",
            zoom=True)
    (args.output / "info.json").write_text(json.dumps({
        "scene": SCENE, "date": "2007-02-10", "archive": str(args.archive),
        "worldview_pan": str(args.pan), "bounds_utm22s": BOUNDS,
        "rgb_source_sample_offset_east_north_m":
            [args.rgb_source_east_m, args.rgb_source_north_m],
        "input_rgb_m": 10, "output_grid_m": 0.5,
        "detail_weight": args.detail, "coarse_rmse_rgb_dn": rmse.tolist(),
        "method": "additive PAN high-pass injection with 10 m mean restoration",
        "visualization": "RGB DN + [8,8,-25]; clip((value-35)/75,0,1)^0.85",
        "note": "Experimental RGB estimate; spectral detail remains 10 m"
    }, indent=2) + "\n")
    print("Done:", args.output / "comparacao.png", flush=True)


if __name__ == "__main__":
    main()
