#!/usr/bin/env python3
"""Test Meta CHMv2 on the 600 m ALOS RGB + WorldView PAN Colinas pilot.

This is a visual feasibility test, not a height validation: the 0.6 m RGB
contains PAN-derived detail and 10 m measured colors. CHMv2 was trained on
true high-resolution RGB, so predicted heights may be biased.

Run from Models in WSL, after obtaining the official Meta checkpoints:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/testar_chmv2_alos_wv.py

Outputs sit beside the pilot RGB in ../Data/dados/wv1/colinas_do_sul/fusion/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ambiente

import numpy as np
from osgeo import gdal
from PIL import Image, ImageDraw

import torch
import torch.nn.functional as F


gdal.UseExceptions()
HERE = Path(__file__).resolve()
MODELS = HERE.parents[3]
ROOT = MODELS.parent
PILOT = ROOT / "Data/dados/wv1/colinas_do_sul/fusion/alos20070210_piloto"
SOURCE = PILOT / "alos_rgb_wv_pan_0p5m_visual.tif"
INPUT = PILOT / "chmv2_input_rgb_0p6m.tif"
OUTPUT = PILOT / "chmv2_canopy_height_0p6m.tif"
PREVIEW = PILOT / "chmv2_canopy_height_preview.png"
INFO = PILOT / "chmv2_canopy_height_info.json"
REPO = MODELS / ".cache/dinov3_chmv2"
HEAD = MODELS / ".cache/dinov3_chmv2_head.pth"
BACKBONE = Path("/mnt/c/Users/gabriel.cicotoste/HDSeagate/Downloads/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
MEAN = np.array((0.420, 0.411, 0.296), dtype=np.float32)[:, None, None]
STD = np.array((0.213, 0.156, 0.143), dtype=np.float32)[:, None, None]


def prepare_input():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    src = gdal.Open(str(SOURCE))
    bounds = (src.GetGeoTransform()[0],
              src.GetGeoTransform()[3] + src.RasterYSize * src.GetGeoTransform()[5],
              src.GetGeoTransform()[0] + src.RasterXSize * src.GetGeoTransform()[1],
              src.GetGeoTransform()[3])
    src = None
    ds = gdal.Warp(str(INPUT), str(SOURCE), format="GTiff",
                   outputBounds=bounds, width=1000, height=1000,
                   resampleAlg="bilinear", outputType=gdal.GDT_Byte,
                   creationOptions=["TILED=YES", "COMPRESS=DEFLATE", "PHOTOMETRIC=RGB"])
    if ds is None:
        raise RuntimeError("GDAL failed to make 0.6 m input")
    rgb = ds.ReadAsArray()
    projection = ds.GetProjection()
    transform = ds.GetGeoTransform()
    ds = None
    return rgb, projection, transform


def tile_starts(length, size, step):
    positions = list(range(0, length - size + 1, step))
    if not positions or positions[-1] != length - size:
        positions.append(length - size)
    return positions


def tile_weight(size, y, x, height, width):
    taper = min(48, size // 6)
    wy = np.ones(size, np.float32)
    wx = np.ones(size, np.float32)
    ramp = np.linspace(0.02, 1, taper, dtype=np.float32)
    if y > 0:
        wy[:taper] = ramp
    if y + size < height:
        wy[-taper:] = ramp[::-1]
    if x > 0:
        wx[:taper] = ramp
    if x + size < width:
        wx[-taper:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def infer(model, rgb, size):
    _, height, width = rgb.shape
    step = size - 64
    ys = tile_starts(height, size, step)
    xs = tile_starts(width, size, step)
    weighted = np.zeros((height, width), np.float32)
    weights = np.zeros((height, width), np.float32)
    with torch.inference_mode():
        for n, (y, x) in enumerate(((y, x) for y in ys for x in xs), start=1):
            patch = rgb[:, y:y + size, x:x + size].astype(np.float32) / 255
            patch = np.ascontiguousarray((patch - MEAN) / STD)
            tensor = torch.from_numpy(patch).unsqueeze(0).to("cuda")
            prediction = model(tensor)
            prediction = F.interpolate(prediction.float(), size=(size, size),
                                       mode="bilinear", align_corners=False)
            values = prediction[0, 0].cpu().numpy()
            w = tile_weight(size, y, x, height, width)
            weighted[y:y + size, x:x + size] += values * w
            weights[y:y + size, x:x + size] += w
            print(f"tile {n}/{len(ys) * len(xs)} | x={x} y={y} | "
                  f"{float(values.min()):.1f}..{float(values.max()):.1f} m | "
                  f"GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            del tensor, prediction
    return weighted / np.maximum(weights, 1e-8), len(ys) * len(xs)


def save_height(height, projection, transform):
    ds = gdal.GetDriverByName("GTiff").Create(
        str(OUTPUT), height.shape[1], height.shape[0], 1, gdal.GDT_Float32,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3"])
    ds.SetProjection(projection)
    ds.SetGeoTransform(transform)
    ds.GetRasterBand(1).WriteArray(height)
    ds.GetRasterBand(1).SetDescription("CHMv2 canopy height estimate (m)")
    ds = None


def save_preview(rgb, height):
    # Fixed 0..15 m scale makes the range in this pilot visible.
    h = np.clip(height, 0, 15) / 15
    stops = np.array([[238, 238, 225], [248, 213, 105], [113, 169, 72],
                      [32, 111, 62], [5, 65, 49]], np.float32)
    pos = np.clip(h * (len(stops) - 1), 0, len(stops) - 1 - 1e-5)
    idx = pos.astype(np.int32)
    frac = (pos - idx)[..., None]
    colors = ((1 - frac) * stops[idx] + frac * stops[idx + 1]).astype(np.uint8)
    left = Image.fromarray(np.moveaxis(rgb, 0, 2), "RGB")
    right = Image.fromarray(colors, "RGB")
    canvas = Image.new("RGB", (2000, 1060), "white")
    canvas.paste(left, (0, 40))
    canvas.paste(right, (1000, 40))
    d = ImageDraw.Draw(canvas)
    d.text((15, 10), "ALOS RGB 10 m + WV PAN 0.5 m; resampled 0.6 m", fill="black")
    d.text((1015, 10), "Meta CHMv2 canopy height estimate (metres)", fill="black")
    d.text((1015, 1040), "0 m pale  |  4 m yellow  |  8 m green  |  15+ m dark green", fill="black")
    canvas.save(PREVIEW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-only", action="store_true",
                        help="Redraw the PNG from existing input and height GeoTIFF")
    args = parser.parse_args()
    if args.preview_only:
        rgb_ds = gdal.Open(str(INPUT))
        height_ds = gdal.Open(str(OUTPUT))
        save_preview(rgb_ds.ReadAsArray(), height_ds.ReadAsArray())
        print(f"Preview: {PREVIEW}", flush=True)
        return
    start = time.monotonic()
    for path in (REPO / "hubconf.py", HEAD, BACKBONE):
        if not path.is_file():
            raise FileNotFoundError(path)
    ambiente.exigir_gpu()
    rgb, projection, transform = prepare_input()
    print(f"Input {rgb.shape} at 0.6 m: {INPUT}", flush=True)
    print("Loading official Meta CHMv2 ViT-L satellite backbone and DPT head", flush=True)
    # Import only the official CHMv2 entry point. The generic hubconf also
    # imports unrelated segmentation dependencies that this pilot does not use.
    sys.path.insert(0, str(REPO))
    from dinov3.hub.depthers import dinov3_vitl16_chmv2
    model = dinov3_vitl16_chmv2(weights=str(HEAD),
                                backbone_weights=str(BACKBONE),
                                autocast_dtype=torch.float32)
    model = model.cuda().eval()
    for size in (448, 320, 256):
        try:
            print(f"Inference with {size}x{size} tiles", flush=True)
            height, count = infer(model, rgb, size)
            break
        except torch.cuda.OutOfMemoryError:
            print(f"CUDA OOM at {size}; retrying smaller tiles", flush=True)
            torch.cuda.empty_cache()
    else:
        raise RuntimeError("CHMv2 did not fit the local GPU even at 256x256")
    if not np.isfinite(height).all():
        raise RuntimeError("CHMv2 produced non-finite values")
    save_height(height, projection, transform)
    save_preview(rgb, height)
    summary = {
        "input": str(INPUT), "output": str(OUTPUT), "preview": str(PREVIEW),
        "model": "Meta DINOv3 ViT-L/16 CHMv2 DPT", "backbone": str(BACKBONE),
        "decoder": str(HEAD), "tile_size": size, "tile_count": count,
        "resolution_m": 0.6, "heights_m": {
            "min": float(height.min()), "p10": float(np.percentile(height, 10)),
            "median": float(np.median(height)), "p90": float(np.percentile(height, 90)),
            "max": float(height.max())},
        "elapsed_s": round(time.monotonic() - start, 1),
        "limitation": "RGB detail derives from PAN; original colors are 10 m ALOS, display-corrected. No canopy-height ground truth in this pilot.",
    }
    INFO.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
