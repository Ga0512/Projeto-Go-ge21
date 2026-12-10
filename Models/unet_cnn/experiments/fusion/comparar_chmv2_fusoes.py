#!/usr/bin/env python3
"""Run identical Meta CHMv2 inference on HPF, SFIM and TV RGB pilots.

Each method supplies the same 192 m Colinas square, aligned to the same
320x320 grid at 0.6 m. The input is the same display RGB transform for all
three; no canopy ground truth is available, so this is a comparison of model
response, not a height accuracy evaluation.

Run from Models in WSL:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/comparar_chmv2_fusoes.py
"""

import argparse
import json
import shutil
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
MODELS = Path(__file__).resolve().parents[3]
PILOT = MODELS.parent / "Data/dados/wv1/colinas_do_sul/fusion/alos20070210_piloto"
OUT = PILOT / "chmv2_compare_192m"
REPO = MODELS / ".cache/dinov3_chmv2"
HEAD = MODELS / ".cache/dinov3_chmv2_head.pth"
BACKBONE = Path("/mnt/c/Users/gabriel.cicotoste/HDSeagate/Downloads/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
SOURCES = {
    "hpf": (PILOT / "alos_rgb_wv_pan_0p5m.tif", 308, 108),
    "sfim": (PILOT / "alos_rgb_wv_pan_0p5m_sfim.tif", 308, 108),
    "tv_he_2012": (PILOT / "alos_rgb_wv_pan_0p5m_tv_he_2012_crop.tif", 8, 8),
}
RAW_SIZE = 384  # 192 m at 0.5 m
SIZE = 320      # same 192 m at exactly 0.6 m
MEAN = np.array((0.420, 0.411, 0.296), np.float32)[:, None, None]
STD = np.array((0.213, 0.156, 0.143), np.float32)[:, None, None]
PREVIEW = OUT / "comparacao_rgb_canopy_3_fusoes.png"
REPORT = OUT / "comparacao_info.json"
FULL_OUT = PILOT / "chmv2_compare_600m"
FULL_SOURCES = {
    "hpf": PILOT / "alos_rgb_wv_pan_0p5m.tif",
    "sfim": PILOT / "alos_rgb_wv_pan_0p5m_sfim.tif",
    "tv_he_2012": PILOT / "alos_rgb_wv_pan_0p5m_tv_he_2012_full.tif",
}


def display_rgb(rgb):
    # Same input color rendering as the first CHMv2 pilot.
    balance = np.array([8, 8, -25], np.float32)[:, None, None]
    scaled = np.clip((rgb.astype(np.float32) + balance - 35) / 75, 0, 1) ** 0.85
    return (scaled * 255).astype(np.uint8)


def prepare_rgb(path, x, y):
    ds = gdal.Open(str(path))
    if ds is None:
        raise FileNotFoundError(path)
    source = ds.ReadAsArray(x, y, RAW_SIZE, RAW_SIZE)
    if source.shape != (3, RAW_SIZE, RAW_SIZE):
        raise ValueError(f"Invalid RGB crop from {path}: {source.shape}")
    display = display_rgb(source)
    resized = np.stack([
        np.asarray(Image.fromarray(band, "L").resize((SIZE, SIZE),
                  Image.Resampling.BILINEAR), dtype=np.uint8)
        for band in display])
    transform = list(ds.GetGeoTransform())
    transform[0] += x * transform[1] + y * transform[2]
    transform[3] += x * transform[4] + y * transform[5]
    transform[1] = 0.6
    transform[5] = -0.6
    return resized, ds.GetProjection(), transform


def write_tiff(path, array, projection, transform, dtype, rgb=False):
    count = array.shape[0] if rgb else 1
    height, width = array.shape[-2:]
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, count, dtype,
        ["TILED=YES", "COMPRESS=DEFLATE",
         "PREDICTOR=2" if rgb else "PREDICTOR=3",
         *(["PHOTOMETRIC=RGB"] if rgb else [])])
    ds.SetProjection(projection)
    ds.SetGeoTransform(transform)
    for i in range(count):
        ds.GetRasterBand(i + 1).WriteArray(array[i] if rgb else array)
        if rgb:
            ds.GetRasterBand(i + 1).SetColorInterpretation(
                (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[i])
        else:
            ds.GetRasterBand(1).SetDescription("CHMv2 canopy height estimate (m)")
    ds = None


def canopy_color(height):
    positions = np.clip(height, 0, 15) / 15 * 4
    positions = np.minimum(positions, 4 - 1e-5)
    idx = positions.astype(np.int32)
    frac = (positions - idx)[..., None]
    stops = np.array([[238, 238, 225], [248, 213, 105], [113, 169, 72],
                      [32, 111, 62], [5, 65, 49]], np.float32)
    return ((1 - frac) * stops[idx] + frac * stops[idx + 1]).astype(np.uint8)


def make_preview(results):
    panel = 560
    row = 610
    canvas = Image.new("RGB", (panel * 2, row * 3 + 35), "white")
    d = ImageDraw.Draw(canvas)
    titles = {"hpf": "HPF aditivo anterior", "sfim": "SFIM literal",
              "tv_he_2012": "TV, He et al. 2012"}
    for n, key in enumerate(SOURCES):
        rgb, height = results[key]
        y = n * row
        left = Image.fromarray(np.moveaxis(rgb, 0, 2), "RGB")
        right = Image.fromarray(canopy_color(height), "RGB")
        canvas.paste(left.resize((panel, panel), Image.Resampling.NEAREST), (0, y + 35))
        canvas.paste(right.resize((panel, panel), Image.Resampling.NEAREST), (panel, y + 35))
        d.text((10, y + 10), f"{titles[key]} | RGB 0.6 m", fill="black")
        d.text((panel + 10, y + 10),
               f"CHMv2 | mediana {float(np.median(height)):.2f} m | p90 {float(np.percentile(height, 90)):.2f} m",
               fill="black")
    d.text((10, row * 3 + 7), "Same 192m crop. Height palette: 0m pale | 4m yellow | 8m green | 15m dark green.",
           fill="black")
    canvas.save(PREVIEW)


def prepare_full_rgb(path):
    ds = gdal.Open(str(path))
    if ds is None or ds.RasterCount != 3 or ds.RasterXSize != 1200 or ds.RasterYSize != 1200:
        raise ValueError(f"Expected full 1200x1200 RGB: {path}")
    display = display_rgb(ds.ReadAsArray())
    mem = gdal.GetDriverByName("MEM").Create("", 1200, 1200, 3, gdal.GDT_Byte)
    mem.SetGeoTransform(ds.GetGeoTransform())
    mem.SetProjection(ds.GetProjection())
    for i in range(3):
        mem.GetRasterBand(i + 1).WriteArray(display[i])
    gt = ds.GetGeoTransform()
    bounds = (gt[0], gt[3] + 1200 * gt[5], gt[0] + 1200 * gt[1], gt[3])
    warped = gdal.Warp("", mem, format="MEM", outputBounds=bounds,
                       width=1000, height=1000, resampleAlg="bilinear",
                       outputType=gdal.GDT_Byte)
    return warped.ReadAsArray(), warped.GetProjection(), warped.GetGeoTransform()


def save_full_preview(key, rgb, height):
    titles = {"hpf": "HPF", "sfim": "SFIM", "tv_he_2012": "TV He 2012"}
    canvas = Image.new("RGB", (2000, 1060), "white")
    canvas.paste(Image.fromarray(np.moveaxis(rgb, 0, 2), "RGB"), (0, 40))
    canvas.paste(Image.fromarray(canopy_color(height), "RGB"), (1000, 40))
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 10), f"ALOS RGB 10 m + WV PAN 0.5 m | {titles[key]} | resampled 0.6 m", fill="black")
    draw.text((1015, 10), "Meta CHMv2 canopy height estimate (metres)", fill="black")
    draw.text((1015, 1040), "0 m pale  |  4 m yellow  |  8 m green  |  15+ m dark green",
              fill="black")
    path = FULL_OUT / f"chmv2_{key}_preview_600m.png"
    canvas.save(path)
    return canvas, path


def run_full():
    """Infer the two missing full-scene variants and match the original 600 m preview."""
    start = time.monotonic()
    ambiente.exigir_gpu()
    for path in (REPO / "hubconf.py", HEAD, BACKBONE, *FULL_SOURCES.values()):
        if not path.is_file():
            raise FileNotFoundError(path)
    FULL_OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    from dinov3.hub.depthers import dinov3_vitl16_chmv2
    from testar_chmv2_alos_wv import infer
    model = dinov3_vitl16_chmv2(weights=str(HEAD),
                                backbone_weights=str(BACKBONE),
                                autocast_dtype=torch.float32).cuda().eval()
    rows = []
    report = {"grid": "1000x1000 at 0.6m, same 600m area as original HPF preview",
              "variants": {}}
    for key, source in FULL_SOURCES.items():
        rgb_path = FULL_OUT / f"rgb_{key}_0p6m.tif"
        height_path = FULL_OUT / f"canopy_{key}_0p6m.tif"
        if key == "hpf":
            shutil.copy2(PILOT / "chmv2_input_rgb_0p6m.tif", rgb_path)
            shutil.copy2(PILOT / "chmv2_canopy_height_0p6m.tif", height_path)
            rgb_ds = gdal.Open(str(rgb_path))
            height_ds = gdal.Open(str(height_path))
            rgb, height = rgb_ds.ReadAsArray(), height_ds.ReadAsArray()
        else:
            rgb, projection, transform = prepare_full_rgb(source)
            height, tile_count = infer(model, rgb, 448)
            if not np.isfinite(height).all():
                raise RuntimeError(f"Non-finite CHMv2 output: {key}")
            write_tiff(rgb_path, rgb, projection, transform, gdal.GDT_Byte, rgb=True)
            write_tiff(height_path, height, projection, transform, gdal.GDT_Float32)
            print(f"{key}: inferred {tile_count} tiles", flush=True)
        if rgb.shape != (3, 1000, 1000) or height.shape != (1000, 1000):
            raise ValueError(f"Invalid full shapes for {key}: {rgb.shape}, {height.shape}")
        canvas, preview = save_full_preview(key, rgb, height)
        rows.append(canvas)
        report["variants"][key] = {"rgb": str(rgb_path), "canopy": str(height_path),
                                    "preview": str(preview), "source": str(source)}
        print(f"{key}: {preview}", flush=True)
    combined = Image.new("RGB", (2000, 1060 * len(rows)), "white")
    for i, canvas in enumerate(rows):
        combined.paste(canvas, (0, i * 1060))
    combined_path = FULL_OUT / "chmv2_tres_fusoes_600m.png"
    combined.save(combined_path)
    report["combined_preview"] = str(combined_path)
    report["elapsed_s"] = round(time.monotonic() - start, 1)
    (FULL_OUT / "comparacao_info.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Final comparison: {combined_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Compare all three over the original full 600 m area")
    args = parser.parse_args()
    if args.full:
        run_full()
        return
    started = time.monotonic()
    ambiente.exigir_gpu()
    for path in (REPO / "hubconf.py", HEAD, BACKBONE):
        if not path.is_file():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO))
    from dinov3.hub.depthers import dinov3_vitl16_chmv2
    print("Loading official CHMv2 model once for all three variants", flush=True)
    model = dinov3_vitl16_chmv2(weights=str(HEAD),
                                backbone_weights=str(BACKBONE),
                                autocast_dtype=torch.float32).cuda().eval()
    results = {}
    report = {"model": "Meta DINOv3 ViT-L/16 CHMv2 DPT",
              "resolution_m": 0.6, "crop_m": 192,
              "shared_xy_on_full_0p5m": [308, 108, RAW_SIZE],
              "normalization_mean": MEAN[:, 0, 0].tolist(),
              "normalization_std": STD[:, 0, 0].tolist(),
              "variants": {}}
    with torch.inference_mode():
        for key, (path, x, y) in SOURCES.items():
            rgb, projection, transform = prepare_rgb(path, x, y)
            tensor = np.ascontiguousarray((rgb.astype(np.float32) / 255 - MEAN) / STD)
            model_input = torch.from_numpy(tensor).unsqueeze(0).cuda()
            pred = model(model_input)
            pred = F.interpolate(pred.float(), size=(SIZE, SIZE),
                                 mode="bilinear", align_corners=False)
            height = pred[0, 0].cpu().numpy()
            if not np.isfinite(height).all():
                raise RuntimeError(f"Non-finite CHMv2 output for {key}")
            rgb_path = OUT / f"rgb_{key}_0p6m.tif"
            height_path = OUT / f"canopy_{key}_0p6m.tif"
            write_tiff(rgb_path, rgb, projection, transform, gdal.GDT_Byte, rgb=True)
            write_tiff(height_path, height, projection, transform, gdal.GDT_Float32)
            results[key] = (rgb, height)
            stats = {"min": float(height.min()), "median": float(np.median(height)),
                     "p90": float(np.percentile(height, 90)), "max": float(height.max())}
            report["variants"][key] = {"rgb_source": str(path),
                                       "rgb_input": str(rgb_path),
                                       "height_output": str(height_path),
                                       "height_m": stats}
            print(f"{key}: median={stats['median']:.2f} m, p90={stats['p90']:.2f} m, "
                  f"range={stats['min']:.2f}..{stats['max']:.2f} m, "
                  f"GPU peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                  flush=True)
            del model_input, pred
    baseline = results["hpf"][1]
    for key in ("sfim", "tv_he_2012"):
        delta = results[key][1] - baseline
        report["variants"][key]["difference_from_hpf_m"] = {
            "mean": float(delta.mean()), "mean_absolute": float(np.abs(delta).mean())}
    make_preview(results)
    report["preview"] = str(PREVIEW)
    report["elapsed_s"] = round(time.monotonic() - started, 1)
    report["limitation"] = "All inputs use ALOS color measured at 10m and estimated spatial detail from WV PAN; no independent canopy-height reference."
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
