#!/usr/bin/env python3
"""Optimize He et al. (IGARSS 2012) Eq. (5) on an ALOS/WV pilot crop.

Published energy, applied literally:
  min_v sum_pixels sqrt(alpha^2 |grad PAN|^2 + sum_RGB |grad v_c|^2)
        + lambda * sum_RGB ||block_mean_20(v_c) - RGB10_c||_2^2

The paper uses Neumann boundaries, alpha=1 in its main experiment, and a
low-pass/downsample operator R. We use a 20x20 uniform block mean for R
(10m / 0.5m = 20), an implementation choice because sensor MTF is unknown.
Unlike the authors' primal-dual solver, this pilot minimizes the same energy
with PyTorch L-BFGS. Lambda and a tiny 1e-12 numerical sqrt guard are recorded.
This is not a reproduction of the complete numerical procedure in the paper.

Run from Models in WSL:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/tv_he_2012_alos_wv.py
"""

import json
import argparse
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
PAN = PILOT / "worldview_pan_0p5m_crop.tif"
RGB10 = PILOT / "alos_rgb_10m_aligned.tif"
OLD = PILOT / "alos_rgb_wv_pan_0p5m.tif"
SFIM = PILOT / "alos_rgb_wv_pan_0p5m_sfim.tif"
OUTPUT = PILOT / "alos_rgb_wv_pan_0p5m_tv_he_2012_crop.tif"
PREVIEW = PILOT / "comparacao_tv_he_2012_crop.png"
REPORT = PILOT / "tv_he_2012_info.json"
PAPER = "https://lcondat.github.io/publis/he_igarss12.pdf"
X, Y, SIZE = 300, 100, 400  # 200m square crossing the road and vegetation
RATIO = 20
ALPHA = 1.0
LAMBDA = 10000.0  # experimental Lagrange multiplier; not fixed by the paper


def read_crop(path, y, x, size):
    ds = gdal.Open(str(path))
    if ds is None:
        raise FileNotFoundError(path)
    array = ds.ReadAsArray(x, y, size, size).astype(np.float32)
    return array, ds


def backward_grad(image):
    # Neumann boundaries: the difference across the top/left border is zero.
    dx = F.pad(image[..., :, 1:] - image[..., :, :-1], (1, 0, 0, 0))
    dy = F.pad(image[..., 1:, :] - image[..., :-1, :], (0, 0, 1, 0))
    return dx, dy


def display_rgb(rgb):
    # Same rendering as the other pilots; not part of the variational energy.
    balance = np.array([8, 8, -25], np.float32)[:, None, None]
    scaled = np.clip((rgb.astype(np.float32) + balance - 35) / 75, 0, 1) ** 0.85
    return Image.fromarray(np.moveaxis((scaled * 255).astype(np.uint8), 0, 2), "RGB")


def save_geotiff(array, pan_ds, x, y, output):
    transform = list(pan_ds.GetGeoTransform())
    transform[0] += x * transform[1] + y * transform[2]
    transform[3] += x * transform[4] + y * transform[5]
    ds = gdal.GetDriverByName("GTiff").Create(
        str(output), array.shape[2], array.shape[1], 3, gdal.GDT_Float32,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3"])
    ds.SetProjection(pan_ds.GetProjection())
    ds.SetGeoTransform(transform)
    for i, name in enumerate(("Red", "Green", "Blue"), 1):
        ds.GetRasterBand(i).WriteArray(array[i - 1])
        ds.GetRasterBand(i).SetDescription(name)
    ds = None


def save_preview(rgb_up, old, sfim, tv, preview):
    images = [display_rgb(v) for v in (rgb_up, old, sfim, tv)]
    canvas = Image.new("RGB", (2400, 645), "white")
    draw = ImageDraw.Draw(canvas)
    titles = ("ALOS RGB 10 m, bilinear", "Piloto anterior: aditivo HPF",
              "SFIM literal, Liu 2000", "TV loss, He et al. 2012")
    for i, (img, title) in enumerate(zip(images, titles)):
        x = i * 600
        canvas.paste(img.resize((600, 600), Image.Resampling.NEAREST), (x, 40))
        draw.text((x + 10, 12), title, fill="black")
    draw.text((10, 625), "Same 200 m crop and RGB display stretch across all four panels.", fill="black")
    canvas.save(preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Run on the full 600 m pilot, preserving the crop outputs")
    args = parser.parse_args()
    x, y, size = (0, 0, 1200) if args.full else (X, Y, SIZE)
    output = (PILOT / "alos_rgb_wv_pan_0p5m_tv_he_2012_full.tif"
              if args.full else OUTPUT)
    preview = (PILOT / "comparacao_tv_he_2012_full.png"
               if args.full else PREVIEW)
    report_path = (PILOT / "tv_he_2012_full_info.json"
                   if args.full else REPORT)
    start = time.monotonic()
    ambiente.exigir_gpu()
    pan, pan_ds = read_crop(PAN, y, x, size)
    rgb, rgb_ds = read_crop(RGB10, y // RATIO, x // RATIO, size // RATIO)
    old, _ = read_crop(OLD, y, x, size)
    sfim, _ = read_crop(SFIM, y, x, size)
    if rgb.shape != (3, size // RATIO, size // RATIO) or pan.shape != (size, size):
        raise ValueError(f"Invalid input shapes: rgb={rgb.shape}, pan={pan.shape}")

    device = "cuda"
    measured = torch.from_numpy(rgb / 255).unsqueeze(0).to(device)
    p = torch.from_numpy(pan / 255).unsqueeze(0).unsqueeze(0).to(device)
    up = F.interpolate(measured, size=(size, size), mode="bilinear",
                       align_corners=False)
    variable = torch.nn.Parameter(up.clone())
    pdx, pdy = backward_grad(p)
    pan_gradient_sq = ALPHA**2 * (pdx.square() + pdy.square())
    optimizer = torch.optim.LBFGS([variable], lr=1.0, max_iter=200,
                                  history_size=25, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)
    calls = 0

    def closure():
        nonlocal calls
        optimizer.zero_grad(set_to_none=True)
        dx, dy = backward_grad(variable)
        tv = torch.sqrt(pan_gradient_sq +
                        (dx.square() + dy.square()).sum(dim=1, keepdim=True)
                        + 1e-12).sum()
        low = F.avg_pool2d(variable, RATIO, RATIO)
        fidelity = (low - measured).square().sum()
        loss = tv + LAMBDA * fidelity
        loss.backward()
        calls += 1
        if calls == 1 or calls % 25 == 0:
            rmse = torch.sqrt((low - measured).square().mean()).item() * 255
            print(f"evaluation {calls} | TV={tv.item():.2f} | "
                  f"fidelity={fidelity.item():.5f} | RGB10 RMSE={rmse:.3f} DN",
                  flush=True)
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        low = F.avg_pool2d(variable, RATIO, RATIO)
        rmse = torch.sqrt((low - measured).square().mean(dim=(0, 2, 3))) * 255
        result = variable.detach().cpu().numpy()[0] * 255
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite variational output")
    save_geotiff(result, pan_ds, x, y, output)
    up_rgb = up.detach().cpu().numpy()[0] * 255
    save_preview(up_rgb, old, sfim, result, preview)
    report = {
        "method": "He et al. 2012, Eq. (5), extended total variation pansharpening",
        "paper": PAPER,
        "objective": "sum_pixels sqrt(alpha^2*|grad PAN|^2+sum_c|grad V_c|^2) + lambda*sum_c||R(V_c)-RGB10_c||^2",
        "alpha": ALPHA, "lambda": LAMBDA,
        "reduction_operator": "20x20 block average, stride 20",
        "solver": "PyTorch L-BFGS (our implementation; paper uses a primal-dual solver)",
        "iterations_max": 200, "objective_evaluations": calls,
        "crop_xy_pixels": [x, y, size], "crop_ground_m": size / 2,
        "coarse_rgb_rmse_dn": [float(v) for v in rmse.cpu().numpy()],
        "elapsed_s": round(time.monotonic() - start, 1),
        "output": str(output), "comparison": str(preview),
        "note": "Exactly the published energy; numerical solver and box reduction are implementation choices, not authors' code. Input RGB color is measured at 10m only.",
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
