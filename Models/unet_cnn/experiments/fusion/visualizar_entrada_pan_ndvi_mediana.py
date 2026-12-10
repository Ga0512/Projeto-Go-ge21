#!/usr/bin/env python3
"""Compara PAN, NDVI mediano fusionado e sua vista RGB no mesmo recorte.

Os dois primeiros paineis mostram bandas numericas que entram separadamente
no modelo. O terceiro e so uma representacao RGB para inspecao humana.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_entrada_pan_ndvi_mediana.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --ndvi ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \
    --x 4096 --y 9216 --lado 1024 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/pan_ndvi_mediana_entradas_vs_rgb_zoom.png
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente  # noqa: F401; caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from osgeo import gdal

from visualizar_fusao_ndvi_rgb_views import rgb_de_banda


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--saida", required=True)
    args = ap.parse_args()
    gdal.UseExceptions()
    pan_ds, ndvi_ds = gdal.Open(args.pan), gdal.Open(args.ndvi)
    if any(ds is None for ds in (pan_ds, ndvi_ds)):
        raise ValueError("PAN ou NDVI ausente")
    if (pan_ds.RasterXSize, pan_ds.RasterYSize,
        pan_ds.GetGeoTransform()) != (ndvi_ds.RasterXSize,
                                      ndvi_ds.RasterYSize,
                                      ndvi_ds.GetGeoTransform()):
        raise ValueError("PAN e NDVI nao estao na mesma grade")
    x, y, lado = args.x, args.y, args.lado
    pan = pan_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    ndvi = ndvi_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    valid = np.isfinite(ndvi) & (ndvi != -9999)
    pasta = Path(args.saida).resolve().parent
    escala_pan = json.loads((pasta / "ndvi_variational_rgb_4views.json").read_text(
        encoding="utf-8"))["escala_pan_p2_p98"]
    ndvi_low, ndvi_high = (float(v) for v in np.percentile(ndvi[valid], [2, 98]))
    rgb = rgb_de_banda(ndvi, pan, 0, escala_pan)

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.2), constrained_layout=True)
    pan_img = axes[0].imshow(pan, cmap="gray", vmin=escala_pan[0],
                             vmax=escala_pan[1])
    axes[0].set_title("Entrada 1: PAN original (2,5 m)", fontsize=14)
    fig.colorbar(pan_img, ax=axes[0], fraction=0.045, pad=0.02,
                 label="intensidade PAN")
    ndvi_img = axes[1].imshow(np.ma.masked_where(~valid, ndvi), cmap="gray",
                              vmin=ndvi_low, vmax=ndvi_high)
    axes[1].set_title("Entrada 2: NDVI mediana fusionado (2,5 m)", fontsize=14)
    fig.colorbar(ndvi_img, ax=axes[1], fraction=0.045, pad=0.02,
                 label="NDVI")
    axes[2].imshow(rgb)
    axes[2].set_title("Vista RGB: PAN + NDVI (so visualizacao)", fontsize=14)
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Mesmo recorte de Colinas com as tres classes", fontsize=16)
    fig.savefig(args.saida, dpi=145, facecolor="white")
    plt.close(fig)
    print("[comparacao]", Path(args.saida).resolve(), flush=True)
    print("[faixas] PAN", escala_pan, "NDVI", [ndvi_low, ndvi_high], flush=True)


if __name__ == "__main__":
    main()
