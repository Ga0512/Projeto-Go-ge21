#!/usr/bin/env python3
"""Mostra quatro estatisticas NDVI fusionadas em quatro paines coloridos.

Cada painel representa uma banda independente em pseudocor RGB; nenhuma banda
e misturada com outra. Mediana, minimo e maximo compartilham a mesma escala de
cores. O desvio padrao usa escala propria. Fora do NDVI, aparece a PAN escura.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_fusao_ndvi_4views.py \
    --vrt ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_temporal_pan_variational_2p5m.vrt \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --preview ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_std_pan_variational_preview_2p5m.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente  # noqa: F401: caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from osgeo import gdal


NOMES = ["NDVI mediana", "NDVI mínimo", "NDVI máximo", "NDVI desvio padrão"]


def _reduzir(ds, w, h):
    mem = gdal.Translate("", ds, format="MEM", width=w, height=h,
                         resampleAlg="average")
    if mem is None:
        raise RuntimeError("nao foi possivel reduzir raster para PNG")
    return mem.ReadAsArray().astype(np.float32)


def _renderizar(arr, pan, escalas, destino, titulo, dpi):
    fig, axes = plt.subplots(2, 2, figsize=(14, 15), constrained_layout=True)
    cmap = plt.get_cmap("turbo")
    pan_gray = np.clip((pan - 40) / 150, 0, 1) * 0.42
    for i, ax in enumerate(axes.flat):
        nodata = -9999 if i < 3 else 0
        valid = arr[i] != nodata
        low, high = escalas[0 if i < 3 else 1]
        norm = Normalize(vmin=low, vmax=high, clip=True)
        cor = cmap(norm(arr[i]))[..., :3]
        cor[~valid] = pan_gray[~valid, None]
        ax.imshow(cor)
        ax.set_title(NOMES[i], fontsize=15)
        ax.axis("off")
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                     fraction=0.035, pad=0.01, label="NDVI")
    fig.suptitle(titulo, fontsize=17)
    fig.savefig(destino, dpi=dpi, facecolor="white")
    plt.close(fig)
    print("[4 views]", destino, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--preview", required=True)
    ap.add_argument("--largura", type=int, default=1050)
    args = ap.parse_args()
    gdal.UseExceptions()
    vrt = gdal.Open(args.vrt)
    pan = gdal.Open(args.pan)
    preview = gdal.Open(args.preview)
    if any(d is None for d in (vrt, pan, preview)) or vrt.RasterCount != 4:
        raise ValueError("VRT de quatro bandas, PAN ou recorte ausente")
    if (vrt.RasterXSize, vrt.RasterYSize, vrt.GetGeoTransform()) != (
            pan.RasterXSize, pan.RasterYSize, pan.GetGeoTransform()):
        raise ValueError("VRT e PAN nao compartilham a mesma grade")
    h = round(vrt.RasterYSize * args.largura / vrt.RasterXSize)
    arr = _reduzir(vrt, args.largura, h)
    pano = _reduzir(pan, args.largura, h)
    base = np.concatenate([arr[i][arr[i] != -9999] for i in range(3)])
    std = arr[3][arr[3] > 0]
    escalas = [tuple(float(v) for v in np.percentile(base, [1, 99])),
               tuple(float(v) for v in np.percentile(std, [1, 99]))]
    pasta = Path(args.vrt).resolve().parent
    full = pasta / "ndvi_variational_4views_full.png"
    _renderizar(arr, pano, escalas, full,
                "Colinas — quatro bandas fusionadas, cena inteira", 135)

    gt, pg = vrt.GetGeoTransform(), preview.GetGeoTransform()
    cx = round((pg[0] - gt[0]) / gt[1]) + preview.RasterXSize // 2
    cy = round((pg[3] - gt[3]) / gt[5]) + preview.RasterYSize // 2
    lado = 1024
    x0, y0 = cx - lado // 2, cy - lado // 2
    zoom = vrt.ReadAsArray(x0, y0, lado, lado).astype(np.float32)
    panzoom = pan.GetRasterBand(1).ReadAsArray(x0, y0, lado, lado)
    detalhado = pasta / "ndvi_variational_4views_zoom.png"
    _renderizar(zoom, panzoom, escalas, detalhado,
                "Colinas — quatro bandas fusionadas, zoom 2,56 km", 150)
    (pasta / "ndvi_variational_4views.json").write_text(
        json.dumps({"fonte": str(Path(args.vrt).resolve()),
                    "paineis": NOMES, "colormap": "turbo",
                    "escalas": escalas, "zoom_px": [x0, y0, lado, lado]},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
