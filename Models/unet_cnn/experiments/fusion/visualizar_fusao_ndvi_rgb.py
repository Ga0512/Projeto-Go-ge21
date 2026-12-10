#!/usr/bin/env python3
"""Visualiza as quatro bandas NDVI fusionadas como RGB temporal.

R = NDVI_max - NDVI_median (excursao acima da mediana)
G = NDVI_median - NDVI_min (excursao abaixo da mediana)
B = NDVI_stdDev (variabilidade temporal)

As tres cores usam as quatro bandas; fora da cobertura do NDVI, a PAN aparece
em cinza escuro. O PNG e uma visualizacao, nao uma imagem RGB verdadeira.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_fusao_ndvi_rgb.py \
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
from osgeo import gdal


def ler_reduzido(src, largura, altura):
    mem = gdal.Translate("", src, format="MEM", width=largura, height=altura,
                         resampleAlg="average")
    if mem is None:
        raise RuntimeError("falhou a reducao para PNG")
    return mem.ReadAsArray().astype(np.float32)


def mascara(arr):
    return (arr[0] > -9000) & (arr[1] > -9000) & (arr[2] > -9000) & (arr[3] > 0)


def componentes(arr):
    return np.stack((np.maximum(arr[2] - arr[0], 0),
                     np.maximum(arr[0] - arr[1], 0),
                     np.maximum(arr[3], 0)), axis=-1)


def rgb_temporal(arr, pan, limites):
    valido = mascara(arr)
    vals = componentes(arr)
    rgb = np.zeros(vals.shape, dtype=np.float32)
    for i, (baixo, alto) in enumerate(limites):
        rgb[..., i] = np.clip((vals[..., i] - baixo) /
                              max(alto - baixo, 1e-9), 0, 1) ** 0.8
    fundo = np.clip((pan - 40) / 150, 0, 1) * 0.42
    rgb[~valido] = fundo[~valido, None]
    return rgb, valido


def salvar_png(rgb, titulo, caminho, dpi):
    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.imshow(rgb)
    ax.set_title(titulo, fontsize=12)
    ax.axis("off")
    fig.savefig(caminho, dpi=dpi, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--preview", required=True, help="GeoTIFF de recorte da mesma grade")
    ap.add_argument("--largura", type=int, default=1400)
    args = ap.parse_args()
    gdal.UseExceptions()
    vrt = gdal.Open(args.vrt)
    pan = gdal.Open(args.pan)
    preview = gdal.Open(args.preview)
    if any(d is None for d in (vrt, pan, preview)) or vrt.RasterCount != 4:
        raise ValueError("VRT de quatro bandas, PAN ou preview indisponivel")
    if (vrt.RasterXSize, vrt.RasterYSize, vrt.GetGeoTransform()) != (
            pan.RasterXSize, pan.RasterYSize, pan.GetGeoTransform()):
        raise ValueError("VRT e PAN fora da mesma grade")
    altura = round(vrt.RasterYSize * args.largura / vrt.RasterXSize)
    arr = ler_reduzido(vrt, args.largura, altura)
    pan_full = ler_reduzido(pan, args.largura, altura)
    valido = mascara(arr)
    comp = componentes(arr)
    limites = []
    for i in range(3):
        baixo, alto = np.percentile(comp[..., i][valido], [2, 98])
        limites.append((float(baixo), float(alto)))
    rgb_full, _ = rgb_temporal(arr, pan_full, limites)

    pasta = Path(args.vrt).resolve().parent
    destino_full = pasta / "ndvi_temporal_pan_variational_rgb_full.png"
    salvar_png(rgb_full,
               "Colinas | RGB temporal: R=max-mediana, G=mediana-min, B=desvio",
               destino_full, 150)
    print("[rgb] cena inteira ->", destino_full, flush=True)

    gt, pgt = vrt.GetGeoTransform(), preview.GetGeoTransform()
    cx = round((pgt[0] - gt[0]) / gt[1]) + preview.RasterXSize // 2
    cy = round((pgt[3] - gt[3]) / gt[5]) + preview.RasterYSize // 2
    lado = 1024
    x0, y0 = cx - lado // 2, cy - lado // 2
    zoom = vrt.ReadAsArray(x0, y0, lado, lado).astype(np.float32)
    pan_zoom = pan.GetRasterBand(1).ReadAsArray(x0, y0, lado, lado)
    rgb_zoom, _ = rgb_temporal(zoom, pan_zoom, limites)
    destino_zoom = pasta / "ndvi_temporal_pan_variational_rgb_zoom.png"
    salvar_png(rgb_zoom,
               "Colinas | RGB temporal, zoom 2,56 km | mesma escala de cores",
               destino_zoom, 170)
    print("[rgb] zoom ->", destino_zoom, flush=True)

    rel = {"fonte": str(Path(args.vrt).resolve()),
           "bandas": ["NDVI_median", "NDVI_min", "NDVI_max", "NDVI_stdDev"],
           "rgb": ["max - mediana", "mediana - min", "stdDev"],
           "percentis_por_canal": "2-98 calculados na vista geral valida",
           "limites": limites, "largura_preview": args.largura,
           "fracao_ndvi_na_vista_geral": float(valido.mean()),
           "zoom_janela_px": [x0, y0, lado, lado]}
    (pasta / "ndvi_temporal_pan_variational_rgb.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
