#!/usr/bin/env python3
"""Gera quatro vistas RGB interpretativas da fusao PAN + NDVI.

Cada vista usa apenas uma estatistica de NDVI para a cor e a PAN para a
luminosidade e a textura. Nao e uma fotografia RGB nem uma medicao de cor
natural. As tres estatisticas de nivel usam a mesma escala de cores de terra
e vegetacao; o desvio usa verde para menor variacao e marrom para maior.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_fusao_ndvi_rgb_views.py \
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

import ambiente  # noqa: F401; inicializa os caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from osgeo import gdal
from PIL import Image


NOMES = ("Mediana", "Minimo", "Maximo", "Desvio padrao")
ARQUIVOS = ("median", "min", "max", "std")
NIVEIS = np.array([-0.18, 0.0, 0.20, 0.40, 0.65, 0.83], dtype=np.float32)
TERRA = np.array([
    [0.26, 0.36, 0.43],  # agua e NDVI negativo
    [0.57, 0.51, 0.40],  # solo claro
    [0.63, 0.57, 0.40],
    [0.51, 0.55, 0.36],
    [0.30, 0.52, 0.31],
    [0.17, 0.39, 0.23],  # vegetacao vigorosa
], dtype=np.float32)
VARIACAO = np.array([
    [0.25, 0.47, 0.31],
    [0.43, 0.53, 0.34],
    [0.62, 0.54, 0.38],
    [0.63, 0.47, 0.34],
], dtype=np.float32)


def reduzir(ds, w, h):
    mem = gdal.Translate("", ds, format="MEM", width=w, height=h,
                         resampleAlg="average")
    if mem is None:
        raise RuntimeError("nao foi possivel reduzir o raster")
    return mem.ReadAsArray().astype(np.float32)


def rgb_de_banda(banda, pan, indice, pan_escala):
    valido = banda != (-9999 if indice < 3 else 0)
    eixo = NIVEIS if indice < 3 else np.array(
        [0.065, 0.10, 0.145, 0.186], dtype=np.float32)
    paleta = TERRA if indice < 3 else VARIACAO
    cor = np.stack([np.interp(banda, eixo, paleta[:, c]) for c in range(3)], axis=-1)
    claro = np.clip((pan - pan_escala[0]) / (pan_escala[1] - pan_escala[0]), 0, 1)
    claro = 0.48 + 1.15 * np.sqrt(claro)
    cor *= claro[..., None]
    cinza = np.clip(0.12 + 0.55 * (claro - 0.48) / 1.15, 0, 1)
    cor[~valido] = cinza[~valido, None]
    return np.uint8(np.round(np.clip(cor, 0, 1) * 255))


def painel(arr, pan, escala, destino, titulo, sufixo_individual=None):
    rgb = [rgb_de_banda(arr[i], pan, i, escala) for i in range(4)]
    if sufixo_individual is not None:
        for nome, img in zip(ARQUIVOS, rgb):
            arq = destino.parent / f"ndvi_{nome}_pan_variational_rgb{sufixo_individual}.png"
            Image.fromarray(img).save(arq)
            print("[RGB]", arq, flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 15), constrained_layout=True)
    for ax, img, nome in zip(axes.flat, rgb, NOMES):
        ax.imshow(img)
        ax.set_title(f"NDVI {nome} + PAN", fontsize=15)
        ax.axis("off")
    fig.suptitle(titulo, fontsize=17)
    fig.savefig(destino, dpi=135, facecolor="white")
    plt.close(fig)
    print("[RGB 4 vistas]", destino, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--preview", required=True)
    ap.add_argument("--largura", type=int, default=1050)
    args = ap.parse_args()
    gdal.UseExceptions()
    vrt, pan, preview = (gdal.Open(p) for p in (args.vrt, args.pan, args.preview))
    if any(ds is None for ds in (vrt, pan, preview)) or vrt.RasterCount != 4:
        raise ValueError("VRT de quatro bandas, PAN ou recorte ausente")
    if (vrt.RasterXSize, vrt.RasterYSize, vrt.GetGeoTransform()) != (
            pan.RasterXSize, pan.RasterYSize, pan.GetGeoTransform()):
        raise ValueError("VRT e PAN nao estao alinhados")
    h = round(vrt.RasterYSize * args.largura / vrt.RasterXSize)
    arr = reduzir(vrt, args.largura, h)
    pano = reduzir(pan, args.largura, h)
    valido = arr[0] != -9999
    escala = tuple(float(x) for x in np.percentile(pano[valido], [2, 98]))
    if escala[1] <= escala[0]:
        raise ValueError("PAN sem faixa dinamica valida")
    pasta = Path(args.vrt).resolve().parent
    painel(arr, pano, escala, pasta / "ndvi_variational_rgb_4views_full.png",
           "Colinas: 4 vistas RGB interpretativas, cena inteira", "")
    gt, pg = vrt.GetGeoTransform(), preview.GetGeoTransform()
    cx = round((pg[0] - gt[0]) / gt[1]) + preview.RasterXSize // 2
    cy = round((pg[3] - gt[3]) / gt[5]) + preview.RasterYSize // 2
    lado = 1024
    x0, y0 = cx - lado // 2, cy - lado // 2
    zoom = vrt.ReadAsArray(x0, y0, lado, lado).astype(np.float32)
    panzoom = pan.GetRasterBand(1).ReadAsArray(x0, y0, lado, lado)
    painel(zoom, panzoom, escala, pasta / "ndvi_variational_rgb_4views_zoom.png",
           "Colinas: 4 vistas RGB interpretativas, zoom 2,56 km", "_zoom")
    (pasta / "ndvi_variational_rgb_4views.json").write_text(
        json.dumps({"fonte_vrt": str(Path(args.vrt).resolve()),
                    "pan": str(Path(args.pan).resolve()),
                    "paineis": list(ARQUIVOS), "escala_pan_p2_p98": escala,
                    "cores": "terra/vegetacao para nivel; verde/marrom para desvio",
                    "zoom_px": [x0, y0, lado, lado]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
