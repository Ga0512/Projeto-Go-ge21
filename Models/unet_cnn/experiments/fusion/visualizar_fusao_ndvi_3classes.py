#!/usr/bin/env python3
"""Mostra a fusao RGB onde a mascara de Colinas tem as tres classes.

Gera quatro zooms individuais com o mesmo recorte e uma sobreposicao dos
rotulos originais: 3 vegetacao, 15 nao vegetacao, 33 agua.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_fusao_ndvi_3classes.py \
    --vrt ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_temporal_pan_variational_2p5m.vrt \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --mascara ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif \
    --x 4096 --y 9216 --lado 1024
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import sys
from pathlib import Path

import ambiente  # noqa: F401; caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from osgeo import gdal

from visualizar_fusao_ndvi_rgb_views import painel, rgb_de_banda


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--mascara", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--mapbiomas", action="store_true",
                    help="agrupar codigos MapBiomas 2007 em 3 classes")
    args = ap.parse_args()
    gdal.UseExceptions()
    vrt, pan, mask = (gdal.Open(p) for p in (args.vrt, args.pan, args.mascara))
    if any(ds is None for ds in (vrt, pan, mask)) or vrt.RasterCount != 4:
        raise ValueError("VRT, PAN ou mascara ausente")
    for ds in (pan, mask):
        if (ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) != (
                vrt.RasterXSize, vrt.RasterYSize, vrt.GetGeoTransform()):
            raise ValueError("rasters nao compartilham a mesma grade")
    x, y, lado = args.x, args.y, args.lado
    if not (0 <= x <= vrt.RasterXSize - lado and
            0 <= y <= vrt.RasterYSize - lado):
        raise ValueError("zoom fora da cena")
    original = mask.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    if args.mapbiomas:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4] /
                               "Data" / "scripts" / "modelos"))
        from config import CLASS_MAP
        rotulo = np.zeros_like(original)
        for codigo, indice in CLASS_MAP.items():
            rotulo[original == codigo] = (3 if indice in (0, 1) else
                                          15 if indice == 2 else 33)
        desconhecidos = np.unique(original[(original != 0) & (rotulo == 0)])
        if desconhecidos.size:
            raise ValueError(f"codigos MapBiomas desconhecidos: {desconhecidos}")
        tag = "mapbiomas2007_"
        titulo = "Colinas: MapBiomas 2007 (30 m), 3 classes"
    else:
        rotulo = original
        tag = ""
        titulo = "Colinas: area com vegetacao, nao vegetacao e agua"
    hist = np.bincount(rotulo.ravel(), minlength=256)
    valores = {"vegetacao": int(hist[3]), "nao_vegetacao": int(hist[15]),
               "agua": int(hist[33])}
    if min(valores.values()) == 0:
        raise ValueError("zoom nao contem as tres classes")
    total = sum(valores.values())
    arr = vrt.ReadAsArray(x, y, lado, lado).astype(np.float32)
    pano = pan.GetRasterBand(1).ReadAsArray(x, y, lado, lado).astype(np.float32)
    cobertura = float(np.mean((arr[0] != -9999) & (arr[1] != -9999) &
                             (arr[2] != -9999) & (arr[3] != 0)))
    pasta = Path(args.vrt).resolve().parent
    escala = json.loads((pasta / "ndvi_variational_rgb_4views.json").read_text(
        encoding="utf-8"))["escala_pan_p2_p98"]
    destino = pasta / f"ndvi_variational_rgb_4views_{tag}3classes_zoom.png"
    painel(arr, pano, escala, destino, titulo,
           f"_{tag}3classes_zoom")

    rgb = rgb_de_banda(arr[0], pano, 0, escala).astype(np.float32) / 255
    cores = {3: (0.12, 0.75, 0.24), 15: (0.98, 0.21, 0.16),
             33: (0.11, 0.42, 0.95)}
    for codigo, cor in cores.items():
        selecao = rotulo == codigo
        rgb[selecao] = 0.52 * rgb[selecao] + 0.48 * np.array(cor)
    fig, ax = plt.subplots(figsize=(11, 11), constrained_layout=True)
    ax.imshow(rgb)
    ax.axis("off")
    ax.set_title(f"{titulo} sobre RGB (NDVI mediana + PAN)", fontsize=15)
    fig.legend(handles=[Patch(facecolor=cor, label=nome) for cor, nome in zip(
        cores.values(), ("Vegetacao", "Nao vegetacao", "Agua"))],
        loc="lower center", ncol=3, fontsize=12)
    prova = pasta / f"ndvi_variational_rgb_{tag}3classes_rotulos.png"
    fig.savefig(prova, dpi=130, facecolor="white")
    plt.close(fig)
    print("[rotulos]", prova, flush=True)

    relatorio = {"x": x, "y": y, "lado_px": lado,
                 "lado_m": lado * abs(vrt.GetGeoTransform()[1]),
                 "fonte_mascara": str(Path(args.mascara).resolve()),
                 "mascara_mapbiomas_2007_30m": args.mapbiomas,
                 "pixels": valores,
                 "percentual_entre_rotulados": {
                     k: round(v / total * 100, 2) for k, v in valores.items()},
                 "cobertura_ndvi_pct": round(cobertura * 100, 2)}
    caminho = pasta / f"ndvi_variational_rgb_{tag}3classes_zoom.json"
    caminho.write_text(json.dumps(relatorio, indent=2), encoding="utf-8")
    print("[3 classes]", json.dumps(relatorio, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
