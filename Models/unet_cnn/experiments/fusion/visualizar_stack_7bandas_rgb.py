#!/usr/bin/env python3
"""Cria uma imagem RGB unica a partir das sete bandas de um VRT.

Cada banda e padronizada no recorte; PCA reduz os sete canais a tres canais
visuais. O PNG e uma visualizacao, enquanto o VRT preserva os sete valores.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_stack_7bandas_rgb.py \
    --vrt ../Data/dados/spot5/colinas_do_sul/fusion/spot5_colinas_7bandas_ndvi_variational.vrt \
    --x 4096 --y 9216 --lado 1024
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente  # noqa: F401; caches antes de matplotlib
import numpy as np
from osgeo import gdal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--saida")
    args = ap.parse_args()
    gdal.UseExceptions()
    vrt = gdal.Open(args.vrt)
    if vrt is None or vrt.RasterCount != 7:
        raise ValueError("VRT deve conter sete bandas")
    data = vrt.ReadAsArray(args.x, args.y, args.lado, args.lado).astype(np.float32)
    canais = data.reshape(7, -1).T
    valido = np.all(np.isfinite(canais), axis=1)
    for i in range(7):
        nodata = vrt.GetRasterBand(i + 1).GetNoDataValue()
        if nodata is not None:
            valido &= canais[:, i] != nodata
    if valido.sum() < 1000:
        raise ValueError("recorte sem cobertura suficiente nas sete bandas")
    media = canais[valido].mean(axis=0)
    desvio = canais[valido].std(axis=0)
    if np.any(desvio < 1e-8):
        raise ValueError("banda constante no recorte")
    normalizado = (canais[valido] - media) / desvio
    gerador = np.random.default_rng(42)
    amostra = normalizado[gerador.choice(len(normalizado),
                                        size=min(50000, len(normalizado)),
                                        replace=False)]
    cov = np.cov(amostra, rowvar=False)
    autoval, autovet = np.linalg.eigh(cov)
    ordem = np.argsort(autoval)[::-1]
    autoval, componentes = autoval[ordem], autovet[:, ordem[:3]]
    # Fixar sinais deixa o resultado reprodutivel e facilita inspecionar.
    for i in range(3):
        j = np.argmax(np.abs(componentes[:, i]))
        if componentes[j, i] < 0:
            componentes[:, i] *= -1
    proj = normalizado @ componentes
    limites = np.percentile(proj, [1, 99], axis=0)
    rgb_valido = np.clip((proj - limites[0]) / (limites[1] - limites[0]), 0, 1)
    rgb = np.zeros((len(canais), 3), dtype=np.float32)
    rgb[valido] = rgb_valido
    rgb = rgb.reshape(args.lado, args.lado, 3)
    saida = Path(args.saida) if args.saida else Path(args.vrt).with_suffix(".rgb_7bandas.png")
    saida.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(saida, rgb)
    meta = {
        "metodo": "PCA de sete bandas padronizadas; componentes 1, 2 e 3 em R, G e B",
        "bandas": [vrt.GetRasterBand(i+1).GetDescription() for i in range(7)],
        "recorte": [args.x, args.y, args.lado, args.lado],
        "cobertura_sete_bandas_pct": round(100 * float(valido.mean()), 2),
        "variancia_explicada_pct": (100 * autoval[:3] / autoval.sum()).round(2).tolist(),
        "pesos_pca": np.round(componentes, 4).tolist(),
        "nota": "RGB falso apenas para visualizacao; o modelo recebe os sete canais numericos do VRT",
    }
    saida.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[RGB sete bandas] {saida}", flush=True)
    print(f"[variancia] {meta['variancia_explicada_pct']}", flush=True)
    print(f"[cobertura] {meta['cobertura_sete_bandas_pct']}%", flush=True)


if __name__ == "__main__":
    main()
