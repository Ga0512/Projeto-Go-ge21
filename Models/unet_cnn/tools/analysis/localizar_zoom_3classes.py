#!/usr/bin/env python3
"""Localiza recorte de Colinas com vegetacao, nao vegetacao e agua.

Varre a mascara original em janelas espaciais e prioriza o menor numero de
pixels entre as tres classes, para evitar que uma classe apareca so por acaso.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/analysis/localizar_zoom_3classes.py \
    --mascara ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import heapq
import sys
from pathlib import Path

import ambiente  # noqa: F401
import numpy as np
from osgeo import gdal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mascara", required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--passo", type=int, default=512)
    ap.add_argument("--mapbiomas", action="store_true",
                    help="agrupar codigos originais do MapBiomas em 3 classes")
    args = ap.parse_args()
    gdal.UseExceptions()
    ds = gdal.Open(args.mascara)
    if ds is None or ds.RasterCount != 1:
        raise ValueError("mascara ausente ou nao unica")
    band = ds.GetRasterBand(1)
    if args.mapbiomas:
        sys.path.insert(0, str(Path(__file__).resolve().parents[4] /
                               "Data" / "scripts" / "modelos"))
        from config import CLASS_MAP
        veg_codigos = [k for k, v in CLASS_MAP.items() if v in (0, 1)]
        nao_codigos = [k for k, v in CLASS_MAP.items() if v == 2]
        agua_codigos = [k for k, v in CLASS_MAP.items() if v == 3]
    else:
        veg_codigos, nao_codigos, agua_codigos = [3], [15], [33]
    melhores = []
    examinadas = 0
    tres = 0
    for y in range(0, ds.RasterYSize - args.lado + 1, args.passo):
        for x in range(0, ds.RasterXSize - args.lado + 1, args.passo):
            arr = band.ReadAsArray(x, y, args.lado, args.lado)
            hist = np.bincount(arr.ravel(), minlength=256)
            veg, nao, agua = (int(sum(hist[c] for c in codigos)) for codigos in
                              (veg_codigos, nao_codigos, agua_codigos))
            examinadas += 1
            if min(veg, nao, agua) == 0:
                continue
            tres += 1
            # Equilibrio entre as classes dentro da area rotulada.
            minimo = min(veg, nao, agua)
            pontuacao = (minimo, veg + nao + agua)
            candidato = (pontuacao, x, y, veg, nao, agua)
            if len(melhores) < 12:
                heapq.heappush(melhores, candidato)
            elif candidato > melhores[0]:
                heapq.heapreplace(melhores, candidato)
        if y % 4096 == 0:
            print(f"[varredura] y={y} janelas={examinadas} com 3 classes={tres}",
                  flush=True)
    print(f"Total: {examinadas} janelas; {tres} com as 3 classes", flush=True)
    for score, x, y, veg, nao, agua in sorted(melhores, reverse=True):
        total = veg + nao + agua
        print(f"x={x} y={y} | veg={veg} ({veg/total:.1%}) "
              f"nao={nao} ({nao/total:.1%}) agua={agua} ({agua/total:.1%}) "
              f"rotulado={total/args.lado**2:.1%} score={score[0]}", flush=True)
    # A mesma janela usada no experimento com a mascara manual.
    arr = band.ReadAsArray(4096, 9216, args.lado, args.lado)
    hist = np.bincount(arr.ravel(), minlength=256)
    veg, nao, agua = (int(sum(hist[c] for c in codigos)) for codigos in
                      (veg_codigos, nao_codigos, agua_codigos))
    print(f"Mesmo recorte manual x=4096 y=9216: veg={veg} "
          f"nao={nao} agua={agua}", flush=True)


if __name__ == "__main__":
    main()
