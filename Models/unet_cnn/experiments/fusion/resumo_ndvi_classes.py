#!/usr/bin/env python3
"""Resume NDVI mediano fusionado por classe da mascara manual.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/resumo_ndvi_classes.py \
    --ndvi ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \
    --mascara ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif \
    --x 4096 --y 9216 --lado 1024 \
    --relatorio ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_fusion_threshold_3classes.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente  # noqa: F401
import numpy as np
from osgeo import gdal


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--mascara", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--relatorio", required=True)
    args = ap.parse_args()
    gdal.UseExceptions()
    a, b = gdal.Open(args.ndvi), gdal.Open(args.mascara)
    if a is None or b is None or (a.RasterXSize, a.RasterYSize,
                                  a.GetGeoTransform()) != (b.RasterXSize,
                                                              b.RasterYSize,
                                                              b.GetGeoTransform()):
        raise ValueError("NDVI e mascara ausentes ou desalinhados")
    s = (args.x, args.y, args.lado, args.lado)
    ndvi = a.GetRasterBand(1).ReadAsArray(*s)
    mask = b.GetRasterBand(1).ReadAsArray(*s)
    percentis = [1, 5, 25, 50, 75, 95, 99]
    resumo = {}
    for codigo, nome in ((3, "vegetacao"), (15, "nao_vegetacao"), (33, "agua")):
        vals = ndvi[(mask == codigo) & np.isfinite(ndvi) & (ndvi != -9999)]
        resumo[nome] = {"pixels": int(vals.size),
                        "percentis": dict(zip((str(p) for p in percentis),
                                              (float(v) for v in np.percentile(vals, percentis))))}
    path = Path(args.relatorio)
    rel = json.loads(path.read_text(encoding="utf-8"))
    rel["ndvi_por_classe_manual"] = resumo
    path.write_text(json.dumps(rel, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
