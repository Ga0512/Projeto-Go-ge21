#!/usr/bin/env python3
"""Empilha PAN, duas texturas e quatro NDVIs fusionados em VRT e PNG.

O VRT referencia os sete GeoTIFFs sem copiá-los; cada banda mantém seus
valores originais. O PNG mostra as bandas em cinza, com contraste ajustado
apenas para visualização. A oitava vista RGB é um preview, não uma banda.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/visualizar_stack_7bandas_fusionadas.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --glcm ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s_glcm_v26.tif \
    --rugosidade ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s_rugosidade_v26.tif \
    --mediana ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \
    --minimo ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_min_pan_variational_2p5m.tif \
    --maximo ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_max_pan_variational_2p5m.tif \
    --desvio ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_std_pan_variational_2p5m.tif \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/spot5_colinas_7bandas_ndvi_variational.vrt \
    --x 4096 --y 9216 --lado 1024
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import ambiente  # noqa: F401; caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from osgeo import gdal, osr

from visualizar_fusao_ndvi_rgb_views import rgb_de_banda


NOMES = ("PAN", "GLCM_Entropia", "Rugosidade_STD_Gradiente",
         "NDVI_median_fused", "NDVI_min_fused", "NDVI_max_fused",
         "NDVI_stdDev_fused")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for nome in ("pan", "glcm", "rugosidade", "mediana", "minimo", "maximo",
                 "desvio", "saida"):
        ap.add_argument("--"+nome, required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    args = ap.parse_args()
    gdal.UseExceptions()
    fontes = [Path(getattr(args, nome)).resolve() for nome in
              ("pan", "glcm", "rugosidade", "mediana", "minimo", "maximo",
               "desvio")]
    ds_list = [gdal.Open(str(p)) for p in fontes]
    if any(ds is None or ds.RasterCount != 1 for ds in ds_list):
        raise ValueError("cada fonte deve existir e ter exatamente uma banda")
    base = ds_list[0]
    crs_base = osr.SpatialReference(wkt=base.GetProjection())
    for nome, ds in zip(NOMES[1:], ds_list[1:]):
        crs = osr.SpatialReference(wkt=ds.GetProjection())
        if ((ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) !=
            (base.RasterXSize, base.RasterYSize, base.GetGeoTransform()) or
            not crs.IsSame(crs_base)):
            raise ValueError(f"{nome} nao esta alinhada a PAN")
    x, y, lado = args.x, args.y, args.lado
    if not (0 <= x <= base.RasterXSize-lado and
            0 <= y <= base.RasterYSize-lado):
        raise ValueError("recorte fora da cena")
    saida = Path(args.saida).resolve()
    saida.parent.mkdir(parents=True, exist_ok=True)
    if saida.exists():
        raise FileExistsError(saida)
    vrt = gdal.BuildVRT(str(saida), [str(p) for p in fontes], separate=True)
    if vrt is None or vrt.RasterCount != 7:
        raise RuntimeError("falhou o empilhamento VRT")
    for i, nome in enumerate(NOMES, start=1):
        vrt.GetRasterBand(i).SetDescription(nome)
    vrt.FlushCache()
    vrt = None
    # Caminhos relativos funcionam tanto no WSL quanto no QGIS do Windows.
    arvore = ET.parse(saida)
    nos = arvore.findall(".//SourceFilename")
    if len(nos) != 7:
        raise RuntimeError("VRT nao tem sete fontes individuais")
    for no, fonte in zip(nos, fontes):
        no.text = os.path.relpath(fonte, saida.parent).replace("\\", "/")
        no.set("relativeToVRT", "1")
    arvore.write(saida, encoding="UTF-8", xml_declaration=False)
    empilhado = gdal.Open(str(saida))
    if empilhado is None or empilhado.RasterCount != 7:
        raise RuntimeError("VRT final nao abre com sete bandas")
    arr = empilhado.ReadAsArray(x, y, lado, lado)
    if arr.shape != (7, lado, lado):
        raise RuntimeError("recorte do VRT com shape inesperado")
    escala_pan = json.loads((saida.parent/"ndvi_variational_rgb_4views.json").read_text(
        encoding="utf-8"))["escala_pan_p2_p98"]
    rgb = rgb_de_banda(arr[3], arr[0], 0, escala_pan)
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), constrained_layout=True)
    limites = {}
    for i, (ax, nome) in enumerate(zip(axes.flat, NOMES)):
        nodata = empilhado.GetRasterBand(i+1).GetNoDataValue()
        valido = np.isfinite(arr[i]) & (arr[i] != nodata)
        if not np.any(valido):
            raise ValueError(f"banda {nome} sem pixels validos no recorte")
        low, high = (float(v) for v in np.percentile(arr[i][valido], [2, 98]))
        limites[nome] = {"p2": low, "p98": high,
                         "cobertura_pct": round(100*float(valido.mean()), 2)}
        ax.imshow(np.ma.masked_where(~valido, arr[i]), cmap="gray",
                  vmin=low, vmax=high)
        ax.set_title(f"{i+1}. {nome}", fontsize=12)
        ax.axis("off")
    axes.flat[7].imshow(rgb)
    axes.flat[7].set_title("Vista RGB da mediana (nao entra no modelo)", fontsize=11)
    axes.flat[7].axis("off")
    fig.suptitle("Colinas SPOT5: sete bandas numericas, mesmo recorte", fontsize=16)
    png = saida.with_suffix(".preview_7bandas.png")
    fig.savefig(png, dpi=145, facecolor="white")
    plt.close(fig)
    manifesto = saida.with_suffix(".json")
    manifesto.write_text(json.dumps({"ordem": list(NOMES),
        "fontes": [str(p) for p in fontes], "recorte": [x, y, lado, lado],
        "limites_visuais": limites,
        "nota": "VRT sem copia; bandas numericas sem z-score de treino"},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VRT]", saida, flush=True)
    print("[7 bandas]", png, flush=True)
    print("[inspecao]", json.dumps(limites, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
