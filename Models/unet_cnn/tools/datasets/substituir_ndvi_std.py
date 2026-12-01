#!/usr/bin/env python3
"""Preserva seis bandas de um dataset e troca a sétima pelo NDVI_stdDev antigo.

O raster de desvio já está em z-score na grade da cena. A leitura por janela
usa a mesma reprojeção de inferencia_cena.py. Máscaras, patches e splits são
idênticos à origem; arquivos concluídos são reaproveitados ao retomar.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/substituir_ndvi_std.py \
    --origem ../Data/dados/datasets/spot5_colinas_v28 \
    --saida ../Data/dados/datasets/spot5_colinas_v29 \
    --std ../Data/dados/spot5/colinas_do_sul/original/colinas_ndvi_std_utm22s.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import ambiente  # noqa: F401: configura caches antes de bibliotecas científicas
import numpy as np
from osgeo import gdal

from ndvi_temporal import ler_extra


BANDAS = ["PAN", "GLCM_Entropia", "Rugosidade_STD_Gradiente",
          "NDVI_median", "NDVI_min", "NDVI_max", "NDVI_stdDev"]
gdal.UseExceptions()


def sha256(caminho):
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def copiar_arvore(origem, destino):
    if not origem.is_dir():
        return
    for arquivo in origem.rglob("*"):
        if not arquivo.is_file():
            continue
        alvo = destino / arquivo.relative_to(origem)
        alvo.parent.mkdir(parents=True, exist_ok=True)
        if alvo.is_file() and alvo.stat().st_size == arquivo.stat().st_size:
            continue
        alvo.unlink(missing_ok=True)
        try:
            os.link(arquivo, alvo)
        except OSError:
            shutil.copy2(arquivo, alvo)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origem", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--std", required=True, type=Path)
    ap.add_argument("--limite", type=int, default=0,
                    help="gera só N patches para conferir antes de completar")
    a = ap.parse_args()
    origem, saida, std = a.origem.resolve(), a.saida.resolve(), a.std.resolve()
    if origem == saida:
        ap.error("origem e saída devem ser diferentes")
    if not std.is_file():
        ap.error("raster std não encontrado: " + str(std))
    receita = json.loads((origem / "receita.json").read_text(encoding="utf-8"))
    if receita["bandas"] != BANDAS:
        ap.error("a origem precisa das sete bandas na ordem esperada")
    arquivos = sorted((origem / "images").glob("*.tif"))
    if not arquivos:
        ap.error("origem sem imagens")
    raster = gdal.Open(str(std))
    if raster.RasterCount != 1:
        ap.error("--std precisa ser um GeoTIFF de uma banda")
    imagens = saida / "images"
    imagens.mkdir(parents=True, exist_ok=True)
    inicio, novos = time.monotonic(), 0
    processar = arquivos[:a.limite] if a.limite else arquivos
    for indice, caminho in enumerate(processar, 1):
        destino = imagens / caminho.name
        if destino.is_file():
            continue
        entrada = gdal.Open(str(caminho))
        if entrada.RasterCount != 7:
            raise ValueError("patch sem sete bandas: " + str(caminho))
        w, h = entrada.RasterXSize, entrada.RasterYSize
        dados = entrada.ReadAsArray().astype(np.float32)
        dados[6] = ler_extra(raster, entrada.GetProjection(),
                             entrada.GetGeoTransform(), 0, 0, w, h)
        if not np.isfinite(dados).all():
            raise ValueError("valor não finito em " + str(caminho))
        temp = destino.with_suffix(".tmp.tif")
        temp.unlink(missing_ok=True)
        out = gdal.GetDriverByName("GTiff").Create(
            str(temp), w, h, 7, gdal.GDT_Float32,
            options=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3",
                     "BIGTIFF=IF_SAFER", "NUM_THREADS=2"])
        out.SetGeoTransform(entrada.GetGeoTransform())
        out.SetProjection(entrada.GetProjection())
        for banda, valores in enumerate(dados, 1):
            out.GetRasterBand(banda).WriteArray(valores)
            out.GetRasterBand(banda).SetDescription(BANDAS[banda - 1])
        out = entrada = None
        os.replace(temp, destino)
        novos += 1
        if indice % 100 == 0 or indice == len(processar):
            print("%d/%d | novos %d | %.0fs" %
                  (indice, len(processar), novos, time.monotonic() - inicio),
                  flush=True)
    if a.limite:
        print("[piloto] confira e rode sem --limite", flush=True)
        return
    if len(list(imagens.glob("*.tif"))) != len(arquivos):
        raise RuntimeError("número de imagens diferente da origem")
    for pasta in ("masks", "splits", "visualizacao"):
        copiar_arvore(origem / pasta, saida / pasta)
    shutil.copy2(origem / "manifest.csv", saida / "manifest.csv")
    receita["derivado_de"] = {
        "dataset": origem.name,
        "bandas_1_a_6": "idênticas à origem",
        "banda_7": "NDVI_stdDev z-score do raster antigo de Colinas",
        "fonte_std": str(std),
        "sha256_std": sha256(std),
        "patches_mascaras_splits": "idênticos à origem",
    }
    temp = saida / "receita.json.tmp"
    temp.write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    os.replace(temp, saida / "receita.json")
    print("[pronto] %d patches | %d novos | %.0fs" %
          (len(arquivos), novos, time.monotonic() - inicio), flush=True)


if __name__ == "__main__":
    main()
