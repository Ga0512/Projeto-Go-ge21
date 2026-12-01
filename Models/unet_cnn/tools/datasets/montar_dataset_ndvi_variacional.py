#!/usr/bin/env python3
"""Troca as quatro bandas NDVI de um dataset 7b pelas versões fusionadas.

Mantém PAN, texturas, patches, máscaras e splits da origem. As bandas
fusionadas são lidas na mesma grade de 2,5 m e normalizadas com a média e o
desvio do NDVI original registrados na receita, preservando a escala do treino.
Pixels sem NDVI recebem zero (média no espaço z-score).

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/montar_dataset_ndvi_variacional.py \
    --origem ../Data/dados/datasets/spot5_colinas_v32_7b \
    --saida ../Data/dados/datasets/spot5_colinas_v33_7b_fusion \
    --vrt ../Data/dados/spot5/colinas_do_sul/fusion/spot5_colinas_7bandas_ndvi_variational.vrt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time

import ambiente  # noqa: F401; configuração de caches do projeto
import numpy as np
from osgeo import gdal, osr


NOMES = ["PAN", "GLCM_Entropia", "Rugosidade_STD_Gradiente",
         "NDVI_median", "NDVI_min", "NDVI_max", "NDVI_stdDev"]


def origem_no_vrt(patch, vrt):
    gt, base = patch.GetGeoTransform(), vrt.GetGeoTransform()
    if (gt[1], gt[2], gt[4], gt[5]) != (base[1], base[2], base[4], base[5]):
        raise ValueError("pixel ou rotação do patch não coincide com VRT")
    x = round((gt[0] - base[0]) / base[1])
    y = round((gt[3] - base[3]) / base[5])
    if abs(gt[0] - (base[0] + x * base[1])) > 1e-5 or \
            abs(gt[3] - (base[3] + y * base[5])) > 1e-5:
        raise ValueError("patch não coincide com a grade do VRT")
    if x < 0 or y < 0 or x + patch.RasterXSize > vrt.RasterXSize or \
            y + patch.RasterYSize > vrt.RasterYSize:
        raise ValueError("patch fora do VRT")
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origem", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--vrt", required=True, type=Path)
    ap.add_argument("--limite", type=int, default=0,
                    help="gera só N imagens para conferir antes da rodada completa")
    a = ap.parse_args()
    gdal.UseExceptions()
    origem, saida, vrt_path = a.origem.resolve(strict=True), a.saida.resolve(), a.vrt.resolve(strict=True)
    if saida == origem:
        ap.error("origem e saída não podem coincidir")
    receita = json.loads((origem / "receita.json").read_text(encoding="utf-8"))
    if receita["bandas"] != NOMES:
        raise ValueError("ordem das bandas de origem inesperada")
    stats = receita["derivado_de"]["media_desvio_ndvi"]
    media = np.array([stats[n]["media"] for n in NOMES[3:]], dtype=np.float32)
    desvio = np.array([stats[n]["desvio"] for n in NOMES[3:]], dtype=np.float32)
    if np.any(desvio <= 0):
        raise ValueError("desvio NDVI inválido")
    vrt = gdal.Open(str(vrt_path))
    if vrt is None or vrt.RasterCount != 7:
        raise ValueError("VRT deve ter PAN, texturas e quatro NDVIs fusionados")
    primeira = next((origem / "images").glob("*.tif"))
    primeiro_ds = gdal.Open(str(primeira))
    crs_vrt = osr.SpatialReference(wkt=vrt.GetProjection())
    crs_patch = osr.SpatialReference(wkt=primeiro_ds.GetProjection())
    if not crs_vrt.IsSame(crs_patch):
        raise ValueError("CRS do VRT difere do dataset")
    primeiro_ds = None
    nomes = sorted((origem / "images").glob("*.tif"))
    esperado = sum(receita["resultado"]["total_por_split"].values())
    if len(nomes) != esperado:
        raise ValueError(f"origem incompleta: {len(nomes)} de {esperado}")
    imagens = saida / "images"
    imagens.mkdir(parents=True, exist_ok=True)
    t0, sem_ndvi = time.monotonic(), 0
    for i, caminho in enumerate(nomes[:a.limite] if a.limite else nomes, start=1):
        destino = imagens / caminho.name
        if destino.is_file():
            pronto = gdal.Open(str(destino))
            if pronto is not None and pronto.RasterCount == 7 and \
                    pronto.RasterXSize == 256 and pronto.RasterYSize == 256:
                pronto = None
                continue
            pronto = None
            destino.unlink()
        patch = gdal.Open(str(caminho))
        if patch is None or patch.RasterCount != 7:
            raise ValueError(f"patch inválido: {caminho}")
        x, y = origem_no_vrt(patch, vrt)
        h, w = patch.RasterYSize, patch.RasterXSize
        tres = np.stack([patch.GetRasterBand(j).ReadAsArray() for j in (1, 2, 3)])
        raw = np.stack([vrt.GetRasterBand(j).ReadAsArray(x, y, w, h)
                        for j in (4, 5, 6, 7)]).astype(np.float32)
        valido = np.isfinite(raw).all(axis=0)
        for j in range(4):
            nodata = vrt.GetRasterBand(j + 4).GetNoDataValue()
            if nodata is not None:
                valido &= raw[j] != nodata
        extras = (raw - media[:, None, None]) / desvio[:, None, None]
        extras[:, ~valido] = 0
        if not np.isfinite(extras).all():
            raise ValueError(f"NDVI fusionado não finito: {caminho}")
        sem_ndvi += int(not valido.any())
        temp = destino.with_suffix(".tmp.tif")
        temp.unlink(missing_ok=True)
        saida_ds = gdal.GetDriverByName("GTiff").Create(
            str(temp), w, h, 7, gdal.GDT_Float32,
            options=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3", "BIGTIFF=IF_SAFER"])
        saida_ds.SetProjection(patch.GetProjection())
        saida_ds.SetGeoTransform(patch.GetGeoTransform())
        for j, arr in enumerate((*tres, *extras), start=1):
            b = saida_ds.GetRasterBand(j)
            b.WriteArray(arr)
            b.SetDescription(NOMES[j-1])
        saida_ds.FlushCache()
        saida_ds = patch = None
        os.replace(temp, destino)
        if i % 100 == 0 or i == len(nomes):
            print(f"[v33] {i}/{len(nomes)} | sem NDVI {sem_ndvi} | {time.monotonic()-t0:.0f}s", flush=True)
    if a.limite:
        print(f"[piloto] {a.limite} imagens prontas; rode sem --limite para completar", flush=True)
        return
    if len(list(imagens.glob("*.tif"))) != esperado:
        raise ValueError("contagem final de imagens incorreta")
    for pasta in ("masks", "splits", "visualizacao"):
        origem_pasta, saida_pasta = origem / pasta, saida / pasta
        if origem_pasta.is_dir():
            saida_pasta.mkdir(exist_ok=True)
            for arq in origem_pasta.rglob("*"):
                if arq.is_file():
                    alvo = saida_pasta / arq.relative_to(origem_pasta)
                    alvo.parent.mkdir(parents=True, exist_ok=True)
                    if not alvo.exists():
                        try:
                            os.link(arq, alvo)
                        except OSError:
                            shutil.copy2(arq, alvo)
    shutil.copy2(origem / "manifest.csv", saida / "manifest.csv")
    receita["derivado_de"] = {
        "dataset": origem.name,
        "fonte_fusao": os.path.relpath(vrt_path, origem.parents[2]),
        "metodo": "PAN-guided weighted TV variational fusion; ver fontes do VRT",
        "normalizacao": "(NDVI_fusionado - media_NDVI_original) / desvio_NDVI_original",
        "media_desvio_ndvi": stats,
        "nodata": "0 no espaço z-score, igual ao dataset de origem",
        "patches_totalmente_sem_ndvi": sem_ndvi,
        "patches_mascaras_splits": "identicos ao dataset de origem",
    }
    receita["script"] = "Models/unet_cnn/tools/datasets/montar_dataset_ndvi_variacional.py"
    receita["gerado_em"] = datetime.now().isoformat(timespec="seconds")
    (saida / "receita.json").write_text(json.dumps(receita, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"[pronto] {saida}: {esperado} patches de 7 bandas; {time.monotonic()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
