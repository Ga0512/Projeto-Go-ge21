#!/usr/bin/env python3
"""Baixa RGB Landsat 5 de 2007-2008 alinhado a PAN SPOT5 de Colinas.

O composto e a mediana das cenas Landsat Collection 2 Level 2 sem nuvens.
Bandas em ordem R/G/B (SR_B3/SR_B2/SR_B1), refletancia * 10000, 0 = sem dado.
O pixel tem 30 m e a origem coincide com a grade PAN (fator 12 exato).

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/gerar_landsat_rgb_gee.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --saida ../Data/dados/spot5/colinas_do_sul/original/landsat5_rgb_2007_2008_30m.tif
  ... --limite-blocos 1  # download piloto; depois retome sem esse argumento
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time
import urllib.request

import ambiente  # noqa: F401; caches do projeto antes de bibliotecas grandes
import ee
from osgeo import gdal, osr

gdal.UseExceptions()
NOMES = ("Red_SR_B3", "Green_SR_B2", "Blue_SR_B1")


def composto_rgb(colecao):
    def preparar(imagem):
        qa = imagem.select("QA_PIXEL")
        valido = qa.bitwiseAnd(63).eq(0).And(imagem.select("QA_RADSAT").eq(0))
        rgb = imagem.select(["SR_B3", "SR_B2", "SR_B1"])
        rgb = rgb.multiply(0.0000275).add(-0.2)
        return rgb.updateMask(valido)

    return (colecao.map(preparar).median()
            .clamp(0, 1).multiply(10000).round().toUint16()
            .rename(list(NOMES)).unmask(0))


def baixar_bloco(imagem, transform, w, h, destino):
    temp = destino.with_suffix(".part.tif")
    for tentativa in range(1, 5):
        try:
            url = imagem.getDownloadURL({
                "crs": "EPSG:32722", "crs_transform": transform,
                "dimensions": [w, h], "format": "GEO_TIFF", "filePerBand": False})
            with urllib.request.urlopen(url, timeout=600) as origem, temp.open("wb") as saida:
                shutil.copyfileobj(origem, saida)
            ds = gdal.Open(str(temp))
            if ds is None or ds.RasterCount != 3 or (ds.RasterXSize, ds.RasterYSize) != (w, h):
                raise ValueError("bloco RGB com bandas ou tamanho incorreto")
            got = ds.GetGeoTransform()
            expected = (transform[2], transform[0], transform[1],
                        transform[5], transform[3], transform[4])
            if max(abs(a-b) for a,b in zip(got, expected)) > 0.01:
                raise ValueError("grade RGB diferente da solicitada")
            ds = None
            os.replace(temp, destino)
            return
        except Exception as exc:
            temp.unlink(missing_ok=True)
            if tentativa == 4:
                raise
            print(f"[tentativa {tentativa}] {exc}", flush=True)
            time.sleep(5*tentativa)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--inicio", default="2007-01-01")
    ap.add_argument("--fim", default="2009-01-01")
    ap.add_argument("--projeto", default="beaming-botany-373619")
    ap.add_argument("--bloco", type=int, default=512)
    ap.add_argument("--limite-blocos", type=int, default=0)
    ap.add_argument("--sobrescrever", action="store_true",
                    help="recalcula todos os blocos, mesmo se ja existirem")
    a = ap.parse_args()
    if not 128 <= a.bloco <= 1024:
        ap.error("--bloco deve estar entre 128 e 1024")
    pan = gdal.Open(str(a.pan))
    if pan is None:
        ap.error("PAN ausente")
    gt = pan.GetGeoTransform()
    if (gt[1], gt[2], gt[4], gt[5]) != (2.5, 0.0, 0.0, -2.5):
        ap.error("esperada PAN de 2,5 m sem rotacao")
    crs = osr.SpatialReference(wkt=pan.GetProjection())
    if crs.GetAuthorityCode(None) != "32722":
        ap.error("esperada PAN EPSG:32722")
    width = math.ceil(pan.RasterXSize / 12)
    height = math.ceil(pan.RasterYSize / 12)
    print(f"[grade] RGB {width}x{height} em 30 m; alinhada a PAN", flush=True)
    ee.Initialize(project=a.projeto)
    area = ee.Geometry.Rectangle(
        [gt[0], gt[3] + pan.RasterYSize*gt[5],
         gt[0] + pan.RasterXSize*gt[1], gt[3]],
        ee.Projection("EPSG:32722"), False)
    colecao = (ee.ImageCollection("LANDSAT/LT05/C02/T1_L2")
               .filterBounds(area).filterDate(a.inicio, a.fim))
    count = colecao.size().getInfo()
    if count == 0:
        raise RuntimeError("sem cenas Landsat 5 nesse periodo")
    print(f"[landsat] {count} cenas brutas; mediana com mascara QA", flush=True)
    rgb = composto_rgb(colecao)
    pasta = a.saida.parent / (a.saida.stem + "_blocos")
    pasta.mkdir(parents=True, exist_ok=True)
    blocks = []
    t0 = time.monotonic()
    total = math.ceil(width/a.bloco)*math.ceil(height/a.bloco)
    for y in range(0, height, a.bloco):
        for x in range(0, width, a.bloco):
            w, h = min(a.bloco, width-x), min(a.bloco, height-y)
            path = pasta / f"bloco_{y:04d}_{x:04d}.tif"
            transform = [30, 0, gt[0]+x*30, 0, -30, gt[3]-y*30]
            valido = False
            if path.is_file() and not a.sobrescrever:
                try:
                    existente = gdal.Open(str(path))
                    valido = (existente is not None and existente.RasterCount == 3 and
                              (existente.RasterXSize, existente.RasterYSize) == (w, h))
                    if valido:
                        for banda in range(1, 4):
                            existente.GetRasterBand(banda).ReadAsArray()
                    existente = None
                except Exception as exc:
                    valido = False
                    print(f"[rgb] bloco corrompido {path.name}: {exc}", flush=True)
            if not valido:
                baixar_bloco(rgb, transform, w, h, path)
            blocks.append((x,y,w,h,path))
            print(f"[rgb] {len(blocks)}/{total} {path.name} {time.monotonic()-t0:.0f}s", flush=True)
            if a.limite_blocos and len(blocks) >= a.limite_blocos:
                print("[piloto] bloco salvo; retome sem --limite-blocos", flush=True)
                return
    temp = a.saida.with_suffix(".tmp.tif")
    temp.unlink(missing_ok=True)
    out = gdal.GetDriverByName("GTiff").Create(str(temp), width, height, 3,
        gdal.GDT_UInt16, ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=IF_SAFER"])
    out.SetGeoTransform((gt[0], 30, 0, gt[3], 0, -30))
    out.SetProjection(pan.GetProjection())
    for i, name in enumerate(NOMES, 1):
        out.GetRasterBand(i).SetDescription(name)
        out.GetRasterBand(i).SetNoDataValue(0)
    for x,y,w,h,path in blocks:
        src = gdal.Open(str(path))
        for i in range(1,4):
            out.GetRasterBand(i).WriteArray(src.GetRasterBand(i).ReadAsArray(), x, y)
        src = None
    out.FlushCache(); out = None
    os.replace(temp, a.saida)
    meta = {"fonte":"LANDSAT/LT05/C02/T1_L2", "periodo":[a.inicio,a.fim],
            "cenas_brutas":count, "composicao":"mediana por banda apos mascara QA",
            "bandas":list(NOMES), "escala":"refletancia = valor/10000",
            "alinhamento":"grade PAN, origem identica, fator 12", "resolucao_m":30}
    a.saida.with_suffix(".json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"[pronto] {a.saida} {time.monotonic()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
