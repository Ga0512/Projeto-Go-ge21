#!/usr/bin/env python3
"""Recria as entradas v33 nos 399 patches do teste v28 para comparacao justa.

Usa o mesmo VRT e a mesma normalizacao de montar_dataset_ndvi_variacional.py.
Grava somente um dataset temporario em Models/.cache/comparacoes/; nao altera
os datasets v28/v33 nem os checkpoints.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/preparar_colinas_v33_teste_antigo.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import os
from pathlib import Path

import ambiente  # caches do projeto antes das bibliotecas de ML
import numpy as np
from osgeo import gdal

import dados
from montar_dataset_ndvi_variacional import NOMES, origem_no_vrt


MODELS = Path(__file__).resolve().parents[3]
DATA = MODELS.parent / 'Data'
ANTIGO = DATA / 'dados/datasets/spot5_colinas_v28'
V33 = DATA / 'dados/datasets/spot5_colinas_v33_7b_fusion'
VRT = DATA / 'dados/spot5/colinas_do_sul/fusion/spot5_colinas_7bandas_ndvi_variational.vrt'
SAIDA = MODELS / '.cache/comparacoes/spot5_colinas_v33_teste_v28'


def gerar(patch_path, vrt, media, desvio, destino):
    patch = gdal.Open(str(patch_path))
    x, y = origem_no_vrt(patch, vrt)
    h, w = patch.RasterYSize, patch.RasterXSize
    tres = [patch.GetRasterBand(j).ReadAsArray() for j in (1, 2, 3)]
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
        raise ValueError('NDVI nao finito em ' + str(patch_path))
    temp = destino.with_suffix('.tmp.tif')
    temp.unlink(missing_ok=True)
    dst = gdal.GetDriverByName('GTiff').Create(
        str(temp), w, h, 7, gdal.GDT_Float32,
        options=['TILED=YES', 'COMPRESS=DEFLATE', 'PREDICTOR=3', 'BIGTIFF=IF_SAFER'])
    dst.SetProjection(patch.GetProjection())
    dst.SetGeoTransform(patch.GetGeoTransform())
    for j, arr in enumerate((*tres, *extras), start=1):
        band = dst.GetRasterBand(j)
        band.WriteArray(arr)
        band.SetDescription(NOMES[j - 1])
    dst.FlushCache()
    dst = patch = None
    os.replace(temp, destino)


def main():
    gdal.UseExceptions()
    recipe = json.loads((V33 / 'receita.json').read_text(encoding='utf-8'))
    stats = recipe['derivado_de']['media_desvio_ndvi']
    media = np.array([stats[n]['media'] for n in NOMES[3:]], dtype=np.float32)
    desvio = np.array([stats[n]['desvio'] for n in NOMES[3:]], dtype=np.float32)
    vrt = gdal.Open(str(VRT))
    if vrt is None or vrt.RasterCount != 7:
        raise ValueError('VRT v33 ausente ou com bandas inesperadas')
    (SAIDA / 'images').mkdir(parents=True, exist_ok=True)
    (SAIDA / 'masks').mkdir(exist_ok=True)
    (SAIDA / 'splits').mkdir(exist_ok=True)
    nomes = dados.ler_split(str(ANTIGO), 'teste')
    amostra = next(n for n in nomes if (V33 / 'images' / (n + '.tif')).exists())
    conferencia = SAIDA / 'images' / '_conferencia.tif'
    gerar(ANTIGO / 'images' / (amostra + '.tif'), vrt, media, desvio, conferencia)
    esperado = gdal.Open(str(V33 / 'images' / (amostra + '.tif')))
    obtido = gdal.Open(str(conferencia))
    if not np.array_equal(esperado.ReadAsArray(), obtido.ReadAsArray()):
        raise ValueError('reconstrucao v33 difere do dataset original')
    esperado = obtido = None
    conferencia.unlink()
    print('[integridade] reconstrucao v33 identica ao patch original', flush=True)
    for i, n in enumerate(nomes, 1):
        nome = n + '.tif'
        destino = SAIDA / 'images' / nome
        if not destino.exists():
            fonte_pronta = V33 / 'images' / nome
            if fonte_pronta.exists():
                os.link(fonte_pronta, destino)
            else:
                gerar(ANTIGO / 'images' / nome, vrt, media, desvio, destino)
        mascara = SAIDA / 'masks' / nome
        if not mascara.exists():
            os.link(ANTIGO / 'masks' / nome, mascara)
        if i % 50 == 0 or i == len(nomes):
            print('[v33 teste antigo] %d/%d' % (i, len(nomes)), flush=True)
    (SAIDA / 'receita.json').write_bytes((V33 / 'receita.json').read_bytes())
    (SAIDA / 'manifest.csv').write_bytes((ANTIGO / 'manifest.csv').read_bytes())
    (SAIDA / 'splits' / 'teste.txt').write_bytes(
        (ANTIGO / 'splits' / 'teste.txt').read_bytes())
    print('[pronto] %s' % SAIDA, flush=True)


if __name__ == '__main__':
    main()
