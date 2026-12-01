#!/usr/bin/env python3
"""Avalia mapas prontos de Jatai nos blocos geograficamente novos da amostra v2.

Rasteriza os poligonos v2 na grade de cada mapa, sem treinar nem inferir. Usa
somente IDs de bloco ausentes da amostra v1 para medir generalizacao espacial.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/analysis/avaliar_mapa_jatai_amostras_v2.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import math
from collections import defaultdict
from pathlib import Path

import ambiente  # caches antes de bibliotecas cientificas
import numpy as np
from osgeo import gdal, ogr, osr


ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / 'Data/dados'
MODELS = ROOT / 'Models'
V1 = DATA / 'wv1/jatai/gt/jatai_amostra_v1.shp'
FONTES = {
    'spot5_v27': {
        'vetor': DATA / 'spot5/jatai/original/jatai_amostra_v2_valid.gpkg',
        'mapa': MODELS / 'unet_cnn/runs/unetpp_spot5_jatai_v27/cena_jatai/unetpp_spot5_jatai_v27_classes.tif',
        'mascara_v2': DATA / 'spot5/jatai/mascara_amostra_v2.tif',
    },
    'wv_v4': {
        'vetor': DATA / 'wv1/jatai/gt/jatai_amostra_v2_valid.gpkg',
        'mapa': MODELS / 'unet_cnn/runs/unetpp_wv_v4/cena_jatai/unetpp_wv_v4cena_jatai_classes.tif',
    },
}
CODIGO = {1: 3, 4: 15, 10: 33, 11: 0}
NOMES = ['vegetacao', 'nao_vegetacao', 'agua']
MAPA_CODIGO = [3, 15, 33]


def ids_bloco_v1():
    ds = ogr.Open(str(V1))
    if ds is None:
        raise FileNotFoundError(V1)
    return {int(f.GetField('id')) for f in ds.GetLayer()}


def metricas(cm):
    tp = np.diag(cm).astype(float)
    ref = cm.sum(1).astype(float)
    pred = cm.sum(0).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = tp / pred
        recall = tp / ref
        f1 = 2 * tp / (ref + pred)
        iou = tp / (ref + pred - tp)
    return {
        'pixels_avaliados': int(cm.sum()),
        'oa': float(tp.sum() / cm.sum()) if cm.sum() else None,
        'miou': float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
        'classes': {
            nome: {
                'ref_pixels': int(ref[j]),
                'ref_percentual': float(100 * ref[j] / cm.sum()) if cm.sum() else None,
                'precisao': float(precision[j]) if np.isfinite(precision[j]) else None,
                'recall': float(recall[j]) if np.isfinite(recall[j]) else None,
                'f1': float(f1[j]) if np.isfinite(f1[j]) else None,
                'iou': float(iou[j]) if np.isfinite(iou[j]) else None,
            } for j, nome in enumerate(NOMES)
        },
        'matriz_confusao': cm.tolist(),
    }


def blocos_transformados(vetor, srs_mapa, antigos):
    ds = ogr.Open(str(vetor))
    if ds is None:
        raise FileNotFoundError(vetor)
    layer = ds.GetLayer()
    srs_vetor = layer.GetSpatialRef().Clone()
    for srs in (srs_vetor, srs_mapa):
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = None if srs_vetor.IsSame(srs_mapa) else osr.CoordinateTransformation(srs_vetor, srs_mapa)
    grupos = defaultdict(list)
    for f in layer:
        bloco = int(f.GetField('id'))
        if bloco in antigos:
            continue
        classe = int(f.GetField('classe'))
        if classe not in CODIGO:
            raise ValueError('classe inesperada: %s' % classe)
        geom = f.GetGeometryRef().Clone()
        geom.FlattenTo2D()
        if tr is not None:
            geom.Transform(tr)
        grupos[bloco].append((geom, CODIGO[classe]))
    return grupos


def janela(grupo, mapa):
    gt = mapa.GetGeoTransform()
    if gt[2] or gt[4] or gt[1] <= 0 or gt[5] >= 0:
        raise ValueError('mapa precisa ter grade north-up')
    env = [geom.GetEnvelope() for geom, _ in grupo]
    xmin = min(e[0] for e in env)
    xmax = max(e[1] for e in env)
    ymin = min(e[2] for e in env)
    ymax = max(e[3] for e in env)
    x0 = max(0, math.floor((xmin - gt[0]) / gt[1]))
    x1 = min(mapa.RasterXSize, math.ceil((xmax - gt[0]) / gt[1]))
    y0 = max(0, math.floor((ymax - gt[3]) / gt[5]))
    y1 = min(mapa.RasterYSize, math.ceil((ymin - gt[3]) / gt[5]))
    return x0, y0, x1 - x0, y1 - y0


def rasterizar(grupo, mapa, x0, y0, w, h, srs):
    gt = mapa.GetGeoTransform()
    raster = gdal.GetDriverByName('MEM').Create('', w, h, 1, gdal.GDT_Byte)
    raster.SetGeoTransform((gt[0] + x0*gt[1], gt[1], 0,
                            gt[3] + y0*gt[5], 0, gt[5]))
    raster.SetProjection(mapa.GetProjection())
    mem = ogr.GetDriverByName('Memory').CreateDataSource('')
    layer = mem.CreateLayer('v2', srs, ogr.wkbUnknown)
    layer.CreateField(ogr.FieldDefn('codigo', ogr.OFTInteger))
    for geom, codigo in grupo:
        f = ogr.Feature(layer.GetLayerDefn())
        f.SetField('codigo', codigo)
        f.SetGeometry(geom)
        layer.CreateFeature(f)
        f = None
    gdal.RasterizeLayer(raster, [1], layer, options=['ATTRIBUTE=codigo'])
    return raster.GetRasterBand(1).ReadAsArray()


def avaliar(fonte, antigos):
    mapa = gdal.Open(str(fonte['mapa']))
    if mapa is None or mapa.RasterCount != 1:
        raise FileNotFoundError(fonte['mapa'])
    srs = osr.SpatialReference(wkt=mapa.GetProjection())
    grupos = blocos_transformados(fonte['vetor'], srs, antigos)
    lut = np.full(256, -1, dtype=np.int8)
    for i, codigo in enumerate(MAPA_CODIGO):
        lut[codigo] = i
    total = np.zeros((3, 3), dtype=np.int64)
    resultados = {}
    sem_previsao = 0
    n_rotulos = 0
    divergencia_mascara = 0
    mascara_v2 = gdal.Open(str(fonte['mascara_v2'])) if 'mascara_v2' in fonte else None
    if mascara_v2 and ((mascara_v2.RasterXSize, mascara_v2.RasterYSize,
                        mascara_v2.GetGeoTransform()) !=
                       (mapa.RasterXSize, mapa.RasterYSize, mapa.GetGeoTransform())):
        raise ValueError('mascara v2 SPOT nao coincide com grade da inferencia')
    for bloco, grupo in sorted(grupos.items()):
        x0, y0, w, h = janela(grupo, mapa)
        if w <= 0 or h <= 0:
            resultados[str(bloco)] = {'estado': 'fora da cena'}
            continue
        y = rasterizar(grupo, mapa, x0, y0, w, h, srs)
        if mascara_v2 is not None:
            referencia = mascara_v2.GetRasterBand(1).ReadAsArray(x0, y0, w, h)
            divergencia_mascara += int((y != referencia).sum())
            y = referencia
        pred = mapa.GetRasterBand(1).ReadAsArray(x0, y0, w, h)
        yi, pi = lut[y], lut[pred]
        rotulado = yi >= 0
        coberto = rotulado & (pi >= 0)
        faltante = int((rotulado & (pi < 0)).sum())
        cm = np.bincount(yi[coberto] * 3 + pi[coberto], minlength=9).reshape(3, 3)
        total += cm
        sem_previsao += faltante
        n_rotulos += int(rotulado.sum())
        resultados[str(bloco)] = {'rotulos': int(rotulado.sum()),
                                  'sem_previsao': faltante, **metricas(cm)}
        print('  bloco %s: %d rotulados, %d sem previsao, mIoU %s' %
              (bloco, rotulado.sum(), faltante,
               ('%.4f' % resultados[str(bloco)]['miou'])
               if resultados[str(bloco)]['miou'] is not None else 'n/a'), flush=True)
    return {'modelo_mapa': str(fonte['mapa']), 'amostra_v2': str(fonte['vetor']),
            'criterio': 'somente blocos v2 com ID ausente na v1',
            'blocos': resultados, 'total_rotulado': n_rotulos,
            'divergencia_mascara_v2_pixels': divergencia_mascara if mascara_v2 else None,
            'sem_previsao': sem_previsao,
            'cobertura_percentual': 100 * (n_rotulos-sem_previsao)/n_rotulos if n_rotulos else None,
            **metricas(total)}


def main():
    gdal.UseExceptions()
    ogr.UseExceptions()
    antigos = ids_bloco_v1()
    rel = {}
    for nome, fonte in FONTES.items():
        print('[avaliando] %s' % nome, flush=True)
        rel[nome] = avaliar(fonte, antigos)
        print('[resultado] %s mIoU %.4f cobertura %.2f%%' %
              (nome, rel[nome]['miou'], rel[nome]['cobertura_percentual']), flush=True)
        saida = MODELS / 'unet_cnn/comparacoes/jatai_v2_blocos_novos.json'
        saida.parent.mkdir(parents=True, exist_ok=True)
        saida.write_text(json.dumps(rel, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print('-> %s' % saida, flush=True)


if __name__ == '__main__':
    main()
