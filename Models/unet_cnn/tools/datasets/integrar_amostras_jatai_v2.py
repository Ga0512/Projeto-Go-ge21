#!/usr/bin/env python3
"""Combina as amostras manuais v1 e v2 de Jataí sem alterar as máscaras v1.

A v2 tem prioridade onde há polígono, inclusive classe 11 (sem rótulo).
Os códigos de entrada 1/4/10/11 viram 3/15/33/0 na máscara. Para WV, grava
somente máscaras por bloco e um VRT da cena, sem duplicar a PAN inteira.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/integrar_amostras_jatai_v2.py --sensor spot5
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/integrar_amostras_jatai_v2.py --sensor wv1
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import shutil
from pathlib import Path

import ambiente  # noqa: F401  (caches do projeto)
from osgeo import gdal, ogr, osr

gdal.UseExceptions()
ogr.UseExceptions()

DATA = Path(__file__).resolve().parents[4] / "Data" / "dados"
MAPA = {1: 3, 4: 15, 10: 33, 11: 0}
CO = ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2", "BIGTIFF=IF_SAFER", "SPARSE_OK=YES"]


def camada_projetada(caminho, pan):
    src = ogr.Open(str(caminho))
    if src is None:
        raise ValueError(f"Nao abriu {caminho}")
    original = src.GetLayer()
    origem = original.GetSpatialRef().Clone()
    destino = osr.SpatialReference(wkt=pan.GetProjection())
    for srs in (origem, destino):
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = None if origem.IsSame(destino) else osr.CoordinateTransformation(origem, destino)
    mem = ogr.GetDriverByName("Memory").CreateDataSource("amostras_v2")
    lay = mem.CreateLayer("amostras", destino, ogr.wkbMultiPolygon)
    lay.CreateField(ogr.FieldDefn("bloco", ogr.OFTInteger))
    lay.CreateField(ogr.FieldDefn("codigo", ogr.OFTInteger))
    envelopes = {}
    contagens = {1: 0, 4: 0, 10: 0, 11: 0}
    for feat in original:
        classe = int(feat.GetField("classe"))
        if classe not in MAPA:
            raise ValueError(f"Classe inesperada: {classe}")
        bloco = int(feat.GetField("id"))
        geom = feat.GetGeometryRef().Clone()
        geom.FlattenTo2D()
        if tr is not None:
            geom.Transform(tr)
        if not geom.IsValid():
            geom = geom.MakeValid()
            if geom is None or geom.IsEmpty() or not geom.IsValid():
                raise ValueError(f"Geometria invalida depois da reprojecao: bloco {bloco}")
            if geom.GetGeometryType() == ogr.wkbGeometryCollection:
                poligonos = [geom.GetGeometryRef(i).Clone()
                             for i in range(geom.GetGeometryCount())
                             if ogr.GT_Flatten(geom.GetGeometryRef(i).GetGeometryType())
                             in (ogr.wkbPolygon, ogr.wkbMultiPolygon)]
                if not poligonos:
                    raise ValueError(f"Geometria sem poligonos apos reparo: bloco {bloco}")
                multipoligono = ogr.Geometry(ogr.wkbMultiPolygon)
                for parte in poligonos:
                    if ogr.GT_Flatten(parte.GetGeometryType()) == ogr.wkbPolygon:
                        multipoligono.AddGeometry(parte)
                    else:
                        for i in range(parte.GetGeometryCount()):
                            multipoligono.AddGeometry(parte.GetGeometryRef(i))
                geom = multipoligono
        if geom.GetGeometryType() == ogr.wkbPolygon:
            geom = ogr.ForceToMultiPolygon(geom)
        novo = ogr.Feature(lay.GetLayerDefn())
        novo.SetField("bloco", bloco)
        novo.SetField("codigo", MAPA[classe])
        novo.SetGeometry(geom)
        lay.CreateFeature(novo)
        x0, x1, y0, y1 = geom.GetEnvelope()
        if bloco in envelopes:
            a, b, c, d = envelopes[bloco]
            envelopes[bloco] = min(a, x0), max(b, x1), min(c, y0), max(d, y1)
        else:
            envelopes[bloco] = x0, x1, y0, y1
        contagens[classe] += 1
    return mem, lay, envelopes, contagens


def janela(env, gt, largura, altura):
    x0, x1, y0, y1 = env
    if gt[2] or gt[4]:
        raise ValueError("Grade com rotacao nao suportada")
    a = max(0, math.floor((x0 - gt[0]) / gt[1]))
    b = min(largura, math.ceil((x1 - gt[0]) / gt[1]))
    p = max(0, math.floor((y1 - gt[3]) / gt[5]))
    q = min(altura, math.ceil((y0 - gt[3]) / gt[5]))
    return a, p, b - a, q - p


def envelope_raster(ds):
    gt = ds.GetGeoTransform()
    x0, x1 = gt[0], gt[0] + ds.RasterXSize * gt[1]
    y0, y1 = gt[3] + ds.RasterYSize * gt[5], gt[3]
    return x0, x1, y0, y1


def unir_envelopes(*envs):
    envs = [e for e in envs if e is not None]
    return (min(e[0] for e in envs), max(e[1] for e in envs),
            min(e[2] for e in envs), max(e[3] for e in envs))


def integrar_spot5():
    base = DATA / "spot5/jatai"
    velho = base / "mascara_amostra_v1.tif"
    saida = base / "mascara_amostra_v2.tif"
    vetor = base / "original/jatai_amostra_v2_valid.gpkg"
    if saida.exists():
        raise FileExistsError(saida)
    pan = gdal.Open(str(base / "original/jatai_sirgas.tif"))
    src = gdal.Open(str(velho))
    if (src.RasterXSize, src.RasterYSize, src.GetGeoTransform()) != (
        pan.RasterXSize, pan.RasterYSize, pan.GetGeoTransform()
    ):
        raise ValueError("Mascara v1 e PAN SPOT5 nao estao na mesma grade")
    mem, lay, envs, classes = camada_projetada(vetor, pan)
    shutil.copy2(velho, saida)
    dst = gdal.Open(str(saida), gdal.GA_Update)
    gdal.RasterizeLayer(dst, [1], lay, options=["ATTRIBUTE=codigo"])
    dst.SetMetadata({"fonte_v1": str(velho.relative_to(DATA)),
                     "fonte_v2": str(vetor.relative_to(DATA)),
                     "regra": "v2 substitui v1 onde ha poligono; 11 apaga rotulo",
                     "classes": "1=3,4=15,10=33,11=0"})
    dst.FlushCache()
    dst = None
    print("SPOT5:", saida, "blocos v2", len(envs), "poligonos", classes, flush=True)
    _ = mem


def copiar_mascara_antiga(antiga, nova, gt_novo):
    origem = gdal.Open(str(antiga))
    bg = origem.GetGeoTransform()
    dx = round((bg[0] - gt_novo[0]) / gt_novo[1])
    dy = round((bg[3] - gt_novo[3]) / gt_novo[5])
    if dx < 0 or dy < 0 or dx + origem.RasterXSize > nova.RasterXSize or dy + origem.RasterYSize > nova.RasterYSize:
        raise ValueError(f"Mascara antiga fora da janela nova: {antiga}")
    a = origem.GetRasterBand(1)
    b = nova.GetRasterBand(1)
    for y in range(0, origem.RasterYSize, 512):
        h = min(512, origem.RasterYSize - y)
        b.WriteArray(a.ReadAsArray(0, y, origem.RasterXSize, h), dx, dy + y)


def integrar_wv():
    base = DATA / "wv1/jatai"
    pan = gdal.Open(str(base / "jatai_vantor_4674.tif"))
    vetor = base / "gt/jatai_amostra_v2_valid.gpkg"
    saida = base / "blocos_v2"
    if saida.exists():
        raise FileExistsError(saida)
    mem, lay, envs, classes = camada_projetada(vetor, pan)
    antigos = {int(p.parent.name[1:]): p for p in (base / "blocos").glob("b*/mascara_gt.tif")}
    blocos = sorted(set(antigos) | set(envs))
    relatorio = {"fonte_v1": str((base / "blocos/mascara_gt_cena.vrt").relative_to(DATA)),
                 "fonte_v2": str(vetor.relative_to(DATA)),
                 "classes": "1=3,4=15,10=33,11=0", "blocos": {}}
    paths = []
    for bloco in blocos:
        ds_antigo = gdal.Open(str(antigos[bloco])) if bloco in antigos else None
        env = unir_envelopes(envs.get(bloco), envelope_raster(ds_antigo) if ds_antigo else None)
        x, y, w, h = janela(env, pan.GetGeoTransform(), pan.RasterXSize, pan.RasterYSize)
        if w <= 0 or h <= 0:
            relatorio["blocos"][str(bloco)] = {"estado": "fora da cena"}
            continue
        pasta = saida / f"b{bloco}"
        pasta.mkdir(parents=True, exist_ok=True)
        path = pasta / "mascara_gt.tif"
        ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, 1, gdal.GDT_Byte, CO)
        pg = pan.GetGeoTransform()
        sub_gt = (pg[0] + x * pg[1], pg[1], 0.0, pg[3] + y * pg[5], 0.0, pg[5])
        ds.SetGeoTransform(sub_gt)
        ds.SetProjection(pan.GetProjection())
        ds.GetRasterBand(1).SetNoDataValue(0)
        if ds_antigo:
            copiar_mascara_antiga(antigos[bloco], ds, sub_gt)
        lay.SetAttributeFilter(f"bloco = {bloco}")
        gdal.RasterizeLayer(ds, [1], lay, options=["ATTRIBUTE=codigo"])
        lay.SetAttributeFilter(None)
        ds.SetMetadata({"bloco": str(bloco), "fonte_v2": vetor.name,
                        "regra": "v2 substitui v1; 11 apaga rotulo"})
        ds.FlushCache()
        ds = None
        paths.append(str(path))
        relatorio["blocos"][str(bloco)] = {"janela": [x, y, w, h], "v1": bool(ds_antigo),
                                            "v2": bloco in envs}
        print("WV bloco", bloco, f"{w}x{h}", "v1" if ds_antigo else "novo", flush=True)
    pg = pan.GetGeoTransform()
    x0, y1 = pg[0], pg[3]
    x1 = x0 + pg[1] * pan.RasterXSize
    y0 = y1 + pg[5] * pan.RasterYSize
    vrt = saida / "mascara_gt_cena.vrt"
    out = gdal.BuildVRT(str(vrt), paths, options=gdal.BuildVRTOptions(
        outputBounds=(x0, y0, x1, y1), xRes=pg[1], yRes=abs(pg[5]),
        resolution="user", srcNodata=0, VRTNodata=0,
    ))
    if out is None or (out.RasterXSize, out.RasterYSize) != (pan.RasterXSize, pan.RasterYSize):
        raise RuntimeError("VRT nao corresponde a grade da PAN")
    out = None
    (saida / "integracao.json").write_text(json.dumps(relatorio, indent=2) + "\n", encoding="utf-8")
    print("WV:", vrt, "blocos", len(paths), "poligonos", classes, flush=True)
    _ = mem


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensor", choices=("spot5", "wv1"), required=True)
    args = ap.parse_args()
    if args.sensor == "spot5":
        integrar_spot5()
    else:
        integrar_wv()


if __name__ == "__main__":
    main()
