#!/usr/bin/env python3
"""Poe a classificacao corrigida de Jatai na grade de um sensor.

O `Class_Jatai.tif` e a edicao manual sobre as previsoes dos modelos: 0,5 m,
SIRGAS 2000 / UTM 22S, 260.001 x 290.001 px. Os codigos dele NAO sao os do
projeto, e cada sensor tem outra grade -- o SPOT e 2,5 m no mesmo CRS, o
WorldView e EPSG:4674 em graus. Este script resolve as duas coisas.

CODIGOS. 1=vegetacao, 2=nao vegetacao, 3=agua, confirmados pelo Codex contra a
amostragem manual. 4 e 5 sao "outros" e viram 0 = SEM ROTULO, igual a qualquer
pixel nao amostrado -- decisao do usuario, nao suposicao. A saida usa os codigos
do projeto (3 / 15 / 33), os mesmos de `mascara_amostra_v2.tif`.

GRADE. A saida e um VRT reprojetado (`gdal.Warp` com format="VRT"): nao ocupa
disco e e calculado na leitura. Isso importa no WorldView, onde materializar a
mascara inteira daria 80 Gpx. Reamostragem por MODA (voto da maioria), que e o
certo para rotulo -- bilinear inventaria classes intermediarias.

Uso (no WSL, a partir de Models/):

    ../Data/.venv/bin/python unet_cnn/tools/datasets/preparar_mascara_corrigida.py \\
        --corrigida ../Data/dados/correcoes/jatai/Class_Jatai.tif \\
        --referencia ../Data/dados/spot5/jatai/original/jatai_spot5_mosaico_7b_29_11.tif \\
        --saida ../Data/dados/correcoes/jatai/corrigida_spot5.vrt

    (idem com --referencia .../wv1/jatai/jatai_vantor_4674.tif e saida _wv.vrt)

Com --conferir, compara a corrigida com `mascara_amostra_v2.tif` nos pixels que
os dois rotulam, e imprime a matriz. Serve para pegar inversao de codigo antes
de gerar milhares de patches.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import ambiente  # noqa: F401  -- caches no disco do projeto

import numpy as np
from osgeo import gdal

gdal.UseExceptions()

# 1=veg, 2=nao veg, 3=agua; 4/5="outros" -> sem rotulo. Demais -> sem rotulo.
TRADUCAO = {1: 3, 2: 15, 3: 33}
NOMES = {3: "vegetacao", 15: "nao vegetacao", 33: "agua", 0: "sem rotulo"}


def lut_traducao():
    """LUT de 256 entradas: codigo da corrigida -> codigo do projeto."""
    lut = np.zeros(256, np.uint8)
    for origem, destino in TRADUCAO.items():
        lut[origem] = destino
    return lut


def vrt_traduzido(caminho_corrigida, destino_xml):
    """VRT que aplica a traducao de codigos sem reescrever os 75 Gpx."""
    src = gdal.Open(caminho_corrigida)
    if src is None:
        raise SystemExit("nao abri " + caminho_corrigida)
    vrt = gdal.Translate(destino_xml, src, format="VRT")
    vrt = None
    xml = open(destino_xml, encoding="utf-8").read()
    pares = "".join("<LUT>%d:%d</LUT>" % (k, v) for k, v in ())  # placeholder
    lut = ",".join("%d:%d" % (c, TRADUCAO.get(c, 0)) for c in range(6))
    xml = xml.replace("<SimpleSource>", "<ComplexSource>")
    xml = xml.replace("</SimpleSource>",
                      "<LUT>" + lut + "</LUT></ComplexSource>")
    open(destino_xml, "w", encoding="utf-8").write(xml)
    return destino_xml, pares


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrigida", required=True)
    ap.add_argument("--referencia", required=True, help="raster que define a grade de saida")
    ap.add_argument("--saida", required=True, help="caminho do .vrt a gravar")
    ap.add_argument("--conferir", default=None, metavar="MASCARA",
                    help="mascara de amostragem para checar os codigos")
    ap.add_argument("--amostra", type=int, default=4000,
                    help="lado da janela central usada em --conferir")
    a = ap.parse_args()

    ref = gdal.Open(a.referencia)
    if ref is None:
        raise SystemExit("nao abri " + a.referencia)
    gt, proj = ref.GetGeoTransform(), ref.GetProjection()
    W, H = ref.RasterXSize, ref.RasterYSize
    limites = (gt[0], gt[3] + H * gt[5], gt[0] + W * gt[1], gt[3])
    print("[referencia] %s  %dx%d  px=%.6f" % (os.path.basename(a.referencia), W, H, gt[1]))

    os.makedirs(os.path.dirname(os.path.abspath(a.saida)), exist_ok=True)
    traduzida = a.saida.replace(".vrt", "_codigos.vrt")
    vrt_traduzido(a.corrigida, traduzida)
    print("[codigos] 1->3, 2->15, 3->33, 4/5->0  (%s)" % os.path.basename(traduzida))

    saida = gdal.Warp(a.saida, traduzida, format="VRT", dstSRS=proj,
                      outputBounds=limites, width=W, height=H,
                      resampleAlg="mode", srcNodata=0, dstNodata=0,
                      outputType=gdal.GDT_Byte)
    if saida is None:
        raise SystemExit("gdal.Warp falhou")
    print("[saida] %s  %dx%d" % (a.saida, saida.RasterXSize, saida.RasterYSize))

    # amostra central, so para ver que ha dado e em que proporcao
    lado = min(a.amostra, W, H)
    x0, y0 = (W - lado) // 2, (H - lado) // 2
    bloco = saida.GetRasterBand(1).ReadAsArray(x0, y0, lado, lado)
    vals, cont = np.unique(bloco, return_counts=True)
    total = float(bloco.size)
    print("[amostra central %dx%d]" % (lado, lado))
    for v, c in zip(vals.tolist(), cont.tolist()):
        print("   %-13s %12d  %5.2f%%" % (NOMES.get(v, "codigo %d" % v), c, 100 * c / total))

    if a.conferir:
        ref_m = gdal.Open(a.conferir)
        if ref_m is None:
            raise SystemExit("nao abri " + a.conferir)
        if (ref_m.RasterXSize, ref_m.RasterYSize) != (W, H):
            print("[conferir] grades diferentes; reprojetando a amostragem")
            ref_m = gdal.Warp("", ref_m, format="VRT", dstSRS=proj,
                              outputBounds=limites, width=W, height=H,
                              resampleAlg="mode", srcNodata=0, dstNodata=0)
        manual = ref_m.GetRasterBand(1).ReadAsArray(x0, y0, lado, lado)
        ok = (manual > 0) & (bloco > 0)
        print("[conferir] %d px rotulados nos dois" % int(ok.sum()))
        if ok.any():
            codigos = [3, 15, 33]
            print("   real(amostragem) \\ previsto(corrigida)   " +
                  "  ".join("%12s" % NOMES[c] for c in codigos))
            for r in codigos:
                linha = [int(((manual == r) & (bloco == c) & ok).sum()) for c in codigos]
                print("   %-38s" % NOMES[r] + "  ".join("%12d" % x for x in linha))
            acertos = sum(int(((manual == c) & (bloco == c) & ok).sum()) for c in codigos)
            print("   concordancia: %.2f%%" % (100.0 * acertos / max(int(ok.sum()), 1)))
    saida = None


if __name__ == "__main__":
    main()
