#!/usr/bin/env python3
"""Testa dois limiares no NDVI mediano fusionado com a PAN.

Usa o GeoTIFF float32 da fusao (nao o PNG RGB), ajusta os limiares em blocos
espaciais alternados e avalia nos blocos restantes da mascara manual. Produz
mapa de classes, comparacao visual e relatorio. E um teste local: o recorte nao
representa a cena inteira e a mascara manual nao e verdade perfeita.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/threshold_ndvi_mediana_fusionada.py \
    --ndvi ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --mascara ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif \
    --x 4096 --y 9216 --lado 1024 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_fusion_threshold_3classes.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import itertools
import json
from pathlib import Path

import ambiente  # noqa: F401; caches antes de matplotlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from osgeo import gdal

from visualizar_fusao_ndvi_rgb_views import rgb_de_banda


CODIGOS = np.array([3, 15, 33], dtype=np.uint8)
NOMES = ("vegetacao", "nao_vegetacao", "agua")
CORES = np.array([[0.13, 0.73, 0.24], [0.96, 0.28, 0.17],
                  [0.12, 0.43, 0.94]], dtype=np.float32)
N_BINS = 256


def metricas(real, previsto):
    conf = np.zeros((3, 3), dtype=np.int64)
    for i, codigo_real in enumerate(CODIGOS):
        for j, codigo_prev in enumerate(CODIGOS):
            conf[i, j] = np.count_nonzero((real == codigo_real) &
                                          (previsto == codigo_prev))
    tp = np.diag(conf).astype(float)
    suporte = conf.sum(axis=1)
    predito = conf.sum(axis=0)
    precisao = np.divide(tp, predito, out=np.zeros(3), where=predito > 0)
    recall = np.divide(tp, suporte, out=np.zeros(3), where=suporte > 0)
    f1 = np.divide(2*precisao*recall, precisao+recall,
                   out=np.zeros(3), where=precisao+recall > 0)
    iou = np.divide(tp, suporte+predito-tp, out=np.zeros(3),
                    where=suporte+predito-tp > 0)
    return {"pixels": int(conf.sum()), "matriz_confusao": conf.tolist(),
            "oa": float(tp.sum()/max(conf.sum(), 1)),
            "miou": float(iou.mean()),
            "classes": {nome: {"suporte": int(suporte[k]),
                               "precision": float(precisao[k]),
                               "recall": float(recall[k]),
                               "f1": float(f1[k]), "iou": float(iou[k])}
                        for k, nome in enumerate(NOMES)}}


def escolher_limiares(ndvi, manual, treino):
    valores = ndvi[treino]
    minimo, maximo = np.percentile(valores, [0.05, 99.95])
    bordas = np.linspace(minimo, maximo, N_BINS+1)
    indice = np.clip(np.searchsorted(bordas, valores, side="right")-1,
                     0, N_BINS-1)
    hist = np.stack([np.bincount(indice[manual[treino] == codigo],
                                  minlength=N_BINS) for codigo in CODIGOS])
    cumul = np.pad(np.cumsum(hist, axis=1), ((0, 0), (1, 0)))
    suporte = hist.sum(axis=1)
    i, j = np.triu_indices(N_BINS+1, k=1)
    permitido = (i >= 1) & (j <= N_BINS-1)
    i, j = i[permitido], j[permitido]
    totais_intervalo = np.stack((cumul[:, i].sum(axis=0),
                                 (cumul[:, j]-cumul[:, i]).sum(axis=0),
                                 (cumul[:, -1,None]-cumul[:, j]).sum(axis=0)))
    melhor = None
    for ordem in itertools.permutations(range(3)):
        tp = np.stack((cumul[ordem[0], i],
                       cumul[ordem[1], j]-cumul[ordem[1], i],
                       cumul[ordem[2], -1]-cumul[ordem[2], j]))
        suporte_ordem = suporte[list(ordem), None]
        iou = tp / np.maximum(suporte_ordem + totais_intervalo - tp, 1)
        score = iou.mean(axis=0)
        k = int(np.argmax(score))
        if melhor is None or score[k] > melhor[0]:
            melhor = (float(score[k]), float(bordas[i[k]]),
                      float(bordas[j[k]]), ordem)
    return melhor


def classificar(ndvi, baixo, alto, ordem):
    faixa = np.searchsorted([baixo, alto], ndvi, side="right")
    return CODIGOS[np.asarray(ordem)[faixa]]


def sobrepor(rgb, classes):
    imagem = rgb.astype(np.float32)/255
    for codigo, cor in zip(CODIGOS, CORES):
        m = classes == codigo
        imagem[m] = 0.45*imagem[m] + 0.55*cor
    return imagem


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--mascara", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--saida", required=True)
    args = ap.parse_args()
    gdal.UseExceptions()
    fontes = [gdal.Open(p) for p in (args.ndvi, args.pan, args.mascara)]
    if any(ds is None for ds in fontes):
        raise ValueError("NDVI, PAN ou mascara ausente")
    ndvi_ds, pan_ds, mask_ds = fontes
    grade = (ndvi_ds.RasterXSize, ndvi_ds.RasterYSize,
             ndvi_ds.GetGeoTransform())
    for ds in (pan_ds, mask_ds):
        if (ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) != grade:
            raise ValueError("rasters nao estao alinhados")
    x, y, lado = args.x, args.y, args.lado
    ndvi = ndvi_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    pan = pan_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    manual = mask_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    valido = np.isfinite(ndvi) & (ndvi != -9999)
    rotulado = valido & np.isin(manual, CODIGOS)
    gy, gx = np.indices((lado, lado))
    blocos_treino = ((gx//256 + gy//256) % 2) == 0
    treino, teste = rotulado & blocos_treino, rotulado & ~blocos_treino
    resumo = {nome: {"treino": int(np.count_nonzero(treino & (manual == c))),
                     "teste": int(np.count_nonzero(teste & (manual == c)))}
              for nome, c in zip(NOMES, CODIGOS)}
    if any(min(v.values()) < 100 for v in resumo.values()):
        raise ValueError("split espacial sem alguma das classes")
    print("[classes por split]", resumo, flush=True)
    score, baixo, alto, ordem = escolher_limiares(ndvi, manual, treino)
    pred = classificar(ndvi, baixo, alto, ordem)
    pred[~valido] = 0
    relatorio = {"fonte": str(Path(args.ndvi).resolve()), "x_y_lado": [x,y,lado],
                 "metodo": "dois thresholds no NDVI mediano fusionado, ajustados no treino",
                 "ordem_ndvi_crescente": [NOMES[k] for k in ordem],
                 "thresholds_ndvi": [baixo, alto],
                 "miou_ajuste": score, "contagem": resumo,
                 "treino": metricas(manual[treino], pred[treino]),
                 "teste_espacial": metricas(manual[teste], pred[teste]),
                 "recorte_todo": metricas(manual[rotulado], pred[rotulado])}
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if saida.exists():
        raise FileExistsError(saida)
    gt = ndvi_ds.GetGeoTransform()
    ds_out = gdal.GetDriverByName("GTiff").Create(
        str(saida), lado, lado, 1, gdal.GDT_Byte,
        options=["TILED=YES", "COMPRESS=DEFLATE"])
    ds_out.SetGeoTransform((gt[0]+x*gt[1], gt[1], 0,
                            gt[3]+y*gt[5], 0, gt[5]))
    ds_out.SetProjection(ndvi_ds.GetProjection())
    ds_out.GetRasterBand(1).WriteArray(pred)
    ds_out.GetRasterBand(1).SetNoDataValue(0)
    ds_out.SetMetadata({"SOURCE": str(Path(args.ndvi).resolve()),
                        "THRESHOLDS": f"{baixo:.7f},{alto:.7f}",
                        "CLASS_ORDER": ",".join(NOMES[k] for k in ordem)})
    ds_out = None

    escala = json.loads((saida.parent/"ndvi_variational_rgb_4views.json").read_text(
        encoding="utf-8"))["escala_pan_p2_p98"]
    rgb = rgb_de_banda(ndvi, pan, 0, escala)
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    for ax, img, title in zip(axes.flat,
        (rgb, sobrepor(rgb, manual), sobrepor(rgb, pred),
         np.where(((pred != manual) & rotulado)[..., None], [1., 0.18, 0.12],
                  rgb.astype(np.float32)/255)),
        ("NDVI mediana fusionado + PAN (RGB)", "Mascara manual",
         "Mascara por threshold", "Divergencias no trecho rotulado")):
        ax.imshow(img)
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=c, label=n) for c,n in zip(CORES, NOMES)],
               loc="lower center", ncol=3)
    comparacao = saida.with_suffix(".comparacao.png")
    fig.savefig(comparacao, dpi=145, facecolor="white")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for codigo, nome, cor in zip(CODIGOS, NOMES, CORES):
        ax.hist(ndvi[rotulado & (manual==codigo)], bins=100, range=(-0.2, 0.9),
                density=True, histtype="step", linewidth=2, color=cor, label=nome)
    for lim in (baixo, alto):
        ax.axvline(lim, color="black", linestyle="--")
    ax.set(xlabel="NDVI mediana fusionado", ylabel="Densidade",
           title="Distribuicao na mascara manual e thresholds")
    ax.legend()
    histograma = saida.with_suffix(".histograma.png")
    fig.savefig(histograma, dpi=150)
    plt.close(fig)
    saida.with_suffix(".json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[thresholds]", baixo, alto, [NOMES[k] for k in ordem], flush=True)
    print("[mIoU] treino=%.4f teste=%.4f todo=%.4f" %
          (relatorio["treino"]["miou"], relatorio["teste_espacial"]["miou"],
           relatorio["recorte_todo"]["miou"]), flush=True)
    for nome in NOMES:
        print("[teste]", nome, relatorio["teste_espacial"]["classes"][nome], flush=True)
    print("[saida]", saida, comparacao, histograma, flush=True)


if __name__ == "__main__":
    main()
