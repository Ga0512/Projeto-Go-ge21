#!/usr/bin/env python3
"""Compara a fusao do v33 e a wTV em resolucao reduzida com referencia real.

O NDVI mediano original de aproximadamente 30 m e agregado a 360 m. Cada
metodo recebe somente o NDVI agregado e a PAN reduzida a 30 m para reconstruir
o NDVI em 30 m. O original de 30 m, retido, serve como referencia. Esse teste
avalia a capacidade de reconstruir detalhes perdidos nessa escala; nao mede a
verdade do NDVI estimado em 2,5 m.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/comparar_fusoes_ndvi_mediana_reduzida.py \\
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \\
    --ndvi ../Data/dados/spot5/colinas_do_sul/original/NDVI_Temporal_Landsat5_Colinas_do_Sul_2007_2008.tif \\
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/comparacao_mediana_360a30.json
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import ambiente  # caches antes de torch/matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal

from experimento_tv_artigo_ndvi import gradiente, resolver
from fusao_variacional_ndvi import _fundir as fundir_v33


FATOR = 12


def metricas(predito, verdade, valido):
    a = predito[valido].astype(np.float64)
    b = verdade[valido].astype(np.float64)
    return {"rmse": float(np.sqrt(np.mean((a - b) ** 2))),
            "mae": float(np.mean(np.abs(a - b))),
            "correlacao": float(np.corrcoef(a, b)[0, 1])}


def escolher_regioes(y, valido, lado, quantidade):
    candidatos = []
    for cy in range(0, y.shape[0] - lado + 1, lado):
        for cx in range(0, y.shape[1] - lado + 1, lado):
            v = valido[cy:cy + lado, cx:cx + lado]
            if v.mean() < 0.97:
                continue
            bloco = y[cy:cy + lado, cx:cx + lado]
            candidatos.append((float(bloco[v].std()), cx, cy, float(v.mean())))
    candidatos.sort(reverse=True)
    if len(candidatos) < quantidade:
        raise ValueError("cobertura insuficiente para %d regioes independentes" % quantidade)
    return candidatos[:quantidade]


def pan_30m(pan, cx, cy, lado):
    pixels = lado * FATOR
    raw = pan.GetRasterBand(1).ReadAsArray(cx * FATOR, cy * FATOR, pixels, pixels)
    if raw is None or raw.shape != (pixels, pixels):
        raise ValueError("falha ao ler PAN para a regiao %d,%d" % (cx, cy))
    # Mesma celula de 12x12 usada para reduzir a resolucao da referencia NDVI.
    return raw.astype(np.float32).reshape(lado, FATOR, lado, FATOR).mean(axis=(1, 3))


def figura(destino, linhas):
    fig, axs = plt.subplots(len(linhas), 4, figsize=(16, 4 * len(linhas)),
                            constrained_layout=True)
    if len(linhas) == 1:
        axs = axs[None]
    for i, linha in enumerate(linhas):
        mascara = linha["mascara"]
        imagens = (linha["verdade"], linha["bilinear"], linha["v33"], linha["wtv"])
        valores = np.concatenate([im[mascara] for im in imagens])
        vmin, vmax = np.percentile(valores, [2, 98])
        for ax, im, titulo in zip(axs[i], imagens,
                                  ("NDVI real 30 m", "Bilinear 360->30 m",
                                   "Metodo v33", "TV do artigo")):
            ax.imshow(np.ma.masked_where(~mascara, im), cmap="gray",
                      vmin=vmin, vmax=vmax)
            ax.set_title("Regiao %d: %s" % (i + 1, titulo))
            ax.axis("off")
    fig.savefig(destino, dpi=140, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--lado-30m", type=int, default=360,
                    help="lado de cada regiao em pixels de 30 m; multiplo de 12")
    ap.add_argument("--regioes", type=int, default=3)
    ap.add_argument("--lambda-tv", type=float, default=0.0002)
    args = ap.parse_args()
    if args.lado_30m % FATOR or args.regioes < 1:
        ap.error("lado-30m deve ser multiplo de 12; regioes >= 1")
    gdal.UseExceptions()
    inicio = time.time()
    dev = ambiente.exigir_gpu()
    pan = gdal.Open(args.pan, gdal.GA_ReadOnly)
    ndvi = gdal.Open(args.ndvi, gdal.GA_ReadOnly)
    if pan is None or ndvi is None or ndvi.GetRasterBand(1).GetDescription() != "NDVI_median":
        raise ValueError("PAN ou NDVI mediana original ausente")
    gt = pan.GetGeoTransform()
    cw, ch = math.ceil(pan.RasterXSize / FATOR), math.ceil(pan.RasterYSize / FATOR)
    bounds = (gt[0], gt[3] - 30 * ch, gt[0] + 30 * cw, gt[3])
    vrt = gdal.Translate("", ndvi, format="VRT", bandList=[1], noData=0)
    coarse = gdal.Warp("", vrt, format="MEM", dstSRS=pan.GetProjection(),
                       outputBounds=bounds, width=cw, height=ch,
                       srcNodata=0, dstNodata=0, resampleAlg="bilinear",
                       outputType=gdal.GDT_Float32)
    raw = coarse.ReadAsArray()
    valido_30 = raw > 0
    verdade_30 = np.where(valido_30, (raw - 10000.0) / 10000.0, 0).astype(np.float32)
    media_global = float(verdade_30[valido_30].mean())
    desvio_global = float(verdade_30[valido_30].std())
    regioes = escolher_regioes(verdade_30, valido_30, args.lado_30m, args.regioes)
    print("[regioes] "+str([(x, y, round(c, 3)) for _, x, y, c in regioes]), flush=True)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if saida.exists() or saida.with_suffix(".png").exists():
        raise FileExistsError("comparacao ja existe; escolha outra saida")
    resultados, linhas = [], []
    config_antiga = SimpleNamespace(beta=400.0, lambda_tv=0.08, lr=0.03, iteracoes=60)
    for nreg, (_, cx, cy, cobertura) in enumerate(regioes, 1):
        lado = args.lado_30m
        ref = verdade_30[cy:cy + lado, cx:cx + lado]
        valido_ref = valido_30[cy:cy + lado, cx:cx + lado]
        pan_fino = pan_30m(pan, cx, cy, lado)
        sub = lado // FATOR
        v = valido_ref.reshape(sub, FATOR, sub, FATOR).all(axis=(1, 3))
        v &= (pan_fino > 0).reshape(sub, FATOR, sub, FATOR).all(axis=(1, 3))
        y = ref.reshape(sub, FATOR, sub, FATOR).mean(axis=(1, 3))
        y[~v] = 0
        mascara = np.repeat(np.repeat(v, FATOR, axis=0), FATOR, axis=1)
        print("[regiao %d] %d,%d | %dx%d a 30m | cobertura %.1f%% | desvio %.4f" %
              (nreg, cx, cy, lado, lado, 100 * mascara.mean(), float(y[v].std())), flush=True)
        pan_quantizada = pan_fino.clip(0, 255).astype(np.uint8)
        antigo, _, mascara_antiga, _ = fundir_v33(
            pan_quantizada, y, v, media_global, desvio_global,
            config_antiga, dev, (-1.0, 1.0))
        yt = torch.from_numpy(y.astype(np.float32)).to(dev)
        vt = torch.from_numpy(v.astype(np.float32)).to(dev)
        pt = torch.from_numpy(pan_quantizada.astype(np.float32) / 255).to(dev)
        eta = 0.01 * torch.linalg.vector_norm(gradiente(pt), dim=0).max().item()
        with torch.no_grad():
            novo, _, _, hist = resolver(yt, vt, pt, args.lambda_tv,
                                         eta, 0.02, 120, 35)
            bilinear = F.interpolate(yt[None, None], scale_factor=FATOR,
                                     mode="bilinear", align_corners=False)[0, 0]
            den = F.interpolate(vt[None, None], scale_factor=FATOR,
                                mode="bilinear", align_corners=False)[0, 0]
            bilinear = bilinear / den.clamp_min(1e-6)
        novo = novo.cpu().numpy()
        bilinear = bilinear.cpu().numpy()
        mascara &= mascara_antiga
        pontuacoes = {"bilinear": metricas(bilinear, ref, mascara),
                      "v33": metricas(antigo, ref, mascara),
                      "wtv": metricas(novo, ref, mascara)}
        print("[regiao %d] RMSE bilinear %.5f | v33 %.5f | wTV %.5f" %
              (nreg, pontuacoes["bilinear"]["rmse"],
               pontuacoes["v33"]["rmse"], pontuacoes["wtv"]["rmse"]), flush=True)
        resultados.append({"regiao": nreg, "x30": cx, "y30": cy,
                           "cobertura_original": cobertura,
                           "pixels_avaliados": int(mascara.sum()),
                           "iteracoes_wtv": hist[-1]["iteracao"],
                           "metricas": pontuacoes})
        linhas.append({"verdade": ref, "bilinear": bilinear,
                      "v33": antigo, "wtv": novo, "mascara": mascara})
    figura(saida.with_suffix(".png"), linhas)
    agregado = {}
    for metodo in ("bilinear", "v33", "wtv"):
        agregado[metodo] = {}
        for metrica in ("rmse", "mae", "correlacao"):
            valores = [r["metricas"][metodo][metrica] for r in resultados]
            pesos = [r["pixels_avaliados"] for r in resultados]
            agregado[metodo][metrica] = float(
                np.sqrt(np.average(np.square(valores), weights=pesos)) if metrica == "rmse"
                else np.average(valores, weights=pesos))
    rel = {"objetivo": "teste de resolucao reduzida 360m -> 30m com referencia NDVI 30m retida",
           "limite": "resultado nao mede fidelidade ao NDVI real de 2,5m",
           "fonte_pan": str(Path(args.pan).resolve()),
           "fonte_ndvi": str(Path(args.ndvi).resolve()),
           "parametros": {"regioes": args.regioes, "lado_30m": args.lado_30m,
                          "v33": vars(config_antiga), "lambda_wtv": args.lambda_tv,
                          "media_cena_v33": media_global,
                          "desvio_cena_v33": desvio_global},
           "agregado": agregado, "regioes": resultados,
           "tempo_s": round(time.time() - inicio, 1)}
    saida.write_text(json.dumps(rel, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[resultado] "+json.dumps(agregado, ensure_ascii=False), flush=True)
    print("[arquivos] %s | %s" % (saida, saida.with_suffix(".png")), flush=True)


if __name__ == "__main__":
    main()
