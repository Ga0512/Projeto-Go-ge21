#!/usr/bin/env python3
"""Funde uma estatistica temporal de NDVI com bordas da PAN SPOT5.

O resultado e uma estimativa espacial de NDVI em 2,5 m. A media de cada
celula alinhada de 30 m e projetada de volta ao valor observado; a PAN apenas
reduz a penalidade de variacao nas suas bordas. Nao injeta brilho da PAN no
NDVI. Processa blocos com halo para limitar memoria e evitar emendas.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_variacional_ndvi.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --ndvi ../Data/dados/spot5/colinas_do_sul/original/NDVI_Temporal_Landsat5_Colinas_do_Sul_2007_2008.tif \
    --banda NDVI_stdDev \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_std_pan_variational_2p5m.tif

Para conferir parametros antes da cena inteira, acrescentar --preview-only.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import time
from pathlib import Path

import ambiente  # noqa: F401: caches antes de torch/matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal


FATOR = 12
BANDAS = {"NDVI_median": 1, "NDVI_min": 2, "NDVI_max": 3,
          "NDVI_stdDev": 4}


def _grade_30m(pan):
    gt = pan.GetGeoTransform()
    if abs(gt[1] - 2.5) > 1e-6 or abs(gt[5] + 2.5) > 1e-6 or gt[2] or gt[4]:
        raise ValueError("PAN deve ter pixels north-up de 2,5 m")
    w = math.ceil(pan.RasterXSize / FATOR)
    h = math.ceil(pan.RasterYSize / FATOR)
    bounds = (gt[0], gt[3] - h * 30, gt[0] + w * 30, gt[3])
    return gt, w, h, bounds


def _referencia_30m(pan, ndvi, w, h, bounds, banda):
    opts = dict(format="MEM", dstSRS=pan.GetProjection(), outputBounds=bounds,
                width=w, height=h, srcNodata=0, dstNodata=0,
                outputType=gdal.GDT_Float32)
    vrt = gdal.Translate("", ndvi, format="VRT", bandList=[banda], noData=0)
    raw = gdal.Warp("", vrt, resampleAlg="bilinear", **opts).ReadAsArray()
    if raw is None:
        raise RuntimeError("falhou reprojecao do NDVI")
    valido = raw > 0
    y = np.zeros(raw.shape, dtype=np.float32)
    y[valido] = raw[valido] / 10000.0 - (0.0 if banda == 4 else 1.0)
    if not np.any(valido):
        raise ValueError("banda de NDVI sem dados na cena")
    return y, valido


def _ler_pan(pan, x0, y0, w, h):
    """Le janela alinhada de 2,5 m, completando bordas fora da PAN com zero."""
    arr = np.zeros((h, w), dtype=np.uint8)
    rw = min(w, max(0, pan.RasterXSize - x0))
    rh = min(h, max(0, pan.RasterYSize - y0))
    if rw and rh:
        arr[:rh, :rw] = pan.GetRasterBand(1).ReadAsArray(x0, y0, rw, rh)
    return arr


def _projetar_medias(x, alvo, valido):
    medias = F.avg_pool2d(x, FATOR, stride=FATOR)
    correcao = (alvo - medias) * valido
    x.add_(correcao.repeat_interleave(FATOR, -2).repeat_interleave(FATOR, -1))


def _fundir(pan_array, y_array, mascara_30, media, desvio, args, dev, limites):
    """Minimiza TV guiada + fidelidade bilinear sob D(X)=Y nas celulas validas."""
    p = torch.from_numpy(pan_array.astype(np.float32) / 255.0).to(dev)[None, None]
    y = torch.from_numpy(y_array).to(dev)[None, None]
    mascara = torch.from_numpy(mascara_30).to(dev)[None, None]
    cobertura = F.avg_pool2d((p > 0).float(), FATOR, stride=FATOR)
    valido_30 = (mascara & (cobertura > 0.99)).float()
    valido_2 = valido_30.repeat_interleave(FATOR, -2).repeat_interleave(FATOR, -1)
    # Interpolacao normalizada: 0 (NoData) nao puxa o NDVI vizinho para baixo.
    numerador = F.interpolate(y * valido_30, scale_factor=FATOR,
                              mode="bilinear", align_corners=False)
    denominador = F.interpolate(valido_30, scale_factor=FATOR,
                                mode="bilinear", align_corners=False)
    base_fisica = numerador / denominador.clamp_min(1e-6)
    base = (base_fisica - media) / desvio
    alvo = (y - media) / desvio
    base = base * valido_2
    with torch.no_grad():
        _projetar_medias(base, alvo, valido_30)
    referencia = base.detach().clone()
    x = torch.nn.Parameter(referencia.clone())

    dx_pan = p[..., :, 1:] - p[..., :, :-1]
    dy_pan = p[..., 1:, :] - p[..., :-1, :]
    wx = torch.exp(-args.beta * dx_pan.square())
    wy = torch.exp(-args.beta * dy_pan.square())
    mx = valido_2[..., :, 1:] * valido_2[..., :, :-1]
    my = valido_2[..., 1:, :] * valido_2[..., :-1, :]
    n = valido_2.sum().clamp_min(1)
    nx, ny = mx.sum().clamp_min(1), my.sum().clamp_min(1)
    otimizador = torch.optim.Adam([x], lr=args.lr)
    for _ in range(args.iteracoes):
        otimizador.zero_grad(set_to_none=True)
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        tv = ((wx * (dx.square() + 1e-4).sqrt() * mx).sum() / nx +
              (wy * (dy.square() + 1e-4).sqrt() * my).sum() / ny)
        ancora = ((x - referencia).square() * valido_2).sum() / n
        perda = ancora + args.lambda_tv * tv
        perda.backward()
        otimizador.step()
        with torch.no_grad():
            _projetar_medias(x, alvo, valido_30)
            x.mul_(valido_2)

    with torch.no_grad():
        fused = (x * desvio + media).clamp(*limites) * valido_2
        base_phys = (referencia * desvio + media).clamp(*limites) * valido_2
        erro = (F.avg_pool2d(fused, FATOR, stride=FATOR) - y) * valido_30
        rmse = torch.sqrt(erro.square().sum() / valido_30.sum().clamp_min(1))
        delta = torch.sqrt(((fused - base_phys).square() * valido_2).sum() / n)
        out = fused[0, 0].cpu().numpy().astype(np.float32)
        bas = base_phys[0, 0].cpu().numpy().astype(np.float32)
        mask = valido_2[0, 0].cpu().numpy().astype(bool)
        metricas = {"rmse_30m": float(rmse), "rmse_vs_bilinear_2p5m": float(delta),
                    "celulas_30m": int(valido_30.sum().item())}
    return out, bas, mask, metricas


def _escolher_preview(y, mascara, bloco):
    """Escolhe area inteiramente coberta e com contraste temporal apreciavel."""
    melhor = (-1, 0, 0)
    for cy in range(0, y.shape[0], bloco):
        for cx in range(0, y.shape[1], bloco):
            a = y[cy:cy + bloco, cx:cx + bloco]
            valid = mascara[cy:cy + bloco, cx:cx + bloco]
            if valid.mean() < 0.85:
                continue
            score = float(np.std(a[valid]))
            if score > melhor[0]:
                melhor = (score, cx, cy)
    if melhor[0] < 0:
        raise ValueError("nenhum bloco de preview com cobertura suficiente")
    return melhor[1], melhor[2]


def _preview_png(pan_arr, bilinear, fused, valido, nome_banda, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Janela de 768x768 px: os mesmos limites nos dois paineis de NDVI.
    h, w = fused.shape
    cy, cx = h // 2, w // 2
    raio = min(384, cy, cx, h - cy, w - cx)
    s = np.s_[cy - raio:cy + raio, cx - raio:cx + raio]
    a, b, c, m = pan_arr[s], bilinear[s], fused[s], valido[s]
    vals = np.r_[b[m], c[m]]
    vmin, vmax = np.percentile(vals, [2, 98])
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5), constrained_layout=True)
    axes[0].imshow(a, cmap="gray", vmin=25, vmax=190)
    axes[0].set_title("PAN SPOT5, 2.5 m")
    for ax, img, titulo in zip(axes[1:3], (b, c),
                                (nome_banda + " bilinear", "Variational fusion")):
        ax.imshow(np.ma.masked_where(~m, img), cmap="viridis",
                  vmin=vmin, vmax=vmax)
        ax.set_title(titulo)
    delta = c - b
    q = max(float(np.percentile(np.abs(delta[m]), 98)), 1e-6)
    axes[3].imshow(np.ma.masked_where(~m, delta), cmap="coolwarm",
                   vmin=-q, vmax=q)
    axes[3].set_title("Fused - bilinear")
    for ax in axes:
        ax.axis("off")
    fig.savefig(destino, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--banda", choices=list(BANDAS), default="NDVI_stdDev")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--bloco", type=int, default=128, help="lado do bloco em celulas de 30 m")
    ap.add_argument("--halo", type=int, default=6, help="halo em celulas de 30 m")
    ap.add_argument("--iteracoes", type=int, default=60)
    ap.add_argument("--lambda-tv", type=float, default=0.08)
    ap.add_argument("--beta", type=float, default=400.0)
    ap.add_argument("--lr", type=float, default=0.03)
    args = ap.parse_args()
    if args.bloco < 16 or args.halo < 1 or args.iteracoes < 1:
        ap.error("bloco >= 16, halo >= 1, iteracoes >= 1")
    gdal.UseExceptions()
    dev = ambiente.exigir_gpu()
    pan = gdal.Open(args.pan, gdal.GA_ReadOnly)
    ndvi = gdal.Open(args.ndvi, gdal.GA_ReadOnly)
    if pan is None or ndvi is None or ndvi.RasterCount != 4:
        raise ValueError("PAN ou NDVI temporal original nao encontrado")
    numero_banda = BANDAS[args.banda]
    if ndvi.GetRasterBand(numero_banda).GetDescription() != args.banda:
        raise ValueError("banda %d nao e %s" % (numero_banda, args.banda))
    gt, cw, ch, bounds = _grade_30m(pan)
    y, mascara = _referencia_30m(pan, ndvi, cw, ch, bounds, numero_banda)
    media, desvio = float(y[mascara].mean()), float(y[mascara].std())
    px, py = _escolher_preview(y, mascara, args.bloco)
    limites = (0.0, 1.0) if numero_banda == 4 else (-1.0, 1.0)
    nodata = 0.0 if numero_banda == 4 else -9999.0
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    temporario = saida.with_suffix(".incomplete.tif")
    if saida.exists() or temporario.exists():
        raise FileExistsError("saida ou temporario ja existe; revise antes de substituir")
    if args.preview_only:
        w = min(args.bloco, cw - px) * FATOR
        h = min(args.bloco, ch - py) * FATOR
        w = min(w, pan.RasterXSize - px * FATOR)
        h = min(h, pan.RasterYSize - py * FATOR)
        origem_x, origem_y = px * FATOR, py * FATOR
    else:
        w, h = pan.RasterXSize, pan.RasterYSize
        origem_x = origem_y = 0
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(str(temporario), w, h, 1, gdal.GDT_Float32,
                     options=["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512",
                              "COMPRESS=DEFLATE", "PREDICTOR=3", "ZLEVEL=1",
                              "BIGTIFF=YES", "NUM_THREADS=4"])
    out.SetGeoTransform((gt[0] + origem_x * gt[1], gt[1], 0,
                         gt[3] + origem_y * gt[5], 0, gt[5]))
    out.SetProjection(pan.GetProjection())
    out.GetRasterBand(1).SetNoDataValue(nodata)
    out.GetRasterBand(1).SetDescription(args.banda + "_PAN_variational")
    if nodata < 0 and not args.preview_only:
        out.GetRasterBand(1).Fill(nodata)
    out.SetMetadata({"METHOD": "PAN-guided weighted TV; hard 30m mean fidelity",
                     "SOURCE_NDVI": str(Path(args.ndvi).resolve()),
                     "SOURCE_PAN": str(Path(args.pan).resolve()),
                     "NOTE": "Estimated 2.5m structure; not measured 2.5m NDVI"})

    blocos = [(cx, cy) for cy in range(0, ch, args.bloco)
              for cx in range(0, cw, args.bloco)
              if np.any(mascara[cy:cy + args.bloco, cx:cx + args.bloco])]
    if args.preview_only:
        blocos = [(px, py)]
    print("[dados] cobertura 30m %.1f%% | media %.5f desvio %.5f | %d blocos | GPU %s" %
          (100 * np.mean(mascara), media, desvio, len(blocos), dev), flush=True)
    t0, sum_erro, sum_delta, ncel = time.time(), 0.0, 0.0, 0
    preview_feito = False
    for i, (cx, cy) in enumerate(blocos, 1):
        x0, y0 = max(0, cx - args.halo), max(0, cy - args.halo)
        x1, y1 = min(cw, cx + args.bloco + args.halo), min(ch, cy + args.bloco + args.halo)
        pan_arr = _ler_pan(pan, x0 * FATOR, y0 * FATOR,
                           (x1 - x0) * FATOR, (y1 - y0) * FATOR)
        bloco_y = y[y0:y1, x0:x1]
        bloco_mascara = mascara[y0:y1, x0:x1]
        fused, bilinear, valido_fino, met = _fundir(
            pan_arr, bloco_y, bloco_mascara, media, desvio, args, dev, limites)
        left, top = (cx - x0) * FATOR, (cy - y0) * FATOR
        core_w = min(args.bloco, cw - cx) * FATOR
        core_h = min(args.bloco, ch - cy) * FATOR
        core_w = min(core_w, pan.RasterXSize - cx * FATOR)
        core_h = min(core_h, pan.RasterYSize - cy * FATOR)
        core = fused[top:top + core_h, left:left + core_w].copy()
        core[~valido_fino[top:top + core_h, left:left + core_w]] = nodata
        dest_x, dest_y = cx * FATOR - origem_x, cy * FATOR - origem_y
        out.GetRasterBand(1).WriteArray(core, dest_x, dest_y)
        if (cx, cy) == (px, py) and not preview_feito:
            _preview_png(pan_arr, bilinear, fused, valido_fino, args.banda,
                         saida.with_suffix(".preview.png"))
            preview_feito = True
        sum_erro += met["rmse_30m"] ** 2 * met["celulas_30m"]
        sum_delta += met["rmse_vs_bilinear_2p5m"] ** 2 * met["celulas_30m"]
        ncel += met["celulas_30m"]
        if i % 10 == 0 or i == len(blocos):
            print("[fusao] %d/%d blocos | %.0fs | rmse30=%.6f delta=%.6f" %
                  (i, len(blocos), time.time() - t0,
                   math.sqrt(sum_erro / max(ncel, 1)),
                   math.sqrt(sum_delta / max(ncel, 1))), flush=True)
    out.FlushCache()
    out.BuildOverviews("AVERAGE", [4, 16, 64])
    out = None
    temporario.replace(saida)
    rel = {"saida": str(saida.resolve()), "preview_only": args.preview_only,
           "pan": str(Path(args.pan).resolve()), "ndvi": str(Path(args.ndvi).resolve()),
           "banda_fonte": numero_banda, "nome_banda": args.banda,
           "escala": "valor_bruto/10000" if numero_banda == 4 else
                     "(valor_bruto-10000)/10000",
           "resolucao_m": 2.5, "referencia_m": 30,
           "metodo": "weighted TV + ancora bilinear sob media 30m projetada",
           "parametros": {"iteracoes": args.iteracoes, "lambda_tv": args.lambda_tv,
                          "beta": args.beta, "lr": args.lr, "bloco_30m": args.bloco,
                          "halo_30m": args.halo},
           "blocos": len(blocos), "celulas_30m_avaliadas": ncel,
           "rmse_reducao_30m": math.sqrt(sum_erro / max(ncel, 1)),
           "rmse_vs_bilinear_2p5m": math.sqrt(sum_delta / max(ncel, 1)),
           "tempo_s": round(time.time() - t0, 1)}
    saida.with_suffix(".json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
    print("OK -> %s (%.1f GiB)" % (saida, saida.stat().st_size / 2**30), flush=True)


if __name__ == "__main__":
    main()
