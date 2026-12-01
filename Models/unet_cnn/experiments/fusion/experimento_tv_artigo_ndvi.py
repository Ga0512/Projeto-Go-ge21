#!/usr/bin/env python3
"""Piloto de NDVI mediano com weighted TV de Ehrhardt e Betcke (2016).

Implementa a regularizacao wTV da equacao 3.2 e o proximal dual do Algoritmo 1.
O operador de observacao do artigo, proprio de MRI, e substituido pela media
espacial 12 x 12 da grade PAN para a grade de aproximadamente 30 m. O problema
resultante e resolvido por ADMM; a etapa de fidelidade tem solucao fechada para
essa media por blocos. Esta e uma adaptacao explicita do modelo de observacao,
nao uma reproducao da aquisicao MRI nem uma medicao de NDVI em 2,5 m.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/experimento_tv_artigo_ndvi.py \\
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \\
    --ndvi ../Data/dados/spot5/colinas_do_sul/original/NDVI_Temporal_Landsat5_Colinas_do_Sul_2007_2008.tif \\
    --anterior ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \\
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/tv_artigo_mediana_piloto.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import time
from pathlib import Path

import ambiente  # caches antes de torch e matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal


FATOR = 12


def gradiente(u):
    """Diferencas para frente, com derivada zero na borda."""
    g = torch.zeros((2, *u.shape), device=u.device, dtype=u.dtype)
    g[0, :, :-1] = u[:, 1:] - u[:, :-1]
    g[1, :-1, :] = u[1:, :] - u[:-1, :]
    return g


def divergencia(p):
    """Divergencia tal que <grad u,p> = -<u,div p>."""
    d = p[0] + p[1]
    d = d.clone()
    d[:, 1:] -= p[0, :, :-1]
    d[1:, :] -= p[1, :-1, :]
    return d


def proximal_wtv(y, alpha, pesos, passos, p_inicial=None):
    """Algoritmo 1: projecao do dual no disco unitario + Nesterov."""
    p = torch.zeros((2, *y.shape), dtype=y.dtype, device=y.device) if p_inicial is None else p_inicial
    q = p.clone()
    t = 1.0
    passo = 1.0 / (8.0 * alpha * alpha)
    for _ in range(passos):
        u = (y + alpha * divergencia(pesos * q)).clamp_(-1.0, 1.0)
        g = alpha * pesos * gradiente(u)
        novo = q + passo * g
        novo = novo / torch.linalg.vector_norm(novo, dim=0).clamp_min(1.0)
        t_novo = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        q = novo + ((t - 1.0) / t_novo) * (novo - p)
        p, t = novo, t_novo
    u = (y + alpha * divergencia(pesos * p)).clamp_(-1.0, 1.0)
    return u, p


def resolver(y, valido, pan, lam, eta, rho, iteracoes, prox_passos):
    """ADMM para 0.5||M(Dx-y)||^2 + lambda*wTV(x), D=media 12x12."""
    gp = gradiente(pan)
    modulo = torch.linalg.vector_norm(gp, dim=0)
    pesos = eta / torch.sqrt(modulo.square() + eta * eta)
    # Sem suporte da PAN, nao introduzir bordas artificiais na guia.
    pesos = torch.where(pan > 0, pesos, torch.ones_like(pesos))
    base = F.interpolate(y[None, None] * valido[None, None], scale_factor=FATOR,
                         mode="bilinear", align_corners=False)[0, 0]
    den = F.interpolate(valido[None, None], scale_factor=FATOR,
                        mode="bilinear", align_corners=False)[0, 0]
    base = (base / den.clamp_min(1e-6)).clamp(-1.0, 1.0)
    x = base.clone()
    z = base.clone()
    dual = torch.zeros_like(base)
    p = None
    historico = []
    n = float(FATOR * FATOR)
    for k in range(1, iteracoes + 1):
        q = z - dual
        media_q = F.avg_pool2d(q[None, None], FATOR, stride=FATOR)[0, 0]
        incremento = valido * (y - media_q) / (1.0 + n * rho)
        x = q + incremento.repeat_interleave(FATOR, 0).repeat_interleave(FATOR, 1)
        z_ant = z
        z, p = proximal_wtv(x + dual, lam / rho, pesos, prox_passos, p)
        dual = dual + x - z
        if k == 1 or k % 10 == 0 or k == iteracoes:
            residual_p = torch.sqrt(torch.mean((x - z).square())).item()
            residual_d = (rho * torch.sqrt(torch.mean((z - z_ant).square()))).item()
            erro = (F.avg_pool2d(z[None, None], FATOR, stride=FATOR)[0, 0] - y) * valido
            rmse = torch.sqrt(erro.square().sum() / valido.sum().clamp_min(1)).item()
            hist = {"iteracao": k, "residual_primal": residual_p,
                    "residual_dual": residual_d, "rmse_30m": rmse}
            historico.append(hist)
            print("[admm] %3d/%d primal=%.6g dual=%.6g rmse30=%.6f" %
                  (k, iteracoes, residual_p, residual_d, rmse), flush=True)
        if k >= 20 and residual_p < 2e-5 and residual_d < 2e-5:
            break
    return z, base, pesos, historico


def salvar_tif(caminho, arr, pan_src, x0, y0, valido_2):
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(str(caminho), arr.shape[1], arr.shape[0], 1, gdal.GDT_Float32,
                     options=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3"])
    gt = pan_src.GetGeoTransform()
    out.SetGeoTransform((gt[0] + gt[1] * x0, gt[1], 0,
                         gt[3] + gt[5] * y0, 0, gt[5]))
    out.SetProjection(pan_src.GetProjection())
    b = out.GetRasterBand(1)
    b.SetNoDataValue(-9999.0)
    b.SetDescription("NDVI_median_PAN_wTV_Ehrhardt_Betcke")
    out_arr = arr.astype(np.float32).copy()
    out_arr[~valido_2] = -9999.0
    b.WriteArray(out_arr)
    out.SetMetadata({"METHOD": "Ehrhardt-Betcke 2016 Eq.3.2 wTV + Algorithm 1 FGP; ADMM with spatial area-mean observation",
                     "LIMITATION": "2.5m estimate; MRI forward operator replaced by approximate Landsat spatial operator"})
    out.FlushCache()
    out = None


def salvar_png(caminho, pan, base, anterior, novo, valido_2, comum_2):
    imagens = [base, anterior, novo]
    vv = np.concatenate([v[comum_2] for v in imagens])
    vmin, vmax = np.percentile(vv, [2, 98])
    fig, axs = plt.subplots(1, 5, figsize=(19, 4.5), constrained_layout=True)
    axs[0].imshow(pan, cmap="gray", vmin=25, vmax=190)
    axs[0].set_title("PAN 2,5 m")
    for i, (a, titulo) in enumerate(zip(imagens,
                                         ("NDVI bilinear", "Fusao anterior", "TV do artigo")), 1):
        mascara = comum_2 if i == 2 else valido_2
        axs[i].imshow(np.ma.masked_where(~mascara, a), cmap="gray",
                      vmin=vmin, vmax=vmax)
        axs[i].set_title(titulo)
    delta = novo - anterior
    q = max(float(np.percentile(np.abs(delta[comum_2]), 98)), 1e-5)
    axs[4].imshow(np.ma.masked_where(~comum_2, delta), cmap="coolwarm", vmin=-q, vmax=q)
    axs[4].set_title("TV nova - anterior")
    for ax in axs:
        ax.axis("off")
    fig.savefig(caminho, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--anterior", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--x", type=int, default=4080)
    ap.add_argument("--y", type=int, default=9216)
    ap.add_argument("--lado-celulas", type=int, default=96)
    ap.add_argument("--lambda-tv", type=float, default=0.002)
    ap.add_argument("--rho", type=float, default=0.02)
    ap.add_argument("--eta-fracao-max-grad", type=float, default=0.01)
    ap.add_argument("--iteracoes", type=int, default=120)
    ap.add_argument("--prox-passos", type=int, default=35)
    args = ap.parse_args()
    if args.x % FATOR or args.y % FATOR or args.lado_celulas < 8:
        ap.error("x/y devem alinhar a 12 pixels e lado-celulas >= 8")
    if min(args.lambda_tv, args.rho, args.eta_fracao_max_grad) <= 0:
        ap.error("lambda-tv, rho e eta-fracao-max-grad devem ser positivos")
    gdal.UseExceptions()
    inicio = time.time()
    dev = ambiente.exigir_gpu()
    pan_src = gdal.Open(args.pan, gdal.GA_ReadOnly)
    ndvi_src = gdal.Open(args.ndvi, gdal.GA_ReadOnly)
    ant_src = gdal.Open(args.anterior, gdal.GA_ReadOnly)
    if not all((pan_src, ndvi_src, ant_src)):
        raise FileNotFoundError("PAN, NDVI original ou fusao anterior indisponivel")
    if ndvi_src.GetRasterBand(1).GetDescription() != "NDVI_median":
        raise ValueError("banda 1 da fonte nao e NDVI_median")
    lado = args.lado_celulas * FATOR
    if args.x + lado > pan_src.RasterXSize or args.y + lado > pan_src.RasterYSize:
        raise ValueError("janela fora da PAN")
    pan = pan_src.GetRasterBand(1).ReadAsArray(args.x, args.y, lado, lado)
    anterior = ant_src.GetRasterBand(1).ReadAsArray(args.x, args.y, lado, lado)
    gt = pan_src.GetGeoTransform()
    # Mesma grade de 30 m e mesma reprojecao da fusao anterior. Reprojetar
    # somente a janela muda ligeiramente o resultado do GDAL nas bordas.
    cw = math.ceil(pan_src.RasterXSize / FATOR)
    ch = math.ceil(pan_src.RasterYSize / FATOR)
    bounds = (gt[0], gt[3] - ch * 30, gt[0] + cw * 30, gt[3])
    vrt = gdal.Translate("", ndvi_src, format="VRT", bandList=[1], noData=0)
    coarse = gdal.Warp("", vrt, format="MEM", dstSRS=pan_src.GetProjection(),
                       outputBounds=bounds, width=cw,
                       height=ch, srcNodata=0, dstNodata=0,
                       resampleAlg="bilinear", outputType=gdal.GDT_Float32)
    raw = coarse.GetRasterBand(1).ReadAsArray(args.x // FATOR, args.y // FATOR,
                                              args.lado_celulas, args.lado_celulas)
    valido = (raw > 0) & (pan.reshape(args.lado_celulas, FATOR,
                                      args.lado_celulas, FATOR) > 0).all(axis=(1, 3))
    y = np.where(valido, (raw - 10000.0) / 10000.0, 0).astype(np.float32)
    if valido.mean() < 0.8:
        raise ValueError("janela com menos de 80% de NDVI/PAN validos")
    print("[dados] %dx%d PAN | %dx%d NDVI 30m | cobertura %.1f%% | GPU %s" %
          (lado, lado, args.lado_celulas, args.lado_celulas,
           100 * valido.mean(), dev), flush=True)
    p = torch.from_numpy(pan.astype(np.float32) / 255).to(dev)
    yt = torch.from_numpy(y).to(dev)
    mt = torch.from_numpy(valido.astype(np.float32)).to(dev)
    max_grad = torch.linalg.vector_norm(gradiente(p), dim=0).max().item()
    eta = args.eta_fracao_max_grad * max_grad
    if eta == 0:
        raise ValueError("PAN sem gradientes")
    with torch.no_grad():
        novo, base, pesos, hist = resolver(yt, mt, p, args.lambda_tv,
                                           eta, args.rho, args.iteracoes,
                                           args.prox_passos)
    novo = novo.cpu().numpy()
    base = base.cpu().numpy()
    pesos_np = pesos.cpu().numpy()
    valido_2 = np.repeat(np.repeat(valido, FATOR, axis=0), FATOR, axis=1)
    anterior_valido = np.isfinite(anterior) & (anterior > -100)
    comparavel_30 = valido & anterior_valido.reshape(args.lado_celulas, FATOR,
                                                       args.lado_celulas, FATOR).all(axis=(1, 3))
    comum_2 = np.repeat(np.repeat(comparavel_30, FATOR, axis=0), FATOR, axis=1)
    if not comparavel_30.any():
        raise ValueError("nenhuma celula comparavel entre o NDVI e a fusao anterior")
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if any(p.exists() for p in (saida, saida.with_suffix(".png"), saida.with_suffix(".json"))):
        raise FileExistsError("arquivos do piloto ja existem; escolha outra saida")
    salvar_tif(saida, novo, pan_src, args.x, args.y, valido_2)
    salvar_png(saida.with_suffix(".png"), pan, base, anterior, novo,
               valido_2, comum_2)
    def rmse30(a):
        m = a.reshape(args.lado_celulas, FATOR,
                      args.lado_celulas, FATOR).mean(axis=(1, 3))
        return float(np.sqrt(np.mean((m[comparavel_30] - y[comparavel_30]) ** 2)))
    rel = {
        "metodo": "wTV Ehrhardt-Betcke Eq. 3.2; FGP Alg. 1; ADMM adaptado para media espacial",
        "equacao": "min_X 0.5*||M(DX-Y)||^2 + lambda*sum_i w_i*||grad X_i||_2",
        "limite": "Estimativa espacial; mediana temporal e media espacial nao comutam exatamente",
        "fonte": "https://doi.org/10.1137/15M1047325",
        "janela_pan": {"x": args.x, "y": args.y, "lado_px": lado},
        "parametros": {"lambda_tv": args.lambda_tv, "rho": args.rho,
                        "eta": eta, "eta_fracao_max_grad": args.eta_fracao_max_grad,
                        "iteracoes_max": args.iteracoes, "prox_passos": args.prox_passos},
        "ndvi_valido_pct": round(100 * float(valido.mean()), 2),
        "celulas_comparaveis_30m": int(comparavel_30.sum()),
        "peso_p10_p50_p90": np.percentile(pesos_np[valido_2], [10, 50, 90]).tolist(),
        "rmse30_bilinear": rmse30(base),
        "rmse30_anterior": rmse30(anterior),
        "rmse30_tv_artigo": rmse30(novo),
        "delta_rmse_fino_vs_anterior": float(np.sqrt(np.mean((novo[comum_2] - anterior[comum_2]) ** 2))),
        "admm": hist, "tempo_s": round(time.time() - inicio, 1),
    }
    saida.with_suffix(".json").write_text(json.dumps(rel, indent=2), encoding="utf-8")
    print("[fim] %s | RMSE30 bilinear %.6f antigo %.6f TV %.6f | %.1fs" %
          (saida, rel["rmse30_bilinear"], rel["rmse30_anterior"],
           rel["rmse30_tv_artigo"], rel["tempo_s"]), flush=True)


if __name__ == "__main__":
    main()
