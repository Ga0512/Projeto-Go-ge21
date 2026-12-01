#!/usr/bin/env python3
"""Aplica a equacao 16 do AWLP-H ao RGB Landsat e PAN SPOT5 em um recorte.

Porta as operacoes de MTF_GLP_AWLP_Haze.m, LPfilterGauss.m e
estimation_alpha.m dos autores, usando decimation=false. O unico preparo
externo e a interpolacao do RGB de 30 m a 2,5 m: bilinear, declarada no
relatorio porque interp23tap.m nao aceita fator 12. Nao adiciona correcao de
media, normalizacao de pesos, limitacao de valores ou filtros alternativos.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/experiments/fusion/fusao_awlph_equacao16_piloto.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --rgb ../Data/dados/spot5/colinas_do_sul/original/landsat5_rgb_2007_2008_30m.tif \
    --x 4320 --y 8952 --lado 1152 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_awlph_eq16_piloto.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal

gdal.UseExceptions()


def filtro_mtf(ratio: int) -> np.ndarray:
    """Traduz LPfilterGauss + fwind1: resposta gaussiana e janela Kaiser radial."""
    n = 41
    alpha = np.sqrt((n / (2 * ratio)) ** 2 / (-2 * np.log(0.3)))
    eixo = np.arange(n, dtype=np.float64) - n // 2
    yy, xx = np.meshgrid(eixo, eixo, indexing="ij")
    resposta = np.exp(-(xx * xx + yy * yy) / (2 * alpha * alpha))
    # fwind1 transforma kaiser(41) em janela circular pelo metodo de Huang.
    raio = np.sqrt(xx * xx + yy * yy)
    janela = np.zeros_like(raio)
    dentro = raio <= n // 2
    janela[dentro] = np.i0(0.5 * np.sqrt(1 - (raio[dentro] / (n // 2)) ** 2)) / np.i0(0.5)
    impulso = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(resposta))).real
    return impulso * janela


def filtrar(imagem: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    margem = kernel.shape[-1] // 2
    return F.conv2d(F.pad(imagem, (margem,) * 4, mode="replicate"), kernel)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True, type=Path)
    ap.add_argument("--rgb", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--x", required=True, type=int)
    ap.add_argument("--y", required=True, type=int)
    ap.add_argument("--lado", required=True, type=int)
    args = ap.parse_args()
    if min(args.x, args.y, args.lado) < 0 or args.lado == 0 or any(
        numero % 12 for numero in (args.x, args.y, args.lado)
    ):
        ap.error("x, y e lado precisam ser positivos e multiplos de 12")

    pan_ds = gdal.Open(str(args.pan))
    rgb_ds = gdal.Open(str(args.rgb))
    pg, rg = pan_ds.GetGeoTransform(), rgb_ds.GetGeoTransform()
    if abs(pg[1] * 12 - rg[1]) > 1e-6 or abs(pg[5] * 12 - rg[5]) > 1e-6:
        raise ValueError("Grades PAN/RGB nao estao em relacao 12:1")
    if abs(pg[0] - rg[0]) > 1e-6 or abs(pg[3] - rg[3]) > 1e-6:
        raise ValueError("Origens PAN/RGB diferentes")
    ux, uy, n = args.x // 12, args.y // 12, args.lado // 12
    pan = pan_ds.GetRasterBand(1).ReadAsArray(args.x, args.y, args.lado, args.lado)
    rgb = rgb_ds.ReadAsArray(ux, uy, n, n)
    if pan is None or rgb is None or rgb.shape != (3, n, n):
        raise ValueError("Nao foi possivel ler o recorte das duas imagens")
    if np.any(pan == 0) or np.any(rgb == 0):
        raise ValueError("O recorte contem NoData; escolha uma area inteiramente coberta")

    device = ambiente.exigir_gpu()
    kernel_np = filtro_mtf(12)
    with torch.no_grad():
        p = torch.as_tensor(pan, device=device, dtype=torch.float64)[None, None]
        m_lr = torch.as_tensor(rgb, device=device, dtype=torch.float64)[None] / 10000.0
        m = F.interpolate(m_lr, size=p.shape[-2:], mode="bilinear", align_corners=False)
        kernel = torch.as_tensor(kernel_np, device=device, dtype=torch.float64)[None, None]

        # Corresponde a estimation_alpha(I_MS, LPfilterGauss(PAN), 'global').
        p_lp = filtrar(p, kernel)
        pesos = torch.linalg.lstsq(m[0].reshape(3, -1).T, p_lp.reshape(-1, 1)).solution[:, 0]
        haze = m.amin(dim=(-2, -1), keepdim=True)
        intensidade = ((m - haze) * pesos[None, :, None, None]).sum(dim=1, keepdim=True)

        # Mesma equivalencia de histograma do MTF_GLP_AWLP_Haze.m.
        p_ajustada = (p - p_lp.mean()) * (intensidade.std() / p_lp.std()) + intensidade.mean()
        detalhe = p_ajustada - filtrar(p_ajustada, kernel)
        ganho = (m - haze) / (intensidade + torch.finfo(torch.float64).eps)
        saida = m + ganho * detalhe
        fusao = saida[0].cpu().numpy().astype(np.float32)
        resumo = {
            "metodo": "AWLP-H, equacao 16, port de MTF_GLP_AWLP_Haze.m",
            "interpolacao_rgb_30m_a_2p5m": "bilinear (interp23tap original rejeita fator 12)",
            "decimation": False,
            "filtro": "LPfilterGauss, GNyq=0.3, N=41, fwind1/Kaiser beta=0.5",
            "pesos_regressao": pesos.cpu().tolist(),
            "haze_rgb": haze[0, :, 0, 0].cpu().tolist(),
            "soma_filtro": float(kernel_np.sum()),
            "min_max_fusao": [[float(b.min()), float(b.max())] for b in fusao],
            "proporcao_nao_finita": float(1 - np.isfinite(fusao).mean()),
            "paper": "https://www.mdpi.com/2072-4292/11/19/2315",
            "codigo_autores": "https://openremotesensing.net/knowledgebase/fast-reproducible-pansharpening-based-on-instrument-and-acquisition-modeling-awlp-revisited-2/",
        }
    if not np.isfinite(fusao).all():
        raise ValueError("A fusao produziu valores nao finitos")

    args.saida.parent.mkdir(parents=True, exist_ok=True)
    ds = gdal.GetDriverByName("GTiff").Create(
        str(args.saida), args.lado, args.lado, 3, gdal.GDT_Float32,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3"],
    )
    ds.SetGeoTransform((pg[0] + args.x * pg[1], pg[1], 0, pg[3] + args.y * pg[5], 0, pg[5]))
    ds.SetProjection(pan_ds.GetProjection())
    for i, nome in enumerate(("Red", "Green", "Blue"), start=1):
        ds.GetRasterBand(i).WriteArray(fusao[i - 1])
        ds.GetRasterBand(i).SetDescription(nome)
    ds.FlushCache()
    ds = None
    args.saida.with_suffix(".json").write_text(json.dumps(resumo, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lo = np.percentile(fusao, 2, axis=(1, 2))[:, None, None]
    hi = np.percentile(fusao, 98, axis=(1, 2))[:, None, None]
    vis = np.moveaxis(np.clip((fusao - lo) / (hi - lo), 0, 1), 0, -1)
    plt.imsave(args.saida.with_suffix(".png"), vis)
    print(json.dumps({"saida": str(args.saida), **resumo}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
