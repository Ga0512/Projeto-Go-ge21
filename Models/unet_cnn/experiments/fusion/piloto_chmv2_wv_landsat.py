#!/usr/bin/env python3
"""Piloto local de RGB Landsat + PAN WorldView para avaliar entrada do CHMv2.

Aplica a formulação com TV conjunta e restrição de fidelidade por banda de
He et al. (IGARSS 2012). O artigo estudou IKONOS 4:1; aqui a razão é 60:1,
com sensores diferentes. A função R usa média em bloco, pois o artigo não
especifica seu filtro passa-baixas. Isto aplica a formulação publicada, mas
não reproduz o experimento nem a função de transferência do sensor do artigo.

Uso no WSL, a partir de Models/:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/piloto_chmv2_wv_landsat.py

As saídas ficam em ../Data/dados/wv1/colinas_do_sul/fusion/chmv2_piloto/.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import ambiente
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal, osr
from scipy.ndimage import gaussian_filter

from fusao_tv_he_rgb import resolver

gdal.UseExceptions()

ROOT = Path(__file__).resolve().parents[4] / "Data" / "dados"
PAN = ROOT / "wv1/colinas_do_sul/colinasdosul_vantor_4674.tif"
MASK = ROOT / "wv1/colinas_do_sul/blocos/mascara_gt_cena.vrt"
RGB = ROOT / "spot5/colinas_do_sul/original/landsat5_rgb_2007_2008_30m.tif"
OUT = ROOT / "wv1/colinas_do_sul/fusion/chmv2_piloto"
X_PATCH, Y_PATCH = 8576, 105728
LADO_M = 600
SCALE = 60
PIXEL_M = 0.5


def grade_centrada():
    """Centro de um patch misto do manifesto WV, em coordenadas UTM 22S."""
    ds = gdal.Open(str(PAN))
    gt = ds.GetGeoTransform()
    x = gt[0] + (X_PATCH + 256) * gt[1] + (Y_PATCH + 256) * gt[2]
    y = gt[3] + (X_PATCH + 256) * gt[4] + (Y_PATCH + 256) * gt[5]
    src = osr.SpatialReference()
    src.ImportFromWkt(ds.GetProjection())
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(32722)
    src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    xc, yc, _ = osr.CoordinateTransformation(src, dst).TransformPoint(x, y)
    # Alinhamento exato à grade de 30 m para a redução 60:1.
    xmin = round((xc - LADO_M / 2) / 30) * 30
    ymin = round((yc - LADO_M / 2) / 30) * 30
    return (xmin, ymin, xmin + LADO_M, ymin + LADO_M)


def reprojetar(path, bounds, side, method):
    ds = gdal.Warp("", str(path), format="MEM", dstSRS="EPSG:32722",
                   outputBounds=bounds, width=side, height=side,
                   resampleAlg=method, srcNodata=0, dstNodata=0,
                   multithread=True)
    if ds is None or ds.RasterXSize != side or ds.RasterYSize != side:
        raise RuntimeError(f"Falha ao recortar {path}")
    return ds.ReadAsArray()


def stretch_rgb(a, lo, hi):
    return (np.clip((np.moveaxis(a, 0, -1) - lo) /
                    np.maximum(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def awlph_equacao16(pan, bilinear):
    """Eq. 16 de Vivone et al. (2019), com MTF 0,3 estimada para razão 60.

    Sem MTF/SRF medidos do par Landsat/WorldView, o resultado é uma adaptação
    experimental, não reprodução dos experimentos do artigo.
    """
    p = pan / 255.0
    m = bilinear
    sigma = SCALE * np.sqrt(-2 * np.log(0.3)) / np.pi
    p_lp = gaussian_filter(p, sigma=sigma, mode="nearest")
    weights = np.linalg.lstsq(m.reshape(3, -1).T, p_lp.ravel(), rcond=None)[0]
    haze = m.min(axis=(1, 2), keepdims=True)
    intensity = ((m - haze) * weights[:, None, None]).sum(axis=0)
    p_adj = (p - p_lp.mean()) * (intensity.std() / p_lp.std()) + intensity.mean()
    detail = p_adj - gaussian_filter(p_adj, sigma=sigma, mode="nearest")
    denominator = np.maximum(intensity, 1e-4)
    fused = m + (m - haze) / denominator[None] * detail[None]
    return fused.astype(np.float32), {"sigma_pan_pixels": float(sigma),
                                    "regression_weights": weights.tolist(),
                                    "denominator_min": float(intensity.min()),
                                    "denominator_clamped_fraction": float(np.mean(intensity < 1e-4))}


def salvar_tif(path, arr, bounds, tipo):
    count, height, width = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, count, tipo,
        ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3" if tipo == gdal.GDT_Float32 else "PREDICTOR=2"])
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32722)
    ds.SetProjection(srs.ExportToWkt())
    ds.SetGeoTransform((bounds[0], LADO_M / width, 0, bounds[3], 0, -LADO_M / height))
    for idx, name in enumerate(("Red", "Green", "Blue"), 1):
        band = ds.GetRasterBand(idx)
        band.WriteArray(arr[idx - 1])
        band.SetDescription(name)
    ds.FlushCache()
    ds = None


def main():
    bounds = grade_centrada()
    high = int(LADO_M / PIXEL_M)
    low = high // SCALE
    pan = reprojetar(PAN, bounds, high, "bilinear").astype(np.float32)
    mask = reprojetar(MASK, bounds, high, "near")
    rgb = reprojetar(RGB, bounds, low, "bilinear").astype(np.float32) / 10000
    valid_pan = float(np.mean(pan > 0))
    valid_rgb = float(np.mean(np.all(rgb > 0, axis=0)))
    veg_frac = float(np.mean(np.isin(mask, (3, 4))))
    print(f"[recorte] {bounds} | PAN válida={valid_pan:.1%} "
          f"RGB válido={valid_rgb:.1%} vegetação={veg_frac:.1%} "
          f"máscara={np.unique(mask, return_counts=True)}", flush=True)
    if valid_pan < 0.98 or valid_rgb < 0.98 or veg_frac < 0.2:
        raise ValueError("Recorte não atende cobertura ou vegetação mínima")

    device = ambiente.exigir_gpu()
    p = torch.as_tensor(pan / 255, device=device)
    u = torch.as_tensor(rgb, device=device)
    print(f"[fusão] GPU={torch.cuda.get_device_name(0)} | "
          f"PAN {high}x{high}, Landsat {low}x{low}, razão {SCALE}:1", flush=True)
    with torch.no_grad():
        fused, _ = resolver(p, u, alpha=1, epsilon=1e-4,
                            iteracoes=800, passo=0.25, escala=SCALE)
        base = F.interpolate(u[None], size=(high, high), mode="bilinear",
                             align_corners=False)[0]
        arr = fused.cpu().numpy()
        bilinear = base.cpu().numpy()
    rmse = np.sqrt(np.mean((arr.reshape(3, low, SCALE, low, SCALE)
                              .mean(axis=(2, 4)) - rgb)**2, axis=(1, 2)))
    OUT.mkdir(parents=True, exist_ok=True)
    fused_path = OUT / "rgb_tv_he_wv_0p5m.tif"
    salvar_tif(fused_path, arr, bounds, gdal.GDT_Float32)

    # Mesma correção visual nas duas imagens para que o PNG seja comparável.
    lo = np.percentile(rgb.reshape(3, -1).T, 2, axis=0)
    hi = np.percentile(rgb.reshape(3, -1).T, 98, axis=0)
    base8 = stretch_rgb(bilinear, lo, hi)
    fused8 = stretch_rgb(arr, lo, hi)
    pan8 = np.clip(pan, 0, 255).astype(np.uint8)
    from PIL import Image, ImageDraw
    preview = Image.new("RGB", (3 * high, high + 40), "white")
    for idx, (tile, title) in enumerate(((np.repeat(pan8[..., None], 3, axis=2), "WorldView PAN 0,5 m"),
                                          (base8, "Landsat RGB 30 m, bilinear"),
                                          (fused8, "TV conjunta PAN + RGB 0,5 m"))):
        preview.paste(Image.fromarray(tile), (idx * high, 40))
        ImageDraw.Draw(preview).text((idx * high + 10, 12), title, fill="black")
    preview.save(OUT / "comparacao_rgb.png")

    awlph, awlph_info = awlph_equacao16(pan, bilinear)
    awlph_rmse = np.sqrt(np.mean((awlph.reshape(3, low, SCALE, low, SCALE)
                                    .mean(axis=(2, 4)) - rgb)**2, axis=(1, 2)))
    salvar_tif(OUT / "rgb_awlph_wv_0p5m.tif", awlph, bounds, gdal.GDT_Float32)
    awlph8 = stretch_rgb(awlph, lo, hi)
    comparison = Image.new("RGB", (3 * high, high + 40), "white")
    for idx, (tile, title) in enumerate(((base8, "RGB bilinear 30 m"),
                                          (fused8, "He et al. TV conjunta"),
                                          (awlph8, "Vivone et al. AWLP-H"))):
        comparison.paste(Image.fromarray(tile), (idx * high, 40))
        ImageDraw.Draw(comparison).text((idx * high + 10, 12), title, fill="black")
    comparison.save(OUT / "comparacao_metodos.png")

    # Arquivo RGB de 0,6 m para um eventual ensaio CHMv2. O contraste é
    # calibrado pelos percentis do Landsat local, não pela distribuição Maxar.
    six = 1000
    six_rgb = np.stack([np.asarray(Image.fromarray(fused8[..., i]).resize(
        (six, six), resample=Image.Resampling.BILINEAR)) for i in range(3)])
    salvar_tif(OUT / "rgb_tv_experimental_0p6m.tif", six_rgb, bounds, gdal.GDT_Byte)
    six_awlph = np.stack([np.asarray(Image.fromarray(awlph8[..., i]).resize(
        (six, six), resample=Image.Resampling.BILINEAR)) for i in range(3)])
    salvar_tif(OUT / "rgb_awlph_experimental_0p6m.tif", six_awlph, bounds, gdal.GDT_Byte)
    meta = {"metodo": "He et al. 2012, equações (1)-(4); TV conjunta, PDHG",
            "adaptacoes": ["sensores Landsat 5 e WorldView 1 distintos", "razão espacial 60:1",
                          "reprojeção bilinear para UTM 22S", "R = média de bloco 60x60",
                          "PAN DN/255; Landsat reflectância DN/10000"],
            "limite": "RGB 0,5 m é estimativa guiada pela PAN, não medição espectral 0,5 m",
            "bounds_utm22s": bounds, "origens": {"pan": str(PAN), "rgb": str(RGB), "mask": str(MASK)},
            "cobertura_pan": valid_pan, "cobertura_rgb": valid_rgb,
            "fracao_vegetacao_mascara": veg_frac, "rmse_30m_rgb": rmse.tolist(),
            "awlph": {**awlph_info, "rmse_30m_rgb": awlph_rmse.tolist(),
                       "paper": "Vivone et al. 2019, Eq. 16; adaptação 60:1 sem MTF/SRF medidos"},
            "stretch_rgb_lo": lo.tolist(), "stretch_rgb_hi": hi.tolist(),
            "alpha": 1, "epsilon": 1e-4, "iteracoes": 800,
            "nota_chmv2": "Saídas de 0,6 m são apenas experimentais, não entradas validadas para CHMv2",
            "avaliacao_visual": "TV muito borrada; AWLP-H com cores falsas e valores fora da faixa física"}
    (OUT / "metadados.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"[pronto] {fused_path} | {OUT / 'comparacao_rgb.png'} | RMSE30m={rmse}", flush=True)


if __name__ == "__main__":
    main()
