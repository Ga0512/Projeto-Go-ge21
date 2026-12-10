#!/usr/bin/env python3
"""Recorte RGB CBERS-2B/CCD 2007 (20 m) + PAN WV1 (0,5 m), Colinas.

O RGB é medido em 2007 (bandas vermelha, verde e azul). A fusão abaixo usa
High Pass Modulation: cada banda RGB interpolada recebe a razão entre a PAN
e sua versão passa-baixas. É um teste visual de pansharpening entre sensores,
não uma medição RGB nativa de 0,5 m nem uma reprodução de paper com MTF medido.

Uso no WSL, a partir de Models/:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/piloto_chmv2_wv_cbers.py

Saída: ../Data/dados/wv1/colinas_do_sul/fusion/chmv2_cbers20071012_piloto/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import ambiente
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal
from PIL import Image, ImageDraw

from piloto_chmv2_wv_landsat import ROOT, PAN, grade_centrada, reprojetar, salvar_tif, stretch_rgb

DATE = sys.argv[1] if len(sys.argv) > 1 else "20071012"
SOURCE = ROOT / "cbers2b/colinas_do_sul" / DATE
OUT = ROOT / "wv1/colinas_do_sul/fusion" / f"chmv2_cbers{DATE}_piloto"
LADO_M = 600
HIGH = 1200
LOW = 30
SCALE = 40


def main():
    bounds = grade_centrada()
    # Estimativa piloto por correlação local no recorte de 600 m: a passagem de
    # novembro alinha melhor se amostrada 60 m a oeste e 120 m ao sul.
    rgb_bounds = (bounds[0] - 60, bounds[1] - 120,
                  bounds[2] - 60, bounds[3] - 120) if DATE == "20071107" else bounds
    rgb = np.stack([reprojetar(SOURCE / f"{name}.tif", rgb_bounds, LOW, "bilinear")
                    for name in ("red", "green", "blue")]).astype(np.float32) / 255
    pan = reprojetar(PAN, bounds, HIGH, "bilinear").astype(np.float32) / 255
    coverage = float(np.mean(np.all(rgb > 0, axis=0)))
    print(f"[recorte] {bounds}, RGB válido={coverage:.1%}, "
          f"mín/max por banda={[(float(b.min()), float(b.max())) for b in rgb]}", flush=True)
    if coverage < 0.98 or np.mean(pan > 0) < 0.98:
        raise ValueError("Cena CBERS ou PAN sem cobertura suficiente no recorte")

    device = ambiente.exigir_gpu()
    with torch.no_grad():
        u = torch.as_tensor(rgb, device=device)[None]
        p = torch.as_tensor(pan, device=device)[None, None]
        up = F.interpolate(u, size=(HIGH, HIGH), mode="bilinear", align_corners=False)
        p20 = F.avg_pool2d(p, SCALE, SCALE)
        pbase = F.interpolate(p20, size=(HIGH, HIGH), mode="bilinear", align_corners=False)
        ratio = (p / pbase.clamp_min(0.02)).clamp(0.6, 1.5)
        result = up * (1 + 0.12 * (ratio - 1))
        # Ajusta a média de cada célula de 20 m de volta ao RGB observado.
        result += F.interpolate(u - F.avg_pool2d(result, SCALE, SCALE),
                                size=(HIGH, HIGH), mode="nearest")
        result = result.clamp(0, 1)
        fused = result[0].cpu().numpy()
        base = up[0].cpu().numpy()
        recon = F.avg_pool2d(result, SCALE, SCALE)[0].cpu().numpy()
        ratio_stats = (float(ratio.min()), float(ratio.max()),
                       float((ratio == 0.6).float().mean()),
                       float((ratio == 1.5).float().mean()))

    OUT.mkdir(parents=True, exist_ok=True)
    salvar_tif(OUT / "rgb_cbers2007_pan_wv_0p5m.tif", fused, bounds, gdal.GDT_Float32)
    lo = np.percentile(rgb.reshape(3, -1).T, 0.5, axis=0)
    hi = np.percentile(rgb.reshape(3, -1).T, 99.5, axis=0)
    native = stretch_rgb(rgb, lo, hi)
    original = stretch_rgb(base, lo, hi)
    fused8 = stretch_rgb(fused, lo, hi)
    Image.fromarray(native).resize((600, 600), Image.Resampling.NEAREST).save(OUT / "rgb_cbers2007_original_20m.png")
    pan8 = np.repeat((pan * 255).astype(np.uint8)[..., None], 3, axis=2)
    comparison = Image.new("RGB", (3600, 1240), "white")
    for i, (tile, title) in enumerate(((pan8, "WorldView PAN 0,5 m"),
                                       (original, "CBERS-2B RGB original 20 m, ampliado"),
                                       (fused8, "CBERS RGB + PAN, teste 0,5 m"))):
        comparison.paste(Image.fromarray(tile), (i * 1200, 40))
        ImageDraw.Draw(comparison).text((i * 1200 + 10, 12), title, fill="black")
    comparison.save(OUT / "pan_rgb_original_fusao.png")
    info = {"scene": f"CBERS_2B_CCD_{DATE}_158_116_L2",
            "date": f"{DATE[:4]}-{DATE[4:6]}-{DATE[6:]}", "source": str(SOURCE),
            "pan": str(PAN), "bounds_utm22s": bounds, "rgb_sample_bounds_utm22s": rgb_bounds,
            "rgb_coverage": coverage,
            "method": "High Pass Modulation, 0.12 detail gain, bounded ratio 0.6–1.5, block mean correction",
            "registration": "Novembro: ajuste local estimado por correlação; não validado por pontos de controle",
            "ratio_min_max_clipfractions": ratio_stats,
            "rmse_reduced_20m": np.sqrt(np.mean((recon - rgb)**2, axis=(1, 2))).tolist(),
            "warning": "RGB 0,5 m pansharpened cross-sensor; fine-scale color is inferred, not observed"}
    (OUT / "metadados.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    print(f"[pronto] {OUT / 'pan_rgb_original_fusao.png'} "
          f"RMSE20m={info['rmse_reduced_20m']}", flush=True)


if __name__ == "__main__":
    main()
