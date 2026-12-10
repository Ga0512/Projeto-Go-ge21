#!/usr/bin/env python3
"""Piloto RGB Landsat 2007-08 -> PAN SPOT-5 -> PAN WorldView-1.

Reproduz, em um recorte de Colinas, o filtro guiado + High Pass Modulation
usado no piloto SPOT. A segunda etapa transfere detalhe da PAN WorldView.
Como as PANs e o RGB vêm de sensores/datas distintos, trata-se de um teste
visual; a saída não é RGB observado nativamente em 0,5 m.

Uso no WSL, a partir de Models/:
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/piloto_wv_rgb_via_spot.py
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

from fusao_guided_rgb_piloto import guided
from piloto_chmv2_wv_landsat import ROOT, PAN as WV_PAN, reprojetar, salvar_tif, stretch_rgb

RGB = ROOT / 'spot5/colinas_do_sul/original/landsat5_rgb_2007_2008_30m.tif'
SPOT_PAN = ROOT / 'spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif'
OUT = ROOT / 'wv1/colinas_do_sul/fusion/landsat_spot_wv_piloto'
BOUNDS = (826500, 8447700, 827100, 8448300)  # 600 m, grade de 30 m


def etapa(pan, low, scale, radius, device):
    p = torch.as_tensor(pan[None, None] / 255, device=device)
    u = torch.as_tensor(low[None], device=device)
    up = F.interpolate(u, size=p.shape[-2:], mode='bilinear', align_corners=False)
    guide = guided(p, up, radius, 0.001)
    smooth = F.interpolate(F.avg_pool2d(p, scale, scale), size=p.shape[-2:],
                           mode='bilinear', align_corners=False)
    ratio = (p / smooth.clamp_min(0.01)).clamp(0.45, 1.65)
    out = (guide * ratio).clamp(0, 1)
    out += F.interpolate(u - F.avg_pool2d(out, scale, scale),
                         size=p.shape[-2:], mode='nearest')
    out = out.clamp(0, 1)
    recon = F.avg_pool2d(out, scale, scale)[0]
    error = torch.sqrt(torch.mean((recon - u[0]) ** 2, dim=(1, 2)))
    return out[0].cpu().numpy(), error.cpu().numpy().tolist()


def detalhe_suave(pan, low, device):
    """Injeta apenas parte da textura WorldView acima da grade SPOT de 2,5 m."""
    p = torch.as_tensor(pan[None, None] / 255, device=device)
    u = torch.as_tensor(low[None], device=device)
    up = F.interpolate(u, size=p.shape[-2:], mode='bilinear', align_corners=False)
    smooth = F.interpolate(F.avg_pool2d(p, 5, 5), size=p.shape[-2:],
                           mode='bilinear', align_corners=False)
    ratio = (p / smooth.clamp_min(0.01)).clamp(0.45, 1.65)
    out = (up * (1 + .25 * (ratio - 1))).clamp(0, 1)
    out += F.interpolate(u - F.avg_pool2d(out, 5, 5),
                         size=p.shape[-2:], mode='nearest')
    out = out.clamp(0, 1)
    recon = F.avg_pool2d(out, 5, 5)[0]
    error = torch.sqrt(torch.mean((recon - u[0]) ** 2, dim=(1, 2)))
    return out[0].cpu().numpy(), error.cpu().numpy().tolist()


def main():
    low = reprojetar(RGB, BOUNDS, 20, 'bilinear').astype(np.float32) / 10000
    spot = reprojetar(SPOT_PAN, BOUNDS, 240, 'bilinear').astype(np.float32)
    world = reprojetar(WV_PAN, BOUNDS, 1200, 'bilinear').astype(np.float32)
    coverage = {'rgb': float(np.mean(np.all(low > 0, axis=0))),
                'spot': float(np.mean(spot > 0)), 'worldview': float(np.mean(world > 0))}
    print('[cobertura]', coverage, flush=True)
    if min(coverage.values()) < .98:
        raise ValueError('Recorte sem cobertura suficiente nos três rasters')
    device = ambiente.exigir_gpu()
    with torch.no_grad():
        spot_rgb, spot_err = etapa(spot, low, 12, 24, device)
        world_rgb, world_err = detalhe_suave(world, spot_rgb, device)
    OUT.mkdir(parents=True, exist_ok=True)
    salvar_tif(OUT / 'rgb_landsat_spot_2p5m.tif', spot_rgb, BOUNDS, gdal.GDT_Float32)
    salvar_tif(OUT / 'rgb_landsat_spot_worldview_0p5m.tif', world_rgb, BOUNDS,
               gdal.GDT_Float32)
    # Percentis medidos no mosaico Landsat da área WorldView, não só no patch.
    lo = np.array([0.0390, 0.0464, 0.0273])
    hi = np.array([0.1258, 0.1053, 0.0638])
    original = stretch_rgb(low, lo, hi)
    original = np.asarray(Image.fromarray(original).resize((1200, 1200), Image.Resampling.BILINEAR))
    spot8 = stretch_rgb(spot_rgb, lo, hi)
    spot8 = np.asarray(Image.fromarray(spot8).resize((1200, 1200), Image.Resampling.NEAREST))
    world8 = stretch_rgb(world_rgb, lo, hi)
    pan8 = np.repeat(np.clip(world, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    preview = Image.new('RGB', (2400, 2480), 'white')
    tiles = ((original, 'Landsat RGB 30 m, 2007-08'),
             (spot8, 'Landsat + SPOT PAN 2,5 m'),
             (pan8, 'WorldView PAN 0,5 m'),
             (world8, 'Landsat + SPOT + WorldView 0,5 m'))
    for i, (tile, title) in enumerate(tiles):
        x, y = (i % 2) * 1200, (i // 2) * 1240
        preview.paste(Image.fromarray(tile), (x, y + 40))
        ImageDraw.Draw(preview).text((x + 12, y + 12), title, fill='black')
    preview_path = OUT / 'comparacao_rgb.png'
    preview.save(preview_path)
    meta = {'bounds_utm22s': BOUNDS, 'coverage': coverage,
            'source_rgb': str(RGB), 'source_spot_pan': str(SPOT_PAN),
            'source_wv_pan': str(WV_PAN), 'spot_rmse_30m': spot_err,
            'world_rmse_2p5m': world_err,
            'method': 'SPOT: guided filter + HPM; WorldView: attenuated HPM (gain 0.25); block mean correction',
            'display_stretch_rgb': {'lo': lo.tolist(), 'hi': hi.tolist()},
            'warning': 'RGB 0.5m is inferred; not observed or scientifically validated'}
    (OUT / 'metadados.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n')
    print('[pronto]', preview_path, flush=True)


if __name__ == '__main__':
    main()
