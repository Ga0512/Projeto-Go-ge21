#!/usr/bin/env python3
"""Compara fusao RGB+PAN por High Pass Modulation com a TV ja gerada.

HPM: RGB_f = RGB_30m_interpolado * PAN / PAN_passa_baixas.
O passa-baixas e uma media 12x12, interpolada para a grade PAN. A razao e
limitada para evitar artefatos extremos de sensores e datas diferentes.
Cada bloco 12x12 e corrigido para manter a media RGB original em 30 m.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_hpm_rgb_piloto.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --rgb .cache/rgb_nores_test.tif --x 4320 --y 8952 --lado 1152 \
    --tv ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_tv_he_piloto.tif \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_hpm_piloto.tif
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


def rgb_vis(a, lo, hi):
    return np.clip((np.moveaxis(a, 0, -1) - lo) / np.maximum(hi - lo, 1e-6), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", type=Path, required=True)
    ap.add_argument("--rgb", type=Path, required=True)
    ap.add_argument("--tv", type=Path, required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--razao-min", type=float, default=0.45)
    ap.add_argument("--razao-max", type=float, default=1.65)
    a = ap.parse_args()
    if any(n % 12 for n in (a.x, a.y, a.lado)) or not 0 < a.razao_min < 1 < a.razao_max:
        ap.error("x, y e lado devem ser multiplos de 12; limites devem conter 1")
    pan_ds, rgb_ds, tv_ds = (gdal.Open(str(p)) for p in (a.pan, a.rgb, a.tv))
    if any(ds is None for ds in (pan_ds, rgb_ds, tv_ds)) or rgb_ds.RasterCount != 3:
        ap.error("PAN, RGB e TV precisam existir; RGB deve ter 3 bandas")
    pg, rg, tg = (ds.GetGeoTransform() for ds in (pan_ds, rgb_ds, tv_ds))
    tx, ty = pg[0] + a.x * pg[1], pg[3] + a.y * pg[5]
    ux, uy = round((tx-rg[0])/rg[1]), round((ty-rg[3])/rg[5])
    vx, vy = round((tx-tg[0])/tg[1]), round((ty-tg[3])/tg[5])
    n = a.lado//12
    if (ux < 0 or uy < 0 or vx < 0 or vy < 0 or
            ux+n > rgb_ds.RasterXSize or uy+n > rgb_ds.RasterYSize or
            vx+a.lado > tv_ds.RasterXSize or vy+a.lado > tv_ds.RasterYSize):
        ap.error("RGB ou TV nao cobrem a mesma janela da PAN")
    if max(abs(tx-(rg[0]+ux*rg[1])), abs(ty-(rg[3]+uy*rg[5])),
           abs(tx-(tg[0]+vx*tg[1])), abs(ty-(tg[3]+vy*tg[5]))) > 1e-4:
        ap.error("grades PAN, RGB e TV nao alinhadas")
    pan = pan_ds.GetRasterBand(1).ReadAsArray(a.x,a.y,a.lado,a.lado).astype(np.float32)
    low = rgb_ds.ReadAsArray(ux,uy,n,n).astype(np.float32)/10000
    tv = tv_ds.ReadAsArray(vx,vy,a.lado,a.lado).astype(np.float32)
    if np.any(pan <= 0) or np.any(low <= 0):
        ap.error("janela com NoData")
    device = ambiente.exigir_gpu()
    with torch.no_grad():
        p = torch.as_tensor(pan, device=device)[None,None]/255
        u = torch.as_tensor(low, device=device)[None]
        up = F.interpolate(u, size=(a.lado,a.lado), mode="bilinear", align_corners=False)
        p30 = F.avg_pool2d(p,12,12)
        pbase = F.interpolate(p30, size=(a.lado,a.lado), mode="bilinear", align_corners=False)
        ratio = (p / pbase.clamp_min(0.01)).clamp(a.razao_min, a.razao_max)
        fused = up * ratio
        # Exige fidelidade na grade Landsat sem apagar a textura fina.
        fused += F.interpolate(u-F.avg_pool2d(fused,12,12),
                               size=(a.lado,a.lado),mode="nearest")
        fused = fused.clamp(0,1)
        out = fused[0].cpu().numpy()
        base = up[0].cpu().numpy()
        recon = F.avg_pool2d(fused,12,12)[0].cpu().numpy()
    rmse = np.sqrt(np.mean((recon-low)**2,axis=(1,2))).tolist()
    def edge(a):
        return (np.abs(np.diff(a,axis=-1)).mean()+np.abs(np.diff(a,axis=-2)).mean())/2
    edge_scores = {"PAN":float(edge(pan/255)), "RGB_bilinear":float(edge(base.mean(axis=0))),
                   "TV":float(edge(tv.mean(axis=0))), "HPM":float(edge(out.mean(axis=0)))}
    a.saida.parent.mkdir(parents=True, exist_ok=True)
    drv = gdal.GetDriverByName("GTiff")
    temp = a.saida.with_suffix(".tmp.tif")
    ds = drv.Create(str(temp),a.lado,a.lado,3,gdal.GDT_Float32,
                    ["TILED=YES","COMPRESS=DEFLATE","PREDICTOR=3"])
    ds.SetProjection(pan_ds.GetProjection())
    ds.SetGeoTransform((tx,pg[1],0,ty,0,pg[5]))
    for i,name in enumerate(("Red","Green","Blue"),1):
        ds.GetRasterBand(i).WriteArray(out[i-1]); ds.GetRasterBand(i).SetDescription(name+"_HPM")
    ds.FlushCache(); ds=None; temp.replace(a.saida)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stacked = np.moveaxis(np.concatenate((base,tv,out),axis=2),0,-1)
    lo = np.percentile(stacked,2,axis=(0,1))
    hi = np.percentile(stacked,98,axis=(0,1))
    fig,axes=plt.subplots(1,3,figsize=(18,6),constrained_layout=True)
    for ax,arr,title in zip(axes,(base,tv,out),("RGB bilinear","TV de He et al.","HPM + conservacao 30 m")):
        ax.imshow(rgb_vis(arr,lo,hi));ax.set_title(title);ax.axis("off")
    preview=a.saida.with_suffix(".png")
    fig.savefig(preview,dpi=160,facecolor="white");plt.close(fig)
    meta={"metodo":"High Pass Modulation", "razao_limites":[a.razao_min,a.razao_max],
          "rmse_30m_por_banda":rmse,"edge_medio":edge_scores,
          "rgb":str(a.rgb),"pan":str(a.pan),"tv":str(a.tv),"preview":str(preview)}
    a.saida.with_suffix(".json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()
