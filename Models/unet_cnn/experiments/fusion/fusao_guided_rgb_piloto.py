#!/usr/bin/env python3
"""Piloto RGB Landsat + PAN por filtro guiado e modulacao PAN.

O filtro guiado usa uma relacao linear local entre PAN e cada canal de cor;
depois HPM insere textura fina e a media de cada bloco 12x12 volta ao RGB
Landsat medido. Esta e uma adaptacao experimental, nao replica um paper.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_guided_rgb_piloto.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --rgb .cache/rgb_nores_test.tif --hpm ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_hpm_piloto.tif \
    --x 4320 --y 8952 --lado 1152 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_guided_piloto.tif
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


def media(x, raio):
    return F.avg_pool2d(F.pad(x,(raio,raio,raio,raio),mode="reflect"),2*raio+1,1)


def guided(guide, color, raio, eps):
    mi, mp = media(guide,raio), media(color,raio)
    var = media(guide*guide,raio)-mi*mi
    cov = media(guide*color,raio)-mi*mp
    a=cov/(var+eps)
    b=mp-a*mi
    return media(a,raio)*guide+media(b,raio)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("pan","rgb","hpm","saida"):
        ap.add_argument("--"+name,type=Path,required=True)
    for name in ("x","y","lado"):
        ap.add_argument("--"+name,type=int,required=True)
    ap.add_argument("--raio",type=int,default=24)
    ap.add_argument("--eps",type=float,default=0.001)
    args=ap.parse_args()
    pan_ds,rgb_ds,hpm_ds=(gdal.Open(str(path)) for path in (args.pan,args.rgb,args.hpm))
    pg,rg,hg=(ds.GetGeoTransform() for ds in (pan_ds,rgb_ds,hpm_ds))
    tx,ty=pg[0]+args.x*pg[1],pg[3]+args.y*pg[5]
    ux,uy=round((tx-rg[0])/rg[1]),round((ty-rg[3])/rg[5])
    hx,hy=round((tx-hg[0])/hg[1]),round((ty-hg[3])/hg[5])
    n=args.lado//12
    pan=pan_ds.GetRasterBand(1).ReadAsArray(args.x,args.y,args.lado,args.lado).astype(np.float32)
    low=rgb_ds.ReadAsArray(ux,uy,n,n).astype(np.float32)/10000
    hpm=hpm_ds.ReadAsArray(hx,hy,args.lado,args.lado).astype(np.float32)
    device=ambiente.exigir_gpu()
    with torch.no_grad():
        p=torch.as_tensor(pan[None,None]/255,device=device)
        u=torch.as_tensor(low[None],device=device)
        up=F.interpolate(u,size=(args.lado,args.lado),mode="bilinear",align_corners=False)
        gh=guided(p,up,args.raio,args.eps)
        pbase=F.interpolate(F.avg_pool2d(p,12,12),size=p.shape[-2:],mode="bilinear",align_corners=False)
        ratio=(p/pbase.clamp_min(0.01)).clamp(0.45,1.65)
        out=(gh*ratio).clamp(0,1)
        out+=F.interpolate(u-F.avg_pool2d(out,12,12),size=out.shape[-2:],mode="nearest")
        out=out.clamp(0,1)
        result=out[0].cpu().numpy()
        recon=F.avg_pool2d(out,12,12)[0].cpu().numpy()
    err=np.sqrt(np.mean((recon-low)**2,axis=(1,2))).tolist()
    args.saida.parent.mkdir(parents=True,exist_ok=True)
    ds=gdal.GetDriverByName("GTiff").Create(str(args.saida),args.lado,args.lado,3,gdal.GDT_Float32,
                                              ["TILED=YES","COMPRESS=DEFLATE","PREDICTOR=3"])
    ds.SetGeoTransform((tx,pg[1],0,ty,0,pg[5]));ds.SetProjection(pan_ds.GetProjection())
    for i in range(3):ds.GetRasterBand(i+1).WriteArray(result[i])
    ds.FlushCache();ds=None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    both=np.moveaxis(np.concatenate((hpm,result),axis=2),0,-1)
    lo=np.percentile(both,2,axis=(0,1));hi=np.percentile(both,98,axis=(0,1))
    fig,axes=plt.subplots(1,2,figsize=(12,6),constrained_layout=True)
    for ax,arr,title in zip(axes,(hpm,result),("HPM","Filtro guiado + HPM")):
        ax.imshow(np.clip((np.moveaxis(arr,0,-1)-lo)/(hi-lo),0,1));ax.set_title(title);ax.axis("off")
    preview=args.saida.with_suffix(".png")
    fig.savefig(preview,dpi=160,facecolor="white");plt.close(fig)
    args.saida.with_suffix(".json").write_text(json.dumps({"raio":args.raio,"eps":args.eps,
        "rmse_30m_por_banda":err,"preview":str(preview)},indent=2)+"\n")
    print(f"[pronto] {preview} | RMSE 30 m {err}",flush=True)


if __name__=="__main__":
    main()
