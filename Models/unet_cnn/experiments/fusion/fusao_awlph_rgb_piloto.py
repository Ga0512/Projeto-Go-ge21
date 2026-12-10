#!/usr/bin/env python3
"""Piloto AWLP-H adaptado para RGB Landsat 30 m + PAN SPOT5 2,5 m.

Formula de MTF_GLP_AWLP_Haze.m (Vivone et al., 2019): regressao da
intensidade, correcao de haze por minimo de banda e injecao proporcional
do detalhe PAN. ADAPTACAO: ratio=12 nao e aceito pelo interp23tap original;
usamos bilinear. O LP original e fwind1/MTF; aqui aproximamos com Gauss
espacial cuja resposta em Nyquist de 30 m e 0,3. Corrigimos as medias 12x12
para o RGB original. Nao representa execucao exata do codigo dos autores.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_awlph_rgb_piloto.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --rgb .cache/rgb_nores_test.tif --hpm ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_hpm_piloto.tif \
    --x 4320 --y 8952 --lado 1152 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_awlph_adaptado_piloto.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
from pathlib import Path

import ambiente
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal

gdal.UseExceptions()


def gauss(a, sigma):
    r=math.ceil(4*sigma)
    x=torch.arange(-r,r+1,device=a.device,dtype=a.dtype)
    k=torch.exp(-x*x/(2*sigma*sigma));k/=k.sum()
    a=F.conv2d(F.pad(a,(r,r,0,0),mode="reflect"),k.view(1,1,1,-1))
    return F.conv2d(F.pad(a,(0,0,r,r),mode="reflect"),k.view(1,1,-1,1))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("pan","rgb","hpm","saida"):ap.add_argument("--"+n,required=True,type=Path)
    for n in ("x","y","lado"):ap.add_argument("--"+n,required=True,type=int)
    a=ap.parse_args()
    if any(v%12 for v in (a.x,a.y,a.lado)):ap.error("x, y e lado devem ser multiplos de 12")
    pan_ds,rgb_ds,hpm_ds=(gdal.Open(str(f)) for f in (a.pan,a.rgb,a.hpm))
    pg,rg,hg=(ds.GetGeoTransform() for ds in (pan_ds,rgb_ds,hpm_ds))
    tx,ty=pg[0]+a.x*pg[1],pg[3]+a.y*pg[5]
    ux,uy=round((tx-rg[0])/rg[1]),round((ty-rg[3])/rg[5])
    hx,hy=round((tx-hg[0])/hg[1]),round((ty-hg[3])/hg[5])
    n=a.lado//12
    pan=pan_ds.GetRasterBand(1).ReadAsArray(a.x,a.y,a.lado,a.lado).astype(np.float32)
    low=rgb_ds.ReadAsArray(ux,uy,n,n).astype(np.float32)/10000
    hpm=hpm_ds.ReadAsArray(hx,hy,a.lado,a.lado).astype(np.float32)
    device=ambiente.exigir_gpu()
    with torch.no_grad():
        p=torch.as_tensor(pan[None,None]/255,device=device)
        u=torch.as_tensor(low[None],device=device)
        up=F.interpolate(u,size=(a.lado,a.lado),mode="bilinear",align_corners=False)
        # Regressoes na grade observada; alpha e fixo para o recorte.
        plow30=F.avg_pool2d(p,12,12)
        weights=torch.linalg.lstsq(u[0].reshape(3,-1).T,plow30[0,0].reshape(-1,1)).solution[:,0]
        haze=u.amin(dim=(-2,-1),keepdim=True)
        intensity=((up-haze)*weights.view(1,3,1,1)).sum(dim=1,keepdim=True)
        sigma=12*math.sqrt(-2*math.log(0.3))/math.pi
        plow=gauss(p,sigma)
        p_match=(p-plow.mean())*(intensity.std()/plow.std().clamp_min(1e-6))+intensity.mean()
        detail=p_match-gauss(p_match,sigma)
        gain=(up-haze)/intensity.clamp_min(1e-4)
        out=(up+gain*detail).clamp(0,1)
        out+=F.interpolate(u-F.avg_pool2d(out,12,12),size=out.shape[-2:],mode="nearest")
        out=out.clamp(0,1)
        result=out[0].cpu().numpy()
        recon=F.avg_pool2d(out,12,12)[0].cpu().numpy()
    err=np.sqrt(np.mean((recon-low)**2,axis=(1,2))).tolist()
    a.saida.parent.mkdir(parents=True,exist_ok=True)
    ds=gdal.GetDriverByName("GTiff").Create(str(a.saida),a.lado,a.lado,3,gdal.GDT_Float32,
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
    for ax,arr,title in zip(axes,(hpm,result),("HPM","AWLP-H adaptado ao ratio 12")):
        ax.imshow(np.clip((np.moveaxis(arr,0,-1)-lo)/(hi-lo),0,1));ax.set_title(title);ax.axis("off")
    preview=a.saida.with_suffix(".png")
    fig.savefig(preview,dpi=160,facecolor="white");plt.close(fig)
    a.saida.with_suffix(".json").write_text(json.dumps({"metodo":"AWLP-H adaptado",
        "coeficientes_regressao":weights.tolist(),"sigma_gauss_px":sigma,
        "rmse_30m_por_banda":err,"preview":str(preview)},indent=2)+"\n")
    print(f"[pronto] {preview} | alpha={weights.tolist()} | RMSE30m={err}",flush=True)


if __name__=="__main__":main()
