#!/usr/bin/env python3
"""Fusiona RGB Landsat com PAN SPOT5 pela TV conjunta de He et al. (2012).

Implementa as equacoes (1)-(4) e o problema com restricao (2):
  min_v sum_pixels sqrt(alpha² |grad PAN|² + sum_b |grad v_b|²)
  sujeito a (1/M) |R v_b - RGB_b|² <= epsilon, para cada banda b.
R e convolucao passa-baixas seguida de subamostragem. Como o artigo nao fixa
o filtro h, aqui h e media de um bloco 12x12; R^T e a repeticao /144.
O otimizador e primal-dual de Chambolle-Pock, como no artigo, nao Adam.
Resultados de sensores SPOT5/Landsat nao reproduzem o experimento IKONOS do
artigo: apenas a formulacao publicada e aplicada aos dados deste projeto.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_tv_he_rgb.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --rgb ../Data/dados/spot5/colinas_do_sul/original/landsat5_rgb_2007_2008_30m.tif \
    --x 4320 --y 8952 --lado 1152 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/landsat5_rgb_tv_he_piloto.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import time

import ambiente
import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal

gdal.UseExceptions()


def grad_back(x):
    """Diferencas para tras, zero na borda de Neumann (eq. 4)."""
    g = torch.zeros((*x.shape[:1], 2, *x.shape[1:]), device=x.device, dtype=x.dtype)
    g[:, 0, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
    g[:, 1, :, 1:] = x[:, :, 1:] - x[:, :, :-1]
    return g


def grad_adj(q):
    """Adjunto exato de grad_back."""
    gy, gx = q[:, 0], q[:, 1]
    out = gy.clone()
    out[:, 0, :] = 0
    out[:, :-1, :] -= gy[:, 1:, :]
    horizontal = gx.clone()
    horizontal[:, :, 0] = 0
    out += horizontal
    out[:, :, :-1] -= gx[:, :, 1:]
    return out


def reduzir(v, escala):
    return F.avg_pool2d(v.unsqueeze(0), escala, stride=escala)[0]


def reduzir_adj(r, escala):
    return r.repeat_interleave(escala, -2).repeat_interleave(escala, -1) / escala**2


def resolver(p, u, alpha, epsilon, iteracoes, passo):
    """PDHG do problema restrito do artigo, com PAN como termo afim da TV."""
    escala = 12
    assert p.shape[-2:] == (u.shape[-2]*escala, u.shape[-1]*escala)
    tau = sigma = passo
    if tau*sigma*9 >= 1:
        raise ValueError("passo viola a condicao conservadora tau*sigma*9 < 1")
    v = F.interpolate(u.unsqueeze(0), size=p.shape[-2:], mode="bilinear",
                      align_corners=False)[0]
    vbar = v.clone()
    q = torch.zeros((4, 2, *p.shape[-2:]), dtype=v.dtype, device=v.device)
    r = torch.zeros_like(u)
    gpan = alpha*grad_back(p.unsqueeze(0))[0]
    # A restricao do artigo e por banda: ||R v_b-u_b||_2 <= sqrt(M*epsilon).
    raio = (u.shape[-2]*u.shape[-1]*epsilon)**0.5
    t0 = time.monotonic()
    for it in range(1, iteracoes+1):
        q[:3] += sigma*grad_back(vbar)
        q[3] += sigma*gpan
        norma = torch.sqrt(torch.sum(q*q, dim=(0,1), keepdim=True))
        q /= norma.clamp(min=1)

        z = r + sigma*reduzir(vbar, escala) - sigma*u
        nr = torch.linalg.vector_norm(z.reshape(3,-1), dim=1).clamp_min(1e-12)
        fator = (1 - sigma*raio/nr).clamp_min(0)
        r = z*fator[:,None,None]

        novo = v - tau*(grad_adj(q[:3]) + reduzir_adj(r, escala))
        vbar = 2*novo-v
        v = novo
        if it % 100 == 0 or it == iteracoes:
            residuo = reduzir(v, escala)-u
            rms = torch.sqrt(torch.mean(residuo**2, dim=(-2,-1)))
            print(f"[PDHG] {it}/{iteracoes} "
                  f"rms30m={[round(x,6) for x in rms.tolist()]} "
                  f"tempo={time.monotonic()-t0:.0f}s", flush=True)
    return v, rms


def criar_previa(saida, pan, original, fused):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rgb(a):
        a = np.moveaxis(a, 0, -1)
        valid = np.isfinite(a).all(axis=2)
        if not valid.any():
            return np.zeros((*a.shape[:2],3), np.float32)
        lo = np.percentile(a[valid], 2, axis=0)
        hi = np.percentile(a[valid], 98, axis=0)
        return np.clip((a-lo)/np.maximum(hi-lo, 1e-6), 0, 1)

    fig, axes = plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    axes[0].imshow(rgb(original)); axes[0].set_title("Landsat RGB bilinear, 30 m")
    axes[1].imshow(rgb(fused)); axes[1].set_title("TV conjunta PAN + RGB, 2,5 m")
    axes[2].imshow(pan,cmap="gray",vmin=60,vmax=156)
    axes[2].set_title("PAN SPOT5, 2,5 m")
    for ax in axes: ax.axis("off")
    fig.savefig(saida,dpi=160,facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan",required=True,type=Path)
    ap.add_argument("--rgb",required=True,type=Path)
    ap.add_argument("--x",type=int,required=True)
    ap.add_argument("--y",type=int,required=True)
    ap.add_argument("--lado",type=int,default=1152)
    ap.add_argument("--saida",required=True,type=Path)
    ap.add_argument("--alpha",type=float,default=1.0)
    ap.add_argument("--epsilon",type=float,default=1e-4)
    ap.add_argument("--iteracoes",type=int,default=2000)
    ap.add_argument("--passo",type=float,default=0.25)
    a=ap.parse_args()
    if a.x<0 or a.y<0 or a.lado<=0 or any(v%12 for v in (a.x,a.y,a.lado)):
        ap.error("x, y e lado devem ser nao negativos e multiplos de 12")
    if a.alpha<=0 or a.epsilon<0 or a.iteracoes<1:
        ap.error("alpha>0, epsilon>=0 e iteracoes>=1")
    pan_ds=gdal.Open(str(a.pan)); rgb_ds=gdal.Open(str(a.rgb))
    if pan_ds is None or rgb_ds is None or rgb_ds.RasterCount!=3:
        ap.error("PAN ou RGB de tres bandas ausente")
    if a.x+a.lado>pan_ds.RasterXSize or a.y+a.lado>pan_ds.RasterYSize:
        ap.error("janela fora da PAN")
    pg, rg=pan_ds.GetGeoTransform(),rgb_ds.GetGeoTransform()
    if (max(abs(rg[1]-12*pg[1]),abs(rg[5]-12*pg[5]))>1e-5 or
            rgb_ds.GetProjection()!=pan_ds.GetProjection()):
        ap.error("RGB de 30 m deve estar alinhado a grade PAN")
    target_x, target_y = pg[0]+a.x*pg[1], pg[3]+a.y*pg[5]
    ux = round((target_x-rg[0])/rg[1])
    uy = round((target_y-rg[3])/rg[5])
    ul = a.lado//12
    if (max(abs(target_x-(rg[0]+ux*rg[1])),
            abs(target_y-(rg[3]+uy*rg[5])))>1e-5 or
            ux<0 or uy<0 or ux+ul>rgb_ds.RasterXSize or uy+ul>rgb_ds.RasterYSize):
        ap.error("recorte RGB nao cobre o mesmo local da PAN")
    pan=pan_ds.GetRasterBand(1).ReadAsArray(a.x,a.y,a.lado,a.lado).astype(np.float32)
    low=rgb_ds.ReadAsArray(ux,uy,ul,ul).astype(np.float32)/10000
    if not np.all(pan>0) or not np.all(low>0):
        ap.error("piloto deve ser totalmente coberto por PAN e RGB; escolha outro recorte")
    device=ambiente.exigir_gpu()
    p=torch.as_tensor(np.clip((pan-60)/96,0,1),device=device)
    u=torch.as_tensor(low,device=device)
    print(f"[entradas] {a.lado}x{a.lado} PAN, {ul}x{ul} RGB, GPU {device}",flush=True)
    with torch.no_grad():
        fused,rms=resolver(p,u,a.alpha,a.epsilon,a.iteracoes,a.passo)
        out=fused.detach().cpu().numpy()
        bilinear=F.interpolate(u[None],size=(a.lado,a.lado),mode="bilinear",
                               align_corners=False)[0].cpu().numpy()
    a.saida.parent.mkdir(parents=True,exist_ok=True)
    temp=a.saida.with_suffix(".tmp.tif")
    temp.unlink(missing_ok=True)
    ds=gdal.GetDriverByName("GTiff").Create(str(temp),a.lado,a.lado,3,
       gdal.GDT_Float32,["TILED=YES","COMPRESS=DEFLATE","PREDICTOR=3"])
    ds.SetProjection(pan_ds.GetProjection())
    ds.SetGeoTransform((pg[0]+a.x*pg[1],pg[1],0,pg[3]+a.y*pg[5],0,pg[5]))
    for i,name in enumerate(("Red","Green","Blue"),1):
        ds.GetRasterBand(i).WriteArray(out[i-1])
        ds.GetRasterBand(i).SetDescription(name+"_TV_He_2012")
    ds.FlushCache();ds=None
    temp.replace(a.saida)
    previa=a.saida.with_suffix(".png")
    criar_previa(previa,pan,bilinear,out)
    meta={"paper":"He et al. 2012, Pansharpening Using Total Variation Regularization",
          "doi":"10.1109/IGARSS.2012.6351611","equacoes":"(1)-(4), problema restrito (2)",
          "otimizador":"Chambolle-Pock primal-dual", "R":"media de 12x12 + subamostragem; h nao especificado no artigo",
          "alpha":a.alpha,"epsilon":a.epsilon,"iteracoes":a.iteracoes,"passo":a.passo,
          "PAN_escala":"clip((DN-60)/96,0,1)","RGB_escala":"refletancia = DN/10000",
          "x":a.x,"y":a.y,"lado":a.lado,
          "rms_reducao_30m":rms.tolist(),"pan":str(a.pan),"rgb":str(a.rgb),
          "preview":str(previa)}
    a.saida.with_suffix(".json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"[pronto] {a.saida} | {previa}",flush=True)


if __name__=="__main__":
    main()
