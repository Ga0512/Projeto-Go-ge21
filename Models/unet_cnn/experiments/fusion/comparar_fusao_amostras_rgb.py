#!/usr/bin/env python3
"""Mostra fusoes RGB e amostragem manual no mesmo recorte SPOT5.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/experiments/fusion/comparar_fusao_amostras_rgb.py \
    --x 4320 --y 8952 --lado 1152
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente
import numpy as np
from osgeo import gdal

gdal.UseExceptions()
ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/"Data/dados/spot5/colinas_do_sul"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x",type=int,default=4320)
    ap.add_argument("--y",type=int,default=8952)
    ap.add_argument("--lado",type=int,default=1152)
    ap.add_argument("--saida",type=Path,default=BASE/"fusion/comparacao_rgb_amostragem_manual.png")
    a=ap.parse_args()
    files={"HPM":BASE/"fusion/landsat5_rgb_hpm_piloto.tif",
           "AWLP-H adaptado":BASE/"fusion/landsat5_rgb_awlph_adaptado_piloto.tif"}
    mask_ds=gdal.Open(str(BASE/"mascara_amostra_v1.tif"))
    mask=mask_ds.GetRasterBand(1).ReadAsArray(a.x,a.y,a.lado,a.lado)
    codes,counts=np.unique(mask,return_counts=True)
    print("[mascara]",dict(zip(codes.tolist(),counts.tolist())),flush=True)
    arrays={}
    for name,file in files.items():
        ds=gdal.Open(str(file))
        gt=ds.GetGeoTransform()
        ref_gt=mask_ds.GetGeoTransform()
        tx,ty=ref_gt[0]+a.x*ref_gt[1],ref_gt[3]+a.y*ref_gt[5]
        ox=round((tx-gt[0])/gt[1]);oy=round((ty-gt[3])/gt[5])
        if min(ox,oy)<0 or ox+a.lado>ds.RasterXSize or oy+a.lado>ds.RasterYSize:
            ap.error(f"{name} nao cobre o recorte")
        arrays[name]=ds.ReadAsArray(ox,oy,a.lado,a.lado)
    # Mesma escala de cor para comparar as imagens, sem ajustes por metodo.
    joined=np.moveaxis(np.concatenate(list(arrays.values()),axis=2),0,-1)
    lo=np.percentile(joined,2,axis=(0,1));hi=np.percentile(joined,98,axis=(0,1))
    def rgb(arr):return np.clip((np.moveaxis(arr,0,-1)-lo)/(hi-lo),0,1)
    color=np.zeros((*mask.shape,4),dtype=np.float32)
    for code,rgba in {3:(0.12,0.55,0.29,.75),4:(0.12,0.55,0.29,.75),
                      15:(.93,.85,.40,.75),19:(.93,.85,.40,.75),
                      39:(.93,.85,.40,.75),41:(.93,.85,.40,.75),62:(.93,.85,.40,.75),
                      33:(.14,.20,.90,.75)}.items():
        color[mask==code]=rgba
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(24,6),constrained_layout=True)
    for ax,(name,arr) in zip(axes[:2],arrays.items()):
        ax.imshow(rgb(arr));ax.set_title(name);ax.axis("off")
    axes[2].imshow(rgb(arrays["HPM"]))
    axes[2].imshow(color)
    axes[2].set_title("Amostragem manual sobre HPM")
    axes[2].axis("off")
    mask_rgb=np.ones((*mask.shape,3),dtype=np.float32)
    labeled=color[...,3]>0
    mask_rgb[labeled]=color[labeled,:3]
    axes[3].imshow(mask_rgb)
    axes[3].set_title("Amostragem manual isolada")
    axes[3].axis("off")
    from matplotlib.patches import Patch
    axes[3].legend(handles=[Patch(color="#1f8d49",label="Vegetacao"),
                            Patch(color="#edde8e",label="Nao vegetacao"),
                            Patch(color="#2532e4",label="Agua"),
                            Patch(color="white",label="Sem rotulo")],
                   loc="lower right",framealpha=.9,fontsize=9)
    a.saida.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.saida,dpi=160,facecolor="white");plt.close(fig)
    a.saida.with_suffix(".json").write_text(json.dumps({"x":a.x,"y":a.y,"lado":a.lado,
        "codigos_contagens":dict(zip(map(str,codes.tolist()),counts.tolist())),
        "fontes":{k:str(v) for k,v in files.items()},"mascara":str(BASE/"mascara_amostra_v1.tif")},indent=2)+"\n")
    print(f"[pronto] {a.saida}",flush=True)


if __name__=="__main__":main()
