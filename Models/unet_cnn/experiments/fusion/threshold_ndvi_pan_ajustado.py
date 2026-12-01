#!/usr/bin/env python3
"""Reajusta limiares usando NDVI mediano fusionado e brilho PAN.

Uma arvore rasa produz regras explicitas de threshold. Seleciona profundidade
e peso da classe rara por validacao cruzada espacial nos blocos de treino;
compara com a regra NDVI apenas nos mesmos blocos de teste, nunca usados no
ajuste. E um teste local, nao avaliacao da cena inteira.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/threshold_ndvi_pan_ajustado.py \
    --ndvi ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_pan_variational_2p5m.tif \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --mascara ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif \
    --baseline ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_fusion_threshold_3classes.tif \
    --x 4096 --y 9216 --lado 1024 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/ndvi_median_fusion_pan_threshold_suavizado_3classes.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import ambiente  # noqa: F401; caches antes de matplotlib/sklearn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from osgeo import gdal
from scipy.ndimage import uniform_filter
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from threshold_ndvi_mediana_fusionada import metricas, sobrepor, NOMES, CODIGOS, CORES
from visualizar_fusao_ndvi_rgb_views import rgb_de_banda


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ndvi", required=True)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--mascara", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--saida", required=True)
    args = ap.parse_args()
    gdal.UseExceptions()
    a, p, m, b = (gdal.Open(z) for z in
                  (args.ndvi, args.pan, args.mascara, args.baseline))
    if any(z is None for z in (a, p, m, b)):
        raise ValueError("alguma entrada ausente")
    grade = (a.RasterXSize, a.RasterYSize, a.GetGeoTransform())
    for ds in (p, m):
        if (ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) != grade:
            raise ValueError("NDVI, PAN e mascara nao alinhados")
    x, y, lado = args.x, args.y, args.lado
    if b.RasterXSize != lado or b.RasterYSize != lado:
        raise ValueError("baseline nao corresponde ao recorte")
    z = a.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    pan = p.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    manual = m.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    anterior = b.GetRasterBand(1).ReadAsArray()
    valido = np.isfinite(z) & (z != -9999)
    rotulado = valido & np.isin(manual, CODIGOS)
    gy, gx = np.indices((lado, lado))
    grupos = (gy//256)*4 + gx//256
    split_treino = ((gx//256 + gy//256) % 2) == 0
    treino, teste = rotulado & split_treino, rotulado & ~split_treino
    yt, gt = manual[treino], grupos[treino]
    if len(np.unique(gt)) < 4:
        raise ValueError("poucos blocos espaciais para validacao cruzada")
    folds = list(GroupKFold(n_splits=4).split(np.empty((yt.size, 1)), yt, gt))
    melhor = (-1., None)
    for janela in (5, 11, 21):
        pan_suave = uniform_filter(pan.astype(np.float32), size=janela,
                                   mode="reflect")
        dados = np.stack((z, pan_suave), axis=-1).astype(np.float32)
        xt = dados[treino]
        for depth in (3, 4, 5):
            for peso_nao in (1, 2, 4):
                previsao_cv = np.zeros_like(yt)
                pesos = {3: 1., 15: float(peso_nao), 33: 1.}
                for ix_t, ix_v in folds:
                    arvore = DecisionTreeClassifier(
                        max_depth=depth, min_samples_leaf=2000,
                        class_weight=pesos, random_state=42)
                    arvore.fit(xt[ix_t], yt[ix_t])
                    previsao_cv[ix_v] = arvore.predict(xt[ix_v])
                score = metricas(yt, previsao_cv)["miou"]
                print(f"[cv] janela={janela} profundidade={depth} "
                      f"peso_nao={peso_nao} mIoU={score:.4f}", flush=True)
                if score > melhor[0]:
                    melhor = (score, (janela, depth, peso_nao))
    janela, depth, peso_nao = melhor[1]
    pan_suave = uniform_filter(pan.astype(np.float32), size=janela,
                               mode="reflect")
    dados = np.stack((z, pan_suave), axis=-1).astype(np.float32)
    xt = dados[treino]
    arvore = DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=2000,
        class_weight={3:1.,15:float(peso_nao),33:1.}, random_state=42)
    arvore.fit(xt, yt)
    pred = np.zeros((lado,lado), dtype=np.uint8)
    pred[valido] = arvore.predict(dados[valido])
    base = metricas(manual[teste], anterior[teste])
    novo = metricas(manual[teste], pred[teste])
    regras = export_text(arvore, feature_names=["NDVI_mediana_fusionado", "PAN_media"])
    rel = {"fonte_ndvi": str(Path(args.ndvi).resolve()),
           "fonte_pan": str(Path(args.pan).resolve()),
           "x_y_lado": [x,y,lado], "parametros": {"janela_pan":janela,
            "profundidade":depth,
            "peso_nao_vegetacao": peso_nao, "min_samples_leaf":2000},
           "miou_cv_treino": melhor[0], "teste_baseline_ndvi_apenas":base,
           "teste_ndvi_pan_ajustado":novo, "regras":regras}
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if saida.exists():
        raise FileExistsError(saida)
    geot = a.GetGeoTransform()
    out = gdal.GetDriverByName("GTiff").Create(
        str(saida),lado,lado,1,gdal.GDT_Byte,
        options=["TILED=YES","COMPRESS=DEFLATE"])
    out.SetGeoTransform((geot[0]+x*geot[1],geot[1],0,
                         geot[3]+y*geot[5],0,geot[5]))
    out.SetProjection(a.GetProjection())
    out.GetRasterBand(1).WriteArray(pred)
    out.GetRasterBand(1).SetNoDataValue(0)
    out = None
    escala = json.loads((saida.parent/"ndvi_variational_rgb_4views.json").read_text(
        encoding="utf-8"))["escala_pan_p2_p98"]
    rgb = rgb_de_banda(z, pan, 0, escala)
    fig, axes = plt.subplots(2, 3, figsize=(17, 11), constrained_layout=True)
    comparaveis = (rgb, sobrepor(rgb, manual), sobrepor(rgb, anterior),
                   sobrepor(rgb, pred),
                   np.where(((anterior!=manual)&rotulado)[...,None],
                            [1.,0.17,0.12],rgb.astype(np.float32)/255),
                   np.where(((pred!=manual)&rotulado)[...,None],
                            [1.,0.17,0.12],rgb.astype(np.float32)/255))
    titulos = ("NDVI mediana fusionado + PAN", "Mascara manual",
               "Threshold NDVI anterior", "Threshold NDVI + PAN reajustado",
               "Erros anteriores", "Erros reajustados")
    for ax,img,titulo in zip(axes.flat,comparaveis,titulos):
        ax.imshow(img)
        ax.set_title(titulo,fontsize=13)
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(CORES,NOMES)],
               loc="lower center",ncol=3)
    png = saida.with_suffix(".comparacao.png")
    fig.savefig(png,dpi=135,facecolor="white")
    plt.close(fig)
    saida.with_suffix(".json").write_text(
        json.dumps(rel,ensure_ascii=False,indent=2),encoding="utf-8")
    print("[melhor CV]",janela,depth,peso_nao,melhor[0],flush=True)
    print("[teste] mIoU anterior=%.4f reajustado=%.4f" %
          (base["miou"],novo["miou"]),flush=True)
    for nome in NOMES:
        print("[teste]",nome,"IoU anterior=%.4f reajustado=%.4f" %
              (base["classes"][nome]["iou"],novo["classes"][nome]["iou"]),
              flush=True)
    print("[regras]\n"+regras,flush=True)
    print("[saida]",saida,png,flush=True)


if __name__ == "__main__":
    main()
