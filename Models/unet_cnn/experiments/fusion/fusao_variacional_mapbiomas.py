#!/usr/bin/env python3
"""Refina rótulos categóricos MapBiomas 30 m com bordas da PAN 2,5 m.

O teste trabalha num recorte. Otimiza três mapas de probabilidade (vegetação,
não vegetação e água) com fidelidade suave ao mapa 30 m, âncora na interpolação
das probabilidades, total variation ponderada pelos gradientes da PAN e custo
de aparência da PAN estimado no interior de cada classe. Depois converte as
probabilidades em classes. É uma estimativa de bordas, não um ground truth de
2,5 m. A máscara manual é usada somente na avaliação.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/experiments/fusion/fusao_variacional_mapbiomas.py \
    --pan ../Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif \
    --mapbiomas ../Data/dados/spot5/colinas_do_sul/mapbiomas_2007_30m/_mapbiomas_2007_30m_raw.tif \
    --mascara-manual ../Data/dados/spot5/colinas_do_sul/mascara_amostra_v1.tif \
    --x 4096 --y 9216 --lado 1024 \
    --lambda-coarse 2 --lambda-tv 1 --lambda-anchor 0.1 \
    --saida ../Data/dados/spot5/colinas_do_sul/fusion/mapbiomas2007_pan_variational_aparencia_3classes_zoom.tif
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import math
import sys
from pathlib import Path

import ambiente  # noqa: F401; caches antes de torch/matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from osgeo import gdal
from scipy.ndimage import distance_transform_edt, gaussian_filter1d


FATOR = 12
CODIGOS = np.array([3, 15, 33], dtype=np.uint8)
CORES = np.array([[0.13, 0.73, 0.24], [0.96, 0.28, 0.17],
                  [0.12, 0.43, 0.94]], dtype=np.float32)
NOMES = ("Vegetação", "Não vegetação", "Água")


def grupos_mapbiomas(raw):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] /
                           "Data" / "scripts" / "modelos"))
    from config import CLASS_MAP
    grupos = np.full(raw.shape, 255, dtype=np.uint8)
    for codigo, indice in CLASS_MAP.items():
        grupos[raw == codigo] = 0 if indice in (0, 1) else indice - 1
    desconhecidos = np.unique(raw[(raw != 0) & (grupos == 255)])
    if desconhecidos.size:
        raise ValueError(f"codigos MapBiomas desconhecidos: {desconhecidos}")
    return grupos


def bordas(labels):
    b = np.zeros(labels.shape, dtype=bool)
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[:, :-1] |= labels[:, 1:] != labels[:, :-1]
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    b[:-1, :] |= labels[1:, :] != labels[:-1, :]
    return b


def estatisticas(pred, ref, manual, pan):
    valido = manual != 0
    def resumo(a):
        conf = np.zeros((3, 3), dtype=np.int64)
        for i, real in enumerate(CODIGOS):
            for j, prev in enumerate(CODIGOS):
                conf[i, j] = np.count_nonzero((manual == real) & (a == prev))
        ious = []
        for k in range(3):
            den = conf[k, :].sum() + conf[:, k].sum() - conf[k, k]
            ious.append(float(conf[k, k] / den) if den else None)
        return {"acuracia_vs_mascara_manual": float(np.mean(a[valido] == manual[valido])),
                "iou_vs_mascara_manual": dict(zip(("vegetacao", "nao_vegetacao", "agua"), ious))}
    grad = np.hypot(np.diff(pan.astype(np.float32), axis=1,
                            append=pan[:, -1:]),
                    np.diff(pan.astype(np.float32), axis=0,
                            append=pan[-1:, :]))
    return {"pixels_mudados_vs_nearest": int(np.count_nonzero(pred != ref)),
            "frac_mudada_pct": float(100 * np.mean(pred != ref)),
            "gradiente_pan_nas_bordas_nearest": float(grad[bordas(ref)].mean()),
            "gradiente_pan_nas_bordas_fusao": float(grad[bordas(pred)].mean()),
            "nearest": resumo(ref), "fusao": resumo(pred)}


def criar_png(ref, fused, manual, pan, destino):
    nivel = np.clip((pan.astype(np.float32) - 55) / 115, 0, 1)
    cinza = np.repeat(nivel[..., None], 3, axis=2)
    def cor(a):
        z = cinza.copy()
        for codigo, cor_rgb in zip(CODIGOS, CORES):
            m = a == codigo
            z[m] = 0.3 * z[m] + 0.7 * cor_rgb
        return z
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), constrained_layout=True)
    for ax, img, titulo in zip(axes.flat,
        (cor(ref), cor(fused), cor(manual), cinza),
        ("MapBiomas 30 m (nearest)", "Fusão variacional + PAN",
         "Máscara manual (referência local)", "PAN 2,5 m")):
        ax.imshow(img)
        ax.set_title(titulo, fontsize=13)
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=c, label=n) for c, n in zip(CORES, NOMES)],
               loc="lower center", ncol=3)
    fig.savefig(destino, dpi=145, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pan", required=True)
    ap.add_argument("--mapbiomas", required=True)
    ap.add_argument("--mascara-manual", required=True)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--lado", type=int, default=1024)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--iteracoes", type=int, default=120)
    ap.add_argument("--halo-30m", type=int, default=4)
    ap.add_argument("--lambda-coarse", type=float, default=5.0)
    ap.add_argument("--lambda-tv", type=float, default=2.0)
    ap.add_argument("--lambda-anchor", type=float, default=0.2)
    ap.add_argument("--lambda-entropy", type=float, default=0.02)
    ap.add_argument("--lambda-pan", type=float, default=0.8,
                    help="peso da aparencia da PAN perto das bordas 30 m")
    ap.add_argument("--faixa-borda", type=int, default=24,
                    help="distancia maxima, em pixels 2,5 m, para trocar classes")
    ap.add_argument("--beta", type=float, default=400.0)
    ap.add_argument("--lr", type=float, default=0.04)
    args = ap.parse_args()
    gdal.UseExceptions()
    dev = ambiente.exigir_gpu()
    pan_ds, raw_ds, manual_ds = (gdal.Open(p) for p in
                                 (args.pan, args.mapbiomas, args.mascara_manual))
    if any(ds is None for ds in (pan_ds, raw_ds, manual_ds)):
        raise ValueError("entrada ausente")
    gt, coarse_gt = pan_ds.GetGeoTransform(), raw_ds.GetGeoTransform()
    if (gt[2] or gt[4] or coarse_gt[2] or coarse_gt[4] or
        abs(gt[1] - 2.5) > 1e-6 or abs(gt[5] + 2.5) > 1e-6 or
        abs(coarse_gt[1] - 30) > 1e-6 or abs(coarse_gt[5] + 30) > 1e-6 or
        abs(gt[0] - coarse_gt[0]) > 1e-4 or abs(gt[3] - coarse_gt[3]) > 1e-4):
        raise ValueError("grades PAN e MapBiomas 30 m nao estao alinhadas")
    if (manual_ds.RasterXSize, manual_ds.RasterYSize,
        manual_ds.GetGeoTransform()) != (pan_ds.RasterXSize,
                                          pan_ds.RasterYSize, gt):
        raise ValueError("mascara manual nao esta na grade PAN")
    x, y, lado = args.x, args.y, args.lado
    if not (0 <= x <= pan_ds.RasterXSize-lado and
            0 <= y <= pan_ds.RasterYSize-lado):
        raise ValueError("recorte fora da cena")
    halo = args.halo_30m
    c0, r0 = max(0, x // FATOR - halo), max(0, y // FATOR - halo)
    c1 = min(raw_ds.RasterXSize, math.ceil((x+lado)/FATOR)+halo)
    r1 = min(raw_ds.RasterYSize, math.ceil((y+lado)/FATOR)+halo)
    x0, y0 = c0*FATOR, r0*FATOR
    largura, altura = (c1-c0)*FATOR, (r1-r0)*FATOR
    raw = raw_ds.GetRasterBand(1).ReadAsArray(c0, r0, c1-c0, r1-r0)
    coarse = grupos_mapbiomas(raw)
    pan = pan_ds.GetRasterBand(1).ReadAsArray(x0, y0, largura, altura)
    valid_coarse = coarse != 255
    nearest_idx = np.repeat(np.repeat(coarse, FATOR, axis=0), FATOR, axis=1)
    valid_hi = np.repeat(np.repeat(valid_coarse, FATOR, axis=0), FATOR, axis=1)
    distancia = distance_transform_edt(~bordas(nearest_idx))
    faixa = (distancia <= args.faixa_borda) & valid_hi
    interior = (distancia >= FATOR) & valid_hi & (pan > 0)
    histograma = np.zeros((3, 256), dtype=np.float64)
    for classe in range(3):
        pix = pan[interior & (nearest_idx == classe)].astype(np.uint8)
        if pix.size < 1000:
            raise ValueError(f"poucos pixels para estimar classe {classe} na PAN")
        histograma[classe] = gaussian_filter1d(
            np.bincount(pix, minlength=256).astype(np.float64), sigma=7) + 1
        histograma[classe] /= histograma[classe].sum()
        print(f"[PAN classe {classe}] n={pix.size} media={pix.mean():.1f} "
              f"p10/p90={np.percentile(pix, [10,90])}", flush=True)
    intensidades = pan.astype(np.uint8)
    plaus = histograma[:, intensidades]
    custo_pan = np.log(plaus.max(axis=0, keepdims=True) / plaus).clip(0, 5)
    custo_pan = torch.from_numpy(custo_pan.astype(np.float32))[None].to(dev)
    faixa_t = torch.from_numpy(faixa)[None, None].to(dev)
    onehot = F.one_hot(torch.from_numpy(coarse.clip(0, 2).astype(np.int64)),
                       num_classes=3).permute(2, 0, 1)[None].float().to(dev)
    mask_c = torch.from_numpy(valid_coarse)[None, None].to(dev)
    mask_h = torch.from_numpy(valid_hi)[None, None].to(dev)
    target = onehot * mask_c
    init = F.interpolate(target, scale_factor=FATOR, mode="bilinear",
                         align_corners=False)
    coverage = F.interpolate(mask_c.float(), scale_factor=FATOR,
                             mode="bilinear", align_corners=False)
    init = init / coverage.clamp_min(1e-6)
    init *= mask_h
    prob = torch.nn.Parameter(init.clone())
    p = torch.from_numpy(pan.astype(np.float32)/255)[None, None].to(dev)
    smooth = F.avg_pool2d(p, kernel_size=5, stride=1, padding=2)
    wx = torch.exp(-args.beta * (smooth[..., :, 1:] - smooth[..., :, :-1]).square())
    wy = torch.exp(-args.beta * (smooth[..., 1:, :] - smooth[..., :-1, :]).square())
    mx = mask_h[..., :, 1:] & mask_h[..., :, :-1]
    my = mask_h[..., 1:, :] & mask_h[..., :-1, :]
    opt = torch.optim.Adam([prob], lr=args.lr)
    for i in range(args.iteracoes):
        opt.zero_grad(set_to_none=True)
        pooled = F.avg_pool2d(prob, FATOR, stride=FATOR)
        fidelity = ((pooled-target).square()*mask_c).sum() / mask_c.sum().clamp_min(1)
        anchor = ((prob-init).square()*mask_h).sum() / mask_h.sum().clamp_min(1)
        dx = torch.sqrt((prob[..., :, 1:]-prob[..., :, :-1]).square().sum(1,keepdim=True)+1e-6)
        dy = torch.sqrt((prob[..., 1:, :]-prob[..., :-1, :]).square().sum(1,keepdim=True)+1e-6)
        tv = ((wx*dx*mx).sum()/mx.sum().clamp_min(1) +
              (wy*dy*my).sum()/my.sum().clamp_min(1))
        entropy = (-(prob.clamp_min(1e-7)*prob.clamp_min(1e-7).log()).sum(1,keepdim=True)*mask_h).sum()/mask_h.sum().clamp_min(1)
        pan_unary = ((prob*custo_pan).sum(1,keepdim=True)*faixa_t).sum()/faixa_t.sum().clamp_min(1)
        loss = (args.lambda_coarse*fidelity + args.lambda_anchor*anchor +
                args.lambda_tv*tv + args.lambda_entropy*entropy +
                args.lambda_pan*pan_unary)
        loss.backward()
        opt.step()
        with torch.no_grad():
            prob.clamp_(min=0, max=1)
            prob.div_(prob.sum(dim=1, keepdim=True).clamp_min(1e-6))
            prob.mul_(mask_h)
        if i == 0 or (i+1) % 30 == 0:
            print(f"[iteracao {i+1}/{args.iteracoes}] perda={loss.item():.5f} "
                  f"fidelidade={fidelity.item():.5f} tv={tv.item():.5f} "
                  f"pan={pan_unary.item():.5f}", flush=True)
    with torch.no_grad():
        p_np = prob[0].cpu().numpy().astype(np.float32)
        fidel = F.avg_pool2d(prob, FATOR, stride=FATOR)
        coarse_match = float(((fidel.argmax(1)==torch.from_numpy(coarse.clip(0,2)).to(dev)[None]) & mask_c[:,0]).sum().item()/mask_c.sum().item())
    yy, xx = y-y0, x-x0
    sub = np.s_[yy:yy+lado, xx:xx+lado]
    coarse_near = nearest_idx[sub]
    fused_idx = p_np.argmax(0)[sub].copy()
    fused_idx[~faixa[sub]] = coarse_near[~faixa[sub]]
    ref = CODIGOS[coarse_near.clip(0, 2)]
    fused = CODIGOS[fused_idx]
    ref[coarse_near == 255] = 0
    fused[~valid_hi[sub]] = 0
    pan_crop = pan[sub]
    manual = manual_ds.GetRasterBand(1).ReadAsArray(x, y, lado, lado)
    metricas = estatisticas(fused, ref, manual, pan_crop)
    metricas["acordo_classe_majoritaria_30m"] = coarse_match
    metricas["x_y_lado_px"] = [x, y, lado]
    metricas["parametros"] = {k: v for k, v in vars(args).items() if k not in
                              ("pan", "mapbiomas", "mascara_manual", "saida")}
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    if saida.exists():
        raise FileExistsError(saida)
    drv = gdal.GetDriverByName("GTiff")
    out = drv.Create(str(saida), lado, lado, 1, gdal.GDT_Byte,
                     options=["TILED=YES", "COMPRESS=DEFLATE"])
    out.SetGeoTransform((gt[0]+x*gt[1], gt[1], 0, gt[3]+y*gt[5], 0, gt[5]))
    out.SetProjection(pan_ds.GetProjection())
    out.GetRasterBand(1).WriteArray(fused)
    out.GetRasterBand(1).SetNoDataValue(0)
    out.SetMetadata({"METHOD": "soft coarse-label fidelity + PAN-weighted TV on 3 class probabilities",
                     "SOURCE_MAPBIOMAS_30M": str(Path(args.mapbiomas).resolve()),
                     "NOTE": "Estimated 2.5m boundaries; not measured 2.5m labels"})
    out = None
    png = saida.with_suffix(".comparacao.png")
    criar_png(ref, fused, manual, pan_crop, png)
    metricas_path = saida.with_suffix(".json")
    metricas_path.write_text(json.dumps(metricas, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    print("[saida]", saida, png, metricas_path, flush=True)
    print("[metricas]", json.dumps(metricas, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
