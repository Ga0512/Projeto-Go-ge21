#!/usr/bin/env python3
"""Diagnostica a classe Nao vegetacao de um run, sem retreinar.

Mede falsos positivos/negativos por patch, sua distancia ao contorno rotulado
e uma grade de limiares na validacao. O limiar escolhido na validacao e aplicado
uma unica vez ao teste. Salva JSON, CSV e mosaico dos piores patches no run.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/analysis/diagnosticar_erros.py \
      --nome unetpp_spot5_colinas_v28 \
      --dataset ../Data/dados/datasets/spot5_colinas_v28 --lote 4
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import os
import time

import ambiente  # caches antes de torch/matplotlib
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from PIL import Image, ImageDraw

import dados
from unet import model_from_checkpoint


LIMIARES = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
RAIOS = (5, 15, 30)
CORES = np.array([[31, 141, 73], [237, 222, 142], [37, 50, 228]], np.uint8)


def metricas(cm):
    tp = np.diag(cm).astype(np.float64)
    ref, pred = cm.sum(1), cm.sum(0)
    iou = tp / np.maximum(1, ref + pred - tp)
    return {
        "miou": float(iou.mean()),
        "iou": iou.tolist(),
        "precisao_nao_veg": float(tp[1] / max(1, pred[1])),
        "recall_nao_veg": float(tp[1] / max(1, ref[1])),
        "confusao": cm.tolist(),
    }


def matriz(y, pred):
    valido = y != dados.IGNORE
    return np.bincount((y[valido] * 3 + pred[valido]).ravel(),
                       minlength=9).reshape(3, 3)


def analisar_split(modelo, dataset, split, lote, dev, limiares, linhas=None):
    nomes = dados.ler_split(dataset, split)
    cms = {limiar: np.zeros((3, 3), np.int64) for limiar in limiares}
    bordas = {r: {"fp_perto": 0, "fn_perto": 0} for r in RAIOS}
    fp_total = fn_total = 0
    fp_confianca = fn_confianca = 0.0
    inicio = time.time()
    for i in range(0, len(nomes), lote):
        bloco = nomes[i:i + lote]
        imgs, ys = dados.carregar(dataset, bloco)
        x = torch.from_numpy(imgs).to(dev)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = modelo(x.float()).float()
            probs = logits.softmax(1)[:, 1]
            outros = torch.where(logits[:, 0] >= logits[:, 2], 0, 2)
            margem = logits[:, 1] - torch.maximum(logits[:, 0], logits[:, 2])
        m = margem.cpu().numpy()
        o = outros.cpu().numpy().astype(np.uint8)
        p = probs.cpu().numpy()
        for limiar in limiares:
            pred = np.where(m >= limiar, 1, o).astype(np.uint8)
            cms[limiar] += matriz(ys, pred)
            if limiar != 0.0 or linhas is None:
                continue
            for k, nome in enumerate(bloco):
                y, z = ys[k], pred[k]
                valido = y != dados.IGNORE
                fp = valido & (y != 1) & (z == 1)
                fn = valido & (y == 1) & (z != 1)
                tp = valido & (y == 1) & (z == 1)
                nfp, nfn, ntp = int(fp.sum()), int(fn.sum()), int(tp.sum())
                fp_total += nfp
                fn_total += nfn
                fp_confianca += float(p[k][fp].sum())
                fn_confianca += float(p[k][fn].sum())
                frac_veg = float(((y == 0) & valido).sum() / max(1, valido.sum()))
                frac_nv = float(((y == 1) & valido).sum() / max(1, valido.sum()))
                linhas.append({"patch": nome, "pixels_validos": int(valido.sum()),
                               "frac_veg": frac_veg, "frac_nao_veg": frac_nv,
                               "tp_nao_veg": ntp, "fp_nao_veg": nfp,
                               "fn_nao_veg": nfn,
                               "iou_nao_veg": ntp / max(1, ntp + nfp + nfn)})
                gt_nv = y == 1
                dist_fp = (distance_transform_edt(~gt_nv) if gt_nv.any()
                           else np.full(y.shape, np.inf))
                dist_fn = (distance_transform_edt(gt_nv) if (~gt_nv).any()
                           else np.full(y.shape, np.inf))
                for r in RAIOS:
                    bordas[r]["fp_perto"] += int((fp & (dist_fp <= r)).sum())
                    bordas[r]["fn_perto"] += int((fn & (dist_fn <= r)).sum())
        if (i // lote + 1) % 25 == 0 or i + lote >= len(nomes):
            print("[%s] %d/%d patches (%.0fs)" %
                  (split, min(i + lote, len(nomes)), len(nomes), time.time() - inicio),
                  flush=True)
    extra = None
    if linhas is not None:
        extra = {"fp_total": fp_total, "fn_total": fn_total,
                 "prob_nao_veg_media_fp": fp_confianca / max(1, fp_total),
                 "prob_nao_veg_media_fn": fn_confianca / max(1, fn_total),
                 "bordas": {str(r): {"fp_perto_frac": v["fp_perto"] / max(1, fp_total),
                                      "fn_perto_frac": v["fn_perto"] / max(1, fn_total)}
                            for r, v in bordas.items()}}
    return cms, extra


def visualizar(modelo, dataset, linhas, saida, dev):
    top_fp = sorted(linhas, key=lambda x: x["fp_nao_veg"], reverse=True)[:4]
    top_fn = sorted(linhas, key=lambda x: x["fn_nao_veg"], reverse=True)[:4]
    escolhidos = list(dict.fromkeys(r["patch"] for r in top_fp + top_fn))
    tela = Image.new("RGB", (4 * 256, len(escolhidos) * 282), "white")
    d = ImageDraw.Draw(tela)
    for i, nome in enumerate(escolhidos):
        imgs, ys = dados.carregar(dataset, [nome])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = modelo(torch.from_numpy(imgs).to(dev).float()).argmax(1)
        pred = pred[0].cpu().numpy()
        y = ys[0]
        pan = imgs[0, 0]
        a, b = np.percentile(pan[np.isfinite(pan)], [2, 98])
        cinza = np.clip((pan - a) / max(1e-6, b - a) * 255, 0, 255).astype(np.uint8)
        pan_rgb = np.repeat(cinza[:, :, None], 3, 2)
        gt_rgb = CORES[np.minimum(y, 2)].copy()
        gt_rgb[y == dados.IGNORE] = (30, 30, 30)
        pr_rgb = CORES[pred].copy()
        pr_rgb[y == dados.IGNORE] = (30, 30, 30)
        erro = np.full((*y.shape, 3), 230, np.uint8)
        erro[y == dados.IGNORE] = (30, 30, 30)
        erro[(y != 1) & (pred == 1) & (y != dados.IGNORE)] = (190, 0, 190)
        erro[(y == 1) & (pred != 1)] = (255, 100, 0)
        erro[(y != pred) & (y != 1) & (pred != 1) & (y != dados.IGNORE)] = (255, 0, 0)
        ypos = i * 282
        for j, (rotulo, arr) in enumerate(zip(("PAN", "Rotulo", "Predicao", "Erro"),
                                             (pan_rgb, gt_rgb, pr_rgb, erro))):
            tela.paste(Image.fromarray(arr), (j * 256, ypos + 26))
            d.text((j * 256 + 4, ypos + 4), rotulo, fill="black")
        d.text((4, ypos + 267), nome, fill="black")
    tela.save(saida)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nome", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--lote", type=int, default=4)
    args = ap.parse_args()
    dados.configurar(args.dataset)
    if dados.N_CLASSES != 3:
        raise SystemExit("diagnostico requer 3 classes")
    dev = ambiente.exigir_gpu()
    run = os.path.join(str(Path(__file__).resolve().parents[2]), "runs", args.nome)
    ck = torch.load(os.path.join(run, "modelo_melhor.pth"), map_location="cpu",
                    weights_only=False)
    modelo = model_from_checkpoint(ck, 3).to(dev).eval()
    saida = os.path.join(run, "diagnostico_erros")
    os.makedirs(saida, exist_ok=True)
    print("[validacao] medindo limiares", flush=True)
    val, _ = analisar_split(modelo, args.dataset, "validacao", args.lote, dev, LIMIARES)
    escolhido = max(LIMIARES, key=lambda t: (metricas(val[t])["miou"], -abs(t)))
    with open(os.path.join(saida, "limiares_validacao.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("limiar_logit", "miou", "iou_nao_veg", "precisao_nao_veg",
                    "recall_nao_veg"))
        for t in LIMIARES:
            m = metricas(val[t])
            w.writerow((t, m["miou"], m["iou"][1], m["precisao_nao_veg"],
                        m["recall_nao_veg"]))
    print("[validacao] melhor limiar %.2f | mIoU %.4f (base %.4f)" %
          (escolhido, metricas(val[escolhido])["miou"], metricas(val[0.0])["miou"]),
          flush=True)
    linhas = []
    print("[teste] base e limiar selecionado; erros por patch", flush=True)
    test, extra = analisar_split(modelo, args.dataset, "teste", args.lote, dev,
                                 sorted(set((0.0, escolhido))), linhas)
    with open(os.path.join(saida, "erros_patches_teste.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    rel = {"dataset": os.path.abspath(args.dataset), "run": args.nome,
           "epoca_modelo": ck.get("epoca"), "limiar_escolhido_validacao": escolhido,
           "validacao_base": metricas(val[0.0]),
           "validacao_escolhido": metricas(val[escolhido]),
           "teste_base": metricas(test[0.0]),
           "teste_escolhido": metricas(test[escolhido]),
           "teste_erros": extra,
           "teste_patches_sem_nv_com_fp": sum(r["frac_nao_veg"] == 0 and r["fp_nao_veg"] > 0
                                           for r in linhas),
           "teste_top_fp": sorted(linhas, key=lambda x: x["fp_nao_veg"], reverse=True)[:10],
           "teste_top_fn": sorted(linhas, key=lambda x: x["fn_nao_veg"], reverse=True)[:10]}
    with open(os.path.join(saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(rel, f, indent=2, ensure_ascii=False)
    visualizar(modelo, args.dataset, linhas, os.path.join(saida, "piores_patches.png"), dev)
    print("[feito] %s | mIoU teste %.4f -> %.4f" %
          (saida, rel["teste_base"]["miou"], rel["teste_escolhido"]["miou"]),
          flush=True)


if __name__ == "__main__":
    main()
