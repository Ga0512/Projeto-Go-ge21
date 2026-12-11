#!/usr/bin/env python3
"""Diagnostica uma classe de um run, sem retreinar.

Mede falsos positivos/negativos por patch, sua distancia ao contorno rotulado
e uma grade de limiares na validacao. O limiar escolhido na validacao e aplicado
uma unica vez ao teste. Salva JSON, CSV e mosaico dos piores patches no run.

A distancia ao contorno e a parte que responde "o erro e de fronteira ou de
mancha": se quase todo o erro cai dentro de poucos pixels do contorno rotulado,
o teto e a precisao da anotacao e peso de classe nao resolve.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/analysis/diagnosticar_erros.py \
      --nome unetpp_spot5_colinas_v28 \
      --dataset ../Data/dados/datasets/spot5_colinas_v28 --lote 4
  # a classe Vegetacao em vez da padrao (Nao vegetacao):
  ../Data/.venv/bin/python unet_cnn/tools/analysis/diagnosticar_erros.py \
      --nome unetpp_wv_jatai_v5 --classe 0 \
      --dataset ../Data/dados/datasets/wv_jatai_v5 --lote 4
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


def metricas(cm, alvo=1):
    tp = np.diag(cm).astype(np.float64)
    ref, pred = cm.sum(1), cm.sum(0)
    iou = tp / np.maximum(1, ref + pred - tp)
    return {
        "miou": float(iou.mean()),
        "iou": iou.tolist(),
        "precisao_alvo": float(tp[alvo] / max(1, pred[alvo])),
        "recall_alvo": float(tp[alvo] / max(1, ref[alvo])),
        "confusao": cm.tolist(),
    }


def matriz(y, pred):
    valido = y != dados.IGNORE
    return np.bincount((y[valido] * 3 + pred[valido]).ravel(),
                       minlength=9).reshape(3, 3)


def analisar_split(modelo, dataset, split, lote, dev, limiares, linhas=None,
                   alvo=1):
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
            # limiar sobre a margem do alvo contra a melhor das outras duas
            resto = [c for c in range(3) if c != alvo]
            probs = logits.softmax(1)[:, alvo]
            outros = torch.where(logits[:, resto[0]] >= logits[:, resto[1]],
                                 resto[0], resto[1])
            margem = logits[:, alvo] - torch.maximum(logits[:, resto[0]],
                                                     logits[:, resto[1]])
        m = margem.cpu().numpy()
        o = outros.cpu().numpy().astype(np.uint8)
        p = probs.cpu().numpy()
        for limiar in limiares:
            pred = np.where(m >= limiar, alvo, o).astype(np.uint8)
            cms[limiar] += matriz(ys, pred)
            if limiar != 0.0 or linhas is None:
                continue
            for k, nome in enumerate(bloco):
                y, z = ys[k], pred[k]
                valido = y != dados.IGNORE
                fp = valido & (y != alvo) & (z == alvo)
                fn = valido & (y == alvo) & (z != alvo)
                tp = valido & (y == alvo) & (z == alvo)
                nfp, nfn, ntp = int(fp.sum()), int(fn.sum()), int(tp.sum())
                fp_total += nfp
                fn_total += nfn
                fp_confianca += float(p[k][fp].sum())
                fn_confianca += float(p[k][fn].sum())
                linhas.append({"patch": nome, "pixels_validos": int(valido.sum()),
                               "frac_alvo": float(((y == alvo) & valido).sum()
                                                  / max(1, valido.sum())),
                               "tp_alvo": ntp, "fp_alvo": nfp, "fn_alvo": nfn,
                               "iou_alvo": ntp / max(1, ntp + nfp + nfn)})
                gt = y == alvo
                dist_fp = (distance_transform_edt(~gt) if gt.any()
                           else np.full(y.shape, np.inf))
                dist_fn = (distance_transform_edt(gt) if (~gt).any()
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
                 "prob_alvo_media_fp": fp_confianca / max(1, fp_total),
                 "prob_alvo_media_fn": fn_confianca / max(1, fn_total),
                 "bordas": {str(r): {"fp_perto_frac": v["fp_perto"] / max(1, fp_total),
                                      "fn_perto_frac": v["fn_perto"] / max(1, fn_total)}
                            for r, v in bordas.items()}}
    return cms, extra


def visualizar(modelo, dataset, linhas, saida, dev, alvo=1):
    top_fp = sorted(linhas, key=lambda x: x["fp_alvo"], reverse=True)[:4]
    top_fn = sorted(linhas, key=lambda x: x["fn_alvo"], reverse=True)[:4]
    escolhidos = list(dict.fromkeys(r["patch"] for r in top_fp + top_fn))
    # o patch do WorldView tem 512 px, nao os 256 do SPOT: le o tamanho real
    P = dados.carregar(dataset, escolhidos[:1])[1].shape[-1]
    tela = Image.new("RGB", (4 * P, len(escolhidos) * (P + 26)), "white")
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
        erro[(y != alvo) & (pred == alvo) & (y != dados.IGNORE)] = (190, 0, 190)
        erro[(y == alvo) & (pred != alvo)] = (255, 100, 0)
        erro[(y != pred) & (y != alvo) & (pred != alvo)
             & (y != dados.IGNORE)] = (255, 0, 0)
        ypos = i * (P + 26)
        for j, (rotulo, arr) in enumerate(zip(("PAN", "Rotulo", "Predicao", "Erro"),
                                             (pan_rgb, gt_rgb, pr_rgb, erro))):
            tela.paste(Image.fromarray(arr), (j * P, ypos + 26))
            d.text((j * P + 4, ypos + 4), "%s  %s" % (rotulo, nome), fill="black")
    tela.save(saida)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nome", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--lote", type=int, default=4)
    ap.add_argument("--classe", type=int, default=1, choices=(0, 1, 2),
                    help="indice da classe diagnosticada: 0 Vegetacao, "
                         "1 Nao vegetacao (padrao), 2 Agua")
    args = ap.parse_args()
    dados.configurar(args.dataset)
    if dados.N_CLASSES != 3:
        raise SystemExit("diagnostico requer 3 classes")
    dev = ambiente.exigir_gpu()
    run = os.path.join(str(Path(__file__).resolve().parents[2]), "runs", args.nome)
    ck = torch.load(os.path.join(run, "modelo_melhor.pth"), map_location="cpu",
                    weights_only=False)
    modelo = model_from_checkpoint(ck, 3).to(dev).eval()
    alvo = args.classe
    nome_alvo = dados.CLASS_NOMES[alvo]
    # uma pasta por classe: diagnosticar duas no mesmo run nao se sobrescreve
    saida = os.path.join(run, "diagnostico_erros_c%d" % alvo)
    os.makedirs(saida, exist_ok=True)
    print("[alvo] classe %d (%s)" % (alvo, nome_alvo), flush=True)
    print("[validacao] medindo limiares", flush=True)
    val, _ = analisar_split(modelo, args.dataset, "validacao", args.lote, dev,
                            LIMIARES, alvo=alvo)
    escolhido = max(LIMIARES, key=lambda t: (metricas(val[t], alvo)["miou"], -abs(t)))
    with open(os.path.join(saida, "limiares_validacao.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(("limiar_logit", "miou", "iou_alvo", "precisao_alvo",
                    "recall_alvo"))
        for t in LIMIARES:
            m = metricas(val[t], alvo)
            w.writerow((t, m["miou"], m["iou"][alvo], m["precisao_alvo"],
                        m["recall_alvo"]))
    print("[validacao] melhor limiar %.2f | mIoU %.4f (base %.4f)" %
          (escolhido, metricas(val[escolhido], alvo)["miou"],
           metricas(val[0.0], alvo)["miou"]), flush=True)
    linhas = []
    print("[teste] base e limiar selecionado; erros por patch", flush=True)
    test, extra = analisar_split(modelo, args.dataset, "teste", args.lote, dev,
                                 sorted(set((0.0, escolhido))), linhas, alvo=alvo)
    with open(os.path.join(saida, "erros_patches_teste.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    rel = {"dataset": os.path.abspath(args.dataset), "run": args.nome,
           "classe": alvo, "classe_nome": nome_alvo,
           "epoca_modelo": ck.get("epoca"), "limiar_escolhido_validacao": escolhido,
           "validacao_base": metricas(val[0.0], alvo),
           "validacao_escolhido": metricas(val[escolhido], alvo),
           "teste_base": metricas(test[0.0], alvo),
           "teste_escolhido": metricas(test[escolhido], alvo),
           "teste_erros": extra,
           "teste_patches_sem_alvo_com_fp": sum(r["frac_alvo"] == 0 and r["fp_alvo"] > 0
                                                for r in linhas),
           "teste_top_fp": sorted(linhas, key=lambda x: x["fp_alvo"], reverse=True)[:10],
           "teste_top_fn": sorted(linhas, key=lambda x: x["fn_alvo"], reverse=True)[:10]}
    with open(os.path.join(saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(rel, f, indent=2, ensure_ascii=False)
    visualizar(modelo, args.dataset, linhas,
               os.path.join(saida, "piores_patches.png"), dev, alvo=alvo)
    print("[feito] %s | mIoU teste %.4f -> %.4f" %
          (saida, rel["teste_base"]["miou"], rel["teste_escolhido"]["miou"]),
          flush=True)


if __name__ == "__main__":
    main()
