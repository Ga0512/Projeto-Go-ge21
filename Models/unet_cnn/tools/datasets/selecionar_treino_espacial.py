#!/usr/bin/env python3
"""Simula corte espacial de patches redundantes, sem alterar o dataset.

Protege patches com classes especificadas, depois preenche a cota com exemplos
difíceis das demais classes, distribuindo-os entre blocos geográficos. Lê
somente o split de treino. Validação e teste continuam exatamente como estão.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/selecionar_treino_espacial.py \
      --dataset ../Data/dados/datasets/spot5_colinas_v28 \
      --escores unet_cnn/runs/unetpp_spot5_colinas_v28/diagnostico_erros/escores_patches_treino.csv \
      --saida unet_cnn/runs/unetpp_spot5_colinas_v28/diagnostico_erros/selecao_v29 \
      --descartar 500 --proteger frac_nao_veg=0.0001:0.5 \
      --proteger frac_agua=0.1 --puro-classe frac_nao_veg --reter-puros 0.5
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import os
import math
from collections import Counter, defaultdict

import ambiente  # noqa: F401  (convenção do projeto)


CLASSES = ("frac_veg", "frac_nao_veg", "frac_agua")


def ler_csv(path, chave):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lookup = {r[chave]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("identificadores duplicados: %s" % path)
    return lookup


def proporcoes(rows):
    soma = {c: sum(float(r[c]) for r in rows) for c in CLASSES}
    rot = sum(float(r["frac_rotulado"]) for r in rows)
    return {c: soma[c] / rot for c in CLASSES}


def resumo(rows, bloco, patch):
    blocos = {((int(r["x"]) + patch // 2) // bloco,
               (int(r["y"]) + patch // 2) // bloco) for r in rows}
    return {"patches": len(rows), "blocos_espaciais": len(blocos),
            "classes": proporcoes(rows),
            "sem_nao_veg": sum(float(r["frac_nao_veg"]) == 0 for r in rows),
            "nao_veg_10pct": sum(float(r["frac_nao_veg"]) >= .1 for r in rows),
            "nao_veg_50pct": sum(float(r["frac_nao_veg"]) >= .5 for r in rows),
            "agua_10pct": sum(float(r["frac_agua"]) >= .1 for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--escores", required=True)
    ap.add_argument("--saida", required=True)
    ap.add_argument("--descartar", type=int, required=True)
    ap.add_argument("--proteger", action="append", required=True,
                    help="coluna=minimo[:maximo_exclusivo]; repetir")
    ap.add_argument("--puro-classe", choices=CLASSES,
                    help="classe cujos patches >=50%% serao reduzidos")
    ap.add_argument("--reter-puros", type=float, default=1.0,
                    help="fracao dos patches dominados pela classe a manter")
    args = ap.parse_args()
    if args.descartar < 0:
        raise SystemExit("--descartar deve ser nao negativo")
    with open(os.path.join(args.dataset, "receita.json"), encoding="utf-8") as f:
        receita = json.load(f)
    params = receita["parametros"]
    bloco, patch = params["bloco"], params["patch"]
    with open(os.path.join(args.dataset, "splits", "treino.txt"), encoding="utf-8") as f:
        nomes = [line.strip() for line in f if line.strip()]
    manifest = ler_csv(os.path.join(args.dataset, "manifest.csv"), "arquivo")
    scores = ler_csv(args.escores, "patch")
    if set(nomes) != set(scores):
        raise SystemExit("escores devem cobrir exatamente o split de treino")
    if not 0 <= args.reter_puros <= 1:
        raise SystemExit("--reter-puros deve estar entre 0 e 1")
    regras = []
    for item in args.proteger:
        coluna, valor = item.split("=", 1)
        if coluna not in CLASSES:
            raise SystemExit("coluna de classe desconhecida: %s" % coluna)
        partes = valor.split(":", 1)
        regras.append((coluna, float(partes[0]),
                       float(partes[1]) if len(partes) == 2 else None))
    rows = [manifest[n] for n in nomes]
    protegidos = {r["arquivo"] for r in rows
                   if any(float(r[col]) >= lim and
                          (maximo is None or float(r[col]) < maximo)
                          for col, lim, maximo in regras)}
    alvo = len(nomes) - args.descartar
    if alvo < len(protegidos):
        raise SystemExit("cota %d menor que %d patches protegidos" %
                         (alvo, len(protegidos)))

    def id_bloco(r):
        return ((int(r["x"]) + patch // 2) // bloco,
                (int(r["y"]) + patch // 2) // bloco)

    def escolher_espacial(candidatos, n, ja_escolhidos, escore):
        por_bloco = defaultdict(list)
        for r in candidatos:
            por_bloco[id_bloco(r)].append(r)
        for lista in por_bloco.values():
            lista.sort(key=lambda r: (-escore(r), r["arquivo"]))
        carga = Counter(id_bloco(manifest[nome]) for nome in ja_escolhidos)
        escolhidos = set()
        while len(escolhidos) < n:
            disponiveis = [b for b, lista in por_bloco.items() if lista]
            if not disponiveis:
                raise RuntimeError("candidatos esgotados antes da cota")
            b = min(disponiveis, key=lambda b: (carga[b], -escore(por_bloco[b][0]), b))
            r = por_bloco[b].pop(0)
            escolhidos.add(r["arquivo"])
            carga[b] += 1
        return escolhidos

    puros = ([r for r in rows if r["arquivo"] not in protegidos and
              float(r[args.puro_classe]) >= .5] if args.puro_classe else [])
    n_puros = math.ceil(len(puros) * args.reter_puros)
    def dificuldade_puro(r):
        s = scores[r["arquivo"]]
        return float(s["fn_nao_veg"]) / max(1, int(s["pixels_nao_veg"]))
    puros_escolhidos = escolher_espacial(puros, n_puros, protegidos,
                                         dificuldade_puro)
    puros_descartados = {r["arquivo"] for r in puros} - puros_escolhidos
    protegidos.update(puros_escolhidos)
    if alvo < len(protegidos):
        raise SystemExit("cota menor que patches protegidos + puros retidos")

    # Escore relativo, calculado somente no treino. As duas parcelas são
    # quantitativas: área de falso positivo e probabilidade alta em vegetação.
    livres = [r for r in rows if r["arquivo"] not in protegidos and
              r["arquivo"] not in puros_descartados]
    def fp_valor(r):
        s = scores[r["arquivo"]]
        return float(s["fp_nao_veg"]) / max(1, int(s["pixels_veg"]))

    def p95_valor(r):
        return float(scores[r["arquivo"]]["prob_nao_veg_p95_em_veg"])

    fp_unicos = sorted({fp_valor(r) for r in livres})
    p95_unicos = sorted({p95_valor(r) for r in livres})
    fp_pos = {v: i / max(1, len(fp_unicos) - 1) for i, v in enumerate(fp_unicos)}
    p95_pos = {v: i / max(1, len(p95_unicos) - 1) for i, v in enumerate(p95_unicos)}
    fp_rank = {r["arquivo"]: fp_pos[fp_valor(r)] for r in livres}
    p95_rank = {r["arquivo"]: p95_pos[p95_valor(r)] for r in livres}
    def dureza(r):
        n = r["arquivo"]
        return .5 * fp_rank[n] + .5 * p95_rank[n]

    escolhidos = protegidos | escolher_espacial(livres, alvo - len(protegidos),
                                                 protegidos, dureza)

    selecionados = [n for n in nomes if n in escolhidos]
    descartados = [n for n in nomes if n not in escolhidos]
    os.makedirs(args.saida, exist_ok=True)
    for nome, lista in (("treino_selecionado.txt", selecionados),
                        ("treino_descartado.txt", descartados)):
        with open(os.path.join(args.saida, nome), "w", encoding="utf-8") as f:
            f.write("\n".join(lista) + "\n")
    rel = {"dataset": os.path.abspath(args.dataset),
           "escores": os.path.abspath(args.escores),
           "descartar": args.descartar, "regras_protecao": regras,
           "classe_pura": args.puro_classe,
           "puros_total": len(puros), "puros_retidos": len(puros_escolhidos),
           "bloco_pixels": bloco, "patch_pixels": patch,
           "original": resumo(rows, bloco, patch),
           "selecionado": resumo([manifest[n] for n in selecionados], bloco, patch),
           "descartado": resumo([manifest[n] for n in descartados], bloco, patch),
           "protegidos": len(protegidos)}
    with open(os.path.join(args.saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(rel, f, indent=2, ensure_ascii=False)
    print("[selecao] %d -> %d patches; %d blocos -> %d; %d protegidos" %
          (len(rows), len(selecionados), rel["original"]["blocos_espaciais"],
           rel["selecionado"]["blocos_espaciais"], len(protegidos)))
    print("[classes] antes %s | depois %s" %
          (rel["original"]["classes"], rel["selecionado"]["classes"]))
    print("[feito] %s" % args.saida)


if __name__ == "__main__":
    main()
