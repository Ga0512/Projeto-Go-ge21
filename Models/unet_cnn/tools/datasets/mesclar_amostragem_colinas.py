#!/usr/bin/env python3
"""Monta treino WV Colinas mais equilibrado, preservando validação e teste.

Combina os patches de treino de duas seleções da mesma cena. Visita candidatos
com preferência moderada por não vegetação e água, limitando a sobreposição
entre quaisquer dois patches escolhidos. Os 600 patches de validação e teste
vêm integralmente do dataset de referência.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/mesclar_amostragem_colinas.py \
    --referencia ../Data/dados/datasets/wv_colinas_v1_3b \
    --raras ../Data/dados/datasets/wv_colinas_v2_3b \
    --saida ../Data/dados/datasets/wv_colinas_v2_3b_final
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil


PATCH = 512
STRIDE = 64
N_TREINO = 1400
TETO = 0.5
PREFERENCIA_RARA = 10.0
SEED = 42
SPLITS = ("treino", "validacao", "teste")


def ler_manifesto(pasta):
    with (pasta / "manifest.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def sobreposicao(a, b):
    dx = PATCH - abs(int(a["x"]) - int(b["x"]))
    dy = PATCH - abs(int(a["y"]) - int(b["y"]))
    return max(0, dx) * max(0, dy) / (PATCH * PATCH)


def selecionar(pool):
    rng = random.Random(SEED)

    def prioridade(r):
        u = max(1e-12, rng.random())
        rara = float(r["frac_nao_veg"]) + float(r["frac_agua"])
        return -math.log(-math.log(u)) + PREFERENCIA_RARA * rara

    ordem = sorted(pool, key=prioridade, reverse=True)
    vizinhos = defaultdict(list)
    escolhidos = []
    for r in ordem:
        bx, by = int(r["x"]) // PATCH, int(r["y"]) // PATCH
        proximos = (q for xx in (bx - 1, bx, bx + 1)
                    for yy in (by - 1, by, by + 1)
                    for q in vizinhos[xx, yy])
        if any(sobreposicao(r, q) > TETO + 1e-9 for q in proximos):
            continue
        escolhidos.append(r)
        vizinhos[bx, by].append(r)
        if len(escolhidos) == N_TREINO:
            break
    if len(escolhidos) != N_TREINO:
        raise RuntimeError(f"só {len(escolhidos)} patches com teto {TETO}")
    return sorted(escolhidos, key=lambda r: (int(r["y"]), int(r["x"])))


def composicao(rows):
    total = sum(float(r["frac_rotulado"]) for r in rows)
    return {codigo: round(sum(float(r[campo]) for r in rows) / total, 4)
            for codigo, campo in (("3", "frac_veg"),
                                  ("15", "frac_nao_veg"),
                                  ("33", "frac_agua"))}


def repeticao(rows, resolucao):
    cobertura = defaultdict(int)
    maior = 0.0
    for r in rows:
        y, x = int(r["y"]) // STRIDE, int(r["x"]) // STRIDE
        for dy in range(PATCH // STRIDE):
            for dx in range(PATCH // STRIDE):
                cobertura[y + dy, x + dx] += 1
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if abs(int(a["x"]) - int(b["x"])) < PATCH and \
                    abs(int(a["y"]) - int(b["y"])) < PATCH:
                maior = max(maior, sobreposicao(a, b))
    return {"area_distinta_km2": round(len(cobertura) * (STRIDE * resolucao) ** 2 / 1e6, 2),
            "vezes_por_pixel_media": round(sum(cobertura.values()) / len(cobertura), 2),
            "vezes_por_pixel_max": max(cobertura.values()),
            "maior_sobreposicao": round(maior, 3)}


def link_ou_copia(origem, destino):
    destino.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(origem, destino)
    except OSError:
        shutil.copy2(origem, destino)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--referencia", required=True, type=Path)
    ap.add_argument("--raras", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    args = ap.parse_args()
    ref, raras, saida = (p.resolve() for p in
                         (args.referencia, args.raras, args.saida))
    if saida.exists():
        ap.error("saída já existe: " + str(saida))
    if ref == raras or saida in (ref, raras):
        ap.error("as três pastas devem ser diferentes")

    campos, linhas_ref = ler_manifesto(ref)
    campos_raras, linhas_raras = ler_manifesto(raras)
    if campos != campos_raras:
        raise ValueError("manifestos com colunas diferentes")
    candidatos = {}
    for pasta, linhas in ((raras, linhas_raras), (ref, linhas_ref)):
        for r in linhas:
            if r["split"] == "treino":
                candidatos[r["arquivo"]] = dict(r, _pasta=pasta)
    treino = selecionar(list(candidatos.values()))
    finais = {"treino": treino}
    for split in ("validacao", "teste"):
        finais[split] = [dict(r, _pasta=ref) for r in linhas_ref if r["split"] == split]
    nomes = [r["arquivo"] for split in SPLITS for r in finais[split]]
    if len(nomes) != 2000 or len(set(nomes)) != len(nomes):
        raise ValueError("esperados 2000 nomes únicos")
    receita = json.loads((ref / "receita.json").read_text(encoding="utf-8"))
    res = receita["resultado"]
    res["total_por_split"] = {s: len(finais[s]) for s in SPLITS}
    res["classes_por_split"]["treino"] = composicao(treino)
    res["por_cena"]["colinas_do_sul"]["teto_sobreposicao_usado"] = TETO
    res["por_cena"]["colinas_do_sul"]["repeticao"] = repeticao(
        [r for s in SPLITS for r in finais[s]], receita["parametros"]["resolucao"])
    receita["gerado_em"] = datetime.now(timezone.utc).isoformat()
    receita["amostragem_balanceada"] = {
        "referencia": ref.name, "candidatos_raros": raras.name,
        "seed": SEED, "preferencia_rara": PREFERENCIA_RARA,
        "teto_sobreposicao": TETO,
        "validacao_e_teste": "idênticos à referência",
        "origem_treino": {p.name: sum(r["_pasta"] == p for r in treino)
                          for p in (ref, raras)},
    }
    print("[seleção] treino:", composicao(treino), flush=True)
    print("[seleção] repetição:", res["por_cena"]["colinas_do_sul"]["repeticao"], flush=True)

    for split in SPLITS:
        for r in finais[split]:
            nome, pasta = r["arquivo"], r["_pasta"]
            for tipo in ("images", "masks"):
                origem = pasta / tipo / (nome + ".tif")
                if not origem.is_file():
                    raise FileNotFoundError(origem)
                link_ou_copia(origem, saida / tipo / (nome + ".tif"))
        pasta_split = saida / "splits"
        pasta_split.mkdir(parents=True, exist_ok=True)
        (pasta_split / (split + ".txt")).write_text(
            "".join(r["arquivo"] + "\n" for r in finais[split]), encoding="utf-8")
    with (saida / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        for split in SPLITS:
            for r in finais[split]:
                writer.writerow({k: r[k] for k in campos})
    (saida / "receita.json").write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print("[pronto]", saida, flush=True)


if __name__ == "__main__":
    main()
