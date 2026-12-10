"""Seleciona treino SPOT-5 Jatai sem sobreposicao usando o manifest v28.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/selecionar_finetune_jatai_v28.py \
    --saida unet_cnn/selecoes/spot5_jatai_v28_ft70_zero
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import random
from pathlib import Path


MANIFEST = Path("../Data/dados/datasets/spot5_jatai_v28_7b_v1v2/manifest.csv")
P = 256
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--saida", type=Path)
args = ap.parse_args()
TARGET = 70
rows = []
with MANIFEST.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["split"] == "treino":
            rows.append({"name": row["arquivo"], "x": int(row["x"]),
                         "y": int(row["y"]), "veg": float(row["frac_veg"]),
                         "nao": float(row["frac_nao_veg"]),
                         "agua": float(row["frac_agua"])})


def intersects(a, b):
    return abs(a["x"] - b["x"]) < P and abs(a["y"] - b["y"]) < P


def stats(items):
    s = sum(i["veg"] + i["nao"] + i["agua"] for i in items)
    return (len(items), sum(i["veg"] for i in items) / s,
            sum(i["nao"] for i in items) / s,
            sum(i["agua"] for i in items) / s,
            sum(i["agua"] > 0 for i in items))


def select(seed, target):
    rng = random.Random(seed)
    water = [r for r in rows if r["agua"] > 0]
    rng.shuffle(water)
    water.sort(key=lambda r: r["agua"] + rng.random() * .13, reverse=True)
    chosen = []
    for r in water:
        if not any(intersects(r, q) for q in chosen):
            chosen.append(r)
    land = [r for r in rows if r["agua"] == 0 and
            not any(intersects(r, q) for q in chosen)]
    rng.shuffle(land)
    sv = sum(r["veg"] for r in chosen)
    sn = sum(r["nao"] for r in chosen)
    while len(chosen) < target:
        if not land:
            break
        need_veg = sv / max(sv + sn, 1e-9) < .5
        best = max(land, key=lambda r: (r["veg"] if need_veg else r["nao"])
                   + rng.random() * .45)
        chosen.append(best)
        sv += best["veg"]
        sn += best["nao"]
        land = [r for r in land if not intersects(r, best)]
    return chosen


trials = [(i, select(i, TARGET)) for i in range(100)]
trials.sort(key=lambda p: (
    len(p[1]) == TARGET,
    -abs(stats(p[1])[1] - .49) - abs(stats(p[1])[3] - .01),
    len(p[1])), reverse=True)
seed, selected = trials[0]
if len(selected) != TARGET or any(
        intersects(a, b) for i, a in enumerate(selected) for b in selected[i+1:]):
    raise RuntimeError("selecao incompleta ou sobreposta")
print("seed", seed, "stats", stats(selected), flush=True)
if args.saida:
    if args.saida.exists():
        raise SystemExit("saida ja existe: " + str(args.saida))
    args.saida.mkdir(parents=True)
    original_order = {r["name"]: i for i, r in enumerate(rows)}
    selected.sort(key=lambda r: original_order[r["name"]])
    (args.saida / "treino_selecionado.txt").write_text(
        "\n".join(r["name"] for r in selected) + "\n", encoding="utf-8")
    (args.saida / "resumo.json").write_text(json.dumps({
        "origem": str(MANIFEST), "seed": seed,
        "alvo_patches": TARGET, "patch_px": P,
        "fracao_veg": stats(selected)[1],
        "fracao_nao_veg": stats(selected)[2],
        "fracao_agua": stats(selected)[3],
        "patches_com_agua": stats(selected)[4],
        "selecao": "agua primeiro, alternancia veg/nao veg; 100 seeds; zero overlap",
        "validacao_teste": "inalterados do dataset original",
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
