#!/usr/bin/env python3
"""Prepara o split geografico e seleciona patches v1+v2 de Jatai.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/preparar_jatai_v1v2.py regioes --sensor spot5
  ../Data/.venv/bin/python unet_cnn/tools/datasets/preparar_jatai_v1v2.py regioes --sensor wv1
  ../Data/.venv/bin/python unet_cnn/tools/datasets/preparar_jatai_v1v2.py selecionar \
    --sensor spot5 --origem ../Data/dados/datasets/spot5_jatai_v1v2_pool_3b \
    --saida-listas unet_cnn/selecoes/spot5_jatai_v28_7b_balanced --total 1600
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import math
from pathlib import Path

import ambiente  # noqa: F401  (configura caches antes de GDAL)
import numpy as np
from osgeo import gdal, osr
from scipy.spatial import cKDTree

from integrar_amostras_jatai_v2 import camada_projetada, janela, unir_envelopes


RAIZ = Path(__file__).resolve().parents[4]
DATA = RAIZ / "Data" / "dados"
V1 = DATA / "wv1/jatai/gt/jatai_amostra_v1.shp"
CONFIG = {
    "spot5": {
        "pan": DATA / "spot5/jatai/original/jatai_sirgas.tif",
        "v2": DATA / "spot5/jatai/original/jatai_amostra_v2_valid.gpkg",
        "saida": DATA / "spot5/jatai/split_regioes_v1v2_320m.json",
        "val": {3916, 3923, 7035},
        "teste": {4067, 5975, 4320, 7522},
    },
    "wv1": {
        "pan": DATA / "wv1/jatai/jatai_vantor_4674.tif",
        "v2": DATA / "wv1/jatai/gt/jatai_amostra_v2_valid.gpkg",
        "saida": DATA / "wv1/jatai/split_regioes_v1v2_320m.json",
        "val": {3916, 5524, 6580, 6951},
        "teste": {4067, 5975, 6390, 3947, 6956},
    },
}


def gerar_regioes(sensor):
    c = CONFIG[sensor]
    pan = gdal.Open(str(c["pan"]))
    if pan is None:
        raise FileNotFoundError(c["pan"])
    mem1, _, e1, _ = camada_projetada(V1, pan)
    mem2, _, e2, _ = camada_projetada(c["v2"], pan)
    gt = pan.GetGeoTransform()
    srs = osr.SpatialReference(wkt=pan.GetProjection())
    if srs.IsGeographic():
        lat = gt[3] + gt[5] * pan.RasterYSize / 2
        res = (abs(gt[1]) * 111320 * math.cos(math.radians(lat))
               + abs(gt[5]) * 110574) / 2
    else:
        res = (abs(gt[1]) + abs(gt[5])) / 2
    margem = math.ceil(160 / res)  # 160 m de cada lado: 320 m entre blocos vizinhos
    regioes = []
    for bloco in sorted(set(e1) | set(e2)):
        env = unir_envelopes(e1.get(bloco), e2.get(bloco))
        x, y, w, h = janela(env, gt, pan.RasterXSize, pan.RasterYSize)
        if w <= 2 * margem or h <= 2 * margem:
            continue
        grupo = ("validacao" if bloco in c["val"] else
                 "teste" if bloco in c["teste"] else "treino")
        regioes.append({"grupo": grupo, "unidade": f"b{bloco}",
                        "janela": [x + margem, y + margem,
                                   x + w - margem, y + h - margem]})
    for i, a in enumerate(regioes):
        for b in regioes[i + 1:]:
            if a["grupo"] == b["grupo"]:
                continue
            ax0, ay0, ax1, ay1 = a["janela"]
            bx0, by0, bx1, by1 = b["janela"]
            if min(ax1, bx1) > max(ax0, bx0) and min(ay1, by1) > max(ay0, by0):
                raise ValueError(f"Regioes de splits diferentes cruzam: {a['unidade']} {b['unidade']}")
    c["saida"].write_text(json.dumps(regioes, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    print(sensor, "regioes", len(regioes), "margem_px", margem,
          {s: sum(r["grupo"] == s for r in regioes)
           for s in ("treino", "validacao", "teste")}, c["saida"], flush=True)
    _ = mem1, mem2


def ler_pool(origem, regioes, ids_v1):
    with (origem / "manifest.csv").open(newline="", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    saida = {s: [] for s in ("treino", "validacao", "teste")}
    for i, r in enumerate(linhas, 1):
        nome, split = r["arquivo"], r["split"]
        ds = gdal.Open(str(origem / "masks" / (nome + ".tif")))
        if ds is None:
            raise FileNotFoundError(nome)
        mask = ds.ReadAsArray()
        cont = np.bincount(mask.ravel(), minlength=256)
        x, y = int(r["x"]), int(r["y"])
        p = mask.shape[0]
        unidades = [z["unidade"] for z in regioes if z["grupo"] == split
                    and x >= z["janela"][0] and y >= z["janela"][1]
                    and x + p <= z["janela"][2] and y + p <= z["janela"][3]]
        if len(unidades) != 1:
            raise ValueError(f"Patch sem regiao unica: {nome}, {unidades}")
        saida[split].append({"nome": nome, "x": x, "y": y,
                             "v": int(cont[3]), "n": int(cont[15]),
                             "a": int(cont[33]),
                             "novo": int(unidades[0][1:]) not in ids_v1})
        if i % 500 == 0:
            print(f"[mascaras] {i}/{len(linhas)}", flush=True)
    return saida


def alocar(total, pools):
    frac = {"treino": .7, "validacao": .15, "teste": .15}
    capacidade = {s: len(v) for s, v in pools.items()}
    quota = {s: min(capacidade[s], max(sum(p["a"] > 0 for p in pools[s]),
                                  int(round(total * frac[s])))) for s in frac}
    while sum(quota.values()) < total:
        abertos = [s for s in frac if quota[s] < capacidade[s]]
        if not abertos:
            break
        s = min(abertos, key=lambda s: quota[s] / frac[s])
        quota[s] += 1
    return quota


def selecionar_split(pool, n, seed):
    fixos = [p for p in pool if p["a"] > 0]
    livres = [p for p in pool if p["a"] == 0]
    k = n - len(fixos)
    if k < 0 or k > len(livres):
        raise ValueError("Quota nao comporta todos os patches com agua")
    if not k:
        return fixos
    v = np.array([p["v"] for p in livres], np.float64)
    nv = np.array([p["n"] for p in livres], np.float64)
    f = v / np.maximum(v + nv, 1)
    mistura = 1 - np.abs(v - nv) / np.maximum(v + nv, 1)
    novo = np.array([p["novo"] for p in livres], np.float64)
    rng = np.random.default_rng(seed)
    desempate = rng.uniform(0, 1e-7, len(livres))
    dif_fixos = sum(p["v"] - p["n"] for p in fixos)
    melhor = None
    for alpha in np.r_[0.0, np.geomspace(1e-4, 1e3, 400)]:
        score = mistura + alpha * f + .02 * novo + desempate
        idx = np.argpartition(score, -k)[-k:]
        soma = dif_fixos + float((v[idx] - nv[idx]).sum())
        if melhor is None or abs(soma) < melhor[0]:
            melhor = (abs(soma), idx)
    return fixos + [livres[int(i)] for i in melhor[1]]


def resumo(selecionados):
    v = sum(p["v"] for p in selecionados)
    n = sum(p["n"] for p in selecionados)
    a = sum(p["a"] for p in selecionados)
    return {"patches": len(selecionados), "vegetacao": v,
            "nao_vegetacao": n, "agua": a,
            "veg_pct_terra": round(100 * v / max(v + n, 1), 3),
            "agua_pct_total": round(100 * a / max(v + n + a, 1), 3),
            "patches_agua": sum(p["a"] > 0 for p in selecionados),
            "patches_mistos_veg_nao": sum(p["v"] > 0 and p["n"] > 0
                                         for p in selecionados),
            "patches_v2_nova_area": sum(p["novo"] for p in selecionados)}


def auditar_geografia(selecoes, patch, resolucao):
    pontos = [(p["x"], p["y"]) for v in selecoes.values() for p in v]
    grupos = [s for s, v in selecoes.items() for _ in v]
    arvore = cKDTree(pontos)
    for i, j in arvore.query_pairs((patch + 320 / resolucao) * math.sqrt(2)):
        dx, dy = abs(pontos[i][0] - pontos[j][0]), abs(pontos[i][1] - pontos[j][1])
        if dx < patch and dy < patch:
            raise ValueError(f"Patches se sobrepoem: {i}, {j}")
        if grupos[i] != grupos[j]:
            distancia = math.hypot(max(dx - patch, 0), max(dy - patch, 0)) * resolucao
            if distancia < 319:
                raise ValueError(f"Splits separados por apenas {distancia:.1f} m")


def gerar_selecao(sensor, origem, destino, total, tolerancia):
    if destino.exists():
        raise FileExistsError(destino)
    receita = json.loads((origem / "receita.json").read_text(encoding="utf-8"))
    par = receita["parametros"]
    if par["max_sobreposicao"] != 0 or not par.get("ordenar_agua"):
        raise ValueError("Pool precisa ter sobreposicao zero e prioridade de agua")
    regioes = json.loads(CONFIG[sensor]["saida"].read_text(encoding="utf-8"))
    mem, _, ids_v1, _ = camada_projetada(V1, gdal.Open(str(CONFIG[sensor]["pan"])))
    pools = ler_pool(origem, regioes, set(ids_v1))
    alvo = min(total, sum(map(len, pools.values())))
    for tamanho in range(alvo, 499, -25):
        quotas = alocar(tamanho, pools)
        if sum(quotas.values()) != tamanho:
            continue
        selecoes = {s: selecionar_split(pools[s], quotas[s], 42 + i)
                    for i, s in enumerate(("treino", "validacao", "teste"))}
        met = {s: resumo(v) for s, v in selecoes.items()}
        print("[selecao]", tamanho,
              {s: (met[s]["patches"], met[s]["veg_pct_terra"],
                   met[s]["patches_agua"]) for s in met}, flush=True)
        if all(abs(m["veg_pct_terra"] - 50) <= tolerancia * 100 for m in met.values()):
            break
    else:
        raise ValueError("Nenhuma selecao >=500 patches atinge tolerancia de classe")
    auditar_geografia(selecoes, par["patch"], par["resolucao"])
    destino.mkdir(parents=True)
    for s, v in selecoes.items():
        (destino / (s + "_selecionado.txt")).write_text(
            "\n".join(sorted(p["nome"] for p in v)) + "\n", encoding="utf-8")
    relatorio = {"sensor": sensor, "pool": str(origem), "total": tamanho,
                 "alvo_veg_pct_terra": 50, "tolerancia_pp": tolerancia * 100,
                 "sobreposicao_maxima": 0, "distancia_minima_entre_splits_m": 320,
                 "todos_patches_agua_do_pool": True, "por_split": met,
                 "observacao": "O pool ja foi gerado priorizando agua; todos os seus patches com agua foram mantidos."}
    (destino / "selecao.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False)
                                               + "\n", encoding="utf-8")
    print("[pronto]", destino, json.dumps(met, ensure_ascii=False), flush=True)
    _ = mem


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("acao", choices=("regioes", "selecionar"))
    p.add_argument("--sensor", choices=CONFIG, required=True)
    p.add_argument("--origem", type=Path)
    p.add_argument("--saida-listas", type=Path)
    p.add_argument("--total", type=int)
    p.add_argument("--tolerancia", type=float, default=.02)
    a = p.parse_args()
    if a.acao == "regioes":
        gerar_regioes(a.sensor)
    else:
        if not a.origem or not a.saida_listas or not a.total:
            p.error("selecionar requer --origem, --saida-listas e --total")
        gerar_selecao(a.sensor, a.origem.resolve(), a.saida_listas.resolve(),
                      a.total, a.tolerancia)


if __name__ == "__main__":
    main()
