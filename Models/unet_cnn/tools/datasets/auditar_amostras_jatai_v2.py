#!/usr/bin/env python3
"""Audita amostras v2 de Jataí contra os polígonos v1, por sensor e bloco.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/auditar_amostras_jatai_v2.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
from collections import defaultdict
from pathlib import Path

import ambiente  # noqa: F401  (configura caches antes de bibliotecas pesadas)
from osgeo import ogr
from shapely import from_wkb, union_all


DATA = Path(__file__).resolve().parents[4] / "Data" / "dados"
ANTIGO = DATA / "wv1/jatai/gt/jatai_amostra_v1.shp"
NOVOS = {
    "spot5": DATA / "spot5/jatai/original/jatai_amostra_v2_valid.gpkg",
    "wv1": DATA / "wv1/jatai/gt/jatai_amostra_v2_valid.gpkg",
}


def carregar(caminho):
    ds = ogr.Open(str(caminho))
    if ds is None:
        raise RuntimeError(f"Nao abriu {caminho}")
    saida = defaultdict(lambda: defaultdict(list))
    for feicao in ds.GetLayer():
        geometria = feicao.GetGeometryRef()
        if geometria is None or geometria.IsEmpty():
            continue
        id_bloco = int(feicao.GetField("id"))
        classe = int(feicao.GetField("classe"))
        saida[id_bloco][classe].append(from_wkb(bytes(geometria.ExportToWkb())))
    return {b: {c: union_all(g) for c, g in classes.items()}
            for b, classes in saida.items()}


def area_km2(geom):
    return round(float(geom.area) / 1e6, 4)


def analisar(antigo, novo):
    classes = (1, 4, 10, 11)
    resumo = {"blocos_antigos": sorted(antigo), "blocos_novos": sorted(novo),
              "blocos_adicionados": sorted(set(novo) - set(antigo)),
              "blocos_so_v1": sorted(set(antigo) - set(novo)), "por_bloco": {}}
    totais = defaultdict(float)
    for b in sorted(set(antigo) | set(novo)):
        a, n = antigo.get(b, {}), novo.get(b, {})
        registro = {"area_v1_km2": {str(c): area_km2(g) for c, g in a.items()},
                    "area_v2_km2": {str(c): area_km2(g) for c, g in n.items()}}
        if a and n:
            igual = diferente = desconhecido = 0.0
            for ca in classes:
                for cn in classes:
                    if ca in a and cn in n:
                        x = a[ca].intersection(n[cn]).area
                        if cn == 11:
                            desconhecido += x
                        elif ca == cn:
                            igual += x
                        else:
                            diferente += x
            registro["sobreposicao_mesma_classe_km2"] = round(igual / 1e6, 4)
            registro["sobreposicao_classe_diferente_km2"] = round(diferente / 1e6, 4)
            registro["v2_nao_identificado_sobre_v1_km2"] = round(desconhecido / 1e6, 4)
            totais["mesma_classe_km2"] += igual / 1e6
            totais["classe_diferente_km2"] += diferente / 1e6
            totais["v2_nao_identificado_sobre_v1_km2"] += desconhecido / 1e6
        conflito_v2 = 0.0
        for i, ca in enumerate(classes):
            for cn in classes[i + 1:]:
                if ca in n and cn in n:
                    conflito_v2 += n[ca].intersection(n[cn]).area
        registro["classes_v2_sobrepostas_km2"] = round(conflito_v2 / 1e6, 4)
        totais["classes_v2_sobrepostas_km2"] += conflito_v2 / 1e6
        resumo["por_bloco"][str(b)] = registro
    resumo["totais"] = {k: round(v, 4) for k, v in totais.items()}
    return resumo


def main():
    antigo = carregar(ANTIGO)
    for sensor, caminho in NOVOS.items():
        novo = carregar(caminho)
        r = analisar(antigo, novo)
        com_agua = {b: classes for b, classes in novo.items()
                    if 10 in classes and classes[10].area > 0}
        areas = {c: sum(classes[c].area for classes in com_agua.values() if c in classes)
                 for c in (1, 4, 10)}
        total = sum(areas.values())
        r["blocos_com_agua_v2"] = sorted(com_agua)
        r["classes_nos_blocos_com_agua_v2"] = {
            str(c): {"km2": round(area / 1e6, 4),
                     "percentual": round(100 * area / total, 2) if total else 0}
            for c, area in areas.items()
        }
        saida = caminho.with_name("jatai_amostra_v2_auditoria.json")
        saida.write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(sensor, "blocos", len(r["blocos_novos"]), "novos", len(r["blocos_adicionados"]),
              "so_v1", len(r["blocos_so_v1"]), r["totais"], flush=True)
        print("  blocos com agua", r["blocos_com_agua_v2"],
              r["classes_nos_blocos_com_agua_v2"], flush=True)
        print("  relatorio", saida, flush=True)


if __name__ == "__main__":
    main()
