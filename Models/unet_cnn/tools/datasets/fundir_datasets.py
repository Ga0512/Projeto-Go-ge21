#!/usr/bin/env python3
"""Funde dois datasets de patches num terceiro, sem tocar nos originais.

Serve para ampliar um dataset com patches novos: o v34 e o v28 mais os
cortados pelo plano das correcoes. Usa hard link quando os dois lados estao
no mesmo volume, entao a fusao nao duplica bytes nem reescreve GeoTIFF.

O QUE E CONFERIDO ANTES DE QUALQUER COISA. Em ordem, abortando no primeiro
problema -- a ideia e que um dataset invalido nunca chegue a existir:

  1. bandas iguais, na MESMA ORDEM. Ordem trocada nao quebra o treino, so
     alimenta o modelo com a banda errada em cada canal.
  2. normalizacao identica. Se as duas metades foram z-scored com media e
     desvio diferentes, elas ficam em escalas diferentes e o treino degrada
     sem erro nenhum. E a falha mais perigosa desta operacao.
  3. patch do mesmo tamanho.
  4. nenhum nome repetido entre as origens.
  5. todo patch do manifest tem imagem E mascara no disco.

Uso (no WSL, a partir de Models/):

    ../Data/.venv/bin/python unet_cnn/tools/datasets/fundir_datasets.py \\
        --origem ../Data/dados/datasets/spot5_jatai_v28_7b_v1v2 \\
        --origem ../Data/dados/datasets/spot5_jatai_v34_novos \\
        --saida  ../Data/dados/datasets/spot5_jatai_v34
    # --conferir sem --saida apenas valida e relata, nao escreve nada
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import datetime as dt
import json
import os
import shutil

import ambiente  # noqa: F401  (convenção do projeto)

SPLITS = ("treino", "validacao", "teste")
COLUNAS = ["arquivo", "cena", "split", "x", "y", "frac_rotulado",
           "frac_veg", "frac_nao_veg", "frac_agua", "frac_outros"]


def ler(origem):
    """Receita, manifest e os nomes por split de um dataset."""
    o = Path(origem)
    receita = json.loads((o / "receita.json").read_text(encoding="utf-8"))
    with (o / "manifest.csv").open(encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    if not linhas:
        raise SystemExit("%s: manifest vazio" % origem)
    return {"raiz": o, "receita": receita, "linhas": linhas}


def normalizacao(receita, origem):
    """Normalizacao de um dataset, nos dois formatos de receita do projeto.

    Os geradores 7b gravam um bloco "normalizacao" com media/desvio por nome
    de banda. gerar_dataset_refinado.py grava por cena, em
    resultado.por_cena.<cena>.estatisticas, com p2/p98 e chaves de textura
    (pan, glcm, std, grad, rugosidade) em vez de nomes de banda. Fundir
    datasets de familias diferentes exige entender os dois.
    """
    if receita.get("normalizacao"):
        return receita["normalizacao"]
    por_cena = (receita.get("resultado") or {}).get("por_cena") or {}
    est = {n: c["estatisticas"] for n, c in por_cena.items()
           if isinstance(c, dict) and c.get("estatisticas")}
    if est:
        return est
    raise SystemExit("%s: receita sem normalizacao (nem bloco 'normalizacao' "
                     "nem resultado.por_cena.*.estatisticas)" % origem)


def iguais(a, b, caminho=""):
    """Compara normalizacoes aninhadas; devolve o caminho do 1o numero que difere."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return caminho + " (chaves %s vs %s)" % (sorted(a), sorted(b))
        for k in a:
            onde = iguais(a[k], b[k], "%s.%s" % (caminho, k) if caminho else str(k))
            if onde:
                return onde
        return None
    try:
        return None if abs(float(a) - float(b)) <= 1e-6 else \
            "%s (%r vs %r)" % (caminho, a, b)
    except (TypeError, ValueError):
        return None if a == b else "%s (%r vs %r)" % (caminho, a, b)


def conferir(fontes, permitir_repetidos=False):
    base = fontes[0]
    bandas = base["receita"]["bandas"]
    patch = base["receita"]["parametros"]["patch"]
    norma = normalizacao(base["receita"], base["raiz"])
    for d in fontes[1:]:
        if d["receita"]["bandas"] != bandas:
            raise SystemExit(
                "bandas diferentes ou fora de ordem:\n  %s\n  %s"
                % (bandas, d["receita"]["bandas"]))
        if d["receita"]["parametros"]["patch"] != patch:
            raise SystemExit("patch diferente: %d vs %d"
                             % (patch, d["receita"]["parametros"]["patch"]))
        onde = iguais(norma, normalizacao(d["receita"], d["raiz"]))
        if onde:
            raise SystemExit(
                "normalizacao divergente em %s.\n"
                "Gere os patches novos com --normalizacao apontando para a "
                "receita do dataset base." % onde)
    visto = {}
    repetidos = []
    for d in fontes:
        mantidas = []
        for l in d["linhas"]:
            nome = l["arquivo"]
            if nome in visto:
                if not permitir_repetidos:
                    raise SystemExit(
                        "nome repetido em %s e %s: %s.\nUse "
                        "--manter-base para ficar com a copia da primeira "
                        "origem e descartar as repetidas."
                        % (visto[nome], d["raiz"], nome))
                repetidos.append((nome, visto[nome], d["raiz"]))
                continue
            visto[nome] = d["raiz"]
            mantidas.append(l)
            if l["split"] not in SPLITS:
                raise SystemExit("split desconhecido em %s: %s" % (nome, l["split"]))
            for sub in ("images", "masks"):
                if not (d["raiz"] / sub / (nome + ".tif")).exists():
                    raise SystemExit("falta %s/%s.tif em %s" % (sub, nome, d["raiz"]))
        d["linhas"] = mantidas
    if repetidos:
        # a primeira origem ganha: se a mesma posicao estiver em teste no
        # dataset base e em treino no novo, manter a do base evita vazamento
        print("[confere] %d posicao(oes) repetida(s) descartada(s) da origem "
              "posterior: %s" % (len(repetidos),
                                 ", ".join(n for n, _, _ in repetidos[:5])
                                 + (" ..." if len(repetidos) > 5 else "")),
              flush=True)
    print("[confere] bandas, normalizacao, patch %d, %d nomes unicos: ok"
          % (patch, len(visto)), flush=True)
    return bandas, patch, norma


def resolucao(fonte, bandas):
    """Resolucao em metros, da receita ou lida da grade do primeiro patch.

    Guardar isso evita que quem le o dataset precise abrir um GeoTIFF so para
    descobrir o tamanho do pixel -- o train.py fazia isso e puxava uma
    dependencia extra para dentro de qualquer Pod novo.
    """
    r = fonte["receita"].get("parametros", {}).get("resolucao")
    if r:
        return float(r)
    from osgeo import gdal
    gdal.UseExceptions()
    nome = fonte["linhas"][0]["arquivo"]
    caminho = fonte["raiz"] / "images" / (nome + ".tif")
    return abs(gdal.Open(str(caminho)).GetGeoTransform()[1])


def ligar(origem, destino):
    """Hard link, senao link simbolico, e so em ultimo caso copia.

    O volume de rede do RunPod (MooseFS) recusa os.link, e cair direto na
    copia estourou a cota de 100 GB ao fundir 12 GB + 21 GB de patches. O
    link simbolico resolve sem ocupar espaco; a contrapartida e que o
    dataset fundido deixa de ser autossuficiente: apagar uma origem o quebra,
    enquanto o hard link sobreviveria. Por isso a ordem e esta, e o modo
    usado e informado no fim da fusao.
    """
    try:
        os.link(origem, destino)
        return "link"
    except OSError:
        pass
    try:
        os.symlink(os.path.realpath(origem), destino)
        return "simbolico"
    except OSError:
        shutil.copy2(origem, destino)
        return "copia"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", action="append", required=True,
                    help="pode repetir; a PRIMEIRA define bandas e normalizacao")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--leve", action="store_true",
                    help="grava so receita, manifest e splits, com "
                         "dataset_base apontando para as origens; as imagens "
                         "sao religadas no Pod por rodada_unet_s3.py. Use "
                         "quando duplicar os patches nao couber no volume")
    ap.add_argument("--manter-base", action="store_true",
                    help="posicao presente em mais de uma origem fica com a "
                         "copia da PRIMEIRA e as outras sao descartadas; sem "
                         "isto, nome repetido aborta a fusao")
    ap.add_argument("--conferir", action="store_true",
                    help="so valida e relata")
    a = ap.parse_args()
    if not a.saida and not a.conferir:
        ap.error("informe --saida ou use --conferir")
    if len(a.origem) < 2:
        ap.error("--origem precisa aparecer ao menos duas vezes")

    fontes = [ler(o) for o in a.origem]
    for d in fontes:
        por = {s: sum(1 for l in d["linhas"] if l["split"] == s) for s in SPLITS}
        print("[origem] %-46s %5d  %s" % (d["raiz"].name, len(d["linhas"]), por),
              flush=True)
    bandas, patch, norma = conferir(fontes, a.manter_base)

    total = {s: 0 for s in SPLITS}
    for d in fontes:
        for l in d["linhas"]:
            total[l["split"]] += 1
    print("[fusao] previsto %d patches  %s" % (sum(total.values()), total), flush=True)
    if a.conferir:
        return

    saida = Path(a.saida).resolve()
    if saida.exists() and any(saida.iterdir()):
        raise SystemExit("saida nao vazia: %s" % saida)
    subpastas = ("splits",) if a.leve else ("images", "masks", "splits")
    for sub in subpastas:
        (saida / sub).mkdir(parents=True, exist_ok=True)

    modos, linhas, nomes = set(), [], {s: [] for s in SPLITS}
    for d in fontes:
        for l in d["linhas"]:
            nome = l["arquivo"]
            if not a.leve:
                for sub in ("images", "masks"):
                    modos.add(ligar(str(d["raiz"] / sub / (nome + ".tif")),
                                    str(saida / sub / (nome + ".tif"))))
            linhas.append([l.get(c, "") for c in COLUNAS])
            nomes[l["split"]].append(nome)
            if not a.leve and len(linhas) % 500 == 0:
                print("[fusao] %d patches" % len(linhas), flush=True)

    for s in SPLITS:
        (saida / "splits" / ("%s.txt" % s)).write_text(
            "\n".join(nomes[s]) + "\n", encoding="utf-8")
    with (saida / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUNAS)
        w.writerows(linhas)

    receita = {
        "script": "Models/unet_cnn/tools/datasets/fundir_datasets.py",
        "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
        "bandas": bandas,
        "mascara": fontes[0]["receita"].get("mascara"),
        "origens": [{"caminho": str(d["raiz"]), "patches": len(d["linhas"]),
                     "receita": d["receita"].get("script"),
                     "fontes": d["receita"].get("fontes")} for d in fontes],
        "parametros": dict(fontes[0]["receita"]["parametros"], patch=patch,
                           resolucao=resolucao(fontes[0], bandas),
                           fusao=("referencia" if a.leve else
                                  "hard link" if modos == {"link"} else sorted(modos))),
        "normalizacao": norma,
        "resultado": {"total_por_split": total, "total": sum(total.values())},
    }
    if a.leve:
        # rodada_unet_s3.py religa as imagens no disco do Pod a partir destes
        # datasets; aqui ficam so receita, manifest e splits
        receita["dataset_base"] = [d["raiz"].name for d in fontes]
    (saida / "receita.json").write_text(
        json.dumps(receita, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    conferido = sum(1 for s in SPLITS
                    for _ in (saida / "splits" / ("%s.txt" % s)).read_text(
                        encoding="utf-8").split())
    if conferido != sum(total.values()):
        raise SystemExit("contagem final %d != prevista %d"
                         % (conferido, sum(total.values())))
    print("OK: %d patches em %s (%s)"
          % (conferido, saida, "/".join(sorted(modos))), flush=True)


if __name__ == "__main__":
    main()
