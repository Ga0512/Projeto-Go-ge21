#!/usr/bin/env python3
"""Prepara um split espacial com agua em treino, validacao e teste.

Usa os patches WV Colinas v2 e completa o treino com patches v1 identicos na
receita de imagem. A saida S3 guarda apenas os patches novos do v1 e referencia
os demais no v2; o Pod cria hardlinks locais antes do treino. Nenhum raster
grande e gravado no computador que executa este script.

Uso, a partir de Models/ no WSL:
  ../Data/.venv/bin/python unet_cnn/tools/datasets/reparticionar_wv_colinas_agua.py
  ../Data/.venv/bin/python unet_cnn/tools/datasets/reparticionar_wv_colinas_agua.py \
    --enviar-s3 --volume g643dn7nah --datacenter US-GA-2
"""

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

PATCH = 512
BUFFER = 640  # pixels: cerca de 314 m na grade nativa de Colinas
TETO = 0.5
N_TREINO = 1400
NOME = "wv_colinas_v3_7b_split_agua"
ZONAS = {
    "validacao": (378, 110243, 2938, 112291),
    "teste": (2938, 107171, 5498, 109219),
}
SPLITS = ("treino", "validacao", "teste")
RAIZ = Path(__file__).resolve().parents[4]


def manifesto(pasta):
    with (pasta / "manifest.csv").open(newline="", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        return leitor.fieldnames, list(leitor)


def retangulo(r):
    x, y = int(r["x"]), int(r["y"])
    return x, y, x + PATCH, y + PATCH


def intersecao(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def sobreposicao(a, b):
    a, b = retangulo(a), retangulo(b)
    largura = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    altura = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return largura * altura / PATCH**2


def dentro(r, zona):
    x, y, x1, y1 = retangulo(r)
    return zona[0] <= x and zona[1] <= y and x1 <= zona[2] and y1 <= zona[3]


def composicao(linhas):
    total = sum(float(r["frac_rotulado"]) for r in linhas)
    return {codigo: round(sum(float(r[coluna]) for r in linhas) / total, 6)
            for codigo, coluna in (("3", "frac_veg"),
                                   ("15", "frac_nao_veg"),
                                   ("33", "frac_agua"))}


def montar(v1, v2):
    campos1, linhas1 = manifesto(v1)
    campos2, linhas2 = manifesto(v2)
    if campos1 != campos2:
        raise ValueError("manifestos com colunas diferentes")
    r1 = json.loads((v1 / "receita.json").read_text(encoding="utf-8"))
    r2 = json.loads((v2 / "receita.json").read_text(encoding="utf-8"))
    for campo in ("bandas", "mascara", "normalizacao", "cenas", "parametros"):
        if r1.get(campo) != r2.get(campo):
            raise ValueError(f"v1 e v2 diferem em {campo}; nao e seguro misturar")
    if len(r2["bandas"]) != 7 or r2["parametros"]["patch"] != PATCH:
        raise ValueError("esperado WV Colinas com sete bandas e patch 512")

    treino2 = [r for r in linhas2 if r["split"] == "treino"]
    finais = {s: [dict(r) for r in linhas2 if r["split"] == s]
              for s in SPLITS if s != "treino"}
    bloqueios = [(x - BUFFER, y - BUFFER, x1 + BUFFER, y1 + BUFFER)
                for x, y, x1, y1 in ZONAS.values()]
    treino = [dict(r) for r in treino2
              if all(not intersecao(retangulo(r), zona) for zona in bloqueios)]
    for split, zona in ZONAS.items():
        adicionados = [dict(r, split=split) for r in treino2 if dentro(r, zona)]
        finais[split].extend(adicionados)

    ids_treino = {r["arquivo"] for r in treino}
    candidatos = [dict(r) for r in linhas1 if r["split"] == "treino"
                  and r["arquivo"] not in ids_treino
                  and all(not intersecao(retangulo(r), z) for z in bloqueios)]
    candidatos.sort(key=lambda r: (-float(r["frac_agua"]),
                                   -float(r["frac_nao_veg"]), r["arquivo"]))
    extras = []
    for r in candidatos:
        if any(sobreposicao(r, q) > TETO + 1e-9 for q in treino):
            continue
        if any(sobreposicao(r, q) > 0 for s in ("validacao", "teste")
               for q in finais[s]):
            continue
        if any(not (v1 / pasta / (r["arquivo"] + ".tif")).is_file()
               for pasta in ("images", "masks")):
            continue
        treino.append(r)
        extras.append(r)
        if len(treino) == N_TREINO:
            break
    if len(treino) != N_TREINO:
        raise RuntimeError(f"somente {len(treino)} patches de treino viaveis")
    finais["treino"] = treino
    ids = [r["arquivo"] for s in SPLITS for r in finais[s]]
    if len(set(ids)) != len(ids):
        raise ValueError("patch repetido entre splits")
    for a in finais["treino"]:
        if any(sobreposicao(a, b) > 0 for s in ("validacao", "teste")
               for b in finais[s]):
            raise ValueError("vazamento geografico treino/validacao/teste")
    if any(sobreposicao(a, b) > 0 for a in finais["validacao"]
           for b in finais["teste"]):
        raise ValueError("vazamento geografico validacao/teste")

    receita = json.loads(json.dumps(r2))
    receita["script"] = "Models/unet_cnn/tools/datasets/reparticionar_wv_colinas_agua.py"
    receita["gerado_em"] = datetime.now(timezone.utc).isoformat()
    receita["dataset_base"] = v2.name
    receita["derivado_de"] = {"dataset": v2.name,
                             "complemento_treino": v1.name}
    receita.pop("amostragem_balanceada", None)
    receita["resultado"]["total_por_split"] = {s: len(finais[s]) for s in SPLITS}
    receita["resultado"]["classes_por_split"] = {
        s: composicao(finais[s]) for s in SPLITS}
    grade = receita["resultado"]["por_cena"]["colinas_do_sul"]["grade"]
    receita["resultado"]["por_cena"] = {
        "colinas_do_sul": {"grade": grade, "selecionadas_por_split": {
            s: len(finais[s]) for s in SPLITS}}}
    receita["split_espacial_agua"] = {
        "versao": 1,
        "base": v2.name,
        "complemento_treino": v1.name,
        "zonas_px": {s: list(z) for s, z in ZONAS.items()},
        "buffer_px": BUFFER,
        "teto_sobreposicao_treino": TETO,
        "historicos_preservados": {s: sum(r["split"] == s for r in linhas2)
                                   for s in ("validacao", "teste")},
        "patches_novos_do_v1": len(extras),
        "observacao": "As zonas de agua eram treino nos modelos antigos; "
                      "comparacao no teste ampliado exige retreinar a baseline.",
    }
    # O split anterior nao reproduz este dataset; suas regioes originais ficam
    # documentadas na receita de origem, nao como parametros ativos desta.
    receita["parametros"].pop("split_regioes", None)
    receita["parametros"].pop("split_regioes_arquivo", None)
    receita["parametros"]["total"] = len(ids)
    receita["parametros"]["frac_validacao"] = len(finais["validacao"]) / len(ids)
    receita["parametros"]["frac_teste"] = len(finais["teste"]) / len(ids)
    receita["parametros"]["max_sobreposicao"] = TETO
    return campos2, finais, extras, receita


def arquivos_texto(campos, finais, receita):
    f = StringIO()
    writer = csv.DictWriter(f, fieldnames=campos, lineterminator="\n")
    writer.writeheader()
    for split in SPLITS:
        for r in sorted(finais[split], key=lambda x: (int(x["y"]), int(x["x"]))):
            writer.writerow({c: r[c] for c in campos})
    textos = {"manifest.csv": f.getvalue().encode("utf-8"),
              "receita.json": (json.dumps(receita, ensure_ascii=False, indent=2)
                               + "\n").encode("utf-8")}
    for split in SPLITS:
        textos[f"splits/{split}.txt"] = ("".join(
            r["arquivo"] + "\n" for r in sorted(
                finais[split], key=lambda x: (int(x["y"]), int(x["x"])))
        )).encode("utf-8")
    return textos


def cliente_s3(datacenter):
    import boto3
    from botocore.config import Config
    acesso = os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("RUNPOD_S3_ACCESS_KEY")
    segredo = os.environ.get("AWS_SECRET_ACCESS_KEY") or os.environ.get("RUNPOD_S3_SECRET_KEY")
    if acesso and segredo:
        sessao = boto3.Session(aws_access_key_id=acesso, aws_secret_access_key=segredo)
    else:
        sessao = boto3.Session(profile_name=os.environ.get("AWS_PROFILE", "runpod"))
    return sessao.client("s3", region_name=datacenter,
                         endpoint_url=f"https://s3api-{datacenter.lower()}.runpod.io/",
                         config=Config(retries={"mode": "standard", "max_attempts": 10},
                                       connect_timeout=60, read_timeout=7200))


def enviar_s3(cli, bucket, nome, v1, v2, finais, extras, textos, workers):
    prefixo = f"Data/dados/datasets/{nome}/"
    # Os patches do v2 permanecem no dataset base. Apenas extras do v1 ocupam
    # espaco novo; o wrapper de treino cria hardlinks locais para o restante.
    tarefas = []
    for r in extras:
        for pasta in ("images", "masks"):
            origem = v1 / pasta / (r["arquivo"] + ".tif")
            key = prefixo + pasta + "/" + origem.name
            tarefas.append((origem, key))

    def subir(item):
        origem, key = item
        tamanho = origem.stat().st_size
        try:
            if cli.head_object(Bucket=bucket, Key=key)["ContentLength"] == tamanho:
                return 0
        except Exception as erro:
            codigo = getattr(erro, "response", {}).get("Error", {}).get("Code")
            if codigo not in ("404", "NoSuchKey", "NotFound"):
                raise
        cli.upload_file(str(origem), bucket, key)
        if cli.head_object(Bucket=bucket, Key=key)["ContentLength"] != tamanho:
            raise IOError("tamanho remoto diferente: " + key)
        return 1

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futuros = [pool.submit(subir, item) for item in tarefas]
        for i, futuro in enumerate(as_completed(futuros), 1):
            futuro.result()
            if i % 50 == 0 or i == len(futuros):
                print(f"[s3] extras {i}/{len(futuros)}", flush=True)
    # receita por ultimo: a existencia dela indica que o pacote esta pronto.
    for key, conteudo in textos.items():
        if key == "receita.json":
            continue
        cli.put_object(Bucket=bucket, Key=prefixo + key, Body=conteudo)
    cli.put_object(Bucket=bucket, Key=prefixo + "receita.json",
                   Body=textos["receita.json"])
    print("[s3] pronto: " + prefixo, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v1", type=Path, default=RAIZ / "Data/dados/datasets/wv_colinas_v1")
    ap.add_argument("--v2", type=Path, default=RAIZ / "Data/dados/datasets/wv_colinas_v2")
    ap.add_argument("--nome", default=NOME)
    ap.add_argument("--enviar-s3", action="store_true")
    ap.add_argument("--volume", default=os.environ.get("RUNPOD_VOLUME_ID"))
    ap.add_argument("--datacenter", default=os.environ.get("RUNPOD_DATACENTER", "US-GA-2"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if "/" in args.nome or ".." in args.nome:
        ap.error("nome deve ser simples")
    campos, finais, extras, receita = montar(args.v1, args.v2)
    for split in SPLITS:
        print(split, len(finais[split]), composicao(finais[split]), flush=True)
    print("patches extras v1:", len(extras), flush=True)
    if args.enviar_s3:
        if not args.volume:
            ap.error("informe --volume ou RUNPOD_VOLUME_ID")
        textos = arquivos_texto(campos, finais, receita)
        enviar_s3(cliente_s3(args.datacenter), args.volume, args.nome,
                  args.v1, args.v2, finais, extras, textos, args.workers)


if __name__ == "__main__":
    main()
