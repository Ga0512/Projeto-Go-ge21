#!/usr/bin/env python3
"""Simula novos crops sobre a cobertura reunida dos patches WV Colinas v3.

Os TIFFs antigos não são alterados. O v3 guarda somente os patches adicionais;
os demais vêm do v2. Cada célula de 64x64 px da máscara é remontada pela sua
posição na cena. Só entram janelas 512x512 inteiramente cobertas por patches
do MESMO split, evitando mistura geográfica de treino/validação/teste.

Uso (de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/recortar_v3_diverso.py \
    --manifest .cache/wv_colinas_v3_manifest.csv \
    --base ../Data/dados/datasets/wv_colinas_v2 \
    --extras .cache/wv_colinas_v3_masks --simular
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os

import ambiente  # noqa: F401: configura caches antes de GDAL/numpy
import numpy as np
from osgeo import gdal

import dados

PATCH = 512
CELL = 64
K = PATCH // CELL
SPLITS = ("treino", "validacao", "teste")
ALVOS = {"treino": 1400, "validacao": 315, "teste": 318}
gdal.UseExceptions()


def integral(a):
    z = np.pad(a.astype(np.int64, copy=False), ((1, 0), (1, 0)))
    return z.cumsum(0).cumsum(1)


def janelas(a, lado=K):
    ii = integral(a)
    return ii[lado:, lado:] - ii[:-lado, lado:] - ii[lado:, :-lado] + ii[:-lado, :-lado]


def ler_manifesto(caminho):
    with caminho.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def carregar_celulas(linhas, base, extras, lut):
    pontos = [(int(r["y"]) // CELL, int(r["x"]) // CELL) for r in linhas]
    y0, x0 = map(min, zip(*pontos))
    y1 = max(p[0] for p in pontos) + K
    x1 = max(p[1] for p in pontos) + K
    forma = (y1 - y0, x1 - x0)
    presente = np.zeros(forma, np.uint8)
    contagens = np.zeros((3, *forma), np.int32)
    repetidas = conflitos = 0
    for i, r in enumerate(linhas, 1):
        nome = r["arquivo"] + ".tif"
        caminho = extras / nome
        if not caminho.is_file():
            caminho = base / "masks" / nome
        if not caminho.is_file():
            raise FileNotFoundError(caminho)
        ds = gdal.Open(str(caminho))
        if ds is None or ds.RasterCount != 1 or (ds.RasterXSize, ds.RasterYSize) != (PATCH, PATCH):
            raise ValueError(f"máscara inválida: {caminho}")
        rot = lut[ds.ReadAsArray()]
        ds = None
        y, x = int(r["y"]) // CELL - y0, int(r["x"]) // CELL - x0
        cells = np.stack([((rot == c).reshape(K, CELL, K, CELL)).sum(axis=(1, 3))
                          for c in range(3)]).astype(np.int32)
        antigo = presente[y:y+K, x:x+K] > 0
        repetidas += int(antigo.sum())
        conflitos += int(np.any(contagens[:, y:y+K, x:x+K][:, antigo] != cells[:, antigo]))
        contagens[:, y:y+K, x:x+K] = cells
        presente[y:y+K, x:x+K] = 1
        if i % 400 == 0:
            print(f"  máscaras {i}/{len(linhas)}", flush=True)
    if conflitos:
        raise ValueError(f"{conflitos} patches têm rótulos conflitantes na mesma célula")
    return (y0, x0), presente, contagens, repetidas


def candidatas(origem, presente, contagens, min_rotulo):
    # Uma célula pode ter rótulo 0, mas precisa ter imagem em todos os pixels.
    cobertas = janelas(presente) == K * K
    cs = np.stack([janelas(contagens[c]) for c in range(3)])
    n = cs.sum(0)
    elegivel = cobertas & (n >= min_rotulo * PATCH * PATCH)
    yy, xx = np.nonzero(elegivel)
    cc = cs[:, yy, xx].T
    p = cc / np.maximum(cc.sum(1, keepdims=True), 1)
    ent = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0)).sum(1) / math.log(3)
    segunda = np.sort(p, axis=1)[:, -2]
    # Mistura forte é prioridade, mas preservamos uma ordem contínua pela entropia.
    escore = 2 * (segunda >= 0.10) + ent + 0.25 * (p[:, 2] >= 0.01)
    return yy + origem[0], xx + origem[1], cc, escore


def selecionar(yy, xx, cc, escore, teto, alvo):
    ordem = np.lexsort((xx, yy, -escore))
    escolhidos = []
    vizinhos = {}
    for i in ordem:
        y, x = int(yy[i]), int(xx[i])
        bate = False
        for dy in range(-K+1, K):
            for dx in range(-K+1, K):
                if (y+dy, x+dx) in vizinhos and (K-abs(dy))*(K-abs(dx))/K**2 > teto + 1e-9:
                    bate = True
                    break
            if bate:
                break
        if not bate:
            escolhidos.append(i)
            vizinhos[(y, x)] = i
            if alvo and len(escolhidos) >= alvo:
                break
    if not escolhidos:
        return {"n": 0}
    escolhido = np.asarray(escolhidos)
    p = cc[escolhido] / cc[escolhido].sum(1, keepdims=True)
    soma = cc[escolhido].sum(0)
    segunda = np.sort(p, axis=1)[:, -2]
    return {"n": len(escolhidos), "fractions": (soma / soma.sum()).round(4).tolist(),
            "mixed_10pct": int((np.sort(p, axis=1)[:, -2] >= 0.10).sum()),
            "mixed_30pct": int((segunda >= 0.30).sum()),
            "mixed_40pct": int((segunda >= 0.40).sum()),
            "three_present": int((p.min(1) > 0).sum()),
            "three_1pct": int((p.min(1) >= 0.01).sum()),
            "three_5pct": int((p.min(1) >= 0.05).sum()),
            "three_10pct": int((p.min(1) >= 0.10).sum()),
            "pure_90pct": int((p.max(1) >= 0.90).sum()),
            "water_1pct": int((p[:, 2] >= 0.01).sum()),
            "selected": [[int(yy[i] * CELL), int(xx[i] * CELL)] for i in escolhido]}


def fonte(raiz_v3, raiz_v2, tipo, nome):
    for pasta in (raiz_v3, raiz_v2):
        arq = pasta / tipo / (nome + ".tif")
        if arq.is_file():
            return arq
    raise FileNotFoundError(f"{tipo}/{nome}.tif ausente no v3 e no v2")


def construir(manifest, v3, v2, plano, saida, teto):
    """Materializa novos GeoTIFFs 7b a partir dos mosaicos VRT do v3 completo."""
    if saida.exists():
        raise FileExistsError(f"dataset já existe: {saida}")
    linhas_antigas = ler_manifesto(manifest)
    nomes = [r["arquivo"] for r in linhas_antigas]
    if len(set(nomes)) != len(nomes):
        raise ValueError("nomes duplicados no manifesto v3")
    tmp = saida.with_name(saida.name + ".incompleto")
    for d in (tmp / "images", tmp / "masks", tmp / "splits"):
        d.mkdir(parents=True, exist_ok=True)
    imagens = [str(fonte(v3, v2, "images", n)) for n in nomes]
    mascaras = [str(fonte(v3, v2, "masks", n)) for n in nomes]
    print(f"[VRT] reunindo {len(nomes)} imagens e máscaras", flush=True)
    ivrt = gdal.BuildVRT(str(tmp / "imagens_v3.vrt"), imagens)
    mvrt = gdal.BuildVRT(str(tmp / "mascaras_v3.vrt"), mascaras,
                         options=gdal.BuildVRTOptions(srcNodata=0, VRTNodata=0))
    if ivrt is None or mvrt is None or ivrt.RasterCount != 7 or mvrt.RasterCount != 1:
        raise ValueError("falha ao montar VRT de 7 bandas e máscara")
    x0, y0 = min(int(r["x"]) for r in linhas_antigas), min(int(r["y"]) for r in linhas_antigas)
    primeiro = gdal.Open(imagens[0]); gt1 = primeiro.GetGeoTransform(); primeiro = None
    gt = ivrt.GetGeoTransform()
    if not (abs(gt[0] - (gt1[0] + (x0 - int(linhas_antigas[0]["x"])) * gt1[1])) < 1e-8
            and abs(gt[3] - (gt1[3] + (y0 - int(linhas_antigas[0]["y"])) * gt1[5])) < 1e-8):
        raise ValueError("grade do mosaico difere dos offsets do manifesto")
    if ivrt.RasterXSize < PATCH or ivrt.RasterYSize < PATCH:
        raise ValueError("mosaico menor que um patch")
    plano_obj = json.loads(plano.read_text(encoding="utf-8"))
    escolhidos = {s: plano_obj[s]["tetos"][str(teto)]["selected"] for s in SPLITS}
    if any(len(escolhidos[s]) != ALVOS[s] for s in SPLITS):
        raise ValueError("plano não atingiu os tamanhos esperados de cada split")
    campos = list(linhas_antigas[0])
    lut = np.full(256, 255, np.uint8)
    for codigo, classe in dados.cfg.CLASS_MAP.items():
        lut[codigo] = 0 if classe <= 1 else (1 if classe == 2 else 2)
    novas = []
    nd = len([1 for pos in escolhidos.values() for _ in pos])
    progresso = 0
    for split in SPLITS:
        for y, x in escolhidos[split]:
            if (x - x0 < 0 or y - y0 < 0 or x - x0 + PATCH > ivrt.RasterXSize
                    or y - y0 + PATCH > ivrt.RasterYSize):
                raise ValueError(f"janela fora do mosaico: {x},{y}")
            nome = f"colinas_do_sul_{y}_{x}"
            ip = tmp / "images" / (nome + ".tif")
            mp = tmp / "masks" / (nome + ".tif")
            win = [x - x0, y - y0, PATCH, PATCH]
            if not ip.is_file():
                parcial = str(ip) + ".part.tif"
                out = gdal.Translate(parcial, ivrt, srcWin=win, format="GTiff",
                                     creationOptions=["TILED=YES", "COMPRESS=DEFLATE",
                                                      "PREDICTOR=3", "NUM_THREADS=2"])
                out.FlushCache(); out = None
                os.replace(parcial, ip)
            if not mp.is_file():
                parcial = str(mp) + ".part.tif"
                out = gdal.Translate(parcial, mvrt, srcWin=win, format="GTiff",
                                     creationOptions=["TILED=YES", "COMPRESS=DEFLATE",
                                                      "NUM_THREADS=2"])
                out.FlushCache(); out = None
                os.replace(parcial, mp)
            mask = gdal.Open(str(mp)).ReadAsArray()
            cc = np.bincount(lut[mask].ravel(), minlength=256)[:3].astype(int).tolist()
            rotulado = int(np.count_nonzero(mask))
            outros = rotulado - sum(cc)
            if rotulado < 0.9 * PATCH * PATCH:
                raise ValueError(f"crop com só {rotulado/PATCH**2:.2%} rotulado: {nome}")
            valid = gdal.Open(str(ip))
            if valid is None or valid.RasterCount != 7 or (valid.RasterXSize, valid.RasterYSize) != (PATCH, PATCH):
                raise ValueError(f"imagem incompleta: {ip}")
            valid = None
            vals = [rotulado / PATCH**2, *(v / PATCH**2 for v in cc), outros / PATCH**2]
            linha = dict(zip(campos, [nome, "colinas_do_sul", split, x, y,
                                     *(f"{v:.6f}" for v in vals)]))
            novas.append(linha)
            progresso += 1
            if progresso % 100 == 0 or progresso == nd:
                print(f"[gravando] {progresso}/{nd}", flush=True)
    ivrt = mvrt = None
    (tmp / "imagens_v3.vrt").unlink(missing_ok=True)
    (tmp / "mascaras_v3.vrt").unlink(missing_ok=True)
    with (tmp / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader(); w.writerows(novas)
    for split in SPLITS:
        (tmp / "splits" / (split + ".txt")).write_text(
            "".join(r["arquivo"] + "\n" for r in novas if r["split"] == split),
            encoding="utf-8")
    receita = json.loads((v3 / "receita.json").read_text(encoding="utf-8"))
    receita["script"] = "Models/unet_cnn/tools/datasets/recortar_v3_diverso.py"
    receita["gerado_em"] = datetime.now(timezone.utc).isoformat()
    # O v4 grava todos os pares novamente; nao depende do v3 em tempo de treino.
    receita.pop("dataset_base", None)
    receita["derivado_de"] = {"dataset": v3.name, "metodo": "mosaico VRT dos patches v3+v2"}
    receita["selecao_crops_diversos"] = {
        "patch": PATCH, "stride": CELL, "min_rotulo": 0.9,
        "max_sobreposicao": teto, "ranking": "segunda classe >=10%, entropia, água >=1%",
        "plano": plano.name, "splits": "cada janela inteiramente coberta por seu split de origem",
        "origem_patches": len(nomes), "novos_patches": len(novas)}
    receita["parametros"].update({"patch": PATCH, "stride": CELL,
                                 "max_sobreposicao": teto, "total": len(novas)})
    receita["resultado"]["total_por_split"] = {s: ALVOS[s] for s in SPLITS}
    receita["resultado"]["classes_por_split"] = {}
    for split in SPLITS:
        rs = [r for r in novas if r["split"] == split]
        soma = np.array([[float(r[k]) for k in ("frac_veg", "frac_nao_veg", "frac_agua")]
                         for r in rs]).sum(0)
        receita["resultado"]["classes_por_split"][split] = {
            k: round(float(v / soma.sum()), 6) for k, v in zip(("3", "15", "33"), soma)}
    receita["resultado"]["por_cena"]["colinas_do_sul"]["selecionadas_por_split"] = {
        s: ALVOS[s] for s in SPLITS}
    receita["resultado"]["por_cena"]["colinas_do_sul"].pop("repeticao", None)
    (tmp / "receita.json").write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    os.replace(tmp, saida)
    print(f"[feito] {saida}: {nd} patches, 7 bandas", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--extras", required=True, type=Path,
                    help="pasta dos 106 TIFFs de máscara extras do v3")
    ap.add_argument("--min-rotulo", type=float, default=0.9)
    ap.add_argument("--saida-json", type=Path)
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--construir", action="store_true")
    ap.add_argument("--plano-json", type=Path)
    ap.add_argument("--saida", type=Path)
    ap.add_argument("--v3", type=Path,
                    help="raiz do v3 no volume (receita, imagens e máscaras extras)")
    ap.add_argument("--teto", type=float, default=0.5)
    a = ap.parse_args()
    if a.construir:
        if not (a.plano_json and a.saida and a.v3):
            ap.error("--construir requer --plano-json, --saida e --v3")
        construir(a.manifest, a.v3, a.base, a.plano_json, a.saida, a.teto)
        return
    linhas = ler_manifesto(a.manifest)
    if len(linhas) != 2033 or {r["split"] for r in linhas} != set(SPLITS):
        raise ValueError("manifesto diferente do WV Colinas v3 esperado")
    dados.configurar(str(a.manifest.parent)) if (a.manifest.parent / "manifest.csv").is_file() else None
    # Mesma união de classes de unet_cnn/dados.py para vegetação unificada.
    lut = np.full(256, 255, np.uint8)
    for codigo, classe in dados.cfg.CLASS_MAP.items():
        lut[codigo] = 0 if classe <= 1 else (1 if classe == 2 else 2)
    resultados = {}
    for split in SPLITS:
        parte = [r for r in linhas if r["split"] == split]
        print(f"[{split}] {len(parte)} patches atuais", flush=True)
        origem, presente, counts, repetidas = carregar_celulas(parte, a.base, a.extras, lut)
        yy, xx, cc, escore = candidatas(origem, presente, counts, a.min_rotulo)
        print(f"  células: {int(presente.sum())}; repetidas: {repetidas}; candidatas: {len(yy)}", flush=True)
        resultados[split] = {"originais": len(parte), "candidatas": len(yy), "tetos": {}}
        for teto in (0.0, 0.25, 0.5, 0.7):
            stats = selecionar(yy, xx, cc, escore, teto, ALVOS[split])
            print(f"  teto {teto:.2f}: {stats['n']}/{ALVOS[split]}, "
                  f"mistas {stats.get('mixed_10pct')}, 30/70 {stats.get('mixed_30pct')}, "
                  f"40/60 {stats.get('mixed_40pct')}, três>=1% {stats.get('three_1pct')}, "
                  f"puras {stats.get('pure_90pct')}, "
                  f"água {stats.get('water_1pct')}, classes {stats.get('fractions')}", flush=True)
            resultados[split]["tetos"][str(teto)] = stats
    if a.saida_json:
        a.saida_json.parent.mkdir(parents=True, exist_ok=True)
        a.saida_json.write_text(json.dumps(resultados, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
