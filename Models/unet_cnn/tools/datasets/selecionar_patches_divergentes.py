#!/usr/bin/env python3
"""Escolhe posicoes novas onde a correcao manual mais mudou a previsao.

A IDEIA. Se a revisao humana mudou muito a classificacao num trecho, e porque o
modelo errou muito ali. Esse terreno vira amostra nova: aprende-se justamente
onde houve dificuldade. O corte e por fracao de pixels mudados -- 10% no SPOT,
20% no WorldView, como pedido.

COMO. Varrer 2 milhoes de posicoes lendo dois rasters inteiros em cada uma seria
inviavel. Em vez disso reduz-se tudo UMA vez a celulas de `--passo` px, contando
por celula: pixels validos, mudados, agua nova e por classe. Com a soma
acumulada 2D dessas contagens, qualquer patch vira a diferenca de quatro valores
-- a varredura inteira fica em segundos.

CRITERIOS, nesta ordem:
  1. rotulo    -- >= `--min-rotulo` do patch rotulado na corrigida
  2. divergencia -- >= `--corte` dos pixels validos diferem da previsao
     OU agua nova >= `--corte-agua` do patch (recupera corrego estreito que
     o corte geral nao pegaria)
  3. terreno   -- nao encostar na validacao/teste ANTIGOS (senao o teste velho
     deixa de ser comparavel), nem repetir area ja selecionada alem de
     `--max-sobreposicao`
  4. split     -- os aprovados vao para treino/validacao/teste por blocos
     geograficos de `--bloco-km`, nunca partindo um bloco entre splits

Saida: JSON com as posicoes, o split de cada uma e as estatisticas. Nao recorta
patch nenhum -- quem recorta e o gerador do dataset.

Uso (no WSL, a partir de Models/):

    ../Data/.venv/bin/python unet_cnn/tools/datasets/selecionar_patches_divergentes.py \\
        --corrigida ../Data/dados/correcoes/jatai/corrigida_spot5.tif \\
        --previsao runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/\\
unetpp_spot5_jatai_v28_borda_r5_a4_veg5_cena_jatai/classes.tif \\
        --base ../Data/dados/datasets/spot5_jatai_v28_7b_v1v2 \\
        --patch 256 --passo 32 --corte 0.10 \\
        --saida ../Data/dados/datasets/_plans/spot5_jatai_v34_posicoes.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import ambiente  # noqa: F401

import csv
import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
VEG, NAOVEG, AGUA = 3, 15, 33


def contar_em_celulas(corrigida, previsao, passo, ladrilho=8192):
    """Reduz os dois rasters a contagens por celula de `passo` x `passo` px."""
    c = gdal.Open(corrigida)
    p = gdal.Open(previsao)
    if (c.RasterXSize, c.RasterYSize) != (p.RasterXSize, p.RasterYSize):
        raise SystemExit("corrigida e previsao em grades diferentes; reprojete antes")
    W, H = c.RasterXSize, c.RasterYSize
    ny, nx = H // passo, W // passo
    campos = ("rotulo", "valido", "mudou", "agua_nova", "veg", "naoveg", "agua")
    g = {k: np.zeros((ny, nx), np.int32) for k in campos}
    ladrilho = (ladrilho // passo) * passo

    for y0 in range(0, ny * passo, ladrilho):
        h = min(ladrilho, ny * passo - y0)
        for x0 in range(0, nx * passo, ladrilho):
            w = min(ladrilho, nx * passo - x0)
            a = c.GetRasterBand(1).ReadAsArray(x0, y0, w, h)
            b = p.GetRasterBand(1).ReadAsArray(x0, y0, w, h)
            if a is None or b is None:
                continue
            dados = {
                "rotulo": a > 0,
                "valido": (a > 0) & (b > 0),
                "mudou": (a > 0) & (b > 0) & (a != b),
                "agua_nova": (a == AGUA) & (b > 0) & (b != AGUA),
                "veg": a == VEG, "naoveg": a == NAOVEG, "agua": a == AGUA,
            }
            ky, kx = h // passo, w // passo
            cy, cx = y0 // passo, x0 // passo
            for k, m in dados.items():
                g[k][cy:cy + ky, cx:cx + kx] = (
                    m[:ky * passo, :kx * passo]
                    .reshape(ky, passo, kx, passo).sum(axis=(1, 3)))
        print("  celulas: linha %d/%d" % (min(y0 + ladrilho, ny * passo), ny * passo),
              flush=True)
    return g, W, H, nx, ny


def acumulada(m):
    """Soma acumulada 2D com uma borda de zeros, para somas de caixa O(1)."""
    s = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64)
    s[1:, 1:] = m.cumsum(0).cumsum(1)
    return s


def caixa(s, y, x, lado):
    """Soma do bloco [y:y+lado, x:x+lado] em celulas."""
    return (s[y + lado, x + lado] - s[y, x + lado] - s[y + lado, x] + s[y, x])


def retangulos_antigos(base, patch):
    """(x, y) dos patches de validacao e teste do dataset base."""
    caminho = os.path.join(base, "manifest.csv")
    fora = []
    with open(caminho, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha["split"] in ("validacao", "teste"):
                fora.append((int(linha["x"]), int(linha["y"])))
    return fora


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corrigida", required=True)
    ap.add_argument("--previsao", required=True)
    ap.add_argument("--base", required=True, help="dataset atual, para os splits antigos")
    ap.add_argument("--saida", required=True)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--passo", type=int, default=32)
    ap.add_argument("--corte", type=float, default=0.10)
    ap.add_argument("--corte-agua", type=float, default=0.005)
    ap.add_argument("--min-rotulo", type=float, default=0.9)
    ap.add_argument("--max-sobreposicao", type=float, default=0.7)
    ap.add_argument("--bloco-km", type=float, default=5.0)
    ap.add_argument("--escala", type=int, default=1,
                    help="fator entre a grade analisada e a do sensor. Use 8 ao "
                         "rodar sobre rasters reduzidos 8x: --patch/--passo "
                         "descrevem a grade REDUZIDA e as coordenadas gravadas "
                         "sao multiplicadas por este valor, voltando a "
                         "resolucao real. Errar aqui desloca todo o plano.")
    ap.add_argument("--frac-validacao", type=float, default=0.15)
    ap.add_argument("--frac-teste", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.patch % a.passo:
        ap.error("--patch precisa ser multiplo de --passo")

    print("[1/4] reduzindo os rasters a celulas de %d px" % a.passo, flush=True)
    g, W, H, nx, ny = contar_em_celulas(a.corrigida, a.previsao, a.passo)
    acum = {k: acumulada(v) for k, v in g.items()}
    lado = a.patch // a.passo
    area = float(a.patch * a.patch)

    print("[2/4] excluindo terreno da validacao e do teste antigos", flush=True)
    bloqueado = np.zeros((ny, nx), bool)
    for x, y in retangulos_antigos(a.base, a.patch):
        c0, r0 = x // (a.passo * a.escala), y // (a.passo * a.escala)
        bloqueado[max(0, r0):r0 + lado, max(0, c0):c0 + lado] = True
    print("   %d celulas bloqueadas (%.1f%% da cena)"
          % (int(bloqueado.sum()), 100.0 * bloqueado.mean()), flush=True)
    blq = acumulada(bloqueado.astype(np.int32))

    print("[3/4] avaliando as posicoes candidatas", flush=True)
    cand = []
    for r in range(0, ny - lado + 1):
        for c in range(0, nx - lado + 1):
            if caixa(blq, r, c, lado):
                continue
            rot = caixa(acum["rotulo"], r, c, lado)
            if rot < a.min_rotulo * area:
                continue
            val = caixa(acum["valido"], r, c, lado)
            if val <= 0:
                continue
            mud = caixa(acum["mudou"], r, c, lado) / float(val)
            agn = caixa(acum["agua_nova"], r, c, lado) / area
            if mud < a.corte and agn < a.corte_agua:
                continue
            cand.append((mud, agn, r, c,
                         caixa(acum["veg"], r, c, lado) / area,
                         caixa(acum["naoveg"], r, c, lado) / area,
                         caixa(acum["agua"], r, c, lado) / area))
    print("   %d posicoes passaram o corte" % len(cand), flush=True)
    if not cand:
        raise SystemExit("nenhuma posicao; afrouxe --corte ou confira as entradas")

    print("[4/4] removendo sobreposicao e repartindo por blocos", flush=True)
    cand.sort(key=lambda t: (-t[0], -t[1]))
    # Sobreposicao PAR A PAR: dois patches podem dividir no maximo
    # `--max-sobreposicao` da area. Guardar so um nucleo marcado nao mede isso
    # -- deixa passar vizinhos com 75% de area comum. Aqui a area comum e
    # calculada contra cada aceito proximo, usando um indice por celula para
    # nao comparar com a lista inteira.
    aceitos_por_celula = {}
    escolhidos = []
    for mud, agn, r, c, fv, fn, fa in cand:
        conflito = False
        for dr in range(-lado + 1, lado):
            for dc in range(-lado + 1, lado):
                for (ar, ac) in aceitos_por_celula.get((r + dr, c + dc), ()):
                    iy = lado - abs(ar - r)
                    ix = lado - abs(ac - c)
                    if iy > 0 and ix > 0 and (iy * ix) > a.max_sobreposicao * lado * lado:
                        conflito = True
                        break
                if conflito:
                    break
            if conflito:
                break
        if conflito:
            continue
        aceitos_por_celula.setdefault((r, c), []).append((r, c))
        escolhidos.append(dict(x=c * a.passo * a.escala,
                               y=r * a.passo * a.escala,
                               mudanca=round(mud, 4),
                               agua_nova=round(agn, 4), frac_veg=round(fv, 4),
                               frac_nao_veg=round(fn, 4), frac_agua=round(fa, 4)))
    print("   %d apos remover sobreposicao" % len(escolhidos), flush=True)

    dref = gdal.Open(a.corrigida)
    gt = dref.GetGeoTransform()
    # gt[1] e o pixel da grade ANALISADA; dividir por escala da o pixel real.
    # Num CRS geografico (WorldView: EPSG:4674) gt[1] vem em GRAUS -- dividir
    # metros por graus daria um bloco gigante e a cena inteira cairia num
    # unico bloco, mandando todos os patches para um mesmo split.
    px = abs(gt[1]) / a.escala
    srs = osr.SpatialReference()
    srs.ImportFromWkt(dref.GetProjection())
    if srs.IsGeographic():
        import math
        lat = gt[3] + (dref.RasterYSize / 2.0) * gt[5]
        px = px * 111320.0 * math.cos(math.radians(lat))
        print("   CRS geografico: pixel ~%.3f m na latitude %.2f" % (px, lat),
              flush=True)
    lado_bloco = max(1, int(round(a.bloco_km * 1000.0 / px)))
    print("   bloco de %.1f km = %d px do sensor" % (a.bloco_km, lado_bloco),
          flush=True)
    blocos = {}
    for p in escolhidos:
        blocos.setdefault((p["y"] // lado_bloco, p["x"] // lado_bloco), []).append(p)
    chaves = sorted(blocos)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(chaves)
    alvo_v = a.frac_validacao * len(escolhidos)
    alvo_t = a.frac_teste * len(escolhidos)
    conta = {"validacao": 0, "teste": 0, "treino": 0}
    for k in chaves:
        if conta["validacao"] < alvo_v:
            s = "validacao"
        elif conta["teste"] < alvo_t:
            s = "teste"
        else:
            s = "treino"
        for p in blocos[k]:
            p["split"] = s
        conta[s] += len(blocos[k])

    os.makedirs(os.path.dirname(os.path.abspath(a.saida)), exist_ok=True)
    resumo = {"corrigida": os.path.abspath(a.corrigida),
              "previsao": os.path.abspath(a.previsao),
              "base": os.path.abspath(a.base),
              "parametros": vars(a), "blocos": len(chaves),
              "lado_bloco_px": lado_bloco, "total": len(escolhidos),
              "por_split": conta,
              "posicoes": escolhidos}
    for s in ("treino", "validacao", "teste"):
        sel = [p for p in escolhidos if p["split"] == s]
        if not sel:
            continue
        resumo.setdefault("classes_por_split", {})[s] = {
            "veg": round(float(np.mean([p["frac_veg"] for p in sel])), 4),
            "nao_veg": round(float(np.mean([p["frac_nao_veg"] for p in sel])), 4),
            "agua": round(float(np.mean([p["frac_agua"] for p in sel])), 4),
            "mudanca_media": round(float(np.mean([p["mudanca"] for p in sel])), 4),
            "com_agua": int(sum(1 for p in sel if p["frac_agua"] > 0)),
        }
    with open(a.saida, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=1, ensure_ascii=False)

    print("\n%-11s %7s %9s %9s %9s %9s %8s" %
          ("split", "patches", "veg", "nao veg", "agua", "mudanca", "c/ agua"))
    for s in ("treino", "validacao", "teste"):
        d = resumo.get("classes_por_split", {}).get(s)
        if d:
            print("%-11s %7d %8.1f%% %8.1f%% %8.2f%% %8.1f%% %8d"
                  % (s, conta[s], 100 * d["veg"], 100 * d["nao_veg"],
                     100 * d["agua"], 100 * d["mudanca_media"], d["com_agua"]))
    print("\n-> %s" % a.saida)


if __name__ == "__main__":
    main()
