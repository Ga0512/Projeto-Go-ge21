#!/usr/bin/env python3
"""Gera patches SPOT5 de Jatai com as amostras v1+v2 e o mosaico de 7 bandas.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/datasets/gerar_jatai_spot5_v1v2_7b.py --simular
  ../Data/.venv/bin/python unet_cnn/tools/datasets/gerar_jatai_spot5_v1v2_7b.py \
    --saida ../Data/dados/datasets/spot5_jatai_v28_7b_v1v2

O split e feito por unidades geograficas da amostragem, com 320 m de separacao
entre blocos vizinhos. A mascara categórica e reprojetada por vizinho mais
proximo; o mosaico de entrada nunca e reamostrado. Patches tem 256 px e ate
70% de interseccao com outro patch do mesmo split. A ordem privilegia agua e
depois vegetacao, respeitando a capacidade espacial real.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import ambiente  # configura caches antes de GDAL ou torch
import numpy as np
from osgeo import gdal, osr


gdal.UseExceptions()
ROOT = Path(__file__).resolve().parents[4] / "Data" / "dados"
IMAGE = ROOT / "spot5/jatai/original/jatai_spot5_mosaico_7b_29_11.tif"
MASK = ROOT / "spot5/jatai/mascara_amostra_v2.tif"
OLD_REGIONS = ROOT / "spot5/jatai/split_regioes_v1v2_320m.json"
BANDS = ["PAN", "IDM", "Sum_Average", "NDVI_Median", "NDVI_Minimum",
         "NDVI_StdDev", "MNDWI_median"]
SPLITS = ("treino", "validacao", "teste")
P, STEP, MIN_LABEL, MAX_OVERLAP = 256, 32, .90, .70
TARGET = {"treino": 1960, "validacao": 420, "teste": 420}
VAL = {"b3916", "b3141", "b3732", "b7035", "b6164", "b7619"}
TEST = {"b3595", "b4320", "b3631", "b7522", "b7623"}
SEED = 42


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def transform_regions(regions, old, new):
    source = osr.SpatialReference(wkt=old.GetProjection())
    target = osr.SpatialReference(wkt=new.GetProjection())
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source, target)
    a, b = old.GetGeoTransform(), new.GetGeoTransform()
    out = []
    for region in regions:
        x0, y0, x1, y1 = region["janela"]
        corners = [(x, y) for x in (x0, x1) for y in (y0, y1)]
        coords = []
        for x, y in corners:
            xx, yy, _ = transform.TransformPoint(a[0] + x * a[1], a[3] + y * a[5])
            coords.append(((xx - b[0]) / b[1], (yy - b[3]) / b[5]))
        # Encolhe um pouco: a reprojecao dos cantos nao e rigorosamente affine.
        nx0 = max(0, math.ceil(min(z[0] for z in coords)) + 3)
        ny0 = max(0, math.ceil(min(z[1] for z in coords)) + 3)
        nx1 = min(new.RasterXSize, math.floor(max(z[0] for z in coords)) - 3)
        ny1 = min(new.RasterYSize, math.floor(max(z[1] for z in coords)) - 3)
        unit = region["unidade"]
        split = "validacao" if unit in VAL else "teste" if unit in TEST else "treino"
        if nx1 - nx0 >= P and ny1 - ny0 >= P:
            out.append({"unidade": unit, "grupo": split, "janela": [nx0, ny0, nx1, ny1]})
    # Distancia minima entre os retangulos de splits diferentes. As regioes ja
    # foram recortadas 160 m de cada lado no arquivo original.
    for i, left in enumerate(out):
        for right in out[i + 1:]:
            if left["grupo"] == right["grupo"]:
                continue
            a0, b0, a1, b1 = left["janela"]
            c0, d0, c1, d1 = right["janela"]
            dx = max(0, c0 - a1, a0 - c1)
            dy = max(0, d0 - b1, b0 - d1)
            # Mesma regiao pode ter envelopes vizinhos em diagonal. A regra de
            # 320 m so se aplica ao terreno que seria compartilhado.
            if dx == 0 and dy == 0:
                raise ValueError(f"Regioes de splits diferentes cruzam: {left['unidade']} {right['unidade']}")
    return out


def integral(a):
    return np.pad(a.astype(np.int32), ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1, dtype=np.int64)


def window_sum(ii, ys, xs):
    return ii[ys + P, xs + P] - ii[ys, xs + P] - ii[ys + P, xs] + ii[ys, xs]


def candidates(image, mask, regions):
    pools = {s: [] for s in SPLITS}
    for region in regions:
        x0, y0, x1, y1 = region["janela"]
        w, h = x1 - x0, y1 - y0
        m = mask.ReadAsArray(x0, y0, w, h)
        # Exige cobertura de TODAS as sete bandas, inclusive nas bordas dos
        # recortes NDVI/MNDWI. Um zero em qualquer banda e nodata do mosaico.
        valid = np.ones((h, w), dtype=bool)
        for band in range(1, image.RasterCount + 1):
            valid &= image.GetRasterBand(band).ReadAsArray(x0, y0, w, h) > 0
        ys, xs = np.mgrid[0:h - P + 1:STEP, 0:w - P + 1:STEP]
        ys, xs = ys.ravel(), xs.ravel()
        count = {c: window_sum(integral(m == c), ys, xs) for c in (3, 15, 33)}
        labeled = count[3] + count[15] + count[33]
        ok = ((labeled >= MIN_LABEL * P * P) &
              (window_sum(integral(valid), ys, xs) == P * P))
        for idx in np.flatnonzero(ok):
            pools[region["grupo"]].append((int(y0 + ys[idx]), int(x0 + xs[idx]),
                                            int(count[3][idx]), int(count[15][idx]),
                                            int(count[33][idx]), region["unidade"]))
        print(f"[candidatas] {region['unidade']} {region['grupo']}: {int(ok.sum())}", flush=True)
    return pools


def select(pools):
    chosen = {}
    for split_id, split in enumerate(SPLITS):
        rng = np.random.default_rng([SEED, split_id])
        pool = pools[split]
        # Agua em primeiro lugar. Nos blocos de treino/validacao, prioriza
        # vegetacao, escassa nessa geografia. No bloco de teste, prioriza
        # janelas proximas de 30% de vegetacao, evitando um teste enviesado
        # para a classe que e mais abundante nessa regiao.
        tie = rng.random(len(pool))
        def land_score(item):
            frac = item[2] / max(1, item[2] + item[3])
            return -abs(frac - .30) if split == "teste" else frac
        order = sorted(range(len(pool)), key=lambda i:
                       (pool[i][4] > 0, pool[i][4] / P**2 if pool[i][4] else
                        land_score(pool[i]), tie[i]),
                       reverse=True)
        accepted = []
        xy = np.empty((min(len(pool), TARGET[split]), 2), np.int32)
        limit = MAX_OVERLAP * P * P + 1e-6
        for i in order:
            y, x = pool[i][:2]
            n = len(accepted)
            if n:
                ov = np.clip(P - np.abs(xy[:n, 0] - x), 0, None) * \
                     np.clip(P - np.abs(xy[:n, 1] - y), 0, None)
                if ov.max() > limit:
                    continue
            xy[n] = x, y
            accepted.append(pool[i])
            if len(accepted) >= TARGET[split]:
                break
        chosen[split] = sorted(accepted)
    return chosen


def summary(chosen):
    out = {}
    for split, patches in chosen.items():
        counts = np.array([p[2:5] for p in patches], dtype=np.int64).sum(0)
        total = max(1, counts.sum())
        out[split] = {"patches": len(patches),
                      "patches_com_agua": sum(p[4] > 0 for p in patches),
                      "patches_com_veg_e_nao_veg": sum(p[2] > 0 and p[3] > 0 for p in patches),
                      "pixels": {"vegetacao": int(counts[0]), "nao_vegetacao": int(counts[1]),
                                 "agua": int(counts[2])},
                      "proporcao": {"vegetacao": round(float(counts[0] / total), 5),
                                    "nao_vegetacao": round(float(counts[1] / total), 5),
                                    "agua": round(float(counts[2] / total), 5)}}
    return out


def image_stats(image, chosen):
    rng = np.random.default_rng(SEED)
    train = chosen["treino"]
    take = rng.choice(len(train), min(len(train), 256), replace=False)
    sums = np.zeros(7, np.float64)
    sq = np.zeros(7, np.float64)
    n = 0
    for k, idx in enumerate(take, 1):
        y, x = train[int(idx)][:2]
        z = image.ReadAsArray(x, y, P, P).astype(np.float32)
        sums += z.sum((1, 2), dtype=np.float64)
        sq += np.square(z, dtype=np.float64).sum((1, 2))
        n += P * P
        if k % 64 == 0:
            print(f"[estatisticas] {k}/{len(take)}", flush=True)
    mean = sums / n
    std = np.sqrt(np.maximum(sq / n - mean * mean, 1e-8))
    return mean, std


def write_patch(path, array, gt, projection, mask=False):
    opts = ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=2" if mask else "PREDICTOR=3"]
    if not mask:
        opts.append("NBITS=16")  # Float16 armazenado por GDAL como Float32 + NBITS=16
    count = 1 if mask else 7
    dtype = gdal.GDT_Byte if mask else gdal.GDT_Float32
    ds = gdal.GetDriverByName("GTiff").Create(str(path), P, P, count, dtype, opts)
    ds.SetGeoTransform(gt)
    ds.SetProjection(projection)
    for i in range(count):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(array if mask else array[i])
        if mask:
            b.SetNoDataValue(0)
        else:
            b.SetDescription(BANDS[i])
    ds = None


def carregar_plano(caminho, image, mask, normalizacao=None):
    """Transforma um plano de posicoes no mesmo formato que select() devolve.

    O plano vem de selecionar_patches_divergentes.py e traz x, y e split por
    posicao. Aqui cada posicao e RECONFERIDA contra o mosaico e a mascara que
    serao realmente gravados -- o plano pode ter sido feito sobre uma grade
    reduzida ou sobre outra mascara, e so o que passa nesta conferencia entra.
    """
    plano = json.loads(Path(caminho).read_text(encoding="utf-8"))
    chosen = {s: [] for s in SPLITS}
    descartes = {"fora": 0, "banda_zero": 0, "pouco_rotulo": 0, "codigo": 0}
    posicoes = plano["posicoes"]
    for i, pos in enumerate(posicoes, 1):
        x, y, split = int(pos["x"]), int(pos["y"]), pos["split"]
        if split not in chosen:
            raise ValueError("split desconhecido no plano: %s" % split)
        if x < 0 or y < 0 or x + P > image.RasterXSize or y + P > image.RasterYSize:
            descartes["fora"] += 1
            continue
        z = image.ReadAsArray(x, y, P, P)
        if np.any(z == 0):            # zero em qualquer banda = nodata
            descartes["banda_zero"] += 1
            continue
        m = mask.ReadAsArray(x, y, P, P)
        if np.any((m != 0) & ~np.isin(m, [3, 15, 33])):
            descartes["codigo"] += 1
            continue
        vc = int((m == 3).sum())
        nc = int((m == 15).sum())
        ac = int((m == 33).sum())
        if vc + nc + ac < MIN_LABEL * P * P:
            descartes["pouco_rotulo"] += 1
            continue
        chosen[split].append((y, x, vc, nc, ac, "plano"))
        if i % 500 == 0:
            print("[plano] conferidas %d/%d" % (i, len(posicoes)), flush=True)
    for s in SPLITS:
        chosen[s] = sorted(chosen[s])
    print("[plano] %d posicoes -> %d aceitas | descartes: %s"
          % (len(posicoes), sum(len(v) for v in chosen.values()), descartes),
          flush=True)
    if not any(chosen.values()):
        raise ValueError("nenhuma posicao do plano sobreviveu a conferencia")
    return chosen, plano


def normalizacao_de(caminho):
    """Media e desvio de um receita.json ja existente.

    Reusar e obrigatorio ao ampliar um dataset: se os patches novos forem
    normalizados por estatistica propria, as duas metades ficam em escalas
    diferentes e o treino degrada sem erro nenhum.
    """
    r = json.loads(Path(caminho).read_text(encoding="utf-8"))
    n = r["normalizacao"]
    media = np.array([n["media"][b] for b in BANDS], np.float64)
    desvio = np.array([n["desvio"][b] for b in BANDS], np.float64)
    print("[normalizacao] reusada de %s" % caminho, flush=True)
    return media, desvio


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simular", action="store_true")
    parser.add_argument("--saida", type=Path,
                        default=ROOT / "datasets/spot5_jatai_v28_7b_v1v2")
    parser.add_argument("--posicoes", type=Path, default=None,
                        help="plano de selecionar_patches_divergentes.py. Com "
                             "ele, a amostragem v1+v2 e os alvos de cota sao "
                             "ignorados e so as posicoes do plano sao cortadas.")
    parser.add_argument("--mascara", type=Path, default=None,
                        help="mascara de rotulos alternativa (ex.: a "
                             "classificacao corrigida). Padrao: amostragem v1+v2.")
    parser.add_argument("--normalizacao", type=Path, default=None,
                        help="receita.json de onde reusar media/desvio. "
                             "Obrigatorio ao ampliar um dataset existente.")
    args = parser.parse_args()
    if args.posicoes and not args.normalizacao:
        parser.error("--posicoes exige --normalizacao: patches novos com "
                     "estatistica propria nao se misturam com os antigos")
    caminho_mascara = args.mascara or MASK
    image, old_mask = gdal.Open(str(IMAGE)), gdal.Open(str(caminho_mascara))
    if image is None or old_mask is None:
        raise FileNotFoundError("Mosaico ou mascara v1+v2 ausente")
    if image.RasterCount != 7:
        raise ValueError("Mosaico nao tem 7 bandas")
    gt = image.GetGeoTransform()
    bounds = (gt[0], gt[3] + gt[5] * image.RasterYSize,
              gt[0] + gt[1] * image.RasterXSize, gt[3])
    mask = gdal.Warp("", old_mask, format="VRT", dstSRS=image.GetProjection(),
                     outputBounds=bounds, width=image.RasterXSize,
                     height=image.RasterYSize, resampleAlg="near",
                     srcNodata=0, dstNodata=0)
    if mask is None:
        raise RuntimeError("Falhou a reprojecao da mascara")
    plano = None
    if args.posicoes:
        regions = []
        print(f"[grade] {image.RasterXSize}x{image.RasterYSize} | plano: {args.posicoes}",
              flush=True)
        chosen, plano = carregar_plano(args.posicoes, image, mask)
    else:
        regions = transform_regions(json.loads(OLD_REGIONS.read_text()), old_mask, image)
        print(f"[grade] {image.RasterXSize}x{image.RasterYSize} | {len(regions)} regioes", flush=True)
        pools = candidates(image, mask, regions)
        chosen = select(pools)
    distribution = summary(chosen)
    print(json.dumps(distribution, ensure_ascii=False, indent=2), flush=True)
    if args.simular:
        return
    output = args.saida.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Dataset nao vazio: {output}")
    for subdir in ("images", "masks", "splits"):
        (output / subdir).mkdir(parents=True, exist_ok=True)
    if args.normalizacao:
        mean, std = normalizacao_de(args.normalizacao)
    else:
        mean, std = image_stats(image, chosen)
    print("[normalizacao]", dict(zip(BANDS, zip(mean.round(4).tolist(), std.round(4).tolist()))), flush=True)
    rows = []
    for split in SPLITS:
        names = []
        for y, x, vc, nc, ac, unit in chosen[split]:
            name = f"jatai_{y:05d}_{x:05d}"
            z = image.ReadAsArray(x, y, P, P).astype(np.float32)
            if np.any(z == 0):
                raise ValueError(f"Banda sem cobertura em {name}")
            m = mask.ReadAsArray(x, y, P, P)
            if np.any((m != 0) & ~np.isin(m, [3, 15, 33])):
                raise ValueError(f"Codigo de classe inesperado em {name}")
            z = ((z - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
            if not np.isfinite(z).all() or np.max(np.abs(z)) >= 65504:
                raise ValueError(f"Valor nao finito/fora de FP16 em {name}")
            patch_gt = (gt[0] + x * gt[1], gt[1], 0, gt[3] + y * gt[5], 0, gt[5])
            write_patch(output / "images" / f"{name}.tif", z, patch_gt, image.GetProjection())
            write_patch(output / "masks" / f"{name}.tif", m, patch_gt, image.GetProjection(), True)
            n_label = max(1, int((m != 0).sum()))
            rows.append([name, "jatai", split, x, y, round(n_label / P**2, 4),
                         round(vc / P**2, 4), round(nc / P**2, 4),
                         round(ac / P**2, 4), 0])
            names.append(name)
            if len(rows) % 100 == 0:
                print(f"[gravacao] {len(rows)} patches", flush=True)
        (output / "splits" / f"{split}.txt").write_text("\n".join(names) + "\n")
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arquivo", "cena", "split", "x", "y", "frac_rotulado",
                         "frac_veg", "frac_nao_veg", "frac_agua", "frac_outros"])
        writer.writerows(rows)
    recipe = {"script": "Models/unet_cnn/tools/datasets/gerar_jatai_spot5_v1v2_7b.py",
              "gerado_em": dt.datetime.now().isoformat(timespec="seconds"),
              "bandas": BANDS, "mascara": "v1+v2; codigos 3/15/33, 0 sem rotulo",
              "fontes": {"imagem": str(IMAGE), "mascara": str(caminho_mascara),
                         "sha256_mascara": checksum(Path(caminho_mascara)),
                         # No modo --posicoes o split vem do plano, nao do
                         # arquivo de regioes -- que nem precisa existir.
                         "split_original": (None if args.posicoes
                                            else str(OLD_REGIONS)),
                         "sha256_split_original": (None if args.posicoes
                                                   else checksum(OLD_REGIONS)),
                         "plano": str(args.posicoes) if args.posicoes else None,
                         "sha256_plano": (checksum(args.posicoes)
                                          if args.posicoes else None),
                         "normalizacao_reusada_de": (str(args.normalizacao)
                                                     if args.normalizacao else None)},
              "parametros": {"patch": P, "stride": STEP, "min_rotulo": MIN_LABEL,
                             "plano_parametros": (plano.get("parametros")
                                                  if plano else None),
                             "min_valido": 1.0, "max_sobreposicao": MAX_OVERLAP,
                             "zona_morta_m": 320, "seed": SEED, "cota": TARGET,
                             "split_validacao": sorted(VAL), "split_teste": sorted(TEST),
                             "seleção": "agua_primeiro; veg_primeiro_treino_validacao; alvo_30pct_veg_teste",
                             "image_dtype": "float16"},
              "normalizacao": {"metodo": ("reusada:" + str(args.normalizacao)
                                          if args.normalizacao else
                                          "zscore_amostra_treino_256_patches"),
                                "media": dict(zip(BANDS, mean.tolist())),
                                "desvio": dict(zip(BANDS, std.tolist()))},
              "resultado": {"total_por_split": {s: distribution[s]["patches"] for s in SPLITS},
                            "classes_por_split": distribution}}
    (output / "receita.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    (output / "split_regioes.json").write_text(json.dumps(regions, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    print(f"OK: {len(rows)} patches em {output}", flush=True)


if __name__ == "__main__":
    main()
