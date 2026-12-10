#!/usr/bin/env python3
"""Acrescenta NDVI temporal (4 bandas) a um dataset de patches de 3 bandas.

Reusa a reprojeção, escala e normalização da inferencia_cena.py. Mantém
exatamente as imagens PAN/texturas, máscaras e splits do dataset original.
É retomável: imagens completas de 7 bandas são puladas na próxima execução.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/montar_ndvi_temporal.py \
    --origem ../Data/dados/datasets/spot5_jatai_v24 \
    --saida ../Data/dados/datasets/spot5_jatai_v27 \
    --ndvi ../Data/dados/spot5/jatai/original/NDVI_Temporal_Landsat5_Jatai_2007_2008.tif

  # --image-dtype float16 grava os patches em meia precisao (GeoTIFF NBITS=16).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import ambiente  # noqa: F401: configurar caches antes de GDAL/numpy
import numpy as np
from osgeo import gdal

from ndvi_temporal import ler_ndvi_temporal, preparar_ndvi_temporal


NOMES = ["NDVI_median", "NDVI_min", "NDVI_max", "NDVI_stdDev"]
gdal.UseExceptions()


def imagem_pronta(caminho, largura, altura, image_dtype):
    if not caminho.is_file():
        return False
    try:
        ds = gdal.Open(str(caminho))
        ok = ds is not None and ds.RasterCount == 7 and (
            largura is None or (ds.RasterXSize, ds.RasterYSize) == (largura, altura))
        if ok:
            is_half = ds.GetRasterBand(1).GetMetadataItem("NBITS", "IMAGE_STRUCTURE") == "16"
            ok = is_half == (image_dtype == "float16")
        ds = None
        return ok
    except RuntimeError:
        return False


def copiar_arvore(origem, destino):
    for arquivo in origem.rglob("*"):
        if not arquivo.is_file():
            continue
        alvo = destino / arquivo.relative_to(origem)
        alvo.parent.mkdir(parents=True, exist_ok=True)
        if not alvo.is_file() or alvo.stat().st_size != arquivo.stat().st_size:
            shutil.copy2(arquivo, alvo)


def sha256(caminho):
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origem", required=True, type=Path)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--ndvi", required=True, type=Path)
    ap.add_argument("--ndvi-cache", type=Path,
                    help="cópia temporária no disco interno do WSL para leituras aleatórias")
    ap.add_argument("--reusar-7b", type=Path,
                    help="dataset anterior de sete bandas, com mesma cena e mesma fonte NDVI")
    ap.add_argument("--limite", type=int, default=0, help="gera só N imagens para inspeção")
    ap.add_argument("--image-dtype", choices=("float32", "float16"), default="float32",
                    help="armazenamento dos patches; float16 usa GeoTIFF NBITS=16")
    a = ap.parse_args()
    origem, saida, ndvi = a.origem.resolve(), a.saida.resolve(), a.ndvi.resolve()
    if origem == saida:
        ap.error("origem e saída devem ser pastas diferentes")
    if not ndvi.is_file():
        ap.error("NDVI não encontrado: " + str(ndvi))
    fonte_leitura = ndvi
    hash_ndvi = None
    if a.ndvi_cache:
        cache = a.ndvi_cache.resolve()
        if not cache.is_file() or cache.stat().st_size != ndvi.stat().st_size:
            cache.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ndvi, cache)
        hash_ndvi = sha256(ndvi)
        if sha256(cache) != hash_ndvi:
            raise ValueError("cópia NDVI no cache difere do original")
        fonte_leitura = cache
        print("[cache] NDVI idêntico ao original: " + str(cache), flush=True)
    receita = json.loads((origem / "receita.json").read_text(encoding="utf-8"))
    if receita["bandas"] != ["PAN", "GLCM_Entropia", "Rugosidade_STD_Gradiente"]:
        ap.error("a origem precisa ter as três bandas PAN/GLCM/rugosidade")

    reuso = a.reusar_7b.resolve() if a.reusar_7b else None
    if reuso:
        anterior = json.loads((reuso / "receita.json").read_text(encoding="utf-8"))
        if anterior["bandas"] != receita["bandas"] + NOMES:
            ap.error("dataset de reuso precisa ter as mesmas sete bandas")
        if anterior.get("image_dtype", "float32") != a.image_dtype:
            ap.error("dataset de reuso usa outra precisao de imagem")
        if anterior["derivado_de"]["sha256_ndvi"] != sha256(ndvi):
            ap.error("dataset de reuso usa outro NDVI")
        if anterior["cenas"] != receita["cenas"]:
            ap.error("dataset de reuso usa outras cenas")
        for nome_cena, info in receita["resultado"]["por_cena"].items():
            if (info["estatisticas"] !=
                    anterior["resultado"]["por_cena"][nome_cena]["estatisticas"]):
                ap.error("dataset de reuso usa outra normalizacao da PAN/texturas")

    nomes = sorted((origem / "images").glob("*.tif"))
    if not nomes:
        ap.error("origem sem imagens")
    alvo_imagens = saida / "images"
    alvo_imagens.mkdir(parents=True, exist_ok=True)
    src, vrts, estatisticas = preparar_ndvi_temporal(str(fonte_leitura))
    print("[ndvi] " + ", ".join("%s %.5f/%.5f" % (nome, *est)
                               for nome, est in zip(NOMES, estatisticas)), flush=True)

    t0, vazios, novos, reusados = time.monotonic(), 0, 0, 0
    processar = nomes[:a.limite] if a.limite else nomes
    for i, imagem in enumerate(processar, 1):
        destino = alvo_imagens / imagem.name
        # O nome final só aparece depois de os.replace de um TIFF completo.
        # Evita descomprimir 7 bandas de todos os patches já concluídos ao retomar.
        if destino.is_file() and not a.limite:
            if imagem_pronta(destino, None, None, a.image_dtype):
                continue
            raise ValueError("imagem existente incompleta ou com outra precisao: " + str(destino))
        anterior_img = reuso / "images" / imagem.name if reuso else None
        if anterior_img and anterior_img.is_file() and not destino.exists():
            os.link(anterior_img, destino)
            reusados += 1
            if i % 100 == 0:
                print("%d/%d | novos %d | reutilizados %d | %.0fs" %
                      (i, len(processar), novos, reusados, time.monotonic() - t0),
                      flush=True)
            continue
        entrada = gdal.Open(str(imagem))
        if entrada.RasterCount != 3:
            raise ValueError("patch sem 3 bandas: " + str(imagem))
        w, h = entrada.RasterXSize, entrada.RasterYSize
        if imagem_pronta(destino, w, h, a.image_dtype):
            pronto = gdal.Open(str(destino))
            if a.limite:
                esperado = ler_ndvi_temporal(vrts, estatisticas,
                                               entrada.GetProjection(),
                                               entrada.GetGeoTransform(), 0, 0, w, h)
                igual = np.array_equal if a.image_dtype == "float32" else (
                    lambda x, y: np.allclose(x, y, atol=0.01))
                if (not igual(pronto.ReadAsArray()[:3], entrada.ReadAsArray())
                        or not igual(pronto.ReadAsArray()[3:], esperado)
                        or pronto.GetGeoTransform() != entrada.GetGeoTransform()
                        or pronto.GetProjection() != entrada.GetProjection()):
                    raise ValueError("piloto diferente da origem/inferência: " + str(destino))
            pronto = None
            entrada = None
            continue
        dados = entrada.ReadAsArray().astype(np.float32)
        extras = ler_ndvi_temporal(vrts, estatisticas, entrada.GetProjection(),
                                   entrada.GetGeoTransform(), 0, 0, w, h)
        if not np.isfinite(extras).all():
            raise ValueError("NDVI não finito: " + str(imagem))
        vazios += int(not np.any(extras))
        temp = destino.with_suffix(".tmp.tif")
        temp.unlink(missing_ok=True)
        d = gdal.GetDriverByName("GTiff").Create(
            str(temp), w, h, 7, gdal.GDT_Float32,
            options=["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3",
                     "BIGTIFF=IF_SAFER", "NUM_THREADS=2"]
            + (["NBITS=16"] if a.image_dtype == "float16" else []))
        d.SetGeoTransform(entrada.GetGeoTransform())
        d.SetProjection(entrada.GetProjection())
        for k, arr in enumerate(np.concatenate([dados, extras])):
            b = d.GetRasterBand(k + 1)
            b.WriteArray(arr)
            b.SetDescription((receita["bandas"] + NOMES)[k])
        d.FlushCache()
        d = None
        entrada = None
        os.replace(temp, destino)
        novos += 1
        if i % 100 == 0 or i == len(processar):
            print("%d/%d | novos %d | reutilizados %d | sem NDVI entre novos %d | %.0fs" %
                  (i, len(processar), novos, reusados, vazios, time.monotonic() - t0),
                  flush=True)
    src, vrts = None, None
    if a.limite:
        print("[piloto] imagens geradas; rode sem --limite para completar", flush=True)
        return

    if len(list(alvo_imagens.glob("*.tif"))) != len(nomes):
        raise RuntimeError("número de imagens diferente da origem")
    for pasta in ("masks", "splits", "visualizacao"):
        if (origem / pasta).is_dir():
            copiar_arvore(origem / pasta, saida / pasta)
    shutil.copy2(origem / "manifest.csv", saida / "manifest.csv")
    receita["bandas"] = receita["bandas"] + NOMES
    receita["image_dtype"] = a.image_dtype
    receita["derivado_de"] = {
        "dataset": origem.name,
        "bandas_extra": NOMES,
        "fonte_ndvi": os.path.relpath(ndvi, origem.parent.parent.parent),
        "sha256_ndvi": hash_ndvi or sha256(ndvi),
        "normalizacao": "mesmas funções de unet_cnn/inferencia_cena.py",
        "media_desvio_ndvi": {nome: {"media": est[0], "desvio": est[1]}
                              for nome, est in zip(NOMES, estatisticas)},
        "patches_e_splits": "idênticos ao dataset de origem",
        "reutilizado_7b_de": {"dataset": reuso.name, "patches": reusados}
        if reuso else None,
    }
    temp_receita = saida / "receita.json.tmp"
    temp_receita.write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    os.replace(temp_receita, saida / "receita.json")
    print("[pronto] %d patches, %d novos, %d reutilizados, %d sem NDVI entre novos; %.0fs" %
          (len(nomes), novos, reusados, vazios, time.monotonic() - t0), flush=True)


if __name__ == "__main__":
    main()
