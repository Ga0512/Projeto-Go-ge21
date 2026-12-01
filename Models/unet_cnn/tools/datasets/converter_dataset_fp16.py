#!/usr/bin/env python3
"""Converte imagens de um dataset de patches para Float16 em GeoTIFF.

Processa um patch por vez, valida a leitura e substitui o arquivo somente
depois da verificacao. Pode ser retomado: patches com NBITS=16 sao pulados.
Mascaras, manifest e splits nao sao alterados. A receita registra o formato
somente quando todos os patches estiverem convertidos.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/converter_dataset_fp16.py \
    --dataset ../Data/dados/datasets/spot5_jatai_v27 \
              ../Data/dados/datasets/wv_jatai_v4
  # Piloto: converte um patch; depois execute sem --limite para concluir.
  ../Data/.venv/bin/python -u unet_cnn/tools/datasets/converter_dataset_fp16.py \
    --dataset ../Data/dados/datasets/spot5_jatai_v27 --limite 1
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import datetime
import json
import os
from pathlib import Path
import time

import ambiente  # noqa: F401: configurar caches antes das bibliotecas de dados
import numpy as np
from osgeo import gdal


gdal.UseExceptions()
OPCOES = ["TILED=YES", "COMPRESS=DEFLATE", "PREDICTOR=3",
          "NBITS=16", "BIGTIFF=IF_SAFER", "NUM_THREADS=2"]


def meia_precisao(ds):
    return ds.GetRasterBand(1).GetMetadataItem("NBITS", "IMAGE_STRUCTURE") == "16"


def converter_patch(caminho):
    temporario = caminho.with_suffix(".fp16.tmp.tif")
    temporario.unlink(missing_ok=True)
    origem = gdal.Open(str(caminho))
    if origem is None or origem.RasterCount != 7:
        raise ValueError("patch sem sete bandas: " + str(caminho))
    if meia_precisao(origem):
        origem = None
        return 0, 0, 0.0, False
    if any(origem.GetRasterBand(i).DataType != gdal.GDT_Float32
           for i in range(1, 8)):
        raise ValueError("patch nao esta em Float32: " + str(caminho))

    antes = caminho.stat().st_size
    try:
        copia = gdal.GetDriverByName("GTiff").CreateCopy(
            str(temporario), origem, strict=1, options=OPCOES)
        if copia is None:
            raise RuntimeError("GDAL nao gravou: " + str(temporario))
        copia.FlushCache()
        copia = None
        copia = gdal.Open(str(temporario))
        if (not meia_precisao(copia) or copia.RasterCount != origem.RasterCount
                or (copia.RasterXSize, copia.RasterYSize) !=
                (origem.RasterXSize, origem.RasterYSize)
                or copia.GetGeoTransform() != origem.GetGeoTransform()
                or copia.GetProjection() != origem.GetProjection()
                or [copia.GetRasterBand(i).GetDescription() for i in range(1, 8)] !=
                [origem.GetRasterBand(i).GetDescription() for i in range(1, 8)]):
            raise ValueError("metadados diferentes apos conversao: " + str(caminho))
        bruto, reduzido = origem.ReadAsArray(), copia.ReadAsArray()
        if not np.isfinite(bruto).all() or not np.isfinite(reduzido).all():
            raise ValueError("valor nao finito: " + str(caminho))
        erro = np.abs(bruto - reduzido)
        if not np.all(erro <= 0.001 + 0.001 * np.abs(bruto)):
            raise ValueError("erro de quantizacao acima do esperado: " + str(caminho))
        maior_erro = float(erro.max())
        copia = origem = None
        depois = temporario.stat().st_size
        os.replace(temporario, caminho)
        return antes, depois, maior_erro, True
    finally:
        copia = origem = None
        temporario.unlink(missing_ok=True)


def converter_dataset(pasta, limite):
    pasta = pasta.resolve()
    receita_path = pasta / "receita.json"
    if not receita_path.is_file():
        raise FileNotFoundError(receita_path)
    receita = json.loads(receita_path.read_text(encoding="utf-8"))
    if len(receita.get("bandas", [])) != 7:
        raise ValueError("dataset nao possui sete bandas: " + str(pasta))
    imagens = sorted(p for p in (pasta / "images").glob("*.tif")
                     if not p.name.endswith(".fp16.tmp.tif"))
    esperado = sum(receita["resultado"]["total_por_split"].values())
    if len(imagens) != esperado:
        raise ValueError("quantidade de imagens difere da receita: %d != %d" %
                         (len(imagens), esperado))
    print("[dataset] %s | %d patches" % (pasta.name, len(imagens)), flush=True)
    inicio = time.monotonic()
    convertidos = pulados = antes = depois = 0
    maior_erro = 0.0
    for i, imagem in enumerate(imagens[:limite] if limite else imagens, 1):
        a, d, erro, mudou = converter_patch(imagem)
        antes += a
        depois += d
        maior_erro = max(maior_erro, erro)
        convertidos += int(mudou)
        pulados += int(not mudou)
        if i % 100 == 0 or i == min(limite or len(imagens), len(imagens)):
            print("[%s] %d/%d | convertidos %d | ja FP16 %d | %.0fs" %
                  (pasta.name, i, len(imagens), convertidos, pulados,
                   time.monotonic() - inicio), flush=True)
    if limite and limite < len(imagens):
        return

    receita["image_dtype"] = "float16"
    receita["conversao_fp16"] = {
        "data": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "Models/unet_cnn/tools/datasets/converter_dataset_fp16.py",
        "patches": len(imagens),
        "convertidos_nesta_execucao": convertidos,
        "maior_erro_absoluto_nesta_execucao": maior_erro,
        "bytes_antes_nesta_execucao": antes,
        "bytes_depois_nesta_execucao": depois,
    }
    temp_receita = receita_path.with_suffix(".json.tmp")
    temp_receita.write_text(json.dumps(receita, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    os.replace(temp_receita, receita_path)
    print("[pronto] %s | %d/%d em FP16" %
          (pasta.name, len(imagens), len(imagens)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", nargs="+", type=Path, required=True)
    ap.add_argument("--limite", type=int, default=0,
                    help="converte somente os primeiros N patches (piloto)")
    args = ap.parse_args()
    if args.limite < 0:
        ap.error("--limite nao pode ser negativo")
    for pasta in args.dataset:
        converter_dataset(pasta, args.limite)


if __name__ == "__main__":
    main()
