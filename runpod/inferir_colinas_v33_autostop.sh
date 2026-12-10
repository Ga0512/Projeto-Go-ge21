#!/usr/bin/env bash
# Inferencia integral de Colinas SPOT5 com o checkpoint v33 e sete bandas.
# Uso (no WSL, a partir de Models/, dentro do Pod):
#   bash ../runpod/inferir_colinas_v33_autostop.sh
# O Pod baixa entradas do S3, publica classes.tif/classes.png/info.json e para.
set -Eeuo pipefail

POD_ID=${RUNPOD_POD_ID:?RUNPOD_POD_ID ausente}
VOLUME_ID=${RUNPOD_VOLUME_ID:-g643dn7nah}
DATACENTER=${RUNPOD_DATACENTER:-US-GA-2}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY="$ROOT/Data/.venv/bin/python"
RUN=unetpp_spot5_colinas_v33
RUN_KEY="Models/unet_cnn/runs/$RUN"
MAP_KEY="$RUN_KEY/cena_colinas_do_sul"
MAP_DIR="$ROOT/$MAP_KEY"
PAN=Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif
GLCM=Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s_glcm_v26.tif
RUG=Data/dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s_rugosidade_v26.tif
FUSION=Data/dados/spot5/colinas_do_sul/fusion
VRT="$FUSION/spot5_colinas_7bandas_ndvi_variational.vrt"
RECIPE=Data/dados/datasets/spot5_colinas_v33_7b_fusion/receita.json
MANIFEST=Data/dados/datasets/spot5_colinas_v33_7b_fusion/manifest.csv
MODEL="$RUN_KEY/modelo_melhor.pth"

mkdir -p "$MAP_DIR"
exec > >(tee -a "$MAP_DIR/dispatch.log") 2>&1

stop_pod() {
    python3 - "$POD_ID" <<'PY'
import json
from pathlib import Path
import sys
import time
import tomllib
from urllib.request import Request, urlopen

pod = sys.argv[1]
config = tomllib.loads((Path.home() / '.runpod' / 'config.toml').read_text())
key = config.get('default', {}).get('api_key')
if not key:
    raise RuntimeError('API key do RunPod ausente')
for attempt in range(4):
    req = Request(f'https://api.runpod.io/v2/pods/{pod}/action',
                  data=json.dumps({'action': 'stop'}).encode(),
                  headers={'Authorization': f'Bearer {key}',
                           'Content-Type': 'application/json'}, method='POST')
    try:
        with urlopen(req, timeout=20) as response:
            print(f'[autostop] HTTP {response.status}', flush=True)
        break
    except Exception as exc:
        if attempt == 3:
            raise
        print(f'[autostop] tentativa {attempt + 1}: {exc}', flush=True)
        time.sleep(5)
PY
}

finish() {
    status=$?
    trap - EXIT
    echo "[fim] codigo=$status; $(date -u +%FT%TZ)"
    "$PY" "$ROOT/runpod/subir.py" "$MAP_DIR/dispatch.log" \
        --para "$MAP_KEY/dispatch.log" --volume "$VOLUME_ID" \
        --datacenter "$DATACENTER" --forcar || true
    stop_pod || echo '[autostop] FALHOU; parar o Pod pela API'
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT TERM

echo "[inicio] $(date -u +%FT%TZ) pod=$POD_ID"
cd "$ROOT/Models"

# A imagem RunPod contem torch/CUDA; o pod usado no treino pode ter a venv pronta.
if [[ ! -x "$PY" ]]; then
    mkdir -p "$(dirname "$PY")"
    printf '#!/bin/sh\nexec python "$@"\n' > "$PY"
    chmod +x "$PY"
fi
if ! command -v gdal-config >/dev/null || ! "$PY" -c 'from osgeo import gdal' >/dev/null 2>&1; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
        gdal-bin libgdal-dev python3-gdal python3-venv
fi
python -m pip install --disable-pip-version-check -q \
    'numpy==1.26.4' boto3 timm rasterio scipy matplotlib
if ! "$PY" -c 'from osgeo import gdal' >/dev/null 2>&1; then
    python -m pip install --disable-pip-version-check -q \
        --no-build-isolation "GDAL==$(gdal-config --version)"
fi
"$PY" - <<'PY'
import sys
sys.path.insert(0, 'unet_cnn')
import ambiente
import torch
from osgeo import gdal
assert torch.cuda.is_available(), 'GPU indisponivel'
assert gdal.GetDriverByName('MEM').Create('', 2, 2, 1, gdal.GDT_Byte).ReadAsArray().shape == (2, 2)
print('[ambiente]', torch.cuda.get_device_name(0), 'GDAL', gdal.VersionInfo(), flush=True)
PY

for key in "$RECIPE" "$MANIFEST" "$MODEL" "$PAN" "$GLCM" "$RUG" "$VRT" \
  "$FUSION/ndvi_median_pan_variational_2p5m.tif" \
  "$FUSION/ndvi_min_pan_variational_2p5m.tif" \
  "$FUSION/ndvi_max_pan_variational_2p5m.tif" \
  "$FUSION/ndvi_std_pan_variational_2p5m.tif"; do
    echo "[s3] baixando $key"
    "$PY" "$ROOT/runpod/subir.py" "$key" --baixar \
        --para "$ROOT/$key" --volume "$VOLUME_ID" --datacenter "$DATACENTER"
done

echo '[infer] piloto de um ladrilho'
"$PY" -u unet_cnn/inferencia_cena.py \
    --modelo "unet_cnn/runs/$RUN/modelo_melhor.pth" \
    --dataset "../Data/dados/datasets/spot5_colinas_v33_7b_fusion" \
    --imagem "../$PAN" --cena colinas_do_sul --texturas _v26 \
    --stack-fusionado "../$VRT" --ladrilho 4096 --overlap 256 \
    --passo 128 --lote 64 --ate 12288 --ate-col 8192

echo '[infer] cena inteira; retoma o ladrilho piloto'
"$PY" -u unet_cnn/inferencia_cena.py \
    --modelo "unet_cnn/runs/$RUN/modelo_melhor.pth" \
    --dataset "../Data/dados/datasets/spot5_colinas_v33_7b_fusion" \
    --imagem "../$PAN" --cena colinas_do_sul --texturas _v26 \
    --stack-fusionado "../$VRT" --ladrilho 4096 --overlap 256 \
    --passo 128 --lote 64

"$PY" unet_cnn/gerar_previa.py --imagem "unet_cnn/runs/$RUN/cena_colinas_do_sul/classes.tif" \
    --saida "unet_cnn/runs/$RUN/cena_colinas_do_sul/classes.png" --largura 4096

for name in classes.tif classes.png info.json; do
    "$PY" "$ROOT/runpod/subir.py" "$MAP_DIR/$name" \
        --para "$MAP_KEY/$name" --volume "$VOLUME_ID" \
        --datacenter "$DATACENTER" --forcar
done
echo '[concluido] cena inteira e previa no S3'
