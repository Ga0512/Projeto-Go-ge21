#!/usr/bin/env bash
# Prepara um Pod cru para rodar o projeto e executa a rodada pedida.
#
# POR QUE EXISTE. As imagens do RunPod nao trazem GDAL, e a imagem do OSGeo
# nao traz torch. Aqui o venv e criado com --system-site-packages, herdando o
# GDAL 3.8.4 da imagem e instalando torch por cima -- as mesmas versoes do
# Dockerfile, para o treino no Pod ser comparavel com o local.
#
# Uso no --cmd do Pod (a imagem precisa ser ghcr.io/osgeo/gdal:ubuntu-small-3.8.4):
#   bash -lc 'apt-get update -qq && apt-get install -y -qq git >/dev/null &&
#             git clone -q --depth 1 https://github.com/Ga0512/Projeto-Go-ge21.git /workspace/projeto-go &&
#             bash /workspace/projeto-go/runpod/bootstrap_pod.sh --dataset X --nome Y --cena jatai ...'
#
# Tudo o que vier depois dos argumentos proprios e repassado inteiro ao
# rodada_unet_s3_autostop.sh, que baixa do volume, treina, avalia, sobe o
# resultado e desliga o Pod.
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

echo "[bootstrap] $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'sem GPU')"
apt-get update -qq
apt-get install -y -qq python3-pip python3-venv git >/dev/null
git -C "$R" log --oneline -1

if [ ! -x "$R/Data/.venv/bin/python" ]; then
    echo "[bootstrap] criando o venv (GDAL herdado do sistema)"
    python3 -m venv --system-site-packages "$R/Data/.venv"
    # requisitos_pod.txt tem as versoes copiadas do requirements.txt da raiz;
    # listar pacote a pacote aqui ja fez treinos morrerem por falta de rasterio
    # e de skimage depois de baixar o dataset inteiro
    "$R/Data/.venv/bin/pip" install -q --no-cache-dir -r "$R/runpod/requisitos_pod.txt"
    "$R/Data/.venv/bin/pip" install -q --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu130 "torch==2.13.0"
fi
"$R/Data/.venv/bin/python" -c "import torch, numpy; from osgeo import gdal; \
print('[bootstrap] torch', torch.__version__, '| cuda', torch.cuda.is_available(), \
      '| numpy', numpy.__version__, '| GDAL', gdal.__version__)"

cd "$R/Models"
# --apenas-preparar deixa o ambiente pronto e sai, para quem vai rodar varias
# rodadas no mesmo Pod: o autostop desliga a maquina ao fim de CADA rodada e
# mataria o Pod depois da primeira.
if [ "${1:-}" = "--apenas-preparar" ]; then
    echo "[bootstrap] ambiente pronto"
    exit 0
fi
echo "[bootstrap] rodada: $*"
exec bash "$R/runpod/rodada_unet_s3_autostop.sh" "$@"
