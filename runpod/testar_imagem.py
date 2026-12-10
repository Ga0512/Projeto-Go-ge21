#!/usr/bin/env python3
"""Testa apenas a imagem CUDA/GDAL no operador RunPod.

Uso (no WSL, a partir de Models/):
    ../Data/.venv/bin/rp flash dev ../runpod/testar_imagem.py --once
"""
import json
import subprocess
import sys

import runpod
from runpod import App

app = App("teste-imagem-gdal")


@app.task(gpu="4090", image="dockagile/pygile-plus:latest", container_disk_gb=50)
def conferir():
    """Verifica os dois Pythons sem instalar pacotes nem acessar arquivos."""
    resultado = {}
    codigo = (
        "import json, sys; "
        "from osgeo import gdal; "
        "import torch; "
        "print(json.dumps({'python':sys.executable,'gdal':gdal.VersionInfo(),"
        "'torch':torch.__version__,'cuda':torch.cuda.is_available(),"
        "'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))"
    )
    for nome, python in (("operador", sys.executable),
                         ("pygile", "/opt/conda/envs/pygile/bin/python")):
        p = subprocess.run([python, "-c", codigo], capture_output=True, text=True)
        resultado[nome] = {"codigo": p.returncode,
                           "saida": p.stdout.strip()[-1000:],
                           "erro": p.stderr.strip()[-1000:]}
    return resultado


@runpod.local_entrypoint
def main():
    print(json.dumps(conferir.remote(), indent=2, ensure_ascii=False), flush=True)
