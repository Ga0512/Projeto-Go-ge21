#!/usr/bin/env python3
"""Roda os scripts do projeto numa GPU do RunPod, sem alterá-los.

A IDEIA. `train.py`, `avaliar.py` e `inferencia_cena.py` não sabem que existe
RunPod e continuam rodando localmente como sempre. Este arquivo é só uma casca:
ele provisiona uma GPU, chama o MESMO script lá dentro com os MESMOS argumentos,
e devolve o resultado. Nada é duplicado, nada precisa ser mantido em dois
lugares.

    local:    ../Data/.venv/bin/python unet_cnn/train.py --nome X --dataset Y
    runpod:   python runpod/jobs.py treinar --nome X --dataset Y

O VOLUME espelha o repositório, então os caminhos relativos dos scripts
(`../Data/dados/...` a partir de `Models/`) continuam valendo sem alteração:

    /vol/Models/...          código
    /vol/Data/dados/...      datasets e rasters

Cada `@app.task` é um pod efêmero: provisiona, roda até terminar, destrói. Não
há timeout documentado para tasks, então um treino de horas cabe -- mas a conta
corre enquanto roda.

Uso (a partir da raiz do repositório):

    python runpod/jobs.py ambiente          # confere GDAL/torch na GPU remota
    python runpod/jobs.py treinar  --nome unetpp_wv_v4 --dataset wv_jatai_v4 \\
                                   --base 32 --lote 16 --epocas 20
    python runpod/jobs.py avaliar  --nome unetpp_wv_v4 --dataset wv_jatai_v4
    python runpod/jobs.py inferir  --nome unetpp_wv_v4 \\
                                   --imagem Data/dados/wv1/jatai/jatai_vantor_4674.tif \\
                                   --texturas _wv2 --dataset wv_jatai_v4

Antes da primeira vez, ver runpod/LEIAME.md.
"""
import argparse
import os
import sys

import runpod
from runpod import App, NetworkVolume

# ---------------------------------------------------------------- configuração
VOLUME = os.environ.get("RUNPOD_VOLUME", "projeto-go")
GPU = os.environ.get("RUNPOD_GPU", "AMPERE_16")
MONTAGEM = "/vol"

app = App("projeto-go")
volume = NetworkVolume(VOLUME, create=False)

# GDAL não é pacote pip comum: vem do sistema. Se isto falhar no `ambiente`,
# o caminho alternativo é a imagem Docker do repositório (ver Dockerfile).
COMUM = dict(
    gpu=GPU,
    mounts={MONTAGEM: volume},
    container_disk_gb=60,
    system_dependencies=["gdal-bin", "libgdal-dev", "python3-gdal"],
    dependencies=["numpy", "torch", "timm", "matplotlib", "scipy", "GDAL==3.8.4"],
    env={"PYTHONPATH": "/usr/lib/python3/dist-packages"},
)
if os.environ.get("RUNPOD_IMAGE"):
    # Imagem pronta: testar o ambiente sem reinstalar torch/GDAL por cima dela.
    COMUM.update(image=os.environ["RUNPOD_IMAGE"],
                 system_dependencies=[], dependencies=[], env={})


def _rodar(script, args):
    """Executa um script do projeto no pod, com o cwd que ele espera."""
    import subprocess

    base = os.path.join(MONTAGEM, "Models")
    cmd = [sys.executable, "-u", os.path.join(base, script)] + [str(a) for a in args]
    print("[pod] " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=base)
    if p.returncode != 0:
        raise RuntimeError("%s saiu com codigo %d" % (script, p.returncode))


def _relatorio(nome):
    """Métricas do run, se existirem -- é o que volta para quem chamou."""
    import json

    for arq in ("relatorio.json", "relatorio_completo.json"):
        p = os.path.join(MONTAGEM, "Models", "unet_cnn", "runs", nome, arq)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            t = d.get("teste", {}).get("interior")
            if t:
                return {"run": nome, "oa": t["oa"], "miou": t["miou"], "iou": t["iou"]}
    return {"run": nome, "aviso": "sem relatorio.json (treino interrompido?)"}


# -------------------------------------------------------------------- as tasks
@app.task(**COMUM)
def ambiente():
    """Confere se a GPU remota tem tudo que os scripts precisam.

    Rode isto ANTES de subir dezenas de GB: se o GDAL não vier pelo
    system_dependencies, é melhor descobrir agora e partir para a imagem Docker.
    """
    import subprocess

    out = {
        "pythonpath": os.environ.get("PYTHONPATH"),
        "sys_path": sys.path,
        "osgeo_sistema": os.path.isdir("/usr/lib/python3/dist-packages/osgeo"),
        "gdal_bin": subprocess.run(["which", "gdalinfo"], capture_output=True, text=True).stdout.strip(),
    }
    try:
        import torch

        out["torch"] = torch.__version__
        out["cuda"] = torch.cuda.is_available()
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) \
            if torch.cuda.is_available() else None
    except Exception as e:
        out["torch_erro"] = str(e)
    try:
        from osgeo import gdal

        out["gdal"] = gdal.__version__
    except Exception as e:
        out["gdal_erro"] = str(e)
    out["volume_montado"] = os.path.isdir(MONTAGEM)
    if out["volume_montado"]:
        out["volume_conteudo"] = sorted(os.listdir(MONTAGEM))[:10]
        out["df"] = subprocess.run(["df", "-h", MONTAGEM], capture_output=True,
                                   text=True).stdout.strip().splitlines()[-1]
    return out


@app.task(**COMUM)
def treinar(nome, dataset, extras):
    _rodar("unet_cnn/train.py",
           ["--nome", nome, "--dataset", "../Data/dados/datasets/" + dataset,
            "--dados-na-ram"] + list(extras))
    return _relatorio(nome)


@app.task(**COMUM)
def avaliar(nome, dataset, extras):
    _rodar("unet_cnn/avaliar.py",
           ["--nome", nome, "--dataset", "../Data/dados/datasets/" + dataset] + list(extras))
    return _relatorio(nome)


@app.task(**COMUM)
def inferir(nome, imagem, dataset, extras):
    """Mapa da cena inteira. A saída fica no volume, em runs/<nome>/cena_<cena>/."""
    _rodar("unet_cnn/inferencia_cena.py",
           ["--modelo", "unet_cnn/runs/%s/modelo_melhor.pth" % nome,
            "--imagem", os.path.join(MONTAGEM, imagem),
            "--dataset", "../Data/dados/datasets/" + dataset] + list(extras))
    return {"run": nome, "saida": "runs/%s/cena_*/classes.tif (no volume)" % nome}


# ------------------------------------------------------------------- entrada
# O `rp flash dev --once` e quem chama o local_entrypoint, e os argumentos da
# linha de comando pertencem ao `rp`, nao a este script. Por isso o job e seus
# parametros vem pelo AMBIENTE -- quem monta isso e o runpod/rodar.py.
def _env(k, padrao=""):
    return os.environ.get(k, padrao)


@runpod.local_entrypoint
def main():
    import json

    cmd = _env("RP_CMD", "ambiente")
    nome = _env("RP_NOME")
    dataset = _env("RP_DATASET")
    extras = _env("RP_EXTRAS").split() if _env("RP_EXTRAS") else []

    print("[local] job=%s nome=%s dataset=%s extras=%s"
          % (cmd, nome or "-", dataset or "-", " ".join(extras) or "-"), flush=True)

    if cmd == "ambiente":
        r = ambiente.remote()
    elif cmd == "treinar":
        r = treinar.remote(nome, dataset, extras)
    elif cmd == "avaliar":
        r = avaliar.remote(nome, dataset, extras)
    elif cmd == "inferir":
        r = inferir.remote(nome, _env("RP_IMAGEM"), dataset, extras)
    else:
        raise SystemExit("RP_CMD desconhecido: %s" % cmd)

    print(json.dumps(r, indent=2, ensure_ascii=False))
