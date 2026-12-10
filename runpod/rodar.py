#!/usr/bin/env python3
"""Lança um job no RunPod com a linha de comando que você já conhece.

POR QUE ESTE ARQUIVO EXISTE. Quem executa o `@runpod.local_entrypoint` do
`jobs.py` é o CLI `rp flash dev --once`, e os argumentos da linha de comando
pertencem ao `rp`, não ao nosso script. Então este lançador traduz: recebe os
argumentos como sempre, põe no ambiente, e chama o `rp`.

    local:   ../Data/.venv/bin/python unet_cnn/train.py --nome X --dataset Y --base 32
    runpod:  python runpod/rodar.py treinar --nome X --dataset Y --base 32

Qualquer argumento que não seja `--nome`, `--dataset` ou `--imagem` é repassado
INTEIRO ao script do projeto, então tudo que funciona local funciona aqui.

Uso (a partir da raiz do repositório):

    python runpod/rodar.py ambiente
    python runpod/rodar.py treinar --nome unetpp_wv_v4 --dataset wv_jatai_v4 \\
                                   --base 32 --lote 16 --epocas 20
    python runpod/rodar.py avaliar --nome unetpp_wv_v4 --dataset wv_jatai_v4
    python runpod/rodar.py inferir --nome unetpp_wv_v4 --dataset wv_jatai_v4 \\
                                   --imagem Data/dados/wv1/jatai/jatai_vantor_4674.tif \\
                                   --texturas _wv2 --ladrilho 4096

Antes da primeira vez, ver runpod/LEIAME.md.
"""
import os
import shutil
import subprocess
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
JOBS = ("ambiente", "treinar", "avaliar", "inferir")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in JOBS:
        sys.exit("uso: rodar.py {%s} [--nome X] [--dataset Y] [outros args]"
                 % "|".join(JOBS))

    cmd, resto = sys.argv[1], sys.argv[2:]

    # separa o que este lançador consome do que vai inteiro para o script
    nome = dataset = imagem = None
    extras = []
    i = 0
    while i < len(resto):
        a = resto[i]
        if a == "--nome" and i + 1 < len(resto):
            nome = resto[i + 1]; i += 2
        elif a == "--dataset" and i + 1 < len(resto):
            dataset = resto[i + 1]; i += 2
        elif a == "--imagem" and i + 1 < len(resto):
            imagem = resto[i + 1]; i += 2
        else:
            extras.append(a); i += 1

    if cmd != "ambiente" and not (nome and dataset):
        sys.exit("%s exige --nome e --dataset" % cmd)
    if cmd == "inferir" and not imagem:
        sys.exit("inferir exige --imagem (caminho DENTRO do volume)")

    env = dict(os.environ)
    env.update(RP_CMD=cmd, RP_NOME=nome or "", RP_DATASET=dataset or "",
               RP_IMAGEM=imagem or "", RP_EXTRAS=" ".join(extras))
    env.setdefault("RUNPOD_VOLUME", os.environ.get("RUNPOD_VOLUME_ID", ""))
    env.setdefault("RUNPOD_GPU", "AMPERE_16")

    rp = shutil.which("rp") or os.path.join(sys.prefix, "bin", "rp")
    if not os.path.exists(rp) and not shutil.which("rp"):
        sys.exit("CLI `rp` nao encontrado. Instale com: pip install 'runpod>=2'")

    print("[rodar] %s | volume=%s gpu=%s" % (cmd, env["RUNPOD_VOLUME"], env["RUNPOD_GPU"]),
          flush=True)
    raise SystemExit(subprocess.run([rp, "flash", "dev", AQUI, "--once"], env=env).returncode)


if __name__ == "__main__":
    main()
