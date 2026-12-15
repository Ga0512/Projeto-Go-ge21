#!/usr/bin/env python3
"""Baixa dados do S3, treina U-Net++, avalia e infere uma cena no GPU Pod.

Tudo acontece no Pod. Cada etapa envia seus resultados ao Network Volume antes
da seguinte; o PC pode se desconectar depois que este processo for iniciado.
Os scripts locais de treino e inferência são chamados sem modificações.

Uso (no WSL, a partir de Models/; também vale dentro do Pod):
  ../Data/.venv/bin/python -u ../runpod/rodada_unet_s3.py \
    --dataset spot5_jatai_v27 --nome unetpp_spot5_jatai_v27 \
    --imagem Data/dados/spot5/jatai/original/jatai_sirgas.tif \
    --ndvi Data/dados/spot5/jatai/original/NDVI_Temporal_Landsat5_Jatai_2007_2008.tif \
    --cena jatai

  ../Data/.venv/bin/python -u ../runpod/rodada_unet_s3.py \
    --dataset spot5_jatai_v28_7b_v1v2 --nome unetpp_spot5_jatai_v28 \
    --imagem Data/dados/spot5/jatai/original/jatai_spot5_mosaico_7b_29_11.tif \
    --imagem-chunks --multiband --cena jatai

Credenciais S3 vêm do perfil runpod em ~/.aws/credentials ou das variáveis
AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY. RUNPOD_VOLUME_ID e RUNPOD_DATACENTER
selecionam o volume; não precisam coincidir com a região da GPU.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from botocore.exceptions import ClientError
from chunks_s3 import baixar_chunks
from subir import baixar, cliente, enviar


RAIZ = Path(__file__).resolve().parent.parent
MODELS = RAIZ / "Models"
PY = str(RAIZ / "Data" / ".venv" / "bin" / "python")


def completar_dataset_referenciado(dataset, receita, baixar_entrada):
    """Completa um dataset leve com hardlinks de um ou mais datasets base.

    O dataset leve guarda so receita, manifest e splits; as imagens ficam nos
    datasets base e sao religadas aqui, no disco do Pod. Isso existe porque
    duplicar patches no volume de rede e caro: o wv_jatai_v5 ocuparia 33 GB
    de uma cota de 100, e nem hardlink nem link simbolico ajudam la (a cota
    conta o alvo do link).

    dataset_base aceita um nome ou uma lista, na ordem de preferencia -- o
    primeiro que tiver o patch ganha.
    """
    bases = receita.get("dataset_base")
    if not bases:
        return
    if isinstance(bases, str):
        bases = [bases]
    caminhos = []
    for base_nome in bases:
        if (base_nome in (".", "..", dataset.name) or
                Path(base_nome).name != base_nome):
            raise ValueError("dataset_base invalido na receita: %r" % base_nome)
        base_key = "Data/dados/datasets/" + base_nome
        baixar_entrada(base_key)
        caminhos.append((base_nome, RAIZ / base_key))
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as f:
        nomes = [r["arquivo"] for r in csv.DictReader(f)]
    feitos = {n: 0 for n, _ in caminhos}
    for pasta in ("images", "masks"):
        destino_dir = dataset / pasta
        destino_dir.mkdir(parents=True, exist_ok=True)
        for nome in nomes:
            destino = destino_dir / (nome + ".tif")
            if destino.is_file():  # patch complementar enviado junto com o dataset
                continue
            for base_nome, base in caminhos:
                origem = base / pasta / (nome + ".tif")
                if origem.is_file():
                    os.link(origem, destino)
                    feitos[base_nome] += 1
                    break
            else:
                raise FileNotFoundError(
                    "%s/%s.tif nao esta em nenhum dataset_base (%s)"
                    % (pasta, nome, ", ".join(n for n, _ in caminhos)))
    print("[dataset] hardlinks: %s"
          % ", ".join("%d de %s" % (v, k) for k, v in feitos.items()), flush=True)


def relativo(valor):
    p = Path(valor)
    if not p.parts or p.is_absolute() or ".." in p.parts:
        raise argparse.ArgumentTypeError("use caminho relativo à raiz do repositório")
    return p.as_posix()


def comando(args, log, ao_ler=None):
    print("[comando] " + " ".join(map(str, args)), flush=True)
    with log.open("a", encoding="utf-8") as f:
        f.write("\n[comando] " + " ".join(map(str, args)) + "\n")
        f.flush()
        p = subprocess.Popen(args, cwd=MODELS, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for linha in p.stdout:
            print(linha, end="", flush=True)
            f.write(linha)
            f.flush()
            if ao_ler is not None:
                ao_ler(linha)
        codigo = p.wait()
        f.write("[exit] %d\n" % codigo)
    if codigo:
        raise RuntimeError("comando falhou com código %d: %s" % (codigo, args[0]))


def sha256(caminho):
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--nome", required=True)
    ap.add_argument("--arquitetura", dest="architecture", choices=["unet", "unetpp"], default="unetpp")
    ap.add_argument("--base", type=int, default=32,
                    help="canais do 1o nivel do encoder (default 32). Mais "
                         "capacidade ajuda sobretudo a borda, que depende dos "
                         "niveis rasos")
    ap.add_argument("--imagem", type=relativo,
                    help="raster da cena; dispensavel com --skip-inference")
    ap.add_argument("--imagem-chunks", action="store_true",
                    help="baixa --imagem do prefixo .parts/ e confere SHA-256")
    ap.add_argument("--ndvi", type=relativo)
    ap.add_argument("--multiband", action="store_true",
                    help="--imagem ja contem as bandas do dataset, na ordem da receita")
    ap.add_argument("--ndvi-std-zscore", type=relativo,
                    help="raster antigo de NDVI_stdDev em z-score que substitui a 7a banda")
    ap.add_argument("--cena", required=True)
    ap.add_argument("--cena-estatisticas", default=None,
                    help="repassa a inferencia_cena.py: usa as estatisticas desta "
                         "cena do receita em vez das de --cena (cena nova sem "
                         "estatisticas proprias, ver inferencia_cena.py)")
    ap.add_argument("--volume", default=os.environ.get("RUNPOD_VOLUME_ID"))
    ap.add_argument("--datacenter", default=os.environ.get("RUNPOD_DATACENTER"))
    ap.add_argument("--lote", type=int, default=20)
    ap.add_argument("--lote-val", type=int, default=16)
    ap.add_argument("--epocas", type=int, default=20)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--aquecimento", type=int, default=5)
    ap.add_argument("--inicializar", type=relativo,
                    help="checkpoint no S3 para fine-tuning via train.py --inicializar")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--sem-reamostragem", action="store_true",
                    help="percorre cada patch de treino uma vez por epoca")
    ap.add_argument("--peso-classe", nargs=3, type=float, default=None,
                    metavar=("VEG", "NAO_VEG", "AGUA"))
    ap.add_argument("--borda-raio", type=int, default=0)
    ap.add_argument("--borda-alfa", type=float, default=0.0)
    ap.add_argument("--focal-gamma", type=float, default=0.0,
                    help="repassa a train.py: fator focal (1-pt)^gamma na CE")
    ap.add_argument("--sampling-water-weight", type=float, default=1.0)
    ap.add_argument("--sampling-veg-weight", type=float, default=1.0)
    ap.add_argument("--skip-inference", action="store_true",
                    help="treina, avalia, salva no S3 e encerra sem baixar a cena")
    ap.add_argument("--attention-input", action="store_true",
                    help="atenção de canal nas bandas de entrada")
    ap.add_argument("--attention-encoder", action="store_true",
                    help="CBAM após os blocos do encoder")
    ap.add_argument("--attention-decoder", action="store_true",
                    help="CBAM após os blocos do decoder")
    ap.add_argument("--attention-nodes", nargs="+", default=None,
                    help="blocos específicos da CNN que recebem CBAM")
    ap.add_argument("--lote-inferencia", type=int, default=24)
    ap.add_argument("--ladrilho", type=int, default=4096)
    ap.add_argument("--passo", type=int, default=192)
    ap.add_argument("--piloto-x", type=int, default=11008)
    ap.add_argument("--piloto-y", type=int, default=17216)
    ap.add_argument("--retomar", action="store_true",
                    help="pula treino se checkpoint e relatório já estão no S3")
    ap.add_argument("--continuar-treino", action="store_true",
                    help="retoma do ultimo.pth local após uma interrupção")
    a = ap.parse_args()
    if not a.skip_inference and not a.imagem:
        ap.error("--imagem e obrigatoria quando a inferencia esta habilitada")
    if a.multiband and (a.ndvi or a.ndvi_std_zscore):
        ap.error("--multiband usa so --imagem; remova --ndvi/--ndvi-std-zscore")
    if not a.skip_inference and not a.multiband and not a.ndvi:
        ap.error("sem --multiband, informe --ndvi")
    if not a.volume or not a.datacenter:
        ap.error("faltou --volume/--datacenter ou RUNPOD_VOLUME_ID/RUNPOD_DATACENTER")
    if a.inicializar and a.continuar_treino:
        ap.error("--inicializar e --continuar-treino sao mutuamente exclusivos")
    if any("/" in x or "\\" in x or x in ("", ".", "..")
           for x in (a.dataset, a.nome, a.cena)):
        ap.error("dataset, nome e cena devem ser nomes simples")

    cli = cliente(a.datacenter)
    dataset_key = "Data/dados/datasets/" + a.dataset
    dataset = RAIZ / dataset_key
    run_key = "Models/unet_cnn/runs/" + a.nome
    run = RAIZ / run_key
    run.mkdir(parents=True, exist_ok=True)
    log = run / "rodada_s3.log"
    mapa = run / ("cena_" + a.cena)
    enviados = {}

    def baixar_entrada(key, esperar_s=0):
        if esperar_s:
            limite = time.monotonic() + esperar_s
            while True:
                try:
                    cli.head_object(Bucket=a.volume, Key=key)
                    break
                except ClientError as erro:
                    codigo = erro.response.get("Error", {}).get("Code")
                    if codigo not in ("404", "NoSuchKey", "NotFound"):
                        raise
                    if time.monotonic() >= limite:
                        raise TimeoutError("entrada nao chegou ao S3: " + key) from erro
                    print("[s3] aguardando entrada " + key + " (30 s)", flush=True)
                    time.sleep(30)
        print("[s3] baixando " + key, flush=True)
        baixar(cli, a.volume, key, str(RAIZ / key))

    def salvar(caminho):
        if not caminho.is_file():
            return False
        estado = (caminho.stat().st_size, caminho.stat().st_mtime_ns)
        if enviados.get(caminho) == estado:
            return True
        key = caminho.relative_to(RAIZ).as_posix()
        print("[s3] enviando " + key, flush=True)
        enviar(cli, a.volume, str(caminho), key, forcar=True, tudo=True)
        remoto = cli.head_object(Bucket=a.volume, Key=key)["ContentLength"]
        if remoto != caminho.stat().st_size:
            raise RuntimeError("tamanho S3 diferente: " + key)
        enviados[caminho] = estado
        return True

    def salvar_etapa():
        for nome in ("modelo_melhor.pth", "ultimo.pth", "relatorio.json",
                     "relatorio_completo.json", "log.csv", "rodada_s3.log",
                     "attention_validation.csv", "attention_validation_summary.json",
                     "attention_test.csv", "attention_test_summary.json"):
            salvar(run / nome)
        for nome in ("classes.tif", "classes.png", "info.json"):
            salvar(mapa / nome)

    try:
        t0 = time.monotonic()
        baixar_entrada(dataset_key)
        receita = json.loads((dataset / "receita.json").read_text(encoding="utf-8"))
        # Rodada so de inferencia (--retomar, sem --continuar-treino): a receita basta
        # (ordem das bandas + normalizacao). Nao remonta dataset leve nem baixa patches
        # -- evita puxar dezenas de GB dos bases so pra inferir uma cena.
        inferencia_so = a.retomar and not a.continuar_treino
        if not inferencia_so:
            completar_dataset_referenciado(dataset, receita, baixar_entrada)
        if a.skip_inference:
            if len(receita["bandas"]) != 7:
                raise ValueError("dataset de treino nao tem sete bandas")
        elif a.multiband:
            if (len(receita["bandas"]) != 7 or
                    not all(nome in receita["normalizacao"][k]
                            for k in ("media", "desvio") for nome in receita["bandas"])):
                raise ValueError("dataset multibanda sem as sete bandas e suas estatisticas")
        else:
            esperadas = ["PAN", "GLCM_Entropia", "Rugosidade_STD_Gradiente",
                         "NDVI_median", "NDVI_min", "NDVI_max", "NDVI_stdDev"]
            if receita["bandas"] != esperadas:
                raise ValueError("dataset não tem as sete bandas na ordem esperada")
        if inferencia_so:
            print("[dataset] inferencia (--retomar): usando so a receita, sem remontar "
                  "nem validar patches (%d bandas)" % len(receita["bandas"]), flush=True)
        else:
            if not (dataset / "splits" / "treino.txt").is_file():
                raise FileNotFoundError("dataset sem splits/treino.txt")
            n_imagens = len(list((dataset / "images").glob("*.tif")))
            n_mascaras = len(list((dataset / "masks").glob("*.tif")))
            esperado = sum(receita["resultado"]["total_por_split"].values())
            if (n_imagens, n_mascaras) != (esperado, esperado):
                raise ValueError("dataset incompleto: %d imagens, %d máscaras; esperado %d"
                                 % (n_imagens, n_mascaras, esperado))
            print("[dataset] sete bandas; %d pares" % esperado, flush=True)

        # Datasets leves com varios bases (dataset_base = lista) nao guardam as
        # estatisticas por-cena (p2/p98 etc.) que inferencia_cena.py exige, e a funcao
        # estatisticas_cena so sabe herdar de um base-string. Aqui herdamos do primeiro
        # base que as tiver e gravamos na receita do proprio dataset, antes de inferir.
        if not a.skip_inference and not receita.get("resultado", {}).get("por_cena"):
            bases = receita.get("dataset_base") or []
            if isinstance(bases, str):
                bases = [bases]
            for base in bases:
                rec_base_key = "Data/dados/datasets/%s/receita.json" % base
                baixar_entrada(rec_base_key)
                rb = json.loads((RAIZ / rec_base_key).read_text(encoding="utf-8"))
                if (rb.get("bandas") == receita.get("bandas")
                        and rb.get("resultado", {}).get("por_cena")):
                    receita.setdefault("resultado", {})["por_cena"] = \
                        rb["resultado"]["por_cena"]
                    (dataset / "receita.json").write_text(
                        json.dumps(receita, ensure_ascii=False), encoding="utf-8")
                    print("[stats] estatisticas por-cena herdadas de %s" % base, flush=True)
                    break
            else:
                raise ValueError("nenhum dataset_base tem estatisticas por-cena da cena")

        if a.inicializar:
            baixar_entrada(a.inicializar)

        if a.retomar:
            for nome in ("modelo_melhor.pth", "relatorio.json"):
                baixar_entrada(run_key + "/" + nome)
        else:
            def salvar_a_cada_cinco_epocas(linha):
                if not linha.startswith("epoca "):
                    return
                try:
                    epoca = int(linha.split()[1])
                except (IndexError, ValueError):
                    return
                if epoca % 5 == 0:
                    # O treino grava ultimo.pth depois de imprimir a época.
                    # Enviá-lo aqui concorre com torch.save e pode cortar o job.
                    # modelo_melhor.pth já foi gravado antes desta linha.
                    salvar(run / "modelo_melhor.pth")

            treino = [PY, "-u", "unet_cnn/train.py", "--nome", a.nome,
                     "--dataset", "../Data/dados/datasets/" + a.dataset,
                     "--arquitetura", a.architecture, "--base", str(a.base),
                     "--lote", str(a.lote), "--lote-val", str(a.lote_val),
                     "--epocas", str(a.epocas), "--paciencia", str(a.paciencia),
                     "--aquecimento", str(a.aquecimento),
                     "--lr", str(a.lr), "--wd", str(a.wd), "--dados-na-ram"]
            if not a.sem_reamostragem:
                treino += ["--reamostrar", "--reamostrar-k", "3"]
            if a.inicializar:
                treino += ["--inicializar", str(RAIZ / a.inicializar)]
            if a.peso_classe:
                treino += ["--peso-classe"] + [str(p) for p in a.peso_classe]
            if a.borda_raio and a.borda_alfa:
                treino += ["--borda-raio", str(a.borda_raio),
                           "--borda-alfa", str(a.borda_alfa)]
            if a.focal_gamma:
                treino += ["--focal-gamma", str(a.focal_gamma)]
            if a.sampling_water_weight != 1 or a.sampling_veg_weight != 1:
                treino += ["--sampling-water-weight", str(a.sampling_water_weight),
                           "--sampling-veg-weight", str(a.sampling_veg_weight)]
            if a.attention_input:
                treino.append("--attention-input")
            if a.attention_encoder:
                treino.append("--attention-encoder")
            if a.attention_decoder:
                treino.append("--attention-decoder")
            if a.attention_nodes:
                treino += ["--attention-nodes"] + a.attention_nodes
            if a.continuar_treino:
                treino.append("--resume")
            comando(treino, log, ao_ler=salvar_a_cada_cinco_epocas)
            if not (run / "modelo_melhor.pth").is_file():
                raise FileNotFoundError("treino terminou sem modelo_melhor.pth")
            salvar_etapa()

        if not inferencia_so:
            comando([PY, "-u", "unet_cnn/avaliar.py", "--nome", a.nome,
                     "--dataset", "../Data/dados/datasets/" + a.dataset,
                     "--splits", "validacao", "teste", "--lote", str(a.lote_val)], log)
            if a.attention_input:
                comando([PY, "-u", "unet_cnn/tools/analysis/audit_attention.py", "--name", a.nome,
                         "--dataset", "../Data/dados/datasets/" + a.dataset,
                         "--batch-size", str(a.lote_val)], log)
            salvar_etapa()
        else:
            print("[avaliacao] pulada (inferencia so-receita; relatorio.json ja veio do S3)",
                  flush=True)

        if a.skip_inference:
            print("[concluido] treino e avaliacao salvos no S3; inferencia ignorada",
                  flush=True)
            return

        if a.imagem_chunks:
            baixar_entrada(a.imagem + ".parts/manifest.json", esperar_s=1800)
            baixar_chunks(cli, a.volume, a.imagem, RAIZ / a.imagem)
        else:
            baixar_entrada(a.imagem, esperar_s=1800)
        if a.ndvi:
            baixar_entrada(a.ndvi)
        if a.ndvi_std_zscore:
            baixar_entrada(a.ndvi_std_zscore)
        mapa.mkdir(parents=True, exist_ok=True)
        piloto = run / ("cena_" + a.cena + "_piloto")
        piloto.mkdir(exist_ok=True)
        recorte = piloto / "pan_recorte.tif"
        if not recorte.is_file():
            comando(["gdal_translate", "-srcwin", str(a.piloto_x), str(a.piloto_y),
                     "1024", "1024", str(RAIZ / a.imagem), str(recorte)], log)
        base_infer = [PY, "-u", "unet_cnn/inferencia_cena.py",
                      "--modelo", str(run / "modelo_melhor.pth"),
                      "--dataset", str(dataset), "--cena", a.cena,
                      "--passo", str(a.passo), "--lote", str(a.lote_inferencia)]
        if a.multiband:
            base_infer.append("--multiband")
        else:
            base_infer += ["--ndvi-temporal", str(RAIZ / a.ndvi), "--texturas-gpu"]
        if a.cena_estatisticas:
            base_infer += ["--cena-estatisticas", a.cena_estatisticas]
        if a.ndvi_std_zscore:
            base_infer += ["--ndvi-std-zscore", str(RAIZ / a.ndvi_std_zscore)]
        if not (piloto / "classes.tif").is_file():
            comando(base_infer + ["--imagem", str(recorte), "--saida", str(piloto),
                                 "--ladrilho", "1024"], log)
        if not (piloto / "classes.tif").is_file():
            raise FileNotFoundError("piloto sem classes.tif")
        salvar(run / "rodada_s3.log")

        # Retomada a prova de crash: fora de US-GA-2 o volume nao monta, entao os blocos
        # da cena ficam em disco efemero e morreriam com o pod. Recuperamos do S3 os que
        # ja subiram e, durante a inferencia, subimos blocos+progresso a cada ~90 s. Um
        # pod novo retoma de onde o anterior parou, em qualquer datacenter.
        mapa_key = run_key + "/cena_" + a.cena
        try:
            baixar(cli, a.volume, mapa_key, str(mapa))
            if (mapa / "progresso.txt").is_file():
                print("[retomada-cena] blocos recuperados do S3", flush=True)
        except Exception as erro:
            print("[retomada-cena] nada a recuperar (%s)" % erro, flush=True)

        _ultimo_sync = [0.0]

        def sincronizar_cena(_linha):
            agora = time.monotonic()
            if agora - _ultimo_sync[0] < 90:
                return
            _ultimo_sync[0] = agora
            for p in sorted(mapa.glob("bloco_*.tif")) + sorted(mapa.glob("faixa_*.tif")):
                salvar(p)
            salvar(mapa / "progresso.txt")

        comando(base_infer + ["--imagem", str(RAIZ / a.imagem),
                             "--saida", str(mapa), "--ladrilho", str(a.ladrilho)],
                log, ao_ler=sincronizar_cena)
        if not (mapa / "classes.tif").is_file():
            raise FileNotFoundError("inferência sem classes.tif")
        comando([PY, "-u", "unet_cnn/gerar_previa.py",
                 "--imagem", str(mapa / "classes.tif"),
                 "--saida", str(mapa / "classes.png"), "--largura", "4096"], log)
        salvar_etapa()

        artefatos = [run / "modelo_melhor.pth", mapa / "classes.tif",
                     mapa / "classes.png"]
        manifesto = {"dataset": a.dataset, "run": a.nome, "cena": a.cena,
                     "volume": a.volume, "datacenter": a.datacenter,
                     "duracao_s": round(time.monotonic() - t0),
                     "artefatos": {p.relative_to(RAIZ).as_posix():
                                   {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                   for p in artefatos}}
        caminho_manifesto = run / "s3_manifesto.json"
        caminho_manifesto.write_text(json.dumps(manifesto, indent=2) + "\n",
                                     encoding="utf-8")
        salvar(caminho_manifesto)
        print("[concluído] treino, avaliação e mapa salvos no S3", flush=True)
    finally:
        salvar_etapa()


if __name__ == "__main__":
    main()
