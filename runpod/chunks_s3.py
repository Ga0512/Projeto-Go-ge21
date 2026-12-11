#!/usr/bin/env python3
"""Transfere um raster grande ao S3 em blocos pequenos e retomaveis.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python -u ../runpod/chunks_s3.py enviar \
    --arquivo ../Data/dados/spot5/jatai/original/mosaico.tif \
    --chave Data/dados/spot5/jatai/original/mosaico.tif \
    --volume <id> --datacenter <regiao>

O manifesto e publicado por ultimo. O Pod so aceita a entrada apos conferir
tamanho e SHA-256 do arquivo remontado.
"""

import argparse
import hashlib
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import threading
import time
from pathlib import Path

from subir import cliente


BLOCK = 16 * 1024 * 1024


class Limitador:
    """Segura o envio para nao saturar a conexao de quem esta usando a maquina.

    Mede o que ja foi enviado e dorme o tanto que faltar para a media ficar na
    taxa pedida. Limite <= 0 nao limita nada.
    """

    def __init__(self, mbs):
        self.taxa = float(mbs) * 1024 * 1024
        self.inicio = time.monotonic()
        self.bytes = 0
        self.trava = threading.Lock()

    def consumir(self, n):
        if self.taxa <= 0:
            return
        with self.trava:
            self.bytes += n
            devido = self.bytes / self.taxa
            atraso = devido - (time.monotonic() - self.inicio)
        if atraso > 0:
            time.sleep(atraso)


def part_key(key, index):
    return f"{key}.parts/part_{index:04d}"


def remote_parts(cli, bucket, key):
    prefix = key + ".parts/"
    result = {}
    token = None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        page = cli.list_objects_v2(**kw)
        result.update({x["Key"]: x["Size"] for x in page.get("Contents", [])})
        if not page.get("IsTruncated"):
            return result
        token = page["NextContinuationToken"]


def enviar_chunks(cli, bucket, source, key, mbs=0, workers=4):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    known = remote_parts(cli, bucket, key)
    digest = hashlib.sha256()
    pending = set()
    total = uploaded = skipped = 0

    limite = Limitador(mbs)

    def put(k, data):
        limite.consumir(len(data))
        cli.put_object(Bucket=bucket, Key=k, Body=data, ContentLength=len(data))
        return len(data)

    with ThreadPoolExecutor(max_workers=workers) as pool, source.open("rb") as f:
        index = 0
        while True:
            data = f.read(BLOCK)
            if not data:
                break
            digest.update(data)
            total += len(data)
            key_part = part_key(key, index)
            if known.get(key_part) == len(data):
                skipped += 1
            else:
                pending.add(pool.submit(put, key_part, data))
            index += 1
            if len(pending) >= 8:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    uploaded += future.result()
            if index % 20 == 0:
                print(f"[upload] {index} blocos lidos | {uploaded/2**30:.2f} GB enviados | "
                      f"{skipped} ja no S3", flush=True)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                uploaded += future.result()
    manifest = {"key": key, "bytes": total, "sha256": digest.hexdigest(),
                "part_bytes": BLOCK, "parts": index}
    cli.put_object(Bucket=bucket, Key=key + ".parts/manifest.json",
                   Body=json.dumps(manifest, sort_keys=True).encode("utf-8"))
    print("[upload] completo", json.dumps(manifest), flush=True)
    return manifest


def baixar_chunks(cli, bucket, key, destination):
    destination = Path(destination)
    response = cli.get_object(Bucket=bucket, Key=key + ".parts/manifest.json")
    manifest = json.loads(response["Body"].read())
    if manifest["key"] != key:
        raise ValueError("manifesto de outro arquivo")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == manifest["bytes"]:
        if sha256(destination) == manifest["sha256"]:
            print(f"[download] arquivo completo ja existe: {destination}", flush=True)
            return manifest
    temp = destination.with_name(destination.name + ".part")
    digest = hashlib.sha256()
    with temp.open("wb") as f:
        for index in range(manifest["parts"]):
            response = cli.get_object(Bucket=bucket, Key=part_key(key, index))
            body = response["Body"]
            while True:
                block = body.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
                f.write(block)
            body.close()
            if (index + 1) % 20 == 0 or index + 1 == manifest["parts"]:
                print(f"[download] {index + 1}/{manifest['parts']} blocos", flush=True)
    if temp.stat().st_size != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
        raise ValueError("mosaico remontado nao confere com o manifesto")
    os.replace(temp, destination)
    return manifest


def juntar_local(partes, destino):
    """Remonta o arquivo a partir de uma pasta .parts no disco, sem rede.

    Um Pod no mesmo datacenter do volume o ve montado em /runpod-volume: os
    blocos ja estao no disco, e buscar os mesmos bytes pela API do S3 seria
    pagar a rede por nada. O manifesto e conferido do mesmo jeito -- tamanho
    e sha256 -- entao a remontagem vale tanto quanto a do download.
    """
    partes, destino = Path(partes), Path(destino)
    manifest = json.loads((partes / "manifest.json").read_text(encoding="utf-8"))
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.is_file() and destino.stat().st_size == manifest["bytes"]:
        if sha256(destino) == manifest["sha256"]:
            print(f"[juntar] arquivo completo ja existe: {destino}", flush=True)
            return manifest
    temp = destino.with_name(destino.name + ".part")
    digest = hashlib.sha256()
    with temp.open("wb") as saida:
        for index in range(manifest["parts"]):
            bloco = partes / f"part_{index:04d}"
            if not bloco.is_file():
                raise ValueError(f"bloco ausente: {bloco}")
            with bloco.open("rb") as f:
                for pedaco in iter(lambda: f.read(8 * 1024 * 1024), b""):
                    digest.update(pedaco)
                    saida.write(pedaco)
            if (index + 1) % 50 == 0 or index + 1 == manifest["parts"]:
                print(f"[juntar] {index + 1}/{manifest['parts']} blocos", flush=True)
    if temp.stat().st_size != manifest["bytes"] or digest.hexdigest() != manifest["sha256"]:
        temp.unlink()
        raise ValueError("arquivo remontado nao confere com o manifesto")
    os.replace(temp, destino)
    print(f"[juntar] {destino} | {manifest['bytes']} bytes | sha256 confere", flush=True)
    return manifest


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["enviar", "baixar", "juntar"])
    ap.add_argument("--arquivo", required=True,
                    help="caminho local do arquivo inteiro")
    ap.add_argument("--chave", help="chave no volume; nao usada por juntar")
    ap.add_argument("--volume", help="id do volume; nao usado por juntar")
    ap.add_argument("--datacenter", help="datacenter; nao usado por juntar")
    ap.add_argument("--partes", help="pasta .parts local (juntar)")
    ap.add_argument("--mbs", type=float, default=0,
                    help="limite de envio em MB/s (0 = sem limite). Com a "
                         "maquina em uso, 1 a 2 costuma manter a conexao "
                         "utilizavel. A transferencia e retomavel: pare e "
                         "rode de novo que ele pula os blocos ja enviados.")
    ap.add_argument("--workers", type=int, default=4,
                    help="blocos simultaneos; baixe junto com --mbs")
    args = ap.parse_args()
    if args.action == "juntar":
        # remonta do disco: nao precisa de credencial nem de rede
        if not args.partes:
            ap.error("juntar exige --partes (a pasta .parts no disco)")
        juntar_local(args.partes, args.arquivo)
        return
    for k in ("chave", "volume", "datacenter"):
        if not getattr(args, k):
            ap.error(f"{args.action} exige --{k}")
    cli = cliente(args.datacenter)
    if args.action == "enviar":
        enviar_chunks(cli, args.volume, args.arquivo, args.chave,
                      mbs=args.mbs, workers=args.workers)
    else:
        baixar_chunks(cli, args.volume, args.chave, args.arquivo)


if __name__ == "__main__":
    main()
