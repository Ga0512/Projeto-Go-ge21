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
from pathlib import Path

from subir import cliente


BLOCK = 16 * 1024 * 1024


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


def enviar_chunks(cli, bucket, source, key):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    known = remote_parts(cli, bucket, key)
    digest = hashlib.sha256()
    pending = set()
    total = uploaded = skipped = 0

    def put(k, data):
        cli.put_object(Bucket=bucket, Key=k, Body=data, ContentLength=len(data))
        return len(data)

    with ThreadPoolExecutor(max_workers=4) as pool, source.open("rb") as f:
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


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["enviar", "baixar"])
    ap.add_argument("--arquivo", required=True)
    ap.add_argument("--chave", required=True)
    ap.add_argument("--volume", required=True)
    ap.add_argument("--datacenter", required=True)
    args = ap.parse_args()
    cli = cliente(args.datacenter)
    if args.action == "enviar":
        enviar_chunks(cli, args.volume, args.arquivo, args.chave)
    else:
        baixar_chunks(cli, args.volume, args.chave, args.arquivo)


if __name__ == "__main__":
    main()
