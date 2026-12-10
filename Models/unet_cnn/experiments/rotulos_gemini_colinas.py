#!/usr/bin/env python3
"""Piloto isolado de rótulos Gemini para um recorte SPOT-5 de Colinas.

Uso, a partir de Models/:
    ../Data/.venv/bin/python unet_cnn/experiments/rotulos_gemini_colinas.py preparar
    GEMINI_API_KEY=... ../Data/.venv/bin/python \
        unet_cnn/experiments/rotulos_gemini_colinas.py gerar
    ../Data/.venv/bin/python unet_cnn/experiments/rotulos_gemini_colinas.py \
        avaliar --imagem /caminho/da/imagem.jpeg --prefixo anterior

Não altera datasets, modelos nem máscaras existentes. A saída da API é uma
imagem editada; só a comparação visual confirma se ela manteve o alinhamento.
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

UNET = Path(__file__).resolve().parents[1]
MODELS = UNET.parent
sys.path.insert(0, str(UNET))
import ambiente  # noqa: E402  (caches do projeto antes de bibliotecas científicas)

import numpy as np
from osgeo import gdal
from PIL import Image


gdal.UseExceptions()
ROOT = MODELS.parent / "Data" / "dados" / "spot5" / "colinas_do_sul"
PAN = ROOT / "original" / "colinasdosul_sirgas_utm22s.tif"
MASCARA = ROOT / "mascara_amostra_v1.tif"
SAIDA = Path(__file__).with_name("gemini_colinas_piloto")
X, Y, TAMANHO = 4096, 8960, 1024
MODELO = "gemini-nano-banana-3"
PROMPT = (
    "Produza somente uma máscara de segmentação semântica desta mesma imagem de satélite. "
    "Mantenha exatamente o enquadramento, a posição de todos os objetos e o tamanho "
    "quadrado de 1024 por 1024 pixels, sem deslocar ou redesenhar formas. "
    "Classifique cada pixel em uma de três classes, usando apenas cores sólidas: "
    "vegetação verde RGB(0,255,0); solo exposto, lavoura sem vegetação, estradas e "
    "construções vermelho RGB(255,0,0); água azul RGB(0,0,255). "
    "Não inclua legenda, texto, contornos, transparência, sombras, textura ou antialiasing."
)


def preparar():
    SAIDA.mkdir(parents=True, exist_ok=True)
    ds = gdal.Open(str(PAN))
    mask_ds = gdal.Open(str(MASCARA))
    if (ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) != (
        mask_ds.RasterXSize, mask_ds.RasterYSize, mask_ds.GetGeoTransform()
    ):
        raise RuntimeError("PAN e máscara manual não estão na mesma grade")
    pan = ds.GetRasterBand(1).ReadAsArray(X, Y, TAMANHO, TAMANHO)
    manual = mask_ds.GetRasterBand(1).ReadAsArray(X, Y, TAMANHO, TAMANHO)
    valido = pan != ds.GetRasterBand(1).GetNoDataValue()
    baixo, alto = np.percentile(pan[valido], [2, 98])
    visual = np.clip((pan.astype(np.float32) - baixo) * 255 / (alto - baixo), 0, 255)
    visual[~valido] = 0
    Image.fromarray(visual.astype(np.uint8), "L").save(SAIDA / "entrada_pan.png")
    cores = np.zeros((TAMANHO, TAMANHO, 3), dtype=np.uint8)
    cores[manual == 3] = (0, 255, 0)
    cores[manual == 15] = (255, 0, 0)
    cores[manual == 33] = (0, 0, 255)
    Image.fromarray(cores, "RGB").save(SAIDA / "referencia_manual.png")
    gt = ds.GetGeoTransform()
    origem = [gt[0] + X * gt[1] + Y * gt[2], gt[3] + X * gt[4] + Y * gt[5]]
    resumo = {
        "pan": str(PAN), "mascara": str(MASCARA), "xoff": X, "yoff": Y,
        "pixels": TAMANHO, "origem_utm22s": origem, "resolucao_m": 2.5,
        "classes_manuais": {str(k): int(np.count_nonzero(manual == k)) for k in [0, 3, 15, 33]},
        "modelo_api": MODELO, "prompt": PROMPT,
    }
    (SAIDA / "recorte.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"saida": str(SAIDA), "classes_manuais": resumo["classes_manuais"]}, ensure_ascii=False))


def gerar():
    chave = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not chave:
        raise SystemExit("Defina GEMINI_API_KEY no ambiente antes de chamar a API.")
    entrada = SAIDA / "entrada_pan.png"
    if not entrada.exists():
        raise SystemExit("Execute 'preparar' primeiro.")
    payload = {
        "model": MODELO,
        "input": [
            {"type": "text", "text": PROMPT},
            {"type": "image", "mime_type": "image/png", "data": base64.b64encode(entrada.read_bytes()).decode("ascii")},
        ],
        "response_format": {"type": "image", "aspect_ratio": "1:1", "mime_type": "image/png", "image_size": "1K"},
    }
    request = Request(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"x-goog-api-key": chave, "Content-Type": "application/json", "Api-Revision": "2026-05-20"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=300) as response:
            resultado = json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"API Gemini: HTTP {exc.code}: {exc.read().decode('utf-8')[:1000]}") from None
    blocos = [bloco for passo in resultado.get("steps", []) if passo.get("type") == "model_output"
              for bloco in passo.get("content", []) if bloco.get("type") == "image" and bloco.get("data")]
    if not blocos:
        raise RuntimeError("A API não retornou imagem; verifique a resposta do modelo.")
    imagem = base64.b64decode(blocos[-1]["data"])
    destino = SAIDA / "rotulos_gemini_bruto.png"
    destino.write_bytes(imagem)
    with Image.open(destino) as img:
        print(json.dumps({"imagem": str(destino), "dimensoes": img.size,
                          "id_interacao": resultado.get("id"), "uso": resultado.get("usage")}, ensure_ascii=False))
    avaliar(destino, "api")


def avaliar(imagem, prefixo):
    rgb = np.asarray(Image.open(imagem).convert("RGB"), dtype=np.int32)
    if rgb.shape != (TAMANHO, TAMANHO, 3):
        raise SystemExit(f"Imagem {imagem} tem dimensões {rgb.shape}; não vou redimensionar rótulos.")
    primarias = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.int32)
    distancias = np.sum((rgb[:, :, None, :] - primarias) ** 2, axis=3)
    indices = np.argmin(distancias, axis=2)
    codigos = np.array([15, 3, 33], dtype=np.uint8)
    rotulos = codigos[indices]
    cores = primarias[indices].astype(np.uint8)
    Image.fromarray(cores, "RGB").save(SAIDA / f"rotulos_{prefixo}.png")

    fonte = gdal.Open(str(PAN))
    gt = fonte.GetGeoTransform()
    geotransform = (gt[0] + X * gt[1] + Y * gt[2], gt[1], gt[2],
                    gt[3] + X * gt[4] + Y * gt[5], gt[4], gt[5])
    tiff = SAIDA / f"rotulos_{prefixo}.tif"
    destino = gdal.GetDriverByName("GTiff").Create(str(tiff), TAMANHO, TAMANHO, 1, gdal.GDT_Byte,
                                                   options=["COMPRESS=DEFLATE", "TILED=YES"])
    destino.SetGeoTransform(geotransform)
    destino.SetProjection(fonte.GetProjection())
    destino.GetRasterBand(1).WriteArray(rotulos)
    destino = None

    manual_ds = gdal.Open(str(MASCARA))
    manual = manual_ds.GetRasterBand(1).ReadAsArray(X, Y, TAMANHO, TAMANHO)
    validos = manual != 0
    metricas = {}
    for codigo, nome in [(3, "vegetacao"), (15, "nao_vegetacao"), (33, "agua")]:
        real, previsto = manual == codigo, rotulos == codigo
        tp = int(np.count_nonzero(real & previsto))
        fp = int(np.count_nonzero(validos & ~real & previsto))
        fn = int(np.count_nonzero(real & ~previsto))
        metricas[nome] = {
            "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "pixels_referencia": int(real.sum()),
        }
    relatorio = {
        "imagem_gerada": str(imagem), "recorte_x_y": [X, Y],
        "cobertura_manual": float(validos.mean()),
        "pixels_ate_35_da_cor_primaria": float(np.mean(np.sqrt(distancias.min(axis=2)) <= 35)),
        "metricas_na_area_rotulada": metricas,
        "observacao": "JPEG e geração podem alterar cores e geometria; esta comparação pressupõe alinhamento pixel a pixel.",
    }
    (SAIDA / f"relatorio_{prefixo}.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    entrada = Image.open(SAIDA / "entrada_pan.png").convert("RGB")
    referencia = Image.open(SAIDA / "referencia_manual.png").convert("RGB")
    painel = Image.new("RGB", (TAMANHO * 3, TAMANHO))
    for i, img in enumerate([entrada, referencia, Image.fromarray(cores, "RGB")]):
        painel.paste(img, (i * TAMANHO, 0))
    painel.save(SAIDA / f"comparacao_{prefixo}.png")
    print(json.dumps({"rotulos": str(tiff), "relatorio": str(SAIDA / f"relatorio_{prefixo}.json"),
                      "metricas": metricas}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=["preparar", "gerar", "avaliar"])
    parser.add_argument("--imagem", type=Path)
    parser.add_argument("--prefixo", default="externo")
    args = parser.parse_args()
    if args.acao == "avaliar":
        if args.imagem is None:
            parser.error("'avaliar' exige --imagem")
        avaliar(args.imagem, args.prefixo)
    else:
        {"preparar": preparar, "gerar": gerar}[args.acao]()
