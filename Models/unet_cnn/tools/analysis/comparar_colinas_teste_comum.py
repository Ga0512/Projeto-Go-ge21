#!/usr/bin/env python3
"""Compara runs de Colinas nos mesmos patches de teste sem retreinar.

Os 85 patches comuns aos testes v28 e v32 usam a representacao de entrada
correspondente a cada checkpoint. O v31 usa as imagens v30, das quais deriva.
O relatorio e gravado fora dos runs para preservar os relatorios originais.

Uso (no WSL, a partir de Models/):
  ../Data/.venv/bin/python unet_cnn/tools/analysis/comparar_colinas_teste_comum.py --lote 4
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import hashlib
import json
from pathlib import Path

import ambiente  # caches antes de torch
import torch

import avaliar
import dados
from unet import model_from_checkpoint


BASE = Path(__file__).resolve().parents[2]
DATASETS = BASE.parent.parent / 'Data' / 'dados' / 'datasets'
RUNS = BASE / 'runs'
MODELOS = [
    ('unetpp_spot5_colinas_v28', 'spot5_colinas_v28'),
    ('unetpp_spot5_colinas_v30', 'spot5_colinas_v30'),
    ('unetpp_spot5_colinas_v31', 'spot5_colinas_v30'),
    ('unetpp_spot5_colinas_v32', 'spot5_colinas_v32_7b'),
    ('unetpp_spot5_colinas_v33', 'spot5_colinas_v33_7b_fusion'),
]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def verificar_sem_vazamento(nomes, treino_novo):
    coords = {}
    with (DATASETS / 'spot5_colinas_v28' / 'manifest.csv').open(newline='') as f:
        coords.update({r['arquivo']: (int(r['x']), int(r['y']))
                       for r in csv.DictReader(f)})
    with (DATASETS / 'spot5_colinas_v32_7b' / 'manifest.csv').open(newline='') as f:
        coords.update({r['arquivo']: (int(r['x']), int(r['y']))
                       for r in csv.DictReader(f)})
    for n in nomes:
        x, y = coords[n]
        for t in treino_novo:
            a, b = coords[t]
            if abs(x - a) < 256 and abs(y - b) < 256:
                raise SystemExit('vazamento espacial: %s perto de %s' % (n, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lote', type=int, default=4)
    ap.add_argument('--teste-antigo-completo', action='store_true',
                    help='usa os 399 patches v28; requer preparar_colinas_v33_teste_antigo.py')
    args = ap.parse_args()
    antigo = DATASETS / 'spot5_colinas_v28'
    novo = DATASETS / 'spot5_colinas_v32_7b'
    modelos = MODELOS.copy()
    if args.teste_antigo_completo:
        nomes = dados.ler_split(str(antigo), 'teste')
        modelos[3] = (modelos[3][0], 'spot5_colinas_v28')
        modelos[4] = (modelos[4][0], str(BASE.parent / '.cache/comparacoes/spot5_colinas_v33_teste_v28'))
    else:
        teste_novo = set(dados.ler_split(str(novo), 'teste'))
        nomes = [n for n in dados.ler_split(str(antigo), 'teste') if n in teste_novo]
    if not nomes:
        raise SystemExit('nenhum patch de teste comum')
    print('[teste comum] %d patches' % len(nomes), flush=True)
    verificar_sem_vazamento(nomes, dados.ler_split(str(novo), 'treino'))
    print('[integridade] nenhum patch sobrepoe espacialmente o treino v32', flush=True)

    # Mesmos IDs so sao comparaveis se os rotulos forem identicos. v28 e v32
    # devem ter tambem os mesmos pixels de entrada (7 bandas sem fusao).
    for n in nomes:
        mascara_base = sha(antigo / 'masks' / (n + '.tif'))
        for _, ds in modelos:
            caminho = Path(ds) if Path(ds).is_absolute() else DATASETS / ds
            if not (caminho / 'images' / (n + '.tif')).is_file():
                raise SystemExit('imagem ausente: %s em %s' % (n, ds))
            if sha(caminho / 'masks' / (n + '.tif')) != mascara_base:
                raise SystemExit('mascara divergente: %s em %s' % (n, ds))
        caminho_novo = novo / 'images' / (n + '.tif')
        if caminho_novo.exists() and sha(antigo / 'images' / (n + '.tif')) != sha(caminho_novo):
            raise SystemExit('bandas v28/v32 divergentes em %s' % n)
    print('[integridade] mascaras iguais; bandas v28/v32 iguais', flush=True)

    dev = ambiente.exigir_gpu()
    rel = {
        'teste': ('teste completo spot5_colinas_v28, fora do treino v32'
                  if args.teste_antigo_completo else
                  'intersecao dos testes spot5_colinas_v28 e spot5_colinas_v32_7b'),
        'n_patches': len(nomes),
        'patches': nomes,
        'margem_interior_px': 15,
        'modelos': {},
    }
    for run, ds in modelos:
        dataset = Path(ds) if Path(ds).is_absolute() else DATASETS / ds
        dados.configurar(str(dataset))
        avaliar.N = dados.N_CLASSES
        ck = torch.load(RUNS / run / 'modelo_melhor.pth', map_location='cpu',
                        weights_only=False)
        modelo = model_from_checkpoint(ck, dados.N_CLASSES).to(dev).eval()
        print('\n[modelo] %s | %s' % (run, ds), flush=True)
        resultado = avaliar.confusao(modelo, str(dataset), nomes,
                                     dados.cenas(str(dataset)), 15, args.lote, dev)
        rel['modelos'][run] = {
            'dataset_entrada': ds,
            'epoca': ck.get('epoca'),
            'bandas': dados.bandas(str(dataset)),
            'inteiro': avaliar.metricas(run + ' | inteiro', resultado['inteiro'][0]),
            'interior': avaliar.metricas(run + ' | interior', resultado['interior'][0]),
        }
        del modelo, ck
        torch.cuda.empty_cache()
        saida = BASE / 'comparacoes' / (
            'colinas_teste_v28_399.json' if args.teste_antigo_completo
            else 'colinas_teste_comum_v28_v32.json')
        saida.parent.mkdir(parents=True, exist_ok=True)
        with saida.open('w', encoding='utf-8') as f:
            json.dump(rel, f, indent=2, ensure_ascii=False)
        print('-> %s' % saida, flush=True)


if __name__ == '__main__':
    main()
