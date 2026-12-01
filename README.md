# Projeto GO: classificação de uso e cobertura do solo

Pipeline para preparar dados, treinar, avaliar e inferir mapas com imagens SPOT-5 e WorldView-1. Os experimentos incluem entradas com PAN, texturas e índices temporais. A configuração efetiva de **bandas, classes, resolução e splits pertence ao `receita.json` de cada dataset**, e não ao nome do sensor.

## Onde fica cada parte

| Caminho | Responsabilidade |
| --- | --- |
| `Data/scripts/` | Preparação das cenas, máscaras e datasets |
| `Data/dados/datasets/<dataset>/` | Patches, `receita.json` e splits locais |
| `Models/unet_cnn/` | U-Net/UNet++, treino, avaliação e inferência |
| `Models/vit_model/`, `Models/xgboost/` | Outras famílias de modelos |
| `Models/unet_cnn/runs/<run>/` | Checkpoints, métricas, logs e mapas |
| `runpod/` | Transferência S3 e execução em GPU Pod |

A estrutura detalhada da U-Net está em [Models/unet_cnn/README.md](Models/unet_cnn/README.md). O fluxo atual no RunPod está em [runpod/S3.md](runpod/S3.md). O guia antigo de GPU serverless está arquivado em [docs/archive/runpod_serverless_legacy.md](docs/archive/runpod_serverless_legacy.md).

## Dados e classes

`Data/scripts/modelos/config.py` define os códigos MapBiomas e o mapeamento base de quatro classes. `Models/unet_cnn/dados.py` ajusta a saída para três classes nos datasets que unem vegetação, detectados pelo manifesto. Confira `receita.json`, manifesto e `relatorio.json` antes de comparar runs. Alterar o mapeamento depois do treino invalida a interpretação dos checkpoints.

Exemplos existentes de sete bandas: `spot5_colinas_v32_7b`, `spot5_jatai_v28_7b_v1v2` e `wv_jatai_v4`. Eles **não têm necessariamente as mesmas bandas**; leia cada receita. O dataset de Jataí SPOT-5 v28, por exemplo, inclui PAN, IDM, Sum Average, três estatísticas de NDVI e MNDWI. A comparação entre modelos só é direta quando usam a mesma máscara e o mesmo teste.

Imagens brutas, datasets e pesos não são distribuídos pelo Git. Receitas e relatórios textuais são versionados quando possível; os rasters e checkpoints ficam no armazenamento local ou no Network Volume S3.

## Execução local

Use WSL e o Python de `Data/.venv`. O Python global não é o ambiente deste projeto. Leia o bloco **Uso** do script escolhido antes de executá-lo. Em scripts novos de modelo, importe `Models/ambiente.py` antes de torch, timm, xgboost ou matplotlib para colocar os caches no disco do projeto.

```bash
cd Models
../Data/.venv/bin/python unet_cnn/train.py --help
../Data/.venv/bin/python unet_cnn/avaliar.py --help
../Data/.venv/bin/python unet_cnn/inferencia_cena.py --help
```

Passe `--dataset` explicitamente: alguns defaults dos módulos `dados.py` apontam para experimentos antigos. Treino e inferência de cenas grandes exigem GPU e espaço em disco. A inferência deve receber as bandas na mesma ordem e com a mesma normalização descritas na receita do dataset.

## Execução no RunPod

O fluxo principal usa um **GPU Pod direto**. O código vem do Git; `runpod/rodada_unet_s3.py` baixa os dados do Network Volume por S3, treina, avalia, infere e envia resultados ao volume. `runpod/rodada_unet_s3_autostop.sh` executa a rodada e tenta parar o Pod ao final. O computador local pode desconectar depois que o processo foi iniciado dentro do Pod. O volume e a GPU podem estar em regiões diferentes: o endpoint S3 é o da região do volume. Confira credenciais e capacidade antes de iniciar; os comandos completos estão em [runpod/S3.md](runpod/S3.md).

`runpod/executar_s3.py` é um wrapper de baixo nível. `runpod/jobs.py` e `runpod/rodar.py` registram a tentativa anterior com serverless e não são a entrada recomendada para novos treinos.

## Reprodutibilidade e limites

Cada run deve registrar o nome do dataset, receita, parâmetros, versão do código, checkpoint escolhido e métricas por classe no teste. `requirements.txt` é um *snapshot* amplo do ambiente de desenvolvimento; não é uma lista mínima validada para instalar um Pod vazio. O `Dockerfile` e o [guia do RunPod](runpod/S3.md) descrevem o ambiente remoto utilizado. Alterações de dependências exigem validação em ambiente limpo.

A documentação antiga da fase PAN está em [docs/archive/README_pan_legacy.md](docs/archive/README_pan_legacy.md). Ela é histórica; para executar um experimento, prevalecem a receita, o docstring do script e este guia.
