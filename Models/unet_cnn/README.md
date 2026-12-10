# UNet++ e ferramentas de segmentação

Execute os comandos no WSL, a partir de `Models/`, com
`../Data/.venv/bin/python`. Consulte o bloco **Uso** do script antes de rodar.

## Estrutura

| Pasta | Finalidade |
| --- | --- |
| `unet_cnn/` | Pipeline principal: modelo, dados, treino, avaliação e inferência. `gerar_previa.py` gera o PNG do mapa. |
| `unet_cnn/tools/datasets/` | Preparação, seleção, conversão e auditoria de datasets. |
| `unet_cnn/tools/analysis/` | Diagnósticos e avaliações adicionais dos modelos. |
| `unet_cnn/experiments/fusion/` | Estudos de fusão, thresholds e visualizações. Não são parte automática do treino. |
| `unet_cnn/runs/<nome>/` | Resultados: checkpoints, métricas, logs e, quando há inferência, `cena_*/classes.tif`. |

Os scripts foram movidos da raiz para essas pastas sem alterar os rasters,
datasets ou runs existentes. Os comandos antigos que citam um script movido
devem usar o novo caminho. Receitas históricas dentro dos datasets continuam
registrando o caminho usado originalmente; o nome do arquivo permanece o
mesmo e permite localizá-lo nesta estrutura.

Exemplos:

```bash
../Data/.venv/bin/python unet_cnn/train.py --help
../Data/.venv/bin/python unet_cnn/tools/datasets/montar_dataset_selecionado.py --help
../Data/.venv/bin/python unet_cnn/tools/analysis/avaliar_probabilidades.py --help
../Data/.venv/bin/python unet_cnn/experiments/fusion/fusao_variacional_ndvi.py --help
```

Os imports e caminhos relativos dos scripts movidos foram ajustados para que
continuem encontrando `ambiente.py`, `dados.py`, `runs/` e `../Data`.
