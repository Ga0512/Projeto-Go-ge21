# Atenção configurável na U-Net e na U-Net++

O módulo `attention.py` contém `InputBandAttention`, `ChannelAttention`,
`SpatialAttention`, `CBAM` e `AttentionRouter`. As mesmas opções de posição
funcionam em `unet_cnn/train.py` e `runpod/rodada_unet_s3.py`:

| Opção | Efeito |
| --- | --- |
| `--attention-input` | Atenção de canal nas bandas originais de entrada |
| `--attention-encoder` | CBAM após cada bloco do encoder |
| `--attention-decoder` | CBAM após cada bloco do decoder |
| `--attention-nodes e1 x03` | CBAM apenas nos blocos indicados; combina com as opções acima |

A U-Net aceita os nós `e0` a `e3` no encoder, `bot` no gargalo e `d0` a `d3`
no decoder. A U-Net++ aceita `e0` a `e3` e `x01`, `x11`, `x21`, `x02`, `x12`,
`x03`. A saída `bot` da U-Net++ atual não chega à predição; por isso ela não
recebe atenção.

Para treinar apenas com CBAM no encoder, use `--attention-encoder` sem as
opções de entrada e decoder. Não é necessário editar o modelo.

A atenção de entrada usa softmax entre as bandas: os sete pesos somam 1 em
cada patch. O CBAM nas características aprendidas usa portas sigmoid
independentes. `--attention-input-mode sigmoid` reproduz os modelos antigos
com atenção de entrada. O modo é gravado no checkpoint; modelos antigos sem
esse campo são lidos como sigmoid, preservando suas predições. Os canais do
encoder e do decoder já representam características aprendidas e não
correspondem diretamente às bandas originais.

Checkpoints sem atenção continuam carregando. Os nomes antigos dos pesos de
atenção são traduzidos durante a leitura. Os checkpoints novos registram as
posições escolhidas em `args`.

## Treino comparável em Colinas SPOT-5

O run de referência é `unetpp_spot5_colinas_v28`. O dataset tem sete bandas:
PAN, entropia GLCM, rugosidade de gradiente e quatro estatísticas temporais
do NDVI. A receita de referência usou seed 42, base 32, lote 32, 30 épocas,
paciência 10, aquecimento 2, raio de borda 5, alfa de borda 4 e
reamostragem k=3. Com apenas uma cena, k=3 resulta em sorteio uniforme.

Uso no WSL, a partir de `Models/`:

```bash
../Data/.venv/bin/python unet_cnn/train.py \
  --nome unetpp_spot5_colinas_v28_input_decoder_attention \
  --dataset ../Data/dados/datasets/spot5_colinas_v28 \
  --arquitetura unetpp --base 32 \
  --attention-input --attention-decoder \
  --lote 32 --lote-val 64 --epocas 30 --paciencia 10 --aquecimento 2 \
  --reamostrar --reamostrar-k 3 --borda-raio 5 --borda-alfa 4 \
  --dados-na-ram --seed 42
```

Para testar somente o encoder, substitua as duas opções de atenção por
`--attention-encoder`. Compare no mesmo split de teste. Uma época num dataset
pequeno verifica se o código executa; não estima a qualidade da segmentação.

## Auditoria dos pesos das bandas

```bash
../Data/.venv/bin/python unet_cnn/tools/analysis/audit_attention.py \
  --name unetpp_spot5_colinas_v28_input_decoder_attention \
  --dataset ../Data/dados/datasets/spot5_colinas_v28
```

`attention_validation.csv` e `attention_test.csv` registram os sete pesos
por patch, a soma, o identificador, a cena e as frações de classe. Para runs
softmax, a auditoria verifica que a soma seja 1 em cada patch. Os arquivos
`_summary.json` agrupam os pesos por banda e pela classe majoritária. Esses
pesos são portas adaptativas, não medidas causais de importância: para medir
o efeito de retirar uma banda, faça uma ablação dessa banda. O fluxo RunPod
envia os arquivos de auditoria ao S3 quando `--attention-input` está ativo.

O checkpoint `unetpp_spot5_colinas_v28_attn_input_decoder` usa sigmoid e seus
pesos auditados não somam 1. Um experimento softmax precisa de outro nome e
treino do zero; normalizar o CSV depois não altera o modelo treinado.
