# U-Net++ de 7 bandas: acurácia global e matrizes de confusão

Resultados dos quatro modelos solicitados, extraídos dos `relatorio.json` existentes. As métricas vêm dos **patches rotulados de validação e teste**, com o checkpoint da melhor época de cada run. Elas não são uma avaliação da cena inteira inferida. Pixels sem rótulo ficam fora da contagem. Não houve novo treino ou inferência para este documento.

[PNG em alta resolução: quatro matrizes de confusão do teste](matrizes_confusao_unetpp_7b_teste.png). A cor mostra o percentual por classe real; cada célula também contém a contagem de pixels.

**Leitura das matrizes:** cada linha é a classe **real** e cada coluna é a classe **prevista**. A diagonal contém os acertos. As três classes são Vegetação (`3`), Não vegetação (`15`) e Água (`33`). A acurácia global (OA) é a soma da diagonal dividida pela soma de todas as células.

| Cena | Sensor | Run selecionado | Dataset | Melhor época | OA validação | OA teste | Pixels de teste |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Colinas do Sul | SPOT-5 | `unetpp_spot5_colinas_v33` | `spot5_colinas_v33_7b_fusion` | 26 | 93,46% | 94,46% | 33.945.856 |
| Colinas do Sul | WorldView | `unetpp_wv_colinas_v3_lr1p5e4` | `wv_colinas_v3_7b_split_agua` | 8 | 89,42% | 87,56% | 82.982.132 |
| Jataí | SPOT-5 | `unetpp_spot5_jatai_v28_borda_r5_a4_veg5` | `spot5_jatai_v28_7b_v1v2` | 4 | 95,40% | 86,71% | 27.525.120 |
| Jataí | WorldView | `unetpp_wv_v4` | `wv_jatai_v4` | 5 | 98,73% | 92,11% | 78.148.172 |

## Colinas do Sul · SPOT-5 v33

[Relatório](../runs/unetpp_spot5_colinas_v33/relatorio.json) · [receita do dataset](../../../Data/dados/datasets/spot5_colinas_v33_7b_fusion/receita.json) · [mapa GeoTIFF](../runs/unetpp_spot5_colinas_v33/unetpp_spot5_colinas_v33/classes.tif).

**Validação — OA 93,46%; 32.868.367 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **24.050.648** | 804.126 | 445.213 |
| Não vegetação | 865.222 | **2.500.849** | 9 |
| Água | 32.665 | 3.271 | **4.166.364** |

**Teste — OA 94,46%; 33.945.856 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **25.301.744** | 864.064 | 102.952 |
| Não vegetação | 875.920 | **3.025.217** | 248 |
| Água | 29.401 | 6.884 | **3.739.426** |

## Colinas do Sul · WorldView v3

Foi usado o run v3 `lr1p5e4`, que tem relatório e mapa da cena. O outro treino posterior da série v3 (`lr7e5_borda_r12_a4_b32_e70_p45`) não gerou mapa local.

[Relatório](../runs/unetpp_wv_colinas_v3_lr1p5e4/relatorio.json) · [receita do dataset](../../../Data/dados/datasets/wv_colinas_v3_7b_split_agua/receita.json) · [mapa GeoTIFF](../runs/unetpp_wv_colinas_v3_lr1p5e4/unetpp_wv_colinas_v3_colinas_do_sul/classes.tif).

**Validação — OA 89,42%; 82.364.074 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **54.268.397** | 4.814.112 | 18.709 |
| Não vegetação | 3.816.761 | **15.864.435** | 14.400 |
| Água | 32.500 | 21.218 | **3.513.542** |

**Teste — OA 87,56%; 82.982.132 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **53.662.121** | 5.849.546 | 179.241 |
| Não vegetação | 4.264.599 | **15.231.861** | 465 |
| Água | 23.573 | 5.328 | **3.765.398** |

## Jataí · SPOT-5 v28

Foi usado o run de 7 bandas que gerou o mapa final. O fine-tuning posterior `unetpp_spot5_jatai_v28_ft70_borda_r2_a1_veg2_agua5` usa uma seleção diferente do dataset e não gerou mapa local.

[Relatório](../runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/relatorio.json) · [receita do dataset](../../../Data/dados/datasets/spot5_jatai_v28_7b_v1v2/receita.json) · [mapa GeoTIFF](../runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/unetpp_spot5_jatai_v28_borda_r5_a4_veg5_cena_jatai/classes.tif).

**Validação — OA 95,40%; 27.525.120 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **6.948.139** | 716.640 | 17.467 |
| Não vegetação | 489.305 | **19.243.802** | 13.202 |
| Água | 27.692 | 2.556 | **66.317** |

**Teste — OA 86,71%; 27.525.120 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **5.371.227** | 3.131.367 | 24.908 |
| Não vegetação | 453.635 | **18.420.224** | 20.490 |
| Água | 23.353 | 3.087 | **76.829** |

## Jataí · WorldView v4

[Relatório](../runs/unetpp_wv_v4/relatorio.json) · [receita do dataset](../../../Data/dados/datasets/wv_jatai_v4/receita.json) · [mapa GeoTIFF](../runs/unetpp_wv_v4/cena_jatai/unetpp_wv_v4cena_jatai_classes.tif).

**Validação — OA 98,73%; 78.343.431 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **17.795.502** | 571.279 | 5.804 |
| Não vegetação | 355.057 | **59.278.666** | 13.717 |
| Água | 49.141 | 3.204 | **271.061** |

**Teste — OA 92,11%; 78.148.172 pixels**

| Classe real ↓ / prevista → | Vegetação | Não vegetação | Água |
| --- | ---: | ---: | ---: |
| Vegetação | **16.933.364** | 2.586.797 | 52.898 |
| Não vegetação | 2.963.394 | **54.842.134** | 498.871 |
| Água | 65.121 | 1.007 | **204.586** |

As quatro OAs foram calculadas em **conjuntos de teste diferentes**. Por isso, diferenças entre cenas ou sensores não medem diretamente qual modelo é melhor.
