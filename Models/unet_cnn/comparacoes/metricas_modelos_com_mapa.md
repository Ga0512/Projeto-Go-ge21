# Quatro modelos com mapa final — métricas essenciais

Seleção: Colinas SPOT-5 usa o v32 de sete bandas **sem fusão VT**, escolhido para este resumo; nas outras combinações, o último run com mapa local. A avaliação vem dos `relatorio.json` existentes, com o checkpoint da melhor época. Não houve novo treino nem inferência.

| Cena / sensor | Run | Época | Validação OA / mIoU | Teste OA / mIoU | Mapa |
| --- | --- | ---: | --- | --- | --- |
| Colinas · SPOT-5 | `unetpp_spot5_colinas_v32` | 19 | 0,9341 / 0,8083 | 0,9468 / 0,8498 | [classes.tif](../runs/unetpp_spot5_colinas_v32/unetpp_spot5_colinas_v32/classes.tif) |
| Colinas · WorldView | `unetpp_wv_colinas_v1` | 3 | 0,8932 / 0,5979 | 0,8719 / 0,7563 | [classes.tif](../runs/unetpp_wv_colinas_v1/cena_colinas_do_sul/classes.tif) |
| Jataí · SPOT-5 | `unetpp_spot5_jatai_v28_borda_r5_a4_veg5` | 4 | 0,9540 / 0,7696 | 0,8671 / 0,6498 | [classes.tif](../runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/unetpp_spot5_jatai_v28_borda_r5_a4_veg5_cena_jatai/classes.tif) |
| Jataí · WorldView | `unetpp_wv_v4` | 5 | 0,9873 / 0,9075 | 0,9211 / 0,6329 | [classes.tif](../runs/unetpp_wv_v4/cena_jatai/unetpp_wv_v4cena_jatai_classes.tif) |

No mesmo teste de Colinas SPOT-5, o v32 ficou ligeiramente acima do v33 com fusão VT: mIoU 0,8498 contra 0,8430.

## Entradas consideradas

### Colinas · SPOT-5

Run `unetpp_spot5_colinas_v32` · dataset [spot5_colinas_v32_7b](../../../Data/dados/datasets/spot5_colinas_v32_7b/receita.json) · [relatório](../runs/unetpp_spot5_colinas_v32/relatorio.json) · [log](../runs/unetpp_spot5_colinas_v32/log.csv).

**Formato do patch:** GeoTIFF 256×256×7, Float32, 2,5 m, EPSG:32722. Máscara: GeoTIFF Byte, uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente → NDVI_median → NDVI_min → NDVI_max → NDVI_stdDev.
**Fonte de imagem na receita:** `dados/spot5/colinas_do_sul/original/colinasdosul_sirgas_utm22s.tif`. **Máscara:** `dados/spot5/colinas_do_sul/mascara_amostra_v1.tif`.
**Fonte adicional:** `dados/spot5/colinas_do_sul/original/NDVI_Temporal_Landsat5_Colinas_do_Sul_2007_2008.tif`. As quatro estatísticas de NDVI foram adicionadas ao stack sem fusão VT.

### Colinas · WorldView

Run `unetpp_wv_colinas_v1` · dataset [wv_colinas_v1](../../../Data/dados/datasets/wv_colinas_v1/receita.json) · [relatório](../runs/unetpp_wv_colinas_v1/relatorio.json) · [log](../runs/unetpp_wv_colinas_v1/log.csv).

**Formato do patch:** GeoTIFF 512×512×7, Float32, EPSG:4674; resolução nominal ~0,49 m. Máscara: GeoTIFF Byte, uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente → NDVI_median → NDVI_min → NDVI_max → NDVI_stdDev.
**Fonte de imagem na receita:** `dados/wv1/colinas_do_sul/colinasdosul_vantor_4674.tif`. **Máscara:** `dados/wv1/colinas_do_sul/blocos/mascara_gt_cena.vrt`.
**Fonte adicional:** `dados/wv1/colinas_do_sul/ndvi/NDVI_Temporal_Landsat5_Colinas_do_Sul_2007_2008.tif`.

### Jataí · SPOT-5

Run `unetpp_spot5_jatai_v28_borda_r5_a4_veg5` · dataset [spot5_jatai_v28_7b_v1v2](../../../Data/dados/datasets/spot5_jatai_v28_7b_v1v2/receita.json) · [relatório](../runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/relatorio.json) · [log](../runs/unetpp_spot5_jatai_v28_borda_r5_a4_veg5/log.csv).

**Formato do patch:** GeoTIFF 256×256×7, Float32, 2,5 m, EPSG:31982. Máscara: GeoTIFF Byte, uma banda.
**Stack, na ordem:** PAN → IDM → Sum_Average → NDVI_Median → NDVI_Minimum → NDVI_StdDev → MNDWI_median.
**Fonte de imagem na receita:** `/mnt/d/Projects/projeto-go/Data/dados/spot5/jatai/original/jatai_spot5_mosaico_7b_29_11.tif`. **Máscara:** `/mnt/d/Projects/projeto-go/Data/dados/spot5/jatai/mascara_amostra_v2.tif`.
**Formato observado:** o patch GeoTIFF está em Float32 no disco, embora a receita declare `image_dtype=float16`.

### Jataí · WorldView

Run `unetpp_wv_v4` · dataset [wv_jatai_v4](../../../Data/dados/datasets/wv_jatai_v4/receita.json) · [relatório](../runs/unetpp_wv_v4/relatorio.json) · [log](../runs/unetpp_wv_v4/log.csv).

**Formato do patch:** GeoTIFF 512×512×7, Float32, EPSG:4674; resolução nominal ~0,49 m. Máscara: GeoTIFF Byte, uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente → NDVI_median → NDVI_min → NDVI_max → NDVI_stdDev.
**Fonte de imagem na receita:** `dados/wv1/jatai/jatai_vantor_4674.tif`. **Máscara:** `dados/wv1/jatai/blocos/mascara_gt_cena.vrt`.
**Fonte adicional:** `/mnt/c/Users/gabriel.cicotoste/Downloads/NDVI_Temporal_Landsat5_Jatai_2007_2008.tif`.

## Métricas por classe (patch inteiro)

Precisão = acertos entre os pixels preditos na classe; recall = acertos entre os pixels reais da classe. A ordem das classes é vegetação, não vegetação, água.

| Cena / sensor | Split | Classe | Precisão | Recall | F1 | IoU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Colinas · SPOT-5 | validacao | Vegetação | 0,9688 | 0,9450 | 0,9568 | 0,9171 |
| Colinas · SPOT-5 | validacao | Não vegetação | 0,7282 | 0,7844 | 0,7553 | 0,6068 |
| Colinas · SPOT-5 | validacao | Água | 0,9102 | 0,9889 | 0,9479 | 0,9010 |
| Colinas · SPOT-5 | teste | Vegetação | 0,9683 | 0,9632 | 0,9657 | 0,9338 |
| Colinas · SPOT-5 | teste | Não vegetação | 0,7761 | 0,7961 | 0,7860 | 0,6474 |
| Colinas · SPOT-5 | teste | Água | 0,9786 | 0,9890 | 0,9838 | 0,9681 |
| Colinas · WorldView | validacao | Vegetação | 0,9092 | 0,9534 | 0,9308 | 0,8705 |
| Colinas · WorldView | validacao | Não vegetação | 0,8363 | 0,7156 | 0,7712 | 0,6276 |
| Colinas · WorldView | validacao | Água | 0,5228 | 0,4047 | 0,4562 | 0,2955 |
| Colinas · WorldView | teste | Vegetação | 0,9153 | 0,9131 | 0,9142 | 0,8419 |
| Colinas · WorldView | teste | Não vegetação | 0,7421 | 0,7481 | 0,7451 | 0,5938 |
| Colinas · WorldView | teste | Água | 0,9386 | 0,8814 | 0,9091 | 0,8333 |
| Jataí · SPOT-5 | validacao | Vegetação | 0,9307 | 0,9044 | 0,9174 | 0,8474 |
| Jataí · SPOT-5 | validacao | Não vegetação | 0,9640 | 0,9746 | 0,9692 | 0,9403 |
| Jataí · SPOT-5 | validacao | Água | 0,6838 | 0,6868 | 0,6853 | 0,5212 |
| Jataí · SPOT-5 | teste | Vegetação | 0,9184 | 0,6299 | 0,7473 | 0,5965 |
| Jataí · SPOT-5 | teste | Não vegetação | 0,8546 | 0,9749 | 0,9108 | 0,8362 |
| Jataí · SPOT-5 | teste | Água | 0,6286 | 0,7440 | 0,6814 | 0,5168 |
| Jataí · WorldView | validacao | Vegetação | 0,9778 | 0,9686 | 0,9732 | 0,9477 |
| Jataí · WorldView | validacao | Não vegetação | 0,9904 | 0,9938 | 0,9921 | 0,9843 |
| Jataí · WorldView | validacao | Água | 0,9328 | 0,8381 | 0,8830 | 0,7904 |
| Jataí · WorldView | teste | Vegetação | 0,8483 | 0,8651 | 0,8566 | 0,7492 |
| Jataí · WorldView | teste | Não vegetação | 0,9549 | 0,9406 | 0,9477 | 0,9006 |
| Jataí · WorldView | teste | Água | 0,2705 | 0,7557 | 0,3984 | 0,2487 |
