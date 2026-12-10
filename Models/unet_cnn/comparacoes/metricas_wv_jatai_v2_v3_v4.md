# Jataí WorldView: evolução de 3 para 7 bandas

Comparação dos runs `unetpp_wv_ft`, `unetpp_wv_v3_borda` e `unetpp_wv_v4`, usando as métricas do **patch inteiro** registradas nos relatórios existentes. Os três datasets têm o mesmo `manifest.csv` (SHA-256 `651409DDC8C60476EDC15B90E628FD12FB0C1DE875EE9F62D1140925E872C68A`): são os mesmos 2.000 patches, máscaras e splits, com 1.400 para treino, 300 para validação e 300 para teste. Não houve novo treino nem inferência para este resumo.

| Bandas | Run | Dataset | Melhor época | Validação OA / mIoU | Teste OA / mIoU | Mapa da cena |
| ---: | --- | --- | ---: | --- | --- | --- |
| 3 | `unetpp_wv_ft` | `wv_jatai_v2` | 1 | 0,8719 / 0,7103 | 0,9134 / 0,5903 | Não encontrado no run |
| 4 | `unetpp_wv_v3_borda` | `wv_jatai_v3` | 14 | 0,9821 / 0,8339 | 0,9200 / 0,6115 | [classes.tif](../runs/unetpp_wv_v3_borda/cena_jatai/classes.tif) · [mapa.png](../runs/unetpp_wv_v3_borda/cena_jatai/mapa.png) |
| 7 | `unetpp_wv_v4` | `wv_jatai_v4` | 5 | 0,9873 / 0,9075 | 0,9211 / 0,6329 | [classes.tif](../runs/unetpp_wv_v4/cena_jatai/unetpp_wv_v4cena_jatai_classes.tif) · [classes.png](../runs/unetpp_wv_v4/cena_jatai/unetpp_wv_v4cena_jatai_classes.png) |

No mesmo teste, o mIoU aumentou **0,0212** de 3 para 4 bandas e **0,0214** de 4 para 7 bandas; a diferença total foi **0,0426**. A validação subiu mais que o teste. As condições de treinamento também mudaram entre os runs, portanto os números **não isolam o efeito das bandas**.

## Entradas consideradas

### 3 bandas · `unetpp_wv_ft`

**Formato do patch:** GeoTIFF 512×512×3, EPSG:4674; resolução nominal ~0,49 m. Máscara: GeoTIFF de uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente.
**Imagem na receita:** `dados/wv1/jatai/jatai_vantor_4674.tif`. **Máscara:** `dados/wv1/jatai/blocos/mascara_gt_cena.vrt`.

### 4 bandas · `unetpp_wv_v3_borda`

**Formato do patch:** GeoTIFF 512×512×4, EPSG:4674; resolução nominal ~0,49 m. Máscara: GeoTIFF de uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente → NDVI_stdDev.
**Imagem na receita:** `dados/wv1/jatai/jatai_vantor_4674.tif`. **Máscara:** `dados/wv1/jatai/blocos/mascara_gt_cena.vrt`.
**Banda adicional registrada:** `dados/spot5/jatai/original/jatai_ndvi_std_utm22s.tif`, alinhada aos patches WorldView.

### 7 bandas · `unetpp_wv_v4`

**Formato do patch:** GeoTIFF 512×512×7, Float32, EPSG:4674; resolução nominal ~0,49 m. Máscara: GeoTIFF Byte de uma banda.
**Stack, na ordem:** PAN → GLCM_Entropia → Rugosidade_STD_Gradiente → NDVI_median → NDVI_min → NDVI_max → NDVI_stdDev.
**Imagem na receita:** `dados/wv1/jatai/jatai_vantor_4674.tif`. **Máscara:** `dados/wv1/jatai/blocos/mascara_gt_cena.vrt`.
**Fonte adicional registrada:** `NDVI_Temporal_Landsat5_Jatai_2007_2008.tif` (o caminho salvo na receita aponta para Downloads).

## Métricas por classe (patch inteiro)

Precisão = acertos entre os pixels preditos na classe. Recall = acertos entre os pixels reais da classe; nos relatórios, aparece como `acuracia` por classe. A ordem das classes é vegetação, não vegetação, água.

| Run | Split | Classe | Precisão | Recall | F1 | IoU |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 3 bandas | validação | Vegetação | 0,6752 | 0,8763 | 0,7627 | 0,6164 |
| 3 bandas | validação | Não vegetação | 0,9581 | 0,8714 | 0,9127 | 0,8394 |
| 3 bandas | validação | Água | 0,9259 | 0,7137 | 0,8060 | 0,6751 |
| 3 bandas | teste | Vegetação | 0,9212 | 0,7480 | 0,8256 | 0,7030 |
| 3 bandas | teste | Não vegetação | 0,9246 | 0,9697 | 0,9466 | 0,8987 |
| 3 bandas | teste | Água | 0,1800 | 0,7384 | 0,2895 | 0,1692 |
| 4 bandas | validação | Vegetação | 0,9959 | 0,9289 | 0,9612 | 0,9253 |
| 4 bandas | validação | Não vegetação | 0,9809 | 0,9989 | 0,9898 | 0,9799 |
| 4 bandas | validação | Água | 0,6328 | 0,9124 | 0,7473 | 0,5966 |
| 4 bandas | teste | Vegetação | 0,9015 | 0,7981 | 0,8467 | 0,7341 |
| 4 bandas | teste | Não vegetação | 0,9416 | 0,9607 | 0,9511 | 0,9067 |
| 4 bandas | teste | Água | 0,1953 | 0,9603 | 0,3246 | 0,1938 |
| 7 bandas | validação | Vegetação | 0,9778 | 0,9686 | 0,9732 | 0,9477 |
| 7 bandas | validação | Não vegetação | 0,9904 | 0,9938 | 0,9921 | 0,9843 |
| 7 bandas | validação | Água | 0,9329 | 0,8381 | 0,8830 | 0,7905 |
| 7 bandas | teste | Vegetação | 0,8483 | 0,8651 | 0,8566 | 0,7492 |
| 7 bandas | teste | Não vegetação | 0,9549 | 0,9406 | 0,9477 | 0,9006 |
| 7 bandas | teste | Água | 0,2706 | 0,7557 | 0,3985 | 0,2488 |

No teste, a IoU de vegetação foi **0,7030 → 0,7341 → 0,7492**; a de água, **0,1692 → 0,1938 → 0,2488**. A não vegetação atingiu **0,9067** no modelo de 4 bandas e **0,9006** no de 7. Água representa apenas **0,35%** dos pixels rotulados de teste segundo a receita, o que ajuda a contextualizar a precisão baixa nessa classe.
