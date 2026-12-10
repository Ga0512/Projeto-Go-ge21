# WV Colinas: v4 com pesos leves

Treino em 2026-12-03, U-Net++ base 32, sete bandas, três classes, iniciado do zero. Dataset `wv_colinas_v4_7b_diverse` (1.400 treino, 315 validação, 318 teste). Código do Pod: commit `70d9821`. O run novo é `unetpp_wv_colinas_v4_diverse_borda_r5_a0p5_classes_leves`.

Em relação ao primeiro run do v4: LR 0,00015 → 0,0001; limite 20 → 35 épocas; paciência 7 → 12; aquecimento 2 → 3; CE com pesos de classe 1,00/1,15/1,05 (vegetação/não vegetação/água); CE na faixa de 5 px das fronteiras com peso 1,5×. Lote 24, WD 0,05, CE + Dice e seed 42 preservados. `--reamostrar-k 3` ficou uniforme por haver apenas uma cena. Melhor checkpoint: época 13; parada na 25.

## Teste comum do v3 (318 patches)

| Modelo | mIoU | IoU vegetação | IoU não vegetação | IoU água |
| --- | ---: | ---: | ---: | ---: |
| v3 `unetpp_wv_colinas_v3_lr1p5e4` | 0,7957 | 0,8387 | 0,6008 | 0,9475 |
| v4 inicial `unetpp_wv_colinas_v4_diverse` | 0,7864 | 0,8217 | 0,5745 | 0,9631 |
| v4 pesos leves | 0,7968 | 0,8335 | 0,5822 | 0,9748 |

Os pesos recuperaram 0,0104 de mIoU sobre o v4 inicial nesse teste. A diferença de 0,0011 diante do v3 é pequena; a não vegetação continua inferior ao v3. O ganho no agregado vem principalmente da água.

## Teste do v4 (318 patches)

| Modelo | mIoU | IoU vegetação | IoU não vegetação | IoU água |
| --- | ---: | ---: | ---: | ---: |
| v4 inicial | 0,8039 | 0,7858 | 0,6586 | 0,9674 |
| v4 pesos leves | 0,8053 | 0,7889 | 0,6478 | 0,9793 |

O ganho no mIoU do teste v4 também é pequeno (0,0014); a não vegetação caiu. Não há evidência de melhora relevante nessa classe. Os números dos dois testes não devem ser comparados entre si porque os patches são diferentes.

Relatórios: `../runs/unetpp_wv_colinas_v3_lr1p5e4/relatorio.json`, `../runs/unetpp_wv_colinas_v4_diverse/relatorio.json`, `../runs/unetpp_wv_colinas_v4_diverse_on_v3/relatorio_completo.json`, `../runs/unetpp_wv_colinas_v4_diverse_borda_r5_a0p5_classes_leves/relatorio.json` e `../runs/unetpp_wv_colinas_v4_diverse_borda_r5_a0p5_classes_leves_on_v3/relatorio_completo.json`. O checkpoint e os relatórios do run novo também estão no S3 sob `Models/unet_cnn/runs/unetpp_wv_colinas_v4_diverse_borda_r5_a0p5_classes_leves/`.

A inferência da cena inteira foi feita depois, com o checkpoint da época 13, passo 192 e ladrilho 4096, iguais ao mapa v3. Os arquivos estão em `../runs/unetpp_wv_colinas_v4_diverse_borda_r5_a0p5_classes_leves/cena_colinas_do_sul/` e a comparação dos mapas está em [wv_colinas_v3_vs_v4_mapas.md](wv_colinas_v3_vs_v4_mapas.md). O Pod foi encerrado.
