# Mapas WV Colinas: v3 × v4

Comparação pixel a pixel na mesma grade; isto mede concordância entre mapas, não acerto contra a amostragem manual.

[Prévia lado a lado](wv_colinas_v3_vs_v4_mapas.png): v3 à esquerda, v4 à direita.

- Grade: 78336 × 176256; pixels classificados em ambos: 3,840,586,840.
- Concordância entre pixels classificados em ambos: 95.45%.
- Mudaram de classe: 174,612,816 (4.55%).

| Classe | v3 (pixels) | v4 (pixels) | v3 (%) | v4 (%) |
|---|---:|---:|---:|---:|
| vegetação | 3,061,184,517 | 2,999,109,174 | 79.71% | 78.09% |
| não vegetação | 735,593,692 | 799,865,470 | 19.15% | 20.83% |
| água | 43,808,631 | 41,612,196 | 1.14% | 1.08% |

## Transições no mesmo pixel

| v3 → v4 | Vegetação | Não vegetação | Água |
|---|---:|---:|---:|
| vegetação | 2,944,363,407 | 115,028,578 | 1,792,532 |
| não vegetação | 53,484,319 | 681,950,163 | 159,210 |
| água | 1,261,448 | 2,886,729 | 39,660,454 |

Pixels classificados só no v3: 0.
Pixels classificados só no v4: 0.

Fonte: classes.tif de cada run. Códigos 3, 15 e 33; zero = sem dado.

## Teste rotulado comum do v3

Nos mesmos 318 patches de teste do v3, o mIoU foi 0,7957 no modelo v3 e
0,7968 no v4 com pesos leves. Por classe (v3 → v4): vegetação 0,8387 →
0,8335; não vegetação 0,6008 → 0,5822; água 0,9475 → 0,9748.
Portanto, a diferença de mIoU é pequena e o v4 não melhorou a classe
não vegetação nesse teste. A concordância entre os mapas acima não mede
acurácia: exige a amostragem manual para isso.
