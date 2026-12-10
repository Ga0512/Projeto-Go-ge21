# WV Colinas: mesmo teste do v2

Todos os modelos usam os mesmos 300 patches de teste de `wv_colinas_v2`. As imagens e máscaras de teste do v1 são byte a byte idênticas às do v2 (SHA-256 dos 600 GeoTIFFs), então o relatório existente do v1 é diretamente comparável.

| Run | OA | mIoU | IoU veg | IoU não veg | IoU água | F1 veg | F1 não veg | F1 água |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unetpp_wv_colinas_v1 | 0.8719 | 0.7563 | 0.8419 | 0.5938 | 0.8333 | 0.9142 | 0.7451 | 0.9091 |
| unetpp_wv_colinas_v2 | 0.8615 | 0.7544 | 0.8286 | 0.5780 | 0.8567 | 0.9062 | 0.7326 | 0.9228 |
| unetpp_wv_colinas_v2_borda_r8_a1_classes_1_1p5_2 | 0.8581 | 0.7360 | 0.8230 | 0.5807 | 0.8043 | 0.9029 | 0.7348 | 0.8916 |
| unetpp_wv_colinas_v2_lr1e4_borda_r8_a1 | 0.8689 | 0.7540 | 0.8387 | 0.5855 | 0.8378 | 0.9123 | 0.7386 | 0.9117 |
| unetpp_wv_colinas_v3_lr1p5e4 | 0.8742 | 0.7689 | 0.8431 | 0.6085 | 0.8552 | 0.9149 | 0.7566 | 0.9219 |
| unetpp_wv_colinas_v3_split_agua | 0.8551 | 0.7490 | 0.8163 | 0.5905 | 0.8401 | 0.8989 | 0.7425 | 0.9131 |

Pixels rotulados por avaliação: 78263966.
