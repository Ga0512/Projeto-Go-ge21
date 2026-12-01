# RunPod: fluxo atual com GPU Pod e Network Volume S3

O caminho para novas rodadas é [S3.md](S3.md): um GPU Pod direto executa
`rodada_unet_s3.py`, que baixa o dataset do Network Volume, treina, avalia,
faz a inferência e envia os artefatos ao volume. O wrapper
`rodada_unet_s3_autostop.sh` tenta parar o Pod ao terminar. O código vem do
repositório Git; o volume guarda dados e resultados.

| Arquivo | Papel |
| --- | --- |
| `subir.py` | Enviar, listar e baixar objetos pela API S3 do volume |
| `rodada_unet_s3.py` | Rodada completa no GPU Pod |
| `rodada_unet_s3_autostop.sh` | Encadear rodada e parada do Pod |
| `executar_s3.py` | Wrapper de baixo nível para um comando isolado |
| `jobs.py`, `rodar.py` | Protótipo anterior de execução serverless |

O guia serverless original está em
[docs/archive/runpod_serverless_legacy.md](../docs/archive/runpod_serverless_legacy.md).
Ele não representa o caminho atual e contém preços e disponibilidade históricos.
