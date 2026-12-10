# Rodar na GPU do RunPod

Os scripts do projeto não mudam. `train.py`, `avaliar.py` e
`inferencia_cena.py` continuam rodando aqui como sempre; esta pasta é só uma
casca que provisiona uma GPU remota e chama **os mesmos scripts** lá dentro,
com **os mesmos argumentos**.

```bash
# local
../Data/.venv/bin/python unet_cnn/train.py --nome X --dataset ../Data/dados/datasets/Y

# runpod
python runpod/jobs.py treinar --nome X --dataset Y
```

Nada é duplicado: se um script mudar, muda nos dois lugares ao mesmo tempo.

## Os dois arquivos

| | |
|---|---|
| `jobs.py` | define as tasks e a linha de comando. É o que você roda. |
| `subir.py` | envia código e dados para o volume, e traz resultados de volta. |

## Por que o volume espelha o repositório

Os scripts usam caminhos relativos (`../Data/dados/...` a partir de `Models/`).
Recriando o mesmo layout no volume, eles funcionam sem alteração:

```
/vol/Models/...                   código
/vol/Data/dados/datasets/...      datasets
/vol/Data/dados/wv1/...           rasters das cenas (só p/ inferência)
```

O volume é persistente: os dados sobem **uma vez** e ficam. Custa US$ 0,07 por
GB/mês.

---

## Preparar (uma vez)

### 1. Duas credenciais, e elas são diferentes

| para quê | onde pegar | formato |
|---|---|---|
| criar pods, rodar tasks | console → Settings → **API Keys** | `rpa_...` |
| **transferir arquivos** | console → **Credentials** → aba *S3 API keys* | `user_...` + `rps_...` |

A chave de API vai em `~/.runpod/config.toml`:

```toml
apikey = "rpa_..."
```

As chaves S3 vão em `~/.aws/credentials`, no perfil `runpod`:

```ini
[runpod]
aws_access_key_id = user_...
aws_secret_access_key = rps_...
```

> O secret do S3 só é exibido **uma vez**, na hora de criar. Se fechar a janela
> sem copiar, é preciso gerar outro.

### 2. Criar o volume

Pelo console (https://console.runpod.io/user/storage). Duas escolhas importam:

**Tamanho** — pode crescer depois, mas **não pode encolher**:

| conteúdo | tamanho |
|---|---|
| código (`Models/`) | ~100 MB |
| um dataset de WorldView (7 bandas) | ~18 GB |
| rasters para inferir a cena WV inteira | ~29 GB |

**Datacenter** — precisa estar nesta lista, ou a API S3 não funciona com ele:

```
EU-CZ-1  EU-RO-1  EUR-IS-1  EUR-NO-1  US-CA-2  US-GA-2  US-IL-1  US-KS-2
US-MD-1  US-MO-1  US-MO-2  US-NC-1   US-NC-2  US-NE-1  US-WA-1
```

E tem que ter a GPU que você quer. Anote o **ID do volume** e o **datacenter**:

```bash
export RUNPOD_VOLUME_ID=<id>
export RUNPOD_DATACENTER=US-GA-2
export RUNPOD_VOLUME=<nome>       # usado pelo jobs.py
export RUNPOD_GPU=A100            # opcional; padrão A100
```

### 3. Conferir o ambiente remoto ANTES de subir dezenas de GB

```bash
python runpod/jobs.py ambiente
```

Devolve a versão do torch, da CUDA, da **GDAL** e o que há no volume. O GDAL é
o ponto de risco: não é pacote pip comum, vem do sistema. Se não aparecer aqui,
o caminho alternativo é a imagem Docker do repositório (ver `../Dockerfile` e
`../docker/LEIAME.md`), passando `image=` em vez de `system_dependencies=`.

### 4. Encher o volume

```bash
python runpod/subir.py Models --para Models
python runpod/subir.py Data/dados/datasets/wv_jatai_v4 \
                       --para Data/dados/datasets/wv_jatai_v4
python runpod/subir.py --listar
```

O envio é **retomável**: compara nome e tamanho, pula o que já está lá. Se cair,
rode de novo.

---

## Usar

```bash
# treino
python runpod/jobs.py treinar --nome unetpp_wv_v4 --dataset wv_jatai_v4 \
       --base 32 --lote 16 --epocas 20 --borda-raio 24 --borda-alfa 4

# avaliação completa (treino, validação e teste)
python runpod/jobs.py avaliar --nome unetpp_wv_v4 --dataset wv_jatai_v4

# mapa da cena inteira
python runpod/jobs.py inferir --nome unetpp_wv_v4 --dataset wv_jatai_v4 \
       --imagem Data/dados/wv1/jatai/jatai_vantor_4674.tif \
       --texturas _wv2 --ladrilho 4096 --lote 32
```

Qualquer argumento que o `jobs.py` não reconhecer é repassado **inteiro** ao
script do projeto. Então tudo que funciona localmente funciona aqui.

Cada comando provisiona um pod, roda até terminar, **destrói o pod** e devolve
as métricas de teste. A conta corre enquanto roda.

### Trazer os resultados

```bash
python runpod/subir.py Models/unet_cnn/runs/unetpp_wv_v4 \
       --baixar --para Models/unet_cnn/runs/unetpp_wv_v4
```

---

## Armadilhas

**O `runpodctl` 2.1.6 não serve para upload.** O subcomando
`network-volume upload` só existe da v3.1.0 em diante, e o endpoint que a 2.1.6
usa (`rest.runpod.io`) nem resolve mais no DNS. Por isso `subir.py` usa a API
S3 por boto3, que é o caminho documentado.

**Texturas e imagem precisam ser as certas.** O mesmo cuidado que vale local
vale aqui: conferir o sufixo das texturas e qual PAN o dataset usa (está no
`receita.json`), senão o mapa sai errado **sem dar erro**. Ver
`memory/armadilhas-wv-jatai.md`.

**`aws s3 sync` tem problemas acima de ~10.000 arquivos** — por isso `subir.py`
envia arquivo a arquivo em vez de usar `sync`.

**O volume não é apagado** quando o app é removido, e continua sendo cobrado.
