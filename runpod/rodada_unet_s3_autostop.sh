#!/usr/bin/env bash
# Executa a rodada de treino, avaliacao e inferencia e desliga o Pod ao sair.
# Uso (no WSL, a partir de Models/; tambem vale dentro do Pod):
#   bash ../runpod/rodada_unet_s3_autostop.sh --dataset ... --nome ... --imagem ...
set -Eeuo pipefail

POD_ID=${RUNPOD_POD_ID:?RUNPOD_POD_ID ausente}
RUNPOD_API_KEY=${RUNPOD_API_KEY:?RUNPOD_API_KEY ausente}
VOLUME_ID=${RUNPOD_VOLUME_ID:-}
VOLUME_DATACENTER=${RUNPOD_DATACENTER:-}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODELS="$ROOT/Models"
PY="$ROOT/Data/.venv/bin/python"

NAME=""
PREV=""
for ARG in "$@"; do
    if [[ "$PREV" == --nome ]]; then NAME="$ARG"; break; fi
    PREV="$ARG"
done
[[ -n "$NAME" && "$NAME" != */* ]] || { echo 'faltou --nome simples' >&2; exit 2; }
LOG="$MODELS/unet_cnn/runs/$NAME/dispatch.log"
mkdir -p "$(dirname "$LOG")"

stop_pod() {
    python3 - "$POD_ID" <<'PY'
import json
import os
import sys
import time
from urllib.request import Request, urlopen

pod = sys.argv[1]
key = os.environ['RUNPOD_API_KEY']
for attempt in range(4):
    request = Request(
        f'https://api.runpod.io/v2/pods/{pod}/action',
        data=json.dumps({'action': 'stop'}).encode(),
        headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urlopen(request, timeout=25) as response:
            print(f'[autostop] HTTP {response.status}', flush=True)
        break
    except Exception as exc:
        if attempt == 3:
            raise
        print(f'[autostop] tentativa {attempt + 1}: {exc}', flush=True)
        time.sleep(5)
PY
}

if [[ ${1:-} == --stop-only ]]; then stop_pod; exit 0; fi

finish() {
    status=$?
    trap - EXIT
    echo "[fim] codigo=$status; desligando Pod $POD_ID" | tee -a "$LOG"
    if [[ -n "$VOLUME_ID" && -n "$VOLUME_DATACENTER" ]]; then
        "$PY" "$ROOT/runpod/subir.py" "$LOG" \
            --para "Models/unet_cnn/runs/$NAME/dispatch.log" \
            --volume "$VOLUME_ID" \
            --datacenter "$VOLUME_DATACENTER" --forcar >> "$LOG" 2>&1 || true
    else
        echo '[autostop] volume S3 não configurado; log de dispatch ficou no Pod' >> "$LOG"
    fi
    stop_pod >> "$LOG" 2>&1 || echo '[autostop] FALHOU; parar Pod manualmente' >> "$LOG"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT TERM

# Caso o processo principal desapareca sem acionar a trap, limita o tempo do Pod.
( sleep 57600; bash "$0" --stop-only --nome "$NAME" ) > "${LOG%.log}.watchdog.log" 2>&1 < /dev/null &

exec > >(tee -a "$LOG") 2>&1
echo "[inicio] $(date -u +%FT%TZ) Pod=$POD_ID run=$NAME"
cd "$MODELS"
"$PY" -u "$ROOT/runpod/rodada_unet_s3.py" "$@"
