#!/usr/bin/env bash
# Runs on one worker. The coordinator places this script and its inputs on shared storage.
set -euo pipefail
run_dir=$1 host=$2 action=$3
source "$run_dir/cluster.env"
dir="$run_dir/$host"
mkdir -p "$dir"
ip_var="HOST_IP_$host"
ip=${!ip_var}
master_var="HOST_IP_$SCHEDULER_HOST"
master=${!master_var}

# PID and kernel start time distinguish our process group from a reused PID.
start_service() {
  local name=$1 pid
  shift
  nohup setsid "$@" < /dev/null > "$dir/$name.log" 2>&1 &
  pid=$!
  echo "$pid $(awk '{print $22}' "/proc/$pid/stat")" > "$dir/$name.pid"
}

if [[ "$action" == check ]]; then
  [[ -x "$ENGINE_VENV/bin/vllm" && -d "$MODEL" ]]
  ports=()
  for ((i=0; i<ENGINES_PER_HOST; i++)); do ports+=("$((BASE_PORT+i))"); done
  if [[ "$host" == "$SCHEDULER_HOST" ]]; then
    [[ -x "$REDIS_SERVER" ]]
    ports+=("$REDIS_PORT")
    if [[ "$MODE" == store ]]; then ports+=("$MOONCAKE_MASTER_PORT"); fi
  fi
  "$ENGINE_VENV/bin/python" - "$ip" "${ports[@]}" <<'PYTHON'
import socket, sys
for port in sys.argv[2:]:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((sys.argv[1], int(port)))
PYTHON
  exit 0
fi

if [[ "$action" == ready ]]; then
  for ((i=0; i<ENGINES_PER_HOST; i++)); do
    read -r pid birth < "$dir/engine_$i.pid"
    for ((n=0; n<300; n++)); do
      kill -0 "$pid" || { tail "$dir/engine_$i.log" >&2; exit 1; }
      if curl --noproxy '*' -fs --max-time 3 "http://$ip:$((BASE_PORT+i))/health" >/dev/null; then break; fi
      sleep 2
    done
    ((n<300)) || { echo "timeout for ${host}_$i" >&2; exit 1; }
  done
  exit 0
fi

if [[ "$action" == stop ]]; then
  shopt -s nullglob
  for file in "$dir"/*.pid; do
    read -r pid birth < "$file"
    if [[ -r /proc/$pid/stat && $(awk '{print $22}' "/proc/$pid/stat") == "$birth" ]]; then
      kill -TERM -- "-$pid" 2>/dev/null || true
      for ((n=0; n<60; n++)); do
        ps -o stat= -g "$pid" | grep -q '^[[:space:]]*[^Z ]' || break
        sleep 1
      done
      if ps -o stat= -g "$pid" | grep -q '^[[:space:]]*[^Z ]'; then
        echo "process group $pid still active, see $dir" >&2
        exit 1
      fi
    fi
    rm "$file"
  done
  exit 0
fi

wait_service() {
  local name=$1 port=$2 pid birth
  read -r pid birth < "$dir/$name.pid"
  for ((n=0; n<60; n++)); do
    kill -0 "$pid" || { cat "$dir/$name.log" >&2; return 1; }
    if (echo > "/dev/tcp/$master/$port") 2>/dev/null; then return 0; fi
    sleep 1
  done
  return 1
}

if [[ "$action" == services ]]; then
  start_service redis "$REDIS_SERVER" --bind "$master" --port "$REDIS_PORT" \
    --save '' --appendonly no --protected-mode no
  wait_service redis "$REDIS_PORT"
  if [[ "$MODE" == store ]]; then
    start_service mooncake "$ENGINE_VENV/lib/python3.12/site-packages/mooncake/mooncake_master" \
      --port "$MOONCAKE_MASTER_PORT"
    wait_service mooncake "$MOONCAKE_MASTER_PORT"
  fi
  exit 0
fi

[[ "$action" == engines ]] || exit 2
export PYTHONHASHSEED=0 SSCHED_STATE_PERIOD_MS=50
export SSCHED_REDIS_URL="redis://$master:$REDIS_PORT/0"
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=5
args=(--served-model-name "$MODEL_NAME" --host "$ip" --tensor-parallel-size "$TP_SIZE"
      --trust-remote-code --dtype auto --gpu-memory-utilization "$GPU_MEM_UTIL"
      --max-model-len "$MAX_MODEL_LEN" --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
      --enable-prefix-caching --enable-prompt-tokens-details)
[[ -z "$HF_OVERRIDES" ]] || args+=(--hf-overrides "$HF_OVERRIDES")
[[ -z "$KV_BLOCKS_OVERRIDE" ]] || args+=(--num-gpu-blocks-override "$KV_BLOCKS_OVERRIDE")
if [[ "$MODE" == store ]]; then
  args+=(--kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
  export LMCACHE_CONFIG_FILE="$dir/lmcache.yaml" MOONCAKE_CONFIG_PATH="$dir/mooncake.json"
  export LMCACHE_USE_EXPERIMENTAL=True MC_IB_PCI_RELAXED_ORDERING=1
  export LMCACHE_INTERNAL_API_SERVER_ENABLED=True LMCACHE_INTERNAL_API_SERVER_HOST="$ip"
  segment=$((STORE_GB * 1024**3))
  cat > "$MOONCAKE_CONFIG_PATH" <<EOF
{"local_hostname":"$ip","metadata_server":"P2PHANDSHAKE","protocol":"rdma","device_name":"",
 "master_server_address":"$master:$MOONCAKE_MASTER_PORT","global_segment_size":$segment,
 "local_buffer_size":2147483648,"transfer_timeout":5}
EOF
  cat > "$LMCACHE_CONFIG_FILE" <<EOF
chunk_size: 256
local_cpu: true
max_local_cpu_size: ${STORE_GB}.0
remote_url: "mooncakestore://$master:$MOONCAKE_MASTER_PORT"
remote_serde: naive
store_location: RemoteBackend
retrieve_locations: [RemoteBackend]
extra_config:
  save_chunk_meta: false
  local_hostname: "$ip"
  metadata_server: P2PHANDSHAKE
  master_server_address: "$master:$MOONCAKE_MASTER_PORT"
  protocol: rdma
  device_name: ""
  global_segment_size: $segment
  local_buffer_size: 2147483648
EOF
fi
for ((i=0; i<ENGINES_PER_HOST; i++)); do
  export CUDA_VISIBLE_DEVICES
  CUDA_VISIBLE_DEVICES=$(seq -s, $((i*TP_SIZE)) $(((i+1)*TP_SIZE-1)))
  export SSCHED_ENGINE_ID="${host}_$i" MASTER_PORT=$((MASTER_PORT_BASE+i))
  export VLLM_PORT=$((VLLM_PORT_BASE+VLLM_PORT_STRIDE*i))
  export LMCACHE_INTERNAL_API_SERVER_PORT_START=$((LMCACHE_API_PORT_START+8*i))
  if (( i > 0 )); then sleep "$((TP_SIZE == 4 ? 60 : 2))"; fi
  start_service "engine_$i" "$ENGINE_VENV/bin/vllm" serve "$MODEL" --port "$((BASE_PORT+i))" "${args[@]}"
done
