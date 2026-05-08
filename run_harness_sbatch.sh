#!/bin/bash
#SBATCH -J harness_eval
#SBATCH -o logs/harness_eval_%j.out
#SBATCH -e logs/harness_eval_%j.err
#SBATCH -p A100
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G

set -euo pipefail

module load cuda/12.9.1
module load Anaconda3/2025.06

source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate harness

cd /data2/group_王翔/xjh/projects/student_package

export HF_HOME="/backup/group_王翔/xjh/huggingface"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export NO_PROXY="127.0.0.1,localhost,0.0.0.0"
export no_proxy="${NO_PROXY}"

MODEL_PATH="/backup/group_王翔/xjh/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
PORT="${PORT:-8000}"
HOST="127.0.0.1"

echo "========== Node =========="
hostname
nvidia-smi

echo "========== Static Check =========="
python -m py_compile solution.py

echo "========== Starting vLLM =========="
python -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name Qwen3-8B \
  --host "${HOST}" \
  --port "${PORT}" \
  --trust-remote-code \
  --max-model-len 10240 \
  > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
trap 'kill "${VLLM_PID}" >/dev/null 2>&1 || true' EXIT

echo "========== Waiting for vLLM health =========="
for i in $(seq 1 180); do
  if python - <<PY
import urllib.request
try:
    urllib.request.urlopen("http://${HOST}:${PORT}/health", timeout=2).read()
except Exception:
    raise SystemExit(1)
PY
  then
    echo "vLLM is ready after ${i} checks."
    break
  fi
  if ! kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    echo "vLLM exited early. Last log lines:"
    tail -n 120 "logs/vllm_${SLURM_JOB_ID}.log"
    exit 1
  fi
  sleep 5
  if [ "${i}" -eq 180 ]; then
    echo "Timed out waiting for vLLM. Last log lines:"
    tail -n 120 "logs/vllm_${SLURM_JOB_ID}.log"
    exit 1
  fi
done

echo "========== LLM Smoke =========="
python llm_client.py

echo "========== Quick DEV Run =========="
python run.py --runs 1 --workers 10

if [ "${RUN_FULL:-1}" = "1" ]; then
  echo "========== Full DEV Run =========="
  python run.py --runs 4 --workers 20
else
  echo "========== Full DEV Run Skipped =========="
fi

echo "========== Job Finished =========="
