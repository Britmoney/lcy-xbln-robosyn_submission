#!/bin/bash
# ----------------------------------------------------------------------------
# bash eval.sh <task_name> <setting> <train_config> <model_name> <checkpoint_path> <physical_gpu_id> [extra_opts...]
# bash eval.sh click_bell random pi05_base_robosynchallenge_full pi05 /nas/checkpoints/pi05/20000 3 --max_episodes 50
# ----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
EMBODICHAIN_ROOT="${EMBODICHAIN_ROOT:-$WORKSPACE_ROOT/EmbodiChain}"
VENV_DIR="$SCRIPT_DIR/.venv"
if [[ -z "${PYTHON_BIN:-}" && -x "$VENV_DIR/bin/python" ]]; then
    PYTHON_BIN="$VENV_DIR/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python}"
fi

POLICY_NAME=pi05

TASK_NAME="${1}"
SETTING="${2}"
TRAIN_CONFIG="${3}"
MODEL_NAME="${4}"
CHECKPOINT_PATH="${5}"
if [[ $# -lt 6 || -z "${6}" ]]; then
    echo "Error: a physical_gpu_id argument is required" >&2
    exit 1
fi
GPU_ID="${6}"

shift 6
EXTRA_ARGS=("$@")

# DexSim consumes gpu_id as a physical CUDA and Vulkan ordinal. Masking CUDA
# remaps its CUDA ordinal but not Vulkan's physical index, so leave devices
# visible and forward the physical ID below.
unset CUDA_VISIBLE_DEVICES
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# PI0.5 uses this physical ID to restore JAX parameters onto one GPU instead
# of the restore_params default replicated mesh over every visible device.
export ROBOSYN_POLICY_GPU="$GPU_ID"
# Pin Warp before evaluator imports DexSim; its import-time kernels otherwise
# use Warp's cuda:0 default while DexSim expects a physical GPU ordinal.
export ROBOSYN_SIM_GPU_ID="$GPU_ID"
: "${ROBOSYN_DEXSIM_HOME:?source /home/lcy/robosyn/storage.env before running eval.sh}"
export HOME="$ROBOSYN_DEXSIM_HOME"
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json


echo "========================================="
echo "  π0.5 Policy Evaluation"
echo "  Task:       $TASK_NAME ($SETTING)"
echo "  Config:     $TRAIN_CONFIG / $MODEL_NAME"
echo "  Checkpoint: $CHECKPOINT_PATH"
echo "  GPU:        $GPU_ID"
echo "========================================="

if [[ -z "$CHECKPOINT_PATH" ]]; then
    echo "Error: checkpoint_path argument is required" >&2
    exit 1
fi
if [[ ! -d "$CHECKPOINT_PATH" ]]; then
    echo "Error: checkpoint_path is not an existing directory: $CHECKPOINT_PATH" >&2
    exit 1
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Error: cannot find Python command: $PYTHON_BIN" >&2
    exit 1
fi

export PI0_VENV_DIR="$VENV_DIR"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/policy:$SCRIPT_DIR/src:$SCRIPT_DIR/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$EMBODICHAIN_ROOT" ]]; then
    export PYTHONPATH="$EMBODICHAIN_ROOT:$PYTHONPATH"
fi
cd "$REPO_ROOT" # move to RoboSynChallenge root

# Launch JAX in a separate, CUDA-masked process. In eval_sandbox the selected
# physical accelerator is the namespace's sole logical CUDA device (ordinal 0),
# so a host physical ID would hide every device and force JAX onto CPU.
if [[ -n "${ROBOSYN_SANDBOX_PHYSICAL_GPU_ID:-}" ]]; then
    POLICY_SERVER_CUDA_VISIBLE_DEVICES=0
else
    POLICY_SERVER_CUDA_VISIBLE_DEVICES="$GPU_ID"
fi
POLICY_SERVER_PORT=$((18000 + GPU_ID))
POLICY_SERVER_LOG="${ROBOSYN_LOG_ROOT:-/tmp}/pi05_policy_server_${POLICY_SERVER_PORT}_$(date +%Y%m%d_%H%M%S).log"
printf 'PI0.5 policy server CUDA_VISIBLE_DEVICES=%s (sandbox physical GPU=%s)\n' \
    "$POLICY_SERVER_CUDA_VISIBLE_DEVICES" "${ROBOSYN_SANDBOX_PHYSICAL_GPU_ID:-none}"
env -u ROBOSYN_POLICY_GPU CUDA_VISIBLE_DEVICES="$POLICY_SERVER_CUDA_VISIBLE_DEVICES" \
    "$PYTHON_BIN" "$SCRIPT_DIR/scripts/serve_policy.py" \
    --port "$POLICY_SERVER_PORT" \
    policy:checkpoint --policy.config "$TRAIN_CONFIG" --policy.dir "$CHECKPOINT_PATH" \
    > "$POLICY_SERVER_LOG" 2>&1 &
POLICY_SERVER_PID=$!
cleanup_policy_server() {
    kill "$POLICY_SERVER_PID" 2>/dev/null || true
    wait "$POLICY_SERVER_PID" 2>/dev/null || true
}
trap cleanup_policy_server EXIT INT TERM
printf 'PI0.5 policy server PID=%s PORT=%s LOG=%s\n' "$POLICY_SERVER_PID" "$POLICY_SERVER_PORT" "$POLICY_SERVER_LOG"

PYTHONWARNINGS=ignore::UserWarning \
"$PYTHON_BIN" scripts/eval_policy.py \
    --config policy/$POLICY_NAME/deploy_policy.yml \
    --overrides \
    --task_name "$TASK_NAME" \
    --setting "$SETTING" \
    --model_name "$MODEL_NAME" \
    --train_config_name "$TRAIN_CONFIG" \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --gpu_id "$GPU_ID" \
    --policy_server_port "$POLICY_SERVER_PORT" \
    "${EXTRA_ARGS[@]}"
