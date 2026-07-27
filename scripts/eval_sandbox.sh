#!/usr/bin/env bash
# Run a command with exactly one physical NVIDIA GPU device node visible.
#
# Usage:
#   scripts/eval_sandbox.sh <physical_gpu_id> -- <command> [args...]
#
# The command runs in a fresh user/mount namespace.  CUDA and NVML enumerate
# the selected physical GPU as logical GPU 0, so DexSim invocations inside the
# sandbox must use --gpu_id 0 and ROBOSYN_SIM_GPU_ID=0. The launcher refuses
# GPU 7 and normally refuses GPUs 0 and 1. A caller may explicitly permit 0 or
# 1 for a single allocation with ROBOSYN_EVAL_SANDBOX_ALLOW_PROTECTED=1 after
# independently verifying that the selected card has no compute applications.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_ROOT="$(cd "$REPO_ROOT/.." && pwd)"
STORAGE_ENV="$WORKSPACE_ROOT/storage.env"

if [[ -f "$STORAGE_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$STORAGE_ENV"
fi

usage() {
    cat >&2 <<'EOF'
Usage: scripts/eval_sandbox.sh <physical_gpu_id> -- <command> [args...]

Creates a rootless user/mount namespace with a clean /dev. Only the selected
NVIDIA GPU node, NVIDIA control/UVM nodes, matching DRM render node (if known),
and NVIDIA capability nodes are bound into it. Standard pseudo-devices come
from bwrap --dev; no other GPU node is visible.

Inside the sandbox the selected physical GPU is CUDA ordinal 0. Pass --gpu_id 0
and set ROBOSYN_SIM_GPU_ID=0 for DexSim. Do not use CUDA_VISIBLE_DEVICES to
select a physical GPU inside the sandbox.
EOF
}

if [[ $# -lt 3 || "$2" != "--" ]]; then
    usage
    exit 2
fi

GPU_ID="$1"
shift 2

if [[ ! "$GPU_ID" =~ ^[0-9]+$ ]]; then
    echo "error: physical_gpu_id must be an integer, got '$GPU_ID'" >&2
    exit 2
fi
case "$GPU_ID" in
    7)
        echo "error: GPU 7 is protected and may not be selected" >&2
        exit 2
        ;;
    0|1)
        if [[ "${ROBOSYN_EVAL_SANDBOX_ALLOW_PROTECTED:-}" != "1" ]]; then
            echo "error: GPU $GPU_ID requires ROBOSYN_EVAL_SANDBOX_ALLOW_PROTECTED=1" >&2
            exit 2
        fi
        ;;
esac

if ! command -v bwrap >/dev/null 2>&1; then
    echo "error: bubblewrap (bwrap) is required for the rootless device sandbox" >&2
    exit 1
fi
if ! unshare -Urm true; then
    echo "error: unprivileged user/mount namespaces are unavailable" >&2
    exit 1
fi

GPU_NODE="/dev/nvidia${GPU_ID}"
REQUIRED_NVIDIA_NODES=(
    "$GPU_NODE"
    /dev/nvidiactl
    /dev/nvidia-uvm
    /dev/nvidia-uvm-tools
    /dev/nvidia-modeset
)
for node in "${REQUIRED_NVIDIA_NODES[@]}"; do
    if [[ ! -c "$node" ]]; then
        echo "error: required NVIDIA device node is missing: $node" >&2
        exit 1
    fi
done

# Resolve the selected NVIDIA PCI address to the corresponding DRM render node.
# NVIDIA headless Vulkan normally works without DRM, but exposing the matching
# render node allows Vulkan ICD paths that require it without exposing another GPU.
DRM_RENDER_NODE=""
if command -v nvidia-smi >/dev/null 2>&1; then
    PCI_BUS_ID="$(nvidia-smi --id="$GPU_ID" --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]' || true)"
    # nvidia-smi prints PCI domains as eight hexadecimal digits while Linux
    # /dev/dri/by-path uses the canonical four-digit domain spelling.
    PCI_BUS_ID="${PCI_BUS_ID/#00000000:/0000:}"
    DRM_LINK="/dev/dri/by-path/pci-${PCI_BUS_ID}-render"
    if [[ -n "$PCI_BUS_ID" && -c "$DRM_LINK" ]]; then
        DRM_RENDER_NODE="$(readlink -f "$DRM_LINK")"
    fi
fi

BWRAP_ARGS=(
    --die-with-parent
    # Each policy evaluator starts its websocket server at port 18000 because
    # this namespace exposes its selected accelerator as logical GPU 0.
    # Isolate networking so parallel sandboxes have independent loopbacks and
    # cannot bind or connect to one another's policy server.
    --unshare-net
    --dev-bind / /
    --dev /dev
    # bwrap --dev omits /dev/shm. DexSim's shared-engine renderer requires
    # POSIX shared memory after Vulkan initialization; use a private tmpfs.
    --tmpfs /dev/shm
)

# /dev contains bwrap's standard pseudo-devices only at this point. Bind the
# selected NVIDIA devices, never the other /dev/nvidia[0-9] nodes.
for node in "${REQUIRED_NVIDIA_NODES[@]}"; do
    BWRAP_ARGS+=(--dev-bind "$node" "$node")
done

if [[ -n "$DRM_RENDER_NODE" ]]; then
    BWRAP_ARGS+=(--dir /dev/dri --dev-bind "$DRM_RENDER_NODE" "$DRM_RENDER_NODE")
fi

# Capability nodes are needed by some NVIDIA driver paths. Bind every existing
# capability node; they are not per-GPU accelerator nodes and do not provide a
# path to /dev/nvidia0..7.
if [[ -d /dev/nvidia-caps ]]; then
    BWRAP_ARGS+=(--dir /dev/nvidia-caps)
    shopt -s nullglob
    for cap in /dev/nvidia-caps/*; do
        if [[ -c "$cap" ]]; then
            BWRAP_ARGS+=(--dev-bind "$cap" "$cap")
        fi
    done
    shopt -u nullglob
fi

export ROBOSYN_SANDBOX_PHYSICAL_GPU_ID="$GPU_ID"
printf 'eval_sandbox: physical GPU %s is logical GPU 0 inside the namespace\n' "$GPU_ID" >&2
if [[ -n "$DRM_RENDER_NODE" ]]; then
    printf 'eval_sandbox: binding matching DRM render node %s\n' "$DRM_RENDER_NODE" >&2
fi
exec bwrap "${BWRAP_ARGS[@]}" -- "$@"
