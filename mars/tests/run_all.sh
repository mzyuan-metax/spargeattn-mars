#!/bin/bash
# One-click functional test runner for spargeattention-mars (Mars HTHPCC port).
#
# Steps (each recorded PASS/FAIL/SKIP; a SUMMARY is always printed):
#   1 env_probe     torch/triton import + device availability (no compute)
#   2 track1        mars/tests/test_spargeattn.py  (vs dequantized-exact sparse ref)
#   3 pipeline_ops  mars/tests/test_pipeline_ops.py (block-selection pipeline stages)
#   4 api_contract  mars/tests/test_api_contract.py (public API + contract gates)
#   5 vendor_so     mars/tests/test_vendor_so.py   (vendor .so aperture; self-skips)
#   6 oracle_grid   mars/tests/run_oracle_grid.sh  (vendor oracle + attribution)
#
# Environment (auto-exported; override via env):
#   HPCC_PATH=/opt/hpcc  PYTHONPATH=<hpcc torch venv site-packages>
#   CUDA_VISIBLE_DEVICES=1 (GPU under test)  PYTHON=<port venv python>
#   SKIP_ORACLE=1 skips step 6; STEP_TIMEOUT=<s> per-step timeout (default 3600)
#
# GPU queue discipline: the whole run holds /home/test/.gpu-test.lock via
# `flock -w 7200` (single re-exec, arguments passed explicitly).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

# --- relative-path self-check (runner must resolve to the repo root) ---
if [ ! -f "$ROOT/setup.py" ] || [ ! -d "$ROOT/spargeattention" ]; then
    echo "FATAL: $ROOT does not look like the spargeattention-mars repo root" >&2
    exit 2
fi

# --- flock re-exec (once; explicit args, no arg loss) ---
LOCK="${GPU_LOCK:-$HOME/.gpu-test.lock}"
if [ "${SPARGE_UNDER_LOCK:-0}" != "1" ] && command -v flock >/dev/null 2>&1; then
    export SPARGE_UNDER_LOCK=1
    exec flock -w 7200 "$LOCK" bash "$HERE/run_all.sh" "$@"
fi

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-$HOME/fa-venv/lib/python3.12/site-packages}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PY="${PYTHON:-$HOME/venv-sparge/bin/python}"
VENDOR_PY="$HOME/venv-sparge-vendor/bin/python"
STEP_TIMEOUT="${STEP_TIMEOUT:-3600}"

RESULTS=()
run_step() {
    local name="$1"; shift
    echo ""
    echo "==================== STEP: $name ===================="
    local rc=0
    timeout "$STEP_TIMEOUT" "$@" || rc=$?
    if [ $rc -eq 0 ]; then
        RESULTS+=("PASS  $name")
    elif [ $rc -eq 124 ]; then
        RESULTS+=("TIMEOUT $name")
    else
        RESULTS+=("FAIL  $name (rc=$rc)")
    fi
}

# 1) env probe
run_step env_probe "$PY" - <<'EOF'
import torch, triton, spargeattention, sparge_attn_cuda
print("torch:", torch.__version__)
print("triton:", triton.__version__)
print("spargeattention:", spargeattention.__version__)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
x = torch.ones(4, device="cuda")
assert float(x.sum()) == 4.0
print("env_probe OK")
EOF

# 2) track 1: vs dequantized-exact sparse reference (136 checks)
run_step track1 "$PY" "$HERE/test_spargeattn.py"

# 3) block-selection pipeline stages
run_step pipeline_ops "$PY" "$HERE/test_pipeline_ops.py"

# 4) public API surface + contract gates
run_step api_contract "$PY" "$HERE/test_api_contract.py"

# 5) vendor .so aperture (self-skips without the vendor venv)
run_step vendor_so "$PY" "$HERE/test_vendor_so.py"

# 6) vendor oracle grid (skip without vendor venv or SKIP_ORACLE=1)
if [ ! -x "$VENDOR_PY" ]; then
    RESULTS+=("SKIP  oracle_grid (vendor venv absent)")
elif [ "${SKIP_ORACLE:-0}" = "1" ]; then
    RESULTS+=("SKIP  oracle_grid (SKIP_ORACLE=1)")
else
    run_step oracle_grid bash "$HERE/run_oracle_grid.sh" "${ORACLE_WD:-$HOME/sparge-audit/oracle_grid}"
fi

echo ""
echo "==================== SUMMARY ===================="
for r in "${RESULTS[@]}"; do echo "$r"; done
NFAIL=0
for r in "${RESULTS[@]}"; do
    case "$r" in FAIL*|TIMEOUT*) NFAIL=$((NFAIL+1));; esac
done
if [ $NFAIL -eq 0 ]; then
    echo "RUN_ALL: OK (${#RESULTS[@]} steps)"
    exit 0
else
    echo "RUN_ALL: FAILED ($NFAIL steps)"
    exit 1
fi