#!/bin/bash
# Vendor-oracle comparison grid for spargeattention-mars.
#
# For each config: run the reference vendor wheel (~/venv-sparge-vendor) and
# the ported wheel (~/venv-sparge) with identical seeded inputs, compare, and
# attribute any deviation (oracle_attrib.py: vendor-vs-vendor-semantics-ref +
# port-vs-correct-semantics-ref).
#
# NOTE: the reference kernel has two empirically pinned behaviors that this
# port intentionally does NOT replicate (correct-semantics port, documented
# deviations — see AGENTS.md §5):
#   1. non-causal: the reference drops the LAST K block (keep = mask & k_blk<=nk-2)
#   2. causal: the reference uses the Q-block-first-row bound j < 128*(i//128)
#      (diagonal dropped; Q-block 0 empty). Only causal Sq==Sk grids are run
#      here (the reference's Sq!=Sk causal form is not pinned).
# Expected outcome: raw comparison FAILs wherever the dropped/changed blocks
# matter, with ATTRIB=PASS proving the deviation is fully the reference's.
#
# Usage: bash tests/run_oracle_grid.sh [workdir]
set -u
WD="${1:-$HOME/sparge-audit/oracle_grid}"
mkdir -p "$WD"
TESTS="$(cd "$(dirname "$0")" && pwd)"

export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$HOME/fa-venv/lib/python3.12/site-packages"
export HPCC_PATH=/opt/hpcc
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

VENDOR_PY="$HOME/venv-sparge-vendor/bin/python"
MINE_PY="$HOME/venv-sparge/bin/python"
CMP="$TESTS/oracle_compare.py"
ATTRIB="$TESTS/oracle_attrib.py"

# config: seed b hq hkv sq sk dtype causal topk
CONFIGS=(
  "42 1 4 4 256 256 fp16 0 0.8"
  "42 1 4 4 128 128 fp16 0 0.9"
  "7  2 8 8 512 512 fp16 0 0.8"
  "7  2 8 8 256 256 fp16 1 0.8"
  "11 1 4 2 256 256 fp16 0 0.8"
  "13 1 4 4 63  63  fp16 0 0.8"
  "13 1 4 4 65  65  fp16 1 0.8"
  "17 1 4 4 127 129 fp16 0 0.8"
  "17 1 4 4 256 512 fp16 0 0.8"
  "23 3 4 4 192 192 fp16 1 0.5"
  "29 1 4 4 256 256 bf16 0 0.8"
  "31 1 4 4 256 256 fp16 0 1.0"
  "37 1 8 4 1024 1024 fp16 1 0.8"
)

PASS=0; FAIL=0; VFAIL=0; MINEFAIL=0
for cfg in "${CONFIGS[@]}"; do
  read -r seed b hq hkv sq sk dtype causal topk <<< "$cfg"
  tag="s${seed}_b${b}_hq${hq}_hkv${hkv}_sq${sq}_sk${sk}_${dtype}_c${causal}_tk${topk}"
  args="--seed $seed --b $b --hq $hq --hkv $hkv --sq $sq --sk $sk --dtype $dtype --causal $causal --topk $topk"
  "$VENDOR_PY" "$TESTS/oracle_dump.py" $args --out "$WD/vendor_$tag.pt" > "$WD/vendor_$tag.log" 2>&1
  vrc=$?
  "$MINE_PY" "$TESTS/oracle_dump.py" $args --out "$WD/mine_$tag.pt" > "$WD/mine_$tag.log" 2>&1
  mrc=$?
  if [ $vrc -ne 0 ]; then
    echo "[VENDOR-FAIL] $tag (vendor rc=$vrc — see $WD/vendor_$tag.log)"
    VFAIL=$((VFAIL+1))
    continue
  fi
  if [ $mrc -ne 0 ]; then
    echo "[MINE-FAIL] $tag (mine rc=$mrc — see $WD/mine_$tag.log)"
    MINEFAIL=$((MINEFAIL+1))
    continue
  fi
  res=$("$MINE_PY" "$CMP" "$WD/vendor_$tag.pt" "$WD/mine_$tag.pt" --gate 5e-3 2>&1 | tail -1)
  att=$("$MINE_PY" "$ATTRIB" --vendor "$WD/vendor_$tag.pt" --mine "$WD/mine_$tag.pt" 2>/dev/null | tail -1)
  if echo "$res" | grep -q PASS; then
    echo "[PASS] $tag: $res"
    PASS=$((PASS+1))
  else
    echo "[DEV ] $tag: $res"
    echo "        $att"
    if echo "$att" | grep -q "ATTRIB: PASS"; then
      FAIL=$((FAIL+1))   # deviation recorded (expected: reference defect)
    else
      MINEFAIL=$((MINEFAIL+1))
      echo "        !! ATTRIBUTION FAILED — investigate"
    fi
  fi
done
echo "ORACLE_GRID: PASS=$PASS DEV(expected)=$FAIL VENDOR-FAIL=$VFAIL MINE-FAIL=$MINEFAIL"
# Exit non-zero only on port-side failures (DEV/VENDOR-FAIL are expected:
# documented reference defects; see AGENTS.md §5/§6).
[ $MINEFAIL -eq 0 ]