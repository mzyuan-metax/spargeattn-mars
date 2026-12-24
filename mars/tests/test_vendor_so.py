"""Vendor reference .so behavior comparison (Arch1000 symbol aperture).

The vendor reference wheel ships a single prebuilt native extension whose
kernel symbols carry ONLY Arch1000 variants (no Arch1500/Arch1600). This test
pins that aperture plus the reference's import/behavior contract:

  1. the vendor .so exists and exports the pybind entry + the rewritten
     kernel symbols (run_sparge / Flash_fwd_sparge_params / kernel traits);
  2. symbol aperture: Arch1000 count > 0, Arch1500/Arch1600 count == 0;
  3. the vendor package imports in its own isolated venv and exposes the same
     public module surface as this port (module-face contract);
  4. a minimal behavior probe (fp16 output dtype + shape contract).

Numeric comparison against the vendor wheel is done by the oracle grid
(run_oracle_grid.sh + oracle_attrib.py), not here.

Skipped automatically when the vendor venv is absent.

Run (no GPU needed for the symbol checks; the probe uses one):
    CUDA_VISIBLE_DEVICES=1 HPCC_PATH=/opt/hpcc python mars/tests/test_vendor_so.py
"""
import os
import re
import subprocess
import sys

PASS = FAIL = 0
FAILURES = []
HOME = os.path.expanduser("~")
VENV = os.path.join(HOME, "venv-sparge-vendor")
VPY = os.path.join(VENV, "bin", "python")


def report(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


def find_vendor_so():
    sp = os.path.join(VENV, "lib", "python3.12", "site-packages")
    if not os.path.isdir(sp):
        return None
    for f in os.listdir(sp):
        if f.startswith("sparge_attn_cuda") and f.endswith(".so"):
            return os.path.join(sp, f)
    return None


def symbol_checks(so_path):
    print("== vendor .so symbol aperture ==")
    out = subprocess.run(["nm", "-D", so_path], capture_output=True, text=True).stdout
    lines = out.splitlines()
    report("nm -D produced symbols", len(lines) > 0, f"{len(lines)} symbols")

    def count(pat):
        return sum(1 for l in lines if re.search(pat, l))

    n1000 = count(r"Arch1000")
    n1500 = count(r"Arch1500")
    n1600 = count(r"Arch1600")
    report("Arch1000 symbols present", n1000 > 0, f"count={n1000}")
    report("no Arch1500 symbols", n1500 == 0, f"count={n1500}")
    report("no Arch1600 symbols", n1600 == 0, f"count={n1600}")

    report("pybind entry exported",
           any("PyInit_sparge_attn_cuda" in l for l in lines))
    report("run_sparge exported",
           any(re.search(r"run_sparge", l) for l in lines))
    report("Flash_fwd_sparge_params symbol",
           any("Flash_fwd_sparge_params" in l for l in lines))
    report("kernel traits (cute/hctlass rewrite)",
           any("Flash_fwd_kernel_traits" in l for l in lines))


def module_face_checks():
    print("== vendor package module face (isolated venv) ==")
    code = (
        "import spargeattention, sparge_attn_cuda;"
        "print('VER', spargeattention.__version__);"
        "from spargeattention import spargeattn;"
        "from spargeattention.triton.core import spargeattn_qk_int8_pv_fp16;"
        "from spargeattention.logger import mha_log;"
        "print('FACE OK')"
    )
    env = dict(os.environ)
    env.setdefault("HPCC_PATH", "/opt/hpcc")
    r = subprocess.run([VPY, "-c", code], capture_output=True, text=True, env=env)
    ok = r.returncode == 0 and "FACE OK" in r.stdout
    ver = ""
    for l in r.stdout.splitlines():
        if l.startswith("VER"):
            ver = l.split()[1]
    report("vendor import + module face", ok, f"version={ver} rc={r.returncode}")
    if not ok:
        print((r.stderr or r.stdout)[-500:])
    report("vendor version 2.0.1", ver == "2.0.1", ver)


def behavior_probe():
    print("== vendor behavior probe (fp16 dtype/shape contract) ==")
    code = (
        "import torch;"
        "from spargeattention import spargeattn;"
        "g=torch.Generator(device='cpu').manual_seed(0);"
        "q=torch.randn(1,128,2,128,generator=g).cuda().half().contiguous();"
        "k=torch.randn(1,128,2,128,generator=g).cuda().half().contiguous();"
        "v=torch.randn(1,128,2,128,generator=g).cuda().half().contiguous();"
        "o,lp=spargeattn(q,k,v,topk=0.8,return_lse=True);"
        "print('DTYPE',o.dtype,'SHAPE',tuple(o.shape),'LSE',tuple(lp.shape))"
    )
    env = dict(os.environ)
    env.setdefault("HPCC_PATH", "/opt/hpcc")
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    r = subprocess.run([VPY, "-c", code], capture_output=True, text=True, env=env)
    ok = r.returncode == 0 and "DTYPE torch.float16" in r.stdout \
        and "SHAPE (1, 128, 2, 128)" in r.stdout and "LSE (1, 2, 128)" in r.stdout
    report("vendor probe fp16 out + shapes", ok, r.stdout.strip().splitlines()[-1] if r.stdout else "")
    if not ok:
        print((r.stderr or "")[-500:])


def main():
    print(f"spargeattention-Mars vendor-reference checks (torch host {sys.version.split()[0]})")
    so = find_vendor_so()
    if so is None:
        print(f"SKIP: vendor venv not found at {VENV}")
        print("\nTOTAL: PASS=0 FAIL=0 (skipped)")
        sys.exit(0)
    print(f"vendor .so: {so} ({os.path.getsize(so)} bytes)")
    symbol_checks(so)
    module_face_checks()
    behavior_probe()
    print(f"\nTOTAL: PASS={PASS} FAIL={FAIL}")
    if FAILURES:
        print("FAILED:", FAILURES)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()