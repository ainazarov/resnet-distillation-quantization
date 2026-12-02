# Clean-environment checks performed for HW2

All checks below executed successfully on 2026-12-02. They loaded existing immutable model artifacts; they did not retrain or re-export models or rerun full-test accuracy.

## Windows eager checkpoint check

From the repository root in PowerShell:

```powershell
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" -m pip check
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" hw2/verify_environment.py --mode eager --output results/hw2/reproducibility/cpu-smoke.json
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" -m pip freeze --all
```

`pip check` exited with code 0 and printed `No broken requirements found.` Its output is preserved in `cpu-pip-check.txt`; the installed package inventory is `cpu-pip-freeze.txt`. `cpu-pyvenv.cfg` records Python 3.11.0 and `include-system-site-packages = false`. `cpu-smoke.json` reports `status: passed`, validates checkpoint and JPEG hashes and records 101/101 ordered top-three matches for both the teacher and distilled student.

## Linux/WSL2 serialized-model runtime check

Executed through the configured remote-compute SSH connection. The snapshot contains copies of the checked reference JSON/JPEG inputs and teacher PTE, plus read-only-use links to the existing distilled PTEs. This keeps the historical artifacts untouched. From the remote repository root:

```bash
.venv-hw2-repro/bin/python -m pip check
.venv-hw2-repro/bin/python verify_hw2_environment.py --repo hw2-repro-snapshot --mode exports --output results/hw2/reproducibility/exports-smoke.json
.venv-hw2-repro/bin/python -m pip freeze --all
```

`verify_hw2_environment.py` is an exact uploaded copy of `hw2/verify_environment.py`. `pip check` exited with code 0 and printed `No broken requirements found.` Its output is `export-pip-check.txt`; the full inventory is `export-pip-freeze.txt`. `export-pyvenv.cfg` records Python 3.11.11 and `include-system-site-packages = false`. `exports-smoke.json` reports `status: passed` and 101/101 ordered matches for teacher, distilled, FP32-control and INT8 roles. Distilled and FP32-control are the same byte-identical export, so this is three unique model files, not four independent architectures.

The checker runs FP32 input tensors with batch 1, four intra-op and one inter-op thread, checks finite 101-logit outputs, compares every JPEG hash and validates each PTE hash against its export manifest. Equal logits are resolved by lower class index. Timing is intentionally not reported by this smoke test.

## Historical training environment and source checks

`training-environment.json` is a read-only inventory of the existing RTX environment. Installed distribution metadata omits the local CUDA suffix; `torch_runtime_version` and `torchvision_runtime_version` retain the actual `+cu130` strings. CUDA availability and the RTX 4070 Ti SUPER were checked without running training.

`source-checks.json` records AST equality against the HW1 commit for `train.py` and `android/quantize_student.py`: only explanatory comments were added. It also records successful syntax compilation of the new smoke checker. The original training, accuracy and export results are not rewritten by these checks.

For portable setup, model downloads, export regeneration and benchmark commands, see [hw2/README.md](../../../hw2/README.md). The original portable-operator/XNNPACK export audits and the new four-model Android parity checks supplement these environment checks.
