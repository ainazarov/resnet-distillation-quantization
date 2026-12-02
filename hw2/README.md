# HW2: reproduce the measurements

The accompanying [HW2 PDF](../HW2_Report_Nazarov.pdf) uses HW1 as its starting point and integrates the implementation details and new measurements into the relevant sections. The [HW1 submission](https://github.com/ainazarov/resnet-distillation-quantization/tree/90d96734aca17be97d682731c1dab116453006d0) remains unchanged. Run regeneration commands in a separate checkout: several original scripts intentionally replace their default outputs. Retain the submitted results when comparing a new run.

## What was checked for HW2

Two newly created Python virtual environments, without system site packages, successfully loaded the saved models, verified model and JPEG SHA-256 values, and reproduced the ordered top three on all 101 mobile JPEGs. These are compatibility checks, **not** new training runs or full-test accuracy measurements.

| Environment | Python | Main packages | Actual check |
|---|---|---|---|
| Windows CPU, clean venv | 3.11.0 | torch 2.5.1+cpu; torchvision 0.20.1+cpu; Pillow 11.3.0 | Teacher and distilled eager checkpoints: 101/101 ordered triples each |
| Linux/WSL2 export runtime, clean venv | 3.11.11 | torch 2.14.0+cpu; torchvision 0.29.0+cpu; ExecuTorch 1.5.1; torchao 0.18.0; Pillow 13.0.0 | Teacher, distilled FP32 and distilled INT8 PTEs: 101/101 each; the byte-identical FP32 control also passed |
| Existing RTX training environment, inventoried only | 3.10.20 | torch runtime 2.12.0+cu130; torchvision runtime 0.27.0+cu130; Pillow 12.1.1 | CUDA 13.0 and NVIDIA GeForce RTX 4070 Ti SUPER detected; no retraining |

Both clean environments passed `python -m pip check`. Their complete installed-package inventories and machine-readable outcomes are in [results/hw2/reproducibility](../results/hw2/reproducibility). The training inventory distinguishes installed distribution versions from CUDA runtime build strings. The plain CE model is additionally covered by the four-model Android comparison and its existing [export parity audit](../results/android_ce/export.json).

The full-test scores are the preserved evaluations of all 25,250 test images: [teacher](../results/teacher-test.json), [two students](../results/student_test.json), [FP32 export](../results/android_ptq/resnet18_fp32_test.json), and [INT8 export](../results/android_ptq/resnet18_int8_test.json). The student/export CSV files retain individual predictions. HW2 adds the [direct phone comparison and process-memory measurements](../results/hw2/android/), rather than substituting a 101-image smoke check for test accuracy.

## Dependencies and a fresh checkout

All commands below start at the repository root, the directory containing `train.py`. Download the teacher from the same pinned Hugging Face revision. Student checkpoints, labels, calibration manifest, benchmark JPEGs and saved reference predictions are already committed. The full dataset and `.pte` exports are not committed.

```bash
mkdir -p assets
source_url=https://huggingface.co/ilian-hadzhidimitrov/food-classifier-resnet50/resolve/d945125805c9748ce6a5d49e2bb2fb8fd738c2eb
curl -fL "$source_url/resnet50_food101_best.pt" -o assets/resnet50_food101_best.pt
curl -fL "$source_url/classes_food101.txt" -o assets/classes_food101.txt
```

CPU inspection and eager smoke check, Bash:

```bash
python3.11 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install -r hw2/requirements-cpu.txt
.venv-cpu/bin/python -m pip check
.venv-cpu/bin/python hw2/verify_environment.py --mode eager --output results/hw2/repeat/cpu-smoke.json
```

The actually tested Windows equivalent, PowerShell:

```powershell
py -3.11 -m venv "$env:TEMP/food101-hw2-cpu-env"
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" -m pip install -r hw2/requirements-cpu.txt
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" -m pip check
& "$env:TEMP/food101-hw2-cpu-env/Scripts/python.exe" hw2/verify_environment.py --mode eager --output results/hw2/repeat/cpu-smoke.json
```

ExecuTorch export/runtime environment, Bash on Linux/WSL2:

```bash
python3.11 -m venv .venv-export
.venv-export/bin/python -m pip install -r hw2/requirements-export.txt
.venv-export/bin/python -m pip check
```

The requirement files pin the principal packages and explicitly add the official PyTorch CPU or CUDA 13.0 wheel index; other packages resolve through PyPI. The `*-pip-freeze.txt` evidence files record all installed transitive versions for the successful smoke checks. For an exact package replay, install the appropriate freeze file with the same CPU index; the file includes pip and setuptools versions too. Python and OS versions are recorded in the JSON evidence.

## Reproduce training and full-test accuracy

Use the RTX host for training. This recipe matches the recorded CUDA runtime builds; HW2 inventoried the existing training environment, rather than creating a third clean environment or repeating training.

```bash
python3.10 -m venv .venv-training
.venv-training/bin/python -m pip install -r hw2/requirements-training.txt
source .venv-training/bin/activate
python -c "from torchvision.datasets import Food101; Food101('data', download=True)"
python train.py --role init --output runs/retrained
python evaluate.py --teacher assets/resnet50_food101_best.pt --output results/repeat/teacher-test.json
python train.py --role all --output runs/retrained
```

Use an initially empty `runs/retrained` directory. `--role all` then trains both students and evaluates the validation-selected checkpoints on the official test set; all new checkpoints and results stay under that directory. Without `--output`, the script finds the committed completed runs and reuses them (or rejects a different configuration), so that is not a fresh training experiment. For evaluation of the committed students alone use `python train.py --role test`. The original Food-101 archive SHA-256 is `d97d15e438b7f4498f96086a4f7e2fa42a32f2712e87d3295441b2b6314053a4`.

The split is 70,700 fitting / 5,050 validation / 25,250 test photos. Both students reload one saved initialization, including the new 101-class head, and use seed 42, the same augmented batches, AdamW, four epochs, batch 96, learning rate 0.0003 and weight decay 0.01. Validation top-3 selects a checkpoint; top-1 and then the earlier epoch break ties. Training uses BF16 autocast, evaluation FP32. GPU kernels can produce small variation between repeated training runs; the supplied checkpoint hashes identify the exact reported models.

The control minimizes cross-entropy. Distillation uses `0.5 * CE + 0.5 * T**2 * KL`, with `T=2`, teacher-to-student KL, `batchmean` reduction and log-softmax student input. The frozen teacher receives the same augmented image in `eval()` and `no_grad()`. The temperature softens class probabilities and the `T²` factor compensates for gradient scaling. Comments at the implementation in [train.py](../train.py) explain these choices. Distillation changes training, not the student's inference graph; compare the CE and KD students to isolate its quality effect.

## Reproduce static INT8 export and test it

Use the export environment, the full dataset at `data/food-101`, and the committed selected checkpoints. These commands are for the separate regeneration checkout. The original input references let the exporters check prediction parity before producing new files. This recipe reproduces exports of the reported weights; the fresh training recipe above stores different weights separately. Evaluating newly trained weights on the phone requires generating new reference predictions and export manifests for those weights instead of comparing them against the committed references.

```bash
source .venv-export/bin/activate
python android/export_models.py
python android/export_control.py
python android/prepare_calibration.py
python android/quantize_student.py
python hw2/verify_environment.py --mode exports --output results/hw2/repeat/exports-smoke.json
python android/evaluate_export.py android/app/src/precision/assets/models/resnet18_fp32.pte
python android/evaluate_export.py android/app/src/precision/assets/models/resnet18_int8.pte
```

PTQ uses the already-trained distilled weights without a backward pass. The 505 calibration JPEGs (five per class) come only from the fitting split. All images use short-side resize 255, center crop 224×224 and ImageNet normalization. The flow is `prepare_pt2e` → representative forward passes → `convert_pt2e` → XNNPACK lowering. It fixes activation scales and uses per-output-channel INT8 weights. The export audit checks actual serialized INT8 operations: 20 convolutions and one linear layer in one XNNPACK partition. The code is commented in [quantize_student.py](../android/quantize_student.py); [inspect_xnnpack.py](../android/inspect_xnnpack.py) checks the graph instead of inferring precision from file size.

Both Python and Android rank equal logits by ascending class index. This matters when interpreting the two-photo net top-3 difference. Full-test evaluation executes the serialized `.pte` files on CPU; the RTX was used for training and eager-model accuracy evaluation. Re-exporting with another toolchain may change serialized hashes; quality and phone measurements must then be associated with those new files.

## Reproduce the HW2 phone comparison and memory measurements

The Android project uses JDK 17, Android SDK 35, Gradle 8.9, ExecuTorch Android 1.5.1 and arm64-v8a. Export all models first. With `adb` available, connect an unlocked Galaxy S24+, authorize USB debugging, disable power saving and keep the benchmark visible. Run from the repository root in PowerShell:

```powershell
python android/prepare_hw2.py
Set-Location android
.\gradlew.bat :app:assembleHw2
adb -d install -r app/build/outputs/apk/hw2/app-hw2.apk
python run_hw2.py --out ../results/hw2/repeat-phone
```

The runner starts fresh processes itself and saves per-request and per-memory-sample JSON plus summary JSON/CSV. It validates model/JPEG hashes, Python top-3 parity, CPU thread count and foreground/power/thermal conditions. Latency uses all four models on the same 101 JPEGs, batch 1, four XNNPACK threads, 20 warmups and three passes; cyclic model order rotates per image and pass. Report median forward and p95 JPEG-to-top-3 over 303 requests per model.

Memory uses separate runs with just one model per fresh process, three repeats per model. It samples process PSS via `Debug.MemoryInfo`, and RSS/VmHWM via `/proc/self/status`; the sampler sleeps 50 ms between reads and records actual timestamps. The reported mean of three sampled PSS peaks covers the model lifecycle, including loading, warmup, inference and release; baseline and peak-minus-baseline are retained. This is measured process memory, distinct from PTE file size and parameter count. A sampled peak is not a guarantee of the instantaneous maximum. Memory sampling is excluded from latency runs.

## Rebuild the HW2 report

On Windows with Segoe UI and Georgia installed, run from the repository root after the HW2 Android summary exists:

```powershell
python -m pip install matplotlib reportlab pypdf pillow
python report/plot_hw2_results.py
python report/build_hw2_report.py
```

The plot script joins the saved accuracy and exact export hashes with the new Android summary, writes `report/figures/hw2-latency.pdf`, `report/figures/hw2-memory.pdf` and `results/hw2/report_metrics.csv`. The result prose and tables are maintained in `report/HW2_Food101.md`; check them against the generated CSV when rerunning measurements. The HW2 builder writes only `HW2_Report_Nazarov.pdf` and embeds the reproduction README and result CSVs. It reuses the original layout code without running the original builder's entry point; it does not rewrite `HW1_Report_Nazarov.pdf`.

## Where each HW2 requirement is documented

| Requirement | Implementation / evidence |
|---|---|
| Problem, metric, deployment hardware and original bottleneck | HW2 report's retained HW1 introduction, architecture and Intel CPU profiling; `results/pilot` |
| At least one acceleration method with explanation | KD loss in `train.py`; static per-channel PTQ in `android/quantize_student.py`; report algorithm section |
| Quality before and after optimization | Full-test JSON/CSV for teacher, CE, KD FP32 and KD INT8; common 25,250-image split |
| Time, model size and memory comparison | HW2 four-model phone results; exact PTE bytes/hashes; separate sampled process-PSS runs |
| Fair controls and conclusions | Identical CE/KD initialization and budget; FP32/INT8 use identical distilled weights; separate architecture/KD/PTQ comparisons |
| Reproducible implementation and commented code | Requirement files, commands above, smoke evidence, training/calibration manifests and inline algorithm comments |
| Submission artifact | Accompanying HW2 PDF and a separate second Git commit; the HW1 commit remains the grading reference |
