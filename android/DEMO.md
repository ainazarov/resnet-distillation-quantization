# Food Lens: final offline demonstration

The `demo` variant is the final presentation app. It installs alongside the
original benchmark apps as **Food Lens** (`org.fooddiary.benchmark.demo`). It
packages the verified ResNet-50 FP32 teacher, distilled ResNet-18 INT8 student,
101 original Food-101 test JPEGs (one per dish), labels and saved metrics. It
requires no service, account, dataset download or network connection at runtime.

## User flow

1. Browse the built-in photo collection, or choose a file from Android's document
   picker. Dish names are shown in Russian; search accepts Russian and English.
   `classes_food101_ru.txt` is an index-aligned display-only translation of the
   original 101 labels. Model IDs, class order and persisted predictions remain
   unchanged.
2. Tap **Распознать и сравнить**. The same photo runs through both models on the
   phone CPU; the screen shows each ordered top three and the measured request
   latency. Both networks use four XNNPACK threads and batch size one.
3. Tap **Сравнить метрики моделей** for the recorded experiment's side-by-side
   accuracy, median forward, end-to-end p95, model file size and sampled process
   PSS. This page is explicitly separate from the live single-photo timing.
4. Tap **Выбрать другое фото** to return to the collection.

**Снять фото** delegates full-size capture to the installed Android camera app,
through a private content URI granted only for that capture. Cancellation leaves
the current photo selected. It does not request a broad storage permission.

Imported images are oriented using EXIF, decoded with a bounded long side of
2048 pixels, and saved privately as a JPEG at quality 98. The preview and both
models use that same prepared JPEG. Import/capture/conversion and model loading
are outside the displayed per-photo interval. Bundled images use their original
bytes with no re-encoding. `Preprocess.fromJpeg` is shared with the measured app:
255-pixel short-side Pillow-compatible bilinear resize, central 224 crop and
ImageNet normalization. Equal logits rank by ascending class index. Displayed
percentages are softmax model scores, not calibrated probability guarantees.

## Build and install

Requirements: JDK 17, Android SDK 35, Gradle 8.9, the existing exported PTEs, and
the ExecuTorch Android 1.5.1 dependencies used by the benchmark. From this folder:

```powershell
python prepare_demo.py
.\gradlew.bat :app:assembleDemo
adb -d install -r app/build/outputs/apk/demo/app-demo.apk
adb -d shell am start -n org.fooddiary.benchmark.demo/org.fooddiary.benchmark.DemoActivity
```

`prepare_demo.py` verifies every JPEG, both model hashes and sizes, and the
agreement between the saved export manifests and HW2's combined metrics. It
writes `app/src/demo/assets/demo.json` with the provenance hashes. Only the two
required PTEs are copied into this variant; the CE and FP32 student exports are
not included.

## Repeatable verification and demonstration setup

The explicit demo intent accepts a bundled class name and can analyze it after
the one-time 20-request warmup per model:

```powershell
adb -d shell am start -S -n org.fooddiary.benchmark.demo/org.fooddiary.benchmark.DemoActivity --es photo pizza --ez analyze true
adb -d exec-out run-as org.fooddiary.benchmark.demo cat files/demo_result.json
```

The saved result includes source-file SHA-256, each model's ordered predictions,
softmax scores, actual forward/total timing, model roles, device and settings.
This is one interactive request, not a latency percentile.

For a full parity check of both deployed models on all 101 bundled photos:

```powershell
adb -d shell am start -S -n org.fooddiary.benchmark.demo/org.fooddiary.benchmark.DemoActivity --ez verify_all true
adb -d exec-out run-as org.fooddiary.benchmark.demo cat files/demo_verification.json
```

The app writes raw outputs and ordered-match flags, requiring 101 matches for
each model against its own Python export reference. This checks inference
integration; reported full-test accuracy still comes from 25,250 images.

The camera integration is implemented, but a successful real camera capture
must be treated as a separate manual test; it is not implied by a successful
build or the bundled-image parity test.
