# Model Training Pipeline Brief: Fast Mobile & CPU-Server Redesign

> [!NOTE]
> **Purpose:** Self-contained brief for the **model training pipeline repository**, based on measured Phase 3 & Phase 4B production benchmarks from `swimmable` (`ncnn` WebAssembly in iOS Safari PWA + x86 CPU server).
> **Goal:** Train a replacement model that reaches **30–65 FPS in iOS Safari Wasm** and **120+ FPS on CPU servers**, cuts model size to **≤ 3–5 MB (FP16)** and Wasm RAM to **≤ 25–30 MiB**, and matches or beats the current 2-model teacher on real-world photos and live camera frames.

---

## 1. Why the Current Models Hit a Ceiling (Context from `swimmable` repo)

After exhaustive runtime optimization in `swimmable` (SIMD128, Relaxed SIMD FMA, OpenMP 4T, custom fused layers, SIMD128 `libjpeg-turbo`), the current `SegFormer-B0 (448×448)` + `EfficientNet-B0 (224×224)` pipeline is bottlenecked by the **models themselves**:

| Current Bottleneck (`ncnn` Wasm MT 4T `rsimd`) | Measured Cost | Why It Must Be Solved in Training |
| --- | ---: | --- |
| **SegFormer-B0 (`448×448` ViT)** | `168 ms` (MT) / `349 ms` (ST) | Self-attention over `12,544` tokens is memory/FLOP-bound on 128-bit CPU Wasm. Downscaling to `384/320` or INT8 PTQ failed parity (`Δ = 0.07–0.20`) without retraining. |
| **EfficientNet-B0 (`224×224` CNN)** | `58 ms` (MT) / `99 ms` (ST) | Second separate backbone doubles resident weights (`14.4 MB` FP16 total) and forces a Lanczos4 crop + `224×224` Q95 JPEG round-trip. |
| **Input Brittleness (`1/2`-DCT & Browser Resize)** | `125 ms` on 12MP JPEG | `libjpeg-turbo` `1/2` DCT scaling saved `−78 ms` & `−28 MiB` RAM, and browser `OffscreenCanvas` bilinear resize is needed for live camera—both broke `no_water` / score parity because current models were only trained on OpenCV `INTER_AREA` + Q95 JPEG crops. |
| **Platform Constraints (iOS Safari PWA)** | Hard floor | WebGPU crashed iOS Safari (`>1.24 GiB` OOM); `ncnn` INT8 is **25–35% slower** on Wasm SIMD128 (no `sdot`/VNNI). Target runtime for PWA is **FP16-weight + FP32/FMA CNNs** on `ncnn` Wasm. |

---

## 2. Target Architecture Options

```mermaid
flowchart LR
    subgraph OptionA["Option A (Recommended): Single Multi-Task Tiny CNN"]
        I2["256-320 px\n(aspect-preserved)"] --> B2["MobileOne-S0 /\nMobileNetV3-Small\n(2.5-4.5 MB FP16)"]
        B2 --> H1["Water Mask Head\n(32x32 + has_water)"]
        B2 --> H2["Water-Masked Pool\n+ Score Head (0..1)"]
    end
```

### Option A (Recommended First Experiment): Single End-to-End Multi-Task Tiny CNN
- **Backbone:** `MobileOne-S0` (re-parameterized at export to pure `3×3` / `1×1` convs with zero residual branches) or `MobileNetV3-Small`.
- **Input:** `256×256` or `320×320` (aspect-preserving letterbox/padding or short-edge resize—no 4:3/16:9 squashing).
- **Heads:**
  1. **Water Mask Head:** Lightweight `1×1` conv on stride-8 feature map (`32×32` or `40×40` water probability mask) + `has_water` binary logit.
  2. **Swimmability Score Head:** Soft water-mask–weighted global pooling over backbone features → small MLP → `sigmoid` score `[0, 1]`.
- **Why Option A wins:** 1 forward pass (`15–35 ms` Wasm MT / `3–8 ms` CPU server), `~2.5–4.5 MB` download, `~18–25 MiB` Wasm heap, removes crop-selector + Lanczos4 + Q95 JPEG round-trip, and runs full detection on **every** live frame (no cached-mask staleness).

### Option B (Fallback if Distant Waves Need High-Res ROI Zoom): Distilled 2-Stage Tiny CNN
- **Stage 1 (Segmenter):** `MobileNetV3-Small + LR-ASPP` (or `BiSeNetV2` / `PIDNet-S`) at `256–320 px`, distilled from SegFormer-B0 soft logits (`168 ms → ~15–25 ms` MT).
- **Stage 2 (Regressor):** `EfficientNet-Lite0` or `MobileNetV3-Large` (`224×224`, `ReLU6` instead of `Swish`) trained **without** the Q95 JPEG round-trip (`58 ms → ~18–25 ms` MT).
- **Expected speed:** `35–55 ms` MT live (`18–28 FPS`), `~5–7 MB` total FP16 download, `~25–30 MiB` Wasm heap.

---

## 3. Mandatory `ncnn` Wasm Operator & Export Hygiene

Follow these constraints during architecture design so `ncnn` Wasm achieves peak speed without custom C++ layers:
- **Activations:** Prefer `ReLU` or `ReLU6` (`Clip`) — natively fused into `ncnn` `Convolution` and `ConvolutionDepthWise` with zero extra memory passes. Avoid `GELU`, `Swish`, and `LayerNorm` where possible.
- **Channel Counts:** Keep all channel widths multiples of 4 (`16, 24, 32, 48, 64, 96, 128, ...`) for `ncnn` `elempack=4` SIMD128 alignment.
- **No Heavy Self-Attention:** Avoid ViT / Swin / SegFormer attention blocks over high-resolution feature maps.
- **Export Pipeline:**
  1. Re-parameterize (`MobileOne` → single `3×3` convs) and fuse BatchNorm into Conv.
  2. Export TorchScript / ONNX → **PNNX** → **`ncnnoptimize ... 65536`** (FP16 weight storage).
  3. **Do NOT use INT8 for the Wasm export** (slower on Wasm SIMD128). Optionally export a separate INT8-QAT ONNX/ncnn model for x86 AVX-VNNI servers only.

---

## 4. Dataset, Distillation & Input-Domain Augmentation

### Phase A — Dataset & Teacher Pseudo-Labeling
- Freeze a stratified held-out evaluation set covering:
  - Human-labeled sea-wave photos across `0.0–1.0` (including `kubilaycaglayan/sea-wave-photos` & production archive).
  - Hard `no_water` negatives (sky, sand, indoor, dark/blurry frames).
  - Distant-wave photos (to verify whether Option A `320×320` retains enough wave texture vs Option B).
  - Real phone live-camera captures (4:3, 16:9, 3:4).
- Run the current `SegFormer-B0 + EfficientNet-B0` teacher on all unlabeled sea photos to generate soft water masks + soft swimmability scores.

### Phase B — Distillation & Deployment-Domain Augmentations
- **Multi-Task Loss:**
  `L = λ_mask * (BCE + Dice)(mask_pred, mask_teacher) + λ_water * BCE(has_water) + λ_score * Huber(score_pred, score_gt_or_teacher)`
- **Mandatory Input Augmentations (critical for deployment parity):**
  - Randomly mix downsamplers: OpenCV `INTER_AREA`, bilinear (matching browser `OffscreenCanvas`), bicubic, and Lanczos4.
  - Include `libjpeg-turbo` `1/2` and `1/4` DCT-scaled JPEG decodes in training so `swimmable` can enable `1/2`-DCT fast decode (`−78 ms`, `−28 MiB` RAM) with zero score drift.
  - Include aspect-preserving letterbox/padding and 4:3 / 16:9 / 3:4 aspect ratios.
  - Apply natural camera JPEG compression (`Q70–Q95`) during training and **remove** any dependence on a fixed `224×224` Q95 JPEG round-trip.

---

## 5. Handoff Contract & Acceptance Gates (to `swimmable`)

Deliver the following artifacts to `swimmable` for Phase C benchmarking:

| Deliverable | Requirement |
| --- | --- |
| **Model Files** | PNNX + `ncnnoptimize 65536` `.ncnn.param` + `.ncnn.bin` (FP16 weights, `≤ 4.5 MB` Option A / `≤ 7 MB` Option B) + reference ONNX/PyTorch checkpoint. |
| **Input/Output Spec** | Exact input size (`256` or `320`), RGB mean/std normalization, letterbox/padding rule, and output tensor names/shapes (`score`, `has_water`, optional `mask`). |
| **Reference Fixtures** | Reference scores & `no_water` flags on the shared evaluation set (including the 13 JPEGs + `IMG_7792.HEIC` + new camera fixtures) computed with Python/PyTorch. |
| **Accuracy Gate** | Match or beat current teacher MAE/RMSE on held-out human labels, `≥ 99%` `no_water` accuracy, and `|Δ_half_dct_vs_full| ≤ 0.01` + `|Δ_bilinear_vs_area| ≤ 0.01`. |

---

## 6. Open Decisions Before Training Starts

1. **Start with Option A (`320×320` `MobileOne-S0` multi-task) first?** Recommended as a 1-week experiment; fall back to Option B only if distant-wave accuracy lags the teacher.
2. **Diagnostic mask resolution:** Confirm whether a `32×32`–`40×40` upsampled soft mask (Option A) is sufficient for `/admin` diagnostics, or if a sharp high-res mask (Option B) is required.
