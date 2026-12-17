> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating pure-CUDA GPU acceleration of NASA JPL's PNAS 2025 `SpecTf` Spectroscopic Transformer and `EMIT_L2A_MASK` pipeline**. It has **not** been formally certified for operational or mission-critical scientific use.
>
> Independent validation, edge-case testing, and comparisons against NASA JPL's reference pipelines are welcome — please open an issue or PR!

# spectf-gpu

**100% Native C++/CUDA Pure-FP32/FP16-Tensor-Core Hyperspectral Cloud, Thin-Cirrus, Water & Buffer Masking Engine** — a zero-Python, zero-PyTorch, zero-TensorRT, zero-GDAL GPU implementation of NASA JPL's **PNAS 2025 `SpecTf` Spectroscopic Transformer** (`emit-sds/SpecTf`), a **Sub-Second Physics-Informed Distilled 1D-CNN (`--mode fast-cnn`, `0.65 s` / full scene!)**, a **Two-Stage Confidence Cascade (`--mode hybrid`, `~1.4 s` / `98.20%` blind acc!)**, and the full **7-band `EMIT_L2A_MASK`** pipeline (`emit-sds/emit-sds-masks`).

Streams raw `1.77 GB` NASA **EMIT L1B** (`1,280 × 1,242 × 285`) NetCDF4/HDF5 granules directly over HTTPS with **`0.00 GB` disk** and **Zero-CPU-Packing** (`H5Dread` straight into pinned host RAM → async PCIe DMA → `0.01 ms` GPU warp-ballot compaction → direct VRAM EDT), and exports all **7 exact North-Up EPSG:4326 GeoTIFFs** + compact `.maskbin` masks for direct integration with [`plume-gpu`](https://github.com/suzuenhasa/plume-gpu).

![Official NASA SpecTf vs Blind FastCNN-v2 vs Blind Hybrid Cascade on Sierra Nevada](assets/spectf_vs_fastcnn_sierra.png)

---

## Verified Benchmarks & NASA `EMIT_L2A_MASK_003` Parity (NVIDIA RTX 2070, `sm_75`)

### Speed Comparison (Full `1,311,552`-Valid-Pixel NASA EMIT Scene, Steady-State P0 GPU)

| Runtime / Mode | Time / `1,024` px | Full EMIT Scene (`1.31M` valid px) | Throughput | Speedup vs CPU |
|---|---:|---:|---:|---:|
| NASA PyTorch CPU (1 thread) | `9,989.8 ms` | `3.55 hours` (`12,795 s`) | `102 px/s` | `1×` |
| NASA PyTorch CUDA FP32 | `65.16 ms` | `83.45 s` | `15,717 px/s` | `153×` |
| NASA PyTorch CUDA FP16 | `32.61 ms` | `41.77 s` | `31,399 px/s` | `306×` |
| **Exact `spectf-gpu --mode spectf`** (`m16n8k8` FlashAttn + `cuBLAS H1688`) | **`5.50 ms`** | **`7.05 s`** (+ `0.21 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`186,126 px/s`** | **`1,815×`** (`11.8×` vs PyTorch FP32) |
| **Cascade `spectf-gpu --mode hybrid`** (`FastCNN-v2` → `SpecTf` on `10.8%` px) | **`1.09 ms`** | **`1.39 s`** (`10%` esc) / **`~1.44 s`** (`10.8%` Sierra) | **`~943K px/s`** | **`~9,200×`** (`60×` vs PyTorch FP32) |
| **Distilled `spectf-gpu --mode fast-cnn`** (`48K`-param 2-ch + 7-physics 1D-CNN) | **`0.510 ms`** | **`0.653 s`** (+ `0.25 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`2,009,458 px/s`** | **`19,594×`** (`128×` vs PyTorch FP32) |

### Pixel-by-Pixel Validation on 100% Held-Out Winter Sierra Nevada Snowpack + Clouds (`2024-03-24`, `N = 1,311,552` px)

| Official NASA `EMIT_L2A_MASK_003` Band / Mode | Accuracy | F1 / Pearson `r` | Details |
|---|---:|---:|---|
| **Exact `--mode spectf` (`7.05 s`)** | **`99.09%`** | **`F1 = 0.9903` / `r = 0.99704`** | **MedAE = `0.000214`**, `46.79%` vs NASA `46.45%` cloud |
| **Blind `--mode hybrid` (`1.4 s`, `10.75%` escalated)** | **`98.20%`** | **`F1 = 0.9805` / `r = 0.97841`** | **MedAE = `0.00113`**, **`99.46%` acc** on high-conf px (`75.8%`) |
| **Blind `--mode fast-cnn` v2 (`0.653 s`, 16 biomes + 2-ch + 7-phys)** | **`95.83%`** | **`F1 = 0.9547` / `r = 0.95522`** | **MedAE = `0.00127`**, **`98.38%` acc** on high-conf px (`75.8%`) |
| *Baseline v1 `--mode fast-cnn` (`0.632 s`, 4 biomes)* | *`93.81%`* | *`F1 = 0.9319` / `r = 0.92948`* | *`v2` cut blind error rate by `33%` at `+0.021 s` cost!* |
| **Band 1: Thin Cirrus (`1.38 µm`, Gao & Goetz)** | **`99.78%`** | **`F1 = 0.9765`** | `4.74%` vs NASA `4.52%` |
| **Band 2: Surface Water (`1.00 µm`, CORAL)** | **`99.54%`** | **`F1 = 0.9570`** | `5.12%` vs NASA `5.58%` |
| **Band 0: Traditional Cloud (Sandford et al.)** | **`98.95%`** | **`F1 = 0.9659`** | `15.90%` vs NASA `14.85%` (misses 2/3 of thin/edge clouds) |
| **Band 3 & Band 6: GPU Exact 2-Pass EDT** | **`97.46%`** | **`F1 = 0.9869` / `r = 0.9828`** | Both exact 2D EDTs finish in **`20 ms`** directly in VRAM |

### 5-Continent Out-of-Distribution Stress Test (`9,180,864` Completely Unseen Pixels, Zero Training Overlap!)

To test how well the distilled 1D-CNN generalizes beyond Sierra Nevada, we evaluated both `--mode fast-cnn` (v2) and `--mode hybrid` on **5 brutal, completely unseen global scenes** (Kazakhstan Aral Sea salt pan, India Ganges aerosol haze, Central Mexico volcanic highlands, European Pyrenees winter snow, and Southern Patagonia ice/clouds):

![5-Continent Strict Blind Stress Test](assets/global_blind_test_5scenes.png)

| Unseen Global Scene (`0%` Training Overlap) | Valid Px | NASA `TradCloud` `F1` | Blind `FastCNN-v2` (`0.65s`/scene) | Blind `Hybrid` (`%` escalated) |
|---|---:|---:|---:|---:|
| **Aral Sea Salt Pan** (Kazakhstan, `53.1%` cld) | `2.54M` | `0.294` | `83.90%` (`F1=0.862`, `r=0.835`) | **`94.20%`** (`F1=0.944`, `r=0.951` — `50.8%` esc) |
| **Ganges Valley Haze** (India, `55.6%` cld) | `1.59M` | `0.260` | `86.52%` (`F1=0.886`, `r=0.888`) | **`95.85%`** (`F1=0.964`, `r=0.983` — `57.9%` esc) |
| **Volcanic Highlands** (Mexico, `14.2%` cld) | `1.35M` | `0.025` | `97.18%` (`F1=0.893`, `r=0.928`) | **`98.59%`** (`F1=0.948`, `r=0.966` — `13.6%` esc) |
| **Pyrenees Winter Snow** (Europe, `55.9%` cld) | `2.70M` | `0.059` | `87.70%` (`F1=0.876`, `r=0.845`) | **`90.97%`** (`F1=0.912`, `r=0.878` — `6.4%` esc) |
| **Southern Patagonia Ice** (S. Hem., `33.8%` cld) | `0.99M` | `0.564` | `96.22%` (`F1=0.946`, `r=0.964`) | **`98.42%`** (`F1=0.977`, `r=0.986` — `18.9%` esc) |
| **Global Aggregate (`9.18M` Unseen Pixels)** | **`9.18M`** | **`0.228`** (`58.0%` acc) | **`88.76%`** (`F1=0.880`, `MAE=0.110`) | **`94.64%`** (`F1=0.940`, `MAE=0.064`) |

> **Honest Takeaway:** Use **`--mode fast-cnn` (`0.65 s`)** for ultra-fast triage/screening (`2.0M px/s`, `4×` higher F1 than NASA `TradCloud`), **`--mode hybrid` (`~1.4–4 s`)** for fast adaptive masking (`94.6%` globally, `98.2–98.6%` on Sierra/Mexico/Patagonia), and **exact `--mode spectf` (`7.05 s`)** whenever you need guaranteed **`99%+` NASA parity** without any distilled overconfidence gaps on exotic thin cirrus/salt-pan atmospheres.

### Hardware & Correctness Audits
- **GPU FP64 SASS Audit (`cuobjdump -sass bin/spectf-gpu`):** **`FP64_OPS = 0`**
- **Memory Safety (`compute-sanitizer --tool memcheck`):** **`ERROR SUMMARY: 0 errors`** across all 3 modes (`spectf`, `fast-cnn`, `hybrid`)
- **PyTorch FP32 Reference Parity:**
  - `--mode spectf`: `mean_abs_err = 0.000291` (`0.029%`)
  - `--mode fast-cnn` (v2): `mean_abs_err = 0.000138` (`0.014%`)

---

## Quick Start

```bash
# 1. Build pure C++/CUDA binary (no Python/PyTorch/GDAL needed at runtime!)
make

# 2. Exact NASA SpecTf mode (7.05 s GPU, r = 0.99704, F1 = 0.9903)
./bin/spectf-gpu \
  --mode spectf \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --weights cache/spectf_cloud_v010.bin \
  --out out/sierra_20240324.maskbin \
  --geotiff-prefix out/sierra_spectf

# 3. Best Speed/Accuracy Sweet Spot: Two-Stage Hybrid Cascade (~1.4 s GPU, 98.20% blind acc, F1 = 0.9805!)
./bin/spectf-gpu \
  --mode hybrid \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --weights cache/spectf_cloud_v010.bin \
  --fastcnn-weights cache/spectf_fastcnn_v2.bin \
  --out out/sierra_20240324_hybrid.maskbin

# 4. Ultra-fast Distilled 1D-CNN v2 screening mode (0.653 s GPU = 2.01M px/s, 95.83% blind acc!)
./bin/spectf-gpu \
  --mode fast-cnn \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --fastcnn-weights cache/spectf_fastcnn_v2.bin \
  --out out/sierra_20240324_fastcnn_v2.maskbin

# 5. Steady-state in-VRAM throughput benchmark (no network wait)
./bin/spectf-gpu --mode spectf   --bench-in-vram 1311552
./bin/spectf-gpu --mode hybrid   --bench-in-vram 1311552
./bin/spectf-gpu --mode fast-cnn --bench-in-vram 1311552

# 6. Plug directly into plume-gpu for cloud/cirrus/water-screened methane retrieval!
../plume-gpu/bin/emit-v3-gpu --rad <URL> --spectf-mask out/sierra_20240324_hybrid.maskbin ...
```

## Credits & Licensing
- Architecture & pre-trained `v0.1.0` cloud weights (`Apache-2.0`) from **NASA JPL `emit-sds/SpecTf`** (Lee, Kiper, Thompson, & Brodrick, *PNAS* 122(27), 2025) and **`emit-sds/emit-sds-masks`** (Thompson & Brodrick, JPL).
- Pure-CUDA implementation, zero-disk HTTP-Range HDF5 VFD streaming, fused WMMA Tensor-Core FlashAttention, GPU exact 2-pass EDT, and native EPSG:4326 GeoTIFF writer by `spectf-gpu`.
