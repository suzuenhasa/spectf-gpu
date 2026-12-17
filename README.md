> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating pure-CUDA GPU acceleration of NASA JPL's PNAS 2025 `SpecTf` Spectroscopic Transformer and `EMIT_L2A_MASK` pipeline**. It has **not** been formally certified for operational or mission-critical scientific use.
>
> Independent validation, edge-case testing, and comparisons against NASA JPL's reference pipelines are welcome — please open an issue or PR!

# spectf-gpu

**100% Native C++/CUDA Pure-FP32/FP16-Tensor-Core Hyperspectral Cloud, Thin-Cirrus, Water & Buffer Masking Engine** — a zero-Python, zero-PyTorch, zero-TensorRT, zero-GDAL GPU implementation of NASA JPL's **PNAS 2025 `SpecTf` Spectroscopic Transformer** (`emit-sds/SpecTf`), an optional **Sub-Second Distilled 1D-CNN Student (`--mode fast-cnn`, `0.63 s` / full scene!)**, and the full **7-band `EMIT_L2A_MASK`** pipeline (`emit-sds/emit-sds-masks`).

Streams raw `1.77 GB` NASA **EMIT L1B** (`1,280 × 1,242 × 285`) NetCDF4/HDF5 granules directly over HTTPS with **`0.00 GB` disk** and **Zero-CPU-Packing** (`H5Dread` straight into pinned host RAM → async PCIe DMA → `0.01 ms` GPU warp-ballot compaction → direct VRAM EDT), and exports all **7 exact North-Up EPSG:4326 GeoTIFFs** + compact `.maskbin` masks for direct integration with [`plume-gpu`](https://github.com/suzuenhasa/plume-gpu).

![Exact spectf-gpu vs Blind Distilled FastCNN-TC on Sierra Nevada](assets/spectf_vs_fastcnn_sierra.png)

---

## Verified Benchmarks & NASA `EMIT_L2A_MASK_003` Parity (NVIDIA RTX 2070, `sm_75`)

### Speed Comparison (Full `1,311,552`-Valid-Pixel NASA EMIT Scene, Steady-State P0 GPU)

| Runtime / Mode | Time / `1,024` px | Full EMIT Scene (`1.31M` valid px) | Throughput | Speedup vs CPU |
|---|---:|---:|---:|---:|
| NASA PyTorch CPU (1 thread) | `9,989.8 ms` | `3.55 hours` (`12,795 s`) | `102 px/s` | `1×` |
| NASA PyTorch CUDA FP32 | `65.16 ms` | `83.45 s` | `15,717 px/s` | `153×` |
| NASA PyTorch CUDA FP16 | `32.61 ms` | `41.77 s` | `31,399 px/s` | `306×` |
| **Exact `spectf-gpu --mode spectf`** (`m16n8k8` FlashAttn + `cuBLAS H1688`) | **`5.50 ms`** | **`7.05 s`** (+ `0.21 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`186,126 px/s`** | **`1,815×`** (`11.8×` vs PyTorch FP32) |
| **Distilled `spectf-gpu --mode fast-cnn`** (`47K`-param Tensor-Core 1D-CNN) | **`0.494 ms`** | **`0.632 s`** (+ `0.19 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`2,074,685 px/s`** | **`20,245×`** (`132×` vs PyTorch FP32) |

### Pixel-by-Pixel Validation on Held-Out Winter Sierra Nevada Snowpack + Clouds (`2024-03-24`, `N = 1,311,552` px)

| Official NASA `EMIT_L2A_MASK_003` Band | Accuracy | F1 / Pearson `r` | Details |
|---|---:|---:|---|
| **Exact `--mode spectf` — Band 4 Prob** | — | **`r = 0.99704`** | **Median error = `0.000214`**, mean `0.4682` vs NASA `0.4658` |
| **Exact `--mode spectf` — Band 5 Flag (`> 0.51`)** | **`99.09%`** | **`F1 = 0.9903`** (`IoU = 0.9807`) | `46.79%` cloud vs NASA `46.45%` right over winter snowpack |
| **Blind `--mode fast-cnn` — Band 4 Prob (0 Sierra px trained!)** | — | **`r = 0.9295`** | **Median error = `0.00463`** (trained on only 4 non-Sierra scenes!) |
| **Blind `--mode fast-cnn` — Band 5 Flag (`> 0.51`)** | **`93.81%`** | **`F1 = 0.9319`** (`IoU = 0.8726`) | **`96.61%` acc** on high-confidence NASA pixels (`75.8%` of scene) |
| **Band 1: Thin Cirrus (`1.38 µm`, Gao & Goetz)** | **`99.78%`** | **`F1 = 0.9765`** | `4.74%` vs NASA `4.52%` |
| **Band 2: Surface Water (`1.00 µm`, CORAL)** | **`99.54%`** | **`F1 = 0.9570`** | `5.12%` vs NASA `5.58%` |
| **Band 0: Traditional Cloud (Sandford et al.)** | **`98.95%`** | **`F1 = 0.9659`** | `15.90%` vs NASA `14.85%` (misses 2/3 of thin/edge clouds) |
| **Band 3 & Band 6: GPU Exact 2-Pass EDT** | **`97.46%`** | **`F1 = 0.9869` / `r = 0.9828`** | Both exact 2D EDTs finish in **`20 ms`** directly in VRAM |

### Hardware & Correctness Audits
- **GPU FP64 SASS Audit (`cuobjdump -sass bin/spectf-gpu`):** **`FP64_OPS = 0`**
- **Memory Safety (`compute-sanitizer --tool memcheck`):** **`ERROR SUMMARY: 0 errors`** (both `--mode spectf` and `--mode fast-cnn`)
- **PyTorch FP32 Reference Parity:**
  - `--mode spectf`: `mean_abs_err = 0.000291` (`0.029%`)
  - `--mode fast-cnn`: `mean_abs_err = 0.000144` (`0.014%`)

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

# 3. Ultra-fast Distilled 1D-CNN screening mode (0.63 s GPU = 2.07M px/s!)
./bin/spectf-gpu \
  --mode fast-cnn \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --fastcnn-weights cache/spectf_fastcnn_v1.bin \
  --out out/sierra_20240324_fastcnn.maskbin

# 4. Steady-state in-VRAM throughput benchmark (no network wait)
./bin/spectf-gpu --mode spectf --bench-in-vram 1311552
./bin/spectf-gpu --mode fast-cnn --bench-in-vram 1311552

# 5. Plug directly into plume-gpu for cloud/cirrus/water-screened methane retrieval!
../plume-gpu/bin/emit-v3-gpu --rad <URL> --spectf-mask out/sierra_20240324.maskbin ...
```

## Credits & Licensing
- Architecture & pre-trained `v0.1.0` cloud weights (`Apache-2.0`) from **NASA JPL `emit-sds/SpecTf`** (Lee, Kiper, Thompson, & Brodrick, *PNAS* 122(27), 2025) and **`emit-sds/emit-sds-masks`** (Thompson & Brodrick, JPL).
- Pure-CUDA implementation, zero-disk HTTP-Range HDF5 VFD streaming, fused WMMA Tensor-Core FlashAttention, GPU exact 2-pass EDT, and native EPSG:4326 GeoTIFF writer by `spectf-gpu`.
