> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating pure-CUDA GPU acceleration of NASA JPL's PNAS 2025 `SpecTf` Spectroscopic Transformer and `EMIT_L2A_MASK` pipeline**. It has **not** been formally certified for operational or mission-critical scientific use.
>
> Independent validation, edge-case testing, and comparisons against NASA JPL's reference pipelines are welcome — please open an issue or PR!

# spectf-gpu

**100% Native C++/CUDA Pure-FP32/FP16-Tensor-Core Hyperspectral Cloud, Thin-Cirrus, Water & Buffer Masking Engine** — a zero-Python, zero-PyTorch, zero-TensorRT, zero-GDAL GPU implementation of NASA JPL's **PNAS 2025 `SpecTf` Spectroscopic Transformer** (`emit-sds/SpecTf`) and full **7-band `EMIT_L2A_MASK`** pipeline (`emit-sds/emit-sds-masks`).

Streams raw `1.77 GB` NASA **EMIT L1B** (`1,280 × 1,242 × 285`) NetCDF4/HDF5 granules directly over HTTPS with **`0.00 GB` disk**, runs NASA JPL's exact `25,538`-parameter `SpecTf` Transformer on **Turing `sm_75` `16×16×16` WMMA Tensor Cores** (fused online-softmax FlashAttention + `cuBLAS` Tensor Cores + warp-shuffle `LayerNorm` + vectorized `float4`/`half2` GELU + exact GPU 2-pass Felzenszwalb–Huttenlocher Euclidean Distance Transform), and exports all **7 exact North-Up EPSG:4326 GeoTIFFs** + compact `.maskbin` masks for direct integration with [`plume-gpu`](https://github.com/suzuenhasa/plume-gpu).

![spectf-gpu vs Official NASA EMIT_L2A_MASK v3 Sierra Nevada](assets/spectf_sierra_vs_nasa.png)

---

## Verified Benchmarks & NASA `EMIT_L2A_MASK_003` Parity (NVIDIA RTX 2070, `sm_75`)

### Speed Comparison (Same Hardware, Exact `S = 268`, `D = 64`, `H = 8` SpecTf Model)

| Runtime | Time / `1,024` px | Full EMIT Scene (`1.31M` valid px) | Speedup |
|---|---:|---:|---:|
| NASA PyTorch CPU (1 thread) | `9,989.8 ms` | `3.55 hours` (`12,795 s`) | `1×` |
| NASA PyTorch CUDA FP32 | `65.16 ms` | `83.45 s` | `153×` |
| NASA PyTorch CUDA FP16 | `32.61 ms` | `41.77 s` | `306×` |
| **Pure-CUDA `spectf-gpu` (Compute / w/ PCIe)** | **`5.32 ms`** | **`6.82 s` compute (`10.72 s` incl. PCIe + 2× EDT)** | **`1,876×` vs CPU, `12.2×` vs PyTorch FP32, `6.1×` vs PyTorch FP16** |

### Pixel-by-Pixel Validation on Winter Sierra Nevada Snowpack + Clouds (`2024-03-24`, `N = 1,311,552` px)

| Official NASA `EMIT_L2A_MASK_003` Band | Accuracy | F1 / Pearson `r` | Details |
|---|---:|---:|---|
| **Band 4: `SpecTf` Cloud Probability** | — | **`r = 0.99705`** | **Median error = `0.00021`**, mean `0.4682` vs NASA `0.4658` |
| **Band 5: `SpecTf` Cloud Flag (`> 0.51`)** | **`99.09%`** | **`F1 = 0.9902`** (`IoU = 0.9807`) | `46.79%` cloud vs NASA `46.45%` right over winter snowpack |
| **Band 1: Thin Cirrus (`1.38 µm`, Gao & Goetz)** | **`99.78%`** | **`F1 = 0.9765`** | `4.74%` vs NASA `4.52%` |
| **Band 2: Surface Water (`1.00 µm`, CORAL)** | **`99.54%`** | **`F1 = 0.9570`** | `5.12%` vs NASA `5.58%` |
| **Band 0: Traditional Cloud (Sandford et al.)** | **`98.95%`** | **`F1 = 0.9659`** | `15.90%` vs NASA `14.85%` |
| **Band 3: Dilated Cloud Flag (GPU 2-Pass EDT)** | **`97.46%`** | **`F1 = 0.9869`** | Both exact 2D EDTs finish in **`13.5 ms`** on GPU |
| **Band 6: `SpecTf` Buffer Distance (GPU EDT)** | — | **`r = 0.98275`** | `MAE = 0.304 px` across `1.31M` buffered pixels |

### Hardware & Correctness Audits
- **GPU FP64 SASS Audit (`cuobjdump -sass bin/spectf-gpu`):** **`FP64_OPS = 0`**
- **Memory Safety (`compute-sanitizer --tool memcheck`):** **`ERROR SUMMARY: 0 errors`**
- **PyTorch FP32 Reference Parity (`N = 256` spectra):** **`mean_abs_err = 0.000291`** (`0.029%`)

---

## Quick Start

```bash
# 1. Build pure C++/CUDA binary (no Python/PyTorch/GDAL needed at runtime!)
make

# 2. Run zero-disk directly on any remote NASA EMIT L1B Radiance URL
./bin/spectf-gpu \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --weights cache/spectf_cloud_v010.bin \
  --out out/sierra_20240324.maskbin \
  --geotiff-prefix out/sierra_spectf

# 3. Plug directly into plume-gpu for cloud/cirrus/water-screened methane retrieval!
../plume-gpu/bin/emit-v3-gpu --rad <URL> --spectf-mask out/sierra_20240324.maskbin ...
```

## Credits & Licensing
- Architecture & pre-trained `v0.1.0` cloud weights (`Apache-2.0`) from **NASA JPL `emit-sds/SpecTf`** (Lee, Kiper, Thompson, & Brodrick, *PNAS* 122(27), 2025) and **`emit-sds/emit-sds-masks`** (Thompson & Brodrick, JPL).
- Pure-CUDA implementation, zero-disk HTTP-Range HDF5 VFD streaming, fused WMMA Tensor-Core FlashAttention, GPU exact 2-pass EDT, and native EPSG:4326 GeoTIFF writer by `spectf-gpu`.
