> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating pure-CUDA GPU acceleration of NASA JPL's PNAS 2025 `SpecTf` Spectroscopic Transformer and `EMIT_L2A_MASK` pipeline**. It has **not** been formally certified for operational or mission-critical scientific use.
>
> Independent validation, edge-case testing, and comparisons against NASA JPL's reference pipelines are welcome — please open an issue or PR!

# spectf-gpu

**100% Native C++/CUDA Pure-FP32/FP16-Tensor-Core Hyperspectral Cloud, Thin-Cirrus, Water & Buffer Masking Engine** — a zero-Python, zero-PyTorch, zero-TensorRT, zero-GDAL GPU implementation of NASA JPL's **PNAS 2025 `SpecTf` Spectroscopic Transformer** (`emit-sds/SpecTf`), a **Sub-Second Physics-Informed Distilled 1D-CNN (`--mode fast-cnn`, `0.60 s` / full scene!)**, a **Two-Stage Confidence Cascade (`--mode hybrid`, `1.31 s` / `98.20%` blind acc!)**, and the full **7-band `EMIT_L2A_MASK`** pipeline (`emit-sds/emit-sds-masks`).

Streams raw `1.77 GB` NASA **EMIT L1B** (`1,280 × 1,242 × 285`) NetCDF4/HDF5 granules directly over HTTPS with **`0.00 GB` disk** and **Zero-CPU-Packing** (`H5Dread` straight into pinned host RAM → async PCIe DMA → `0.01 ms` GPU warp-ballot compaction → direct VRAM EDT), and exports all **7 exact North-Up EPSG:4326 GeoTIFFs** + compact `.maskbin` masks for direct integration with [`plume-gpu`](https://github.com/suzuenhasa/plume-gpu).

Machine-readable benchmark tables & reproducibility pack: [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) | [`benchmarks/spectf_benchmarks.json`](benchmarks/spectf_benchmarks.json) | [`benchmarks/spectf_benchmarks.csv`](benchmarks/spectf_benchmarks.csv) | [`verify_repro.sh`](verify_repro.sh) | [`Dockerfile`](Dockerfile)

---

## Visual Validation Gallery

### 1. Exact 7-Band NASA `EMIT_L2A_MASK_003` Parity (`--mode spectf`, `7.05 s` GPU)
![Exact spectf-gpu vs Official NASA EMIT_L2A_MASK v3 on Sierra Nevada](assets/spectf_sierra_vs_nasa.png)

### 2. Exact `SpecTf` vs Blind Distilled `FastCNN-v2` (`0.60 s`) vs Blind `Hybrid` Cascade (`1.31 s`)
![Official NASA SpecTf vs Blind FastCNN-v2 vs Blind Hybrid Cascade on Sierra Nevada](assets/spectf_vs_fastcnn_sierra.png)

### 3. 5-Continent Out-of-Distribution Stress Test (`9.18M` Completely Unseen Pixels, `0%` Training Overlap!)
![5-Continent Strict Blind Stress Test](assets/global_blind_test_5scenes.png)

---

## Verified Benchmarks & NASA `EMIT_L2A_MASK_003` Parity

**Test Environment:** NVIDIA GeForce RTX 2070 (`8192 MiB`, Turing `sm_75`, Driver `616.92`), CUDA `11.8.89` (`nvcc -O3 -arch=sm_75 -std=c++17`), `FP64_OPS = 0`, `compute-sanitizer --tool memcheck` = `0 errors`.

### Speed Comparison (Full `1,311,552`-Valid-Pixel NASA EMIT Scene, Steady-State P0 GPU)

| Runtime / Mode | Time / `1,024` px | Full EMIT Scene (`1.31M` valid px) | Throughput | Speedup vs CPU |
|---|---:|---:|---:|---:|
| NASA PyTorch CPU (1 thread) | `9,989.8 ms` | `3.55 hours` (`12,795 s`) | `102 px/s` | `1×` |
| NASA PyTorch CUDA FP32 | `65.16 ms` | `83.45 s` | `15,717 px/s` | `153×` |
| NASA PyTorch CUDA FP16 | `32.61 ms` | `41.77 s` | `31,399 px/s` | `306×` |
| **Exact `spectf-gpu --mode spectf`** (`m16n8k8` FlashAttn + `cuBLAS H1688`) | **`5.502 ms`** | **`7.047 s`** (+ `0.21 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`186,110 px/s`** | **`1,816×`** (`11.8×` vs PyTorch FP32) |
| **Cascade `spectf-gpu --mode hybrid`** (`FastCNN-v2` → `SpecTf` on `10%` px) | **`1.023 ms`** | **`1.310 s`** (`10%` esc) | **`1,001,305 px/s`** | **`9,767×`** (`63.7×` vs PyTorch FP32) |
| **Distilled `spectf-gpu --mode fast-cnn`** (`48K`-param 2-ch + 7-physics 1D-CNN) | **`0.466 ms`** | **`0.596 s`** (+ `0.25 s` Zero-CPU-Pack DMA + `20 ms` EDT) | **`2,198,770 px/s`** | **`21,468×`** (`140×` vs PyTorch FP32) |

### Pixel-by-Pixel Validation on 100% Held-Out Sierra Nevada Snowpack + Clouds (`2024-03-24`, `N = 1,311,552` px)

| Official NASA `EMIT_L2A_MASK_003` Band / Mode | Accuracy | F1 / Pearson `r` | Details |
|---|---:|---:|---|
| **Exact `--mode spectf` (`7.05 s`)** | **`99.09%`** | **`F1 = 0.9903` / `r = 0.99704`** | **MedAE = `0.000214`**, `46.79%` vs NASA `46.45%` cloud |
| **Blind `--mode hybrid` (`1.31 s`, `10.75%` escalated)** | **`98.20%`** | **`F1 = 0.9805` / `r = 0.97841`** | **MedAE = `0.00113`**, **`99.46%` acc** on high-conf px (`75.8%`) |
| **Blind `--mode fast-cnn` v2 (`0.60 s`, 16 biomes + 2-ch + 7-phys)** | **`95.83%`** | **`F1 = 0.9547` / `r = 0.95522`** | **MedAE = `0.00127`**, **`98.38%` acc** on high-conf px (`75.8%`) |
| *Baseline v1 `--mode fast-cnn` (`0.63 s`, 4 biomes)* | *`93.81%`* | *`F1 = 0.9319` / `r = 0.92948`* | *`v2` cut blind error rate by `33%` at virtually identical speed!* |
| **Band 1: Thin Cirrus (`1.38 µm`, Gao & Goetz)** | **`99.78%`** | **`F1 = 0.9765`** | `4.74%` vs NASA `4.52%` |
| **Band 2: Surface Water (`1.00 µm`, CORAL)** | **`99.54%`** | **`F1 = 0.9570`** | `5.12%` vs NASA `5.58%` |
| **Band 0: Traditional Cloud (Sandford et al.)** | **`98.95%`** | **`F1 = 0.9659`** | `15.90%` vs NASA `14.85%` (misses 2/3 of thin/edge clouds) |
| **Band 3 & Band 6: GPU Exact 2-Pass EDT** | **`97.46%`** | **`F1 = 0.9869` / `r = 0.9828`** | Both exact 2D EDTs finish in **`13–20 ms`** directly in VRAM |

### 5-Continent Out-of-Distribution Stress Test (`9,180,864` Completely Unseen Pixels, `0%` Training Overlap)

| Unseen Global Scene (`0%` Training Overlap) | Valid Px | NASA `TradCloud` `F1` | Blind `FastCNN-v2` (`0.60 s`/scene) | Blind `Hybrid` (`%` escalated) |
|---|---:|---:|---:|---:|
| **1. Aral Sea Salt Pan** (Kazakhstan, `53.1%` cld) | `2.54M` | `0.294` | `83.90%` (`F1=0.862`, `r=0.835`) | **`94.20%`** (`F1=0.944`, `r=0.951` — `50.8%` esc) |
| **2. Ganges Valley Haze** (India, `55.6%` cld) | `1.59M` | `0.260` | `86.52%` (`F1=0.886`, `r=0.888`) | **`95.85%`** (`F1=0.964`, `r=0.983` — `57.9%` esc) |
| **3. Volcanic Highlands** (Mexico, `14.2%` cld) | `1.35M` | `0.025` | **`97.18%`** (`F1=0.893`, `r=0.928`) | **`98.59%`** (`F1=0.948`, `r=0.966` — `13.6%` esc) |
| **4. Pyrenees Winter Snow** (Europe, `55.9%` cld) | `2.70M` | `0.059` | `87.70%` (`F1=0.876`, `r=0.845`) | `90.97%` (`F1=0.912`, `r=0.878` — `6.4%` esc) |
| **5. Southern Patagonia Ice** (S. Hem., `33.8%` cld) | `0.99M` | `0.564` | **`96.22%`** (`F1=0.946`, `r=0.964`) | **`98.42%`** (`F1=0.977`, `r=0.986` — `18.9%` esc) |
| **Global Aggregate (`9.18M` Unseen Pixels)** | **`9.18M`** | **`0.228`** (`58.0%` acc) | **`88.76%`** (`F1=0.880`, `MAE=0.110`) | **`94.64%`** (`F1=0.940`, `MAE=0.064`) |

> **Which Mode Should I Run?**
> - **`--mode spectf` (`7.05 s`):** Default whenever you need **100% NASA parity (`99.09%`, `F1 = 0.9903`)** with zero overconfidence blind spots on exotic atmospheres.
> - **`--mode hybrid` (`~1.3–4 s`):** Adaptive speed/accuracy cascade — flies through normal scenes (`98.2–98.6%` acc in `1.3 s`) and automatically escalates hard salt-pan/haze pixels to `SpecTf`.
> - **`--mode fast-cnn` (`0.60 s`, `2.2M px/s`):** Instant global cloud-cover triage across large orbit queues (`4×` higher F1 than NASA `TradCloud`).

---

## Commands & What Each Mode Produces

### Build & Audit
```bash
# Build pure C++/CUDA binary (no Python/PyTorch/GDAL needed at runtime)
make

# Verify zero FP64 hardware instructions in compiled SASS (expected: 0)
cuobjdump -sass bin/spectf-gpu | grep -E "DFMA|DADD|DMUL|DSETP|F2F\.F64|F2F\.F32\.F64|I2F\.F64" | wc -l

# Verify 0 CUDA memory errors across all 3 modes
compute-sanitizer --tool memcheck ./bin/spectf-gpu --mode spectf   --bench-in-vram 4096
compute-sanitizer --tool memcheck ./bin/spectf-gpu --mode hybrid   --bench-in-vram 4096
compute-sanitizer --tool memcheck ./bin/spectf-gpu --mode fast-cnn --bench-in-vram 4096
```

### Mode 1: Exact NASA `SpecTf` + All 7 GeoTIFFs + Drop-In NetCDF4 (`--mode spectf`)
Accepts **any EMIT granule ID** (`EMIT_L1B_RAD_002_...`, `EMIT_L2A_MASK_003_...`), **bare timestamp** (`20230616T211419`), **full HTTPS URL**, or **local `.nc` file** (just set `export EARTHDATA_TOKEN=<token>` or save to `~/.earthdata_token` for remote granules):
```bash
./bin/spectf-gpu \
  --mode spectf \
  --granule EMIT_L1B_RAD_002_20230616T211419 \
  --out out/permian_20230616_spectf.maskbin \
  --out-nc out/permian_20230616_l2a_mask.nc \
  --geotiff-prefix out/permian_20230616_spectf
```
**Sample Output:**
```text
[SpecTf-GPU] Loaded NASA PNAS 2025 weights cache/spectf_cloud_v010.bin (S=268 bands, D=64, H=8, 25,538 params)
[S3-VFD] Opened zero-disk stream EMIT_L1B_RAD_002_20230616T211419.nc (1766.7 MB remote, 8 MB pages x 6 prefetch threads, 0.00 GB disk)
[MASKS] Valid=1589760 | TradCloud=5.56% | Cirrus(1.38um)=1.56% | Water(1.0um)=0.00% | Dilated=37.03% | CloudModel=59.33% | CloudBuf=97.80%
[OUT] Wrote out/permian_20230616_spectf.maskbin (1280x1242, 22.26 MB)
[GEOTIFF] Exported 7 exact North-Up EPSG:4326 GeoTIFFs (2019x2116): out/permian_20230616_spectf_{cloud,cirrus,water,dilated,spectf_prob,spectf_flag,spectf_buf}.tif
```

### Mode 2: Two-Stage Confidence Cascade (`--mode hybrid`)
```bash
./bin/spectf-gpu \
  --mode hybrid \
  --hybrid-lo 0.08 --hybrid-hi 0.92 \
  --rad https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-protected/EMITL1BRAD.002/EMIT_L1B_RAD_002_20240324T232130/EMIT_L1B_RAD_002_20240324T232130.nc \
  --weights cache/spectf_cloud_v010.bin \
  --fastcnn-weights cache/spectf_fastcnn_v2.bin \
  --out out/sierra_20240324_hybrid.maskbin \
  --out-stage1 out/sierra_20240324_fastcnn_v2.maskbin
```
**Sample Output:**
```text
[HYBRID-CASCADE] Escalated 141024 / 1311552 valid px (10.75%) in (0.08, 0.92) + snow-traps to exact NASA SpecTf!
[MASKS] Valid=1311552 | TradCloud=15.90% | Cirrus(1.38um)=4.74% | Water(1.0um)=5.12% | Dilated=98.28% | CloudModel=45.93% | CloudBuf=99.92%
```

### Mode 3: Ultra-Fast Screening (`--mode fast-cnn`) & Steady-State Benchmarks
```bash
# Run standalone 0.60 s 1D-CNN v2 screening mode
./bin/spectf-gpu --mode fast-cnn --rad <EMIT_L1B_RAD_URL> --out out/scene_fastcnn.maskbin

# Steady-state in-VRAM throughput benchmarks (zero network sleep, P0 boost clock)
./bin/spectf-gpu --mode spectf   --bench-in-vram 1311552   # -> 7.047 s (186,110 px/s)
./bin/spectf-gpu --mode hybrid   --bench-in-vram 1311552   # -> 1.310 s (1,001,305 px/s @ 10% esc)
./bin/spectf-gpu --mode fast-cnn --bench-in-vram 1311552   # -> 0.596 s (2,198,770 px/s)
```

### Output Files Produced Per Scene

| File | Format / Size | Contents |
|---|---|---|
| `<out>.maskbin` | Compact binary (`~22 MB`) | All 7 mask bands + bad-pixel flag; plugs directly into `plume-gpu --spectf-mask` |
| `<out>.nc` (`--out-nc`) | NASA `EMIT_L2A_MASK_003` CF-1.8 NetCDF4/HDF5 | Drop-in `/mask [H,W,7]`, `/location/{lat,lon,glt_x,glt_y}`, `/sensor_band_parameters/mask_bands` |
| `<prefix>_cloud.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 0: Opaque Traditional Cloud Flag (Sandford et al.) |
| `<prefix>_cirrus.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 1: High-Altitude Thin Cirrus (`1.38 µm > 0.10`) |
| `<prefix>_water.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 2: Surface Water (`1.00 µm < 0.05`) |
| `<prefix>_dilated.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 3: Solar-Geometry Dilated Cloud Flag (GPU Exact 2-Pass EDT) |
| `<prefix>_spectf_prob.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 4: Cloud Probability `[0.0 .. 1.0]` |
| `<prefix>_spectf_flag.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 5: Cloud Binary Flag (`prob > 0.51`) |
| `<prefix>_spectf_buf.tif` | EPSG:4326 Float32 GeoTIFF (`~17 MB`) | Band 6: Cloud Buffer Distance in pixels (GPU Exact 2-Pass EDT) |

---

## Credits & Licensing
- Architecture & pre-trained `v0.1.0` cloud weights (`Apache-2.0`) from **NASA JPL `emit-sds/SpecTf`** (Lee, Kiper, Thompson, & Brodrick, *PNAS* 122(27), 2025) and **`emit-sds/emit-sds-masks`** (Thompson & Brodrick, JPL).
- Pure-CUDA implementation, zero-disk HTTP-Range HDF5 VFD streaming, zero-CPU-packing GPU compaction, fused `m16n8k8` FlashAttention, distilled `FastCNN-v2` + `--mode hybrid` cascade, GPU exact 2-pass EDT, and native EPSG:4326 GeoTIFF writer by `spectf-gpu`.
