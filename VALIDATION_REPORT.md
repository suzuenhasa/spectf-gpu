# `spectf-gpu` — Technical Validation & Benchmark Report

> **Status:** Experimental open-source GPU acceleration prototype — not operationally certified. All metrics below are reproducible on consumer/datacenter NVIDIA GPUs via `bash verify_repro.sh` and `benchmarks/spectf_benchmarks.{json,csv}`.

---

## 1. Hardware, Compiler & Audit Specifications

| Component | Specification |
|---|---|
| **GPU** | NVIDIA GeForce RTX 2070 (`8192 MiB`, Turing `sm_75`, `7.5 TFLOPS` FP32 / `59.7 TFLOPS` FP16 Tensor Core) |
| **Driver / CUDA** | Driver `616.92`, CUDA `11.8.89` (`nvcc -O3 -arch=sm_75 -std=c++17`) — portable `Makefile` + `Dockerfile` support `sm_75..sm_120` |
| **FP64 SASS Audit** | `FP64_OPS = 0` (`cuobjdump -sass bin/spectf-gpu`) |
| **Memory Safety** | `compute-sanitizer --tool memcheck`: **`0 errors`** across all 3 modes (`spectf`, `hybrid`, `fast-cnn`) |
| **PyTorch FP32 Parity** | `--mode spectf`: `mean_abs_err = 0.000291` \| `--mode fast-cnn` (v2): `mean_abs_err = 0.000138` (`N = 1,024` real spectra) |
| **Raw Disk Footprint** | **`0.00 GB`** (streams remote `1.77 GB` NASA `EMIT_L1B_RAD` granules directly via HTTP-Range HDF5 VFD) |

---

## 2. Compute Time vs. I/O Time (Separated Apples-to-Apples)

Full NASA EMIT scene (`1,280 × 1,242`, **`1,311,552` valid pixels**, exact `S = 268`, `D = 64`, `H = 8` architecture):

| Runtime / Mode | Steady-State GPU Compute | Zero-CPU-Pack PCIe DMA + 2× GPU EDT | Remote HTTPS Stream (~20 MB/s home link) | Speedup vs. NASA PyTorch CPU (1T) |
|---|---:|---:|---:|---:|
| NASA PyTorch CPU (1 thread, same host) | `12,795 s` (`3.55 hr`) | — | — | `1×` |
| NASA PyTorch CUDA FP32 (RTX 2070) | `83.45 s` | — | — | `153×` |
| NASA PyTorch CUDA FP16 (RTX 2070) | `41.77 s` | — | — | `306×` |
| **`spectf-gpu --mode spectf`** (exact NASA `v0.1.0`) | **`7.047 s`** (`186K px/s`) | `+0.21 s` DMA + `20 ms` EDT | `~90 s` *(0.00 GB disk)* | **`1,816×`** (`11.8×` vs PyTorch FP32) |
| **`spectf-gpu --mode hybrid`** (`10%` escalated) | **`1.310 s`** (`1.00M px/s`) | `+0.25 s` DMA + `20 ms` EDT | `~90 s` *(0.00 GB disk)* | **`9,767×`** (`63.7×` vs PyTorch FP32) |
| **`spectf-gpu --mode fast-cnn`** (`48K` 1D-CNN v2) | **`0.596 s`** (`2.20M px/s`) | `+0.25 s` DMA + `20 ms` EDT | `~90 s` *(0.00 GB disk)* | **`21,468×`** (`140×` vs PyTorch FP32) |

*Note on live slow-network timing:* During `~95 s` home-internet streams, the RTX 2070 drops to `300 MHz` idle P8 clocks during 4.5-second network waits between slabs; steady-state P0 compute (`--bench-in-vram 1311552` or AWS `us-west-2` / local NVMe) matches the exact table above.

---

## 3. Reference Validation Against Official NASA DAAC Granules

### A. Primary Validation: Winter Sierra Nevada Snowpack + 47% Clouds (`N = 1,311,552` px)
- **Input Granule:** `EMIT_L1B_RAD_002_20240324T232130` (`Mean SZA = 57.7°`, 100% held out from `FastCNN-v2` training)
- **Reference Granule:** `EMIT_L2A_MASK_003_20240324T232130`

| Mode / Layer | Pearson `r` | Accuracy | `F1` | `IoU` | `MAE` / `MedAE` |
|---|---:|---:|---:|---:|---|
| **Exact `--mode spectf` (Band 4/5)** | **`0.99704`** | **`99.09%`** | **`0.9903`** | **`0.9807`** | `0.0104` / **`0.000214`** |
| **Blind `--mode hybrid` (`10.75%` esc)** | **`0.97841`** | **`98.20%`** | **`0.9805`** | **`0.9617`** | `0.0247` / `0.001129` |
| **Blind `--mode fast-cnn` (v2, 16 biomes)** | **`0.95522`** | **`95.83%`** | **`0.9547`** | **`0.9134`** | `0.0463` / `0.001270` |
| Band 1: Cirrus (`1.38 µm`) | — | `99.78%` | `0.9765` | — | — |
| Band 2: Water (`1.00 µm`) | — | `99.54%` | `0.9570` | — | — |
| Band 3 & Band 6: GPU 2-Pass EDT | `0.98275` | `97.46%` | `0.9869` | — | `MAE = 0.304 px` |

### B. 5-Continent Out-of-Distribution Stress Test (`N = 9,180,864` Unseen Pixels, `0%` Training Overlap)

| Unseen NASA DAAC Granule | Biome / Edge Case | Valid Px | `TradCloud` `F1` | `FastCNN-v2` Acc (`F1`) | `Hybrid` Acc (`F1`, `%` esc) |
|---|---|---:|---:|---:|---|
| `EMIT_L1B_RAD_002_20240405T074733` | Aral Sea white salt pan | `2,543,616` | `0.294` | `83.90%` (`0.862`) | `94.20%` (`0.944`, `50.8%`) |
| `EMIT_L1B_RAD_002_20240321T100809` | Ganges Valley aerosol haze | `1,589,760` | `0.260` | `86.52%` (`0.886`) | `95.85%` (`0.964`, `57.9%`) |
| `EMIT_L1B_RAD_002_20240404T160851` | Central Mexico volcanic | `1,351,296` | `0.025` | `97.18%` (`0.893`) | `98.59%` (`0.948`, `13.6%`) |
| `EMIT_L1B_RAD_002_20240203T112946` | Pyrenees winter snow | `2,702,592` | `0.059` | `87.70%` (`0.876`) | `90.97%` (`0.912`, `6.4%`) |
| `EMIT_L1B_RAD_002_20240903T171123` | Southern Patagonia ice | `993,600` | `0.564` | `96.22%` (`0.946`) | `98.42%` (`0.977`, `18.9%`) |
| **Global Aggregate** | **5 unseen continents** | **`9,180,864`** | **`0.228`** | **`88.76%` (`0.880`)** | **`94.64%` (`0.940`)** |

---

## 4. Honest Failure Modes & Recommendations
1. **Distilled `FastCNN-v2` overconfidence on thin high-SZA cirrus veils:** On `spain_pyrenees` (`SZA = 59.2°`), `FastCNN-v2` assigned `p < 0.08` to a wispy thin cloud veil, preventing `--mode hybrid` from escalating those pixels (`90.97%` vs `99.1%` exact `SpecTf`). For mission-critical masking, use **`--mode spectf` (`7.05 s`)**.
2. **Thin clouds vs. SWIR methane (`2.3 µm`):** `SpecTf` is intentionally sensitive to optically thin clouds for `L2A_RFL` mineralogy; for `L2B_CH4ENH` methane detection, `plume-gpu` uses Band 0 (opaque) + Band 1 (cirrus) + Band 2 (water) for hard masking and Band 4 (`SpecTf` prob) as a plume QC tag.

## 5. Drop-In Output Formats
- **NASA `EMIT_L2A_MASK_003` CF-1.8 NetCDF4/HDF5:** `--out-nc out/scene_l2a_mask.nc` (`/mask [H,W,7]`, `/location/{lat,lon,glt_x,glt_y}`, `/sensor_band_parameters/mask_bands`, `geotransform`).
- **North-Up EPSG:4326 Float32 GeoTIFFs (7 layers):** `--geotiff-prefix out/scene` (`-9999` nodata, exact NASA GLT grid).
- **Compact `.maskbin`:** plugs directly into `plume-gpu --spectf-mask`.
