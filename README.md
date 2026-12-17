> [!WARNING]
> **Experimental GPU Prototype — Not Operationally Certified.** Proof-of-concept pure-CUDA port of NASA JPL's PNAS 2025 `SpecTf` + `EMIT_L2A_MASK` pipeline. Independent validation and edge-case testing welcome!

# spectf-gpu

Pure C++/CUDA GPU engine for **NASA EMIT 7-band cloud, thin-cirrus, water & buffer masking** (`SpecTf` Transformer + optional distilled 1D-CNN + exact GPU 2-pass EDT). **Zero Python, zero PyTorch, zero GDAL, `FP64_OPS = 0`, `memcheck = 0 errors`, and `0.00 GB` raw disk** via direct NASA Earthdata Cloud HTTP-Range streaming.

![Exact spectf-gpu vs Official NASA EMIT_L2A_MASK v3 on Sierra Nevada](assets/spectf_sierra_vs_nasa.png)

## Benchmarks (NVIDIA RTX 2070, `1,311,552`-px Full EMIT Scene)

| Mode | GPU Time | vs. NASA CPU (`3.55 hr`) | Parity vs. NASA `L2A_MASK` v3 (Sierra Nevada) | Best For |
|---|---:|---:|---|---|
| NASA PyTorch CUDA FP32 / FP16 | `83.5 s` / `41.8 s` | `153×` / `306×` | Reference (`100%`) | Baseline |
| **`--mode spectf`** *(exact NASA `v0.1.0`)* | **`6.95 s`** | **`1,841×`** | **`99.09%` acc \| `F1 = 0.9903` \| `r = 0.99704`** | **Default for science** (zero blind spots) |
| **`--mode hybrid`** *(FastCNN-v2 → SpecTf)* | **`1.29 s`** (`10%` esc) | **`9,919×`** | **`98.20%` acc \| `F1 = 0.9805`** (`94.6%` 5-continent blind) | Fast adaptive masking |
| **`--mode fast-cnn`** *(48K 1D-CNN v2)* | **`0.59 s`** (`2.22M px/s`) | **`21,650×`** | **`95.83%` acc \| `F1 = 0.9547`** (`88.8%` 5-continent blind) | Instant cloud-cover triage |

## Quick Start

```bash
# 1. Build (auto-detects CUDA & HDF5; pass ARCH=-arch=sm_89 / sm_90 / sm_120 for RTX 40/50/H100)
make

# 2. Verify build, FP64=0, memcheck=0, and full-scene speed in ~20 s (no login needed)
bash verify_repro.sh

# 3. Run on any NASA EMIT granule ID, timestamp, URL, or local .nc file
export EARTHDATA_TOKEN=<your_token>   # skip if passing a local .nc file
./bin/spectf-gpu --granule 20240324T232130 --out-nc out/mask.nc --geotiff-prefix out/mask
```

Exports drop-in **CF-1.8 NetCDF4 (`--out-nc`)**, **7 North-Up EPSG:4326 GeoTIFFs (`--geotiff-prefix`)**, and `.maskbin` masks for [`plume-gpu`](https://github.com/suzuenhasa/plume-gpu).

## Documentation & Reproducibility
- **Technical Validation & 5-Continent Stress Test:** [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md)
- **Full Commands, Sample Outputs & Visual Gallery:** [`docs/USAGE_AND_GALLERY.md`](docs/USAGE_AND_GALLERY.md)
- **Machine-Readable Benchmarks:** [`benchmarks/spectf_benchmarks.json`](benchmarks/spectf_benchmarks.json) | [`benchmarks/spectf_benchmarks.csv`](benchmarks/spectf_benchmarks.csv)
- **Container:** [`Dockerfile`](Dockerfile)

## Credits
Architecture & `v0.1.0` cloud weights (`Apache-2.0`) from **NASA JPL `emit-sds/SpecTf`** (Lee et al., *PNAS* 2025) and **`emit-sds/emit-sds-masks`** (Thompson & Brodrick, JPL).
