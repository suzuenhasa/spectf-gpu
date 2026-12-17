# `spectf-gpu` — Full Commands, Output Schemas & Visual Gallery

## Visual Gallery

### 1. Exact 7-Band NASA `EMIT_L2A_MASK_003` Parity (`--mode spectf`, `6.95 s` GPU)
![Exact spectf-gpu vs Official NASA EMIT_L2A_MASK v3 on Sierra Nevada](../assets/spectf_sierra_vs_nasa.png)

### 2. Exact `SpecTf` vs Blind `FastCNN-v2` (`0.59 s`) vs Blind `Hybrid` Cascade (`1.29 s`)
![Official NASA SpecTf vs Blind FastCNN-v2 vs Blind Hybrid Cascade on Sierra Nevada](../assets/spectf_vs_fastcnn_sierra.png)

### 3. 5-Continent Out-of-Distribution Stress Test (`9.18M` Unseen Pixels, `0%` Training Overlap)
![5-Continent Strict Blind Stress Test](../assets/global_blind_test_5scenes.png)

---

## Commands & Sample Outputs

### Build & Self-Audit
```bash
make                                  # RTX 2070 (sm_75); pass ARCH=-arch=sm_89 / sm_90 / sm_120 for newer GPUs
bash verify_repro.sh                  # Full build + FP64_OPS=0 + memcheck=0 + steady-state VRAM benchmark
```

### Mode 1: Exact NASA `SpecTf` (`--mode spectf`, default)
Accepts any EMIT granule ID (`EMIT_L1B_RAD_002_...`, `EMIT_L2A_MASK_003_...`), bare timestamp (`20230616T211419`), full HTTPS URL, or local `.nc` file:
```bash
export EARTHDATA_TOKEN=<your_token>   # optional if using a local .nc file
./bin/spectf-gpu \
  --mode spectf \
  --granule 20230616T211419 \
  --out out/permian_20230616_spectf.maskbin \
  --out-nc out/permian_20230616_l2a_mask.nc \
  --geotiff-prefix out/permian_20230616_spectf
```
```text
[RESOLVE] Granule '20230616T211419' -> https://data.lpdaac.earthdatacloud.nasa.gov/.../EMIT_L1B_RAD_002_20230616T211419.nc
[MASKS] Valid=1589760 | TradCloud=5.56% | Cirrus(1.38um)=1.56% | Water(1.0um)=0.00% | Dilated=37.03% | CloudModel=59.33% | CloudBuf=97.80%
[OUT] Wrote out/permian_20230616_spectf.maskbin (1280x1242, 22.26 MB)
[NETCDF4] Wrote drop-in NASA EMIT_L2A_MASK_003 CF-1.8 HDF5/NetCDF4: out/permian_20230616_l2a_mask.nc (1280x1242x7)
[GEOTIFF] Exported 7 exact North-Up EPSG:4326 GeoTIFFs (2019x2116): out/permian_20230616_spectf_{cloud,cirrus,water,dilated,spectf_prob,spectf_flag,spectf_buf}.tif
```

### Mode 2: Adaptive Two-Stage Cascade (`--mode hybrid`)
```bash
./bin/spectf-gpu \
  --mode hybrid --hybrid-lo 0.08 --hybrid-hi 0.92 \
  --granule 20240324T232130 \
  --out out/sierra_20240324_hybrid.maskbin \
  --out-stage1 out/sierra_20240324_fastcnn_v2.maskbin
```

### Mode 3: Ultra-Fast Screening (`--mode fast-cnn`) & Steady-State Benchmarks
```bash
./bin/spectf-gpu --mode fast-cnn --granule 20240324T232130 --out out/scene_fastcnn.maskbin

# In-VRAM steady-state GPU benchmarks (zero download, zero login)
./bin/spectf-gpu --mode spectf   --bench-in-vram 1311552   # 6.95 s (189K px/s)
./bin/spectf-gpu --mode hybrid   --bench-in-vram 1311552   # 1.29 s (1.02M px/s @ 10% esc)
./bin/spectf-gpu --mode fast-cnn --bench-in-vram 1311552   # 0.59 s (2.22M px/s)
```

### Docker
```bash
docker build --build-arg GPU_ARCH=-arch=sm_89 -t spectf-gpu .
docker run --gpus all spectf-gpu --mode spectf --bench-in-vram 1311552
```

---

## Output Files Produced Per Scene

| File | Format | Contents |
|---|---|---|
| `<out>.maskbin` | Binary (`~22 MB`) | All 7 mask bands; plugs directly into `plume-gpu --spectf-mask` |
| `<out>.nc` (`--out-nc`) | CF-1.8 NetCDF4/HDF5 | Drop-in NASA `EMIT_L2A_MASK_003` schema (`/mask [H,W,7]`, `/location/*`, `/sensor_band_parameters/mask_bands`) |
| `<prefix>_cloud.tif` | EPSG:4326 GeoTIFF | Band 0: Opaque Traditional Cloud Flag (Sandford et al.) |
| `<prefix>_cirrus.tif` | EPSG:4326 GeoTIFF | Band 1: Thin Cirrus (`1.38 µm > 0.10`, Gao & Goetz) |
| `<prefix>_water.tif` | EPSG:4326 GeoTIFF | Band 2: Surface Water (`1.00 µm < 0.05`, CORAL) |
| `<prefix>_dilated.tif` | EPSG:4326 GeoTIFF | Band 3: Solar-Geometry Dilated Cloud Flag (GPU Exact 2-Pass EDT) |
| `<prefix>_spectf_prob.tif` | EPSG:4326 GeoTIFF | Band 4: Cloud Probability `[0.0 .. 1.0]` |
| `<prefix>_spectf_flag.tif` | EPSG:4326 GeoTIFF | Band 5: Cloud Flag (`prob > 0.51`) |
| `<prefix>_spectf_buf.tif` | EPSG:4326 GeoTIFF | Band 6: Cloud Buffer Distance in pixels (GPU Exact 2-Pass EDT) |
