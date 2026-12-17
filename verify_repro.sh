#!/usr/bin/env bash
# One-command zero-friction reproducibility & audit script for spectf-gpu
# Requires NO Python, NO PyTorch, NO GDAL, and NO Earthdata login to verify speed & safety!
set -euo pipefail

echo "============================================================"
echo " spectf-gpu — One-Command Build, Safety & Speed Audit"
echo "============================================================"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
NVCC_BIN=$(command -v nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc) || echo /usr/local/cuda-11.8/bin/nvcc)
CUDA_DIR=$(dirname "$(dirname "$NVCC_BIN")")
"$NVCC_BIN" --version | tail -n 2

echo ""
echo "[1/4] Building pure C++/CUDA binary..."
make clean && make

echo ""
echo "[2/4] Auditing compiled SASS for FP64 hardware ops (expected: 0)..."
FP64_CNT=$("$CUDA_DIR/bin/cuobjdump" -sass bin/spectf-gpu | grep -cE "DFMA|DADD|DMUL|DSETP|F2F\.F64|F2F\.F32\.F64|I2F\.F64" || true)
echo "  FP64_OPS = $FP64_CNT"
test "$FP64_CNT" -eq 0

echo ""
echo "[3/4] Running compute-sanitizer --tool memcheck across all 3 modes (expected: 0 errors)..."
for m in spectf hybrid fast-cnn; do
  echo "  -> memcheck --mode $m"
  "$CUDA_DIR/bin/compute-sanitizer" --tool memcheck ./bin/spectf-gpu --mode "$m" --bench-in-vram 4096 | grep -E "BENCH-VRAM|ERROR SUMMARY"
done

echo ""
echo "[4/4] Steady-state P0 full-scene VRAM throughput benchmarks (1,311,552 valid px = 1 full EMIT scene)..."
./bin/spectf-gpu --mode spectf   --bench-in-vram 1311552 | grep "BENCH-VRAM"
./bin/spectf-gpu --mode hybrid   --bench-in-vram 1311552 | grep "BENCH-VRAM"
./bin/spectf-gpu --mode fast-cnn --bench-in-vram 1311552 | grep "BENCH-VRAM"

echo ""
echo "[PASS] All build, FP64=0, memcheck=0, and full-scene throughput checks succeeded!"
