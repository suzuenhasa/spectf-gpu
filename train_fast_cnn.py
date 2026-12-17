#!/usr/bin/env python3
"""
Train & export a distilled Multi-Scale 1D-CNN student (FastSpecCNN, 47K params, 0.79 MFLOP/px)
from NASA EMIT_L2A_MASK_003 SpecTf teacher probabilities across 4 diverse biomes.
Held-out Sierra Nevada (20240324T232130) is NEVER used during training.
"""
import glob, os, struct, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FCNN_MAGIC = 0x46434E4E  # "FCNN"


class FastSpecCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3)
        self.b1 = nn.BatchNorm1d(16)
        self.c2 = nn.Conv1d(16, 24, kernel_size=5, stride=2, padding=2)
        self.b2 = nn.BatchNorm1d(24)
        self.c3 = nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2)
        self.b3 = nn.BatchNorm1d(32)
        self.c4 = nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2)
        self.b4 = nn.BatchNorm1d(32)
        self.fc1 = nn.Linear(17 * 32 + 17, 64)
        self.bfc1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        # x: (B, 268)
        # Exact 17-bin raw spectral-region mean skip (16 bands each; last bin 12 bands)
        B = x.shape[0]
        skips = []
        for j in range(17):
            i0 = j * 16
            i1 = min(268, i0 + 16)
            skips.append(x[:, i0:i1].mean(dim=1, keepdim=True))
        skip = torch.cat(skips, dim=1)  # (B, 17)

        h = x.unsqueeze(1)  # (B, 1, 268)
        h = F.relu(self.b1(self.c1(h)))  # (B, 16, 134)
        h = F.relu(self.b2(self.c2(h)))  # (B, 24, 67)
        h = F.relu(self.b3(self.c3(h)))  # (B, 32, 34)
        h = F.relu(self.b4(self.c4(h)))  # (B, 32, 17)

        # Transpose to [B, 17, 32] -> flatten so layout matches CUDA s_buf[t * 32 + c]!
        h = h.transpose(1, 2).contiguous().view(B, 17 * 32)
        feat = torch.cat([h, skip], dim=1)  # (B, 561)
        h = F.relu(self.bfc1(self.fc1(feat)))
        return self.fc2(h).squeeze(1)  # raw logits


def fold_conv_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d):
    w = conv.weight.detach().cpu().numpy()  # (C_out, C_in, K)
    b = conv.bias.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_f = w * scale[:, None, None]
    b_f = (b - mean) * scale + beta
    return w_f.astype(np.float32), b_f.astype(np.float32)


def fold_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d):
    w = lin.weight.detach().cpu().numpy()  # (C_out, C_in)
    b = lin.bias.detach().cpu().numpy()
    gamma = bn.weight.detach().cpu().numpy()
    beta = bn.bias.detach().cpu().numpy()
    mean = bn.running_mean.detach().cpu().numpy()
    var = bn.running_var.detach().cpu().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w_f = w * scale[:, None]
    b_f = (b - mean) * scale + beta
    return w_f.astype(np.float32), b_f.astype(np.float32)


def export_folded_weights(model: FastSpecCNN, out_path: str):
    model.eval()
    c1_w, c1_b = fold_conv_bn(model.c1, model.b1)  # (16, 1, 7) -> [7, 16]
    c2_w, c2_b = fold_conv_bn(model.c2, model.b2)  # (24, 16, 5) -> [5, 16, 24]
    c3_w, c3_b = fold_conv_bn(model.c3, model.b3)  # (32, 24, 5) -> [5, 24, 32]
    c4_w, c4_b = fold_conv_bn(model.c4, model.b4)  # (32, 32, 5) -> [5, 32, 32]
    fc1_w, fc1_b = fold_linear_bn(model.fc1, model.bfc1)  # (64, 561) -> [561, 64]
    fc2_w = model.fc2.weight.detach().cpu().numpy().reshape(64).astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().reshape(1).astype(np.float32)

    c1_t = np.ascontiguousarray(c1_w[:, 0, :].T)            # (7, 16)
    c2_t = np.ascontiguousarray(c2_w.transpose(2, 1, 0))    # (5, 16, 24)
    c3_t = np.ascontiguousarray(c3_w.transpose(2, 1, 0))    # (5, 24, 32)
    c4_t = np.ascontiguousarray(c4_w.transpose(2, 1, 0))    # (5, 32, 32)
    fc1_t = np.ascontiguousarray(fc1_w.T)                   # (561, 64)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8I", FCNN_MAGIC, 1, 268, 16, 24, 32, 32, 64))
        for arr in (c1_t, c1_b, c2_t, c2_b, c3_t, c3_b, c4_t, c4_b, fc1_t, fc1_b, fc2_w, fc2_b):
            f.write(arr.astype(np.float32).tobytes())
    n_params = sum(a.size for a in (c1_t, c1_b, c2_t, c2_b, c3_t, c3_b, c4_t, c4_b, fc1_t, fc1_b, fc2_w, fc2_b))
    print(f"[EXPORT] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB, {n_params:,} folded FP32 params)")


def load_bins(pattern: str):
    xs, ys, names = [], [], []
    for p in sorted(glob.glob(pattern)):
        with open(p, "rb") as f:
            n, s = struct.unpack("<2I", f.read(8))
            assert s == 268, f"Unexpected bands {s} in {p}"
            x = np.frombuffer(f.read(n * s * 4), dtype=np.float32).reshape(n, s)
            y = np.frombuffer(f.read(n * 4), dtype=np.float32).copy()
        # Clean any stray NaN/extreme values
        ok = np.isfinite(x).all(axis=1) & np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        x, y = x[ok], y[ok]
        xs.append(x)
        ys.append(y)
        names.append(os.path.basename(p))
        print(f"  Loaded {os.path.basename(p)}: N={len(y):,} | cloud={(y > 0.51).mean()*100:.1f}%")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), names


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    X, Y, _ = load_bins("/home/suzunik/spectf-gpu/data/train/*_toa.bin")
    N = len(Y)
    print(f"[TRAIN] Total global training set: N={N:,} spectra across 4 biomes | cloud={(Y > 0.51).mean()*100:.1f}%")

    # 95% train / 5% in-distribution monitor split (Sierra Nevada remains 100% held out!)
    perm = np.random.permutation(N)
    n_val = int(0.05 * N)
    va_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr = torch.from_numpy(X[tr_idx]).to(device)
    Y_tr = torch.from_numpy(Y[tr_idx]).to(device)
    X_va = torch.from_numpy(X[va_idx]).to(device)
    Y_va = torch.from_numpy(Y[va_idx]).to(device)

    model = FastSpecCNN().to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] FastSpecCNN parameters: {n_p:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 25
    batch_size = 2048
    steps_per_epoch = (len(tr_idx) + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=1e-5)

    t0 = time.time()
    best_loss = 1e9
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        tr_loss = 0.0
        for i in range(0, len(tr_idx), batch_size):
            idx = order[i:i + batch_size]
            xb = X_tr[idx]
            yb = Y_tr[idx]
            # Mild illumination + sensor noise augmentation for cross-biome generalization
            if ep <= epochs - 3:
                gain = 1.0 + 0.03 * torch.randn(xb.shape[0], 1, device=device)
                noise = 0.0015 * torch.randn_like(xb)
                xb = xb * gain + noise
            logits = model(xb)
            # Soft distillation BCE against NASA SpecTf teacher probabilities!
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= len(tr_idx)

        model.eval()
        with torch.no_grad():
            va_probs = []
            va_loss = 0.0
            for i in range(0, len(va_idx), 4096):
                xb = X_va[i:i + 4096]
                yb = Y_va[i:i + 4096]
                lg = model(xb)
                va_loss += F.binary_cross_entropy_with_logits(lg, yb).item() * len(xb)
                va_probs.append(torch.sigmoid(lg))
            va_loss /= len(va_idx)
            vp = torch.cat(va_probs).cpu().numpy()
            vy = Y[va_idx]
            r = np.corrcoef(vp, vy)[0, 1]
            tp = ((vp > 0.51) & (vy > 0.51)).sum()
            fp = ((vp > 0.51) & (vy <= 0.51)).sum()
            fn = ((vp <= 0.51) & (vy > 0.51)).sum()
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, 15, 20, epochs):
            print(f"  Epoch {ep:2d}/{epochs} | tr_bce={tr_loss:.5f} | va_bce={va_loss:.5f} | va_r={r:.5f} | va_F1={f1:.5f} | {time.time()-t0:.1f}s", flush=True)

    model.load_state_dict(best_state)
    export_folded_weights(model, "/home/suzunik/spectf-gpu/cache/spectf_fastcnn_v1.bin")

    # Export a 1024-sample PyTorch self-test binary to verify bit-exact CUDA parity!
    model.eval()
    with torch.no_grad():
        x_st = X[va_idx[:1024]].astype(np.float32)
        p_st = torch.sigmoid(model(torch.from_numpy(x_st).to(device))).cpu().numpy().astype(np.float32)
    st_path = "/home/suzunik/spectf-gpu/data/train/fastcnn_selftest_1024.bin"
    with open(st_path, "wb") as f:
        f.write(struct.pack("<I", 1024))
        f.write(x_st.tobytes())
        f.write(p_st.tobytes())
    print(f"[SELF-TEST] Wrote {st_path} (1,024 PyTorch reference spectra)")


if __name__ == "__main__":
    main()
