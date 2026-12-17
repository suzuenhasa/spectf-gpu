#!/usr/bin/env python3
"""Generate 4-panel comparison: Official NASA SpecTf vs Blind FastCNN-v2 vs Blind Hybrid Cascade vs Residual."""
import struct
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_maskbin(path):
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        meta = struct.unpack("<4f", f.read(16))
        H, W = hdr[2], hdr[3]
        n = H * W
        b0 = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
        b1 = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
        b2 = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
        b3 = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
        b4 = np.frombuffer(f.read(n * 4), np.float32).reshape(H, W)
        b5 = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
        b6 = np.frombuffer(f.read(n * 4), np.float32).reshape(H, W)
        bad = np.frombuffer(f.read(n), np.uint8).reshape(H, W)
    return dict(H=H, W=W, b0=b0, b1=b1, b2=b2, b3=b3, b4=b4, b5=b5, b6=b6, bad=bad, meta=meta)


def stats(pred_p, pred_f, nasa_p, nasa_f, ok):
    gp, npv = pred_p[ok], nasa_p[ok]
    gf, nf = pred_f[ok] > 0, nasa_f[ok]
    r = np.corrcoef(gp, npv)[0, 1]
    acc = (gf == nf).mean() * 100.0
    tp = (gf & nf).sum()
    fp = (gf & ~nf).sum()
    fn = (~gf & nf).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return r, acc, f1


def main():
    with h5py.File("/home/suzunik/spectf-gpu/data/nasa_sierra_l2a_mask_v3.nc", "r") as f:
        nasa = f["mask"][:]
    nasa_p = nasa[:, :, 4]
    nasa_f = nasa[:, :, 5] > 0.5
    valid = nasa_p > -9990

    m_v2  = load_maskbin("/home/suzunik/spectf-gpu/out/sierra_20240324_fastcnn_v2.maskbin")
    m_hyb = load_maskbin("/home/suzunik/spectf-gpu/out/sierra_20240324_hybrid.maskbin")

    ok = valid & (m_v2["bad"] == 0) & (m_hyb["bad"] == 0)
    r_v2,  acc_v2,  f1_v2  = stats(m_v2["b4"],  m_v2["b5"],  nasa_p, nasa_f, ok)
    r_hyb, acc_hyb, f1_hyb = stats(m_hyb["b4"], m_hyb["b5"], nasa_p, nasa_f, ok)

    img_nasa = np.where(ok, nasa_p, np.nan)
    img_v2   = np.where(ok, m_v2["b4"], np.nan)
    img_hyb  = np.where(ok, m_hyb["b4"], np.nan)
    img_diff = np.where(ok, m_hyb["b4"] - nasa_p, np.nan)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(22, 5.8), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.04, 0.16, 1, 0.04], wspace=0.08, left=0.015, right=0.955, top=0.84, bottom=0.04)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 5])]
    cax1 = fig.add_subplot(gs[0, 3])
    cax2 = fig.add_subplot(gs[0, 6])
    for ax in axes:
        ax.set_facecolor("#0d1117")
        ax.set_xticks([])
        ax.set_yticks([])

    cmap_p = plt.cm.magma.copy()
    cmap_p.set_bad("#0d1117")
    cmap_d = plt.cm.coolwarm.copy()
    cmap_d.set_bad("#0d1117")

    im0 = axes[0].imshow(img_nasa, cmap=cmap_p, vmin=0, vmax=1, aspect="auto")
    axes[0].set_title("A. Official NASA EMIT_L2A_MASK v3\nSpecTf Prob (3.55 hr CPU / 83.5 s PyTorch FP32)", fontsize=10, pad=8)

    im1 = axes[1].imshow(img_v2, cmap=cmap_p, vmin=0, vmax=1, aspect="auto")
    axes[1].set_title(f"B. BLIND FastCNN-v2 (--mode fast-cnn)\n0.65 s RTX 2070 (2.01M px/s) | r={r_v2:.4f} | F1={f1_v2:.4f} | Acc={acc_v2:.2f}%", fontsize=10, pad=8)

    im2 = axes[2].imshow(img_hyb, cmap=cmap_p, vmin=0, vmax=1, aspect="auto")
    axes[2].set_title(f"C. BLIND Hybrid Cascade (--mode hybrid)\n~1.4 s RTX 2070 | r={r_hyb:.5f} | F1={f1_hyb:.4f} | Acc={acc_hyb:.2f}%", fontsize=10, pad=8)

    im3 = axes[3].imshow(img_diff, cmap=cmap_d, vmin=-0.5, vmax=0.5, aspect="auto")
    axes[3].set_title("D. Hybrid Residual (Hybrid - NASA SpecTf)\nRed: over-predict cloud | Blue: under-predict cloud", fontsize=10, pad=8)

    cb1 = fig.colorbar(im0, cax=cax1)
    cb1.set_label("Cloud Probability [0..1]", fontsize=9)
    cb2 = fig.colorbar(im3, cax=cax2)
    cb2.set_label("Delta Prob [-0.5..+0.5]", fontsize=9)

    fig.suptitle(
        "Sierra Nevada Winter Snowpack + 47% Clouds (EMIT 20240324T232130, 1,311,552 Valid Pixels — 100% Held Out from FastCNN-v2 Training!)",
        fontsize=12.5, fontweight="bold", y=0.96
    )
    out = "/home/suzunik/spectf-gpu/assets/spectf_vs_fastcnn_sierra.png"
    plt.savefig(out, dpi=150, facecolor="#0d1117")
    print(f"[PLOT] Saved {out}")


if __name__ == "__main__":
    main()
