#!/usr/bin/env python3
"""Generate 5-continent blind stress-test visual montage (9.18M unseen pixels)."""
import json, struct
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_mb(path):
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
    return dict(b0=b0, b4=b4, b5=b5, bad=bad)


def metrics(p, flg, np_v, nf_v, ok):
    gp, nv = p[ok], np_v[ok]
    gf, nf = flg[ok] > 0, nf_v[ok]
    r = np.corrcoef(gp, nv)[0, 1]
    acc = (gf == nf).mean() * 100.0
    tp = (gf & nf).sum(); fp = (gf & ~nf).sum(); fn = (~gf & nf).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return r, acc, f1


NICE_NAMES = {
    "aral_saltpan":    "1. Aral Sea Salt Pan (Kazakhstan)",
    "ganges_haze":     "2. Ganges Valley Haze (India)",
    "mexico_volcano":  "3. Volcanic Highlands (Mexico)",
    "spain_pyrenees":  "4. Pyrenees Winter Snow (Europe)",
    "patagonia_south": "5. Southern Patagonia Ice (S. Hem.)",
}


def main():
    scenes = json.load(open("/home/suzunik/spectf-gpu/data/blind/scenes_5.json"))
    plt.style.use("dark_background")
    fig, axes = plt.subplots(len(scenes), 4, figsize=(20, 19), dpi=130)
    fig.patch.set_facecolor("#0d1117")

    cmap_p = plt.cm.magma.copy(); cmap_p.set_bad("#0d1117")
    cmap_d = plt.cm.coolwarm.copy(); cmap_d.set_bad("#0d1117")

    for row, (tag, ts, _) in enumerate(scenes):
        with h5py.File(f"/home/suzunik/spectf-gpu/data/blind/{tag}_{ts}_mask.nc", "r") as f:
            nasa = f["mask"][:]
        np_v, nf_v = nasa[:, :, 4], nasa[:, :, 5] > 0.5
        valid = np_v > -9990
        m_v2  = load_mb(f"/home/suzunik/spectf-gpu/out/blind/{tag}_fastcnn_v2.maskbin")
        m_hyb = load_mb(f"/home/suzunik/spectf-gpu/out/blind/{tag}_hybrid.maskbin")
        ok = valid & (m_hyb["bad"] == 0)

        r2, acc2, f12 = metrics(m_v2["b4"], m_v2["b5"], np_v, nf_v, ok)
        rh, acch, f1h = metrics(m_hyb["b4"], m_hyb["b5"], np_v, nf_v, ok)

        # Subsample 2x along rows for ultra-long orbits so aspect stays clean
        step = max(1, np_v.shape[0] // 640)
        s_ok = ok[::step, ::2]
        imgs = [
            np.where(s_ok, np_v[::step, ::2], np.nan),
            np.where(s_ok, m_v2["b4"][::step, ::2], np.nan),
            np.where(s_ok, m_hyb["b4"][::step, ::2], np.nan),
            np.where(s_ok, (m_hyb["b4"] - np_v)[::step, ::2], np.nan),
        ]
        titles = [
            f"{NICE_NAMES.get(tag, tag)}\nNASA EMIT_L2A_MASK v3 ({ok.sum()/1e6:.2f}M px)",
            f"Blind FastCNN-v2 (0.65s/scene)\nAcc={acc2:.2f}% | F1={f12:.4f} | r={r2:.4f}",
            f"Blind Hybrid Cascade (~1.4s/scene)\nAcc={acch:.2f}% | F1={f1h:.4f} | r={rh:.4f}",
            "Hybrid Residual (Hybrid - NASA)\nRed: over-predict | Blue: under-predict",
        ]
        for col in range(4):
            ax = axes[row, col]
            ax.set_facecolor("#0d1117")
            ax.set_xticks([]); ax.set_yticks([])
            if col < 3:
                ax.imshow(imgs[col], cmap=cmap_p, vmin=0, vmax=1, aspect="auto")
            else:
                ax.imshow(imgs[col], cmap=cmap_d, vmin=-0.5, vmax=0.5, aspect="auto")
            ax.set_title(titles[col], fontsize=9.5, pad=5)

    fig.suptitle(
        "5-Continent Strict Blind Stress Test (9.18 Million Unseen Pixels — Zero Overlap with 16 Training Scenes!)",
        fontsize=14, fontweight="bold", y=0.992
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.945, bottom=0.015, wspace=0.06, hspace=0.28)
    out = "/home/suzunik/spectf-gpu/assets/global_blind_test_5scenes.png"
    plt.savefig(out, dpi=130, facecolor="#0d1117")
    print(f"[PLOT] Saved {out}")


if __name__ == "__main__":
    main()
