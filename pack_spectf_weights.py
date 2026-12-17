#!/usr/bin/env python3
"""
pack_spectf_weights.py — Pack NASA JPL PNAS 2025 SpecTf Cloud weights (v0.1.0,
Apache-2.0) + exact EMIT 285-band resampled solar irradiance (irr.npy) into a
compact zero-Python binary (`cache/spectf_cloud_v010.bin`, ~106 KB) for spectf-gpu.
"""
import os
import struct
import numpy as np
import torch

SPECTF_MAGIC = 0x53505446  # "SPTF"


def resample_gaussian(wl_hi, val_hi, wl_out, fwhm_out):
    out = np.zeros(len(wl_out), dtype=np.float64)
    for i, (wc, fw) in enumerate(zip(wl_out, fwhm_out)):
        sig = float(fw) / 2.354820045
        m = np.abs(wl_hi - wc) <= 4.0 * sig
        if m.sum() == 0:
            out[i] = np.interp(wc, wl_hi, val_hi)
        else:
            k = np.exp(-0.5 * ((wl_hi[m] - wc) / sig) ** 2)
            k /= k.sum()
            out[i] = float(np.sum(k * val_hi[m]))
    return out.astype(np.float32)


def main():
    os.chdir("/home/suzunik/spectf-gpu")
    with open("/home/suzunik/plume-gpu/cache/emit_exact_wl_fwhm.bin", "rb") as f:
        raw = np.frombuffer(f.read(), np.float32)
        nb = len(raw) // 2
        wl_285 = raw[:nb].copy()
        fwhm_285 = raw[nb:].copy()

    # Exact NASA spectf_cloud_config.yml drop ranges: [[0, 405], [1275, 1321], [2455, 9999]]
    drop = [(0.0, 405.0), (1275.0, 1321.0), (2455.0, 9999.0)]
    keep = []
    for i, w in enumerate(wl_285):
        if any(lo <= w <= hi for lo, hi in drop):
            continue
        keep.append(i)
    keep_idx = np.array(keep, dtype=np.int32)
    S = len(keep_idx)
    wl_s = wl_285[keep_idx].astype(np.float32)
    print(f"[SpecTf-Pack] EMIT bands={nb} -> active SpecTf bands S={S} ({wl_s[0]:.2f}..{wl_s[-1]:.2f} nm)")
    assert S == 268, f"Expected S=268, got {S}"

    # Resample NASA irr.npy [uW / cm^2 / nm] onto exact 285 EMIT bands
    irr = np.load("data/irr.npy")
    irr_285 = resample_gaussian(irr[:, 0], irr[:, 1], wl_285, fwhm_285)
    print(f"[SpecTf-Pack] Resampled NASA irr.npy -> 285 EMIT bands: [{irr_285.min():.3f}..{irr_285.max():.3f}] uW/cm^2/nm")

    # Load exact NASA JPL PyTorch state dict (v0.1.0)
    sd = torch.load("data/spectf_current.pt", map_location="cpu", weights_only=False)
    def t(name):
        return sd[name].detach().cpu().numpy().astype(np.float32)

    emb_w   = t("spectral_embed.linear.weight")                 # (64, 2)
    emb_b   = t("spectral_embed.linear.bias")                   # (64,)
    ln1_w   = t("layers.0.norm1.weight")                        # (64,)
    ln1_b   = t("layers.0.norm1.bias")                          # (64,)
    qkv_w   = t("layers.0.attention.attention.in_proj_weight")  # (192, 64)
    qkv_b   = t("layers.0.attention.attention.in_proj_bias")    # (192,)
    out_w   = t("layers.0.attention.attention.out_proj.weight") # (64, 64)
    out_b   = t("layers.0.attention.attention.out_proj.bias")   # (64,)
    ln2_w   = t("layers.0.norm2.weight")                        # (64,)
    ln2_b   = t("layers.0.norm2.bias")                          # (64,)
    ff1_w   = t("layers.0.ff.linear1.weight")                   # (64, 64)
    ff1_b   = t("layers.0.ff.linear1.bias")                     # (64,)
    ff2_w   = t("layers.0.ff.linear2.weight")                   # (64, 64)
    ff2_b   = t("layers.0.ff.linear2.bias")                     # (64,)
    head_w  = t("head.weight")                                  # (2, 64)
    head_b  = t("head.bias")                                    # (2,)

    out_path = "cache/spectf_cloud_v010.bin"
    with open(out_path, "wb") as f:
        # Header: magic, ver, nb_full(285), S(268), D(64), n_heads(8), dim_ff(64), reserved
        f.write(struct.pack("<8I", SPECTF_MAGIC, 1, nb, S, 64, 8, 64, 0))
        wl_285.astype(np.float32).tofile(f)
        irr_285.astype(np.float32).tofile(f)
        keep_idx.tofile(f)
        for arr in [emb_w, emb_b, ln1_w, ln1_b, qkv_w, qkv_b, out_w, out_b,
                    ln2_w, ln2_b, ff1_w, ff1_b, ff2_w, ff2_b, head_w, head_b]:
            arr.tofile(f)
    print(f"[SpecTf-Pack] Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")

    # Reference PyTorch parity check vectors (clear soil, bright gypsum, thick cloud, thin cirrus, dark water)
    rng = np.random.default_rng(42)
    test_toa = np.zeros((5, S), dtype=np.float32)
    test_toa[0] = 0.15 + 0.15 * (wl_s / 2500.0)                      # clear tan soil
    test_toa[1] = 0.35 + 0.20 * np.sin(wl_s / 600.0)                 # bright desert/gypsum
    test_toa[2] = 0.78 - 0.10 * (wl_s / 2500.0)                      # thick white cloud
    test_toa[3] = 0.25 + 0.25 * np.exp(-((wl_s - 1380.0)/60.0)**2)   # thin cirrus peak at 1380nm
    test_toa[4] = 0.03 * np.exp(-(wl_s - 400.0)/500.0)               # dark ocean water

    # Exact PyTorch forward pass using identical ops as spectf/model.py
    x = torch.from_numpy(test_toa).unsqueeze(-1)  # (5, 268, 1)
    bd = ((torch.from_numpy(wl_s) - 1440.0) / 600.0).view(1, S, 1).expand_as(x)
    x = torch.cat([x, bd], dim=-1)                # (5, 268, 2)
    x = torch.tanh(torch.nn.functional.linear(x, torch.from_numpy(emb_w), torch.from_numpy(emb_b)))
    x = torch.nn.functional.layer_norm(x, (64,), torch.from_numpy(ln1_w), torch.from_numpy(ln1_b), 1e-5)
    qkv = torch.nn.functional.linear(x, torch.from_numpy(qkv_w), torch.from_numpy(qkv_b))
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(5, S, 8, 8).transpose(1, 2)
    k = k.view(5, S, 8, 8).transpose(1, 2)
    v = v.view(5, S, 8, 8).transpose(1, 2)
    att = torch.softmax((q @ k.transpose(-2, -1)) / (8.0 ** 0.5), dim=-1) @ v
    att = att.transpose(1, 2).contiguous().view(5, S, 64)
    x = torch.nn.functional.linear(att, torch.from_numpy(out_w), torch.from_numpy(out_b))
    x = torch.nn.functional.layer_norm(x, (64,), torch.from_numpy(ln2_w), torch.from_numpy(ln2_b), 1e-5)
    x = torch.nn.functional.gelu(torch.nn.functional.linear(x, torch.from_numpy(ff1_w), torch.from_numpy(ff1_b)))
    x = torch.nn.functional.linear(x, torch.from_numpy(ff2_w), torch.from_numpy(ff2_b))
    x = x.max(dim=1).values
    logits = torch.nn.functional.linear(x, torch.from_numpy(head_w), torch.from_numpy(head_b))
    probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
    names = ["Clear Soil", "Bright Gypsum", "Thick Cloud", "Thin Cirrus", "Dark Water"]
    print("\n[PyTorch Reference SpecTf Probabilities]")
    for nm, pr in zip(names, probs):
        print(f"  {nm:15s}: P(cloud) = {pr:.6f}")
    np.savez("cache/spectf_ref_test.npz", toa=test_toa, probs=probs)


if __name__ == "__main__":
    main()
