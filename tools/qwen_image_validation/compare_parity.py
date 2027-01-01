#!/usr/bin/env python3
"""Stage-by-stage mathematical parity comparator (native faf vs offline Diffusers reference).

Computes max_abs_error, relative L2 error, and cosine similarity at every checkpoint:
  1. cond_bf16.bin       (text conditioning embeddings, pre-final-RMSNorm)
  2. sigmas_f32.bin      (sampling schedule)
  3. block0_out_bf16.bin (first transformer block output)
  4. step0_vel_f32.bin   (step 0 velocity prediction)
  5. step0_lat_f32.bin   (step 0 post-Euler latent)
  6. final_lat_f32.bin   (final 8-step latent)
  7. vae_in_f32.bin      (post-denormalisation VAE input)
  8. rgba_u8.bin         (decoded RGBA pixels)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_bf16(path: Path) -> np.ndarray:
    u16 = np.fromfile(str(path), dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def psnr_u8(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((test.astype(np.float64) - ref.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _gaussian_kernel_1d(win: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(win, dtype=np.float64) - (win - 1) / 2.0
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _conv2d_sep(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    pad = len(k) // 2
    p = np.pad(img, ((0, 0), (pad, pad)), mode="reflect")
    h = np.tensordot(np.lib.stride_tricks.sliding_window_view(p, len(k), axis=1), k, axes=([2], [0]))
    p2 = np.pad(h, ((pad, pad), (0, 0)), mode="reflect")
    return np.tensordot(np.lib.stride_tricks.sliding_window_view(p2, len(k), axis=0), k, axes=([2], [0]))


def ssim_rgb_u8(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    """Mean RGB SSIM (Wang et al. 2004, 11x11 Gaussian sigma=1.5, L=255, K1=0.01, K2=0.03)."""
    k = _gaussian_kernel_1d(11, 1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    vals = []
    for ch in range(3):
        x = ref_rgb[:, :, ch].astype(np.float64)
        y = test_rgb[:, :, ch].astype(np.float64)
        mx = _conv2d_sep(x, k)
        my = _conv2d_sep(y, k)
        vx = np.maximum(0.0, _conv2d_sep(x * x, k) - mx * mx)
        vy = np.maximum(0.0, _conv2d_sep(y * y, k) - my * my)
        vxy = _conv2d_sep(x * y, k) - mx * my
        smap = ((2.0 * mx * my + c1) * (2.0 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
        vals.append(float(np.mean(smap)))
    return float(np.mean(vals))


def metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    r = ref.astype(np.float64).ravel()
    t = test.astype(np.float64).ravel()
    assert r.shape == t.shape, f"shape mismatch: ref={r.shape} test={t.shape}"
    diff = t - r
    max_abs = float(np.max(np.abs(diff)))
    r_norm = float(np.linalg.norm(r))
    rel_l2 = float(np.linalg.norm(diff) / (r_norm + 1e-30))
    t_norm = float(np.linalg.norm(t))
    cos = float(np.dot(r, t) / ((r_norm * t_norm) + 1e-30))
    mae = float(np.mean(np.abs(diff)))
    return {
        "n": int(r.size),
        "nans_ref": int(np.isnan(r).sum()),
        "nans_test": int(np.isnan(t).sum()),
        "max_abs": max_abs,
        "mae": mae,
        "rel_l2": rel_l2,
        "cos": cos,
        "ref_rms": float(np.sqrt(np.mean(r * r))),
        "test_rms": float(np.sqrt(np.mean(t * t))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Diffusers fixture directory")
    ap.add_argument("--faf", required=True, help="Native faf dump directory")
    ap.add_argument("--res", type=int, default=1024, help="Square image width/height for SSIM reshape")
    ap.add_argument("--dit-ref-sha256", default="", help="Optional provenance SHA-256 for reference DiT weights")
    ap.add_argument("--dit-ref-source", default="", help="e.g. official_bf16 or dequant_q8_0_gguf")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    rdir, fdir = Path(args.ref), Path(args.faf)
    checks = [
        ("cond_bf16", "cond_bf16.bin", "bf16"),
        ("sigmas_f32", "sigmas_f32.bin", "f32"),
        ("block0_out_bf16", "block0_out_bf16.bin", "bf16"),
        ("step0_vel_f32", "step0_vel_f32.bin", "f32"),
        ("step0_lat_f32", "step0_lat_f32.bin", "f32"),
        ("final_lat_f32", "final_lat_f32.bin", "f32"),
        ("vae_in_f32", "vae_in_f32.bin", "f32"),
        ("rgba_u8", "rgba_u8.bin", "u8"),
    ]
    report: dict = {"provenance": {}}
    if args.dit_ref_source:
        report["provenance"]["dit_ref_source"] = args.dit_ref_source
    if args.dit_ref_sha256:
        report["provenance"]["dit_ref_sha256"] = args.dit_ref_sha256
    sig_p = rdir / "sigmas_f32.bin"
    if sig_p.exists():
        report["provenance"]["sigmas_f32"] = [round(float(x), 8) for x in np.fromfile(str(sig_p), dtype=np.float32)]
        report["provenance"]["sigmas_sha256"] = sha256_file(sig_p)
    noise_p = rdir / "noise_f32.bin"
    if noise_p.exists():
        report["provenance"]["noise_f32_sha256"] = sha256_file(noise_p)
    meta_p = rdir / "meta.json"
    if meta_p.exists():
        report["provenance"]["ref_meta"] = json.loads(meta_p.read_text())

    print(f"{'stage':<18} {'n':>10} {'max_abs':>12} {'rel_l2':>12} {'cos':>12} {'ref_rms':>10} {'test_rms':>10}")
    print("-" * 92)
    for name, fn, kind in checks:
        rp, fp = rdir / fn, fdir / fn
        if not rp.exists() or not fp.exists():
            continue
        if kind == "bf16":
            r, t = load_bf16(rp), load_bf16(fp)
        elif kind == "f32":
            r, t = np.fromfile(str(rp), dtype=np.float32), np.fromfile(str(fp), dtype=np.float32)
        else:
            r, t = np.fromfile(str(rp), dtype=np.uint8).astype(np.float32), np.fromfile(str(fp), dtype=np.uint8).astype(np.float32)
        m = metrics(r, t)
        if kind == "u8":
            r4, t4 = r.reshape(-1, 4), t.reshape(-1, 4)
            rgb_m = metrics(r4[:, :3], t4[:, :3])
            a_m = metrics(r4[:, 3], t4[:, 3])
            rgb_m["psnr_db"] = round(psnr_u8(r4[:, :3], t4[:, :3]), 4)
            side = args.res
            if r4.shape[0] == side * side:
                rgb_m["ssim"] = round(ssim_rgb_u8(r4[:, :3].reshape(side, side, 3), t4[:, :3].reshape(side, side, 3)), 6)
            m["rgb"] = rgb_m
            m["alpha"] = a_m
            m["per_channel_mean_ref"] = [round(float(r4[:, c].mean()), 2) for c in range(4)]
            m["per_channel_mean_test"] = [round(float(t4[:, c].mean()), 2) for c in range(4)]
            m["per_channel_corr"] = [
                round(float(np.corrcoef(r4[:, c], t4[:, c])[0, 1]) if r4[:, c].std() > 0 and t4[:, c].std() > 0 else 1.0, 5)
                for c in range(4)
            ]
            r_tr = r4[:, 3] < 128
            t_tr = t4[:, 3] < 128
            union = int((r_tr | t_tr).sum())
            inter = int((r_tr & t_tr).sum())
            m["alpha_transp_pct_ref"] = round(float(r_tr.mean() * 100.0), 3)
            m["alpha_transp_pct_test"] = round(float(t_tr.mean() * 100.0), 3)
            m["alpha_mask_iou"] = round(float(inter / union), 5) if union > 0 else 1.0
            opq = r4[:, 3] >= 128
            if opq.any():
                m["rgb_opaque_mae"] = round(float(np.mean(np.abs(t4[opq, :3] - r4[opq, :3]))), 4)
        report[name] = m
        print(f"{name:<18} {m['n']:>10} {m['max_abs']:>12.6g} {m['rel_l2']:>12.6g} {m['cos']:>12.8f} {m['ref_rms']:>10.4f} {m['test_rms']:>10.4f}")
        if kind == "u8":
            ssim_str = f" ssim={m['rgb']['ssim']:.5f}" if "ssim" in m["rgb"] else ""
            print(f"  RGB   mae={m['rgb']['mae']:.4f} max={m['rgb']['max_abs']:.0f} rel_l2={m['rgb']['rel_l2']:.6g} cos={m['rgb']['cos']:.8f} psnr={m['rgb']['psnr_db']:.2f}dB{ssim_str} corr={m['per_channel_corr'][:3]}")
            print(f"  Alpha mae={m['alpha']['mae']:.4f} max={m['alpha']['max_abs']:.0f} rel_l2={m['alpha']['rel_l2']:.6g} cos={m['alpha']['cos']:.8f} corr={m['per_channel_corr'][3]} transp={m['alpha_transp_pct_ref']}%/{m['alpha_transp_pct_test']}% IoU={m['alpha_mask_iou']}")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
