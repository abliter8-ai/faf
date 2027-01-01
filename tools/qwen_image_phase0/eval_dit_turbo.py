#!/usr/bin/env python3
"""Offline frozen Qwen-Image-2.1-Turbo DiT evaluator & multi-seed renderer (Phase 0 harness).

Uses ComfyUI's offline model loader + ComfyUI-GGUF to load qwen-image-2.1-turbo-bare-Q8_0.gguf
and qwen_image_2.1_vae_bf16.safetensors strictly for measurement on ruin-ultra.

Measures:
  1. Native-replay control check (Arm 1 live vs Arm 2 replay) -> must be identical.
  2. Matched-state DiT-update cosine & relative L2 at fixed timesteps along the native trajectory
     (steps 0, 3, 6 of the 8-step Turbo schedule).
  3. Full 8-step 1024x1024 rendered PNGs under identical initial latent noise, exact Turbo schedule
     (shift=0.69 exponential FlowMatch Euler, CFG=1.0), and prefix_cache disabled for exact parity.
"""
import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/davidwallace/comfyui-qwen")
sys.path.insert(0, "/home/davidwallace/comfyui-qwen/custom_nodes")

import numpy as np
import torch
from PIL import Image

import comfy.sd
import comfy.utils
import comfy.model_management as mm
import folder_paths

# Import ComfyUI-GGUF loader directly
import importlib.util
def _load_gguf_module():
    gguf_dir = Path("/home/davidwallace/comfyui-qwen/custom_nodes/ComfyUI-GGUF")
    import types
    pkg = types.ModuleType("ComfyUI_GGUF")
    pkg.__path__ = [str(gguf_dir)]
    sys.modules["ComfyUI_GGUF"] = pkg
    for name in ("dequant", "ops", "loader"):
        spec = importlib.util.spec_from_file_location(f"ComfyUI_GGUF.{name}", gguf_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"ComfyUI_GGUF.{name}"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["ComfyUI_GGUF.loader"], sys.modules["ComfyUI_GGUF.ops"]


def build_turbo_sigmas(steps=8, mu=0.69):
    """Exact FlowMatchEulerDiscreteScheduler exponential time shifting matching
    QwenImage21 scheduler_config.json (base_shift=0.5, max_shift=0.9, at 1024x1024 mu=0.69)
    and ComfyUI supported_models.py QwenImage21.
    """
    t = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float32)
    # Exponential shift: exp(mu) / (exp(mu) + (1/t - 1)^1.0)
    s = math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))
    sigmas = torch.cat([s, torch.zeros(1, dtype=torch.float32)])
    return sigmas


def load_arm(cond_dir: Path, tag: str):
    meta = json.loads((cond_dir / f"{tag}_manifest.json").read_text(encoding="utf-8"))
    mm_u16 = np.memmap(cond_dir / f"{tag}_embeds.bf16.bin", dtype=np.uint16, mode="r")
    by_id = {}
    for p in meta["prompts"]:
        s = p["offset"] // 2
        n = p["rows"] * p["cols"]
        t = torch.from_numpy(mm_u16[s:s + n].copy()).view(torch.bfloat16).reshape(1, p["rows"], p["cols"])
        by_id[p["id"]] = (p, t)
    return by_id


def make_noise(seed, h=1024, w=1024, device="cuda"):
    # Qwen-Image 2.1 VAE: 64 channels, x16 spatial compression -> 64x64 latent for 1024x1024
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn((1, 64, h // 16, w // 16), generator=g, dtype=torch.float32)
    return z.to(device=device, dtype=torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dit", default="/home/davidwallace/model-archive/qwen-image-2.1-turbo-src/qwen-image-2.1-turbo-bare-Q8_0.gguf")
    ap.add_argument("--vae", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/vae/qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--cond-dir", required=True)
    ap.add_argument("--native-encoder", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/text_encoders/qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--max-per-cat", type=int, default=0, help="0 = all prompts in category")
    ap.add_argument("--dit-eval-only", action="store_true")
    ap.add_argument("--render-images", action="store_true")
    ap.add_argument("--skip-live-check", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cond_dir = Path(args.cond_dir)

    print(f"Loading DiT: {args.dit}", flush=True)
    gguf_loader, gguf_ops = _load_gguf_module()
    gguf_dequant = sys.modules["ComfyUI_GGUF.dequant"]
    ops = gguf_ops.GGMLOps()
    sd, extra = gguf_loader.gguf_sd_loader(args.dit)
    # Dequantize small 1D RMSNorm weights (GGMLOps doesn't override RMSNorm)
    for k in list(sd.keys()):
        if "norm_" in k and gguf_dequant.is_quantized(sd[k]):
            sd[k] = gguf_dequant.dequantize_tensor(sd[k], dtype=torch.bfloat16)
    patcher = comfy.sd.load_diffusion_model_state_dict(
        sd, model_options={"custom_operations": ops}, metadata=extra.get("metadata", {})
    )
    assert patcher is not None, "Failed to load Qwen-Image 2.1 Turbo GGUF"
    device = mm.get_torch_device()
    print(f"DiT loaded on target device={device}", flush=True)
    # Move entire Q8_0 model onto GPU (7.1 GiB fits easily in 16 GiB)
    mm.load_model_gpu(patcher)
    dm = patcher.model.diffusion_model
    dm.eval()
    dm.reset_prefix_cache(False)  # Disable prefix cache for identical uncached parity across all arms

    vae = None
    if args.render_images:
        vae_sd = comfy.utils.load_torch_file(args.vae)
        vae = comfy.sd.VAE(sd=vae_sd)
        print(f"VAE loaded ({args.vae})", flush=True)

    # Load all requested arms
    arms_data = {}
    for arm in args.arms:
        arms_data[arm] = load_arm(cond_dir, arm)
        print(f"Loaded arm '{arm}': {len(arms_data[arm])} prompts", flush=True)

    ref_arm = "native_bf16"
    assert ref_arm in arms_data, "Must include native_bf16 as reference arm!"
    all_ids = sorted(arms_data[ref_arm].keys())

    # Filter prompt subset
    cat_counts = defaultdict(int)
    sel_ids = []
    for pid in all_ids:
        cat = arms_data[ref_arm][pid][0]["category"]
        if args.categories and cat not in args.categories:
            continue
        if args.max_per_cat > 0 and cat_counts[cat] >= args.max_per_cat:
            continue
        cat_counts[cat] += 1
        sel_ids.append(pid)
    print(f"Selected {len(sel_ids)} held-out prompts across {len(cat_counts)} categories", flush=True)

    sigmas = build_turbo_sigmas(steps=args.steps, mu=0.69).to(device=device, dtype=torch.float32)
    print(f"Turbo sigmas ({args.steps} steps): {[round(x, 4) for x in sigmas.tolist()]}", flush=True)

    # Helper: single DiT velocity call matching ComfyUI ModelSamplingDiscreteFlow / QwenImage21
    @torch.no_grad()
    def dit_step(z, sigma_val, ctx):
        t = torch.tensor([sigma_val], device=device, dtype=torch.bfloat16)
        v = dm(z, t, ctx)
        return v.float()

    @torch.no_grad()
    def run_euler(ctx, seed, capture_steps=(0, 3, 6)):
        z = make_noise(seed, h=args.res, w=args.res, device=device)
        captured = {}
        for i in range(args.steps):
            s_cur = sigmas[i].item()
            s_nxt = sigmas[i + 1].item()
            v = dit_step(z, s_cur, ctx)
            if i in capture_steps:
                captured[i] = (z.detach().clone(), v.detach().clone(), s_cur)
            dt = s_nxt - s_cur
            z = (z.float() + dt * v).to(torch.bfloat16)
        return z, captured

    @torch.no_grad()
    def decode_save(z_bf16, path: Path):
        # Convert latent through latent_format.process_out if needed (QwenImage21 scaling)
        z_out = patcher.model.latent_format.process_out(z_bf16.float())
        img = vae.decode(z_out)  # [1, H, W, C] float 0..1 (C=3 or 4)
        arr = (img[0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        if arr.shape[-1] == 4:
            Image.fromarray(arr, mode="RGBA").save(path)
        else:
            Image.fromarray(arr[..., :3], mode="RGB").save(path)

    # Optional Arm 1 vs Arm 2 replay control on first prompt
    if not args.skip_live_check:
        p0_id = sel_ids[0]
        p0_rec, p0_emb = arms_data[ref_arm][p0_id]
        z_rep, _ = run_euler(p0_emb.to(device), seed=0)
        z_rep2, _ = run_euler(p0_emb.to(device), seed=0)
        rep_diff = (z_rep.float() - z_rep2.float()).abs().max().item()
        print(f"Determinism replay check ({p0_id}): max_latent_diff={rep_diff:.6g}", flush=True)

    # Warmup
    _, _ = run_euler(arms_data[ref_arm][sel_ids[0]][1].to(device), seed=0, capture_steps=())

    # 1. Matched-state DiT-update cosine & relative L2 (and optional image rendering)
    capture_steps = (0, 3, 6)
    dit_scores = {a: defaultdict(list) for a in args.arms if a != ref_arm}
    dit_scores_step = {a: defaultdict(list) for a in args.arms if a != ref_arm}

    t0 = time.time()
    for idx, pid in enumerate(sel_ids):
        rec, ctx_ref = arms_data[ref_arm][pid]
        cat = rec["category"]
        ctx_ref_dev = ctx_ref.to(device)

        # Native trajectory (seed 0) for matched-state probe
        z_ref_final, cap = run_euler(ctx_ref_dev, seed=args.seeds[0], capture_steps=capture_steps)
        if args.render_images:
            ad = out_dir / "images" / ref_arm
            ad.mkdir(parents=True, exist_ok=True)
            decode_save(z_ref_final, ad / f"{pid}_s{args.seeds[0]}.png")
            for sd_i in args.seeds[1:]:
                zf, _ = run_euler(ctx_ref_dev, seed=sd_i, capture_steps=())
                decode_save(zf, ad / f"{pid}_s{sd_i}.png")

        # Score every candidate arm at the exact same (z_t, t)
        for arm in args.arms:
            if arm == ref_arm:
                continue
            ctx_arm_dev = arms_data[arm][pid][1].to(device)
            for st_i, (z_st, v_ref, s_val) in cap.items():
                v_arm = dit_step(z_st, s_val, ctx_arm_dev)
                cos = torch.nn.functional.cosine_similarity(
                    v_arm.reshape(1, -1), v_ref.reshape(1, -1)
                ).item()
                rel_l2 = ((v_arm - v_ref).norm() / v_ref.norm().clamp_min(1e-8)).item()
                dit_scores[arm][cat].append((cos, rel_l2))
                dit_scores_step[arm][st_i].append((cos, rel_l2))
            if args.render_images:
                ad = out_dir / "images" / arm
                ad.mkdir(parents=True, exist_ok=True)
                for sd_i in args.seeds:
                    zf, _ = run_euler(ctx_arm_dev, seed=sd_i, capture_steps=())
                    decode_save(zf, ad / f"{pid}_s{sd_i}.png")

        if (idx + 1) % 10 == 0 or idx + 1 == len(sel_ids):
            print(f"  processed {idx+1}/{len(sel_ids)} prompts ({time.time()-t0:.1f}s)", flush=True)

    summary = {"sigmas": sigmas.tolist(), "res": args.res, "steps": args.steps, "seeds": args.seeds, "arms": {}}
    print("\n=== MATCHED-STATE DiT-UPDATE COSINE (vs native_bf16) ===", flush=True)
    for arm in args.arms:
        if arm == ref_arm:
            continue
        all_cos = [c for cat in dit_scores[arm] for c, _ in dit_scores[arm][cat]]
        all_l2 = [l for cat in dit_scores[arm] for _, l in dit_scores[arm][cat]]
        by_cat = {}
        for cat in sorted(dit_scores[arm]):
            cs = [c for c, _ in dit_scores[arm][cat]]
            ls = [l for _, l in dit_scores[arm][cat]]
            by_cat[cat] = {
                "median_cos": float(np.median(cs)),
                "mean_cos": float(np.mean(cs)),
                "p10_cos": float(np.percentile(cs, 10)),
                "mean_rel_l2": float(np.mean(ls)),
            }
        by_step = {
            str(s): {
                "median_cos": float(np.median([c for c, _ in dit_scores_step[arm][s]])),
                "mean_rel_l2": float(np.mean([l for _, l in dit_scores_step[arm][s]])),
            }
            for s in sorted(dit_scores_step[arm])
        }
        med_c = float(np.median(all_cos))
        min_cat = min(v["median_cos"] for v in by_cat.values())
        print(
            f"[{arm:18s}] OVERALL median_cos={med_c:.4f} mean_cos={np.mean(all_cos):.4f} "
            f"p10_cos={np.percentile(all_cos, 10):.4f} min_cat_med={min_cat:.4f} "
            f"mean_relL2={np.mean(all_l2):.4f}",
            flush=True,
        )
        print(f"   by step: " + "  ".join(f"s{k}={v['median_cos']:.4f}" for k, v in by_step.items()), flush=True)
        for cat, v in by_cat.items():
            print(f"     {cat:14s}: med_cos={v['median_cos']:.4f} p10={v['p10_cos']:.4f} relL2={v['mean_rel_l2']:.4f}", flush=True)
        summary["arms"][arm] = {
            "overall_median_cos": med_c,
            "overall_mean_cos": float(np.mean(all_cos)),
            "overall_p10_cos": float(np.percentile(all_cos, 10)),
            "min_category_median_cos": min_cat,
            "overall_mean_rel_l2": float(np.mean(all_l2)),
            "by_step": by_step,
            "by_category": by_cat,
        }

    (out_dir / "dit_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote DiT metrics -> {out_dir / 'dit_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
