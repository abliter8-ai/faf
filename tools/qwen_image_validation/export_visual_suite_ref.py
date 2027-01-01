#!/usr/bin/env python3
"""Batch offline Diffusers reference exporter for the 7-category visual regression suite.

Loads Qwen3-VL-8B once (pre-final-RMSNorm hook), QwenImage21Transformer2DModel once,
and AutoencoderKLQwenImage21 once, preserving fixed inputs (cond, mask, noise, sigmas)
and reference outputs (block0, step0_vel, step0_lat, final_lat, vae_in, rgba, ref.png)
for every prompt in visual_prompts.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLForConditionalGeneration

from diffusers import QwenImage21Transformer2DModel

from export_diffusers_ref import (
    T2I_TEMPLATE,
    TURBO_SAMPLE_SIGMAS,
    load_vae_decoder,
    save_bf16,
    save_f32,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--cfg-root", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/config")
    ap.add_argument("--te-path", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/text_encoders/qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--dit-path", default="/home/davidwallace/faf-qwen-image-phase0/packs/turbo_dit_bf16.safetensors")
    ap.add_argument("--dit-source", default="dequant_q8_0_gguf", help="official_bf16 or dequant_q8_0_gguf")
    ap.add_argument("--dit-revision", default="", help="Optional HF commit SHA for official checkpoints")
    ap.add_argument("--vae-path", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/vae/qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--reuse-cond-root", default="", help="Optional existing ref dir to reuse identical cond_bf16.bin & noise_f32.bin")
    ap.add_argument("--device-te", default="cpu")
    ap.add_argument("--device-dit", default="cuda:0")
    args = ap.parse_args()

    def sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    items = json.loads(Path(args.prompts).read_text())
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg_root = Path(args.cfg_root)
    lh, lw = args.res // 16, args.res // 16
    sigmas = np.array(TURBO_SAMPLE_SIGMAS + [0.0], dtype=np.float32)
    sigmas_sha256 = hashlib.sha256(sigmas.tobytes()).hexdigest()

    dit_p = Path(args.dit_path)
    dit_files = sorted(dit_p.glob("*.safetensors")) if dit_p.is_dir() else [dit_p]
    dit_sha256 = {str(f.name): sha256_file(f) for f in dit_files}
    te_sha256 = sha256_file(Path(args.te_path)) if not args.reuse_cond_root else "reused_from_" + Path(args.reuse_cond_root).name
    vae_sha256 = sha256_file(Path(args.vae_path))
    prov = {
        "dit_source": args.dit_source,
        "dit_path": str(dit_p),
        "dit_revision": args.dit_revision,
        "dit_files_sha256": dit_sha256,
        "te_path": args.te_path,
        "te_sha256": te_sha256,
        "vae_path": args.vae_path,
        "vae_sha256": vae_sha256,
        "sigmas_f32": [round(float(x), 8) for x in sigmas],
        "sigmas_sha256": sigmas_sha256,
    }
    print(f"[PROV] dit_source={args.dit_source} files={list(dit_sha256.keys())}", flush=True)

    # 1. Encode all prompts with Qwen3-VL-8B loaded ONCE (or reuse identical cond_bf16.bin)
    conds = {}
    if args.reuse_cond_root:
        rr = Path(args.reuse_cond_root)
        for item in items:
            pid = item["id"]
            d = out_root / pid
            d.mkdir(parents=True, exist_ok=True)
            cb = (rr / pid / "cond_bf16.bin").read_bytes()
            (d / "cond_bf16.bin").write_bytes(cb)
            (d / "cond_mask_u8.bin").write_bytes((rr / pid / "cond_mask_u8.bin").read_bytes())
            sigmas.tofile(str(d / "sigmas_f32.bin"))
            h = torch.frombuffer(bytearray(cb), dtype=torch.bfloat16).reshape(-1, 4096).clone()
            conds[pid] = h
            print(f"[TE reuse] {pid}: kept={h.shape[0]}", flush=True)
    else:
        tok = AutoTokenizer.from_pretrained(str(cfg_root / "processor"), local_files_only=True)
        sys_msg = [{"role": "system", "content": "Comprehend and analyze the provided prompt."}]
        sys_toks = tok.apply_chat_template(sys_msg, tokenize=True, return_dict=False)
        drop_idx = len(sys_toks[0]) if isinstance(sys_toks[0], list) else len(sys_toks)

        cfg = Qwen3VLConfig.from_pretrained(str(cfg_root / "text_encoder/config.json"), local_files_only=True)
        te = Qwen3VLForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
        sd = {}
        with safe_open(str(args.te_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k).to(dtype=torch.bfloat16)
                if k.startswith("model.layers."):
                    sd["model.language_model.layers." + k[len("model.layers."):]] = t
                elif k == "model.embed_tokens.weight":
                    sd["model.language_model.embed_tokens.weight"] = t
                elif k == "model.norm.weight":
                    sd["model.language_model.norm.weight"] = t
                elif k.startswith("visual."):
                    sd["model.visual." + k[len("visual."):]] = t
                else:
                    sd[k] = t
        res = te.load_state_dict(sd, strict=False)
        missing_txt = [k for k in res.missing_keys if "language_model" in k or k.startswith("model.layers")]
        assert not missing_txt, f"Missing Qwen3-VL text keys: {missing_txt[:10]}"
        te.eval().to(args.device_te)
        text_model = getattr(te.model, "language_model", te.model)

        for item in items:
            d = out_root / item["id"]
            d.mkdir(parents=True, exist_ok=True)
            rendered = T2I_TEMPLATE.format(item["prompt"])
            inp = tok([rendered], padding=True, padding_side="left", return_tensors="pt").to(args.device_te)
            handle = text_model.norm.register_forward_hook(lambda m, a, o: a[0])
            try:
                with torch.no_grad():
                    out = te(input_ids=inp.input_ids, attention_mask=inp.attention_mask, output_hidden_states=True)
            finally:
                handle.remove()
            mask = inp.attention_mask[0].bool()
            h = out.hidden_states[-1][0][mask][drop_idx:].contiguous().cpu()
            save_bf16(d / "cond_bf16.bin", h)
            torch.ones(h.shape[0], dtype=torch.uint8).numpy().tofile(str(d / "cond_mask_u8.bin"))
            sigmas.tofile(str(d / "sigmas_f32.bin"))
            conds[item["id"]] = h
            print(f"[TE] {item['id']} ({item['category']}): kept={h.shape[0]} rms={h.float().pow(2).mean().sqrt().item():.4f}", flush=True)
        del te, sd
        torch.cuda.empty_cache()

    # 2. Run DiT ONCE for all prompts (supports sharded official HF directory OR single safetensors)
    if dit_p.is_dir():
        tr = QwenImage21Transformer2DModel.from_pretrained(str(dit_p), torch_dtype=torch.bfloat16, local_files_only=True)
        tr_sd = None
    else:
        tr_cfg = {k: v for k, v in json.loads((cfg_root / "transformer/config.json").read_text()).items() if not k.startswith("_")}
        tr = QwenImage21Transformer2DModel(**tr_cfg).to(dtype=torch.bfloat16)
        tr_sd = {}
        with safe_open(str(dit_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                tr_sd[k] = f.get_tensor(k).to(dtype=torch.bfloat16)
        tr.load_state_dict(tr_sd, strict=True)
    tr.eval().to(args.device_dit)

    finals = {}
    noise_shas = {}
    img_shapes = [[(1, lh, lw)]]
    for item in items:
        pid = item["id"]
        d = out_root / pid
        g = torch.Generator("cpu").manual_seed(int(item["seed"]))
        z0 = torch.randn((1, 64, lh, lw), generator=g, dtype=torch.float32)
        save_f32(d / "noise_f32.bin", z0[0])
        noise_shas[pid] = sha256_file(d / "noise_f32.bin")

        z = z0.to(args.device_dit, dtype=torch.float32)
        pe = conds[pid].unsqueeze(0).to(args.device_dit, dtype=torch.bfloat16)
        img_mask = torch.cat(
            [
                torch.zeros((1, pe.shape[1]), dtype=torch.bool, device=args.device_dit),
                torch.ones((1, (lh * lw) // 4), dtype=torch.bool, device=args.device_dit),
            ],
            dim=1,
        )
        for s in range(8):
            sigma = float(sigmas[s])
            t_in = torch.tensor([sigma], device=args.device_dit, dtype=torch.bfloat16)
            z_tok = z.permute(0, 2, 3, 1).reshape(1, lh * lw, 64).to(torch.bfloat16)
            with torch.no_grad():
                pred_tok = tr(
                    hidden_states=z_tok,
                    encoder_hidden_states=pe,
                    encoder_hidden_states_mask=None,
                    timestep=t_in,
                    img_shapes=img_shapes,
                    img_mask=img_mask,
                    return_dict=False,
                )[0][:, -(lh * lw):]
            pred = pred_tok.reshape(1, lh, lw, 64).permute(0, 3, 1, 2).to(torch.float32)
            z = z + float(sigmas[s + 1] - sigmas[s]) * pred
            if s == 0:
                save_f32(d / "step0_vel_f32.bin", pred[0])
                save_f32(d / "step0_lat_f32.bin", z[0])
        save_f32(d / "final_lat_f32.bin", z[0])
        finals[pid] = z.detach().cpu()
        print(f"[DiT] {pid}: final std={z.std().item():.4f}", flush=True)
    del tr, tr_sd
    torch.cuda.empty_cache()

    # 3. Decode all latents with VAE loaded ONCE
    vae = load_vae_decoder(cfg_root / "vae/config.json", Path(args.vae_path), args.device_dit)
    lat_mean = torch.tensor(vae.config.latents_mean, device=args.device_dit, dtype=torch.float32).view(1, 64, 1, 1)
    lat_std = torch.tensor(vae.config.latents_std, device=args.device_dit, dtype=torch.float32).view(1, 64, 1, 1)
    summary = []
    for item in items:
        pid = item["id"]
        d = out_root / pid
        z_denorm = finals[pid].to(args.device_dit, dtype=torch.float32) * lat_std + lat_mean
        save_f32(d / "vae_in_f32.bin", z_denorm[0])
        with torch.no_grad():
            dec = vae.decode(z_denorm.to(torch.bfloat16).unsqueeze(2), return_dict=False)[0][:, :, 0]
        dec_f = dec[0].float().permute(1, 2, 0).clamp(-1.0, 1.0)
        rgba = ((dec_f * 0.5 + 0.5) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        rgba.tofile(str(d / "rgba_u8.bin"))
        Image.fromarray(rgba, mode="RGBA").save(str(d / "ref.png"))
        rec = {
            "id": pid,
            "category": item["category"],
            "seed": item["seed"],
            "cond_rows": int(conds[pid].shape[0]),
            "noise_f32_sha256": noise_shas[pid],
            "cond_bf16_sha256": sha256_file(d / "cond_bf16.bin"),
            "rgba_mean": [round(float(rgba[..., c].mean()), 2) for c in range(4)],
            "rgba_alpha_min_max": [int(rgba[..., 3].min()), int(rgba[..., 3].max())],
            "pct_transparent_lt128": round(float((rgba[..., 3] < 128).mean() * 100.0), 2),
        }
        (d / "meta.json").write_text(json.dumps({**item, **rec, "provenance": prov}, indent=2))
        summary.append(rec)
        print(f"[VAE] {pid}: RGBA mean={rec['rgba_mean']} alpha=[{rec['rgba_alpha_min_max'][0]}, {rec['rgba_alpha_min_max'][1]}] transp={rec['pct_transparent_lt128']}%", flush=True)
    (out_root / "suite_summary.json").write_text(json.dumps({"provenance": prov, "cases": summary}, indent=2))
    print(f"ALL {len(items)} VISUAL REGRESSION FIXTURES EXPORTED -> {out_root}")


if __name__ == "__main__":
    main()
