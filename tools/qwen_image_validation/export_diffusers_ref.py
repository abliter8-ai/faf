#!/usr/bin/env python3
"""Offline reference fixture exporter using official Hugging Face diffusers (0.44+).

Strictly outside the faf production runtime. Uses local pure-BF16 safetensors weights
on ruin-ultra to generate reproducible stage-by-stage mathematical validation fixtures:
  1. Text conditioning embeddings (pre-final-RMSNorm) + attention mask
  2. Initial noise tensor + sigma schedule (official Turbo sample_sigmas)
  3. First transformer block output (transformer_blocks.0, step 0)
  4. First complete denoising step (velocity + post-Euler latent)
  5. Final denoised latent (8 steps)
  6. VAE input after denormalisation (z * latents_std + latents_mean)
  7. Decoded RGBA pixels (raw u8 + PNG)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoTokenizer

from diffusers import AutoencoderKLQwenImage21, QwenImage21Pipeline, QwenImage21Transformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

# Official Qwen/Qwen-Image-2.1-Turbo model_index.json sample_sigmas (verified 2027-01-01)
TURBO_SAMPLE_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]

T2I_TEMPLATE = (
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)


def map_vae_key_to_diffusers(k: str) -> str | None:
    if k.startswith("conv2."):
        return "post_quant_conv." + k[len("conv2."):]
    if not k.startswith("decoder."):
        return None
    if k.startswith("decoder.conv1."):
        return "decoder.conv_in." + k[len("decoder.conv1."):]
    if k.startswith("decoder.head.0."):
        return "decoder.norm_out." + k[len("decoder.head.0."):]
    if k.startswith("decoder.head.2."):
        return "decoder.conv_out." + k[len("decoder.head.2."):]
    m = re.match(r"^decoder\.middle\.([02])\.(.*)$", k)
    if m:
        idx = 0 if m.group(1) == "0" else 1
        rest = m.group(2)
        rest = (
            rest.replace("residual.0.", "norm1.")
            .replace("residual.2.", "conv1.")
            .replace("residual.3.", "norm2.")
            .replace("residual.6.", "conv2.")
            .replace("shortcut.", "conv_shortcut.")
        )
        return f"decoder.mid_block.resnets.{idx}.{rest}"
    if k.startswith("decoder.middle.1."):
        return "decoder.mid_block.attentions.0." + k[len("decoder.middle.1."):]
    m = re.match(r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.(.*)$", k)
    if m:
        stage, sub, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        if sub in (0, 1, 2):
            rest = (
                rest.replace("residual.0.", "norm1.")
                .replace("residual.2.", "conv1.")
                .replace("residual.3.", "norm2.")
                .replace("residual.6.", "conv2.")
                .replace("shortcut.", "conv_shortcut.")
            )
            return f"decoder.up_blocks.{stage}.resnets.{sub}.{rest}"
        if sub == 3:
            return f"decoder.up_blocks.{stage}.upsampler.{rest}"
    return None


def load_vae_decoder(cfg_path: Path, st_path: Path, device: str) -> AutoencoderKLQwenImage21:
    cfg = {k: v for k, v in json.loads(cfg_path.read_text()).items() if not k.startswith("_")}
    vae = AutoencoderKLQwenImage21(**cfg).to(dtype=torch.bfloat16)
    target_sd = vae.state_dict()
    mapped = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            mk = map_vae_key_to_diffusers(k)
            if mk is None:
                continue
            t = f.get_tensor(k).to(dtype=torch.bfloat16)
            if mk in target_sd and t.ndim == 5 and target_sd[mk].ndim == 4 and t.shape[2] == 1:
                t = t.squeeze(2)
            mapped[mk] = t
    missing = [k for k in target_sd.keys() if (k.startswith("decoder.") or k.startswith("post_quant_conv.")) and k not in mapped]
    unexpected = [k for k in mapped.keys() if k not in target_sd]
    assert not missing, f"Missing VAE decoder keys: {missing[:10]}"
    assert not unexpected, f"Unexpected VAE decoder keys: {unexpected[:10]}"
    vae.load_state_dict(mapped, strict=False)
    vae.eval().to(device)
    print(f"Loaded Diffusers AutoencoderKLQwenImage21 decoder: {len(mapped)} tensors exact match")
    return vae


def save_bf16(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy()
    arr.tofile(str(path))


def save_f32(path: Path, t: torch.Tensor) -> None:
    arr = t.detach().to(torch.float32).contiguous().cpu().numpy()
    arr.tofile(str(path))


def encode_pre_norm(prompt: str, te_path: Path, proc_dir: Path, cfg_dir: Path, device: str):
    tok = AutoTokenizer.from_pretrained(str(proc_dir), local_files_only=True)
    te_cfg_path = cfg_dir / "config.json"
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig.from_pretrained(str(te_cfg_path), local_files_only=True)
    model = Qwen3VLForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
    sd = {}
    with safe_open(str(te_path), framework="pt", device="cpu") as f:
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
    res = model.load_state_dict(sd, strict=False)
    missing_txt = [k for k in res.missing_keys if "language_model" in k or k.startswith("model.layers")]
    print(f"Loaded Qwen3-VL-8B: missing_txt={len(missing_txt)}, unexpected={len(res.unexpected_keys)}")
    assert not missing_txt, f"Missing Qwen3-VL text keys: {missing_txt[:10]}"
    model.eval().to(device)

    sys_msg = [{"role": "system", "content": "Comprehend and analyze the provided prompt."}]
    sys_toks = tok.apply_chat_template(sys_msg, tokenize=True, return_dict=False)
    drop_idx = len(sys_toks[0]) if isinstance(sys_toks[0], list) else len(sys_toks)

    rendered = T2I_TEMPLATE.format(prompt)
    inputs = tok([rendered], padding=True, padding_side="left", return_tensors="pt").to(device)

    text_model = getattr(model.model, "language_model", model.model)
    # Neutralize final RMSNorm per official Diffusers QwenImage21Pipeline._get_qwen_prompt_embeds
    handle = text_model.norm.register_forward_hook(lambda module, args, output: args[0])
    try:
        with torch.no_grad():
            out = model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_hidden_states=True,
            )
    finally:
        handle.remove()

    hidden = out.hidden_states[-1][0]  # [T, 4096]
    mask = inputs.attention_mask[0].bool()
    valid_h = hidden[mask][drop_idx:].contiguous()
    valid_ids = inputs.input_ids[0][mask].tolist()
    kept_mask = torch.ones(valid_h.shape[0], dtype=torch.uint8)
    print(f"  encoded T={mask.sum().item()}, drop_idx={drop_idx}, kept={valid_h.shape[0]}, rms={valid_h.float().pow(2).mean().sqrt().item():.4f}")
    del model
    torch.cuda.empty_cache()
    return valid_h, kept_mask, valid_ids, drop_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--cfg-root", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/config")
    ap.add_argument("--te-path", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/text_encoders/qwen3vl_8b_bf16.safetensors")
    ap.add_argument("--dit-path", default="/home/davidwallace/faf-qwen-image-phase0/packs/turbo_dit_bf16.safetensors")
    ap.add_argument("--vae-path", default="/home/davidwallace/models/Qwen-Image-2.1-Uncensored-GGUF/vae/qwen_image_2.1_vae_bf16.safetensors")
    ap.add_argument("--device-te", default="cuda:0")
    ap.add_argument("--device-dit", default="cuda:0")
    ap.add_argument("--noise-bin", default="", help="Optional existing FP32 noise [64, lh, lw] to reuse")
    ap.add_argument("--sigmas-mode", choices=["turbo", "base_shifted"], default="turbo")
    ap.add_argument("--reuse-cond", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_root = Path(args.cfg_root)
    lh, lw = args.res // 16, args.res // 16

    # 1. Text conditioning (pre-final-RMSNorm)
    if args.reuse_cond and (out_dir / "cond_bf16.bin").exists():
        u16 = np.fromfile(str(out_dir / "cond_bf16.bin"), dtype=np.uint16)
        cond_h = torch.from_numpy(u16.copy()).view(torch.bfloat16).reshape(-1, 4096)
        cond_mask = torch.from_numpy(np.fromfile(str(out_dir / "cond_mask_u8.bin"), dtype=np.uint8).copy())
        full_ids, drop_idx = [], 14
        print(f"Reused cond_bf16.bin shape={tuple(cond_h.shape)} rms={cond_h.float().pow(2).mean().sqrt().item():.4f}")
    else:
        cond_h, cond_mask, full_ids, drop_idx = encode_pre_norm(
            args.prompt, Path(args.te_path), cfg_root / "processor", cfg_root / "text_encoder", args.device_te
        )
        save_bf16(out_dir / "cond_bf16.bin", cond_h)
        cond_mask.numpy().tofile(str(out_dir / "cond_mask_u8.bin"))

    # 2. Initial noise & sigmas
    if args.noise_bin:
        z0 = torch.from_numpy(np.fromfile(args.noise_bin, dtype=np.float32).reshape(1, 64, lh, lw)).clone()
    else:
        g = torch.Generator("cpu").manual_seed(args.seed)
        z0 = torch.randn((1, 64, lh, lw), generator=g, dtype=torch.float32)
    save_f32(out_dir / "noise_f32.bin", z0[0])

    if args.sigmas_mode == "turbo":
        assert args.steps == 8, "turbo sample_sigmas is fixed at 8 steps"
        sigmas = np.array(TURBO_SAMPLE_SIGMAS + [0.0], dtype=np.float32)
    else:
        sched_cfg = json.loads((cfg_root / "scheduler/scheduler_config.json").read_text())
        sched = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
        mu = 0.5 + (lh * lw - 256) * (0.9 - 0.5) / (8192 - 256)
        sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / args.steps, args.steps), mu=mu)
        sigmas = sched.sigmas.detach().cpu().numpy().astype(np.float32)
    sigmas.tofile(str(out_dir / "sigmas_f32.bin"))

    # 3-5. DiT via official Diffusers QwenImage21Transformer2DModel
    tr_cfg = {k: v for k, v in json.loads((cfg_root / "transformer/config.json").read_text()).items() if not k.startswith("_")}
    tr = QwenImage21Transformer2DModel(**tr_cfg).to(dtype=torch.bfloat16)
    tr_sd = {}
    with safe_open(str(args.dit_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tr_sd[k] = f.get_tensor(k).to(dtype=torch.bfloat16)
    tr.load_state_dict(tr_sd, strict=True)
    tr.eval().to(args.device_dit)
    print(f"Loaded Diffusers QwenImage21Transformer2DModel: {len(tr_sd)} tensors exact strict=True")

    block0_captured = {}

    def hook_b0(module, inp, out):
        if "val" not in block0_captured:
            val = out[0] if isinstance(out, tuple) else out
            block0_captured["val"] = val.detach().cpu()

    b0_handle = tr.transformer_blocks[0].register_forward_hook(hook_b0)
    try:
        z = z0.to(args.device_dit, dtype=torch.float32)
        pe = cond_h.unsqueeze(0).to(args.device_dit, dtype=torch.bfloat16)
        img_mask = torch.cat(
            [
                torch.zeros((1, pe.shape[1]), dtype=torch.bool, device=args.device_dit),
                torch.ones((1, (lh * lw) // 4), dtype=torch.bool, device=args.device_dit),
            ],
            dim=1,
        )
        img_shapes = [[(1, lh, lw)]]
        for s in range(args.steps):
            sigma = float(sigmas[s])
            t_in = torch.tensor([sigma], device=args.device_dit, dtype=torch.bfloat16)
            # Pack NCHW [1, 64, lh, lw] -> [1, lh*lw, 64]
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
                )[0]
            pred_tok = pred_tok[:, -(lh * lw):]
            pred = pred_tok.reshape(1, lh, lw, 64).permute(0, 3, 1, 2).to(torch.float32)
            dt = float(sigmas[s + 1] - sigmas[s])
            z = z + dt * pred
            if s == 0:
                save_f32(out_dir / "step0_vel_f32.bin", pred[0])
                save_f32(out_dir / "step0_lat_f32.bin", z[0])
                if "val" in block0_captured:
                    save_bf16(out_dir / "block0_out_bf16.bin", block0_captured["val"][0])
                    print(f"  captured block0 shape={tuple(block0_captured['val'][0].shape)}")
            print(f"  step {s}/{args.steps} sigma={sigma:.6f} dt={dt:.6f} z_std={z.std().item():.4f} v_std={pred.std().item():.4f}")
    finally:
        b0_handle.remove()

    save_f32(out_dir / "final_lat_f32.bin", z[0])
    del tr
    torch.cuda.empty_cache()

    # 6-7. VAE via official Diffusers AutoencoderKLQwenImage21
    vae = load_vae_decoder(cfg_root / "vae/config.json", Path(args.vae_path), args.device_dit)
    lat_mean = torch.tensor(vae.config.latents_mean, device=args.device_dit, dtype=torch.float32).view(1, 64, 1, 1)
    lat_std = torch.tensor(vae.config.latents_std, device=args.device_dit, dtype=torch.float32).view(1, 64, 1, 1)
    z_denorm = z.to(torch.float32) * lat_std + lat_mean
    save_f32(out_dir / "vae_in_f32.bin", z_denorm[0])

    with torch.no_grad():
        # AutoencoderKLQwenImage21 expects [B, C, T=1, H, W] for 3D decoder or [B, C, H, W]
        z_in = z_denorm.to(torch.bfloat16)
        try:
            dec = vae.decode(z_in.unsqueeze(2), return_dict=False)[0][:, :, 0]
        except Exception:
            dec = vae.decode(z_in, return_dict=False)[0]
    dec_f = dec[0].float().permute(1, 2, 0).clamp(-1.0, 1.0)
    rgba = ((dec_f * 0.5 + 0.5) * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    rgba.tofile(str(out_dir / "rgba_u8.bin"))
    Image.fromarray(rgba, mode="RGBA").save(str(out_dir / "ref.png"))

    meta = {
        "prompt": args.prompt,
        "res": args.res,
        "lh": lh,
        "lw": lw,
        "seed": args.seed,
        "steps": args.steps,
        "sigmas_mode": args.sigmas_mode,
        "sigmas": [float(x) for x in sigmas],
        "cond_rows": int(cond_h.shape[0]),
        "cond_cols": int(cond_h.shape[1]),
        "drop_idx": int(drop_idx),
        "full_token_ids": full_ids,
        "block0_shape": list(block0_captured["val"][0].shape) if "val" in block0_captured else [],
        "rgba_mean": [float(rgba[..., c].mean()) for c in range(4)],
        "rgba_std": [float(rgba[..., c].std()) for c in range(4)],
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Exported all 7 Diffusers reference fixtures -> {out_dir}")


if __name__ == "__main__":
    main()
