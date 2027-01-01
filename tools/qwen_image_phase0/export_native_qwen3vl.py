#!/usr/bin/env python3
"""Export exact Qwen-Image 2.1 pre-final-RMSNorm Qwen3-VL-8B conditioning tensors
using ComfyUI's offline loader on ruin-ultra (Phase 0 measurement harness only).

Outputs:
  <out_dir>/<tag>_embeds.bf16.bin  - flat concatenated BF16 tensors [kept_len, 4096]
  <out_dir>/<tag>_manifest.json    - token_ids, keep_start, byte_spans, offsets, prompt meta
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/davidwallace/comfyui-qwen")

import torch
import comfy.sd
import comfy.model_management as mm
from tokenizers import Tokenizer as HFTokenizer

SYSTEM_PROMPT = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
T2I_TEMPLATE = SYSTEM_PROMPT + "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, help="Path to qwen3vl_8b_*.safetensors")
    ap.add_argument("--tokenizer-json", default="/srv/vault/model-archive/staging/Qwen-Image-2.1/processor/tokenizer.json")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / f"{args.tag}_embeds.bf16.bin"
    meta_path = out_dir / f"{args.tag}_manifest.json"

    prompts = []
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))
    print(f"[{args.tag}] loading {args.encoder} for {len(prompts)} prompts...", flush=True)
    t0 = time.time()

    clip = comfy.sd.load_clip(
        ckpt_paths=[args.encoder],
        clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
    )
    print(f"[{args.tag}] loaded in {time.time() - t0:.1f}s (device={mm.get_torch_device()})", flush=True)

    # Confirm pre-final-RMSNorm setting
    cond_mod = clip.cond_stage_model.qwen3vl_8b
    print(f"[{args.tag}] layer_norm_hidden_state={cond_mod.layer_norm_hidden_state}", flush=True)
    assert cond_mod.layer_norm_hidden_state is False, "Expected pre-final-RMSNorm (False)!"

    # Fast HF tokenizer for exact byte offsets matching rendered string
    hf_tok = HFTokenizer.from_file(args.tokenizer_json)

    # Verify determinism on prompt 0
    def encode_one(text):
        tokens = clip.tokenize(text)
        # Note: ComfyUI encode_from_tokens_scheduled returns list of [tensor, dict]
        cond = clip.encode_from_tokens_scheduled(tokens)
        emb = cond[0][0]  # [1, S_kept, 4096]
        assert emb.ndim == 3 and emb.shape[0] == 1 and emb.shape[2] == 4096, f"bad shape {emb.shape}"
        return emb[0].detach().to(torch.bfloat16).cpu().contiguous(), tokens["qwen3vl_8b"][0]

    e0_a, tok_a = encode_one(prompts[0]["prompt"])
    e0_b, _ = encode_one(prompts[0]["prompt"])
    max_diff = (e0_a.float() - e0_b.float()).abs().max().item()
    print(f"[{args.tag}] det check prompt 0: shape={tuple(e0_a.shape)} max_abs_diff={max_diff:.6g}", flush=True)

    records = []
    offset = 0
    t_start = time.time()
    with open(bin_path, "wb") as bf:
        for i, rec in enumerate(prompts):
            p = rec["prompt"]
            rendered = T2I_TEMPLATE.format(p)
            emb, raw_pairs = encode_one(p)
            comfy_ids = [int(x[0]) for x in raw_pairs]

            # Use HF tokenizer offsets directly on rendered string to verify exact alignment
            enc = hf_tok.encode(rendered, add_special_tokens=False)
            hf_ids = enc.ids
            # Character offsets -> UTF-8 byte offsets
            char_to_byte = [0]
            for ch in rendered:
                char_to_byte.append(char_to_byte[-1] + len(ch.encode("utf-8")))
            byte_spans = [[char_to_byte[s], char_to_byte[e]] for s, e in enc.offsets]

            # Drop system turn (before second <|im_start|> = 151644)
            im_starts = [k for k, tid in enumerate(comfy_ids) if tid == 151644]
            keep_start = im_starts[1] if len(im_starts) > 1 else 0
            if comfy_ids != hf_ids:
                print(f"  WARN [{args.tag}] {rec['id']}: comfy_ids({len(comfy_ids)}) != hf_ids({len(hf_ids)})", flush=True)
            if emb.shape[0] != len(comfy_ids) - keep_start:
                print(f"  WARN [{args.tag}] {rec['id']}: emb rows {emb.shape[0]} != {len(comfy_ids) - keep_start}", flush=True)

            raw = emb.view(torch.uint16).numpy().tobytes()
            bf.write(raw)
            records.append({
                "id": rec["id"],
                "category": rec["category"],
                "split": rec["split"],
                "prompt": p,
                "rendered_bytes": len(rendered.encode("utf-8")),
                "keep_start": keep_start,
                "rows": int(emb.shape[0]),
                "cols": int(emb.shape[1]),
                "offset": offset,
                "nbytes": len(raw),
                "comfy_ids": comfy_ids,
                "hf_ids": hf_ids,
                "byte_spans": byte_spans,
                "ids_match": comfy_ids == hf_ids,
            })
            offset += len(raw)

            if (i + 1) % 25 == 0 or i + 1 == len(prompts):
                elapsed = time.time() - t_start
                print(f"[{args.tag}] {i+1}/{len(prompts)} ({offset/1e6:.1f} MB, {elapsed:.1f}s)", flush=True)

    meta = {
        "tag": args.tag,
        "encoder": args.encoder,
        "layer_norm_hidden_state": False,
        "det_max_abs_diff": max_diff,
        "prompts": records,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    print(f"[{args.tag}] DONE! {offset/1e6:.1f} MB -> {bin_path}", flush=True)


if __name__ == "__main__":
    main()
