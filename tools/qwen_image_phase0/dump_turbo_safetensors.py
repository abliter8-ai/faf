#!/usr/bin/env python3
"""Offline helper: convert Qwen-Image 2.1 Turbo GGUF to BF16 safetensors once on ruin-ultra
so C++20 tools/convert_qwen_image reads pure safetensors with zero GGUF parser code in faf.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, "/home/davidwallace/comfyui-qwen")
sys.path.insert(0, "/home/davidwallace/comfyui-qwen/custom_nodes")

import importlib.util
import types
import torch
from safetensors.torch import save_file

def _load_gguf_module():
    gguf_dir = Path("/home/davidwallace/comfyui-qwen/custom_nodes/ComfyUI-GGUF")
    pkg = types.ModuleType("ComfyUI_GGUF")
    pkg.__path__ = [str(gguf_dir)]
    sys.modules["ComfyUI_GGUF"] = pkg
    for name in ("dequant", "ops", "loader"):
        spec = importlib.util.spec_from_file_location(f"ComfyUI_GGUF.{name}", gguf_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"ComfyUI_GGUF.{name}"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["ComfyUI_GGUF.loader"], sys.modules["ComfyUI_GGUF.dequant"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/home/davidwallace/model-archive/qwen-image-2.1-turbo-src/qwen-image-2.1-turbo-bare-Q8_0.gguf")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loader, dq = _load_gguf_module()
    sd, _ = loader.gguf_sd_loader(args.gguf)
    out = {}
    for k, v in sd.items():
        if dq.is_quantized(v):
            t = dq.dequantize_tensor(v, dtype=torch.bfloat16)
        else:
            t = v.to(torch.bfloat16)
        out[k] = t.cpu().contiguous()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, args.out)
    print(f"Saved {len(out)} BF16 tensors -> {args.out}")

if __name__ == "__main__":
    main()
