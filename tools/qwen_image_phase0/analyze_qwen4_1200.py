#!/usr/bin/env python3
"""Track 2: Resident Qwen4-35B-A3B -> Qwen3-VL-8B conditioning alignment & frozen txt_in ablation.

Strictly implements David's engineering steer:
  - 1,000 train prompts subdivided into 900 fitting / 100 dev (for layer/arch selection);
    200 held-out prompts remain untouched until the winning architecture is locked.
  - Compares Helgard layer-input semantics:
      (a) arithmetic mean of 4 residual streams before layers 8, 16, 39 (mean over 4 chunks of L7/15/38.out)
      (b) faf's learned stream mix (L8/16/39.attn_in)
      (c) individually retained 4 residual streams (L7/15/38.out concatenated, 8192-d)
    plus single-tap sweeps, early lexical taps (embed_streams, L0/2/4.out), multi-layer ridge,
    and a compact residual gated MLP adapter.
  - Verifies UTF-8 byte-span tokenizer alignment per category (Irish fadas, EU diacritics, CJK, Cyrillic).
  - Evaluates error BOTH before AND after frozen DiT txt_in (ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer).
  - Evaluates minimal contrast prompt pairs ("two apples" vs "three apples", "left" vs "right",
    "Dún Laoghaire" vs "Dun Laoghaire", etc.) measuring contrast-vector cosine & separation ratio vs Qwen3-VL-8B.
  - Exports winning predicted embeddings for the 7 visual regression prompts (+ manifest) for rendering
    in frozen faf_image_bridge (--cond-bin).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def load_bf16_slice(mm_u16: np.memmap, offset_bytes: int, rows: int, cols: int) -> torch.Tensor:
    start = offset_bytes // 2
    n = rows * cols
    return torch.from_numpy(mm_u16[start:start + n].copy()).view(torch.bfloat16).reshape(rows, cols).float()


def align_prompt_spans(tgt_spans, src_spans):
    nt, ns = len(tgt_spans), len(src_spans)
    W = np.zeros((nt, ns), dtype=np.float32)
    exact = 0
    covered = 0
    src_set = {(a, b): j for j, (a, b) in enumerate(src_spans)}
    for i, (ts, te) in enumerate(tgt_spans):
        if (ts, te) in src_set:
            W[i, src_set[(ts, te)]] = 1.0
            exact += 1
            covered += 1
            continue
        ov_sum = 0.0
        for j, (ss, se) in enumerate(src_spans):
            if se <= ts:
                continue
            if ss >= te:
                break
            ov = min(te, se) - max(ts, ss)
            if ov > 0:
                W[i, j] = ov
                ov_sum += ov
        if ov_sum > 0:
            W[i] /= ov_sum
            covered += 1
        else:
            mid = 0.5 * (ts + te)
            best_j = min(range(ns), key=lambda j: abs(0.5 * (src_spans[j][0] + src_spans[j][1]) - mid))
            W[i, best_j] = 1.0
    return W, exact / max(1, nt), covered / max(1, nt)


def split_mean4(t: torch.Tensor) -> torch.Tensor:
    """Helgard semantics: arithmetic mean over the 4 residual streams [T, 4*d] -> [T, d]."""
    T, C = t.shape
    assert C % 4 == 0, f"expected 4*d, got {C}"
    return t.view(T, 4, C // 4).mean(dim=1)


def load_frozen_txt_in(dit_safetensors: str, device: str = "cuda"):
    """Load exact frozen DiT txt_in weights (ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer)."""
    with safe_open(dit_safetensors, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        # Support either diffusers or ComfyUI key names
        def pick(*cands):
            for c in cands:
                if c in keys:
                    return f.get_tensor(c)
            raise KeyError(f"none of {cands} in {dit_safetensors}")
        norm_w = pick("txt_in.text_norm.weight", "model.diffusion_model.txt_in.text_norm.weight").float().to(device)
        in_w = pick("txt_in.in_layer.weight", "model.diffusion_model.txt_in.in_layer.weight").float().to(device)
        out_w = pick("txt_in.out_layer.weight", "model.diffusion_model.txt_in.out_layer.weight").float().to(device)
        in_b = f.get_tensor("txt_in.in_layer.bias").float().to(device) if "txt_in.in_layer.bias" in keys else None
        out_b = f.get_tensor("txt_in.out_layer.bias").float().to(device) if "txt_in.out_layer.bias" in keys else None

    def apply_txt_in(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(device=device, dtype=torch.float32)
        rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6)
        h = xf * rms * (1.0 + norm_w)
        h = F.linear(h, in_w, in_b)
        h = F.gelu(h, approximate="tanh")
        h = F.linear(h, out_w, out_b)
        return h

    return apply_txt_in


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict:
    p = pred.float().cpu()
    t = target.float().cpu()
    dot = (p * t).sum(dim=-1)
    pn = p.norm(dim=-1).clamp_min(1e-8)
    tn = t.norm(dim=-1).clamp_min(1e-8)
    cos = (dot / (pn * tn)).mean().item()
    diff = p - t
    rel_l2 = (diff.norm(dim=-1) / tn).mean().item()
    tm = t.mean(dim=0, keepdim=True)
    r2 = 1.0 - (diff ** 2).sum().item() / max(((t - tm) ** 2).sum().item(), 1e-12)
    rmse = torch.sqrt((diff ** 2).mean()).item()
    return {"cos": cos, "r2": r2, "rel_l2": rel_l2, "rmse": rmse}


def eval_both(preds: list[torch.Tensor], tgts: list[torch.Tensor], txt_in_fn) -> dict:
    p_cat = torch.cat(preds, dim=0)
    t_cat = torch.cat(tgts, dim=0)
    raw_m = metrics(p_cat, t_cat)
    with torch.no_grad():
        tp_list, tt_list = [], []
        for p, t in zip(preds, tgts):
            tp_list.append(txt_in_fn(p).cpu())
            tt_list.append(txt_in_fn(t).cpu())
    ti_m = metrics(torch.cat(tp_list, dim=0), torch.cat(tt_list, dim=0))
    return {"raw": raw_m, "txt_in": ti_m}


def eval_minimal_pairs(pairs_recs: list[dict], pred_map: dict[str, torch.Tensor], txt_in_fn) -> dict:
    """Measure semantic contrast preservation: (e_a - e_b) cosine & norm ratio vs native Qwen3-VL-8B."""
    by_pair = defaultdict(dict)
    for r in pairs_recs:
        by_pair[r["pair"]][r["side"]] = r
    out = {}
    raw_cos_list, ti_cos_list, raw_rat_list, ti_rat_list = [], [], [], []
    for pname, sides in sorted(by_pair.items()):
        if "a" not in sides or "b" not in sides:
            continue
        ra, rb = sides["a"], sides["b"]
        ya, yb = ra["y"].float(), rb["y"].float()
        pa, pb = pred_map[ra["id"]].float(), pred_map[rb["id"]].float()
        # Pool mean over user-content tokens (same length check; else mean-pool!)
        def contrast_stats(ea, eb, fa, fb):
            if ea.shape[0] == eb.shape[0]:
                dt = (ea - eb).reshape(-1)
                dp = (fa - fb).reshape(-1)
            else:
                dt = ea.mean(dim=0) - eb.mean(dim=0)
                dp = fa.mean(dim=0) - fb.mean(dim=0)
            cs = F.cosine_similarity(dt.unsqueeze(0), dp.unsqueeze(0)).item()
            ratio = (dp.norm() / dt.norm().clamp_min(1e-8)).item()
            return cs, ratio
        rc, rr = contrast_stats(ya, yb, pa, pb)
        with torch.no_grad():
            tya, tyb = txt_in_fn(ya).cpu(), txt_in_fn(yb).cpu()
            tpa, tpb = txt_in_fn(pa).cpu(), txt_in_fn(pb).cpu()
        tc, tr = contrast_stats(tya, tyb, tpa, tpb)
        out[pname] = {"raw_cos": rc, "raw_norm_ratio": rr, "txt_in_cos": tc, "txt_in_norm_ratio": tr,
                      "same_len": ya.shape[0] == yb.shape[0]}
        raw_cos_list.append(rc); ti_cos_list.append(tc)
        raw_rat_list.append(rr); ti_rat_list.append(tr)
    out["_mean"] = {
        "raw_cos": float(np.mean(raw_cos_list)),
        "raw_norm_ratio": float(np.mean(raw_rat_list)),
        "txt_in_cos": float(np.mean(ti_cos_list)),
        "txt_in_norm_ratio": float(np.mean(ti_rat_list)),
    }
    return out


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float, device: str = "cuda"):
    Xt = X.to(device=device, dtype=torch.float32)
    Yt = Y.to(device=device, dtype=torch.float32)
    N, D = Xt.shape
    xm = Xt.mean(dim=0, keepdim=True)
    ym = Yt.mean(dim=0, keepdim=True)
    Xc = Xt - xm
    Yc = Yt - ym
    if D <= N:
        A = Xc.T @ Xc
        A.diagonal().add_(lam)
        W = torch.linalg.solve(A, Xc.T @ Yc)
    else:
        G = Xc @ Xc.T
        G.diagonal().add_(lam)
        W = Xc.T @ torch.linalg.solve(G, Yc)
    b = (ym - xm @ W).squeeze(0)
    return W.float().cpu(), b.float().cpu()


class ResidualAdapter(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 2048, init_W=None, init_b=None, dropout: float = 0.05):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        if init_W is not None and init_b is not None:
            with torch.no_grad():
                self.lin.weight.copy_(init_W.T)
                self.lin.bias.copy_(init_b)
        self.norm = nn.LayerNorm(in_dim)
        self.fc_g = nn.Linear(in_dim, hidden)
        self.fc_u = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc_o = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc_o.weight)
        nn.init.zeros_(self.fc_o.bias)

    def forward(self, x):
        base = self.lin(x)
        h = self.norm(x)
        h = self.drop(F.silu(self.fc_g(h)) * self.fc_u(h))
        return base + self.fc_o(h)


def load_paired_dataset(q3_meta_path: str, q3_bin_path: str, q4_meta_path: str, q4_bin_path: str,
                        wanted_taps: list[str], pair_meta: dict | None = None):
    q3m = json.loads(Path(q3_meta_path).read_text())
    q4m = json.loads(Path(q4_meta_path).read_text())
    q3_mm = np.memmap(q3_bin_path, dtype=np.uint16, mode="r")
    q4_mm = np.memmap(q4_bin_path, dtype=np.uint16, mode="r")
    q4_by_id = {r["id"]: r for r in q4m["prompts"]}

    recs = []
    align_by_cat = defaultdict(list)
    for r3 in q3m["prompts"]:
        pid = r3["id"]
        if pid not in q4_by_id:
            continue
        r4 = q4_by_id[pid]
        k3, k4 = r3["keep_start"], r4["keep_start"]
        s3 = r3["byte_spans"][k3:]
        s4 = r4["byte_spans"][k4:]
        W_al, exact_f, cov_f = align_prompt_spans(s3, s4)
        align_by_cat[r3["category"]].append((exact_f, cov_f))
        Wt = torch.from_numpy(W_al)
        y = load_bf16_slice(q3_mm, r3["offset"], r3["rows"], r3["cols"])
        feats = {}
        for tname in wanted_taps:
            ti = r4["taps"][tname]
            src_full = load_bf16_slice(q4_mm, ti["offset"], ti["rows"], ti["cols"])
            src_kept = src_full[k4:]
            if src_kept.shape[0] != len(s4):
                raise RuntimeError(f"{pid} {tname}: {src_kept.shape[0]} vs {len(s4)}")
            feats[tname] = Wt @ src_kept  # aligned to Qwen3-VL kept token positions [T_q3, C]
        item = {"id": pid, "category": r3["category"], "split": r3["split"], "prompt": r3["prompt"],
                "y": y, "feats": feats, "exact_frac": exact_f, "cov_frac": cov_f}
        if pair_meta and pid in pair_meta:
            item["pair"] = pair_meta[pid]["pair"]
            item["side"] = pair_meta[pid]["side"]
        recs.append(item)
    return recs, align_by_cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q3-meta", required=True)
    ap.add_argument("--q3-bin", required=True)
    ap.add_argument("--q4-meta", required=True)
    ap.add_argument("--q4-bin", required=True)
    ap.add_argument("--probe-q3-meta", required=True)
    ap.add_argument("--probe-q3-bin", required=True)
    ap.add_argument("--probe-q4-meta", required=True)
    ap.add_argument("--probe-q4-bin", required=True)
    ap.add_argument("--unseen-q3-meta", default="")
    ap.add_argument("--unseen-q3-bin", default="")
    ap.add_argument("--unseen-q4-meta", default="")
    ap.add_argument("--unseen-q4-bin", default="")
    ap.add_argument("--minimal-pairs-jsonl", required=True)
    ap.add_argument("--dit-safetensors", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20270101)
    np.random.seed(20270101)

    taps = ["embed_streams", "L0.out", "L2.out", "L4.out",
            "L7.out", "L8.attn_in", "L15.out", "L16.attn_in",
            "L24.attn_in", "L32.attn_in", "L38.out", "L39.attn_in", "final_mixed"]

    print("Loading frozen DiT txt_in...", flush=True)
    txt_in_fn = load_frozen_txt_in(args.dit_safetensors, device=args.device)

    print("Loading 1,200 paired corpus...", flush=True)
    recs, align_by_cat = load_paired_dataset(args.q3_meta, args.q3_bin, args.q4_meta, args.q4_bin, taps)
    print(f"Loaded {len(recs)} main prompts.", flush=True)

    # Check UTF-8 byte-span tokenizer alignment per category
    print("\n=== UTF-8 BYTE-SPAN TOKENIZER ALIGNMENT ===")
    align_summary = {}
    for cat in sorted(align_by_cat):
        arr = np.array(align_by_cat[cat])
        align_summary[cat] = {"exact_1to1": float(arr[:, 0].mean()), "covered": float(arr[:, 1].mean()), "n": int(len(arr))}
        print(f"  {cat:<22} n={len(arr):3d}  exact_1to1={arr[:,0].mean():.4f}  covered={arr[:,1].mean():.4f}")

    # Split 1,000 train -> 900 fit / 100 dev (stratified by category); keep 200 heldout UNTOUCHED!
    train_by_cat = defaultdict(list)
    heldout_recs = []
    for r in recs:
        if r["split"] == "heldout":
            heldout_recs.append(r)
        else:
            train_by_cat[r["category"]].append(r)
    fit_recs, dev_recs = [], []
    rng = np.random.default_rng(42)
    for cat in sorted(train_by_cat):
        items = list(train_by_cat[cat])
        rng.shuffle(items)
        n_dev = max(1, round(len(items) * 0.10))
        dev_recs.extend(items[:n_dev])
        fit_recs.extend(items[n_dev:])
    print(f"\nSplits: fit={len(fit_recs)}  dev={len(dev_recs)}  heldout(UNTOUCHED)={len(heldout_recs)}", flush=True)

    # Load 27 probe + visual prompts
    pair_meta = {}
    for line in Path(args.minimal_pairs_jsonl).read_text().splitlines():
        if line.strip():
            j = json.loads(line)
            pair_meta[j["id"]] = j
    pv_recs, _ = load_paired_dataset(args.probe_q3_meta, args.probe_q3_bin, args.probe_q4_meta, args.probe_q4_bin, taps, pair_meta)
    probe_recs = [r for r in pv_recs if r["split"] == "probe"]
    vis_recs = [r for r in pv_recs if r["split"] == "visual"]
    print(f"Loaded {len(probe_recs)} minimal-pair prompts and {len(vis_recs)} visual prompts.\n", flush=True)

    def make_feat(r: dict, spec: str) -> torch.Tensor:
        f = r["feats"]
        if spec == "helgard_mean4_8_16_39":
            return torch.cat([split_mean4(f["L7.out"]), split_mean4(f["L15.out"]), split_mean4(f["L38.out"])], dim=-1)
        if spec == "helgard_mean4_8_16_39_plus_emb":
            return torch.cat([split_mean4(f["embed_streams"]), split_mean4(f["L7.out"]), split_mean4(f["L15.out"]), split_mean4(f["L38.out"])], dim=-1)
        if spec == "learned_mix_8_16_39":
            return torch.cat([f["L8.attn_in"], f["L16.attn_in"], f["L39.attn_in"]], dim=-1)
        if spec == "learned_mix_8_16_39_plus_final":
            return torch.cat([f["L8.attn_in"], f["L16.attn_in"], f["L39.attn_in"], f["final_mixed"]], dim=-1)
        if spec == "raw4streams_39":
            return f["L38.out"]
        if spec == "raw4streams_16_39":
            return torch.cat([f["L15.out"], f["L38.out"]], dim=-1)
        if spec == "raw4streams_8_16_39":
            return torch.cat([f["L7.out"], f["L15.out"], f["L38.out"]], dim=-1)
        if spec == "mean4_L7":
            return split_mean4(f["L7.out"])
        if spec == "mean4_L15":
            return split_mean4(f["L15.out"])
        if spec == "mean4_L38":
            return split_mean4(f["L38.out"])
        if spec == "mean4_embed":
            return split_mean4(f["embed_streams"])
        if spec == "mean4_L0":
            return split_mean4(f["L0.out"])
        if spec == "mean4_L2":
            return split_mean4(f["L2.out"])
        if spec == "mean4_L4":
            return split_mean4(f["L4.out"])
        if spec == "learned_L8":
            return f["L8.attn_in"]
        if spec == "learned_L16":
            return f["L16.attn_in"]
        if spec == "learned_L24":
            return f["L24.attn_in"]
        if spec == "learned_L32":
            return f["L32.attn_in"]
        if spec == "learned_L39":
            return f["L39.attn_in"]
        if spec == "final_mixed":
            return f["final_mixed"]
        if spec == "multi_all_mixed_early":
            return torch.cat([split_mean4(f["embed_streams"]), split_mean4(f["L2.out"]),
                              f["L8.attn_in"], f["L16.attn_in"], f["L24.attn_in"], f["L32.attn_in"],
                              f["L39.attn_in"], f["final_mixed"]], dim=-1)
        if spec == "helgard_plus_learned_8_16_39":
            return torch.cat([split_mean4(f["L7.out"]), split_mean4(f["L15.out"]), split_mean4(f["L38.out"]),
                              f["L8.attn_in"], f["L16.attn_in"], f["L39.attn_in"]], dim=-1)
        if spec == "helgard_plus_early_learned":
            return torch.cat([split_mean4(f["embed_streams"]), split_mean4(f["L0.out"]), split_mean4(f["L2.out"]),
                              split_mean4(f["L7.out"]), split_mean4(f["L15.out"]), split_mean4(f["L38.out"]),
                              f["L8.attn_in"], f["L16.attn_in"], f["L39.attn_in"], f["final_mixed"]], dim=-1)
        raise ValueError(spec)

    # Phase 1: Architecture / Layer selection strictly on 900 fit -> 100 dev!
    specs = [
        # Single-tap diagnostics (early -> deep)
        "mean4_embed", "mean4_L0", "mean4_L2", "mean4_L4",
        "mean4_L7", "learned_L8",
        "mean4_L15", "learned_L16",
        "learned_L24", "learned_L32",
        "mean4_L38", "learned_L39", "final_mixed",
        # David's 3-way comparison at (8, 16, 39):
        "helgard_mean4_8_16_39",
        "learned_mix_8_16_39",
        "raw4streams_8_16_39",
        # Richer combos:
        "raw4streams_39", "raw4streams_16_39",
        "helgard_mean4_8_16_39_plus_emb",
        "learned_mix_8_16_39_plus_final",
        "helgard_plus_learned_8_16_39",
        "multi_all_mixed_early",
        "helgard_plus_early_learned",
    ]
    Y_fit = torch.cat([r["y"] for r in fit_recs], dim=0)
    dev_tgts = [r["y"] for r in dev_recs]

    print("=== DEV (100 prompts) RIDGE ABLATION (RAW vs FROZEN txt_in) ===")
    dev_results = {}
    fitted_models = {}
    for spec in specs:
        X_fit = torch.cat([make_feat(r, spec) for r in fit_recs], dim=0)
        best = None
        best_wb = None
        # Sweep lambda on dev
        for lam in [1e2, 1e3, 1e4, 1e5, 3e5]:
            W, b = fit_ridge(X_fit, Y_fit, lam, device=args.device)
            preds = [make_feat(r, spec) @ W + b for r in dev_recs]
            ev = eval_both(preds, dev_tgts, txt_in_fn)
            # Rank by txt_in cosine / rel_l2 (strictly on dev!)
            score = ev["txt_in"]["r2"]
            if best is None or score > best["txt_in"]["r2"]:
                best = {"lam": lam, "dim": int(X_fit.shape[1]), **ev}
                best_wb = (W, b)
        # Also evaluate minimal pairs on dev-selected lambda
        W, b = best_wb
        pmap = {r["id"]: make_feat(r, spec) @ W + b for r in probe_recs}
        mp = eval_minimal_pairs(probe_recs, pmap, txt_in_fn)
        best["minimal_pairs"] = mp
        dev_results[spec] = best
        fitted_models[spec] = best_wb
        print(f"  {spec:<32} d={best['dim']:5d} lam={best['lam']:7.0f} | "
              f"RAW cos={best['raw']['cos']:.4f} r2={best['raw']['r2']:.4f} rl2={best['raw']['rel_l2']:.4f} | "
              f"TXTIN cos={best['txt_in']['cos']:.4f} r2={best['txt_in']['r2']:.4f} rl2={best['txt_in']['rel_l2']:.4f} | "
              f"PAIR ti_cos={mp['_mean']['txt_in_cos']:.3f} rat={mp['_mean']['txt_in_norm_ratio']:.2f}")

    # Pick top ridge spec by dev TXT_IN R2
    best_ridge_spec = max(dev_results, key=lambda k: dev_results[k]["txt_in"]["r2"])
    print(f"\n>>> Best ridge on DEV (txt_in R2): {best_ridge_spec} "
          f"(txt_in r2={dev_results[best_ridge_spec]['txt_in']['r2']:.4f}, "
          f"raw r2={dev_results[best_ridge_spec]['raw']['r2']:.4f})", flush=True)

    # Also train a Residual Gated-MLP Adapter initialized from the best ridge solution (on fit, early-stop on dev txt_in R2!)
    print("\n=== TRAINING RESIDUAL GATED-MLP ADAPTER ON TOP OF BEST RIDGE ===")
    W0, b0 = fitted_models[best_ridge_spec]
    X_fit_b = torch.cat([make_feat(r, best_ridge_spec) for r in fit_recs], dim=0)
    dev_X_list = [make_feat(r, best_ridge_spec) for r in dev_recs]
    adapter = ResidualAdapter(X_fit_b.shape[1], 4096, hidden=2048, init_W=W0, init_b=b0, dropout=0.10).to(args.device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=3e-4, weight_decay=0.05)
    epochs = 20
    bs = 1024
    best_dev_r2 = dev_results[best_ridge_spec]["txt_in"]["r2"]
    best_state = {k: v.cpu().clone() for k, v in adapter.state_dict().items()}
    best_ep = 0
    X_fg = X_fit_b.to(args.device)
    Y_fg = Y_fit.to(args.device)
    N_tok = X_fg.shape[0]
    for ep in range(1, epochs + 1):
        adapter.train()
        perm = torch.randperm(N_tok, device=args.device)
        for s0 in range(0, N_tok, bs):
            idx = perm[s0:s0 + bs]
            xb, yb = X_fg[idx], Y_fg[idx]
            pred = adapter(xb)
            # Combined raw MSE + frozen txt_in MSE loss!
            l_raw = F.mse_loss(pred, yb)
            l_ti = F.mse_loss(txt_in_fn(pred), txt_in_fn(yb))
            loss = 0.25 * l_raw + 0.75 * l_ti
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()
        adapter.eval()
        with torch.no_grad():
            preds = [adapter(xd.to(args.device)).cpu() for xd in dev_X_list]
        ev = eval_both(preds, dev_tgts, txt_in_fn)
        if ev["txt_in"]["r2"] > best_dev_r2:
            best_dev_r2 = ev["txt_in"]["r2"]
            best_state = {k: v.cpu().clone() for k, v in adapter.state_dict().items()}
            best_ep = ep
        if ep in (1, 5, 10, 15, 20):
            print(f"  ep {ep:2d}: RAW r2={ev['raw']['r2']:.4f} cos={ev['raw']['cos']:.4f} | "
                  f"TXTIN r2={ev['txt_in']['r2']:.4f} cos={ev['txt_in']['cos']:.4f} (best ep={best_ep} r2={best_dev_r2:.4f})")

    adapter.load_state_dict({k: v.to(args.device) for k, v in best_state.items()})
    adapter.eval()
    with torch.no_grad():
        dev_mlp_preds = [adapter(xd.to(args.device)).cpu() for xd in dev_X_list]
        probe_mlp_map = {r["id"]: adapter(make_feat(r, best_ridge_spec).to(args.device)).cpu() for r in probe_recs}
    dev_mlp_ev = eval_both(dev_mlp_preds, dev_tgts, txt_in_fn)
    dev_mlp_mp = eval_minimal_pairs(probe_recs, probe_mlp_map, txt_in_fn)
    print(f"  BEST MLP (ep={best_ep}): TXTIN r2={dev_mlp_ev['txt_in']['r2']:.4f} cos={dev_mlp_ev['txt_in']['cos']:.4f} | "
          f"PAIR ti_cos={dev_mlp_mp['_mean']['txt_in_cos']:.3f} rat={dev_mlp_mp['_mean']['txt_in_norm_ratio']:.2f}")

    # LOCK WINNER strictly on DEV txt_in R2!
    use_mlp = (best_ep > 0 and dev_mlp_ev["txt_in"]["r2"] > dev_results[best_ridge_spec]["txt_in"]["r2"])
    winner_name = f"residual_mlp({best_ridge_spec})" if use_mlp else f"ridge({best_ridge_spec})"
    print(f"\n=== LOCKED WINNER (selected on 100 DEV only): {winner_name} ===")

    # Partition original 200 heldout prompts by quoted-string overlap with fit+dev!
    import re as _re
    fitdev_quoted = set()
    for r in fit_recs + dev_recs:
        for q in _re.findall(r'"([^"]+)"', r["prompt"]):
            fitdev_quoted.add(q.strip().lower())
    ho_overlap_tags = []
    for r in heldout_recs:
        qs = [q.strip().lower() for q in _re.findall(r'"([^"]+)"', r["prompt"])]
        if not qs:
            ho_overlap_tags.append("no_quote")
        elif any(q in fitdev_quoted for q in qs):
            ho_overlap_tags.append("seen_quote")
        else:
            ho_overlap_tags.append("unseen_quote")

    # Optional independent strictly disjoint 60-prompt unseen-string evaluation set
    unseen_recs = []
    unseen_align_summary = {}
    if args.unseen_q3_meta and args.unseen_q3_bin and args.unseen_q4_meta and args.unseen_q4_bin:
        print("Loading independent unseen-string evaluation set...", flush=True)
        unseen_recs, u_align = load_paired_dataset(
            args.unseen_q3_meta, args.unseen_q3_bin, args.unseen_q4_meta, args.unseen_q4_bin, taps
        )
        for cat in sorted(u_align):
            arr = np.array(u_align[cat])
            unseen_align_summary[cat] = {"exact_1to1": float(arr[:, 0].mean()), "covered": float(arr[:, 1].mean()), "n": int(len(arr))}

    def eval_ho_subsets(preds_list, tgts_list):
        out_s = {}
        for tag in ("no_quote", "seen_quote", "unseen_quote"):
            ps = [p for p, t in zip(preds_list, ho_overlap_tags) if t == tag]
            ts = [y for y, t in zip(tgts_list, ho_overlap_tags) if t == tag]
            if ps:
                ev_t = eval_both(ps, ts, txt_in_fn)
                ev_t["n"] = len(ps)
                out_s[tag] = ev_t
        return out_s

    def eval_unseen(fn_pred):
        if not unseen_recs:
            return {}
        ps = [fn_pred(r) for r in unseen_recs]
        ts = [r["y"] for r in unseen_recs]
        by_c = defaultdict(lambda: ([], []))
        for r, p in zip(unseen_recs, ps):
            by_c[r["category"]][0].append(p)
            by_c[r["category"]][1].append(r["y"])
        return {
            "overall": eval_both(ps, ts, txt_in_fn),
            "by_category": {c: eval_both(v[0], v[1], txt_in_fn) for c, v in sorted(by_c.items())},
        }

    # ONE clean evaluation on the 200 UNTOUCHED HELD-OUT prompts (+ key baselines for comparison table!)
    ho_tgts = [r["y"] for r in heldout_recs]
    print("\n=== UNTOUCHED HELD-OUT EVALUATION (200 prompts, split by quote overlap) ===")
    ho_summary = {}
    unseen_summary = {}
    eval_specs = ["helgard_mean4_8_16_39", "learned_mix_8_16_39", "raw4streams_8_16_39", best_ridge_spec]
    seen_s = []
    for s in eval_specs:
        if s in seen_s:
            continue
        seen_s.append(s)
        W, b = fitted_models[s]
        preds = [make_feat(r, s) @ W + b for r in heldout_recs]
        ev = eval_both(preds, ho_tgts, txt_in_fn)
        # Per-category breakdown
        by_c = defaultdict(lambda: ([], []))
        for r, p in zip(heldout_recs, preds):
            by_c[r["category"]][0].append(p)
            by_c[r["category"]][1].append(r["y"])
        cats_ev = {c: eval_both(v[0], v[1], txt_in_fn) for c, v in sorted(by_c.items())}
        ho_summary[f"ridge({s})"] = {"overall": ev, "by_quote_overlap": eval_ho_subsets(preds, ho_tgts), "by_category": cats_ev}
        print(f"  ridge({s:<28}) RAW cos={ev['raw']['cos']:.4f} r2={ev['raw']['r2']:.4f} rl2={ev['raw']['rel_l2']:.4f} | "
              f"TXTIN cos={ev['txt_in']['cos']:.4f} r2={ev['txt_in']['r2']:.4f} rl2={ev['txt_in']['rel_l2']:.4f}")
        if unseen_recs:
            us = eval_unseen(lambda r, _s=s, _W=W, _b=b: make_feat(r, _s) @ _W + _b)
            unseen_summary[f"ridge({s})"] = us
            ov = us["overall"]
            print(f"    UNSEEN-60: RAW cos={ov['raw']['cos']:.4f} r2={ov['raw']['r2']:.4f} rl2={ov['raw']['rel_l2']:.4f} | "
                  f"TXTIN cos={ov['txt_in']['cos']:.4f} r2={ov['txt_in']['r2']:.4f} rl2={ov['txt_in']['rel_l2']:.4f}")

    if use_mlp:
        with torch.no_grad():
            ho_preds_w = [adapter(make_feat(r, best_ridge_spec).to(args.device)).cpu() for r in heldout_recs]
        ev_mlp = eval_both(ho_preds_w, ho_tgts, txt_in_fn)
        by_c = defaultdict(lambda: ([], []))
        for r, p in zip(heldout_recs, ho_preds_w):
            by_c[r["category"]][0].append(p)
            by_c[r["category"]][1].append(r["y"])
        cats_ev = {c: eval_both(v[0], v[1], txt_in_fn) for c, v in sorted(by_c.items())}
        ho_summary[winner_name] = {"overall": ev_mlp, "by_quote_overlap": eval_ho_subsets(ho_preds_w, ho_tgts), "by_category": cats_ev}
        print(f"  {winner_name:<35} RAW cos={ev_mlp['raw']['cos']:.4f} r2={ev_mlp['raw']['r2']:.4f} rl2={ev_mlp['raw']['rel_l2']:.4f} | "
              f"TXTIN cos={ev_mlp['txt_in']['cos']:.4f} r2={ev_mlp['txt_in']['r2']:.4f} rl2={ev_mlp['txt_in']['rel_l2']:.4f}")
        if unseen_recs:
            with torch.no_grad():
                us = eval_unseen(lambda r: adapter(make_feat(r, best_ridge_spec).to(args.device)).cpu())
            unseen_summary[winner_name] = us
            ov = us["overall"]
            print(f"    UNSEEN-60: RAW cos={ov['raw']['cos']:.4f} r2={ov['raw']['r2']:.4f} rl2={ov['raw']['rel_l2']:.4f} | "
                  f"TXTIN cos={ov['txt_in']['cos']:.4f} r2={ov['txt_in']['r2']:.4f} rl2={ov['txt_in']['rel_l2']:.4f}")

    # Export visual suite predicted embeddings (winner + helgard_mean4 + learned_mix) for frozen faf_image_bridge rendering!
    vis_out = out_dir / "vis_cond_exports"
    vis_out.mkdir(parents=True, exist_ok=True)
    export_specs = [("winner", winner_name)]
    for tag, s in [("helgard_mean4", "helgard_mean4_8_16_39"), ("learned_mix", "learned_mix_8_16_39")]:
        export_specs.append((tag, s))

    for tag, s in export_specs:
        tdir = vis_out / tag
        tdir.mkdir(parents=True, exist_ok=True)
        man = []
        for r in vis_recs:
            if tag == "winner" and use_mlp:
                with torch.no_grad():
                    emb = adapter(make_feat(r, best_ridge_spec).to(args.device)).cpu()
            else:
                sk = best_ridge_spec if tag == "winner" else s
                W, b = fitted_models[sk]
                emb = make_feat(r, sk) @ W + b
            emb_bf16 = emb.to(torch.bfloat16).contiguous()
            bpath = tdir / f"{r['id']}.bf16.bin"
            bpath.write_bytes(emb_bf16.view(torch.uint16).numpy().tobytes())
            man.append({"id": r["id"], "rows": int(emb_bf16.shape[0]), "cols": int(emb_bf16.shape[1]), "path": str(bpath)})
        (tdir / "manifest.json").write_text(json.dumps(man, indent=2))

    # Save checkpoint size accounting
    ckpt_bytes = 0
    if use_mlp:
        cpath = out_dir / "winner_adapter.pt"
        torch.save({"spec": best_ridge_spec, "state_dict": best_state}, cpath)
        ckpt_bytes = cpath.stat().st_size
    else:
        W, b = fitted_models[best_ridge_spec]
        cpath = out_dir / "winner_ridge.pt"
        torch.save({"spec": best_ridge_spec, "W_bf16": W.to(torch.bfloat16), "b_f32": b}, cpath)
        ckpt_bytes = cpath.stat().st_size

    report = {
        "alignment_by_category": align_summary,
        "splits": {"fit": len(fit_recs), "dev": len(dev_recs), "heldout": len(heldout_recs)},
        "dev_results": dev_results,
        "dev_mlp": {"spec": best_ridge_spec, "best_epoch": best_ep, "ev": dev_mlp_ev, "minimal_pairs": dev_mlp_mp},
        "winner": winner_name,
        "winner_ckpt_bytes": ckpt_bytes,
        "heldout_summary": ho_summary,
        "unseen_alignment_by_category": unseen_align_summary,
        "unseen_60_summary": unseen_summary,
        "probe_winner_pairs": dev_mlp_mp if use_mlp else dev_results[best_ridge_spec]["minimal_pairs"],
    }
    (out_dir / "qwen4_1200_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved full report -> {out_dir / 'qwen4_1200_report.json'} (adapter ckpt={ckpt_bytes/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
