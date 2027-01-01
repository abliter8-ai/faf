#!/usr/bin/env python3
"""Align Qwen4 (.faf) taps to native Qwen3-VL-8B (BF16) conditioning via UTF-8 byte spans,
fit Stage A ridge bridges (mixed, 4-stream raw, final_mixed), Stage B lexical residual,
and optional Stage C compact bidirectional sequence connector — strictly on `calib`,
evaluating strictly on `heldout`.

Also compares native Qwen3-VL-8B INT8 vs BF16 directly.
"""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def load_bf16_slice(mm_u16, offset_bytes, rows, cols):
    start = offset_bytes // 2
    n = rows * cols
    arr = torch.from_numpy(mm_u16[start:start + n].copy()).view(torch.bfloat16).reshape(rows, cols)
    return arr.float()


def align_prompt_spans(tgt_spans, src_spans):
    """Build [T_tgt, T_src] overlap-weighted alignment matrix using exact UTF-8 byte spans.
    Returns (W, exact_1to1_frac, covered_frac).
    """
    nt = len(tgt_spans)
    ns = len(src_spans)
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
        tlen = max(1, te - ts)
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
            # Fallback: nearest token by midpoint
            mid = 0.5 * (ts + te)
            best_j = min(range(ns), key=lambda j: abs(0.5 * (src_spans[j][0] + src_spans[j][1]) - mid))
            W[i, best_j] = 1.0
    return W, exact / max(1, nt), covered / max(1, nt)


def fit_ridge(X, Y, lam, device="cuda"):
    """Closed-form affine ridge: Y ~= X @ W + b.
    Uses primal (D <= N) or dual/Woodbury (D > N) in float32 on GPU (exact for lam >= 10).
    """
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
        alpha = torch.linalg.solve(G, Yc)
        W = Xc.T @ alpha
    b = (ym - xm @ W).squeeze(0)
    return W.float().cpu(), b.float().cpu()


def apply_affine(X, W, b):
    return X @ W + b


def compute_metrics(pred, target):
    """Return cosine, centered R2, rel_l2, rmse."""
    p = pred.float()
    t = target.float()
    dot = (p * t).sum(dim=-1)
    pn = p.norm(dim=-1).clamp_min(1e-8)
    tn = t.norm(dim=-1).clamp_min(1e-8)
    cos = (dot / (pn * tn)).mean().item()
    diff = p - t
    rmse = torch.sqrt((diff ** 2).mean()).item()
    rel_l2 = (diff.norm(dim=-1) / tn).mean().item()
    tm = t.mean(dim=0, keepdim=True)
    ss_res = (diff ** 2).sum().item()
    ss_tot = ((t - tm) ** 2).sum().item()
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"cos": cos, "r2": r2, "rel_l2": rel_l2, "rmse": rmse, "rows": int(t.shape[0])}


def eval_per_prompt(prompts_data, pred_list, tag):
    by_cat = defaultdict(list)
    all_p, all_t = [], []
    for rec, pred in zip(prompts_data, pred_list):
        tgt = rec["y"]
        all_p.append(pred)
        all_t.append(tgt)
        by_cat[rec["category"]].append((pred, tgt))
    overall = compute_metrics(torch.cat(all_p, dim=0), torch.cat(all_t, dim=0))
    cat_stats = {}
    for cat in sorted(by_cat):
        cp = torch.cat([x[0] for x in by_cat[cat]], dim=0)
        ct = torch.cat([x[1] for x in by_cat[cat]], dim=0)
        cat_stats[cat] = compute_metrics(cp, ct)
    print(
        f"[{tag:18s}] HELDOUT cos={overall['cos']:.4f} R2={overall['r2']:.4f} "
        f"relL2={overall['rel_l2']:.4f} rmse={overall['rmse']:.4f} "
        f"| long_R2={cat_stats['long']['r2']:.4f} typo_R2={cat_stats['typography']['r2']:.4f} "
        f"brand_R2={cat_stats['unseen_brand']['r2']:.4f} irish_R2={cat_stats['irish']['r2']:.4f} "
        f"multi_R2={cat_stats['multilingual']['r2']:.4f}",
        flush=True,
    )
    return {"overall": overall, "by_category": cat_stats}


def save_embeds(out_dir, tag, heldout_records, pred_list):
    bin_path = out_dir / f"{tag}_embeds.bf16.bin"
    meta_path = out_dir / f"{tag}_manifest.json"
    recs = []
    off = 0
    with open(bin_path, "wb") as f:
        for r, pred in zip(heldout_records, pred_list):
            emb = pred.to(torch.bfloat16).contiguous()
            raw = emb.view(torch.uint16).numpy().tobytes()
            f.write(raw)
            recs.append({
                "id": r["id"],
                "category": r["category"],
                "split": r["split"],
                "prompt": r["prompt"],
                "rows": int(emb.shape[0]),
                "cols": int(emb.shape[1]),
                "offset": off,
                "nbytes": len(raw),
            })
            off += len(raw)
    meta_path.write_text(json.dumps({"tag": tag, "prompts": recs}), encoding="utf-8")
    print(f"  saved {tag} -> {bin_path} ({off/1e6:.1f} MB)", flush=True)


class SeqConnector(nn.Module):
    """Compact bidirectional sequence connector (Stage C) on top of Stage A ridge output.
    Zero target embedding table dependency.
    """
    def __init__(self, in_dim=6144, d=4096, rank=1024, n_layers=2, n_heads=8):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, rank)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=rank, nhead=n_heads, dim_feedforward=rank * 2,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.out_proj = nn.Linear(rank, d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x_raw, y_base):
        # x_raw: [B, S, in_dim], y_base: [B, S, d]
        h = self.enc(self.in_proj(x_raw))
        return y_base + self.out_proj(h)


def train_seq_connector(calib_recs, x_key, W_base, b_base, device="cuda", epochs=40):
    in_dim = calib_recs[0][x_key].shape[1]
    model = SeqConnector(in_dim=in_dim, d=4096, rank=512, n_layers=2, n_heads=8).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[r2_seq_conn] params={n_params/1e6:.2f}M epochs={epochs}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Wb = W_base.to(device)
    bb = b_base.to(device)
    items = []
    for r in calib_recs:
        xr = r[x_key].to(device)
        yb = (xr @ Wb + bb)
        yt = r["y"].to(device)
        items.append((xr.unsqueeze(0), yb.unsqueeze(0), yt.unsqueeze(0)))
    rng = np.random.default_rng(42)
    t0 = time.time()
    for ep in range(epochs):
        order = rng.permutation(len(items))
        loss_sum = 0.0
        for idx in order:
            xr, yb, yt = items[idx]
            pred = model(xr, yb)
            loss = ((pred - yt) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  [r2_seq_conn] ep {ep+1}/{epochs} mse={loss_sum/len(items):.4f} ({time.time()-t0:.1f}s)", flush=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen4-dir", required=True)
    ap.add_argument("--bf16-manifest", required=True)
    ap.add_argument("--bf16-bin", required=True)
    ap.add_argument("--int8-manifest", required=True)
    ap.add_argument("--int8-bin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-seq", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    q4_dir = Path(args.qwen4_dir)
    q4_meta = json.loads((q4_dir / "qwen4_manifest.json").read_text(encoding="utf-8"))
    q4_mm = np.memmap(q4_dir / "qwen4_taps.bf16.bin", dtype=np.uint16, mode="r")

    bf_meta = json.loads(Path(args.bf16_manifest).read_text(encoding="utf-8"))
    bf_mm = np.memmap(args.bf16_bin, dtype=np.uint16, mode="r")

    i8_meta = json.loads(Path(args.int8_manifest).read_text(encoding="utf-8"))
    i8_mm = np.memmap(args.int8_bin, dtype=np.uint16, mode="r")

    q4_by_id = {p["id"]: p for p in q4_meta["prompts"]}
    i8_by_id = {p["id"]: p for p in i8_meta["prompts"]}

    print(f"Loaded Qwen4 faf_meta: {json.dumps(q4_meta.get('faf_meta', {}), indent=2)[:400]}", flush=True)

    records = []
    align_stats = defaultdict(list)
    for br in bf_meta["prompts"]:
        pid = br["id"]
        qr = q4_by_id[pid]
        ir = i8_by_id[pid]

        y = load_bf16_slice(bf_mm, br["offset"], br["rows"], br["cols"])
        y_i8 = load_bf16_slice(i8_mm, ir["offset"], ir["rows"], ir["cols"])

        # Kept target/source byte spans (after dropping system turn)
        t_spans = br["byte_spans"][br["keep_start"]:]
        s_spans = qr["byte_spans"][qr["keep_start"]:]
        ks = qr["keep_start"]
        assert len(t_spans) == y.shape[0], f"{pid}: {len(t_spans)} vs {y.shape[0]}"
        W_al, exact_f, cov_f = align_prompt_spans(t_spans, s_spans)
        align_stats[br["category"]].append((exact_f, cov_f))
        Wt = torch.from_numpy(W_al)

        # Load Qwen4 taps (kept slice only)
        def get_tap(name):
            ti = qr["taps"][name]
            full = load_bf16_slice(q4_mm, ti["offset"], ti["rows"], ti["cols"])
            return full[ks:]

        t8 = Wt @ get_tap("L8.attn_in")
        t16 = Wt @ get_tap("L16.attn_in")
        t39 = Wt @ get_tap("L39.attn_in")
        o7 = Wt @ get_tap("L7.out")
        o15 = Wt @ get_tap("L15.out")
        o38 = Wt @ get_tap("L38.out")
        fm = Wt @ get_tap("final_mixed")

        # Primary source token id (argmax weight) for Stage B lexical residual
        src_ids_kept = qr["token_ids"][ks:]
        primary_src = [src_ids_kept[int(np.argmax(W_al[r]))] for r in range(W_al.shape[0])]

        records.append({
            "id": pid,
            "category": br["category"],
            "split": br["split"],
            "prompt": br["prompt"],
            "y": y,
            "y_i8": y_i8,
            "t8": t8, "t16": t16, "t39": t39,
            "o7": o7, "o15": o15, "o38": o38,
            "fm": fm,
            "primary_src": primary_src,
        })

    print("\n=== UTF-8 Byte-Span Alignment (Qwen4 248k -> Qwen3-VL 151k) ===", flush=True)
    for cat in sorted(align_stats):
        ef = np.mean([x[0] for x in align_stats[cat]])
        cf = np.mean([x[1] for x in align_stats[cat]])
        print(f"  {cat:14s}: exact_1to1={ef*100:5.1f}%  covered={cf*100:5.1f}%", flush=True)

    calib = [r for r in records if r["split"] == "calib"]
    heldout = [r for r in records if r["split"] == "heldout"]

    # Per-tap RMS normalization computed strictly on calib (fixes scale imbalance across L8/L16/L39!)
    tap_names = ["t8", "t16", "t39", "o7", "o15", "o38", "fm"]
    print("\n=== Qwen4 Tap RMS Norms (calib) ===", flush=True)
    tap_rms = {}
    for tn in tap_names:
        mat = torch.cat([r[tn] for r in calib], dim=0)
        rms = float(torch.sqrt((mat ** 2).mean()).item())
        tap_rms[tn] = max(rms, 1e-6)
        print(f"  {tn:4s}: shape_d={mat.shape[1]:5d}  rms={rms:8.3f}  abs_max={mat.abs().max().item():9.2f}", flush=True)
    y_rms = float(torch.sqrt((torch.cat([r["y"] for r in calib], dim=0) ** 2).mean()).item())
    print(f"  tgt : shape_d= 4096  rms={y_rms:8.3f}", flush=True)

    for r in records:
        r["x_mixed"] = torch.cat([r["t8"] / tap_rms["t8"], r["t16"] / tap_rms["t16"], r["t39"] / tap_rms["t39"]], dim=-1)
        r["x_final"] = r["fm"] / tap_rms["fm"]
        r["x_4stream"] = torch.cat([r["o7"] / tap_rms["o7"], r["o15"] / tap_rms["o15"], r["o38"] / tap_rms["o38"]], dim=-1)
        r["x_all"] = torch.cat([r["x_mixed"], r["x_4stream"], r["x_final"]], dim=-1)
    print(f"\nSplit: calib={len(calib)} prompts ({sum(r['y'].shape[0] for r in calib)} tokens), "
          f"heldout={len(heldout)} prompts ({sum(r['y'].shape[0] for r in heldout)} tokens)\n", flush=True)

    summary = {"faf_meta": q4_meta.get("faf_meta", {}), "arms": {}}
    Y_cal = torch.cat([r["y"] for r in calib], dim=0)

    # Save native_bf16 heldout slice (exact replay control)
    save_embeds(out_dir, "native_bf16", heldout, [r["y"] for r in heldout])
    # Save native_int8 heldout slice
    summary["arms"]["native_int8"] = eval_per_prompt(heldout, [r["y_i8"] for r in heldout], "native_int8")
    save_embeds(out_dir, "native_int8", heldout, [r["y_i8"] for r in heldout])

    # Ridge sweep helper (5-fold CV inside calib to pick lambda cleanly!)
    def fit_and_eval_ridge(arm_name, x_key, lams):
        X_cal = torch.cat([r[x_key] for r in calib], dim=0)
        # 5-fold prompt-level CV on calib
        n = len(calib)
        best_lam, best_r2 = lams[0], -1e9
        for lam in lams:
            val_preds, val_tgts = [], []
            for fold in range(5):
                tr_idx = [i for i in range(n) if i % 5 != fold]
                va_idx = [i for i in range(n) if i % 5 == fold]
                Xtr = torch.cat([calib[i][x_key] for i in tr_idx], dim=0)
                Ytr = torch.cat([calib[i]["y"] for i in tr_idx], dim=0)
                W, b = fit_ridge(Xtr, Ytr, lam, device=args.device)
                for i in va_idx:
                    val_preds.append(apply_affine(calib[i][x_key], W, b))
                    val_tgts.append(calib[i]["y"])
            m = compute_metrics(torch.cat(val_preds, 0), torch.cat(val_tgts, 0))
            print(f"  CV {arm_name} lam={lam:.0e}: r2={m['r2']:.4f} cos={m['cos']:.4f}", flush=True)
            if m["r2"] > best_r2:
                best_r2 = m["r2"]
                best_lam = lam
        print(f"  -> {arm_name} selected lam={best_lam:.0e} (CV R2={best_r2:.4f})", flush=True)
        W, b = fit_ridge(X_cal, Y_cal, best_lam, device=args.device)
        preds = [apply_affine(r[x_key], W, b) for r in heldout]
        stats = eval_per_prompt(heldout, preds, arm_name)
        stats["lambda"] = best_lam
        stats["cv_r2"] = best_r2
        summary["arms"][arm_name] = stats
        save_embeds(out_dir, arm_name, heldout, preds)
        return W, b, preds

    # Arm 4: R1-mixed (L8, L16, L39 attn_in, per-tap RMS normalized)
    W_mix, b_mix, preds_mix = fit_and_eval_ridge("r1_mixed", "x_mixed", [1e2, 3e2, 1e3, 3e3, 1e4, 3e4])

    # Arm 4b: R1-final_mixed (final_mixed only)
    fit_and_eval_ridge("r1_final_mixed", "x_final", [1e1, 3e1, 1e2, 3e2, 1e3, 3e3])

    # Arm 5: R1-4stream (L7, L15, L38 raw 4-stream out, per-tap RMS normalized)
    W_4s, b_4s, preds_4s = fit_and_eval_ridge("r1_4stream", "x_4stream", [1e3, 3e3, 1e4, 3e4, 1e5, 3e5])

    # Arm 5b: R1-all (all 7 taps normalized)
    W_all, b_all, preds_all = fit_and_eval_ridge("r1_all", "x_all", [1e3, 3e3, 1e4, 3e4, 1e5, 3e5])

    # Arm 6a: Stage B — r1_4stream + damped per-token-ID residual (best linear base!)
    res_sum = defaultdict(lambda: torch.zeros(4096, dtype=torch.float64))
    res_cnt = defaultdict(int)
    for r in calib:
        res = r["y"].double() - apply_affine(r["x_4stream"], W_4s, b_4s).double()
        for t_idx, sid in enumerate(r["primary_src"]):
            res_sum[sid] += res[t_idx]
            res_cnt[sid] += 1
    shrink = 2.0
    lex_corr = {sid: (res_sum[sid] / (res_cnt[sid] + shrink)).float() for sid in res_sum}
    lex_preds = []
    seen_tok, tot_tok = 0, 0
    for r, p0 in zip(heldout, preds_4s):
        p = p0.clone()
        for t_idx, sid in enumerate(r["primary_src"]):
            tot_tok += 1
            if sid in lex_corr:
                p[t_idx] += lex_corr[sid]
                seen_tok += 1
        lex_preds.append(p)
    stats_lex = eval_per_prompt(heldout, lex_preds, "r1_4stream_lex")
    stats_lex["heldout_vocab_hit_rate"] = seen_tok / max(1, tot_tok)
    print(f"  r1_4stream_lex heldout token hit rate: {stats_lex['heldout_vocab_hit_rate']*100:.1f}%", flush=True)
    summary["arms"]["r1_4stream_lex"] = stats_lex
    save_embeds(out_dir, "r1_4stream_lex", heldout, lex_preds)

    # Arm 6b: Stage C — compact bidirectional sequence connector (if requested)
    if args.train_seq:
        conn = train_seq_connector(calib, "x_mixed", W_mix, b_mix, device=args.device, epochs=40)
        seq_preds = []
        with torch.no_grad():
            Wb, bb = W_mix.to(args.device), b_mix.to(args.device)
            for r in heldout:
                xr = r["x_mixed"].to(args.device).unsqueeze(0)
                yb = (xr @ Wb + bb)
                seq_preds.append(conn(xr, yb).squeeze(0).cpu())
        summary["arms"]["r2_seq_conn"] = eval_per_prompt(heldout, seq_preds, "r2_seq_conn")
        save_embeds(out_dir, "r2_seq_conn", heldout, seq_preds)

    (out_dir / "rep_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote representation metrics -> {out_dir / 'rep_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
