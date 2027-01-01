#!/usr/bin/env python3
"""Paired alternating full-pipeline benchmark harness for frozen faf_image_bridge binaries.

Follows strict measurement protocol:
  - Runs inside strixhalo3 builder container with pinned packs, prompt, seed, steps=8, res=1024.
  - Includes the REAL Qwen3-VL-8B encoder (--on-demand-encoder) in every full timing!
  - Collects 1 cold + 1 warmup + n=5 paired warm runs per binary in alternating order.
  - Separates repeated prompt vs changed prompt suites.
  - Samples AMD Strix Halo gpu_metrics / hwmon edge temp + clocks strictly for throttling diagnostics.
  - Zero profiling flags / zero tensor dumps in timing runs.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import struct
import subprocess
import threading
import time
from pathlib import Path

GPU_METRICS = Path("/sys/class/drm/card1/device/gpu_metrics")
HWMON_TEMP = Path("/sys/class/drm/card1/device/hwmon/hwmon2/temp1_input")
PERF_LEVEL = Path("/sys/class/drm/card1/device/power_dpm_force_performance_level")


def read_gpu_metrics_v3() -> dict:
    out = {}
    if HWMON_TEMP.exists():
        try:
            out["edge_temp_c"] = int(HWMON_TEMP.read_text().strip()) / 1000.0
        except Exception:
            pass
    if GPU_METRICS.exists():
        try:
            b = GPU_METRICS.read_bytes()
            if len(b) >= 48:
                # header (len, fmt_rev, content_rev)
                slen, frev, crev = struct.unpack_from("<HBB", b, 0)
                out["fmt_rev"] = frev
                out["content_rev"] = crev
                # gpu_metrics_v3_0: temp_gfx(4), temp_soc(6), ..., average_socket_power(34? use rocm-smi fallback)
                t_gfx, t_soc = struct.unpack_from("<HH", b, 4)
                if 0 < t_gfx < 15000:
                    out["temp_gfx_c"] = t_gfx / 100.0
                if 0 < t_soc < 15000:
                    out["temp_soc_c"] = t_soc / 100.0
        except Exception:
            pass
    try:
        r = subprocess.run(["rocm-smi", "--showclocks", "--showtemp"],
                           capture_output=True, text=True, timeout=3)
        txt = r.stdout
        m = re.search(r"sclk clock level:\s*\d+:\s*\((\d+)Mhz\)", txt)
        if m:
            out["sclk_mhz"] = int(m.group(1))
        m = re.search(r"mclk clock level:\s*\d+:\s*\((\d+)Mhz\)", txt)
        if m:
            out["mclk_mhz"] = int(m.group(1))
        m = re.search(r"fclk clock level:\s*\d+:\s*\((\d+)Mhz\)", txt)
        if m:
            out["fclk_mhz"] = int(m.group(1))
        m = re.search(r"socclk clock level:\s*\d+:\s*\((\d+)Mhz\)", txt)
        if m:
            out["socclk_mhz"] = int(m.group(1))
    except Exception:
        pass
    return out


def wait_settled_idle(max_wait_s: float = 10.0):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        m = read_gpu_metrics_v3()
        if m.get("sclk_mhz", 0) <= 1000:
            break
        time.sleep(0.5)


def run_one(bin_name: str, prompt: str, seed: int, out_png: str, prefix_cache: bool = True,
            cache_mode: str = "none", cache_dir: str = "/faf/qwen-image-phase0/fixtures_faf/bench_cond_cache",
            png_level: int | None = None) -> dict:
    samples = []
    stop_ev = threading.Event()

    def sampler():
        while not stop_ev.is_set():
            s = read_gpu_metrics_v3()
            s["t"] = time.perf_counter()
            samples.append(s)
            time.sleep(0.5)

    wait_settled_idle(4.0)
    host_cache_dir = Path(cache_dir.replace("/faf/", "/home/abliter8/faf/"))
    if cache_mode == "miss" and host_cache_dir.exists():
        for f in host_cache_dir.glob("*.qic"):
            f.unlink()
    cmd = [
        "podman", "run", "--rm", "-u", "0", "--security-opt", "label=disable",
        "--device=/dev/kfd", "--device=/dev/dri", "--group-add=keep-groups",
        "-v", "/home/abliter8/faf:/faf",
        "ghcr.io/cheblan/fastasfuck-ci-runner:builder",
        f"/faf/qwen-image-phase0/{bin_name}",
        "--dit", "/faf/models/qwen-image-2.1/qwen_image_turbo_dit.faf",
        "--vae", "/faf/models/qwen-image-2.1/qwen_image_vae_dec.faf",
        "--encoder", "/faf/models/qwen-image-2.1/qwen3vl_text.faf",
        "--tokenizer", "/faf/models/qwen-image-2.1/src/tokenizer.json",
        "--on-demand-encoder",
        "--prompt", prompt,
        "--res", "1024", "--steps", "8", "--seed", str(seed),
        "--out", out_png,
    ]
    if cache_mode in ("miss", "hit"):
        cmd += ["--cond-cache-dir", cache_dir, "--cond-cache-max-mb", "256"]
    if png_level is not None:
        cmd += ["--png-level", str(png_level)]
    if not prefix_cache:
        cmd.append("--no-prefix-cache")

    thr = threading.Thread(target=sampler, daemon=True)
    thr.start()
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    stop_ev.set()
    thr.join(timeout=3.0)
    if res.returncode != 0:
        raise RuntimeError(f"{bin_name} failed ({res.returncode}): {res.stderr[-1500:]}")

    err = res.stderr
    rec = {"bin": bin_name, "cache_mode": cache_mode, "png_level": png_level, "wall_s": round(wall_s, 4), "seed": seed, "prefix_cache": prefix_cache}
    mc = re.search(r"cond_cache=(hit|miss).*?\(([\d.]+)\s*ms", err)
    ms = re.search(r"cond_cache=stored.*?\(([\d.]+)\s*ms", err)
    if mc:
        lookup_ms = float(mc.group(2))
        store_ms = float(ms.group(1)) if ms else 0.0
        rec["cond_cache_status"] = mc.group(1)
        rec["cond_cache_lookup_ms"] = lookup_ms
        rec["cond_cache_store_ms"] = store_ms
        rec["cond_cache_ms"] = round(lookup_ms + store_ms, 3)
        rec["cond_cache_s"] = round((lookup_ms + store_ms) / 1000.0, 4)
        if mc.group(1) == "hit":
            rec["enc_load_s"] = 0.0
            rec["enc_fwd_s"] = 0.0
    m = re.search(r"\(load ([\d.]+)s, fwd ([\d.]+)s\)", err)
    if m:
        rec["enc_load_s"] = float(m.group(1)); rec["enc_fwd_s"] = float(m.group(2))
    m = re.search(r"DiT \d+ steps .*? load ([\d.]+)s, run ([\d.]+)s", err)
    if m:
        rec["dit_load_s"] = float(m.group(1)); rec["dit_run_s"] = float(m.group(2))
    m = re.search(r"VAE load ([\d.]+)s, decode ([\d.]+)s, PNG save ([\d.]+)s", err)
    if m:
        rec["vae_load_s"] = float(m.group(1)); rec["vae_run_s"] = float(m.group(2)); rec["png_s"] = float(m.group(3))
    # Compute active stage sum (excluding container startup)
    if all(k in rec for k in ("enc_load_s", "enc_fwd_s", "dit_load_s", "dit_run_s", "vae_load_s", "vae_run_s", "png_s")):
        c_s = rec.get("cond_cache_s", 0.0)
        rec["proc_total_s"] = round(rec["enc_load_s"] + rec["enc_fwd_s"] + c_s + rec["dit_load_s"] + rec["dit_run_s"]
                                    + rec["vae_load_s"] + rec["vae_run_s"] + rec["png_s"], 4)
        rec["active_gen_s"] = round(rec["enc_fwd_s"] + c_s + rec["dit_run_s"] + rec["vae_run_s"] + rec["png_s"], 4)
    # Active steady clock and temperature sampling (throttling diagnostics only; power/energy cancelled)
    act = samples[4:-1] if len(samples) > 8 else samples
    for k in ("edge_temp_c", "temp_gfx_c", "temp_soc_c", "sclk_mhz", "mclk_mhz", "fclk_mhz", "socclk_mhz"):
        vals = [s[k] for s in act if k in s]
        if vals:
            rec[f"avg_{k}"] = round(statistics.mean(vals), 2)
            rec[f"max_{k}"] = round(max(vals), 2)
    return rec


def summarize(recs: list[dict], field: str) -> dict:
    vals = [r[field] for r in recs if field in r]
    if not vals:
        return {}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 3),
        "mean": round(statistics.mean(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "samples": [round(v, 3) for v in vals],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", nargs="+", default=["faf_image_bridge_opt6b", "faf_image_bridge_opt6d"])
    ap.add_argument("--cond-cache-dir", default="/faf/qwen-image-phase0/fixtures_faf/bench_cond_cache")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    # Each spec in --bins may be "binary", "binary:miss|hit|none", or "binary:miss|hit|none:l<0-9>".
    def parse_spec(s: str) -> tuple[str, str, int | None]:
        parts = s.split(":")
        b = parts[0]
        cm = parts[1] if len(parts) >= 2 and parts[1] else "none"
        pl = int(parts[2][1:]) if len(parts) >= 3 and parts[2].startswith("l") else None
        return b, cm, pl
    specs = args.bins

    prompt_fixed = (
        'Photorealistic editorial photograph of a weathered blue hexagonal Irish road signpost reading '
        '"Dún Laoghaire" bolted to a mossy wooden post against dramatic Atlantic storm clouds, natural overcast '
        'daylight, 50mm lens, shallow depth of field.'
    )
    changed_prompts = [
        'Vintage painted wooden harbour sign mounted on a stone pier reading "QUIET COVE HARBOR" in crisp serif capital letters with subtle salt-air weathering, soft morning sunlight.',
        'Warm evening photograph of a wooden noren curtain outside a Kyoto teahouse printed with the Japanese text "静かな茶屋" in crisp white brushwork, glowing paper lantern beside the sliding door.',
        'Clean overhead flat-lay photograph on a pale oak desk: exactly three hardcover books stacked on the left (red bottom, blue middle, green top), a white ceramic coffee cup centered to the right of the books, and a brass fountain pen lying diagonally below the cup.',
        'Close-up natural light studio portrait of an elderly Irish ceramicist holding a glazed stoneware mug with both hands, showing natural wrinkles, realistic skin texture, and anatomically correct five fingers on each hand.',
        'Isolated glassmorphic red circular emblem badge containing a crisp white plus symbol, centered on a completely transparent background with clean anti-aliased edges and zero drop-shadow box.',
    ]

    perf_lvl = PERF_LEVEL.read_text().strip() if PERF_LEVEL.exists() else "unknown"
    print(f"power_dpm_force_performance_level={perf_lvl}", flush=True)

    import hashlib
    bin_sha256 = {}
    for s in specs:
        b, _, _ = parse_spec(s)
        bp = Path("/home/abliter8/faf/qwen-image-phase0") / b
        if bp.exists():
            bin_sha256[b] = hashlib.sha256(bp.read_bytes()).hexdigest()
    report = {"power_profile": perf_lvl, "specs": specs, "bin_sha256": bin_sha256,
              "cold": {}, "warm_repeated": {}, "warm_changed": {}, "raw": []}

    # 1 cold + 1 warmup per spec (also primes cache for :hit specs!)
    for s in specs:
        b, cm, pl = parse_spec(s)
        print(f"[COLD] {s}", flush=True)
        r = run_one(b, prompt_fixed, 42, f"/faf/qwen-image-phase0/fixtures_faf/bench_{s.replace(':','_')}_cold.png",
                    cache_mode=cm, cache_dir=args.cond_cache_dir, png_level=pl)
        r["spec"] = s
        report["cold"][s] = r
        print(f"  wall={r['wall_s']}s proc={r.get('proc_total_s')}s active={r.get('active_gen_s')}s "
              f"enc={r.get('enc_load_s')}+{r.get('enc_fwd_s')}s cache={r.get('cond_cache_status')}/{r.get('cond_cache_ms')}ms "
              f"dit={r.get('dit_run_s')}s vae={r.get('vae_run_s')}s sclk={r.get('avg_sclk_mhz')}MHz "
              f"temp={r.get('max_edge_temp_c')}C", flush=True)

    # n=5 alternating paired warm runs — repeated prompt
    rep_by_spec = {s: [] for s in specs}
    for rd in range(args.rounds):
        order = specs if rd % 2 == 0 else list(reversed(specs))
        for s in order:
            b, cm, pl = parse_spec(s)
            r = run_one(b, prompt_fixed, 42, f"/faf/qwen-image-phase0/fixtures_faf/bench_{s.replace(':','_')}_rep.png",
                        cache_mode=cm, cache_dir=args.cond_cache_dir, png_level=pl)
            r["spec"] = s; r["phase"] = "warm_repeated"; r["round"] = rd
            rep_by_spec[s].append(r); report["raw"].append(r)
            print(f"[REP r{rd}] {s}: wall={r['wall_s']}s proc={r.get('proc_total_s')}s active={r.get('active_gen_s')}s "
                  f"enc={r.get('enc_load_s')}+{r.get('enc_fwd_s')}s c={r.get('cond_cache_ms')}ms "
                  f"dit={r.get('dit_run_s')}s vae={r.get('vae_run_s')}s png={r.get('png_s')}s "
                  f"sclk={r.get('avg_sclk_mhz')}MHz t={r.get('max_edge_temp_c')}C", flush=True)

    # n=3 alternating changed prompts per spec (for :hit specs, first run populates cache, not a hit!)
    chg_by_spec = {s: [] for s in specs}
    for rd in range(3):
        p = changed_prompts[rd]
        order = specs if rd % 2 == 0 else list(reversed(specs))
        for s in order:
            b, cm, pl = parse_spec(s)
            if cm == "hit":
                continue
            r = run_one(b, p, 1000 + rd, f"/faf/qwen-image-phase0/fixtures_faf/bench_{s.replace(':','_')}_chg.png",
                        cache_mode=cm, cache_dir=args.cond_cache_dir, png_level=pl)
            r["spec"] = s; r["phase"] = "warm_changed"; r["round"] = rd
            chg_by_spec[s].append(r); report["raw"].append(r)
            print(f"[CHG r{rd}] {s}: wall={r['wall_s']}s proc={r.get('proc_total_s')}s active={r.get('active_gen_s')}s "
                  f"dit={r.get('dit_run_s')}s vae={r.get('vae_run_s')}s", flush=True)

    print("\n=== SUMMARY (WARM REPEATED, n=5 ALTERNATING) ===", flush=True)
    for s in specs:
        s_act = summarize(rep_by_spec[s], "active_gen_s")
        s_prc = summarize(rep_by_spec[s], "proc_total_s")
        s_wal = summarize(rep_by_spec[s], "wall_s")
        s_dit = summarize(rep_by_spec[s], "dit_run_s")
        s_vae = summarize(rep_by_spec[s], "vae_run_s")
        s_png = summarize(rep_by_spec[s], "png_s")
        s_cc  = summarize(rep_by_spec[s], "cond_cache_ms")
        s_clk = summarize(rep_by_spec[s], "avg_sclk_mhz")
        s_tmp = summarize(rep_by_spec[s], "max_edge_temp_c")
        report["warm_repeated"][s] = {
            "active_gen_s": s_act, "proc_total_s": s_prc, "wall_s": s_wal,
            "dit_run_s": s_dit, "vae_run_s": s_vae, "png_s": s_png, "cond_cache_ms": s_cc,
            "avg_sclk_mhz": s_clk, "max_edge_temp_c": s_tmp,
        }
        if chg_by_spec[s]:
            report["warm_changed"][s] = {
                "active_gen_s": summarize(chg_by_spec[s], "active_gen_s"),
                "proc_total_s": summarize(chg_by_spec[s], "proc_total_s"),
                "wall_s": summarize(chg_by_spec[s], "wall_s"),
                "dit_run_s": summarize(chg_by_spec[s], "dit_run_s"),
                "vae_run_s": summarize(chg_by_spec[s], "vae_run_s"),
                "png_s": summarize(chg_by_spec[s], "png_s"),
                "cond_cache_ms": summarize(chg_by_spec[s], "cond_cache_ms"),
            }
        print(f"  {s}: active med={s_act['median']}s [{s_act['min']}..{s_act['max']}] | "
              f"proc med={s_prc['median']}s | wall med={s_wal['median']}s | "
              f"dit med={s_dit['median']}s | vae med={s_vae['median']}s | png med={s_png['median']}s | "
              f"cc med={s_cc.get('median')}ms | sclk med={s_clk.get('median')}MHz | temp max={s_tmp.get('max')}C", flush=True)

    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
