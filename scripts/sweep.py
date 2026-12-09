#!/usr/bin/env python3
"""Score fixed answers with every configuration of a plan, downloading and deleting GGUF files as it goes.

A configuration is TRUNK+TABLE: the quant of the main weights and the quant of the per-layer n-gram table
(`per_layer_token_embd`, Unsloth calls it engram), which llama.cpp lets you swap with --ple. In Unsloth's
Qwen4-35B-A3B repository the table is always the last shard of a quant; engram/ has extra table files.

  python scripts/sweep.py --plan plans/qwen4-35b-a3b.txt --answers out/answers.jsonl --mask out/mask.bin \
      --bin llama.cpp/build/bin --work /content/gguf --out out/scores
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

from huggingface_hub import HfApi, hf_hub_download

def shipped_table(trunk):
    """The table file Unsloth ships with a quant (engram/README.md of the repository)."""
    if trunk == "BF16":
        return "BF16"
    if trunk in ("Q8_0", "UD-Q8_K_XL") or trunk.startswith("UD-Q6_K"):
        return "Q8_0"
    if trunk.startswith("UD-Q5"):
        return "Q5_1"
    return "IQ4_NL"


def parse(cfg):
    trunk, table = cfg.split("+")
    return trunk, shipped_table(trunk) if table == "shipped" else table


ENGRAM_FILES = {  # table quant -> file in the repository (Q8_0 is the last shard of the Q8_0 quant)
    "IQ4_NL": "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
    "Q5_1": "engram/Qwen4-35B-A3B-engram-Q5_1.gguf_file",
    "BF16": "engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
    "Q8_0": "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
}


def trunk_files(files, quant):
    shards = sorted(f for f in files if f.startswith(quant + "/") and f.endswith(".gguf"))
    if not shards:
        raise SystemExit(f"no files for {quant}")
    return shards[:-1]  # the last shard holds only the table


def fetch(repo, rev, name, work):
    t = time.time()
    p = hf_hub_download(repo, name, revision=rev, local_dir=work)
    print(f"  got {name} ({os.path.getsize(p)/1e9:.1f} GB, {time.time()-t:.0f}s)", flush=True)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    ap.add_argument("--revision", default="252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c")
    ap.add_argument("--plan", required=True, help="file with one TRUNK+TABLE per line, # comments")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="", help="extra llama.cpp flags, e.g. '-ngl 99'")
    ap.add_argument("--topk", type=int, default=64, help="top tokens kept per position (>= the largest sampler top-k to recompute; llama.cpp default is 40)")
    ap.add_argument("--keep", default="", help="comma list of trunk or table quants not to delete after use")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    files = HfApi().list_repo_files(a.repo, revision=a.revision)
    plan = [l.split("#")[0].strip() for l in open(a.plan)]
    plan = ["+".join(parse(l)) for l in plan if l]
    keep = set(filter(None, a.keep.split(",")))
    # delete a file only when no later configuration needs it
    for k, cfg in enumerate(plan):
        trunk, table = cfg.split("+")
        out = os.path.join(a.out, f"{trunk}+{table}.lms")
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"[{k+1}/{len(plan)}] {cfg}: already scored", flush=True)
            continue
        print(f"[{k+1}/{len(plan)}] {cfg}", flush=True)
        shards = [fetch(a.repo, a.revision, f, a.work) for f in trunk_files(files, trunk)]
        ple = fetch(a.repo, a.revision, ENGRAM_FILES[table], a.work)
        cmd = [os.path.join(a.bin, "leakmass"), "--lm-in", a.answers, "--lm-mask", a.mask, "--lm-out", out + ".part", "--lm-topk", str(a.topk),
               "-m", shards[0], "--ple", ple, "-c", "4096"] + a.extra.split()
        t = time.time()
        log = open(out + ".log", "w")
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode:
            print(open(out + ".log").read()[-3000:])
            raise SystemExit(f"leakmass failed on {cfg}")
        os.replace(out + ".part", out)
        print(f"  scored in {time.time()-t:.0f}s -> {out}", flush=True)
        later = plan[k+1:]
        if trunk not in keep and not any(c.split("+")[0] == trunk for c in later):
            for s in shards:
                os.remove(s)
        if table not in keep and not any(c.split("+")[1] == table for c in later):
            os.remove(ple)
        print(f"  disk free {shutil.disk_usage(a.work).free/1e9:.0f} GB", flush=True)


if __name__ == "__main__":
    main()
