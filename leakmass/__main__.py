"""leakmass command line.

  python -m leakmass mask   --vocab vocab.hex --out mask.bin
  python -m leakmass gen    --base-url http://127.0.0.1:8080 --prompts prompts.json --langs vi,ja,de --n 2 --out answers.jsonl
  python -m leakmass detect answers.jsonl
  python -m leakmass report --answers answers.jsonl --ref BF16 scores/BF16.tsv scores/Q4_K_M.tsv ...
"""
import argparse
import collections
import csv
import json
import math
import os
import random
import sys
import urllib.request

from . import scripts
from .detect import detect


def _post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def cmd_mask(a):
    with open(a.vocab) as f:
        mask = scripts.build_mask(f)
    with open(a.out, "wb") as f:
        f.write(mask)
    counts = collections.Counter(mask)
    print(f"{len(mask)} tokens -> {a.out}")
    for c, n in sorted(counts.items()):
        print(f"  {scripts.NAMES[c]:12s} {n:7d}")


def cmd_gen(a):
    """Sample answers from a llama-server and store the exact chat-templated prompt next to each."""
    from concurrent.futures import ThreadPoolExecutor
    P = json.load(open(a.prompts))
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out) if l.strip()}
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    jobs = []
    for lang in a.langs.split(","):
        for topic, prompt in P["languages"][lang].items():
            msgs = [{"role": "user", "content": prompt}]
            tmpl = _post(a.base_url + "/apply-template", {"messages": msgs, **extra})["prompt"]
            for k in range(a.n):
                rid = f"{lang}.{topic}.{a.seed + k}"
                if rid not in done:
                    jobs.append((rid, lang, topic, prompt, msgs, tmpl, a.seed + k))

    def run(job):
        rid, lang, topic, prompt, msgs, tmpl, seed = job
        kind = "short" if topic.startswith("s") else "long"
        body = {"messages": msgs, "max_tokens": P["max_tokens"][kind], "seed": seed,
                "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                "presence_penalty": a.presence_penalty, "cache_prompt": False, **extra}
        r = _post(a.base_url + "/v1/chat/completions", body)
        ans = r["choices"][0]["message"]["content"] or ""
        return {"id": rid, "lang": lang, "topic": topic, "seed": seed, "prompt": tmpl, "user": prompt,
                "answer": ans, "finish": r["choices"][0].get("finish_reason"), "model": a.name,
                "sampling": {k2: body[k2] for k2 in ("temperature", "top_p", "top_k", "presence_penalty")},
                "detect": detect(ans, lang, prompt)}

    with open(a.out, "a") as out, ThreadPoolExecutor(a.parallel) as ex:
        for rec in ex.map(run, jobs):
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            d = rec["detect"]
            flag = "LEAK " + ",".join(d["script"][:5] + d["latin"][:5] + d["english"][:5] + d["nonvi"][:5]) if d["leak"] else "ok"
            print(f"{rec['id']:24s} {len(rec['answer']):5d} chars  {flag}", flush=True)


def cmd_detect(a):
    by = collections.defaultdict(lambda: [0, 0])
    for line in open(a.answers):
        r = json.loads(line)
        d = detect(r["answer"], r["lang"], r.get("user", ""))
        by[(r.get("model", "?"), r["lang"])][0] += d["leak"]
        by[(r.get("model", "?"), r["lang"])][1] += 1
        if a.show and d["leak"]:
            print(r["id"], d["script"][:8], d["latin"][:8], d["english"][:8], d["nonvi"][:8])
    for (m, lang), (k, n) in sorted(by.items()):
        print(f"{m:20s} {lang:8s} {k:4d}/{n:<4d} {100*k/n:5.1f}%")


def _load_scores(path):
    rows = collections.defaultdict(list)
    with open(path) as f:
        rd = csv.reader(f, delimiter="\t")
        head = next(rd)
        mcols = [i for i, h in enumerate(head) if h.startswith("mass_")]
        for r in rd:
            rows[r[0]].append((float(r[3]), int(r[4]), [float(r[i]) for i in mcols]))
    return rows


def _per_answer(rows, lang):
    """Per answer: mean foreign-script mass, mean latin-leak mass, expected leaking tokens per 1000, mean NLL."""
    fc, lc = scripts.foreign_classes(lang), scripts.latin_leak_classes(lang)
    f = [sum(m[c] for c in fc if c < len(m)) for _, _, m in rows]
    l = [sum(m[c] for c in lc if c < len(m)) for _, _, m in rows]
    n = len(rows)
    return {"script": sum(f) / n, "latin": sum(l) / n, "any": (sum(f) + sum(l)) / n,
            "p01": sum(1 for x, y in zip(f, l) if x + y > 0.01) / n,
            "nll": -sum(lp for lp, _, _ in rows) / n, "n": n}


def _boot_ci(diffs, B=2000, seed=0):
    rnd = random.Random(seed)
    k = len(diffs)
    ms = sorted(sum(diffs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B)]


def cmd_report(a):
    meta = {}
    for line in open(a.answers):
        r = json.loads(line)
        if a.clean_only and detect(r["answer"], r["lang"], r.get("user", ""))["leak"]:
            continue
        meta[r["id"]] = r["lang"]
    models = collections.OrderedDict()
    for p in a.scores:
        name = os.path.splitext(os.path.basename(p))[0]
        rows = _load_scores(p)
        models[name] = {i: _per_answer(v, meta[i]) for i, v in rows.items() if i in meta}
    ref = a.ref or next(iter(models))
    ids = sorted(set.intersection(*(set(m) for m in models.values())))
    langs = sorted({meta[i] for i in ids})
    metric = a.metric
    print(f"metric: {metric} (mean per answer token; x1000 = expected leaking tokens per 1000 at temperature 1)")
    print(f"{len(ids)} answers in common, reference {ref}\n")
    head = f"{'model':22s}" + "".join(f"{l:>9s}" for l in langs) + f"{'all':>9s}  {'diff vs ref [95% CI]':>28s}  {'NLL':>6s}"
    print(head)
    out = {}
    for name, m in models.items():
        cells = []
        for l in langs:
            v = [m[i][metric] for i in ids if meta[i] == l]
            cells.append(1000 * sum(v) / len(v))
        allv = 1000 * sum(m[i][metric] for i in ids) / len(ids)
        d = [1000 * (m[i][metric] - models[ref][i][metric]) for i in ids]
        lo, hi = _boot_ci(d)
        nll = sum(m[i]["nll"] for i in ids) / len(ids)
        print(f"{name:22s}" + "".join(f"{c:9.2f}" for c in cells) + f"{allv:9.2f}  {sum(d)/len(d):+8.2f} [{lo:+7.2f},{hi:+7.2f}]  {nll:6.3f}")
        out[name] = {"by_lang": dict(zip(langs, cells)), "all": allv, "diff": sum(d) / len(d), "ci": [lo, hi], "nll": nll}
    if a.json:
        json.dump({"metric": metric, "ref": ref, "n_answers": len(ids), "models": out}, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(prog="leakmass")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mask"); p.add_argument("--vocab", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("gen")
    p.add_argument("--base-url", default="http://127.0.0.1:8080"); p.add_argument("--prompts", required=True)
    p.add_argument("--langs", required=True); p.add_argument("--n", type=int, default=2)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--out", required=True)
    p.add_argument("--name", default="model")
    p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20); p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--parallel", type=int, default=4, help="requests in flight; start llama-server with -np at least this")
    p = sub.add_parser("detect"); p.add_argument("answers"); p.add_argument("--show", action="store_true")
    p = sub.add_parser("report"); p.add_argument("scores", nargs="+"); p.add_argument("--answers", required=True)
    p.add_argument("--ref"); p.add_argument("--metric", default="any", choices=["any", "script", "latin", "p01", "nll"])
    p.add_argument("--json"); p.add_argument("--clean-only", action="store_true", help="score only answers the detector calls clean")
    a = ap.parse_args()
    {"mask": cmd_mask, "gen": cmd_gen, "detect": cmd_detect, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
