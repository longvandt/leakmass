"""leakmass command line.

  python -m leakmass mask     --vocab vocab.hex --out mask.bin
  python -m leakmass gen      --base-url http://127.0.0.1:8080 --prompts prompts/prompts.json --langs de,ja --n 2 \
                              --name BF16+BF16 --out answers/BF16+BF16.jsonl [--think]
  python -m leakmass detect   answers/*.jsonl
  python -m leakmass report   --answers answers/all.jsonl --vocab vocab.hex --mask mask.bin --ref BF16+BF16 scores/*.lms
  python -m leakmass validate --answers answers/all.jsonl --vocab vocab.hex --mask mask.bin --scores scores \
                              --sampled answers/BF16+BF16.jsonl answers/UD-IQ2_XXS+IQ4_NL.jsonl ...
"""
import argparse
import collections
import json
import math
import os
import random
import urllib.request

import numpy as np

from . import scripts
from .detect import broken, detect
from .rawscores import answer_metrics, read_lms

METRICS = {
    "p_answer": "predicted share of answers with at least one leaking token, after the sampler (%)",
    "leak_s": "leak probability per token after the sampler (per 1000 tokens)",
    "leak_t1": "leak mass per token, raw distribution (per 1000 tokens)",
    "ctrl_t1": "control-script mass per token, raw distribution (per 1000 tokens)",
    "leak_ctrl": "leak mass / control mass, raw distribution (ratio)",
    "leak_share": "leak mass / mass off the reference token (%)",
    "nll": "mean negative log-likelihood of the reference text (nats)",
}
# Decision rule, fixed before the Qwen4 run (docs/analysis-plan.md). Margin in the metric's displayed unit.
MARGIN = {"p_answer": 2.0}


def verdict(diff, lo, hi, margin):
    """'no practical effect' only if the whole interval is inside +-margin; 'more'/'fewer' only if it is outside."""
    if lo > margin:
        return "more leaks"
    if hi < -margin:
        return "fewer leaks"
    if -margin <= lo and hi <= margin:
        return "no practical effect"
    return "inconclusive"


SCALE = {"p_answer": 100, "leak_s": 1000, "leak_t1": 1000, "ctrl_t1": 1000, "leak_ctrl": 1, "leak_share": 100, "nll": 1}


def _post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _read_jsonl(*paths):
    for p in paths:
        with open(p) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


# ---------------- mask ----------------
def cmd_mask(a):
    with open(a.vocab) as f:
        mask = scripts.build_mask(f)
    with open(a.out, "wb") as f:
        f.write(mask)
    counts = collections.Counter(mask)
    print(f"{len(mask)} tokens -> {a.out}")
    for c, n in sorted(counts.items()):
        print(f"  {scripts.CLASSES[c]:14s} {n:7d}")


def _load_vocab(vocab_path, mask_path):
    pieces = [bytes.fromhex(h.strip()) for h in open(vocab_path)]
    mask = np.frombuffer(open(mask_path, "rb").read(), np.uint8)
    latin_end = np.array([scripts.ends_in_latin_letter(p) for p in pieces])
    return mask, latin_end


# ---------------- gen ----------------
def cmd_gen(a):
    """Sample answers from a llama-server; store the exact chat-templated prompt next to each answer."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    P = json.load(open(a.prompts))
    for _ in range(900):  # wait for the server to load the model
        try:
            if urllib.request.urlopen(a.base_url + "/health", timeout=5).status == 200:
                break
        except Exception:
            pass
        time.sleep(2)
    done = set()
    if os.path.exists(a.out):
        done = {r["id"] for r in _read_jsonl(a.out)}
    kw = {"enable_thinking": bool(a.think)}
    jobs = []
    for lang in a.langs.split(","):
        for topic, prompt in P["languages"][lang].items():
            msgs = [{"role": "user", "content": prompt}]
            tmpl = _post(a.base_url + "/apply-template", {"messages": msgs, "chat_template_kwargs": kw})["prompt"]
            for k in range(a.n):
                rid = f"{a.name}{'/think' if a.think else ''}/{lang}.{topic}.{a.seed + k}"
                if rid not in done:
                    jobs.append((rid, lang, topic, prompt, msgs, tmpl, a.seed + k))

    def run(job):
        rid, lang, topic, prompt, msgs, tmpl, seed = job
        kind = "short" if topic.startswith("s") else "long"
        max_tokens = P["max_tokens"][kind] + (a.think_budget if a.think else 0)
        body = {"messages": msgs, "max_tokens": max_tokens, "seed": seed, "temperature": a.temperature,
                "top_p": a.top_p, "top_k": a.top_k, "min_p": a.min_p, "presence_penalty": a.presence_penalty,
                "cache_prompt": False, "chat_template_kwargs": kw}
        r = _post(a.base_url + "/v1/chat/completions", body)
        msg = r["choices"][0]["message"]
        ans = msg.get("content") or ""
        return {"id": rid, "set": a.name, "think": bool(a.think), "lang": lang, "topic": topic, "seed": seed,
                "prompt": tmpl, "user": prompt, "answer": ans, "reasoning": msg.get("reasoning_content") or "",
                "finish": r["choices"][0].get("finish_reason"),
                "sampling": {k2: body[k2] for k2 in ("temperature", "top_p", "top_k", "min_p", "presence_penalty")},
                "detect": detect(ans, lang, prompt)}

    with open(a.out, "a") as out, ThreadPoolExecutor(a.parallel) as ex:
        for rec in ex.map(run, jobs):
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            d = rec["detect"]
            flag = "LEAK " + ",".join(d["items"][:6]) if d["leak"] else "ok"
            print(f"{rec['id']:40s} {len(rec['answer']):5d} chars  {flag}", flush=True)


# ---------------- detect ----------------
def _wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def observed_rates(paths):
    """-> {(set, lang): [leaks, n]} with the current detector (not the one stored at generation time)."""
    by = collections.defaultdict(lambda: [0, 0, 0])
    for r in _read_jsonl(*paths):
        key = (r.get("set", "?") + ("/think" if r.get("think") else ""), r["lang"])
        if broken(r["answer"], r["lang"]):
            by[key][2] += 1
            continue
        by[key][0] += detect(r["answer"], r["lang"], r.get("user", ""))["leak"]
        by[key][1] += 1
    return by


def cmd_detect(a):
    by = observed_rates(a.answers)
    if a.show:
        for r in _read_jsonl(*a.answers):
            d = detect(r["answer"], r["lang"], r.get("user", ""))
            if d["leak"]:
                print(r["id"], d["kinds"], d["items"][:8])
    sets = sorted({s for s, _ in by})
    for s in sets:
        tot = [0, 0, 0]
        for (s2, lang), (k, n, b) in sorted(by.items()):
            if s2 == s:
                lo, hi = _wilson(k, n)
                print(f"{s:28s} {lang:8s} leak {k:4d}/{n:<4d} {100*k/max(1,n):5.1f}%  [{100*lo:4.1f}, {100*hi:4.1f}]  broken (left out) {b}")
                tot[0] += k; tot[1] += n; tot[2] += b
        print(f"{s:28s} {'all':8s} leak {tot[0]:4d}/{tot[1]:<4d} {100*tot[0]/max(1,tot[1]):5.1f}%  broken {tot[2]}\n")


# ---------------- report ----------------
def _config_name(path):
    return os.path.basename(path).rsplit(".", 1)[0]


def load_metrics(a, score_paths, quiet=False):
    meta, dropped = {}, collections.Counter()
    for r in _read_jsonl(*a.answers):
        why = broken(r["answer"], r["lang"])
        if why:
            dropped[(r["set"], why.split(" ")[0])] += 1
        else:
            meta[r["id"]] = r
    if dropped and not quiet:
        print("reference answers left out as broken (empty, looping or not in the asked language): " +
              ", ".join(f"{s} {w} {n}" for (s, w), n in sorted(dropped.items())) + "\n")
    mask, latin_end = _load_vocab(a.vocab, a.mask)
    sampler = {"temperature": a.temperature, "top_k": a.top_k, "top_p": a.top_p, "min_p": a.min_p, "order": a.order}
    out = collections.OrderedDict()
    for p in score_paths:
        raw = read_lms(p)
        m = {}
        for rid, rec in raw.items():
            if rid in meta:
                x = answer_metrics(rec, meta[rid]["lang"], mask, latin_end, sampler)
                x["leak_ctrl"] = x["leak_t1"] / max(1e-12, x["ctrl_t1"])
                m[rid] = x
        out[_config_name(p)] = m
    return meta, out


def _sign_test(diffs):
    pos = sum(d > 0 for d in diffs)
    neg = sum(d < 0 for d in diffs)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


def summarize(meta, models, ref, metric, ids=None, B=2000, seed=0):
    """Macro average over languages (English apart), paired against ref with a prompt-level bootstrap."""
    ids = sorted(set.intersection(*(set(m) for m in models.values())) if ids is None else ids)
    langs = [l for l in scripts.LANGS if any(meta[i]["lang"] == l for i in ids)]
    # cluster = prompt (language, topic); answers of all reference sets and seeds for that prompt go together
    clusters = collections.defaultdict(list)
    for i in ids:
        clusters[(meta[i]["lang"], meta[i]["topic"])].append(i)
    keys_by_lang = {l: [k for k in clusters if k[0] == l] for l in langs}
    s = SCALE[metric]

    def cval(m, k):
        return float(np.mean([m[i][metric] for i in clusters[k]]))

    def macro(vals):  # vals: cluster key -> value
        per = [np.mean([vals[k] for k in keys_by_lang[l]]) for l in langs if l != "en"]
        return float(np.mean(per))

    rnd = random.Random(seed)
    boot_keys = [{l: [rnd.choice(keys_by_lang[l]) for _ in keys_by_lang[l]] for l in langs} for _ in range(B)]
    res = collections.OrderedDict()
    refv = {k: cval(models[ref], k) for k in clusters}
    for name, m in models.items():
        v = {k: cval(m, k) for k in clusters}
        d = {k: v[k] - refv[k] for k in clusters}
        bs = sorted(np.mean([np.mean([d[k] for k in bk[l]]) for l in langs if l != "en"]) for bk in boot_keys)
        res[name] = {
            "by_lang": {l: s * float(np.mean([v[k] for k in keys_by_lang[l]])) for l in langs},
            "macro": s * macro(v),
            "diff": s * macro(d),
            "ci": [s * bs[int(0.025 * B)], s * bs[int(0.975 * B)]],
            "p_sign": _sign_test([d[k] for k in clusters if k[0] != "en"]) if name != ref else 1.0,
            "verdict": verdict(s * macro(d), s * bs[int(0.025 * B)], s * bs[int(0.975 * B)], MARGIN[metric])
            if metric in MARGIN and name != ref else "",
            "n_answers": len(ids), "n_prompts": len([k for k in clusters if k[0] != "en"]),
        }
    others = [n for n in res if n != ref]
    for n, p in zip(others, _holm([res[n]["p_sign"] for n in others])):
        res[n]["p_holm"] = p
    res[ref]["p_holm"] = 1.0
    return langs, res


def _table(langs, res, metric, ref):
    rule = (f" Verdict: margin +-{MARGIN[metric]} (fixed before the run, docs/analysis-plan.md)."
            if metric in MARGIN else " Descriptive only: no verdict is drawn from this metric.")
    lines = [f"**{METRICS[metric]}**, macro average over {len([l for l in langs if l != 'en'])} non-English "
             f"languages; difference vs `{ref}` with 95% interval (bootstrap over prompts), sign test over prompts "
             f"with Holm correction.{rule}", "",
             "| config | " + " | ".join(langs) + " | macro | vs ref [95% CI] | p (Holm) | verdict |",
             "|---" * (len(langs) + 5) + "|"]
    fmt = (lambda x: f"{x:.2f}") if SCALE[metric] != 1 or metric == "nll" else (lambda x: f"{x:.3f}")
    for n, r in res.items():
        lines.append(f"| {n} | " + " | ".join(fmt(r["by_lang"][l]) for l in langs) + f" | **{fmt(r['macro'])}** | "
                     f"{r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                     f"{'' if n == ref else ('%.3g' % r['p_holm'])} | {r.get('verdict', '')} |")
    return "\n".join(lines)


def cmd_report(a):
    meta, models = load_metrics(a, a.scores)
    ref = a.ref or next(iter(models))
    sets = sorted({meta[i]["set"] for m in models.values() for i in m})
    out = {"sampler": {"temperature": a.temperature, "top_k": a.top_k, "top_p": a.top_p, "min_p": a.min_p,
                       "order": a.order}, "ref": ref, "metrics": {}}
    md = []
    for metric in a.metrics.split(","):
        langs, res = summarize(meta, models, ref, metric)
        md.append(_table(langs, res, metric, ref))
        out["metrics"][metric] = {"all_sets": res}
        if len(sets) > 1:  # the same comparison on each reference set alone: a bias towards the generator shows here
            for st in sets:
                ids = [i for i in set.intersection(*(set(m) for m in models.values())) if meta[i]["set"] == st]
                n_prompts = len({(meta[i]["lang"], meta[i]["topic"]) for i in ids if meta[i]["lang"] != "en"})
                if n_prompts < 12:
                    md.append(f"\nOnly answers sampled from `{st}`: too few usable prompts ({n_prompts}) to compare.")
                    continue
                _, r2 = summarize(meta, models, ref, metric, ids=ids)
                out["metrics"][metric][st] = r2
                md.append(f"\nOnly answers sampled from `{st}` ({n_prompts} prompts): " + ", ".join(
                    f"{n} {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] {r.get('verdict', '')}".rstrip()
                    for n, r in r2.items() if n != ref))
        md.append("")
    text = "\n".join(md)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


# ---------------- validate ----------------
def cmd_validate(a):
    """Predicted share of leaking answers (teacher forcing) next to the share counted in sampled answers.

    Both leave out broken answers. The test that matters for the quant axis is the second table: within one
    language, does the predicted difference between a configuration and the reference match the counted one?
    """
    obs = observed_rates(a.sampled)
    cfgs = sorted({s for s, _ in obs if not s.endswith("/think")})
    paths = [os.path.join(a.scores, f"{c}.lms") for c in cfgs if os.path.exists(os.path.join(a.scores, f"{c}.lms"))]
    meta, models = load_metrics(a, paths)
    ref = a.ref if a.ref in models else next(iter(models))

    def pred(c, lang, own=None):
        v = [x["p_answer"] for i, x in models[c].items() if meta[i]["lang"] == lang
             and (own is None or (meta[i]["set"] == c) == own)]
        return 100 * float(np.mean(v)) if v else float("nan")

    rows = []
    print("| config | lang | counted [95% CI] (n, broken left out) | predicted, all reference texts | predicted, other generators only |")
    print("|---|---|---|---|---|")
    for c in cfgs:
        if c not in models:
            continue
        for lang in scripts.LANGS:
            if (c, lang) not in obs:
                continue
            k, n, b = obs[(c, lang)]
            lo, hi = _wilson(k, n)
            rate = 100 * k / max(1, n)
            pa, po = pred(c, lang), pred(c, lang, own=False)
            print(f"| {c} | {lang} | {rate:.1f}% [{100*lo:.1f}, {100*hi:.1f}] ({n}, {b}) | {pa:.1f}% | {po:.1f}% |")
            rows.append({"config": c, "lang": lang, "k": k, "n": n, "broken": b, "pred_all": pa, "pred_other": po})
    print(f"\nDifferences against {ref} within each language (counted vs predicted, percentage points):\n")
    print("| config | lang | counted diff | predicted diff |")
    print("|---|---|---|---|")
    dx, dy = [], []
    for c in cfgs:
        if c == ref or c not in models:
            continue
        for lang in scripts.LANGS:
            if (c, lang) in obs and (ref, lang) in obs:
                k1, n1, _ = obs[(c, lang)]
                k0, n0, _ = obs[(ref, lang)]
                od = 100 * (k1 / max(1, n1) - k0 / max(1, n0))
                pdiff = pred(c, lang) - pred(ref, lang)
                print(f"| {c} | {lang} | {od:+.1f} | {pdiff:+.1f} |")
                if not math.isnan(pdiff):
                    dx.append(pdiff); dy.append(od)
    if len(dx) > 2:
        r = float(np.corrcoef(dx, dy)[0, 1])
        print(f"\n{len(dx)} cells: correlation of predicted and counted differences r = {r:.2f}; "
              f"mean |predicted - counted| = {float(np.mean(np.abs(np.array(dx) - np.array(dy)))):.1f} points")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(prog="leakmass")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("mask"); p.add_argument("--vocab", required=True); p.add_argument("--out", required=True)

    p = sub.add_parser("gen")
    p.add_argument("--base-url", default="http://127.0.0.1:8080"); p.add_argument("--prompts", required=True)
    p.add_argument("--langs", required=True); p.add_argument("--n", type=int, default=2)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--out", required=True)
    p.add_argument("--name", required=True, help="configuration name, used as the answer-set name and id prefix")
    p.add_argument("--think", action="store_true"); p.add_argument("--think-budget", type=int, default=3000)
    p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20); p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--parallel", type=int, default=4, help="requests in flight; start llama-server with -np at least this")

    p = sub.add_parser("detect"); p.add_argument("answers", nargs="+"); p.add_argument("--show", action="store_true")

    for name in ("report", "validate"):
        p = sub.add_parser(name)
        p.add_argument("--answers", nargs="+", required=True, help="the answers that were scored")
        p.add_argument("--vocab", required=True); p.add_argument("--mask", required=True)
        p.add_argument("--temperature", type=float, default=0.7); p.add_argument("--top-k", type=int, default=20)
        p.add_argument("--top-p", type=float, default=0.8); p.add_argument("--min-p", type=float, default=0.0)
        p.add_argument("--order", default="llama", choices=["llama", "temp_first"])
        p.add_argument("--json")
        if name == "report":
            p.add_argument("scores", nargs="+"); p.add_argument("--ref")
            p.add_argument("--metrics", default="p_answer,leak_s,leak_t1,ctrl_t1,leak_ctrl,leak_share,nll")
            p.add_argument("--md")
        else:
            p.add_argument("--scores", required=True, help="directory with <config>.lms")
            p.add_argument("--sampled", nargs="+", required=True, help="answers sampled from the configs")
            p.add_argument("--ref", default="BF16+BF16")
    a = ap.parse_args()
    {"mask": cmd_mask, "gen": cmd_gen, "detect": cmd_detect, "report": cmd_report, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
