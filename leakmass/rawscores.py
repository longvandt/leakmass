"""Read .lms files written by the C++ scorer and turn them into per-answer metrics.

Everything the report shows is computed here from the raw records, so a metric can be added or changed after a
run without scoring again.
"""
import struct

import numpy as np

from .scripts import CLASSES, LATIN_ANY, control_classes, leak_classes


def read_lms(path):
    """-> dict id -> dict(token, logp, rank, mass[n_tok, n_classes], top_id[n_tok, K], top_lp[n_tok, K])"""
    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"LMS2":
            raise ValueError(f"{path}: not a leakmass score file")
        n_cls, K, n_vocab = struct.unpack("<iii", f.read(12))
        dt = np.dtype([("token", "<i4"), ("logp", "<f4"), ("rank", "<i4"), ("mass", "<f4", (n_cls,)),
                       ("top_id", "<i4", (K,)), ("top_lp", "<f4", (K,))])
        while True:
            h = f.read(4)
            if not h:
                break
            (ln,) = struct.unpack("<i", h)
            rid = f.read(ln).decode()
            (n,) = struct.unpack("<i", f.read(4))
            rec = np.frombuffer(f.read(dt.itemsize * n), dtype=dt, count=n)
            mass = np.zeros((n, len(CLASSES)), np.float32)
            mass[:, :n_cls] = rec["mass"]
            out[rid] = {"token": rec["token"], "logp": rec["logp"], "rank": rec["rank"], "mass": mass,
                        "top_id": rec["top_id"], "top_lp": rec["top_lp"]}
    return out


def sampler_probs(top_lp, temperature=0.7, top_k=20, top_p=0.8, min_p=0.0, order="llama"):
    """Probabilities after the sampler, for each row of top_lp (sorted, descending). Returns an array like top_lp.

    order="llama": llama.cpp's default chain: top-k, top-p, min-p on the untempered distribution, then temperature.
    order="temp_first": temperature first, then top-k and top-p (vLLM, SGLang, Transformers).
    """
    lp = top_lp.astype(np.float64)
    n, K = lp.shape
    k = min(top_k, K) if top_k > 0 else K
    keep = np.zeros_like(lp, dtype=bool)
    keep[:, :k] = True
    base = lp / temperature if order == "temp_first" else lp
    p = np.exp(base - base.max(1, keepdims=True)) * keep
    p /= p.sum(1, keepdims=True)
    if top_p < 1.0:
        cum = np.cumsum(p, 1)
        prev = cum - p
        keep &= prev < top_p  # keep tokens until the cumulative probability reaches top_p, the crossing one included
    if min_p > 0:
        keep &= p >= min_p * p[:, :1]
    final = np.exp(lp / temperature - (lp / temperature).max(1, keepdims=True)) * keep
    return final / final.sum(1, keepdims=True)


def answer_metrics(rec, lang, mask, latin_end, sampler):
    """Per-answer numbers from one answer's records.

    mask: np.uint8 class per token id; latin_end: bool per token id (token ends in an ASCII letter).
    Latin classes are not counted right after a token that ends in an ASCII letter (a word may continue).
    Only the leak-free part of the reference is used: positions up to and including the first token that is itself a
    leak. After a leak the context is contaminated (inside a Chinese phrase the next character is Chinese).
    The share of leaking answers is then 1 - (1 - h)^L, with h the per-token hazard on the clean part and L the
    length of the whole answer.
    """
    leak = np.array(sorted(leak_classes(lang)))
    ctrl = np.array(sorted(control_classes(lang)))
    lat = np.array(sorted(LATIN_ANY))
    tok = rec["token"]
    prev_latin = np.zeros(len(tok), bool)
    prev_latin[1:] = latin_end[tok[:-1]]
    act_cls = mask[tok]
    act_leak = np.isin(act_cls, leak) & ~(prev_latin & np.isin(act_cls, lat))
    L = len(tok)
    end = int(np.argmax(act_leak)) + 1 if act_leak.any() else L
    sl = slice(0, end)
    m = rec["mass"][sl]
    pl = prev_latin[sl]
    leak_lat = np.intersect1d(leak, lat)
    leak_mass = m[:, leak].sum(1) - np.where(pl, m[:, leak_lat].sum(1), 0.0)
    ctrl_mass = m[:, ctrl].sum(1)
    p_act = np.exp(rec["logp"][sl].astype(np.float64))
    # after the sampler, from the top-K tokens
    ps = sampler_probs(rec["top_lp"][sl], **sampler)
    cls = mask[rec["top_id"][sl]]
    is_leak = np.isin(cls, leak) & ~(pl[:, None] & np.isin(cls, lat))
    p_leak_s = np.clip((ps * is_leak).sum(1), 0, 1 - 1e-12)
    p_ctrl_s = np.clip((ps * np.isin(cls, ctrl)).sum(1), 0, 1 - 1e-12)
    h_leak = float(np.log1p(-p_leak_s).mean())
    h_ctrl = float(np.log1p(-p_ctrl_s).mean())
    return {
        "n": L, "n_clean": end, "has_leak": bool(act_leak.any()),
        "leak_t1": float(leak_mass.mean()),                       # mean leak mass per token, raw distribution
        "ctrl_t1": float(ctrl_mass.mean()),                       # same for the control scripts
        "wrong_t1": float((1 - p_act).mean()),                    # mass off the reference token
        "leak_share": float(leak_mass.sum() / max(1e-12, (1 - p_act).sum())),
        "leak_s": float(p_leak_s.mean()),                         # per token, after the sampler
        "ctrl_s": float(p_ctrl_s.mean()),
        "p_answer": float(1 - np.exp(L * h_leak)),                # P(>= 1 leak in an answer of this length)
        "p_answer_ctrl": float(1 - np.exp(L * h_ctrl)),
        "nll": float(-rec["logp"][sl].mean()),
        "top1": float((rec["rank"][sl] == 0).mean()),
    }
