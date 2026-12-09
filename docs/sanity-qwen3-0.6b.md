# Sanity check on Qwen3-0.6B (not a finding)

Purpose: show that the pipeline runs end to end and what its output looks like. A 0.6B model says nothing about
Qwen4-35B-A3B, and the samples are far too small for any claim.

Setup: Unsloth's Qwen3-0.6B GGUF (BF16, Q8_0, Q4_K_M, Q2_K), llama.cpp `aa16847d`, CPU only, one run.
Reference texts: 72 answers sampled from BF16 (6 languages x 6 topics x 2 seeds) and 16 from Q2_K (generation on
CPU was stopped early); 14 left out as broken (most Q2_K "German" answers drift into Arabic). 32,039 tokens scored
per configuration. Model-card sampler (temperature 0.7, top-k 20, top-p 0.8, llama.cpp order).

What it shows about the method (with the classes of 2026-12-09 morning; the mask has changed since, numbers
below are from that version):

- Q8_0 is indistinguishable from BF16 on every metric; Q4_K_M raises leak mass and NLL a little.
- Q2_K raises control-script mass about 10x and leak mass about 1.6x. This does **not** show that Q2_K "only
  degrades uniformly": leak mass is a background plus a real pull, and the ratio can fall while the pull grows if
  the background grows faster. Control mass is descriptive only (see docs/analysis-plan.md).
- The primary metric could not separate even Q2_K from BF16 here (12 answers per language). The Qwen4 run uses
  about 1,200 reference answers; whether that is enough is part of what the smoke test and the run will show.

```
**predicted share of answers with at least one leaking token, after the sampler (%)**, macro average over 5 non-English languages; difference vs `BF16` with 95% interval (bootstrap over prompts), sign test over prompts with Holm correction.

| config | en | de | ru | ja | zh | vi | macro | vs ref [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.75 | 0.84 | 5.78 | 6.56 | 0.00 | 19.04 | **6.44** | +0.00 [+0.00, +0.00] |  |
| Q8_0 | 0.76 | 1.35 | 6.56 | 5.94 | 0.00 | 18.05 | **6.38** | -0.07 [-0.57, +0.36] | 1 |
| Q4_K_M | 1.67 | 2.49 | 4.06 | 14.09 | 0.00 | 20.26 | **8.18** | +1.73 [-0.02, +3.78] | 1 |
| Q2_K | 0.17 | 1.63 | 7.84 | 25.46 | 0.00 | 7.71 | **8.53** | +2.08 [-3.11, +7.61] | 1 |

Only answers sampled from `BF16`: Q8_0 -0.06 [-0.60, +0.38], Q4_K_M +0.94 [-0.36, +2.27], Q2_K +1.07 [-4.09, +6.70]

Only answers sampled from `Q2_K`: Q8_0 +0.00 [+0.00, +0.00], Q4_K_M +41.99 [+41.99, +41.99], Q2_K +50.00 [+50.00, +50.00]

**leak mass per token, raw distribution (per 1000 tokens)**, macro average over 5 non-English languages; difference vs `BF16` with 95% interval (bootstrap over prompts), sign test over prompts with Holm correction.

| config | en | de | ru | ja | zh | vi | macro | vs ref [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.36 | 1.43 | 2.07 | 8.58 | 0.31 | 2.19 | **2.92** | +0.00 [+0.00, +0.00] |  |
| Q8_0 | 0.35 | 1.44 | 2.08 | 8.65 | 0.30 | 2.21 | **2.94** | +0.02 [-0.01, +0.05] | 0.362 |
| Q4_K_M | 0.32 | 1.45 | 1.84 | 9.88 | 0.39 | 2.28 | **3.17** | +0.25 [+0.10, +0.45] | 0.197 |
| Q2_K | 0.30 | 2.13 | 3.10 | 21.16 | 1.09 | 2.74 | **6.04** | +3.13 [+1.06, +6.60] | 1.73e-07 |

Only answers sampled from `BF16`: Q8_0 +0.03 [+0.00, +0.05], Q4_K_M +0.18 [+0.08, +0.28], Q2_K +1.42 [+0.99, +1.91]

Only answers sampled from `Q2_K`: Q8_0 -0.24 [-0.25, -0.23], Q4_K_M +3.89 [+3.82, +3.96], Q2_K +79.16 [+79.15, +79.16]

**control-script mass per token, raw distribution (per 1000 tokens)**, macro average over 5 non-English languages; difference vs `BF16` with 95% interval (bootstrap over prompts), sign test over prompts with Holm correction.

| config | en | de | ru | ja | zh | vi | macro | vs ref [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.01 | 0.55 | 0.13 | 1.04 | 0.02 | 0.52 | **0.45** | +0.00 [+0.00, +0.00] |  |
| Q8_0 | 0.01 | 0.55 | 0.12 | 1.09 | 0.02 | 0.52 | **0.46** | +0.01 [-0.00, +0.02] | 0.000325 |
| Q4_K_M | 0.01 | 0.55 | 0.23 | 1.19 | 0.01 | 0.58 | **0.51** | +0.06 [+0.03, +0.10] | 0.000119 |
| Q2_K | 2.24 | 4.97 | 2.77 | 11.82 | 1.56 | 3.24 | **4.87** | +4.42 [+2.31, +7.21] | 5.59e-09 |

Only answers sampled from `BF16`: Q8_0 +0.00 [-0.00, +0.01], Q4_K_M +0.06 [+0.03, +0.09], Q2_K +3.24 [+2.14, +4.46]

Only answers sampled from `Q2_K`: Q8_0 +0.29 [+0.29, +0.30], Q4_K_M +0.28 [+0.23, +0.33], Q2_K +57.07 [+55.97, +58.17]

**leak mass / control mass, raw distribution (ratio)**, macro average over 5 non-English languages; difference vs `BF16` with 95% interval (bootstrap over prompts), sign test over prompts with Holm correction.

| config | en | de | ru | ja | zh | vi | macro | vs ref [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 44.597 | 2.653 | 25.684 | 11.484 | 27.901 | 4.706 | **14.486** | +0.00 [+0.00, +0.00] |  |
| Q8_0 | 42.882 | 2.667 | 25.638 | 11.211 | 26.662 | 4.725 | **14.181** | -0.30 [-0.55, -0.12] | 0.2 |
| Q4_K_M | 36.133 | 2.610 | 19.210 | 10.669 | 31.218 | 4.172 | **13.576** | -0.91 [-1.85, +0.03] | 0.0322 |
| Q2_K | 0.465 | 0.833 | 5.049 | 4.011 | 1.131 | 1.057 | **2.416** | -12.07 [-16.47, -8.57] | 1.73e-07 |

Only answers sampled from `BF16`: Q8_0 -0.30 [-0.55, -0.12], Q4_K_M -0.91 [-1.85, +0.03], Q2_K -12.11 [-16.51, -8.65]

Only answers sampled from `Q2_K`: Q8_0 -0.19 [-0.19, -0.18], Q4_K_M +0.15 [+0.14, +0.16], Q2_K -2.58 [-3.06, -2.10]

**mean negative log-likelihood of the reference text (nats)**, macro average over 5 non-English languages; difference vs `BF16` with 95% interval (bootstrap over prompts), sign test over prompts with Holm correction.

| config | en | de | ru | ja | zh | vi | macro | vs ref [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 0.58 | 0.95 | 0.75 | 1.26 | 0.66 | 0.78 | **0.88** | +0.00 [+0.00, +0.00] |  |
| Q8_0 | 0.59 | 0.96 | 0.75 | 1.26 | 0.67 | 0.78 | **0.88** | +0.00 [+0.00, +0.01] | 8.68e-07 |
| Q4_K_M | 0.68 | 1.05 | 0.85 | 1.33 | 0.77 | 0.87 | **0.98** | +0.10 [+0.08, +0.11] | 1.73e-07 |
| Q2_K | 1.53 | 2.23 | 1.96 | 2.09 | 1.79 | 1.94 | **2.00** | +1.12 [+0.96, +1.26] | 1.73e-07 |

Only answers sampled from `BF16`: Q8_0 +0.01 [+0.00, +0.01], Q4_K_M +0.11 [+0.10, +0.12], Q2_K +1.23 [+1.15, +1.31]

Only answers sampled from `Q2_K`: Q8_0 -0.05 [-0.05, -0.04], Q4_K_M -0.29 [-0.30, -0.27], Q2_K -2.78 [-2.98, -2.59]

```
