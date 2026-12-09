# leakmass

**Does quantization make a model slip Chinese characters or English words into its answers?**
People argue about it on every multilingual model card, usually with 30 to 100 hand-counted answers, which is too few
to see a change of one or two percentage points. leakmass measures it in a way that needs far fewer answers:
it feeds the *same* fixed answers to every quant and reads, at every token, how much probability the model gives to
tokens of a foreign script. Because every quant scores identical text, the comparison is paired and has no sampling
noise.

First target: Qwen4-35B-A3B ([QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15)), Unsloth's GGUF quants,
from BF16 down to 1-bit, plus a swap of the per-layer n-gram table (Unsloth's "engram" file) that people mix and
match with `--ple`.

> Status: tool works end to end; the Qwen4 sweep has not been run yet. No findings are claimed here until it has.

## How it works

1. **Reference answers.** Sample answers once (Q8_0, thinking off, temperature 0.7, top-p 0.8, top-k 20, no
   presence penalty) for 17 languages x 6 topics x 2 seeds. Prompts: the 15 languages of
   [langleak-bench](https://github.com/baguvics/langleak-bench) (Apache-2.0, copied unchanged: Russian, Ukrainian,
   German, French, Spanish, Hungarian, Greek, Arabic, Hebrew, Hindi, Thai, Korean, Japanese, Simplified and
   Traditional Chinese), plus English as a zero baseline and Vietnamese.
2. **Vocabulary mask.** Every token id gets a script class (Han, kana, Hangul, Cyrillic, Greek, Arabic, Latin, ...)
   plus a class for common English function words ("the", "however", "which", ...), which is how English leaks into
   German, French or Spanish answers. Byte-fragment tokens are classed by their UTF-8 lead byte.
3. **Teacher-forced scoring** (`leakmass`, a small C++ tool on llama.cpp): for each answer token, the full
   next-token distribution before any sampler; written per token: log-prob of the actual token, its rank, and the
   probability mass of every script class.
4. **Report.** Leak mass per answer token = mass of the classes that are foreign for the answer's language. x1000
   reads as "expected foreign tokens per 1000 tokens at temperature 1". Differences against a reference quant come
   with a 95% interval from resampling answers.

## Quick start

Colab (A100 or RTX PRO 6000): open `notebooks/qwen4_quant_sweep.ipynb`, Run all.

Locally:

```bash
scripts/build_llama.sh                       # llama.cpp at a pinned commit + tools/leakmass
B=llama.cpp/build/bin
$B/leakmass --lm-dump-vocab vocab.hex -m model.gguf
python -m leakmass mask --vocab vocab.hex --out mask.bin
$B/llama-server -m model.gguf -np 4 &        # any model, for the reference answers
python -m leakmass gen --prompts prompts/prompts.json --langs de,ja,ru,en --n 2 --out answers.jsonl
for q in BF16 Q8_0 Q4_K_M; do $B/leakmass --lm-in answers.jsonl --lm-mask mask.bin --lm-out scores/$q.tsv -m model-$q.gguf; done
python -m leakmass report --answers answers.jsonl --ref BF16 scores/*.tsv
```

## Sanity check (not a finding)

Qwen3-0.6B (Unsloth GGUF), 24 answers in de/ja/vi/en, 6,531 scored tokens, one run on CPU, llama.cpp `aa16847`.
Leak mass per 1000 tokens, difference vs BF16 with 95% interval:

| quant | leak mass | vs BF16 | mean NLL |
|---|---|---|---|
| BF16 | 4.52 | | 0.810 |
| Q8_0 | 4.52 | +0.01 [-0.07, +0.08] | 0.809 |
| Q4_K_M | 4.97 | +0.45 [+0.16, +0.74] | 0.907 |
| Q2_K | 12.47 | +7.95 [+4.18, +13.52] | 1.940 |

This only shows the method can separate Q4_K_M from BF16 with 24 answers. A 0.6B model says nothing about
Qwen4-35B-A3B.

## What it does not do

- It measures **propensity on fixed text**, not leaks in free generation. A quant that drifts into a different
  answer could leak more or less than its mass on the reference text suggests. The notebook's last step samples
  answers from a low-bit quant and counts leaks the usual way to check the two agree.
- The reference answers come from one quant (Q8_0). They are the model's own text, but not BF16's.
- Script classes see scripts, not languages. In Latin-script languages only English words from a fixed list of
  function words count, so an English noun in a German answer is missed (langleak-bench has the same limit).
- Thinking off only; no sampler settings in the score (it reads the distribution before sampling).

## Prior work

- [langleak-bench](https://github.com/baguvics/langleak-bench): one-command leak benchmark for any OpenAI-compatible
  server, 15 languages, compares fixes (LoRAs, adapters, a sampler) on one quant (UD-IQ4_XS with a Q8_0 n-gram
  table). Its second release (2026-12-08) lists other quants, the shipped table and a forum claim that the BF16 table
  removes the leaks as not tested. leakmass reuses its prompts and covers exactly that axis.
- [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix): hidden-state probe + logit correction for SGLang.
- [Comparing four quantized Qwen4-35B-A3B builds against the provider API](https://lilting.ch/en/articles/qwen4-35b-a3b-quantization-vs-api)
  (Dec 2026): Q8_0, Q4_K_M, MLX 4-bit, NVFP4 vs API, 20 sampled answers each, one prompt; no difference reached
  significance. This is the sample-size problem leakmass is built to avoid.
- Unsloth [discussion #65](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/65): KLD vs BF16 per quant
  (IQ2_XXS to Q5_K_XL) on French and code, table fixed at IQ4_NL; no per-language or foreign-script breakdown.
- Wu et al., [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/abs/2608.06564)
  (2026): first-token logit margins predict decision flips under GGUF quants (q8_0, q4_k_m, iq3_xxs, iq2_m); tool
  calls, refusals, multiple choice, not language. Notes in passing that one 3-bit build switched script in 22% of replies.
- Pappalardo, [Estimating Silenced Tokens in Quantized LLMs](https://arxiv.org/abs/2611.29536) (2026): quantization
  makes some tokens impossible to win greedy decoding, mostly non-Latin scripts; structural, not probability mass.
- Marchisio et al., [How Does Quantization Affect Multilingual LLMs?](https://arxiv.org/abs/2407.03211) (2024):
  W8/W4 barely change language confusion on Command R/R+. Not GGUF, not below 4 bits, not MoE.

## License

Apache-2.0. `prompts/prompts.json` contains prompts from langleak-bench (Apache-2.0, see `prompts/LICENSE.langleak-bench`).
