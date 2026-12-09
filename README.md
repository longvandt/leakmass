# leakmass

**Does quantization make a model slip Chinese characters or English words into its answers, or does it only make
the model worse in general?** People argue about it on every multilingual model card, usually with 20 to 100
hand-counted answers, which is too few to see a change of a few percentage points.

leakmass feeds the *same* fixed answers to every quant and reads, at every token, the model's full next-token
distribution. From that it computes, per language:

- **leak**: probability of a token that would be a leak in this language (CJK that does not belong, English or other
  lower-case Latin words, Ukrainian letters in Russian, simplified forms in Traditional Chinese, ...);
- **control**: probability of foreign scripts nobody reports as leaks (Thai in German, Hebrew in Japanese), which
  describes how much the distribution has simply flattened. It is descriptive only: a leak/control ratio cannot by
  itself separate "the pull grew" from "the background grew faster";
- the same after the **real sampler** (model-card temperature 0.7, top-k 20, top-p 0.8, in llama.cpp's or vLLM's
  order), turned into the number users care about: **the share of answers with at least one leaking token**.

Every quant scores identical text, so differences are paired and come from the model, not from sampling luck.

First target: Qwen4-35B-A3B ([QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15)), Unsloth's GGUF quants
from BF16 to 1-bit, and the per-layer n-gram table ("engram" file) that people swap with `--ple`.

> Status: tool works end to end; the Qwen4 run has not been made yet. No findings are claimed until it has.

## Design

**Reference texts, crossed.** Answers are sampled from three generators: true BF16 (BF16 trunk and BF16 table),
UD-Q4_K_XL and UD-IQ2_XXS (each with the table Unsloth ships). 17 languages x 6 topics x 4 seeds each, thinking off.
Every configuration is scored on all of them, and the report also shows each comparison on each generator's text
alone, so a bias towards the configuration that wrote the text is visible instead of hidden.

**Configurations** (`plans/qwen4-35b-a3b.txt`): the quant ladder as people download it (each quant with its
shipped table), plus the table axis: UD-Q4_K_XL with IQ4_NL / Q8_0 / BF16 tables and UD-IQ2_XXS with IQ4_NL / BF16
(the forum claim is that the BF16 table removes the leaks), plus langleak-bench's configuration (UD-IQ4_XS with the
Q8_0 table) to tie the two benchmarks together.

**Validation.** The sampled answers of the three generators (408 per generator, thinking off) are also counted the
usual way with the detector, which uses the same classes as the vocabulary mask. The report puts predicted and
counted leak rates side by side per generator and language. Thinking on: 204 answers per generator, counted.

**Statistics.** Prompts (language x topic) are the unit: seeds and generators of one prompt are not independent.
Intervals: bootstrap over prompts, stratified by language. Tests: sign test over prompts, Holm correction across
configurations. The headline is the macro average over the 16 non-English languages; English (leak = CJK only) is
shown apart. Primary metric, fixed before the run: predicted share of answers with a leak after the sampler.

**Decision rule, fixed before the run** ([docs/analysis-plan.md](docs/analysis-plan.md)): verdicts come from the
95% interval of the difference against BF16 with a margin of 2 percentage points ("no practical effect" only if the
whole interval is inside it), and must hold on each generator's text, not only pooled. p-values are shown but decide
nothing: the scoring is deterministic, so tiny differences are always "significant".

**Raw data.** For every scored token the file keeps the top-64 token ids and log-probabilities and the probability
mass of all 29 vocabulary classes, so any metric, class grouping or sampler (top-k up to 64, which covers llama.cpp's
default of 40) can be recomputed without running the model again.

## Classes (vocabulary mask and detector)

One class per token id, from its bytes: Han split by simplified-only / traditional-only / shared (OpenCC) and by
JIS X 0208 membership (Japanese), kana, Hangul, Cyrillic split into shared / Russian-only (ы э ъ ё) /
Ukrainian-only (і ї є ґ), Greek, Arabic, Hebrew, Devanagari, Thai; Latin split into lower-case words with and
without a leading space, a fixed list of English function words (checked against German, French, Spanish,
Hungarian and Vietnamese; capitalised forms are not counted in German, where nouns are capitalised), words that
cannot start a Vietnamese syllable, units and abbreviations (km, rpm, cc: never counted), and "other" (capitals,
digits: CO2, Wi-Fi, brand names are never counted). Simplified/traditional comes from OpenCC's character tables,
so characters valid in both (台, 里, 后) are not counted in either. Byte-fragment tokens are classed by the code points their bytes can still become; if that
is ambiguous they are not counted. Latin classes are not counted right after a token that ends in a Latin letter.
`leakmass/scripts.py` lists which classes are leak and control for each language.

## Quick start

Colab (RTX PRO 6000 or A100): open `notebooks/qwen4_quant_sweep.ipynb`, Run all. Everything resumes after a
disconnect.

Locally, any GGUF model:

```bash
scripts/build_llama.sh                       # llama.cpp at a pinned commit + tools/leakmass
pip install numpy opencc-python-reimplemented
B=llama.cpp/build/bin
$B/leakmass --lm-dump-vocab vocab.hex -m model-BF16.gguf
python -m leakmass mask --vocab vocab.hex --out mask.bin
$B/llama-server -m model-BF16.gguf -np 4 &
python -m leakmass gen --prompts prompts/prompts.json --langs de,ja,ru,en --n 2 --name BF16 --out answers/BF16.jsonl
cat answers/*.jsonl > reference.jsonl
for q in BF16 Q8_0 Q4_K_M; do $B/leakmass --lm-in reference.jsonl --lm-mask mask.bin --lm-out scores/$q.lms -m model-$q.gguf; done
python -m leakmass report --answers reference.jsonl --vocab vocab.hex --mask mask.bin --ref BF16 scores/*.lms
```

## Sanity check (not a finding)

See [`docs/sanity-qwen3-0.6b.md`](docs/sanity-qwen3-0.6b.md): Qwen3-0.6B on CPU, crossed design with BF16 and Q2_K
generators. It only shows that the pipeline runs and what the numbers look like; a 0.6B model says nothing about
Qwen4-35B-A3B.

## What it does not do

- Teacher forcing measures **propensity on fixed text**, not free generation: a quant that drifts into a different
  answer may leak more or less than predicted. The validation step exists to check how far apart the two are.
- Script classes see scripts, not languages: an English noun in a German answer is missed, a wrong word in the
  right script is missed. Marchisio et al. (below) found that automatic metrics underestimate harm: a 1.7% average
  drop in Japanese on automatic tasks against a 16.0% drop reported by human evaluators. leakmass is automatic too;
  native-speaker review of flagged answers is not part of it yet.
- One model, one quantizer (Unsloth's UD recipes at one revision), one runtime (llama.cpp). Results do not carry to
  "quantization" in general.

## Prior work

- [langleak-bench](https://github.com/baguvics/langleak-bench): one-command leak benchmark for any OpenAI-compatible
  server, 15 languages, compares fixes on one quant (UD-IQ4_XS with a Q8_0 table). Its second release (2026-12-08)
  lists other quants, the shipped table and the BF16-table claim as not tested. leakmass reuses its prompts.
- Hand measurements in [unsloth disc #10](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/10):
  tonymacx86PRO measured the probability of Latin tokens in Russian text, 0.60% with UD-Q4_K_XL against 0.54% with
  UD-IQ2_XXS (the same quantity as leakmass's leak mass, one language, two quants, no interval); Halbstein007 counted
  Chinese characters in 7 of 45 German answers with the Q8_0 table against 3 of 45 with the shipped one; Unsloth
  reran BF16 and found the same errors.
- [Comparing four quantized Qwen4-35B-A3B builds against the provider API](https://lilting.ch/en/articles/qwen4-35b-a3b-quantization-vs-api):
  Q8_0, Q4_K_M, MLX 4-bit, NVFP4 vs API, 20 answers each to one prompt; no difference reached significance.
- Unsloth [disc #65](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/65): KLD vs BF16 per quant on
  French and code, table fixed at IQ4_NL; no per-language or script breakdown.
- [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix): hidden-state probe and logit correction (SGLang).
- Marchisio et al., [How Does Quantization Affect Multilingual LLMs?](https://arxiv.org/abs/2407.03211) (2024):
  W8/W4 barely move the Language Confusion Benchmark on Command R/R+, but human evaluation shows far larger harm
  than automatic metrics. Not GGUF, not below 4 bits, not MoE.
- Wu et al., [Which Decisions Low-Bit Quantization Breaks](https://arxiv.org/abs/2608.06564) (2026): first-token
  margins predict decision flips under GGUF quants (tool calls, refusals, multiple choice; not language).
- Pappalardo, [Estimating Silenced Tokens in Quantized LLMs](https://arxiv.org/abs/2611.29536) (2026): quantization
  makes some tokens, mostly non-Latin scripts, unable to win greedy decoding; structural, not probability mass.

## License

Apache-2.0. `prompts/prompts.json` contains prompts from langleak-bench (Apache-2.0, see `prompts/LICENSE.langleak-bench`).
