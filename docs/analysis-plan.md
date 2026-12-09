# Analysis plan (written before the Qwen4 run)

Fixed on 2026-12-09, before any Qwen4-35B-A3B number exists. Changes after the run are listed at the end with the
reason; nothing above that line is edited after the run.

## Question

Does the GGUF quant of Qwen4-35B-A3B (Unsloth, revision 252c8a4e), or the n-gram table loaded with it, change how
often answers in a non-English language contain tokens of Chinese/Japanese/Korean or English (a "leak")?

## Primary metric

Predicted share of answers with at least one leaking token, after the model-card sampler (temperature 0.7, top-k
20, top-p 0.8, min-p 0, llama.cpp order), computed by teacher forcing on the leak-free part of each reference answer
(`p_answer` in `leakmass report`). Macro average over the 16 non-English languages. Reference configuration:
BF16 trunk with BF16 table.

## Decision rule

The scoring is deterministic, so any difference, however small, can reach "statistical significance"; p-values
are reported but do not decide anything. Verdicts use the 95% interval of the difference against the reference
(bootstrap over prompts, stratified by language) and a margin of **2 percentage points**:

| interval of the difference | verdict |
|---|---|
| entirely within [-2, +2] | no practical effect |
| entirely above +2 | more leaks |
| entirely below -2 | fewer leaks |
| anything else | inconclusive |

A verdict is only stated in the write-up if it holds on the pooled reference texts **and** on the text of each
generator alone (BF16, UD-Q4_K_XL, UD-IQ2_XXS) where that generator has at least 12 usable prompts. Otherwise the
write-up says "depends on the reference text".

The table rumour ("the BF16 table removes the leaks") is judged the same way, comparing a trunk with the BF16
table against the same trunk with its shipped table: confirmed only if the verdict is "fewer leaks".

## Secondary, descriptive only

Raw leak mass, control-script mass, leak share, NLL, per-language values. No verdicts are drawn from them. In
particular the leak/control ratio cannot by itself show that a quant "degrades uniformly" (a ratio can fall while
the leak pull grows, if the background grows faster); control mass is used only to describe how much the
distribution flattened.

## Validation

Counted leak rates in sampled answers (408 per generator, thinking off; broken answers left out of both counts
and predictions) next to predicted rates. The check that matters is within each language: does the predicted
difference between UD-Q4_K_XL / UD-IQ2_XXS and BF16 have the same sign and roughly the same size as the counted
one? If predicted and counted differences disagree in sign in more than a third of languages, the primary metric is
reported as unvalidated and the write-up leads with the counted rates.

## Known limits accepted in advance

- 6 topics shared by all languages: intervals by prompt are narrower than an interval by topic would be.
- Cutting each reference at its first leak biases the configuration that did not write the text towards fewer
  leaks by about 1 point (simulation in the round-2 review); hence the per-generator requirement above.
- Script classes, not languages: English nouns in German, wrong words in the right script are not seen.

## Changes after the run

(none yet)
