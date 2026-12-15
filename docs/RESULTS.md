# Results

Launch, hardware and what else was running: `ENVIRONMENT.md`. Commands to repeat it: `REPRODUCE.md`.

Everything here was measured on the patched image (A + B) serving `RadixArk/Qwen4-35B-A3B-NVFP4`, TP=1, thinking
off, radix cache on, DFLASH speculative decoding on, SGLang `42783e2df`. Qwen3.8 comparisons are
`RadixArk/Qwen3.8-27B` on a second server running stock code through the typed route. Per-item data is in
`results/`; the scripts are in `bench/`. JEV (`jev-latest`, a third-party hosted service) appears as aggregates
only, from runs made with our own credential; no per-item JEV answers are published.

Three public sets: HateCheck (yes/no, 3,728 items), BANKING77 (77-way choice, 3,080), TREC (4-level score,
1,600). The datasets and the request renderer come from the jev-decision-bench harness by Tenkei
(https://github.com/Tenkei/jev-decision-bench, `v0.1.0`, commit `b2c6e67bf3ae0e30d4eed4a5e438c4c4c78b212a`),
which is not part of this repo. Dataset revisions and licenses are listed in the README under "Benchmark
attribution".

Two protocols appear below. Do not mix them:

- **Typed:** one pass through `/v1/systemone` with the harness adapter. Used for accuracy and calibration.
- **Raw:** the same rendered prompts replayed through `/v1/score` as token ids, with the bold marker appended
  for the after-`**` read (what the patch does internally). Used for the four-state comparison and the
  bold-marker measurement. Its cold accuracy differs a little from typed (for example BANKING77 77.7% raw
  against 79.2% typed), so the two are not interchangeable.

## 1. The bold marker

First answer token, single requests, rendered as `/v1/decisions` renders them. Token `**` is id 332.

| question kind (set, items) | mean mass on direct labels | mean mass on `**` | items with under 0.5 on direct labels | mean mass on labels after `**` |
|---|---|---|---|---|
| yes/no (HateCheck, 3,728) | 0.797 with 8 case/space variants (0.499 for `yes`/`no` only) | 0.203 | 578 (15.5%) | 1.0000 |
| choice, 77 labels (BANKING77, 3,080) | 0.766 | 0.229 | 670 (21.8%) | 0.9993 |
| score, 4 levels (TREC, 1,600) | 0.985 | 0.012 | 17 (1.1%) | 0.9939 |

For yes/no, the 8 variants plus `**` sum to 0.9999, so nothing else is hiding. `**` is the single most likely of
the nine tokens on 749 of 3,728 prompts (20.1%). By gold label, `**` holds 0.235 on hateful items and 0.131 on
non-hateful. Reproduce: `bench/bold_mass.py <task>` (per-item yes/no data: `results/bold_mass_hatecheck_9255.json`).

### Does reading after `**` change the answer?

Yes, and for the better on two of the three sets. Same prompts, both reads cold (cache flushed before each
request), single `/v1/score` requests, normalised over the task's labels. "Direct" is the labels at the first
answer position with `**` ignored (yes/no: the 8 spellings; choice and score: the bare labels). "After `**`"
is what the patch returns. The after-`**` winner equals the stored rc5 `/v1/decisions` cold winner on 3,728 of
3,728 (HateCheck) and 1,600 of 1,600 (TREC) items, and on 3,065 of 3,080 for BANKING77 (the remainder is
likely the spaced label variants the patch adds there; not isolated).

| set | accuracy, direct | accuracy, after `**` | winner differs | after right / direct right / neither | sign test |
|---|---|---|---|---|---|
| HateCheck | 81.0% | 91.4% | 463 (12.4%) | 424 / 39 / 0 | p < 1e-80 |
| BANKING77 | 76.2% | 77.5% | 227 (7.4%) | 97 / 57 / 73 | p = 0.002 |
| TREC | 43.9% | 44.5% | 178 (11.1%) | 68 / 59 / 51 | p = 0.48 |

Mean total-variation distance between the two distributions: 0.148, 0.079, 0.132. The winner differs about 6 to
11% of the time even where `**` holds under 10% of the mass (HateCheck 9.5%, BANKING77 5.9%, TREC 11.0%), and the
rate rises with `**` mass (HateCheck 9.5% under 0.1 to 20.9% at 0.6 or more). An earlier comparison on HateCheck,
using a direct read whose cache state I had not recorded, gave the identical 463 items, so cache state did not
drive it there. TREC is a different matter: a first TREC run that let the second read hit the first read's
prefix cache gave 13.2%, against 11.1% cold, so cache state matters at the 2-point level on that set. Accuracy
here is
top label against gold on these reads, so it is not the typed-route accuracy in section 2. Reproduce:
`bench/bold_compare.py <task> out.jsonl` then `bench/analyze_bold_compare.py <task> out.jsonl [fs_raw_cold.jsonl]`.
Not tested: a mixture of the two reads.

## 2. Accuracy and calibration (typed, one pass)

| set | metric | Qwen4 (patched) | Qwen3.8-27B (stock) |
|---|---|---|---|
| HateCheck | accuracy | 91.4% | 92.8% |
| HateCheck | top-label ECE (10 bins) | 0.054 | 0.085 |
| BANKING77 | accuracy | 79.2% | 80.6% |
| BANKING77 | top-label ECE (10 bins) | 0.162 | 0.100 |
| TREC | nearest-tier accuracy | 43.9% | 48.0% |
| TREC | level-probability ECE (10 bins) | 0.220 | 0.117 |

All three sets were 100% valid on all three routes. No tuning went into either local side. Qwen4 is close to
Qwen3.8 on HateCheck and BANKING77 and about 4 points behind on TREC.

### Against JEV

JEV (`jev-latest`, a third-party hosted System One service) ran the same frozen packages through the same
harness, using our own paid credential. Only aggregates are published here; no per-item JEV answers. The
harness reproduced JEV's published figures on its first run (BANKING77 81.3% vs 81.0%, HateCheck 97.9% vs
98.2%, TREC 47.2% vs 47.4%). The JEV rows below are its second run (2026-12-15).

| set | metric | Qwen4 (patched) | Qwen3.8-27B (stock) | JEV `jev-latest` |
|---|---|---|---|---|
| HateCheck | accuracy | 91.4% | 92.8% | 98.1% |
| HateCheck | AUROC | 0.976 | 0.980 | 0.997 |
| HateCheck | top-label ECE | 0.054 | 0.085 | 0.068 |
| HateCheck | Brier (top label) | 0.064 | 0.063 | 0.023 |
| BANKING77 | accuracy | 79.2% | 80.6% | 81.3% |
| BANKING77 | macro F1 | 0.788 | 0.800 | 0.806 |
| BANKING77 | top-label ECE | 0.162 | 0.100 | 0.083 |
| BANKING77 | Brier (top label) | 0.167 | 0.129 | 0.125 |
| TREC | nearest-tier accuracy | 43.9% | 48.0% | 47.2% |
| TREC | ordinal MAE | 0.722 | 0.686 | 0.670 |
| TREC | level-probability ECE | 0.220 | 0.117 | 0.155 |
| TREC | level-probability Brier | 0.949 | 0.724 | 0.769 |
| all three | p50 latency, sequential | 67 / 67 / 117 ms | 70 / 71 / 237 ms | 96 / 97 / 102 ms |

Latency is HateCheck / TREC / BANKING77. JEV's includes the network path to the hosted service and ours does
not, so the latency row is not like for like. JEV rounds probabilities to 0.01, which probably inflates its TREC
log loss (4.49, against 2.79 for Qwen4 and 1.61 for Qwen3.8), so I do not read anything into that column.

Gap to JEV in accuracy: HateCheck 6.8 points (Qwen4) and 5.3 (Qwen3.8); BANKING77 2.1 and 0.7; TREC 3.3 behind
(Qwen4) and 0.8 ahead (Qwen3.8). The HateCheck gap may be a tuning difference, but nothing I ran separates that
from model quality.

## 3. Variance across four states

Per item, four states on the full sets (8,408 items per server): cold (cache flushed), immediate repeat
(cache hit), batched miss (8 in flight, cache flushed), batched hit. Qwen4 is measured raw, Qwen3.8 typed.

Standard deviation across the four states of the winner's own probability, per item (percentage points),
and the same as a percent of the item's mean (CV):

| | mean SD | RMS SD | median SD | mean CV |
|---|---|---|---|---|
| Qwen4, HateCheck | 3.85 | 6.45 | 1.41 | 4.6% |
| Qwen4, BANKING77 | 3.47 | 7.09 | 0.07 | 4.5% |
| Qwen4, TREC | 6.06 | 8.20 | 4.60 | 7.8% |
| Qwen3.8, HateCheck | 4.27 | 5.32 | 3.58 | 5.4% |
| Qwen3.8, BANKING77 | 2.02 | 4.00 | 0.18 | 3.1% |
| Qwen3.8, TREC | 5.40 | 6.33 | 4.91 | 7.8% |
| JEV, HateCheck (2 runs) | 0.44 | 0.94 | 0.00 | 0.6% |
| JEV, BANKING77 (2 runs) | 0.79 | 1.61 | 0.00 | 1.2% |
| JEV, TREC (2 runs) | 1.42 | 2.07 | 0.71 | 2.1% |

JEV's rows are not the same experiment. They compare two ordinary runs of the hosted service made a day apart
(2026-12-14 and 2026-12-15), so each item has two values and its SD is |difference| / sqrt(2). The local rows
force a cold request, an immediate repeat and batched requests on purpose. JEV rounds to 0.01, so it cannot show
shifts smaller than that. Between its two runs JEV gave the same answer on 99.57% (HateCheck), 97.81% (TREC)
and 98.83% (BANKING77) of items, with mean absolute probability change 0.0063, 0.0202 and 0.0112, and the
probability moved on 1,454 of 3,728, 1,226 of 1,600 and 1,274 of 3,080 items. Read against the local figures,
JEV varies about 4 to 9 times less, depending on the metric, under easier conditions.

The distribution is skewed: on Qwen4 BANKING77 the median item moves 0.07 points while the RMS is 7.09.
Probability of the gold label (what a consumer thresholds on) has a mean SD of 3.5 to 5.8 points on Qwen4
and 1.6 to 4.9 on Qwen3.8; on TREC its CV is 53% on Qwen4 and 26% on Qwen3.8 because the gold level is often a
low-probability class.

Accuracy across the four states, as a standard deviation: Qwen4 0.18, 0.35, 0.19 points (HateCheck, TREC,
BANKING77); Qwen3.8 0.12, 0.62, 0.13. The winning label changes between two states on 4 to 11% of Qwen4
items (HateCheck 4 to 5%, BANKING77 5 to 7%, TREC 7 to 11%) and 2 to 8% of Qwen3.8 items. No state is better
than another: of 24 paired comparisons (sign test), one is under p = 0.05 (Qwen3.8 TREC, cold to hit, p = 0.041).
On Qwen3.8 BANKING77, 0 of 2,375 items with a cold top probability of 0.90 or more changed winner between cold
and cache hit.

Cold requests repeat exactly (0.0000). The cache-hit shift appears on an immediate repeat. In an earlier
probe with `--max-mamba-cache-size 64`, repeats of 120 different prompts behaved like cache misses; I suspect
eviction but did not isolate it. Reproduce: `bench/full_states.py`, `bench/analyze_full.py`,
`bench/variance_pct.py`.

## 4. Speed

Idle server, one run per setting (no repeats), so treat small differences as noise. `bench/speed.py`
(generation) and `bench/speed_decisions.py` (decision calls).

Generation (chat, thinking off, 512 new tokens, ignore-EOS, unique prompts):

| concurrency | per-stream tok/s | aggregate tok/s | time to first token p50 |
|---|---|---|---|
| 1 | 202 (SD 10; 3 requests) | 194 | 0.07 s |
| 2 | 181 | 336 | 0.12 s |
| 4 | 172 | 605 | 0.08 s |
| 8 | 115 | 888 | 0.10 s |
| 16 | 108 | 1,360 | 0.19 s |

Mean speculative accept length about 2.0 at every level. One request at c=16 took 4.0 s to first token; I did not
investigate it. Prefill, concurrency 1, unique prompts: 14,100 tok/s at 1.1k tokens, 18,100 at 4.5k, 20,900 at
17.9k, 20,800 at 44.7k.

Decision calls (`/v1/systemone`, cache flushed before each level, 64 requests at c=1 and 128 otherwise):

| task (median prompt tokens) | c=1 p50 | c=4 p50 | c=8 p50 | c=16 p50 / p95 | peak decisions/s |
|---|---|---|---|---|---|
| HateCheck (111) | 83 ms | 130 ms | 133 ms | 142 / 154 ms | 111 at c=16 |
| TREC (206) | 83 ms | 130 ms | 132 ms | 191 / 279 ms | 81 at c=16 |
| BANKING77 (1,263) | 117 ms | 258 ms | 447 ms | 880 / 1,152 ms | 17.5 at c=8 |

BANKING77 is prefill-bound: 17.5 calls a second at about 1,263 tokens each is about 22k tokens a second, close
to the measured prefill rate. Short prompts had not hit their ceiling at c=16. Hermes-style background traffic
on the same server could not be excluded for any single request.

## 5. What this does not show

- One checkpoint, one GPU, TP=1, one serving config. Other quants, TP > 1, or no speculative decoding are untested.
- Reading after `**` conditions on the model opening that way. Section 1 compares it with the direct read on
  all three sets. It does not test a mixture of the two reads.
- Oversized image requests (expanded size above the server's input limit) are untested.
- Variance was measured against stock-code Qwen3.8 and shows the same order. It is a property of hybrid
  models with a radix cache, not of this patch, and the patch does not fix it.
- Image inputs are covered by tests and a small live check (red and blue image questions on both routes, a
  two-image request, and a replay that must be refused; `results/rc5_images.json`), not by a benchmark.
