# Limits and design questions

Moved out of the README so the front page stays short. Nothing here has changed.

- **Variance.** Answers are not bit-stable across a cold request, an immediate repeat (radix-cache hit) and a
  batched request. This is hybrid-model behavior that SGLang documents, and it shows on stock Qwen3.8 as
  well. Per item, the standard deviation of the winner's probability across those four states averages 3.5 to
  6.1 percentage points on Qwen4 (RMS 6.5 to 8.2), concentrated on low-confidence items. Accuracy across the
  four states is stable to 0.2 to 0.4 points. Cold requests repeat exactly. Details and the Qwen3.8 comparison
  are in [docs/RESULTS.md](RESULTS.md). Disabling the radix cache removes it, and also removes the cache.
- **Quality is a patch, not tuning.** On the full sets (single pass): HateCheck 91.4%, BANKING77 79.2%, TREC
  nearest-tier 43.9%. Stock Qwen3.8-27B on the same code path scores 92.8%, 80.6% and 48.0%. The hosted JEV
  service scores 98.1%, 81.3% and 47.2% on the same packages (aggregates only, in `docs/RESULTS.md`).
- **Two test-only environment variables, left in on purpose.** They exist so the tests can run offline against
  tokenizers you already have cached, and they are used for testing only. Neither is read by the production
  files or the image. Once testing is finished and your patched image is ready for deployment you can remove
  them (and unset them in your test runner) if you like; nothing else depends on them.
  - `DECISIONS_TEST_TOKENIZER` in `test_serving_decisions.py` (added by the B patch) replaces the hard-coded
    `TOKENIZER = "Qwen/Qwen3.5-35B-A3B"`. To remove it, restore that line.
  - `QWEN4_TOKENIZER_PATH` (also added to the test file by the B patch; the two real-Qwen4-tokenizer tests
    skip without it) points at a local copy of the stock Qwen4 tokenizer files. `tests/run_tests.sh` sets it.

  Neither is part of anything proposed to SGLang.
- **Thinking is off and fixed.** A request that turns it on gets a 400.
- **Text and images only.** Everything else keeps the original refusal.
- **Design question B: reading after `**` is not the model's ordinary first-token answer, and it measures
  better.** The patched read is conditional on the model opening with `**`. I compared it with the direct
  first-token read (the labels at the first answer position, with `**` ignored) on the same prompts, both
  cold, single requests, on the full sets:

  | set (items) | accuracy, direct read | accuracy, after `**` | winner differs | after right / direct right / neither | sign test |
  |---|---|---|---|---|---|
  | HateCheck (3,728) | 81.0% | 91.4% | 463 (12.4%) | 424 / 39 / 0 | p < 1e-80 |
  | BANKING77 (3,080) | 76.2% | 77.5% | 227 (7.4%) | 97 / 57 / 73 | p = 0.002 |
  | TREC (1,600) | 43.9% | 44.5% | 178 (11.1%) | 68 / 59 / 51 | p = 0.48 (no difference) |

  The two reads pick a different answer on 7 to 12% of items on every set, including TREC where `**` holds only
  1.2% of the first-token mass, so this is not just recovered mass. After `**` is better on HateCheck and
  BANKING77 and indistinguishable on TREC. I did not test a mixture of the two reads; given these numbers I do
  not expect it to help. Accuracy here is top label against gold on my own reads, so it differs slightly from
  the typed-route figures in `docs/RESULTS.md`. Treat the result as "what the model says after it opens with
  `**`". Per-item data: `results/bold_compare_*_9255.jsonl`; reproduce with `bench/bold_compare.py` and
  `bench/analyze_bold_compare.py`. One model, one server, one run.
- **What `label_mass` means.** It is the probability mass on the answer labels at the position after the forced
  `**`, so it is conditional on that prefix. It says the labels cover what the model would write next if it
  opened that way. It is not a calibrated confidence, and it is not the chance the model takes that path. The
  server never refuses on it; the consumer sets the threshold. Mean 1.0000 on HateCheck, 0.9993 on BANKING77,
  0.9939 on TREC. Only 2 of 3,080 BANKING77 items and 21 of 1,600 TREC items fall under 0.9. Two real low-mass
  items, on opposite sides:
  - TREC `trec-score-v0:183378:3093217`: `label_mass` 0.49, yet the model puts 0.9998 of its first-token mass
    directly on the labels and 0.0001 on `**`. The low mass comes from reading a path the model almost never
    takes, so it says little about how sure the model is of its direct answer. I did not check this item's
    answer against gold.
  - BANKING77 `banking77-choice-v0:test:1683`: `label_mass` 0.18 after `**`, with `**` holding 0.9999 of the
    first-token mass and the direct labels 0.0. Here the model really does open with `**` and then writes
    something other than a label, so 82% of the next-token mass is off the labels. Treat the answer as weak.

  Read `label_mass` as a coverage check on the answer. Do not read a high value as high confidence in the
  answer. If you act on a low value, look at the item first.
- **Oversized images: not tested.** The prompt length check runs while each image is still one placeholder
  token, before the multimodal processor expands it. I have not tested an image request whose expanded size
  exceeds the server's input limit, and I do not know what the server does downstream (reject, truncate or
  fail). Until that is tested, treat the pre-expansion check as the only guard and keep images small. The
  image tests cover red and blue images, two images, and a refused replay, not this case.
- **Speed** on this setup (DFLASH speculative decoding on): about 200 tok/s for one stream, 1,360 tok/s at 16
  streams; a decision call takes 83 ms alone and stays under 200 ms at 16 in flight on short prompts.
  BANKING77's 1,263-token prompts saturate near 17 decisions a second.
- **Conflicts.** SGLang #57851 (open at the time of writing) edits the same function region for yes/no label
  variants and will conflict with B.
