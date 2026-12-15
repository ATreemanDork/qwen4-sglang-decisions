# qwen4-sglang-decisions

Make SGLang's `/v1/decisions` and `/v1/systemone` routes work on Qwen4, and read their answers in the place
Qwen4 actually writes them.

This is a working copy for anyone who needs it now. It is not upstream, it is not endorsed by the SGLang
team, and it will go stale as SGLang moves. The repo is built so that you, or your own coding agent, can
tell quickly whether it still applies to your SGLang and port it if not. Start with
[AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md).

Tested on: `RadixArk/Qwen4-35B-A3B-NVFP4`, TP=1, one NVIDIA RTX PRO 6000 Blackwell Max-Q (97,887 MiB, 300 W)
that the server had to itself, thinking off, SGLang `42783e2df` (nightly 2026-12-14), amd64. The host had two
other GPUs in use by other services, so it was not idle; speed numbers come from a server that reported 0 running
and 0 queued requests at the start of each run. Nothing else has been tried. The exact launch (`docker/compose.benchmark.yml`),
hardware, versions and what else was running are in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md); the commands to
repeat the measurements are in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## The two patches

**A. Regression fix** (`patches/A-fix-refusal/`, one commit). On a build with #55683, both routes return
HTTP 400 for every Qwen4 request ("... places answer labels on the rendered chat text, which this tokenizer
does not encode back to the same ids"). A scores from the native encoder's token ids and the tokenizer's
label ids instead of re-encoding rendered text. The refusal stays in force for everything A does not
positively handle.

**B. Answer reading** (`patches/B-quality/`, one commit, stacked on A). Qwen4 often opens its answer with a
bold marker (`**`, token id 332), so scoring the label at the first answer position loses that probability:
about 20% of the first-token mass on yes/no and BANKING77, about 1% on TREC. B reads every question's
labels once, at the position after the marker, returns `label_mass` with the answer instead of refusing
low-mass ones, sums the disjoint spellings of one answer (`yes`, `Yes`, ` yes` ...), and adds image inputs and
startup warnings that name why the native path is off. This is a design choice and not a bug fix. See
[docs/RESULTS.md](docs/RESULTS.md) for what it buys and what it does not.

B needs A. A alone is the smaller change.

## Pins

| | |
|---|---|
| SGLang commit the patches were validated on | `42783e2dfaafb7f53327d5e7b8edc7368d38147f` |
| Also applies to | `0f3830f544` (the four touched files are byte-identical at both commits) |
| Public base image | `lmsysorg/sglang:nightly-dev-20261214-42783e2d` |
| Base digest (index) | `sha256:984d5cb098216c522aba2462c3e4becf8f3e2cc8d96cce6ac4b85924fa4a5354` |

The four files that change (three production, one test) are in `patched-files/`, with the pristine versions at
the pin in `pristine-at-pin/` and checksums in `SHA256SUMS.patched`.

## Use it

1. **Same base as the pin: build the image.**

       docker build -f docker/Dockerfile -t qwen4-sglang-decisions .

   Then launch it the way you launch SGLang today. Nothing about the launch changes.

2. **Your own checkout, at or near the pin: apply the patches.** B is stacked on A, so apply them in order with
   PATCH_REPO="$(pwd)"
   SGLANG_REPO="/path/to/sglang"

   git -C "$SGLANG_REPO" am \
         "$PATCH_REPO"/patches/A-fix-refusal/*.patch \
         "$PATCH_REPO"/patches/B-quality/*.patch

   (`git apply --check` on both files at once does not work, because it cannot see A's changes when it checks B.)

3. **Your SGLang has moved: have your agent port it.** Give it `AGENT_INSTRUCTIONS.md`. The tests in `tests/`
   are the contract.

## Check it

The tests run offline inside the image and need two small tokenizer sets, not the 44 GB model: the Qwen4 tokenizer
files (the real-tokenizer suite) and the Qwen3.5 tokenizer (the upstream-style suite uses it as a stand-in for a
generic chat model). `scripts/prepare-tests.sh` downloads exactly those files at pinned revisions (about 30 MB),
checks them against `tests/QWEN4_TOKENIZER.sha256` and `tests/QWEN35_TOKENIZER.sha256`, and the runner checks them
again (exit 2 if the revision is not cached, 3 if a file differs).

    scripts/prepare-tests.sh /mnt/models/huggingface
    tests/run_tests.sh qwen4-sglang-decisions /mnt/models/huggingface

The directory argument is the Hugging Face cache itself, the one that contains `hub/`. In the compose files,
`PATH_MODEL_STORAGE` is its parent: with `PATH_MODEL_STORAGE=/mnt/models` the cache is `/mnt/models/huggingface`.
`DECISIONS_TEST_TOKENIZER` is only needed if you want a different cached Qwen3.5 tokenizer.

Last run on the image built from this repo's Dockerfile: 45/45 real-tokenizer tests and 41 passed, 0 skipped
in the upstream-style file.

Live, against a running server (a real response from the patched image):
(Captured on the benchmark launch: served name `Qwen3`, port 9255. With `docker/compose.yml` use `"model":"Qwen4"` and port 8000.)

    curl -s http://127.0.0.1:9255/v1/systemone -H 'Content-Type: application/json' -d '{
      "model":"Qwen3",
      "state":{"query":"how tall is mount everest",
               "passage":"Mount Everest rises 8,849 metres above sea level on the border of Nepal and China."},
      "questions":{"relevance":{"type":"score","instructions":"How well does this passage answer the search query?",
        "criteria":["Not Relevant: the passage does not address the query.","Related: same topic but does not answer it.",
                    "Highly Relevant: substantially answers the query.","Perfect: a complete, direct answer."]}}}'

returned `score` 2.9986, `probabilities` {"0": 2.3e-05, "1": 6.6e-05, "2": 0.00117, "3": 0.99874} and
`x_label_mass` 0.9996. A healthy answer has `x_label_mass` near 1.

## Limits you should know before relying on this

- **Variance.** Answers are not bit-stable across a cold request, an immediate repeat (radix-cache hit) and a
  batched request. This is hybrid-model behavior that SGLang documents, and it shows on stock Qwen3.8 as
  well. Per item, the standard deviation of the winner's probability across those four states averages 3.5 to
  6.1 percentage points on Qwen4 (RMS 6.5 to 8.2), concentrated on low-confidence items. Accuracy across the
  four states is stable to 0.2 to 0.4 points. Cold requests repeat exactly. Details and the Qwen3.8 comparison
  are in [docs/RESULTS.md](docs/RESULTS.md). Disabling the radix cache removes it, and also removes the cache.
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

## Layout

    AGENT_INSTRUCTIONS.md   how to port or verify this on a changed SGLang
    patches/                A (regression) and B (answer reading), git format-patch, apply in order
    patched-files/          the four files after both patches; SHA256SUMS.patched
    pristine-at-pin/        the same four files at the pin
    docker/Dockerfile       public base by digest + the three production files
    docker/compose.yml      minimal launch (one GPU, no speculative decoding); not yet launched, see its header
    docker/compose.benchmark.yml, .env.example   the exact launch the numbers were measured with
    scripts/prepare-tests.sh   downloads only the tokenizer files the tests need (no model weights)
    tests/                  real-tokenizer suite, fixtures, run_tests.sh, QWEN4_TOKENIZER.sha256
    bench/, results/        scripts and per-item data behind docs/RESULTS.md
    docs/RESULTS.md         numbers, protocol, caveats
    docs/ENVIRONMENT.md     hardware, versions, launch arguments, what else was running
    docs/REPRODUCE.md       exact commands for the benchmark scripts, in order

The benchmark scripts need an external harness (`JEV_BENCH`) for the datasets and request rendering, which is
not included. Set `SGLANG_HOST` / `SGLANG_PORT` for your server. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives the
exact invocation, and "Benchmark attribution" below says which harness version produced the numbers.

## Benchmark attribution

The datasets, request rendering and scoring used in `docs/RESULTS.md` come from the benchmark harness
**jev-decision-bench** by Tenkei: https://github.com/Tenkei/jev-decision-bench, version `v0.1.0`, commit
`b2c6e67bf3ae0e30d4eed4a5e438c4c4c78b212a` (clean checkout). The experiment packages used, with the dataset
revisions the harness pins:

| experiment | dataset | pinned revision | license recorded by the harness |
|---|---|---|---|
| `hatecheck-noul-v0` | HateCheck, full 3,728-case suite (Röttger et al.), https://github.com/paul-rottger/hatecheck-data | `3490854f969111a32c55c05f0d9788b471337fa9` | CC-BY-4.0 |
| `banking77-choice-v0` | BANKING77 test split, 3,080 queries, 77 intents (PolyAI), https://github.com/PolyAI-LDN/task-specific-datasets | `57ec275d8078af65b7731c2a98be812d844a6d6b` | CC-BY-4.0 |
| `trec-score-v0` | TREC 2019 Deep Learning passage ranking, 1,600 balanced NIST-judged query/passage pairs, https://trec.nist.gov/data/deep2019.html (MS MARCO passages) | `trec-dl-2019-passage` | `NOASSERTION` |

The JEV comparison figures come from runs of the hosted JEV service (`jev-latest`) made through that harness
with our own credential; they are the service owner's results, published here as aggregates only. This repo
redistributes no dataset text and no per-item JEV output. Its per-item files contain item ids and our own
model's probabilities only. The TREC source terms are not declared by the harness, so check them before you
redistribute any TREC text or derived text. This repo is not affiliated with Tenkei, JEV, the dataset authors,
or SGLang.

## License and provenance

The patched files derive from SGLang (Apache-2.0); see `LICENSE`. The patches and notes were written with AI
assistance (Hermes Agent) and run and reviewed by the repo owner.

Use this repo at your own risk.  Author not responsible for any issues you encounter.  Void where prohibited.  Mileage may vary.
