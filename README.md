# qwen4-sglang-decisions

Get typed answers (yes/no, pick-one, 0-to-N score) from a Qwen4 model served by SGLang, in one request,
with the probabilities of each answer and a number that tells you how much of the model's next-token
probability those answers cover.

On a recent SGLang build, `/v1/decisions` and `/v1/systemone` refuse every Qwen4 request. This repo is two
patches that make them work, a Docker recipe, the tests, and the measurements behind them. It is a working
copy for anyone who needs it now: not upstream, not endorsed by the SGLang team, and it will go stale as
SGLang moves ([check whether it still applies to yours](#does-it-apply-to-your-sglang)).

## What a call looks like

Ask a question about a piece of text, get probabilities back. One request, no parsing of generated text:

    curl -s http://127.0.0.1:8000/v1/decisions -H 'Content-Type: application/json' -d '{
      "input": "I was charged twice for my March invoice and nobody has answered my emails.",
      "questions": [{"id": "is_complaint", "type": "yes_no",
                     "question": "Is the customer complaining about something?"}]}'

returns, trimmed (one real run; the exact digits vary a little between runs):

    {"answers": {"is_complaint": {"type": "yes_no",
        "probabilities": {"yes": 0.999, "no": 0.001}, "label_mass": 0.9998}}, ...}

`probabilities` is how the model splits its answer between the labels. `label_mass` is how much of its
next-token probability the labels account for (more below). The three question types:

- `yes_no`: two labels.
- `choice`: you give names (and optional descriptions); you get a probability per name. Good for routing and
  classification.
- `score`: you give ordered level descriptions; you get a probability per level and an expected score.

Several questions about the same text can go in one request. Images can be attached.

## Try it

1. **Run a server with the patches.** The minimal launch is [docker/compose.yml](docker/compose.yml)
   (one GPU, port 8000, served name `Qwen4`; it has not been launched yet, see its header). Build the image
   first: `docker build -f docker/Dockerfile -t qwen4-sglang-decisions .`. The exact launch the benchmark
   numbers came from is [docker/compose.benchmark.yml](docker/compose.benchmark.yml); do not start there.
2. **Send the example payloads.** They are in [examples/payloads/](examples/payloads/):

        examples/python/decide.py examples/payloads/*.json --url http://127.0.0.1:8000

   The client uses only the Python standard library. Each payload is also a plain `curl -d @file`.

## Examples

Real output from the benchmark server (`RadixArk/Qwen4-35B-A3B-NVFP4`, this repo's patched image), one run.
Your digits will differ in the third decimal, and sometimes more, see "How far to trust a number".

| payload | what it shows | result |
|---|---|---|
| `01-yes-no` | one yes/no question | yes 0.998, `label_mass` 0.9999 |
| `02-choice` | route a support message to a team | `account` 1.000, `label_mass` 1.0000 |
| `03-score` | rate a passage against a query, four levels | score 2.993, `label_mass` 0.9952 |
| `04-routing` | pick the workflow for an ops request | `incident-response` 1.000 |
| `05-multiple-questions` | three questions about one text | yes 0.992, yes 0.915, yes 0.998 |
| `06-image` | a question about an attached image (a plain red square) | yes 0.818, `label_mass` 0.9310 |
| `07-label-mass-low` | what a low `label_mass` looks like | refund: yes 0.771, `label_mass` **0.0353** |
| `07-label-mass-high-but-wrong` | a nonsense question that still has a high `label_mass` | planet: jupiter 0.721, `label_mass` 0.9957 |

The last two are there on purpose. They show the two things `label_mass` does not tell you.

## How far to trust a number

- **`label_mass` is a coverage check, not a confidence.** Near 1 means the answer labels cover what the model
  would write next. It says nothing about whether the answer is right: example `07-label-mass-high-but-wrong`
  asks which planet a recipe is about and gets `label_mass` 0.9957. A low value means the model wanted to
  write something other than a label (example `07-label-mass-low`: asked whether a translation request is a
  refund request, only 3.5% of the mass lands on yes/no). The server never refuses on `label_mass`; you pick
  the threshold. Details and two real low-mass items: [docs/LIMITS.md](docs/LIMITS.md).
- **It is conditional.** The labels are read at the position after the model opens its answer with a bold
  marker (`**`), which Qwen4 does often. On HateCheck that read was the better classifier, on two other sets
  it was equal or better; the measurement is in [docs/LIMITS.md](docs/LIMITS.md).
- **Repeat requests are not bit-identical.** The same request can differ a few points between a cold request,
  a cache hit and a batched one (SGLang documents this for hybrid models). Example `07` on one recipe gave
  jupiter 0.84 and then 0.56 on an identical repeat. A cold request repeats exactly.
- **Wording matters a lot.** A reworded version of one of my own questions moved a yes probability from
  0.245 to 0.995 on the same text. Test your phrasing on real examples before relying on it.
- **Text and images only; thinking is off and fixed** (a request that turns it on gets a 400). One image
  case is untested (an image whose expanded size exceeds the input limit); see LIMITS.

## Does it apply to your SGLang?

    scripts/check-compatibility.sh /path/to/sglang --server http://127.0.0.1:8000

is read-only (your checkout is copied, never edited). It reports whether the patches still apply to your
checkout, which of the four touched files changed since the pin, and whether your server refuses the request
(the symptom patch A fixes). Add `--json` for tools. As of 2026-12-15, patch A applies to the pin
(`42783e2df`) and does **not** apply cleanly to upstream `main` at `b882a9c8`, where `serving_decisions.py` has
moved by 11 lines; the refusal guard it removes is still there. If yours has moved too, give your coding
agent [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md).

Tested on: `RadixArk/Qwen4-35B-A3B-NVFP4`, TP=1, one NVIDIA RTX PRO 6000 Blackwell Max-Q (97,887 MiB, 300 W)
that the server had to itself, thinking off, SGLang `42783e2df` (nightly 2026-12-14), amd64. The host had two
other GPUs in use by other services, so it was not idle. Nothing else has been tried. Hardware, versions and
load: [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md); commands to repeat the measurements:
[docs/REPRODUCE.md](docs/REPRODUCE.md).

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

## Limits, in short

The full text, with numbers, is in [docs/LIMITS.md](docs/LIMITS.md).

- Answers are not bit-stable across cold, cache-hit and batched requests (3.5 to 6.1 points of spread per item
  on Qwen4, mostly on low-confidence items; accuracy is stable to 0.2 to 0.4).
- Quality is a patch, not tuning: HateCheck 91.4%, BANKING77 79.2%, TREC nearest-tier 43.9% on single passes.
  Stock Qwen3.8-27B on the same code path scores 92.8%, 80.6% and 48.0%.
- Reading after `**` is a design choice, not the model's ordinary first-token answer. LIMITS has the
  measured comparison.
- `label_mass` is conditional on that prefix and is not a calibrated confidence.
- Test-only environment variables (`DECISIONS_TEST_TOKENIZER`, `QWEN4_TOKENIZER_PATH`) are left in on purpose;
  neither is read by the production files.
- Oversized images are untested. SGLang #57851 edits the same region as patch B and will conflict with it.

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
    docs/LIMITS.md          variance, the design question behind patch B, label_mass, untested cases
    examples/               request payloads and a standard-library client (see "Examples")
    scripts/check-compatibility.sh   do the patches still apply to your SGLang? (--json for tools)
    .github/                CI checks and issue templates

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
