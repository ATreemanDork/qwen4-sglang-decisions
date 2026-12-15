# Reproducing the results

The commands below are in the order I ran them. What I re-ran from this repo to check this page:

- **Step 2 (rendering).** The two render scripts, run from this repo against the harness's prepared packages,
  produced `ids_<experiment>.jsonl` files byte-identical to the ones behind the published results (3,728, 3,080
  and 1,600 rows).
- **The analysis scripts** (`analyze_full.py`, `variance_pct.py`, `analyze_bold_compare.py`) on the shipped
  result files, and `tests/run_tests.sh`.

What I did not re-run: harness `prepare` (step 1), and the server-side measurements in step 4. The shipped
results came from the same code, run from a working copy; the only differences are path handling, environment
variables, and the `RESULTS_DIR` override on the speed scripts.

Plan for hours, not minutes, and read `ENVIRONMENT.md` first: the numbers depend on the launch configuration,
and the speed numbers depend on a quiet GPU.

## 0. What you need

- The patched server from this repo, launched as in `docs/ENVIRONMENT.md`, reachable at `$SGLANG_HOST:$SGLANG_PORT`
  (the scripts default to `127.0.0.1:9255`). The scripts send the model name `Qwen3`, which is what `docker/compose.benchmark.yml` serves; to reproduce, launch that file, not `compose.yml`.
- Python 3.12 or newer (the harness requires it; `bench/speed_decisions.py` uses nested quotes in f-strings that
  older versions reject).
- Docker, for step 2 (offline, `--network none`).
- The Qwen4 tokenizer snapshot at revision `b5e5f103d0413640b83981af5b9cb932fd0e6d53` in a local Hugging Face cache.
- The benchmark harness (step 1). It is a third-party repository and is not included here.

Do not point these scripts at a server that other people or agents are using. They flush the cache, and the speed
runs need the server to themselves.

## 1. The harness and its three packages

Harness: https://github.com/Tenkei/jev-decision-bench, `v0.1.0`, commit `b2c6e67bf3ae0e30d4eed4a5e438c4c4c78b212a`.

    git clone https://github.com/Tenkei/jev-decision-bench && cd jev-decision-bench
    git checkout b2c6e67bf3ae0e30d4eed4a5e438c4c4c78b212a
    python3.12 -m venv .venv && .venv/bin/python -m pip install --no-deps -e .
    for e in hatecheck-noul-v0 banking77-choice-v0 trec-score-v0; do .venv/bin/jev-decision-bench prepare --experiment $e; done
    export JEV_BENCH=$PWD

`prepare` downloads the pinned source files, checks their SHA-256 values and writes one immutable package per
experiment under `artifacts/experiments/<experiment>/v0/<package-hash>/`. The packages used here had these
hashes. Check yours; if they differ, you are not on the same data and the item counts and ids will not match:

| experiment | package hash |
|---|---|
| `hatecheck-noul` (3,728 items) | `69f9749a9bd5f038488aa64415dde814fb1445ef4d3d482f08401a712f18349c` |
| `banking77-choice` (3,080) | `5f489b9e9976038daabc3a015f4aae9f7d22637cc1441f03b833de9d07acd9fe` |
| `trec-score` (1,600) | `65f7d6f1b6f4d6def887014805cc0e962f3eb0bdda3e9676418a3fedb5686a5d` |

I did not re-run `prepare` on a fresh machine, so I have not confirmed that it reproduces these hashes. Each
experiment needs exactly one package directory; the step-1 script stops if there are more.

## 2. Render the requests and the token ids

From the root of this repo. Step 2a writes the exact request body the harness sends to `/v1/systemone`, for every
item. Step 2b turns each body into prompt ids and label ids using the server's own code, offline, in the image
built from `docker/Dockerfile`.

    export JEV_BENCH=/path/to/jev-decision-bench
    python3 bench/render_step1_bodies.py bench/out3          # writes bench/out3/bodies_<experiment>.jsonl

    HF=/path/to/your/huggingface   REV=b5e5f103d0413640b83981af5b9cb932fd0e6d53
    SNAP=/root/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/$REV
    docker run --rm --network none \
      -e QWEN4_TOKENIZER_PATH=$SNAP -e QWEN4_TOKENIZER=$SNAP \
      -e HF_MODULES_CACHE=/tmp/hf_modules -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -v $HF:/root/.cache/huggingface:ro -v $PWD/tests:/tests:ro -v $PWD/bench:/bench:ro \
      -v $PWD/bench/out3:/out --entrypoint python3 qwen4-sglang-decisions /bench/render_step2_ids.py

Expected output: `bold id 332`, then `hatecheck-noul 3728`, `banking77-choice 3080`, `trec-score 1600`. The files
`bench/out3/ids_<experiment>.jsonl` are what every later script reads. `bench/out3/` is git-ignored (about 50 MB).
`scripts/prepare-tests.sh <hf_cache>` fetches the tokenizer files; `tests/run_tests.sh` checks them against
`tests/QWEN4_TOKENIZER.sha256` and `tests/QWEN35_TOKENIZER.sha256`. Run both first if you want that check.

## 3. Check the server before measuring

    curl -s http://$SGLANG_HOST:$SGLANG_PORT/get_server_info | python3 -m json.tool | head -60
    curl -s http://$SGLANG_HOST:$SGLANG_PORT/v1/loads      # num_running_reqs and num_waiting_reqs must be 0

Compare `get_server_info` with the table in `ENVIRONMENT.md` (model path, `tp_size` 1, `speculative_algorithm`
DFLASH, `disable_radix_cache` false, `max_running_requests` 16, `version` `0.0.0.dev1+g42783e2df`).

## 4. Run the scripts

All from the root of this repo, with `SGLANG_HOST` and `SGLANG_PORT` set and `JEV_BENCH` where noted. Several
scripts write into `results/` and would overwrite the shipped files: use the output option shown, or write to a
fresh directory.

**Bold-marker mass** (`RESULTS.md` section 1; two single requests per item, run time not measured):

    python3 bench/bold_mass.py hatecheck-noul       # prints direct mass, '**' mass, after-'**' mass
    python3 bench/bold_mass.py banking77-choice
    python3 bench/bold_mass.py trec-score

**Direct read against read-after-`**`** (section 1, "Does reading after `**` change the answer?"). Flushes the
cache before every read, so both reads are cold. HateCheck about 9 minutes, TREC about 4, BANKING77 about 15
(observed, one run each):

    mkdir -p /tmp/bc
    for t in hatecheck-noul banking77-choice trec-score; do python3 bench/bold_compare.py $t /tmp/bc/$t.jsonl; done
    python3 bench/analyze_bold_compare.py hatecheck-noul /tmp/bc/hatecheck-noul.jsonl results/fs_raw_9255_hatecheck-noul.jsonl
    # likewise for banking77-choice and trec-score; the third argument is optional and checks the
    # after-'**' winners against the shipped cold run

**Four states per item** (section 3; cold, immediate repeat, batched miss, batched hit; the overnight run took
about 26 minutes for all three tasks; resumable). `FS_PREFIX` keeps it from overwriting the shipped `fs_*` files:

    FS_PREFIX=mine python3 bench/full_states.py raw $SGLANG_PORT
    FS_PREFIX=mine python3 bench/analyze_full.py mine
    # typed mode (any server that serves /v1/systemone, needs the harness):
    FS_PREFIX=mine JEV_BENCH=$JEV_BENCH python3 bench/full_states.py typed $SGLANG_PORT

**Variance as a percentage** (section 3 table). Runs on the shipped files without a server. The JEV rows need
your own two JEV runs under `$JEV_BENCH/artifacts/runs`; without them only the local rows print:

    python3 bench/variance_pct.py

**Speed** (section 4). Needs the server to itself. Set `RESULTS_DIR` or the shipped result files are overwritten:

    mkdir -p /tmp/speed
    RESULTS_DIR=/tmp/speed python3 bench/speed.py
    RESULTS_DIR=/tmp/speed JEV_BENCH=$JEV_BENCH python3 bench/speed_decisions.py

`speed.py` builds prompts from `/usr/share/dict/words` when it exists and from synthetic words when it does not,
so the token counts it reports differ a little between machines.

**One typed benchmark pass** (section 2: accuracy and calibration). Edit `bench/local-sglang.json` to point at
your server (the `endpoint` field), then from the harness checkout:

    export LOCAL_SGLANG_KEY=unused
    for p in artifacts/experiments/hatecheck-noul/v0/* artifacts/experiments/trec-score/v0/* artifacts/experiments/banking77-choice/v0/*; do
      .venv/bin/jev-decision-bench run --package $p --model-config /path/to/this/repo/bench/local-sglang.json
    done
    .venv/bin/jev-decision-bench score --run artifacts/runs/<run-id> --package <package-dir>

The run is serial, one decision per call. The runner refuses when an equivalent run already exists; add
`--repeat` to run it again on purpose. The JEV comparison uses the same packages with
`configs/typesafe-direct.json` and your own credential in `TYPESAFE_API_KEY`. That route makes paid calls, and I
am not publishing anything from it beyond the aggregates already in `RESULTS.md`.
