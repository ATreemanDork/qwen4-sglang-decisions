# Test environment

Every number in `RESULTS.md` came from one server, one GPU, one configuration. This page says exactly what that
was, so you can tell how far your setup is from it. Nothing here was tuned for the tests.

## GPU and host

| | |
|---|---|
| GPU used by the server | one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, 97,887 MiB (95.6 GiB), 300 W power limit |
| Driver / CUDA | NVIDIA driver 615.71.09 (CUDA 13.4) |
| GPUs in the host | three of the same card; the container sees exactly one of them (through an NVIDIA CDI device, `nvidia.com/gpu=N`) |
| CPU / RAM | 2 x AMD EPYC 7V12, 64 cores each (256 threads), 251 GiB |
| OS / kernel | Linux 7.0.0-42-generic, Docker with the NVIDIA CDI runtime |
| GPU memory in use | `nvidia-smi` showed 86,840 and 86,935 MiB (about 85 GiB) on the two cards running the two Qwen servers; `--mem-fraction-static 0.85` of 97,887 MiB (95.6 GiB), plus runtime overhead. I did not record which of the two was this server. |

## Software in the image

| | |
|---|---|
| SGLang | `0.0.0.dev1+g42783e2df` (build commit `42783e2dfaafb7f53327d5e7b8edc7368d38147f`, image tag `lmsysorg/sglang:nightly-dev-20261214-42783e2d`) plus the A and B patches |
| PyTorch / CUDA in image | 2.15.0+cu134 / 13.4.1 |
| FlashInfer / NCCL | 0.7.6.post1 / 2.31.2 |

## Model files

| | |
|---|---|
| Model | `RadixArk/Qwen4-35B-A3B-NVFP4` at revision `b5e5f103d0413640b83981af5b9cb932fd0e6d53` (about 44 GB on disk) |
| Draft model for speculative decoding | `RadixArk/Qwen4-35B-A3B-Dflash2`. The cache holds two snapshots (`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, which is `main`, and `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`). Both point at the same weight and config files, so it does not matter which one loaded. |
| Served name | `Qwen3` (a leftover label; the benchmark scripts send it as the model name). `docker/compose.yml` uses `Qwen4`; use the benchmark compose to reproduce. |
| Tokenizer used by the tests | the model's own files at the revision above, checked by `tests/QWEN4_TOKENIZER.sha256` |

## Launch

The server was started with `docker/compose.benchmark.yml`, which is the real configuration with the network and
registry names removed. Fill in `docker/.env.example` and run:

    docker compose --env-file docker/.env -f docker/compose.benchmark.yml up -d

What the arguments mean in practice:

- **`--tp 1`, one GPU.** Nothing here was tested with tensor parallelism.
- **Radix cache on (the default).** The variance numbers in `RESULTS.md` depend on this. The server reports
  `mamba_radix_cache_strategy = extra_buffer`, `max_mamba_cache_size` unset, `page_size` 64, `schedule_policy` `fcfs`.
- **Speculative decoding on.** `DFLASH`, block size 4, block verification, draft KV cache in bf16. Speed figures
  in `RESULTS.md` section 4 include it. Quality figures should not depend on it, but I did not test with it off.
- **`--max-running-requests 16`, `--chunked-prefill-size 2048`, `--context-length 524288`.** The context length
  is above the model's native one and needs `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`. The decision tests
  use median prompts of 111 (HateCheck), 206 (TREC) and 1,263 (BANKING77) tokens and never get near it.
- **`--reasoning-parser auto`, `--tool-call-parser auto`.** The server reports both as `qwen4`.
- **`--mem-fraction-static` appears twice** (`.85` and `0.85`). Same value, so the second wins harmlessly. It is
  kept as run.
- **Linear-attention and quantization options** (`--qsa-indexer-dtype fp8_e4m3`, both `--linear-attn-*-backend
  flashinfer`, `--mamba-ssm-dtype bfloat16`, `--ple-offload-embedding`) are carried over from the existing
  deployment. I did not vary them and do not know which of them matter.
- **Container:** `shm_size 32g`, `ipc: host`, `memlock` unlimited, `SYS_NICE`.

The patch does not depend on any of these flags, but I only validated it with them. If you change one and see a
different result, that is a new finding, not a regression.

## What else was running while the numbers were taken

I can say this precisely, and no more broadly than the evidence allows.

- **Dedicated GPU.** The server had one GPU to itself. The host's other GPUs were in use by other services (a
  second Qwen server and other jobs), so the host was **not** idle. When I last looked, all three cards were at
  0% utilization, with 86,840, 86,935 and 18,554 MiB resident.
- **Speed runs** (`RESULTS.md` section 4): before each set the server reported 0 running and 0 queued requests
  (`/v1/loads`). That check was made at the start only. I did not audit the server log for the whole window, and I
  cannot say what the other GPUs and the CPUs were doing at that moment. A single request in those runs may have
  overlapped with unrelated traffic.
- **Overnight full-set runs** (the four-state variance and the typed benchmark runs): the job audited the server
  log for each window and found **zero requests from outside the job on the Qwen4 server**. During those windows a
  second server (Qwen3.8) was being benchmarked on another GPU, and a hosted-service run was in progress over the
  network, so the host as a whole was busy. The windows are in `results/overnight_windows.json` if you want the
  detail.
- **Bold-marker comparison runs** (`results/bold_compare_*`): idle at the start and end of each run (0 running, 0
  queued). No log audit.
- **Not measured at all:** GPU clocks, temperature or power draw during any run.

For a clean speed measurement, repeat `bench/speed.py` and `bench/speed_decisions.py` on a quiet host and
compare. I expect the same order, not the same digits.
