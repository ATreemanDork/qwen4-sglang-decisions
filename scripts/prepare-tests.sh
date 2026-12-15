#!/bin/sh
# Downloads ONLY the small files the offline test suites need (about 30 MB, not the 44 GB model) into a Hugging Face
# cache directory, checks them against the pinned checksums, and prints the command to run the tests.
#
# usage: scripts/prepare-tests.sh [hf_cache_dir]        (default: $HOME/.cache/huggingface)
#
# hf_cache_dir is the Hugging Face cache ITSELF (the directory that contains hub/). It is the same directory you pass
# to tests/run_tests.sh. It is NOT the compose PATH_MODEL_STORAGE, which is its parent: if
# PATH_MODEL_STORAGE=/mnt/models and the cache is /mnt/models/huggingface, pass /mnt/models/huggingface here.
# Needs the `hf` command (pip install -U huggingface_hub) and network access; the tests themselves run offline.
set -eu
HF=${1:-$HOME/.cache/huggingface}
HERE=$(cd "$(dirname "$0")/.." && pwd)
Q4=RadixArk/Qwen4-35B-A3B-NVFP4;  Q4REV=b5e5f103d0413640b83981af5b9cb932fd0e6d53
Q35=Qwen/Qwen3.5-35B-A3B;         Q35REV=2508b2437e382c605eb0fc52b83f5545960f6b4a
command -v hf >/dev/null || { echo "need the 'hf' command: pip install -U huggingface_hub" >&2; exit 1; }
export HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$HF/hub"
# Qwen4: the model's own tokenizer and chat encoder (what the real-tokenizer suite checks against).
hf download "$Q4" --revision "$Q4REV" --cache-dir "$HF/hub" \
  --include tiktoken.model --include tokenization_qwen4.py --include tokenizer_config.json \
  --include encoding_qwen4.py --include config.json --include 'tokenizer-compat/*' >/dev/null
# Qwen3.5: the upstream-style suite (test_serving_decisions.py) hard-codes this tokenizer as a stand-in for a
# generic chat model. It is a different model family from Qwen4 and is only used to test the generic code paths.
hf download "$Q35" --revision "$Q35REV" --cache-dir "$HF/hub" \
  --include 'tokenizer*' --include vocab.json --include merges.txt --include chat_template.jinja \
  --include config.json --include generation_config.json --include '*preprocessor_config.json' >/dev/null
# `hf download --revision <sha>` writes no refs/main, and the suites look the model up by repo name while offline.
for pair in "models--RadixArk--Qwen4-35B-A3B-NVFP4:$Q4REV" "models--Qwen--Qwen3.5-35B-A3B:$Q35REV"; do
  mkdir -p "$HF/hub/${pair%%:*}/refs"; printf '%s' "${pair##*:}" > "$HF/hub/${pair%%:*}/refs/main"
done
S4="$HF/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/$Q4REV"
S35="$HF/hub/models--Qwen--Qwen3.5-35B-A3B/snapshots/$Q35REV"
(cd "$S4"  && sha256sum -c --quiet "$HERE/tests/QWEN4_TOKENIZER.sha256")  || { echo "Qwen4 tokenizer files do not match the pinned checksums" >&2; exit 3; }
(cd "$S35" && sha256sum -c --quiet "$HERE/tests/QWEN35_TOKENIZER.sha256") || { echo "Qwen3.5 tokenizer files do not match the pinned checksums" >&2; exit 3; }
echo "ready: tokenizer files present and verified in $HF"
echo "next:  tests/run_tests.sh <image> $HF"
