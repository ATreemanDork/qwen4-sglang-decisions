#!/bin/sh
# Runs both suites inside a built image, offline. usage: tests/run_tests.sh <image> [hf_cache_dir]
# <hf_cache_dir> is the Hugging Face cache itself (the directory that contains hub/). With compose it is
# $PATH_MODEL_STORAGE/huggingface, NOT PATH_MODEL_STORAGE. scripts/prepare-tests.sh downloads the small files needed (no model weights).
# DECISIONS_TEST_TOKENIZER (env) is only for using a different cached Qwen3.5 tokenizer than the pinned Qwen/Qwen3.5-35B-A3B.
# Needs the stock tokenizer files for RadixArk/Qwen4-35B-A3B-NVFP4 at the pinned revision in the HF cache (only tokenizer
# and chat-encoder files are read). Both suites get the same snapshot path; its files are checked against
# tests/QWEN4_TOKENIZER.sha256 first, so a different revision fails loudly instead of testing something else.
IMG=${1:?image}; HF=${2:-$HOME/.cache/huggingface}
REV=b5e5f103d0413640b83981af5b9cb932fd0e6d53
cd "$(dirname "$0")/.." || exit 1
SNAP="$HF/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/$REV"
[ -d "$SNAP" ] || { echo "Qwen4 tokenizer snapshot $REV not found under $HF/hub (cached: $(ls "$HF"/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots 2>/dev/null | tr '\n' ' '))" >&2; exit 2; }
(cd "$SNAP" && sha256sum -c --quiet "$OLDPWD/tests/QWEN4_TOKENIZER.sha256") || { echo "tokenizer files in $SNAP do not match tests/QWEN4_TOKENIZER.sha256" >&2; exit 3; }
SNAP_IN=/root/.cache/huggingface/${SNAP#"$HF"/}
T=/sgl-workspace/sglang/test/registered/unit/entrypoints/openai
docker run --rm --network none ${DECISIONS_TEST_TOKENIZER:+-e DECISIONS_TEST_TOKENIZER="$DECISIONS_TEST_TOKENIZER"} -e QWEN4_TOKENIZER_PATH="$SNAP_IN" -e QWEN4_TOKENIZER="$SNAP_IN" -e HF_MODULES_CACHE=/tmp/hf_modules -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -v "$HF":/root/.cache/huggingface:ro -v "$PWD/tests":/tests:ro \
  -v "$PWD/patched-files/test/registered/unit/entrypoints/openai/test_serving_decisions.py":$T/test_serving_decisions.py:ro \
  --entrypoint sh "$IMG" -c "python3 /tests/test_native_qwen4_decisions.py && python3 -m pytest -q $T/test_serving_decisions.py"
