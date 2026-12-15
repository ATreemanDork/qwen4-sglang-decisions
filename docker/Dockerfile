# sglang nightly at 42783e2df + the Qwen4 decisions patch (A + B).
# Base is public: lmsysorg/sglang:nightly-dev-20261214-42783e2d (index digest below; amd64 config c94954b8...).
# Build from the repo root:  docker build -f docker/Dockerfile -t qwen4-sglang-decisions .
FROM lmsysorg/sglang@sha256:984d5cb098216c522aba2462c3e4becf8f3e2cc8d96cce6ac4b85924fa4a5354
LABEL org.opencontainers.image.title="sglang + Qwen4 decisions patch" \
      org.opencontainers.image.description="sglang 42783e2df with /v1/decisions and /v1/systemone working on Qwen4 (native token ids, bold-marker label read)" \
      sglang.base.commit="42783e2dfaafb7f53327d5e7b8edc7368d38147f"
COPY patched-files/python/sglang/srt/entrypoints/openai/serving_decisions.py /sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/serving_decisions.py
COPY patched-files/python/sglang/srt/entrypoints/openai/protocol.py          /sgl-workspace/sglang/python/sglang/srt/entrypoints/openai/protocol.py
COPY patched-files/python/sglang/srt/entrypoints/systemone/serving.py        /sgl-workspace/sglang/python/sglang/srt/entrypoints/systemone/serving.py
# Stale bytecode from the base layer must not shadow the patched modules; compile now so a syntax error fails the build.
RUN D=/sgl-workspace/sglang/python/sglang/srt/entrypoints \
 && rm -f $D/openai/__pycache__/serving_decisions*.pyc $D/openai/__pycache__/protocol*.pyc $D/systemone/__pycache__/serving*.pyc \
 && python3 -m py_compile $D/openai/serving_decisions.py $D/openai/protocol.py $D/systemone/serving.py
