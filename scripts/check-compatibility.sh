#!/usr/bin/env bash
# Does this repo's patch set still apply to your SGLang checkout, and does your server need it?
#
#   scripts/check-compatibility.sh /path/to/sglang                 # patches vs your checkout
#   scripts/check-compatibility.sh /path/to/sglang --json
#   scripts/check-compatibility.sh --server http://127.0.0.1:8000  # probe a running server
#   scripts/check-compatibility.sh /path/to/sglang --server URL --json
#
# Read-only: your checkout is never modified (the four files are copied to a temp dir and patched there).
# Exit status: 0 = patches apply, 1 = they do not (port needed), 2 = usage or environment problem.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN="42783e2dfaafb7f53327d5e7b8edc7368d38147f"
FILES=(
  python/sglang/srt/entrypoints/openai/protocol.py
  python/sglang/srt/entrypoints/openai/serving_decisions.py
  python/sglang/srt/entrypoints/systemone/serving.py
  test/registered/unit/entrypoints/openai/test_serving_decisions.py
)
SGL=""; SERVER=""; JSON=0
while [ $# -gt 0 ]; do
  case "$1" in
    --json) JSON=1 ;;
    --server) SERVER="${2:-}"; shift ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) SGL="$1" ;;
  esac; shift
done
[ -n "$SGL" ] || [ -n "$SERVER" ] || { sed -n 2,12p "$0" >&2; exit 2; }

declare -A R   # results, emitted at the end
R[pin]="$PIN"; R[checkout]=""; R[checkout_commit]=""; R[files_changed_since_pin]=""; R[patch_a]="skipped"; R[patch_b]="skipped"
R[server_decisions]="skipped"; R[server_http]=""; R[server_message]=""; R[verdict]=""
rc=0

if [ -n "$SGL" ]; then
  git -C "$SGL" rev-parse --git-dir >/dev/null 2>&1 || { echo "not a git checkout: $SGL" >&2; exit 2; }
  R[checkout]="$SGL"; R[checkout_commit]="$(git -C "$SGL" rev-parse HEAD)"
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  changed=()
  for f in "${FILES[@]}"; do
    mkdir -p "$tmp/w/$(dirname "$f")"
    if ! git -C "$SGL" show "HEAD:$f" > "$tmp/w/$f" 2>/dev/null; then
      echo "missing in your checkout: $f" >&2; exit 2
    fi
    cmp -s "$tmp/w/$f" "$REPO/pristine-at-pin/$f" || changed+=("$f")
  done
  R[files_changed_since_pin]="${changed[*]:-}"
  git -C "$tmp/w" init -q && git -C "$tmp/w" -c user.name=c -c user.email=c@c add -A \
    && git -C "$tmp/w" -c user.name=c -c user.email=c@c commit -qm base
  # Apply the diff parts of each patch with git apply (git am would also work, apply is quieter).
  if git -C "$tmp/w" apply --check "$REPO"/patches/A-fix-refusal/*.patch 2>"$tmp/a.err"; then
    R[patch_a]="applies"
    git -C "$tmp/w" apply "$REPO"/patches/A-fix-refusal/*.patch
    git -C "$tmp/w" -c user.name=c -c user.email=c@c commit -qam A
    if git -C "$tmp/w" apply --check "$REPO"/patches/B-quality/*.patch 2>"$tmp/b.err"; then R[patch_b]="applies"
    else R[patch_b]="conflicts"; rc=1; fi
  else
    R[patch_a]="conflicts"; R[patch_b]="not tried (needs A)"; rc=1
  fi
fi

if [ -n "$SERVER" ]; then
  body='{"input":"The crate holds one apple.","questions":[{"id":"q","type":"yes_no","question":"Is there an apple?"}]}'
  out="$(curl -s -m 60 -o /dev/stdout -w '\n%{http_code}' "${SERVER%/}/v1/decisions" -H 'Content-Type: application/json' -d "$body" 2>/dev/null)"
  code="${out##*$'\n'}"; resp="${out%$'\n'*}"
  R[server_http]="$code"
  case "$code" in
    200) R[server_decisions]="works" ;;
    400) R[server_decisions]="refused"; R[server_message]="$(printf '%s' "$resp" | head -c 200)" ;;
    000) R[server_decisions]="unreachable" ;;
    *)   R[server_decisions]="error"; R[server_message]="$(printf '%s' "$resp" | head -c 200)" ;;
  esac
fi

if [ "${R[patch_a]}" = "conflicts" ] || [ "${R[patch_b]}" = "conflicts" ]; then
  R[verdict]="port needed: a patch no longer applies to your checkout (see AGENT_INSTRUCTIONS.md)"
elif [ "${R[server_decisions]}" = "works" ]; then
  R[verdict]="your server answers /v1/decisions (it is either already patched or never had the refusal); this probe cannot tell which"
elif [ "${R[server_decisions]}" = "refused" ]; then
  R[verdict]="your server refuses the request (the symptom patch A fixes)"
elif [ "${R[patch_a]}" = "applies" ]; then
  R[verdict]="patches apply to your checkout"
fi
[ "${R[server_decisions]}" = "unreachable" ] && rc=2

if [ "$JSON" = 1 ]; then
  for k in "${!R[@]}"; do export "CC_$k=${R[$k]}"; done
  CC_exit="$rc" python3 -c '
import json, os
d = {k[3:]: v for k, v in os.environ.items() if k.startswith("CC_")}
d["files_changed_since_pin"] = d.get("files_changed_since_pin", "").split()
d["exit"] = int(d["exit"])
print(json.dumps(d, indent=2, sort_keys=True))'
else
  echo "pinned SGLang commit : ${R[pin]}"
  if [ -n "${R[checkout]}" ]; then
    echo "your checkout        : ${R[checkout]} @ ${R[checkout_commit]:0:12}"
    echo "files changed since the pin (of 4): ${R[files_changed_since_pin]:-none}"
    echo "patch A (refusal fix): ${R[patch_a]}"
    echo "patch B (answer reading, needs A): ${R[patch_b]}"
  fi
  if [ -n "$SERVER" ]; then
    echo "server $SERVER /v1/decisions: ${R[server_decisions]} (HTTP ${R[server_http]})"
    [ -n "${R[server_message]}" ] && echo "  ${R[server_message]}"
  fi
  echo "verdict: ${R[verdict]:-nothing to conclude}"
fi
exit "$rc"
