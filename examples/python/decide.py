#!/usr/bin/env python3
"""Call /v1/decisions with a JSON payload and print one line per answer.

Standard library only.

    decide.py ../payloads/02-choice.json
    decide.py ../payloads/02-choice.json --url http://127.0.0.1:8000
    SGLANG_URL=http://127.0.0.1:8000 decide.py ../payloads/*.json

Prints, per question: the answer (top label, or the expected score for a score question),
its probabilities, and label_mass. Exit status is 1 if any request failed.
"""
import argparse, json, os, sys, urllib.error, urllib.request


def call(url, payload, timeout=120):
    req = urllib.request.Request(url.rstrip("/") + "/v1/decisions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.URLError as e:
        if not isinstance(e, urllib.error.HTTPError):
            return 0, {"message": f"cannot reach {url}: {e.reason}"}
        body = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"message": body[:300]}
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"message": body[:300]}


def summarize(qid, a):
    probs = a["probabilities"]
    if a.get("type") == "score":
        head = f"score {a['score']:.3f}"
    elif a.get("type") == "choice":
        head = a.get("choice") or max(probs, key=probs.get)
    else:
        head = max(probs, key=probs.get)
    top = ", ".join(f"{k} {v:.3f}" for k, v in sorted(probs.items(), key=lambda kv: -kv[1])[:4])
    return f"  {qid:<18} {head:<20} label_mass {a['label_mass']:.4f}   [{top}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("payloads", nargs="+")
    ap.add_argument("--url", default=os.environ.get("SGLANG_URL", "http://127.0.0.1:8000"))
    args = ap.parse_args()
    failed = 0
    for path in args.payloads:
        code, body = call(args.url, json.load(open(path)))
        print(os.path.basename(path), f"-> HTTP {code}")
        if code != 200:
            failed += 1
            print("  ", json.dumps(body)[:300])
            continue
        for qid, a in body["answers"].items():
            print(summarize(qid, a))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
