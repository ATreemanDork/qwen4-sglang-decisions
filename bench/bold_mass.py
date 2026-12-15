"""How much first-token probability sits on the bold marker (token 332) vs the label tokens.

usage: bold_mass.py TASK   (TASK = hatecheck-noul | banking77-choice | trec-score)
Needs rendered prompt ids per item (bench/out3/ids_<TASK>.jsonl: prompt_ids, label_ids, gold), produced by the
jev-decision-bench adapter render + /tokenize. Single requests, cache cold or whatever the server has: run it
after a /flush_cache if you want cold numbers.
Reports, per task: mean mass on the direct labels, on '**', and on the labels AFTER '**' (what label_mass reports).
"""
import json, math, os, statistics as st, sys, urllib.request
B = "http://%s:%s" % (os.environ.get("SGLANG_HOST", "127.0.0.1"), os.environ.get("SGLANG_PORT", "9255"))
STAR = 332
YESNO = {"yes": 9405, "Yes": 9175, " yes": 9542, " Yes": 7179, "no": 2083, "No": 2665, " no": 874, " No": 2233}  # ids from /tokenize


def score(prompt_ids, label_ids):
    body = {"model": os.environ.get("SGLANG_MODEL", "Qwen3"), "query": [], "items": [prompt_ids],
            "label_token_ids": [label_ids], "apply_softmax": False, "return_token_logprobs": True}
    r = urllib.request.Request(B + "/v1/score", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return [math.exp(x) for x in json.load(urllib.request.urlopen(r, timeout=180))["token_logprobs"][0]]


task = sys.argv[1]
rows = [json.loads(l) for l in open(f"bench/out3/ids_{task}.jsonl")]
direct, bold, after = [], [], []
for r in rows:
    labels = list(YESNO.values()) if task == "hatecheck-noul" else r["label_ids"]
    p = score(r["prompt_ids"], labels + [STAR])
    direct.append(sum(p[:-1])); bold.append(p[-1])
    after.append(sum(score(r["prompt_ids"] + [STAR], labels)))
n = len(rows)
print(f"{task}: n={n} direct-label mass {st.mean(direct):.4f} | '**' {st.mean(bold):.4f} | labels after '**' {st.mean(after):.4f}")
print(f"  items with direct-label mass < 0.5: {sum(d < .5 for d in direct)} ({100*sum(d < .5 for d in direct)/n:.1f}%)")
