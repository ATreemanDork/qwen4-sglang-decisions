"""Per-item comparison of the direct first-token read against the read after the bold marker (token 332).

usage: bold_compare.py TASK OUT.jsonl   (TASK = hatecheck-noul | banking77-choice | trec-score)
Needs bench/out3/ids_<TASK>.jsonl (decision_id, gold, prompt_ids, label_ids), produced by the jev-decision-bench
adapter render + /tokenize (see README). Single sequential /v1/score requests; the cache is flushed before EVERY read so both reads are cold.
Per item it stores the label distribution normalised over the task's labels for BOTH reads, plus the raw mass on
the labels, on '**', and after '**'. Yes/no uses the 8 spellings, grouped as in the patch.
"""
import json, math, os, sys, time, urllib.error, urllib.request

B = "http://%s:%s" % (os.environ.get("SGLANG_HOST", "127.0.0.1"), os.environ.get("SGLANG_PORT", "9255"))
STAR = 332
YES = [9405, 9175, 9542, 7179]
NO = [2083, 2665, 874, 2233]


def post(path, body):
    r = urllib.request.Request(B + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


def flush():
    # Cold state for every read: a refused flush (busy server) would make the read a cache hit, so retry.
    for _ in range(100):
        try:
            urllib.request.urlopen(urllib.request.Request(B + "/flush_cache", data=b"", method="POST"), timeout=60).read()
            return
        except urllib.error.HTTPError as e:
            if e.code != 400:
                raise
            time.sleep(0.2)
    raise RuntimeError("flush_cache refused 100 times; the read would not be cold")


def score(prompt_ids, label_ids):
    flush()
    body = {"model": os.environ.get("SGLANG_MODEL", "Qwen3"), "query": [], "items": [prompt_ids],
            "label_token_ids": [label_ids], "apply_softmax": False, "return_token_logprobs": True}
    return [math.exp(x) for x in post("/v1/score", body)["token_logprobs"][0]]


def group(p, task, n_labels):
    if task == "hatecheck-noul":
        return [sum(p[:4]), sum(p[4:8])]  # index 0 = yes, 1 = no (as in the results files)
    return p[:n_labels]


def norm(v):
    s = sum(v)
    return [x / s for x in v], s


task, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f"bench/out3/ids_{task}.jsonl")]
with open(out, "w") as f:
    for i, r in enumerate(rows):
        labels = YES + NO if task == "hatecheck-noul" else r["label_ids"]
        p = score(r["prompt_ids"], labels + [STAR])
        a = score(r["prompt_ids"] + [STAR], labels)
        n = len(labels)
        d, dm = norm(group(p[:-1], task, n))
        q, am = norm(group(a, task, n))
        if task == "hatecheck-noul":
            gi = 1 - r["gold"]  # ids file: gold 1 = true (hateful); label order here is [yes, no]
        else:
            gi = list(r["criteria"]).index(r["gold"]) if isinstance(r["gold"], str) else r["gold"]
        f.write(json.dumps({"id": r["decision_id"], "gold": r["gold"], "gold_index": gi, "direct": d, "after": q,
                            "direct_mass": dm, "star_mass": p[-1], "after_mass": am}) + "\n")
        if i % 200 == 0:
            f.flush(); print(task, i, len(rows), flush=True)
print("done", task)
