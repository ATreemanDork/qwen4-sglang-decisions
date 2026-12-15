"""Full-set cold / cache-hit / batched collection for one server, resumable.

usage: full_states.py MODE PORT [LIMIT] [--sample120]
  MODE raw   : raw /v1/score with the rendered Qwen4 ids (+ bold marker 332), Qwen4 servers only.
  MODE typed : /v1/systemone through the benchmark adapter, any server that serves the route.
Per item, in chunks of 8:
  cold  : flush_cache, then one request                      (miss, single)
  hit   : the same request again straight away               (hit, single)
  bmiss : flush_cache, then the 8 chunk items in flight      (miss, batched)
  bhit  : the same 8 again                                   (hit, batched)
Output: results/fs_<mode>_<port>_<task>.jsonl, one line per item:
  {id, gold, cold|hit|bmiss|bhit: {"p": [per-option probabilities], "mass": m}}  or {"id", "error"}
Resumable (skips ids already written). Nothing is skipped silently: failures are written as error lines.
"""
import concurrent.futures as cf
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request

MODE, PORT = sys.argv[1], int(sys.argv[2])
args = [a for a in sys.argv[3:] if not a.startswith("--")]
LIMIT = int(args[0]) if args else None
SAMPLE120 = "--sample120" in sys.argv
BASE = f"http://{os.environ.get('SGLANG_HOST', '127.0.0.1')}:{PORT}"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.environ.get("JEV_BENCH", "./jev-decision-bench")  # external harness checkout (not included)
STAR = 332
TASKS = ("hatecheck-noul", "trec-score", "banking77-choice")
RECFILE = {"hatecheck-noul": "records.noul.jsonl", "banking77-choice": "records.choice.jsonl", "trec-score": "records.score.jsonl"}
sys.path.insert(0, BENCH + "/src")


def flush():
    for attempt in range(5):
        for _ in range(100):
            try:
                urllib.request.urlopen(urllib.request.Request(BASE + "/flush_cache", data=b"", method="POST"), timeout=60)
                return
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                time.sleep(0.2)
        time.sleep(5)
    raise RuntimeError("flush_cache refused too often")


def gold_index(task, gold, criteria):
    if task == "hatecheck-noul":
        return 0 if gold else 1
    if task == "banking77-choice":
        return list(criteria.keys()).index(gold)
    return int(gold)


def post_json(path, body, timeout=180):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


# ---------- item sources ----------
def load_items(task):
    if MODE == "raw":
        rows = [json.loads(line) for line in open(f"{ROOT}/bench/out3/ids_{task}.jsonl")]
        items = [{"id": r["decision_id"], "gold": gold_index(task, r["gold"], r["criteria"]), "row": r} for r in rows]
    else:
        pkg = sorted(os.listdir(f"{BENCH}/artifacts/experiments/{task}/v0"))[0]
        path = f"{BENCH}/artifacts/experiments/{task}/v0/{pkg}/{RECFILE[task]}"
        recs = [json.loads(line) for line in open(path)]
        from jev_decision_bench.adapters import build_adapter

        cfg = json.load(open(f"{ROOT}/bench/local-sglang.json"))
        cfg["endpoint"] = BASE + "/v1/systemone"
        cfg["model_id"] = json.load(urllib.request.urlopen(BASE + "/v1/models", timeout=30))["data"][0]["id"]
        os.environ["LOCAL_SGLANG_KEY"] = "unused"
        ad = build_adapter(cfg)
        items = [{"id": r["decision_id"], "gold": gold_index(task, r["gold"], r["criteria"]), "body": ad.render(r), "criteria": r["criteria"]} for r in recs]
    return items


def sample120_ids():
    random.seed(5)
    out = {}
    for t in ("hatecheck-noul", "banking77-choice", "trec-score"):
        rows = [json.loads(line) for line in open(f"{ROOT}/bench/out3/ids_{t}.jsonl")]
        out[t] = [r["decision_id"] for r in random.sample(rows, 120)]
    return out


def read(task, item):
    for attempt in range(3):
        try:
            if MODE == "raw":
                r = item["row"]
                body = {"model": "Qwen3", "query": [], "items": [r["prompt_ids"] + [STAR]], "label_token_ids": [r["label_ids"]],
                        "apply_softmax": False, "return_token_logprobs": True}
                v = [math.exp(x) for x in post_json("/v1/score", body)["token_logprobs"][0]]
                g = [sum(v[j] for j in grp) for grp in r["groups"]]
                mass = sum(g)
                return {"p": [round(x / mass, 7) for x in g], "mass": round(mass, 7)}
            a = next(iter(post_json("/v1/systemone", item["body"])["answers"].values()))
            if "noul" in a and "probabilities" not in a:
                p = [a["noul"], 1 - a["noul"]]
            elif "choice" in a:
                p = [a["probabilities"][k] for k in item["criteria"].keys()]
            else:
                pr = a["probabilities"]
                p = list(pr.values()) if isinstance(pr, dict) else list(pr)
            return {"p": [round(x, 7) for x in p], "mass": a.get("x_label_mass")}
        except Exception as e:  # noqa: BLE001 - recorded, never swallowed
            last = repr(e)[:200]
            time.sleep(1 + attempt)
    raise RuntimeError(last)


def run_task(task):
    out = f"{ROOT}/results/{os.environ.get('FS_PREFIX', 'fs')}_{MODE}_{PORT}_{task}.jsonl"
    items = load_items(task)
    if SAMPLE120:
        keep = set(sample120_ids()[task])
        items = [i for i in items if i["id"] in keep]
    if LIMIT:
        items = items[:LIMIT]
    done = set()
    if os.path.exists(out):
        done = {json.loads(line)["id"] for line in open(out)}
    todo = [i for i in items if i["id"] not in done]
    print(f"[{MODE}:{PORT}] {task}: {len(items)} items, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open(out, "a") as fh:
        for c in range(0, len(todo), 8):
            chunk = todo[c : c + 8]
            rec = {i["id"]: {"id": i["id"], "gold": i["gold"]} for i in chunk}
            try:
                for it in chunk:
                    flush()
                    rec[it["id"]]["cold"] = read(task, it)
                    rec[it["id"]]["hit"] = read(task, it)
                flush()
                with cf.ThreadPoolExecutor(8) as ex:
                    for it, res in zip(chunk, ex.map(lambda x: read(task, x), chunk)):
                        rec[it["id"]]["bmiss"] = res
                with cf.ThreadPoolExecutor(8) as ex:
                    for it, res in zip(chunk, ex.map(lambda x: read(task, x), chunk)):
                        rec[it["id"]]["bhit"] = res
            except Exception as e:  # noqa: BLE001
                for it in chunk:
                    if "bhit" not in rec[it["id"]]:
                        rec[it["id"]]["error"] = repr(e)[:200]
            for it in chunk:
                fh.write(json.dumps(rec[it["id"]]) + "\n")
            fh.flush()
            n = c + len(chunk)
            if (c // 8) % 25 == 0:
                print(f"[{MODE}:{PORT}] {task}: {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    errs = sum(1 for line in open(out) if '"error"' in line)
    print(f"[{MODE}:{PORT}] {task}: done in {time.time()-t0:.0f}s, error lines = {errs}", flush=True)


for t in TASKS:
    run_task(t)
print(f"[{MODE}:{PORT}] ALL DONE", flush=True)
