"""Analysis of the full-set cold / hit / batched collections (and the scored typed benchmark runs).

usage: analyze_full.py [PREFIX]    (default prefix 'fs'; smoke tests use 'smoke')
Reads results/<PREFIX>_<mode>_<port>_<task>.jsonl and, if present, results/overnight_runs.json.
"""
import glob
import json
import math
import os
import random
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.environ.get("JEV_BENCH", "./jev-decision-bench")  # external harness checkout (not included)
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "fs"
TASKS = ("hatecheck-noul", "trec-score", "banking77-choice")
PAIRS = (("cold", "hit"), ("cold", "bmiss"), ("cold", "bhit"), ("hit", "bhit"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact two-sided binomial(n, 0.5); log-space to survive large n
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)) for i in range(k + 1))
    return min(1.0, 2 * tail)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def ece(tops, oks, bins=10):
    tot = len(tops)
    e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, t in enumerate(tops) if lo <= t < hi or (b == bins - 1 and t == 1.0)]
        if idx:
            e += len(idx) / tot * abs(st.mean(tops[i] for i in idx) - st.mean(oks[i] for i in idx))
    return e


def load(mode, port, task):
    f = f"{ROOT}/results/{PREFIX}_{mode}_{port}_{task}.jsonl"
    if not os.path.exists(f):
        return None, 0
    rows, errs = [], 0
    for line in open(f):
        r = json.loads(line)
        if "error" in r or not all(k in r for k in ("cold", "hit", "bmiss", "bhit")):
            errs += 1
        else:
            rows.append(r)
    return rows, errs


def win(s):
    return max(range(len(s["p"])), key=s["p"].__getitem__)


def top(s):
    return max(s["p"])


def analyse(mode, port, label):
    print(f"\n{'=' * 100}\n{label}   [{mode} route, port {port}]\n{'=' * 100}")
    for task in TASKS:
        rows, errs = load(mode, port, task)
        if rows is None:
            print(f"\n--- {task}: no data")
            continue
        n = len(rows)
        print(f"\n--- {task}: {n} items usable, {errs} error/incomplete lines excluded")
        if n == 0:
            continue
        S = {s: [r[s] for r in rows] for s in ("cold", "hit", "bmiss", "bhit")}
        gold = [r["gold"] for r in rows]
        ok = {s: [win(S[s][i]) == gold[i] for i in range(n)] for s in S}
        print("  A. per state:  accuracy [95% CI] | log-loss | top-label Brier | top-label ECE10 | mean top-prob")
        for s in S:
            k = sum(ok[s])
            lo, hi = wilson(k, n)
            ll = st.mean(-math.log(max(S[s][i]["p"][gold[i]], 1e-9)) for i in range(n))
            br = st.mean((top(S[s][i]) - ok[s][i]) ** 2 for i in range(n))
            e = ece([top(x) for x in S[s]], [1.0 if o else 0.0 for o in ok[s]])
            print(f"     {s:6s} {100 * k / n:5.1f}% [{100 * lo:4.1f},{100 * hi:4.1f}] | {ll:.4f} | {br:.4f} | {e:.4f} | {st.mean(top(x) for x in S[s]):.3f}")
        if task == "trec-score":
            for s in S:
                good = 0
                for i in range(n):
                    p = S[s][i]["p"]
                    lvl = min(len(p) - 1, max(0, round(sum(j * v for j, v in enumerate(p)))))
                    good += lvl == gold[i]
                print(f"     {s:6s} benchmark rule (nearest level to the expected level): {100 * good / n:5.1f}%")
        print("  B. paired change versus the first state:  flips | right->wrong | wrong->right | wrong->other | net accuracy change [95% CI of paired diff] | sign-test p")
        for a, b in PAIRS:
            fl = sum(win(S[a][i]) != win(S[b][i]) for i in range(n))
            rw = sum(ok[a][i] and not ok[b][i] for i in range(n))
            wr = sum(not ok[a][i] and ok[b][i] for i in range(n))
            wo = sum((not ok[a][i]) and (not ok[b][i]) and win(S[a][i]) != win(S[b][i]) for i in range(n))
            d = (wr - rw) / n
            se = math.sqrt(max((wr + rw) / n - d * d, 0) / n)
            print(f"     {a}->{b:6s} {fl:5d} ({100 * fl / n:4.1f}%) | {rw:4d} | {wr:4d} | {wo:4d} | {100 * d:+5.2f} pts [{100 * (d - 1.96 * se):+5.2f},{100 * (d + 1.96 * se):+5.2f}] | p={sign_p(rw, wr):.3f}")
        print("  C. size of the shift in the winner's probability, versus the first state:  mean / median / p90 / p99 / max | share above 0.05, 0.10, 0.25")
        for a, b in PAIRS:
            dd = [abs(top(S[b][i]) - top(S[a][i])) for i in range(n)]
            print(f"     {a}->{b:6s} {st.mean(dd):.4f} / {st.median(dd):.4f} / {pct(dd, .9):.4f} / {pct(dd, .99):.4f} / {max(dd):.4f} | {sum(x > .05 for x in dd) / n:.3f} {sum(x > .10 for x in dd) / n:.3f} {sum(x > .25 for x in dd) / n:.3f}")
        print("  D. direction on the gold answer:  mean change in P(gold) [95% CI] and in log-likelihood of gold")
        for a, b in PAIRS:
            dp = [S[b][i]["p"][gold[i]] - S[a][i]["p"][gold[i]] for i in range(n)]
            dl = [math.log(max(S[b][i]["p"][gold[i]], 1e-9)) - math.log(max(S[a][i]["p"][gold[i]], 1e-9)) for i in range(n)]
            m, sd = st.mean(dp), st.pstdev(dp)
            h = 1.96 * sd / math.sqrt(n)
            print(f"     {a}->{b:6s} dP(gold) {m:+.4f} [{m - h:+.4f},{m + h:+.4f}] | d log P(gold) {st.mean(dl):+.4f}")
        print("  E. where the movement lives (cold top-prob bins), cold->hit:  items | flips | right->wrong | wrong->right | mean |shift|")
        for lo, hi, nm in ((0, .7, "<0.70"), (.7, .9, "0.70-0.90"), (.9, 1.0001, ">=0.90")):
            idx = [i for i in range(n) if lo <= top(S["cold"][i]) < hi]
            if not idx:
                continue
            fl = sum(win(S["cold"][i]) != win(S["hit"][i]) for i in idx)
            rw = sum(ok["cold"][i] and not ok["hit"][i] for i in idx)
            wr = sum(not ok["cold"][i] and ok["hit"][i] for i in idx)
            print(f"     {nm:10s} {len(idx):5d} | {fl:4d} | {rw:3d} | {wr:3d} | {st.mean(abs(top(S['hit'][i]) - top(S['cold'][i])) for i in idx):.4f}")
        if mode == "raw" and port == 9255 and PREFIX == "fs":
            ref = json.load(open(f"{ROOT}/results/raw_score_9255.json"))[task]["cold"][0]
            random.seed(5)
            ids = {}
            for t in ("hatecheck-noul", "banking77-choice", "trec-score"):
                rr = [json.loads(line)["decision_id"] for line in open(f"{ROOT}/bench/out3/ids_{t}.jsonl")]
                ids[t] = random.sample(rr, 120)
            pos = {d: i for i, d in enumerate(ids[task])}
            cmp_ = [(r, ref[pos[r["id"]]]) for r in rows if r["id"] in pos]
            same = sum(win(r["cold"]) == s[0] and abs(top(r["cold"]) - s[1]) < 1e-5 for r, s in cmp_)
            print(f"  F. determinism cross-check: cold here vs the earlier saved cold on the {len(cmp_)} overlapping items: {same} identical")


def scores_table():
    f = f"{ROOT}/results/overnight_runs.json"
    if not os.path.exists(f):
        return
    runs = json.load(open(f))
    keys = ("valid_output_rate", "accuracy_on_valid", "score_nearest_tier_accuracy_on_usable", "top_label_ece_10_bins", "true_probability_ece_10_bins",
            "level_probability_ece_10_bins_on_usable", "top_label_brier_on_valid", "true_probability_brier_on_valid", "level_probability_brier_on_usable",
            "level_probability_log_loss_on_usable", "auroc_on_valid", "score_ordinal_mae_on_usable", "macro_f1_on_valid")
    print(f"\n{'=' * 100}\nTyped benchmark runs (scored with jev-decision-bench)\n{'=' * 100}")
    for label, per in runs.items():
        for exp, info in per.items():
            sc = info.get("scores")
            if not sc or not os.path.exists(sc):
                print(f"\n{label} / {exp}: no scores ({info.get('note', '')})")
                continue
            d = json.load(open(sc))
            lat = d.get("latency_ms") or {}
            print(f"\n{label} / {exp}   (total {d.get('total_records')}, valid {d.get('valid_predictions')})")
            for k in keys:
                if k in d and d[k] is not None:
                    print(f"     {k:46s} {d[k]:.4f}" if isinstance(d[k], (int, float)) else f"     {k:46s} {d[k]}")
            if isinstance(lat, dict) and lat:
                print(f"     {'latency_ms p50/p95':46s} {lat.get('p50')} / {lat.get('p95')}")


def jev_repeat():
    f = f"{ROOT}/results/overnight_runs.json"
    if not os.path.exists(f):
        return
    runs = json.load(open(f))
    r1 = {"hatecheck-noul": "typesafe--jev-latest--20261214T233250Z", "trec-score": "typesafe--jev-latest--20261214T233001Z", "banking77-choice": "typesafe--jev-latest--20261214T233923Z"}
    print(f"\n{'=' * 100}\nJEV run-to-run repeatability (first run 12-14 vs second run tonight; JEV rounds probabilities to 0.01)\n{'=' * 100}")
    for exp in TASKS:
        r2 = (runs.get("jev-latest-r2") or {}).get(exp, {}).get("run_dir")
        d1 = [p for p in glob.glob(f"{BENCH}/artifacts/runs/{exp}-v0--{r1[exp]}--*")]
        if not r2 or not d1:
            print(f"\n{exp}: missing run ({'r2' if not r2 else 'r1'})")
            continue

        def preds(path):
            out = {}
            for line in open(path + "/predictions.jsonl"):
                x = json.loads(line)
                out[x["decision_id"]] = x
            return out

        a, b = preds(d1[0]), preds(r2)
        ids = sorted(set(a) & set(b))
        same = sum(a[i]["answer"] == b[i]["answer"] for i in ids)
        dp = [abs((a[i]["selected_probability"] or 0) - (b[i]["selected_probability"] or 0)) for i in ids]
        print(f"\n{exp}: {len(ids)} common items; same answer on {same} ({100 * same / len(ids):.2f}%); winner flips {len(ids) - same}; "
              f"mean |dP| {st.mean(dp):.4f}, items with any probability change {sum(x > 0 for x in dp)}, max {max(dp):.2f}")


for fpath in sorted(glob.glob(f"{ROOT}/results/{PREFIX}_*_*_{TASKS[0]}.jsonl")):
    base = os.path.basename(fpath)[len(PREFIX) + 1 :].split("_")
    mode, port = base[0], int(base[1])
    analyse(mode, port, {9255: "Qwen4-35B-A3B RadixArk (9255, rc5)", 9250: "Qwen3.8-27B (9250)"}.get(port, f"port {port}"))
if PREFIX == "fs":
    scores_table()
    jev_repeat()
