"""Summarise bold_compare output: direct first-token read vs the read after the bold marker.

usage: analyze_bold_compare.py TASK FILE.jsonl [fs_raw_cold.jsonl]
Winner = argmax of each normalised distribution. Accuracy is against gold. If a fs_raw file is given, the
after-bold read is checked against its cold state (same prompts through /v1/decisions) as a sanity check.
"""
import json, statistics as st, sys

task, f = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(f)]
am = lambda v: max(range(len(v)), key=v.__getitem__)
n = len(rows)
for r in rows:
    r.setdefault("gold_index", r["gold"])  # BANKING77 files carry gold_index; the other two golds already are indices
acc = lambda key: sum(am(r[key]) == r["gold_index"] for r in rows) / n
dwin = [am(r["direct"]) for r in rows]; awin = [am(r["after"]) for r in rows]
dis = [i for i in range(n) if dwin[i] != awin[i]]
print(f"{task}: n={n}")
print(f"  accuracy  direct {acc('direct'):.4f}  after-bold {acc('after'):.4f}")
print(f"  winner differs: {len(dis)} ({100*len(dis)/n:.1f}%); after correct on {sum(awin[i]==rows[i]['gold_index'] for i in dis)}, "
      f"direct correct on {sum(dwin[i]==rows[i]['gold_index'] for i in dis)}, neither {sum(awin[i]!=rows[i]['gold_index'] and dwin[i]!=rows[i]['gold_index'] for i in dis)}")
tv = [0.5 * sum(abs(a - b) for a, b in zip(r["direct"], r["after"])) for r in rows]
print(f"  total-variation distance between the two distributions: mean {st.mean(tv):.4f} median {st.median(tv):.4f} "
      f"p95 {sorted(tv)[int(.95*n)]:.4f} max {max(tv):.4f}")
gd = [r["direct"][r["gold_index"]] for r in rows]; ga = [r["after"][r["gold_index"]] for r in rows]
print(f"  mean prob of gold label: direct {st.mean(gd):.4f}  after-bold {st.mean(ga):.4f}")
print(f"  mean mass: direct labels {st.mean(r['direct_mass'] for r in rows):.4f}  '**' {st.mean(r['star_mass'] for r in rows):.4f}  "
      f"after-bold labels {st.mean(r['after_mass'] for r in rows):.4f}")
for lo, hi in ((0, .1), (.1, .3), (.3, .6), (.6, 1.01)):
    b = [i for i in range(n) if lo <= rows[i]["star_mass"] < hi]
    if b:
        print(f"  '**' mass [{lo:.1f},{hi:.1f}): n={len(b)} winner differs {100*sum(dwin[i]!=awin[i] for i in b)/len(b):.1f}%")
if len(sys.argv) > 3:
    cold = {}
    for l in open(sys.argv[3]):
        d = json.loads(l); cold[d["id"]] = am(d["cold"]["p"])
    m = [i for i in range(n) if rows[i]["id"] in cold]
    print(f"  sanity: after-bold winner == rc5 /v1/decisions cold winner on {sum(awin[i]==cold[rows[i]['id']] for i in m)} of {len(m)}")
