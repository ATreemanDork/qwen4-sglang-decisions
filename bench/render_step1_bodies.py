"""Step 1 (host): write the exact System One request body the benchmark adapter sends, one per item.

usage: JEV_BENCH=/path/to/jev-decision-bench python3 bench/render_step1_bodies.py [OUT_DIR]
Reads the prepared packages under $JEV_BENCH/artifacts/experiments/<exp>/v0/<package-hash>/records.*.jsonl
(`jev-decision-bench prepare` makes them; see docs/REPRODUCE.md) and writes OUT_DIR/bodies_<exp>.jsonl
(default OUT_DIR = bench/out3). No server is contacted: the adapter only renders the request.
"""
import glob, json, os, sys

BENCH = os.environ.get("JEV_BENCH", "./jev-decision-bench")
sys.path.insert(0, BENCH + "/src")
from jev_decision_bench.adapters import build_adapter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out3")
os.makedirs(OUT, exist_ok=True)
os.environ.setdefault("LOCAL_SGLANG_KEY", "unused")  # the adapter wants the variable set; nothing is sent
ad = build_adapter(json.load(open(os.path.join(HERE, "local-sglang.json"))))
for exp, fn in (("hatecheck-noul", "records.noul.jsonl"), ("banking77-choice", "records.choice.jsonl"),
                ("trec-score", "records.score.jsonl")):
    pkgs = glob.glob(f"{BENCH}/artifacts/experiments/{exp}/v0/*/{fn}")
    assert len(pkgs) == 1, (exp, pkgs)  # exactly one prepared package per experiment
    n = 0
    with open(f"{OUT}/bodies_{exp}.jsonl", "w") as fh:
        for line in open(pkgs[0]):
            r = json.loads(line)
            fh.write(json.dumps({"decision_id": r["decision_id"], "gold": r["gold"], "criteria": r["criteria"],
                                 "body": ad.render(r)}) + "\n")
            n += 1
    print(exp, n)
