"""Step 2 (inside the built image, --network none): render prompt ids and label ids with the server's own code.

Run by docs/REPRODUCE.md, which mounts this repo's tests/ at /tests (for the real-tokenizer helpers), the stock
Qwen4 tokenizer snapshot, and an output directory at /out holding the bodies_<exp>.jsonl files from step 1.
Writes /out/ids_<exp>.jsonl: decision_id, gold, criteria, prompt_ids, label_ids, groups. The ids come from the same
SystemOneServing code path the server runs, so they are the ids the patched server would score.
"""
import json, sys

sys.path.insert(0, "/tests")
import test_native_qwen4_decisions as T  # noqa: E402
from sglang.srt.entrypoints.systemone.protocol import SystemOneRequest  # noqa: E402
from sglang.srt.entrypoints.systemone.serving import SystemOneServing  # noqa: E402

s = T.build(cls=SystemOneServing)
print("bold id", s.native_qwen4_bold_id)
for exp in ("hatecheck-noul", "banking77-choice", "trec-score"):
    n = 0
    with open(f"/out/ids_{exp}.jsonl", "w") as fh:
        for line in open(f"/out/bodies_{exp}.jsonl"):
            it = json.loads(line)
            req = SystemOneRequest.model_validate(it["body"])
            ids, labels, _ = list(s._convert_to_internal_request(req)[0])[0]
            groups = getattr(labels, "groups", None)
            if groups is None:  # yes/no family: the first 6 label ids are the yes spellings, then 6 no spellings
                groups = [list(range(6)), list(range(6, 12))]
            fh.write(json.dumps({"decision_id": it["decision_id"], "gold": it["gold"], "criteria": it["criteria"],
                                 "prompt_ids": ids, "label_ids": list(labels), "groups": groups}) + "\n")
            n += 1
    print(exp, n, flush=True)
