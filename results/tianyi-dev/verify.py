"""完整性核对；不调用模型。"""
import hashlib
import json
from pathlib import Path
import sys
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/"benchmark-2.2/harness"))
from bench22 import natural
from bench22.release import load_items
data=root/"benchmark-2.2/dataset"
short={i["id"]:i for i in load_items(data) if i["persona"]=="M01" and i["split"]=="dev"}
probes,keys=natural.load_natural(data/"natural","dev")
expected=short|{p["id"]:p for p in probes}
stats={}
for system in ("qwen","tianyi"):
    seen=set()
    count=errors=0
    for path in (out/system).glob("*/*.json"):
        record=json.loads(path.read_text(encoding="utf8"))
        tid=record["id"]
        assert tid not in seen
        seen.add(tid)
        item=expected[tid]
        assert path.parent.name==item["persona"] and record["cutoff"]==item["cutoff_turn"]
        assert record["answer_model"]=="qwen3.5-plus" and record["judge_model"]=="deepseek-v4-flash-0731"
        if tid in short:
            expected_rows=1
        else:
            expected_rows=1 if item["tier"]=="A" else len(item["script"])
        assert len(record["rows"])==expected_rows
        for idx,row in enumerate(record["rows"]):
            if tid in short:
                limit=item["cutoff_turn"]
            else:
                limit=item["cutoff_turn"]+len(item.get("tail") or [])+idx
                assert row["k"]==idx and row["visible_until"]==limit
                assert not row["leak_turns_after_visible"] and 0<=row["score"]<=1
            assert all(1<=turn<=limit for turn in row["used_turns"])
            if row["meta"].get("retrieval_error"):
                errors+=1
            else:
                assert row["answer"].strip()
            if system=="tianyi":
                assert row["meta"]["written_through"]<=item["cutoff_turn"]
                if row["meta"]["hits"]:
                    assert record.get("logical_clock"), "未校正的记忆日期"
                for h in row["meta"]["hits"]:
                    assert not h["batch"] or h["batch"][-1]<=item["cutoff_turn"]
            count+=1
    assert seen==set(expected),(system,len(seen),len(expected))
    stats[system]=dict(items=len(seen),answer_turns=count,retrieval_errors=errors)
assert len(list((out/"diagnosis").glob("*/*.json")))==len(expected)
assert sum(1 for _ in (out/"paired-evidence.jsonl").open(encoding="utf8"))==len(expected)
datasets={str(f.relative_to(data)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [data/"exam-inputs.jsonl",data/"histories/M01.jsonl",data/"histories/M02.jsonl",data/"review-only/answer-key.jsonl",data/"natural/natural-probes-dev.jsonl",data/"natural/natural-key-dev.jsonl"]}
(out/"verification.json").write_text(json.dumps(dict(stats=stats,data_sha256=datasets),indent=2),encoding="utf8")
print(stats)
