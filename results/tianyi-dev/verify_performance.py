"""核验配对样本、自然题可见范围、计时关系和未改写的质量回答。"""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"benchmark-2.2/harness"))
from bench22 import natural

p=OUT/"performance-20261203"
rows=json.loads((p/"rows.json").read_text(encoding="utf-8"))
ids=set(json.loads((p/"selection.json").read_text(encoding="utf-8"))["ids"])
probes,_=natural.load_natural(ROOT/"benchmark-2.2/dataset/natural","dev")
probes={x["id"]:x for x in probes}
for system in ("tianyi","qwen"):
    group=[x for x in rows if x["system"]==system]
    assert len(group)==len(ids)==24
    assert {x["id"] for x in group}==ids
    for x in group:
        assert x["answer"].strip() and x["usage"]["prompt_tokens"]>0
        assert x["end_to_end_ms"]>=x["online_ttft_ms"]>=x["retrieve_ms"]>=0
        if x["id"] in probes:
            probe=probes[x["id"]]
            assert x["visible_until"]==probe["cutoff_turn"]+len(probe.get("tail") or [])
cold=json.loads((p/"cold-write.json").read_text(encoding="utf-8"))
assert {(r["system"],r["persona"]) for r in cold}=={(s,u) for s in ("tianyi","qwen") for u in ("M01","M02")}
assert all(r["turns"]==40 and r["elapsed_ms"]>0 for r in cold)
manifest=json.loads((OUT/"quality-manifest.json").read_text(encoding="utf-8"))
for name,digest in manifest["sha256"].items():
    if name.startswith(("tianyi/","qwen/")):
        assert hashlib.sha256((OUT/name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()==digest,name
print("通过：48个配对性能样本、自然题尾部范围、4个冷写入批次、原质量回答摘要")
