"""为每道同题对照导出原始证据、可见写入批次、两组检索与回答，供人工归因。"""
import json
import re
from collections import defaultdict
from pathlib import Path
import sys

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0,str(root / "benchmark-2.2/harness"))
from bench22.release import load_histories,load_items
from bench22 import natural
data = root / "benchmark-2.2/dataset"
hist = load_histories(data)
items = {i["id"]:i for i in load_items(data) if i["persona"]=="M01" and i["split"]=="dev"}
probes, keys = natural.load_natural(data/"natural","dev")
items.update({p["id"]:p for p in probes})
writes = defaultdict(list)
for path in (out/"writes").glob("*/*.json"):
    rec = json.loads(path.read_text(encoding="utf8"))
    if "turn" in rec:
        writes[path.parent.name].append((rec["turn"],rec["turn"],[rec["content"]]))
    elif rec["candidates"]:
        writes[path.parent.name].append((rec["start"],rec["end"],[c["content"] for c in rec["candidates"]]))
for records in writes.values():
    records.sort()
with (out/"paired-evidence.jsonl").open("w",encoding="utf8") as stream:
    for path in sorted((out/"tianyi").glob("*/*.json")):
        ref = out/"qwen"/path.parent.name/path.name
        if not ref.exists():
            continue
        t = json.loads(path.read_text(encoding="utf8"))
        q = json.loads(ref.read_text(encoding="utf8"))
        item = items[t["id"]]
        key = keys.get(t["id"],{})
        source = item.get("evidence_turns") or [int(n) for n in re.findall(r"第\s*(\d+)\s*轮",key.get("evidence",""))]
        source = sorted(set(n for n in source if 0<n<=item["cutoff_turn"]))
        r0 = t["rows"][0]
        visible = r0["meta"]["written_through"]
        rec = dict(id=t["id"], persona=item["persona"], cutoff=item["cutoff_turn"], source=source,
                   evidence=[hist[item["persona"]][n-1] for n in source],
                   expected=item.get("rubric",key.get("target")), forbidden=key.get("forbidden"),
                   source_batches=[dict(start=a,end=b,texts=texts) for a,b,texts in writes[item["persona"]]
                                   if any(a<=n<=b for n in source) and (b<=visible or a==b<=item["cutoff_turn"])],
                   written_through=visible, tianyi=t["rows"], qwen=q["rows"])
        stream.write(json.dumps(rec,ensure_ascii=False)+"\n")
