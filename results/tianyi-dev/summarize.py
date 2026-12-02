"""按基准计分，仅对两组均完成的整题和完整配对统计。"""
import json
from pathlib import Path
import sys
from collections import Counter
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0,str(ROOT / "benchmark-2.2/harness"))
from bench22 import natural, scoring
from bench22.release import load_items

data = ROOT / "benchmark-2.2/dataset"
short = [i for i in load_items(data) if i["persona"]=="M01" and i["split"]=="dev"]
units = scoring.build_units(short)
probes, keys = natural.load_natural(data / "natural","dev")
by_id = {p["id"]:p for p in probes}
systems = {}
for name in ("tianyi","qwen"):
    records = {}
    for path in (OUT / name).glob("*/*.json"):
        obj = json.loads(path.read_text(encoding="utf8"))
        records[obj["id"]] = obj["rows"]
    systems[name] = records

common = set.intersection(*(set(d) for d in systems.values()))
paired_units = [u for u in units if all(i in common for i in u["ids"])]
shared_probes = [p for p in probes if p["id"] in common]
summary = {"expected":{"short_questions":len(short),"short_units":len(units),"natural_items":len(probes)},
           "completed":{k:len(v) for k,v in systems.items()},"common_questions":len(common),"systems":{}}
for name, rows in systems.items():
    passed = {i:rows[i][0]["passed"] for i in common if i not in by_id}
    js = [dict(id=p["id"],k=r["k"],score=r["score"],judge=r["judge"]) for p in shared_probes for r in rows[p["id"]]]
    for p in shared_probes:
        assert len(rows[p["id"]]) == (1 if p["tier"]=="A" else len(p["script"]))
    nat, per = natural.aggregate(shared_probes,keys,js)
    nat.pop("A_nat_draws",None)
    board=scoring.board_scores(paired_units,passed)
    interval=scoring.bootstrap_A(paired_units,passed)
    if interval:
        board["A_interval95"]=[interval["lo"],interval["hi"]]
    summary["systems"][name] = {"short":board,"natural":nat}
text = json.dumps(summary,ensure_ascii=False,indent=2).replace("NaN","null")
(OUT/"summary.json").write_text(text,encoding="utf8")
print(text)
