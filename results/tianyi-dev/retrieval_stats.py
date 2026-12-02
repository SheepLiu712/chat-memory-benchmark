"""汇总真实检索调用和逐题对应关系。分母为实际题面或自然探针中的回复轮次。"""
import json
from collections import Counter, defaultdict
from pathlib import Path
root = Path(__file__).resolve().parent
stats=defaultdict(Counter)
pairs=defaultdict(Counter)
for p in (root/"tianyi").glob("*/*.json"):
    tr=json.loads(p.read_text(encoding="utf8"))
    qr=json.loads((root/"qwen"/p.parent.name/p.name).read_text(encoding="utf8"))
    board="自然用记忆" if tr["id"].startswith("NAT") else "短对话"
    assert tr["id"]==qr["id"] and len(tr["rows"])==len(qr["rows"])
    for t,q in zip(tr["rows"],qr["rows"]):
        m=t["meta"]
        stats[board]["回复轮次"]+=1
        if m.get("retrieval_error"):
            stage="检索接口返回错误"
        elif not m["clues"]:
            stage="话题模型返回空线索"
        elif not m["hits"]:
            stage="有查询线索但没有命中"
        else:
            stage="有长期记忆进入提示"
        stats[board][stage]+=1
        if board=="短对话":
            pairs[board][f"天依{'通过' if t['passed'] else '失败'}，Qwen{'通过' if q['passed'] else '失败'}"]+=1
        else:
            delta=t["score"]-q["score"]
            pairs[board]["得分相同" if delta==0 else "天依较高" if delta>0 else "Qwen较高"]+=1
errors=[]
for p in sorted((root/"write-errors").glob("*/*.json")):
    r=json.loads(p.read_text(encoding="utf8"))
    errors.append(dict(persona=p.parent.name,turn=r["turn"],chars=len(r["text"]),status=r["status"],message=r["provider_message"]))
(root/"retrieval-stats.json").write_text(json.dumps(dict(retrieval=stats,paired=pairs,explicit_write_errors=errors),ensure_ascii=False,indent=2),encoding="utf8")
