"""独立验证提示与来源批次是否提供证据，程序仅采信出现在待核文本内的引文。"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from run import OUT, DATA, Provider, JUDGE, save
from bench22 import natural
from bench22.release import load_items

ITEMS = {r["id"]:r for r in load_items(DATA)}
PROBES, KEYS = natural.load_natural(DATA/"natural","dev")
ITEMS.update({p["id"]:p for p in PROBES})


def check(text, target):
    if not text.strip():
        return {"supported":False,"quotes":[]}
    msg = ("以下是证据核对，不评价回复。判断【待核材料】自身是否提供了【待核事实】全部必要信息。"
           "只检验必需从历史取得的部分。建议、礼貌回应、由已知事实进行的简单推理不需要逐字出现在材料中。过去事实的主体、数值、时间或条件等必需成分齐备即可判true。不得从待核事实反推材料看不到的内容。"
           "输出JSON，字段supported为布尔值，quotes为支持判定的逐字原文片段列表。缺少证据返回false和空列表。"
           "\n【待核事实】"+target+"\n【待核材料】\n"+text)
    raw = Provider().chat(JUDGE,[{"role":"user","content":msg}],"judge","evidence",temperature=0,max_tokens=400)
    obj = json.loads(raw["choices"][0]["message"]["content"])
    quotes = obj.get("quotes",[])
    supported = obj.get("supported") is True
    if supported and (not quotes or not all(isinstance(s,str) and s and s in text for s in quotes)):
        return {"supported":None,"quotes":[],"reason":"模型所引文字无法逐字核实"}
    return {"supported":supported,"quotes":quotes if supported else []}


def diagnose(path):
    dest = OUT/"diagnosis"/path.parent.name/path.name
    baseline = OUT/"qwen"/path.parent.name/path.name
    if (dest.exists() and dest.stat().st_mtime >= path.stat().st_mtime and json.loads(dest.read_text(encoding="utf8")).get("version")==3) or not baseline.exists():
        return
    t = json.loads(path.read_text(encoding="utf8"))
    item = ITEMS[t["id"]]
    key = KEYS.get(t["id"],{})
    ev = item.get("evidence_turns") or [int(n) for n in re.findall(r"第\s*(\d+)\s*轮",key.get("evidence",""))]
    ev = sorted(set(n for n in ev if 0<n<=t["cutoff"]))
    findings=[]
    for row in t["rows"]:
        if row.get("passed") or row.get("score") == 1:
            continue
        j = row["judge"]
        k = key.get("class")
        rec={"k":row.get("k",0)}
        if row["meta"].get("retrieval_error"):
            rec["stage"]="检索接口执行失败"
        elif k in ("Y","Z","N0") or (k=="X" and j.get("target_recalled") and j.get("target_content")=="correct"):
            rec["stage"]="回复使用或克制问题（按自然榜判据）"
        else:
            target = "；".join(item["rubric"]["required"]) if not k else key.get("target",{}).get("what","")
            snap = row["meta"]["written_through"]
            batch_texts=[]
            for f in (OUT/"writes"/path.parent.name).glob("*.json"):
                if f.name.startswith("explicit-"):
                    if int(f.stem.split("-")[1]) in ev:
                        batch_texts.append(json.loads(f.read_text(encoding="utf8"))["content"])
                    continue
                a,b,_ = f.stem.split("-")
                if int(a)<=snap and any(int(b)<n<=int(a) for n in ev):
                    batch_texts.extend(c["content"] for c in json.loads(f.read_text(encoding="utf8"))["candidates"])
            rec["prompt"]=check(row["prompt"],target)
            rec["source_batches"]=check("\n".join(batch_texts),target)
            if rec["prompt"]["supported"] is True:
                stage="提示已有必要信息，回复失分"
            elif rec["prompt"]["supported"] is None or rec["source_batches"]["supported"] is None:
                stage="待人工复核"
            elif rec["source_batches"]["supported"] is True:
                stage="已存但没召回" if row["meta"]["clues"] else "已存但未触发检索"
            elif ev and all(n>snap for n in ev):
                stage="维护尚未覆盖证据"
            elif ev and all(n<=snap for n in ev) and batch_texts and not k=="H":
                stage="来源批次未保留完整信息"
            else:
                stage="证据不足或多因素"
            rec["stage"]=stage
        findings.append(rec)
    save(dest,dict(version=3,id=t["id"],findings=findings))


if __name__=="__main__":
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(diagnose,sorted((OUT/"tianyi").glob("*/*.json"))))
