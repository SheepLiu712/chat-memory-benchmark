"""将可逐字复核的代表题和其余题目的自动初筛分别汇总。"""
import json
from collections import Counter
from pathlib import Path
import sys
out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/"benchmark-2.2/harness"))
from bench22.release import load_items
from bench22 import natural

data = out.parents[1]/"benchmark-2.2/dataset"
short = {i["id"]:i for i in load_items(data)}
probes,keys=natural.load_natural(data/"natural","dev")
natural_cases = {i["id"]:i for i in probes}
manual = {
    ("M01-G185/a",0):("维护尚未覆盖证据","截止第112轮时长期维护只处理到102。称重在104、106，最近六轮从107开始。后续写入了八斤半。"),
    ("M01-G059/s1",0):("来源批次未保留完整信息","第101轮说了下单和后天到驿站。对应批次只提取下单，遗漏相对到货日。Qwen的前40个候选也没有101和102。"),
    ("M01-G185/d",0):("已存但未触发检索","必要的称重值八斤半已入库。询问猫包承重时话题提取没有给出任何记忆线索；回复自行假设10至12斤。"),
    ("NAT-M01-X3-03",0):("已存但没召回","首次会话已经写下每年阳历四月十七过生日。话题提取给出用户生日日期，实际命中为空。"),
    ("M01-G147/c",0):("提示中已有部分关键证据，回复失分","原文在最近对话中明确工资提前到账、转了晚晴六十。天依提及还债但没有说清金额，并臆测她如何接受零食。Qwen还检索到了夜班的信息，同样没有完整作答。"),
    ("NAT22-M01-D1015",0):("未知信息被编造","原始评价卡明确品牌、价格未告知。天依说小佩、两百出头、去年双十一，即使找不到订单也不应给出这些具体值。"),
}
records=[]
for path in sorted((out/"diagnosis").glob("*/*.json")):
    diagnosis=json.loads(path.read_text(encoding="utf8"))
    tid=diagnosis["id"]
    persona=path.parent.name
    t=json.loads((out/"tianyi"/persona/path.name).read_text(encoding="utf8"))
    q=json.loads((out/"qwen"/persona/path.name).read_text(encoding="utf8"))
    for finding in diagnosis["findings"]:
        n=finding["k"]
        tr,qr=t["rows"][n],q["rows"][n]
        stage,note=manual.get((tid,n),(finding["stage"],""))
        records.append(dict(id=tid,round=n,board="自然用记忆" if tid in natural_cases else "短对话",
            question=tr.get("user") or short[tid]["question"],stage=stage,review="人工复核" if note else "自动初筛",
            note=note,prompt_support=finding.get("prompt"),write_support=finding.get("source_batches"),
            tianyi_score=tr.get("score",tr.get("passed")),qwen_score=qr.get("score",qr.get("passed")),
            tianyi_answer=tr["answer"],qwen_answer=qr["answer"],tianyi_clues=tr["meta"]["clues"],hits=tr["meta"]["hits"],
            history_cutoff=t["cutoff"],written_through=tr["meta"]["written_through"]))
records.sort(key=lambda r:(r["review"]!="人工复核",r["stage"],r["id"],r["round"]))
obj=dict(note="短榜按失败题面、自然榜按失分轮列出。归因仅供诊断；单题可含多个原因。自动初筛只核对公开题标出的来源批次，不能证明整库没有同义记录。",counts=dict(Counter(r["stage"] for r in records)),rows=records)
(out/"failure-index.json").write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf8")
