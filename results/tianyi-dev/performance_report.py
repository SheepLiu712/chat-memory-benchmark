"""从补测原始记录计算分项费用；使用公开标准价，不冒充账单。"""
import json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
P=ROOT/"performance-20261203"
RATES={"qwen3.5-plus":(.8,4.8),"qwen3.6-flash":(1.2,7.2),
       "qwen3.7-text-embedding":(.5,0),"qwen3.7-text-rerank":(.5,0),
       "BAAI/bge-large-zh-v1.5":(0,0),"deepseek-v4-flash-0731":(1.5,4.5)}
SOURCES=["https://help.aliyun.com/zh/model-studio/qwen3-5-plus",
         "https://help.aliyun.com/zh/model-studio/qwen3-6-flash",
         "https://help.aliyun.com/en/model-studio/qwen3-7-text-embedding",
         "https://siliconflow.cn/pricing",
         "https://help.aliyun.com/zh/model-studio/model-pricing",
         "benchmark-2.2/harness/bench22/prices.json"]

def main():
    groups=defaultdict(lambda:dict(calls=0,input_tokens=0,output_tokens=0,estimated_cny=0.,missing_usage=0))
    calls=json.loads((P/"calls.json").read_text(encoding="utf-8"))
    if (P/"cold-write-calls.json").exists():calls+=json.loads((P/"cold-write-calls.json").read_text(encoding="utf-8"))
    rows=json.loads((P/"rows.json").read_text(encoding="utf-8"))
    calls += [dict(system=r["system"],phase="answer",model="qwen3.5-plus",usage=r["usage"]) for r in rows]
    for row in calls:
        if row["phase"] not in ("retrieve","answer","cold_ingest"):continue
        model=row["model"]
        usage=row.get("usage") or {}
        group=groups[(row["system"],row["phase"],model)]
        group["calls"]+=1
        if not usage:group["missing_usage"]+=1;continue
        inp=usage.get("prompt_tokens",usage.get("input_tokens",usage.get("total_tokens",0)))
        out=usage.get("completion_tokens",usage.get("output_tokens",0))
        group["input_tokens"]+=inp;group["output_tokens"]+=out
        rates=RATES[model]
        if inp>128000:raise ValueError("需要核对长上下文阶梯价格")
        group["estimated_cny"]+=(inp*rates[0]+out*rates[1])/1e6
    result=dict(currency="CNY",basis="公开标准价折算，忽略缓存优惠，不是实际账单；未知用量不按零费用处理。DeepSeek摘要调用按本次凌晨闲时价1.5/4.5元每百万token折算。Qwen嵌入/重排沿用基准固定价0.5元/百万token。",sources=SOURCES,rates=RATES,
                online_cost_scope="两套策略相同24道配对题",groups=[dict(system=k[0],phase=k[1],model=k[2],**v) for k,v in groups.items()])
    (P/"costs.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
