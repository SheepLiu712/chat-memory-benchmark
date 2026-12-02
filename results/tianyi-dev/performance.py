"""补测同配置性能；不覆盖历史质量回答，不重新评分。"""
import json
import os
import sys
import time
import threading
from collections import defaultdict
from pathlib import Path
import numpy as np
import requests
from run import Provider, CONFIG, SKILLS, MODELS, ANSWER, DATA, OUT, SERVER, save
from bench22 import systems, natural
from bench22.release import load_items, load_histories

DEST = Path(os.environ.get("TIANYI_PERF_OUT", str(OUT / "performance-20261203")))
LOCK = threading.Lock()
CALLS = []
PHASE = "setup"
SYSTEM = ""
REAL_POST = requests.post


def metered_post(url, *args, **kwargs):
    started = time.perf_counter()
    response = REAL_POST(url, *args, **kwargs)
    body = kwargs.get("json", {})
    if not kwargs.get("stream"):
        try:
            usage = response.json().get("usage", {})
        except ValueError:
            usage = {}
        row = dict(system=SYSTEM, phase=PHASE, model=body.get("model"),
                   usage=usage, status=response.status_code,
                   elapsed_ms=(time.perf_counter()-started)*1000)
        with LOCK:
            CALLS.append(row)
    return response


class LiveProvider(Provider):
    def embed(self, texts, phase, tag, query=False):
        # 文档向量仅用于恢复历史索引；查询向量必须真实请求。
        if not query and PHASE == "restore":
            return super().embed(texts, phase, tag, query=False)
        params = {"dimension":2560,"text_type":"query" if query else "document"}
        if query:
            from bench22.gateway import DEFAULT_INSTRUCT
            params["instruct"] = DEFAULT_INSTRUCT
        data = self.post("https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding",
                         dict(model=systems.EMBED_MODEL,input={"texts":texts},parameters=params))
        rows = sorted(data["output"]["embeddings"],key=lambda x:x["text_index"])
        return np.asarray([x["embedding"] for x in rows],dtype="float32")


def answer_once(prompt):
    model = MODELS[SKILLS["reply"]["llm_module"]["llm"]["name"]]
    started = time.perf_counter()
    response = REAL_POST(model["base_url"]+"/chat/completions",
        headers={"Authorization":"Bearer "+os.environ["QWEN_API_KEY"]},
        json=dict(model=ANSWER,messages=[{"role":"user","content":prompt}],
                  enable_thinking=False,temperature=0,max_tokens=700,stream=True,
                  stream_options={"include_usage":True}),stream=True,timeout=(15,180))
    response.raise_for_status()
    first = None
    parts = []
    usage = None
    for line in response.iter_lines(chunk_size=1):
        if not line.startswith(b"data: ") or line == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices",[]):
            content = choice.get("delta",{}).get("content")
            if content:
                if first is None:
                    first = (time.perf_counter()-started)*1000
                parts.append(content)
    response.close()
    if first is None or usage is None:
        raise RuntimeError("流式回复缺少正文或用量")
    return dict(model_ttft_ms=first,generate_ms=(time.perf_counter()-started)*1000,
                answer="".join(parts),usage=usage)


def answer(prompt):
    started=time.perf_counter()
    for attempt in range(1,4):
        offset=(time.perf_counter()-started)*1000
        try:
            result=answer_once(prompt)
            result["model_ttft_ms"]+=offset
            result["generate_ms"]=(time.perf_counter()-started)*1000
            result["attempts"]=attempt
            return result
        except requests.RequestException as error:
            path=DEST/"failures.jsonl"
            with path.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(dict(system=SYSTEM,phase=PHASE,attempt=attempt,
                     error=type(error).__name__,elapsed_ms=(time.perf_counter()-started)*1000))+"\n")
            if attempt==3:raise


def quantiles(values):
    return dict(n=len(values),p50=float(np.percentile(values,50)),p95=float(np.percentile(values,95)))


def main():
    global PHASE,SYSTEM
    DEST.mkdir(exist_ok=True)
    requests.post = metered_post
    from src.infrastructure.models.llm.module import LLMModule
    original = LLMModule.generate_response
    async def counted(self, **kwargs):
        started=time.perf_counter()
        result=await original(self,**kwargs)
        recent=self._recent_response or {}
        CALLS.append(dict(system=SYSTEM,phase=PHASE,module=self.name,
                          model=self.llm_client.get_interface_info().get("model"),
                          usage=recent.get("usage",{}),elapsed_ms=(time.perf_counter()-started)*1000))
        return result
    LLMModule.generate_response=counted
    import tianyi as legacy
    original_save=legacy.save
    def preserve_frozen(path,value):
        if PHASE=="restore" and (path.is_relative_to(OUT/"writes") or path.is_relative_to(OUT/"write-errors")):
            if not path.exists():raise RuntimeError("缺少冻结的历史写入记录")
            return
        original_save(path,value)
    legacy.save=preserve_frozen
    Tianyi=legacy.Tianyi
    histories=load_histories(DATA)
    cases=[x for x in load_items(DATA) if x["persona"]=="M01" and x["split"]=="dev"]
    ordered=sorted(cases,key=lambda x:(x["cutoff_turn"],x["id"]))
    selected=[ordered[i] for i in np.linspace(0,len(ordered)-1,12,dtype=int)]
    probes,_=natural.load_natural(DATA/"natural","dev")
    for persona in ("M01","M02"):
        group=sorted([x for x in probes if x["persona"]==persona and x["tier"]=="A"],key=lambda x:(x["cutoff_turn"],x["id"]))
        selected.extend(group[i] for i in np.linspace(0,len(group)-1,6,dtype=int))
    save(DEST/"selection.json",dict(rule="事实题按截止点等距12题；自然题A层每人物按截止点等距6题；固定顺序串行，不作为全量性能分布",ids=[x["id"] for x in selected]))
    records=json.loads((DEST/"rows.json").read_text(encoding="utf-8")) if (DEST/"rows.json").exists() else []
    if (DEST/"calls.json").exists():CALLS.extend(json.loads((DEST/"calls.json").read_text(encoding="utf-8")))
    completed={(r["system"],r["id"]) for r in records}
    for persona in ("M01","M02"):
        group=sorted([x for x in selected if x["persona"]==persona],key=lambda x:(x["cutoff_turn"],x["id"]))
        for name in ("tianyi","qwen"):
            SYSTEM=name
            PHASE="restore"
            adapter=Tianyi(persona) if name=="tianyi" else systems.QwenRag(LiveProvider())
            if name=="tianyi":
                adapter.embedding_client._embed=lambda text: adapter.real_embed(text) if PHASE=="retrieve" else adapter.cached_embed(text)
            position=0
            for case in group:
                if (name,case["id"]) in completed:continue
                PHASE="restore"
                started=time.perf_counter()
                while position<case["cutoff_turn"]:
                    turn=histories[persona][position]
                    failed=OUT/"write-errors"/persona/(str(turn["turn"])+".json")
                    if name=="tianyi" and failed.exists():
                        detect=adapter.intent.detect
                        adapter.intent.detect=lambda text: None
                        try:adapter.ingest(turn)
                        finally:adapter.intent.detect=detect
                    else:adapter.ingest(turn)
                    position+=1
                if name=="qwen":adapter._flush("restore")
                restore_ms=(time.perf_counter()-started)*1000
                old=json.loads((OUT/name/persona/(case["id"].replace("/","_")+".json")).read_text(encoding="utf-8"))
                prior=old["rows"][0]
                question=case.get("question") or prior["user"]
                now=case.get("now") or prior["time"]
                mark=adapter.mark()
                visible=case["cutoff_turn"]
                if "question" not in case:
                    if hasattr(adapter,"begin_tail"):adapter.begin_tail()
                    for tail in case.get("tail") or []:
                        visible+=1
                        adapter.ingest(dict(turn=visible,**tail))
                    if name=="qwen":adapter._flush("tail")
                PHASE="retrieve"
                started=time.perf_counter()
                ret=adapter.retrieve(question,now,visible)
                retrieve_ms=(time.perf_counter()-started)*1000
                if ret.meta.get("retrieval_error"):raise RuntimeError("检索失败")
                PHASE="answer"
                prompt=ret.prompt+f"\n\n【现在】{now}\n用户：{question}"
                result=answer(prompt)
                row=dict(system=name,id=case["id"],persona=persona,cutoff=case["cutoff_turn"],
                         restore_ms=restore_ms,retrieve_ms=retrieve_ms,
                         online_ttft_ms=retrieve_ms+result["model_ttft_ms"],
                         end_to_end_ms=retrieve_ms+result["generate_ms"],**result)
                row["visible_until"]=visible
                adapter.rewind(mark)
                records.append(row)
                save(DEST/"rows.json",records);save(DEST/"calls.json",CALLS)
                print(name,case["id"],round(retrieve_ms),round(row["online_ttft_ms"]),flush=True)
            if name=="tianyi":adapter.loop.close()
    summary={}
    for name in ("tianyi","qwen"):
        group=[r for r in records if r["system"]==name]
        summary[name]={k:quantiles([r[k] for r in group]) for k in ("retrieve_ms","model_ttft_ms","online_ttft_ms","end_to_end_ms")}
    save(DEST/"summary.json",summary)

if __name__=="__main__":
    main()
