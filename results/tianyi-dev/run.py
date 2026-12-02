"""同题对照运行器。结果按题原子保存，只有检索时可见的历史能进入适配器。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SERVER = Path(os.environ.get("TIANYI_SERVER", "E:/Agent-LuoTianyi/server"))
sys.path[:0] = [str(ROOT / "benchmark-2.2/harness"), str(SERVER)]
from bench22 import natural, runner, scoring, systems
from bench22.release import load_items, load_histories
from bench22.gateway import DEFAULT_INSTRUCT

DATA = ROOT / "benchmark-2.2/dataset"
CONFIG = json.loads((SERVER / "config/config.json").read_text(encoding="utf8"))
SKILLS = CONFIG["agent_runtime"]["skills"]
MODELS = CONFIG["llm_service"]["available_llms"]
ANSWER = MODELS[SKILLS["reply"]["llm_module"]["llm"]["name"]]["model"]
JUDGE = MODELS["dsv4-flash"]["model"]
LOCK = threading.Lock()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf8")
    temp.replace(path)


class Provider:
    def post(self, url, body):
        for attempt in range(4):
            response = requests.post(url, json=body, headers={"Authorization": "Bearer " + os.environ["QWEN_API_KEY"]}, timeout=(15, 180))
            if response.status_code not in (429, 502, 503, 504) or attempt == 3:
                response.raise_for_status()
                return response.json()
            time.sleep(2 ** attempt)

    def chat(self, model, messages, phase, tag, **params):
        params.pop("thinking", None)
        model = ANSWER if phase == "answer" else JUDGE
        if phase == "judge":
            params["response_format"] = {"type": "json_object"}
        url = MODELS[SKILLS["reply"]["llm_module"]["llm"]["name"]]["base_url"]
        return self.post(url + "/chat/completions", dict(model=model, messages=messages, enable_thinking=False, **params))

    def embed(self, texts, phase, tag, query=False):
        params = {"dimension": 2560, "text_type": "query" if query else "document"}
        if query:
            params["instruct"] = DEFAULT_INSTRUCT
        request = dict(model=systems.EMBED_MODEL, input={"texts": texts}, parameters=params)
        key = hashlib.sha256(json.dumps(request, ensure_ascii=False).encode()).hexdigest()
        path = OUT / "cache" / (key + ".npy")
        import numpy as np
        if path.exists():
            return np.load(path)
        data = self.post("https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding", request)
        arr = np.asarray([r["embedding"] for r in sorted(data["output"]["embeddings"], key=lambda r: r["text_index"])], dtype="float32")
        assert arr.shape == (len(texts), 2560)
        path.parent.mkdir(exist_ok=True)
        with LOCK:
            with path.with_suffix(".tmp").open("wb") as stream:
                np.save(stream, arr)
            path.with_suffix(".tmp").replace(path)
        return arr

    def rerank(self, query, docs, phase, tag):
        body = dict(model=systems.RERANK_MODEL, input={"query":query, "documents":docs},
                    parameters={"top_n":len(docs), "return_documents":False, "instruct":DEFAULT_INSTRUCT})
        return self.post("https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",body)["output"]["results"]


def evaluate_short(case,provider,ret,cutoff,dest):
    if ret.meta.get("retrieval_error"):
        row = dict(answer="",prompt="",used_turns=[],meta=ret.meta,judge={"reason":"记忆检索接口失败，本轮没有生成回复"},passed=False)
        save(dest,dict(id=case["id"],cutoff=cutoff,logical_clock=True,answer_model=ANSWER,judge_model=JUDGE,rows=[row]))
        return
    prompt = ret.prompt + f"\n\n【现在】{case['now']}\n用户：{case['question']}"
    answer = provider.chat(ANSWER,[{"role":"user","content":prompt}],"answer",case["id"],temperature=0,max_tokens=700)["choices"][0]["message"]["content"]
    jp = runner.judge_prompt(case, answer)
    count=len(case["rubric"]["required"])
    for attempt in range(3):
        judgment = runner.parse_json(provider.chat(JUDGE,[{"role":"user","content":jp}],"judge",case["id"],temperature=0,max_tokens=700)["choices"][0]["message"]["content"])
        if len(judgment.get("required",[]))==count:
            break
        jp += f"\n请按上文编号逐条填写，required 列表必须恰好有 {count} 个元素，不要把同一编号拆成几条。"
    else:
        raise ValueError(f"{case['id']} 判分员未按 {count} 项要求分别报告")
    record = dict(answer=answer, prompt=ret.prompt, used_turns=ret.used_turns, meta=ret.meta, judge=judgment, passed=scoring.judge_pass(judgment))
    save(dest,dict(id=case["id"],cutoff=cutoff,logical_clock=True,answer_model=ANSWER,judge_model=JUDGE,rows=[record]))

def evaluate(persona, name):
    history = load_histories(DATA)[persona]
    short = [i for i in load_items(DATA) if i["persona"] == persona == "M01" and i["split"] == "dev"]
    probes, keys = natural.load_natural(DATA / "natural", "dev")
    cases = short + [p for p in probes if p["persona"] == persona]
    idx = natural.HistoryIndex(history)
    provider = Provider()
    if name == "qwen":
        adapter = systems.QwenRag(provider)
    else:
        from tianyi import Tianyi
        adapter = Tianyi(persona)
    pool = ThreadPoolExecutor(4)
    pending = []
    position = 0
    for case in sorted(cases, key=lambda c: (c["cutoff_turn"], c["id"])):
        for future in list(pending):
            if future.done():
                future.result()
                pending.remove(future)
        dest = OUT / name / persona / (case["id"].replace("/", "_") + ".json")
        if dest.exists():
            prev = json.loads(dest.read_text(encoding="utf8"))
            if name == "qwen" or prev.get("logical_clock") or all(not r["meta"]["hits"] for r in prev["rows"]):
                continue
        cutoff = case["cutoff_turn"]
        while position < cutoff:
            adapter.ingest(history[position])
            position += 1
        rows = []
        if "question" in case:
            ret = adapter.retrieve(case["question"], case["now"], cutoff)
            assert not any(t > cutoff for t in ret.used_turns)
            pending.append(pool.submit(evaluate_short,case,provider,ret,cutoff,dest))
            continue
        else:
            def reply(row, async_ok):
                assert not row["leak_turns_after_visible"]
                if row["meta"].get("retrieval_error") or any(r["meta"].get("retrieval_error") for r in rows):
                    row.update(answer="",judge={"reason":"记忆检索失败，当前多轮题无法继续作答"},score=0.0)
                    rows.append(row)
                    return
                msg = natural.answer_prompt(row["prompt"], row["time"], row["user"])
                row["answer"] = provider.chat(ANSWER,[{"role":"user","content":msg}],"answer",case["id"],temperature=0,max_tokens=500)["choices"][0]["message"]["content"]
                j = natural.judge_turn(provider,case,keys[case["id"]],rows,row,idx,case["id"])
                if j.get("judge_format_failure"):
                    raise ValueError("自然榜判分格式异常")
                row.update(judge=j,score=natural.turn_score(keys[case["id"]],j))
                rows.append(row)
            natural.run_item(adapter,provider,len(history),case,None,reply,name)
        save(dest,dict(id=case["id"],cutoff=cutoff,logical_clock=True,answer_model=ANSWER,judge_model=JUDGE,rows=rows))
        print(name, persona, case["id"], cutoff, flush=True)


    for future in pending:
        future.result()
    pool.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("system", choices=["qwen","tianyi"])
    p.add_argument("persona", choices=["M01","M02"])
    args = p.parse_args()
    evaluate(args.persona,args.system)
