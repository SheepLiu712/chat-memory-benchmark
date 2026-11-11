"""研究运行使用本机计量网关；复用基准价目表、限额与百炼适配。"""

import json
import os
import threading
import time
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

from . import gateway, runner, systems


class ResearchHandler(gateway.H):
    def _cached(self, route, body, call):
        # 在线延迟需要真实调用；不读评测网关的重放缓存。
        start = time.perf_counter()
        result = call()
        return result, False, time.perf_counter() - start

    def embed(self, body, meta):
        if body["model"] != systems.EMBED_MODEL or body.get("dimensions") != 2560:
            raise ValueError("各参评方案必须使用相同的嵌入模型和维度")
        return super().embed(body, meta)

    def chat(self, body, meta):
        if body["model"] != runner.ANSWER_MODEL:
            raise ValueError("研究运行的生成和判分必须使用同一个基准模型")
        answer = meta["phase"] == "answer"
        request_body = dict(body, model="deepseek-flash", stream=answer)
        if answer:
            request_body["stream_options"] = {"include_usage": True}
        req = urllib.request.Request(
            "https://api.deepseek.com/chat/completions",
            data=json.dumps(request_body, ensure_ascii=False).encode(),
            headers={
                "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as response:
            result = read_answer_stream(response) if answer else json.load(response)
        usage = result["usage"]
        self._record(
            meta,
            "chat",
            body["model"],
            usage["prompt_tokens"],
            usage["completion_tokens"],
            False,
            time.perf_counter() - start,
        )
        return result


def read_answer_stream(lines):
    chunks = []
    first = usage = model = finish = None
    for line in lines:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        model = event["model"]
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                if first is None:
                    first = time.perf_counter_ns()
                chunks.append(content)
            finish = choice.get("finish_reason") or finish
    else:
        raise ValueError("回复流在结束标记前断开")
    if first is None or usage is None or finish is None:
        raise ValueError("回复流缺少正文、结束原因或用量")
    return {
        "model": model,
        "usage": usage,
        "first_content_ns": first,
        "choices": [{"message": {"content": "".join(chunks)}, "finish_reason": finish}],
    }


@contextmanager
def serve(output):
    if gateway.UPSTREAM:
        raise ValueError("实测延迟需要直连服务，请清除 BENCH22_BAILIAN_UPSTREAM")
    state = gateway.State
    state.ledger = gateway.Ledger(str(output / "calls.jsonl"))
    state.entry_cost = None
    state.keys["dash"] = (
        os.environ.get("DASHSCOPE_API_KEY") or os.environ["QWEN_API_KEY"]
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), ResearchHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            thread.join()
