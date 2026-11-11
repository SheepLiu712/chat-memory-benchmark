"""记忆基线对照。python -m bench22.research --out 新目录 [--limit 5]。"""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

from . import natural, runner, systems
from .release import jl, load_histories, sha256
from .research_gateway import serve

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "dataset"


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def ms(start):
    return (time.perf_counter_ns() - start) / 1e6


class TaggedGateway(systems.Gateway):
    def post(self, route, body, phase, tag=""):
        return super().post(route, body, phase, f"{self.case_id}#{self.round}|{tag}")


class ObservedSystem:
    def __init__(self, adapter, gw, mode, persona, split, directory):
        self.adapter, self.gw, self.mode = adapter, gw, mode
        self.persona, self.split, self.directory = persona, split, directory
        self.visible = []
        self.tail = False
        self.write_ms = 0
        adapter.trace_candidates = True
        # 新方案可以通过此回调报告内部增删改及其实际来源。
        adapter.record_memory_operation = self.operation

    def operation(self, operation, source, duration_ms):
        runner.append(
            self.directory / "operations.jsonl",
            dict(
                case_id=self.gw.case_id,
                round=self.gw.round,
                split=self.split,
                persona=self.persona,
                operation=operation,
                source=source,
                duration_ms=duration_ms,
                timestamp_ns=time.time_ns(),
            ),
        )

    def ingest(self, turn):
        scope = self.gw.case_id if self.tail else None
        source = dict(
            persona=self.persona, split=self.split, case_id=scope, turn=turn["turn"]
        )
        if turn["turn"] != len(self.visible) + 1:
            raise ValueError("历史轮次不连续")
        start = time.perf_counter_ns()
        self.adapter.ingest(dict(turn, source=source))
        duration = ms(start)
        self.visible.append(source)
        if self.mode != "none":
            self.write_ms += duration
            self.operation("ingest", source, duration)

    def mark(self):
        return len(self.visible), self.adapter.mark()

    def begin_tail(self):
        self.tail = True
        if hasattr(self.adapter, "begin_tail"):
            self.adapter.begin_tail()

    def rewind(self, mark):
        length, token = mark
        start = time.perf_counter_ns()
        self.adapter.rewind(token)
        duration = ms(start)
        if self.mode != "none":
            self.operation("rewind", self.visible[length:], duration)
        self.write_ms = 0
        del self.visible[length:]
        self.tail = False

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        self.started = time.perf_counter_ns()
        flush_ms = 0.0
        # 基线会在读取时等待尚未完成的历史嵌入。分别报告这段等待和索引就绪后的读取。
        if isinstance(self.adapter, systems.QwenRag) and self.adapter.pending:
            pending = list(self.adapter.pending)
            start = time.perf_counter_ns()
            self.adapter._flush("flush")
            flush_ms = ms(start)
            self.operation("index", [self.visible[i] for i in pending], flush_ms)
        start = time.perf_counter_ns()
        result = self.adapter.retrieve(question, now, cutoff_turn, item_id=item_id)
        read_ms = ms(start)
        candidates = result.meta.get("candidates", [])
        violations = []
        for c in candidates:
            turn = c["source_turn_id"]
            if (
                not 1 <= turn <= min(cutoff_turn, len(self.visible))
                or c["source"] != self.visible[turn - 1]
            ):
                violations.append(c["source"])
            source = c["source"]
            c.setdefault("score", c.get("cosine"))
            c.setdefault(
                "mem_id",
                json.dumps(
                    [source["split"], source["persona"], source["case_id"], turn],
                    ensure_ascii=False,
                ),
            )
        if any(
            t < 1 or t > cutoff_turn for t in result.used_turns
        ) or cutoff_turn != len(self.visible):
            violations.append(
                {"used_turns": result.used_turns, "visible_until": cutoff_turn}
            )
        if violations:
            runner.append(
                self.directory / "leakage.jsonl",
                dict(case_id=item_id, violations=violations),
            )
            raise ValueError(f"{item_id} 检索来源超出可见范围")
        if (
            self.mode not in ("none", "qwen-base")
            and result.used_turns
            and "candidates" not in result.meta
        ):
            raise ValueError("新方案需报告候选及其来源")
        self.measurement = dict(
            ingest_ms=self.write_ms,
            index_wait_ms=flush_ms,
            retrieve_ms=read_ms,
            retrieve_with_wait_ms=ms(self.started),
        )
        self.write_ms = 0
        return result


def collect(directory, url, inputs, history, mode, board, persona, split):
    directory.mkdir(parents=True)
    label = f"{mode}:{board}:{persona}"
    gw = TaggedGateway(url, "research", label)
    system = ObservedSystem(
        systems.REGISTRY[mode](gw), gw, mode, persona, split, directory
    )
    pos = 0
    for item in sorted(inputs, key=lambda x: (x["cutoff_turn"], x["id"])):
        gw.case_id, gw.round = item["id"], 0
        cutoff = item["cutoff_turn"]
        while pos < cutoff:
            system.ingest(history[pos])
            pos += 1

        def answer(row, async_ok=False):
            gw.round = row["k"]
            prompt = (
                natural.answer_prompt(row["prompt"], row["time"], row["user"])
                if board == "natural"
                else row["prompt"] + f"\n\n【现在】{row['time']}\n用户：{row['user']}"
            )
            start = time.perf_counter_ns()
            response = gw.chat(
                runner.ANSWER_MODEL,
                [{"role": "user", "content": prompt}],
                "answer",
                "reply",
                temperature=0,
                thinking={"type": "disabled"},
                max_tokens=500 if board == "natural" else 700,
            )
            end = time.perf_counter_ns()
            first = response["first_content_ns"]
            if not system.started <= start <= first <= end:
                raise ValueError("首字时间超出本轮时钟范围")
            row["answer"] = response["choices"][0]["message"]["content"]
            usage = response["usage"]
            row.update(
                case_id=item["id"],
                split=split,
                board=board,
                mode=mode,
                query=row["user"],
                retrieval=dict(
                    query=row["meta"].get("query", row["user"]),
                    cutoff_turn=cutoff,
                    visible_until=row["visible_until"],
                    candidates=row["meta"].get("candidates", []),
                    used_turns=row["used_turns"],
                ),
                latency_ms=dict(
                    system.measurement,
                    model_ttft_ms=(first - start) / 1e6,
                    online_ttft_ms=(first - system.started) / 1e6,
                    generate_ms=(end - start) / 1e6,
                    end_to_end_ms=(end - system.started) / 1e6,
                ),
                tokens=usage,
                served_model=response["model"],
                leakage_flag=False,
                memory_tokens=round(
                    usage["prompt_tokens"] * len(row["prompt"]) / len(prompt), 1
                ),
            )
            runner.append(directory / "responses.jsonl", row)
            gw.round += 1

        if board == "natural":
            natural.run_item(system, gw, len(history), item, directory, answer, mode)
        else:
            ret = system.retrieve(
                item["question"], item["now"], cutoff, item_id=item["id"]
            )
            answer(
                dict(
                    id=item["id"],
                    k=0,
                    persona=persona,
                    cutoff_turn=cutoff,
                    visible_until=cutoff,
                    prompt=ret.prompt,
                    meta=ret.meta,
                    used_turns=ret.used_turns,
                    time=item["now"],
                    user=item["question"],
                )
            )
    print("已采集", label, len(inputs), flush=True)


def public_inputs(data, split):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    if split == "sealed" and manifest.get("version") == "2.2-public":
        raise ValueError("公开包只包含开发题，封存运行需单独的授权题包")
    short = jl(data / "exam-inputs.jsonl")
    probes_path = (
        data
        / "natural"
        / ("natural-probes-dev.jsonl" if split == "dev" else "natural-probes.jsonl")
    )
    split_labels = {"test", "sealed"} if split == "sealed" else {"dev"}
    probes = [p for p in jl(probes_path) if p["split"] in split_labels]
    if any("split" not in i for i in short) and not (
        manifest.get("version") == "2.2-public"
        and split == "dev"
        or manifest.get("split") in split_labels
    ):
        raise ValueError("混合题包必须逐题标明 split，独立题包须在 manifest 声明 split")
    short = [
        i
        for i in short
        if i["persona"] == "M01" and i.get("split", split) in split_labels
    ]
    if any(
        "rubric" in row or "reference_answer" in row or "reference_reply" in row
        for row in short + probes
    ):
        raise ValueError("作答阶段只能读取公开题面，不得混入判分字段")
    if not short or not probes:
        raise ValueError("所选分组缺少题面")
    return short, probes, probes_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=["dev", "sealed"], default="dev")
    parser.add_argument(
        "--limit", type=int, help="每个赛道、人物最多取多少题，按截止轮排序"
    )
    parser.add_argument(
        "--new-system",
        choices=sorted(systems.REGISTRY),
        help="再加入一个已注册、支持来源追踪的适配器",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 须为正整数")
    modes = ["none", "qwen-base"]
    if args.new_system:
        if args.new_system in modes:
            parser.error("新方案与基线重复")
        modes.append(args.new_system)
    short, probes, probes_path = public_inputs(args.release, args.split)
    history = load_histories(args.release)
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = {}
    for board, items in (("short", short), ("natural", probes)):
        for persona in sorted({i["persona"] for i in items}):
            cases = sorted(
                (i for i in items if i["persona"] == persona),
                key=lambda i: (i["cutoff_turn"], i["id"]),
            )
            jobs[board, persona] = cases[: args.limit]
    manifest = dict(
        split=args.split,
        modes=modes,
        reply_model="deepseek-flash",
        canonical_model=runner.ANSWER_MODEL,
        embedding=systems.EMBED_MODEL,
        rerank=systems.RERANK_MODEL,
        dimensions=2560,
        temperature=0,
        gateway_replay_cache=False,
        prices="prices-2.2.0",
        limit=args.limit,
        concurrency=len(jobs) * len(modes),
        case_ids={f"{b}:{p}": [i["id"] for i in v] for (b, p), v in jobs.items()},
        sha256={
            str(f.relative_to(args.release)): sha256(f)
            for f in [
                args.release / "exam-inputs.jsonl",
                probes_path,
                *sorted((args.release / "histories").glob("*.jsonl")),
            ]
        },
    )
    write_json(args.out / "manifest.json", manifest)
    with serve(args.out) as url:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=manifest["concurrency"]
        ) as pool:
            futures = [
                pool.submit(
                    collect,
                    args.out / mode / board / persona,
                    url,
                    items,
                    history[persona],
                    mode,
                    board,
                    persona,
                    args.split,
                )
                for (board, persona), items in jobs.items()
                for mode in modes
            ]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        if args.split == "sealed":
            print("封存作答已完成。评分交给授权评测方，研究端只读取脱敏评分结果。")
            return
        from .research_report import grade_and_report

        grade_and_report(args.out, args.release, url, manifest)


if __name__ == "__main__":
    main()
