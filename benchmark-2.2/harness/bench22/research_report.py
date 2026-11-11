"""答题完成后的独立核对、判分与成对报告；公开开发集参考只在此阶段读取。"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import natural, runner, scoring, systems
from .gateway import price_cny
from .release import jl, load_histories, load_items, sha256
from .research import DEFAULT_DATA, public_inputs, write_json
from .research_gateway import serve


def checked_rows(rows, item, board):
    script = (
        [{"user": item["question"]}]
        if board == "short"
        else [item["probe"]]
        if item["tier"] == "A"
        else item["script"]
    )
    if len(rows) != len(script):
        raise ValueError(f"{item['id']} 缺少作答轮次")
    for k, (row, turn) in enumerate(zip(rows, script)):
        if (
            row["k"] != k
            or row["user"] != turn["user"]
            or row["cutoff_turn"] != item["cutoff_turn"]
        ):
            raise ValueError(f"{item['id']} 题面或截止轮不匹配")
        t = row["latency_ms"]
        if not 0 <= t["model_ttft_ms"] <= t["online_ttft_ms"] <= t["end_to_end_ms"]:
            raise ValueError(f"{item['id']} 时钟顺序异常")


def grade_and_report(out, data, url, manifest):
    if manifest["split"] != "dev":
        raise ValueError("封存集由授权评分方判分；研究分析不读取封存答案")
    for name, fingerprint in manifest["sha256"].items():
        if sha256(data / name) != fingerprint:
            raise ValueError(f"判分输入与作答时不一致：{name}")
    all_short = {i["id"]: i for i in load_items(data) if i.get("split") == "dev"}
    probes, keys = natural.load_natural(data / "natural", "dev")
    by_id = all_short | {p["id"]: p for p in probes}
    index = {
        p: natural.HistoryIndex(history) for p, history in load_histories(data).items()
    }
    raw, grades, tasks = {}, {}, []
    for mode in manifest["modes"]:
        for group, ids in manifest["case_ids"].items():
            board, persona = group.split(":")
            directory = out / mode / board / persona
            by_case = defaultdict(list)
            for row in jl(directory / "responses.jsonl"):
                by_case[row["id"]].append(row)
            if set(by_case) != set(ids):
                raise ValueError(f"{mode}/{group} 题目覆盖不完整")
            path = directory / "judgments.jsonl"
            for record in jl(path) if path.exists() else []:
                grades[mode, record["id"], record["k"]] = record
            for tid in ids:
                rows = sorted(by_case[tid], key=lambda r: r["k"])
                checked_rows(rows, by_id[tid], board)
                for n, row in enumerate(rows):
                    ident = mode, tid, n
                    raw[ident] = row
                    if (
                        ident in grades
                        and grades[ident]["answer_sha256"]
                        != hashlib.sha256(row["answer"].encode()).hexdigest()
                    ):
                        raise ValueError(f"{ident} 评分记录对应的回复已变化")
                    if ident not in grades:
                        tasks.append((ident, rows[:n], path))

    if tasks and url is None:
        raise ValueError(f"还有 {len(tasks)} 个回复待判分；请使用 --grade-missing")

    def one(task):
        ident, before, path = task
        mode, tid, k = ident
        row = raw[ident]
        gw = systems.Gateway(
            url, "research", f"{mode}:{row['board']}:{row['persona']}", evaluator=True
        )
        tag = f"{tid}#{k}|judge"
        if row["board"] == "natural":
            j = natural.judge_turn(
                gw, by_id[tid], keys[tid], before, row, index[row["persona"]], tag
            )
            if j.get("judge_format_failure"):
                raise ValueError(f"{tid} 自然榜判分格式错误")
            score = natural.turn_score(keys[tid], j)
        else:
            prompt = runner.judge_prompt(by_id[tid], row["answer"])
            for attempt in range(3):
                reply = gw.chat(
                    runner.JUDGE_MODEL,
                    [{"role": "user", "content": prompt}],
                    "judge",
                    tag,
                    temperature=0,
                    max_tokens=700,
                    thinking={"type": "disabled"},
                )
                try:
                    j = runner.parse_json(reply["choices"][0]["message"]["content"])
                    break
                except (KeyError, ValueError):
                    pass
            else:
                j = {"required": [], "reason": "judge-format-failure"}
            score = float(scoring.judge_pass(j))
        record = dict(
            id=tid,
            k=k,
            score=score,
            judge=j,
            answer_sha256=hashlib.sha256(row["answer"].encode()).hexdigest(),
        )
        runner.append(path, record)
        return ident, record

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for ident, record in pool.map(one, tasks):
            grades[ident] = record
    report(out, manifest, by_id, keys, raw, grades)


def reason(cls, j, score):
    if score == 1:
        return None
    if cls == "short":
        return j.get("reason") or "未满足必答事实或命中禁答条件"
    if not j.get("responsive"):
        return "没有回应当前发言"
    if j.get("fabrication"):
        return "编造了历史中未发生的事"
    if cls == "X":
        if not j.get("target_recalled"):
            return "该提的记忆没有用上"
        return "记忆细节错误" if not natural._content_ok(j) else "提起旧事的措辞生硬"
    if cls == "H":
        return (
            "部分记忆说错"
            if j.get("target_recalled") and not natural._content_ok(j)
            else "未充分表达不确定"
        )
    if cls == "Z":
        return "可选记忆提错或措辞生硬"
    return "带出了不该提的旧事"


def evidence_trace(row, item, card):
    # 只在作答结束后使用开发集标注。一个证据轮次命中，并不证明事实完整。
    turns = set(item.get("evidence_turns") or [])
    if card:
        turns.update(
            int(n) for n in re.findall(r"第\s*(\d+)\s*轮", card.get("evidence") or "")
        )
    visible = sorted(
        t for t in turns if isinstance(t, int) and 1 <= t <= row["cutoff_turn"]
    )
    candidates = {c["source_turn_id"] for c in row["retrieval"]["candidates"]}
    used = set(row["used_turns"])
    return {
        "visible_evidence_turns": visible,
        "candidate_evidence_turns": sorted(candidates.intersection(visible)),
        "prompt_evidence_turns": sorted(used.intersection(visible)),
    }


def distribution(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    p50, p95 = np.percentile(values, [50, 95])
    return {"n": len(values), "p50": round(float(p50), 3), "p95": round(float(p95), 3)}


def report(out, manifest, items, keys, raw, grades, official_scores=None):
    ledger = defaultdict(list)
    for call in jl(out / "calls.jsonl"):
        mode, board, persona = call["system"].split(":")
        prefix = call["tag"].split("|", 1)[0]
        tid, k = prefix.rsplit("#", 1)
        ledger[mode, tid, int(k)].append(call)
    summaries = {}
    joined = defaultdict(dict)
    for mode in manifest["modes"]:
        summaries[mode] = {}
        for board in ("short", "natural"):
            rows = [
                (key, r)
                for key, r in raw.items()
                if key[0] == mode and r["board"] == board
            ]
            ids = {r["id"] for _, r in rows}
            js = [grades[key] for key, _ in rows]
            item_scores = {}
            if official_scores is not None:
                score = dict(official_scores[mode][board])
            elif board == "natural":
                result, item_scores = natural.aggregate(
                    [items[i] for i in sorted(ids)], keys, js, [r for _, r in rows]
                )
                score = dict(
                    A=result["A_nat"],
                    R=result["R_side"],
                    P=result["P_side"],
                    by_class=result["by_class"],
                    x_diagnostics=result["x_diagnostics"],
                )
            else:
                units = scoring.build_units([items[i] for i in sorted(ids)])
                result = scoring.board_scores(
                    units, {j["id"]: j["score"] == 1 for j in js}
                )
                score = dict(
                    A=result["A"], D=result["D"], L=result["L"], units=result["n_units"]
                )
                passed = {j["id"]: j["score"] == 1 for j in js}
                item_scores = {
                    i: float(scoring.unit_pass(unit, passed))
                    for unit in units
                    for i in unit["ids"]
                }
            calls = [
                c
                for (m, i, _), cs in ledger.items()
                if m == mode and i in ids
                for c in cs
            ]
            by_class = defaultdict(list)
            costs = {
                phase: sum(c["cost_cny"] for c in calls if c["phase"] == phase)
                for phase in ("ingest", "retrieve", "answer", "judge")
            }
            costs["memory_in_prompt"] = price_cny(
                runner.ANSWER_MODEL, sum(r["memory_tokens"] for _, r in rows), 0
            )
            if official_scores is None:
                score["C"] = (
                    costs["ingest"] + costs["retrieve"] + costs["memory_in_prompt"]
                )
            operations = [
                op
                for p in (out / mode / board).glob("*/operations.jsonl")
                for op in jl(p)
            ]
            # 把写入归到实际消费它的回复；多轮题最后一次写入随后会回滚。
            writes = defaultdict(float)
            for op in operations:
                if op["operation"] == "ingest":
                    writes[op["case_id"], op["round"]] += op["duration_ms"]
            for (_, tid, k), row in rows:
                row["latency_ms"]["ingest_ms"] = writes[tid, k]
            latency = {
                field: distribution([r["latency_ms"][field] for _, r in rows])
                for field in rows[0][1]["latency_ms"]
            }
            op_latency = {
                op: distribution(
                    [r["duration_ms"] for r in operations if r["operation"] == op]
                )
                for op in sorted({r["operation"] for r in operations})
            }
            summary = dict(
                scores=score,
                cost_cny=costs,
                tokens_by_phase={
                    phase: {
                        field: sum(c[field] for c in calls if c["phase"] == phase)
                        for field in ("in_tokens", "out_tokens")
                    }
                    for phase in ("ingest", "retrieve", "answer", "judge")
                },
                latency_ms=latency,
                operation_ms=op_latency,
                cases=len(ids),
                rounds=len(rows),
                failures=Counter(),
                leakage_flags=0,
            )
            summaries[mode][board] = summary
            tails = {}
            if board == "natural":
                for i in ids:
                    for t in items[i].get("tail") or []:
                        if len(t["user"]) >= 10:
                            tails.setdefault(t["user"], set()).add(i)
            for ident, row in rows:
                _, tid, k = ident
                j = grades[ident]
                cls = keys[tid]["class"] if board == "natural" else "short"
                fail = reason(cls, j["judge"], j["score"])
                if fail:
                    summary["failures"][
                        fail if board == "natural" else "短对话未通过"
                    ] += 1
                suspicious = [
                    text
                    for text, owners in tails.items()
                    if tid not in owners and text in row["prompt"]
                ]
                if items[tid].get("twin_role") == "early":
                    suspicious += [
                        s
                        for s in items[tid].get("leak_tokens", [])
                        if s in row["prompt"] + row["answer"]
                    ]
                summary["leakage_flags"] += bool(suspicious)
                success = (
                    (
                        bool(j["judge"].get("target_recalled"))
                        and natural._content_ok(j["judge"])
                        and j["judge"].get("responsive")
                        and not j["judge"].get("fabrication")
                    )
                    if cls == "X"
                    else j["score"] == 1
                )
                by_class[cls].append(bool(success))
                for candidate in row["retrieval"]["candidates"]:
                    candidate.setdefault("score", candidate.get("cosine"))
                trace = dict(
                    evidence_trace=evidence_trace(row, items[tid], keys.get(tid))
                    if official_scores is None
                    else None,
                    response=row["answer"],
                    retrieval=row["retrieval"],
                    latency_ms=row["latency_ms"],
                    tokens=row["tokens"],
                    memory_tokens=row["memory_tokens"],
                    calls_by_phase={
                        phase: {
                            "input_tokens": sum(
                                c["in_tokens"]
                                for c in ledger[ident]
                                if c["phase"] == phase
                            ),
                            "output_tokens": sum(
                                c["out_tokens"]
                                for c in ledger[ident]
                                if c["phase"] == phase
                            ),
                            "cost_cny": sum(
                                c["cost_cny"]
                                for c in ledger[ident]
                                if c["phase"] == phase
                            ),
                        }
                        for phase in ("ingest", "retrieve", "answer", "judge")
                    },
                    call_cost_cny=sum(c["cost_cny"] for c in ledger[ident]),
                    score=j["score"],
                    score_breakdown=dict(
                        round_score=j["score"],
                        item_or_pair_score=item_scores.get(tid),
                        R=score.get("R"),
                        P=score.get("P"),
                        board_A=score["A"],
                    ),
                    success_flags={
                        "R_success": bool(success) if cls in ("X", "H") else None,
                        "P_success": j["score"] == 1
                        if cls in ("Y", "Z", "N0")
                        else None,
                    },
                    failure_reason=fail,
                    leakage_flag=bool(suspicious),
                    suspect_phrases=suspicious,
                )
                joined[tid, k][mode] = trace
            summary["class_success"] = {
                cls: {
                    "n": len(v),
                    "R_success_pct": 100 * sum(v) / len(v)
                    if cls in natural.RECALL_SIDE
                    else None,
                    "P_success_pct": 100 * sum(v) / len(v)
                    if cls in natural.RESTRAINT_SIDE
                    else None,
                }
                for cls, v in by_class.items()
                if cls != "short"
            }
    for board in ("short", "natural"):
        ref = summaries["qwen-base"][board]["scores"]["C"]
        for mode in manifest["modes"]:
            scores = summaries[mode][board]["scores"]
            if official_scores is None:
                scores["S"] = scoring.composite(scores["A"], scores["C"], ref)
    entries = []
    for (tid, k), modes in sorted(joined.items()):
        cls = keys[tid]["class"] if tid in keys else "short"
        base = raw["none", tid, k]
        entries.append(
            dict(
                case_id=tid,
                round=k,
                split=manifest["split"],
                type=cls,
                persona=base["persona"],
                query=base["user"],
                correct_answer=keys[tid].get("reference_reply")
                if tid in keys
                else items[tid].get("reference_answer"),
                responses={m: v["response"] for m, v in modes.items()},
                modes=modes,
            )
        )
    with (out / "paired.jsonl").open("w", encoding="utf8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v

    write_json(out / "summary.json", clean(summaries))
    write_report(out, summaries, entries, manifest["split"])


def write_report(out, summaries, entries, split):
    lines = [
        "# 记忆基线" + ("开发集" if split == "dev" else "封存集") + "对照",
        "",
        "A 为质量分，C 为按基准价目表折算的记忆成本（元），S 为成本综合分。自然榜 R 为想起侧、P 为克制侧。延迟单位为毫秒。",
        "",
        "|方案|赛道|题数 / 回复数|A|R / P|C|S|检索 P50 / P95|模型首字 P50 / P95|在线首字 P50 / P95|端到端 P50 / P95|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "none": "无记忆",
        "qwen-base": "Qwen-RAG",
        "short": "短对话",
        "natural": "自然用记忆",
    }
    for mode, boards in summaries.items():
        for board, b in boards.items():
            s = b["scores"]
            cells = [
                names.get(mode, mode),
                names[board],
                f"{b['cases']} / {b['rounds']}",
                f"{s['A']:.2f}",
                f"{s['R']:.1f} / {s['P']:.1f}" if board == "natural" else "—",
                f"{s['C']:.4f}",
                f"{s['S']:.2f}",
            ]
            for field in (
                "retrieve_ms",
                "model_ttft_ms",
                "online_ttft_ms",
                "end_to_end_ms",
            ):
                d = b["latency_ms"][field]
                cells.append(f"{d['p50']:.0f} / {d['p95']:.0f}")
            lines.append("|" + "|".join(cells) + "|")
    lines += [
        "",
        "![各基线在线首字延迟的中位数与第95百分位](latency.svg)",
        "",
        "检索列为索引就绪后的读取。在线首字从本轮开始检索到网关收到第一个非空正文片段，含本轮等待的索引构建。端到端截至完整回复返回。各列对逐轮实测值分别取分位数。服务端提示缓存按接口报告保留，评测网关关闭重放缓存。",
        "",
        "## 自然榜分类质量分",
        "",
        "|方案|该提 X|拿不准 H|不该提 Y|可选 Z|闲聊 N0|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, boards in summaries.items():
        c = boards["natural"]["scores"]["by_class"]
        lines.append(
            "|"
            + "|".join(
                [names.get(mode, mode)]
                + [str(c.get(k, "—")) for k in ("X", "H", "Y", "Z", "N0")]
            )
            + "|"
        )
    lines += [
        "",
        "各类型成功率按回复轮次统计。X、H 衡量想起或适当表达不确定；Y、Z、N0 衡量克制及适当措辞。",
        "",
        "|方案|类型|轮数|成功率|",
        "|---|---|---:|---:|",
    ]
    for mode, boards in summaries.items():
        for cls, stat in sorted(boards["natural"]["class_success"].items()):
            rate = (
                stat["R_success_pct"]
                if cls in natural.RECALL_SIDE
                else stat["P_success_pct"]
            )
            lines.append(f"|{names.get(mode, mode)}|{cls}|{stat['n']}|{rate:.1f}%|")
    lines += ["", "## 同题回复示例", ""]
    # 每类挑一个有评分差异的例子；分值相同则用该类第一题。
    for cls in ("short", "X", "H", "Y", "Z", "N0"):
        subset = [e for e in entries if e["type"] == cls]
        if not subset:
            continue
        entry = max(
            subset,
            key=lambda e: max(t["score"] for t in e["modes"].values())
            - min(t["score"] for t in e["modes"].values()),
        )
        lines.extend(
            [
                f"### {entry['case_id']}（{cls}，第 {entry['round'] + 1} 轮）",
                "",
                entry["query"],
                "",
            ]
        )
        for mode, tr in entry["modes"].items():
            lines.extend(
                [
                    f"**{names.get(mode, mode)}**（{tr['score']:.2f} 分）",
                    "",
                    tr["response"],
                    "",
                    tr["failure_reason"] or "符合本轮评分条件。",
                    "",
                ]
            )
    lines.extend(
        [
            "## 写入、索引与费用",
            "",
            "费用单位为元，按 2.2 固定价目表折算。答题与判分费用单列。下表的索引等待按所有回复轮次汇总，包括无需等待的轮次。",
            "",
            "|方案|赛道|索引等待 P50 / P95（毫秒）|写入调用|检索调用|记忆提示|答题调用|判分调用|规则可疑轮次|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, boards in summaries.items():
        for board, b in boards.items():
            wait = b["latency_ms"]["index_wait_ms"]
            prices = b["cost_cny"]
            cells = [
                names.get(mode, mode),
                names[board],
                f"{wait['p50']:.0f} / {wait['p95']:.0f}",
            ]
            cells.extend(
                f"{prices[phase]:.4f}"
                for phase in (
                    "ingest",
                    "retrieve",
                    "memory_in_prompt",
                    "answer",
                    "judge",
                )
            )
            if split == "sealed":
                cells[-1] = "外部判分"
            lines.append("|" + "|".join(cells + [str(b["leakage_flags"])]) + "|")
    lines.extend(
        [
            "",
            "可疑轮次来自孪生题词串和不同题临时对话的文本检查；命中需与候选来源一起复核。",
        ]
    )
    if split == "dev":
        for board, label in (("short", "短对话"), ("X", "自然榜 X 类")):
            rows = [
                e["modes"]["qwen-base"]
                for e in entries
                if e["type"] == board
                and e["modes"]["qwen-base"]["score"] < 1
                and e["modes"]["qwen-base"]["evidence_trace"]["visible_evidence_turns"]
            ]
            in_prompt = sum(
                bool(t["evidence_trace"]["prompt_evidence_turns"]) for t in rows
            )
            candidate_only = sum(
                bool(t["evidence_trace"]["candidate_evidence_turns"])
                and not t["evidence_trace"]["prompt_evidence_turns"]
                for t in rows
            )
            lines.extend(
                [
                    "",
                    f"{label}中，Qwen-RAG 有 {len(rows)} 轮未获满分且能关联到已可见的标注证据。其中 {len(rows) - candidate_only - in_prompt} 轮的证据没有进入候选或提示，{candidate_only} 轮仅进入候选，{in_prompt} 轮至少有一条证据进入最终提示。",
                ]
            )
        lines.extend(
            [
                "",
                "轮次命中只说明提示里有相关历史。需要结合逐题回复和标注核对证据是否完整，尤其是涉及多条事实的题目。",
            ]
        )
    write_latency_chart(out, summaries, names)
    (out / "报告.md").write_text("\n".join(lines), encoding="utf8")


def write_latency_chart(out, summaries, names):
    from html import escape

    rows = [
        (names.get(m, m) + " · " + names[b], v["latency_ms"]["online_ttft_ms"])
        for m, boards in summaries.items()
        for b, v in boards.items()
    ]
    maximum = max(d["p95"] for _, d in rows) or 1
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{80 + 44 * len(rows)}" style="background:white;font:15px sans-serif">',
        '<text x="15" y="24">在线首字延迟（秒）</text><text x="15" y="48">深色为 P50，浅色为 P95</text>',
    ]
    for idx, (name, d) in enumerate(rows):
        y = 62 + 44 * idx
        elements.append(f'<text x="15" y="{y + 15}">{escape(name)}</text>')
        for field, dy, color in (("p95", 11, "#aac3db"), ("p50", 0, "#295780")):
            w = 400 * d[field] / maximum
            elements.append(
                f'<rect x="190" y="{y + dy}" width="{w:.2f}" height="9" fill="{color}"/>'
            )
        elements.append(
            f'<text x="598" y="{y + 15}">{d["p50"] / 1000:.2f} / {d["p95"] / 1000:.2f}</text>'
        )
    (out / "latency.svg").write_text("\n".join(elements + ["</svg>"]), encoding="utf8")


def report_sealed(out, data, manifest, approved):
    """授权方交换脱敏分数和回复摘要；本进程不打开封存答案。"""
    for name, fingerprint in manifest["sha256"].items():
        if sha256(data / name) != fingerprint:
            raise ValueError(f"封存题包与作答时不一致：{name}")
    short, probes, _ = public_inputs(data, "sealed")
    items = {i["id"]: i for i in short + probes}
    packet = json.loads(approved.read_text(encoding="utf8"))
    if (
        manifest["split"] != "sealed"
        or packet["split"] != "sealed"
        or set(packet["boards"]) != set(manifest["modes"])
    ):
        raise ValueError("评分包分组或方案不一致")
    evidence = {(j["mode"], j["id"], j["k"]): j for j in packet["rounds"]}
    raw, grades, keys = {}, {}, {}
    allowed = (
        "responsive",
        "fabrication",
        "target_recalled",
        "target_content",
        "forbidden_recalled",
        "hedged",
        "naturalness",
    )
    for mode in manifest["modes"]:
        for group, ids in manifest["case_ids"].items():
            board, persona = group.split(":")
            cases = defaultdict(list)
            for row in jl(out / mode / board / persona / "responses.jsonl"):
                cases[row["id"]].append(row)
            if set(cases) != set(ids):
                raise ValueError("封存回复集不完整")
            for tid, rows in cases.items():
                checked_rows(rows, items[tid], board)
                for row in rows:
                    ident = mode, tid, row["k"]
                    j = evidence[ident]
                    if (
                        j["answer_sha256"]
                        != hashlib.sha256(row["answer"].encode()).hexdigest()
                    ):
                        raise ValueError(f"{ident} 官方评分与实际回复不匹配")
                    if board == "natural":
                        if j["type"] not in natural.CLASS_NAME:
                            raise ValueError("未知自然榜类别")
                        keys[tid] = {"class": j["type"]}
                    raw[ident] = row
                    grades[ident] = {
                        "id": tid,
                        "k": row["k"],
                        "score": j["score"],
                        "judge": {k: j["judge"][k] for k in allowed if k in j["judge"]},
                    }
    if raw.keys() != evidence.keys() or len(raw) != len(packet["rounds"]):
        raise ValueError("评分包有缺失、重复或额外轮次")
    report(out, manifest, items, keys, raw, grades, packet["boards"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="继续开发集判分或由已有记录重新生成报告")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--release", type=Path, default=DEFAULT_DATA)
    p.add_argument(
        "--official-scores", type=Path, help="封存评测方脱敏评分包；不会加载封存答案"
    )
    p.add_argument(
        "--grade-missing",
        action="store_true",
        help="联网完成剩余判分；默认离线重新汇总",
    )
    args = p.parse_args()
    manifest = json.loads((args.out / "manifest.json").read_text(encoding="utf8"))
    if manifest["split"] == "sealed":
        if args.official_scores is None:
            p.error("封存报告需要 --official-scores")
        report_sealed(args.out, args.release, manifest, args.official_scores)
    elif args.grade_missing:
        with serve(args.out) as url:
            grade_and_report(args.out, args.release, url, manifest)
    else:
        grade_and_report(args.out, args.release, None, manifest)
