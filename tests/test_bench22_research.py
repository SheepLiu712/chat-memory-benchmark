"""研究采集回归：流式首字、候选可见范围、官方基线检索一致性。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark-2.2/harness"))
from bench22 import systems
from bench22.research import ObservedSystem
from bench22.research_gateway import read_answer_stream


class ResearchTests(unittest.TestCase):
    def test_first_text_ignores_role_and_reasoning_and_preserves_final_usage(self):
        events = [
            {"delta": {"role": "assistant", "content": ""}},
            {"delta": {"reasoning_content": "思考"}},
            {"delta": {"content": "天"}},
            {"delta": {"content": "依"}},
            {"delta": {}, "finish_reason": "stop"},
        ]

        def lines():
            for event in events:
                yield (
                    b"data: "
                    + json.dumps(
                        {"model": "deepseek-flash", "choices": [event]}
                    ).encode()
                )
            yield b'data: {"model":"deepseek-flash","choices":[],"usage":{"prompt_tokens":13,"completion_tokens":2}}'
            yield b"data: [DONE]"

        with patch(
            "bench22.research_gateway.time.perf_counter_ns", return_value=123
        ) as clock:
            response = read_answer_stream(lines())
        clock.assert_called_once()
        self.assertEqual(response["first_content_ns"], 123)
        self.assertEqual(response["choices"][0]["message"]["content"], "天依")
        self.assertEqual(response["usage"]["prompt_tokens"], 13)
        with self.assertRaises(ValueError):
            read_answer_stream(list(lines())[:-1])

    def test_observer_keeps_both_rankings_prompt_and_probe_rewind(self):
        gw = SimpleNamespace(
            case_id="A",
            round=0,
            embed=lambda texts, *args, **kw: [[1.0, len(t) % 9 + 1.0] for t in texts],
            rerank=lambda query, docs, *args: [
                {"index": i, "relevance_score": 1 / (1 + i)} for i in range(len(docs))
            ],
        )
        with tempfile.TemporaryDirectory() as temp:
            plain = systems.QwenRag(gw)
            traced = ObservedSystem(
                systems.QwenRag(gw), gw, "qwen-base", "M01", "dev", Path(temp)
            )
            for turn in range(1, 47):
                row = dict(
                    turn=turn, time="2026-11-11", user=f"第{turn}条", assistant="记下了"
                )
                plain.ingest(row)
                traced.ingest(row)
            expected = plain.retrieve("第10条", "", 46)
            actual = traced.retrieve("第10条", "", 46, item_id="A")
            self.assertEqual(
                (actual.prompt, actual.used_turns),
                (expected.prompt, expected.used_turns),
            )
            self.assertEqual(actual.meta["pool_turns"], expected.meta["pool_turns"])
            self.assertEqual(sum(c["selected"] for c in actual.meta["candidates"]), 10)
            mark = traced.mark()
            traced.begin_tail()
            traced.ingest(
                dict(turn=47, time="2026-11-11", user="临时旧事", assistant="听到了")
            )
            traced.retrieve("临时旧事", "", 47, item_id="A")
            traced.rewind(mark)
            gw.case_id = "B"
            after = traced.retrieve("第10条", "", 46, item_id="B")
            self.assertEqual(after.prompt, expected.prompt)
            self.assertTrue(
                all(c["source"]["case_id"] is None for c in after.meta["candidates"])
            )

    def test_wrong_persona_is_reported_even_at_a_visible_turn(self):
        gw = SimpleNamespace(case_id="A", round=0)
        system = systems.NoHistory()
        source = dict(split="dev", persona="M02", case_id=None, turn=1)
        system.retrieve = lambda *a, **kw: systems.Retrieval(
            "泄露", [1], {"candidates": [{"source_turn_id": 1, "source": source}]}
        )
        with tempfile.TemporaryDirectory() as temp:
            traced = ObservedSystem(system, gw, "new", "M01", "dev", Path(temp))
            traced.ingest(dict(turn=1))
            with self.assertRaises(ValueError):
                traced.retrieve("问", "", 1, "A")
            self.assertEqual(
                json.loads((Path(temp) / "leakage.jsonl").read_text(encoding="utf8"))[
                    "violations"
                ],
                [source],
            )
