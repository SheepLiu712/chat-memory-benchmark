"""从原始补测汇总生成中文报告。"""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
p=root/"performance-20261203"
summary=json.loads((p/"summary.json").read_text(encoding="utf-8"))
cost=json.loads((p/"costs.json").read_text(encoding="utf-8"))
cold=json.loads((p/"cold-write.json").read_text(encoding="utf-8"))
lines=["# 性能补测结果", "", "旧策略为基线，原生 QwenRAG 为目标。正式测量日期为 2026-12-03；完整配置、采样、历史来源限制见 manifest.json 及上级 README。", "", "## 索引就绪后的配对性能", "", "每套策略24道题，包含12道事实题与12道完整回放尾部对话的自然A层题。以下单位均为毫秒；P50为中位数，P95为当前样本第95百分位。在线首字从索引就绪后开始检索计时，不含历史索引恢复或新数据索引等待，也不含TTS、画像和演唱。", "", "| 指标 | 旧策略 P50 / P95 | QwenRAG P50 / P95 |", "| --- | ---: | ---: |"]
for key,label in [("retrieve_ms","检索（含旧策略话题提取）"),("model_ttft_ms","回复模型首字"),("online_ttft_ms","索引就绪后在线首字"),("end_to_end_ms","检索至完整回复")]:
    a,b=summary["tianyi"][key],summary["qwen"][key]
    lines.append(f"| {label} | {a['p50']:.1f} / {a['p95']:.1f} | {b['p50']:.1f} / {b['p95']:.1f} |")
lines += ["", "## 标准价折算费用", "", "费用是本批次用量按公开标准价计算的人民币金额，不是供应商账单。未扣缓存折扣。因超时或中断没有返回用量的调用不能计为零费用；如存在 failures.jsonl，另行列出其次数，费用为已返回用量的部分。没有重新调用裁判。", "", "| 策略 | 阶段 | 模型 | 调用数 | 输入 token | 输出 token | 折算元 | 缺用量调用 |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
for g in cost["groups"]:
    lines.append(f"| {g['system']} | {g['phase']} | {g['model']} | {g['calls']} | {g['input_tokens']} | {g['output_tokens']} | {g['estimated_cny']:.6f} | {g['missing_usage']} |")
lines += ["", "## 真实冷写入", "", "两个人物各前40轮，每套策略共80轮。旧策略按自身抽取及压缩阈值执行，QwenRAG按原文写入并完成向量索引；它们产生的记忆条数不要求相等。未复用冻结提案或文档向量。两批数据不足以报告有意义的写入P95。", "", "| 策略 | 人物 | 输入轮数 | 完成耗时（毫秒） |", "| --- | --- | ---: | ---: |"]
for r in cold:lines.append(f"| {r['system']} | {r['persona']} | {r['turns']} | {r['elapsed_ms']:.1f} |")
failures=p/"failures.jsonl"
n=sum(1 for _ in failures.open(encoding="utf-8")) if failures.exists() else 0
lines += ["", "## 验证边界", "", f"正式运行记录到的回复重试失败次数：{n}。重试发生时成功样本耗时包括前序失败所耗时间；无用量的失败调用费用无法恢复。此前诊断阶段的失败及协议修正不进入本次配对汇总，相关记录仍保留。", "", "部署目录盘点得到138条歌曲元数据，完整原始元数据JSON为483646字节，基准最长历史记录为4706字节。这是体积盘点，不代表有效唱段或最终Reply模型token容量已经验收。新接口实现后仍需核对实际组装提示的容量。", "", "这些结果补充可复核的抽样性能与写入成本，不代替全量并发测试、洛天依专项题、生产端到端验收。历史质量成绩的准确Agent提交未知；本次使用明确的兼容旧版本和当前冻结配置，不能倒推历史运行成本。"]
(p/"报告.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("报告已生成")
