"""小批真实冷写入：不复用冻结维护提案或文档向量，不覆盖质量结果。"""
import json
import time
from pathlib import Path
import performance as perf
from run import OUT, save
from bench22.release import load_histories
from bench22 import systems


def main():
    perf.DEST.mkdir(exist_ok=True)
    perf.requests.post=perf.metered_post
    from src.infrastructure.models.llm.module import LLMModule
    original=LLMModule.generate_response
    async def counted(self,**kwargs):
        started=time.perf_counter()
        result=await original(self,**kwargs)
        perf.CALLS.append(dict(system=perf.SYSTEM,phase=perf.PHASE,module=self.name,
            model=self.llm_client.get_interface_info().get("model"),
            usage=(self._recent_response or {}).get("usage",{}),elapsed_ms=(time.perf_counter()-started)*1000))
        return result
    LLMModule.generate_response=counted
    from tianyi import Tianyi
    histories=load_histories(perf.DATA)
    results=[]
    for persona in ("M01","M02"):
        for name in ("tianyi","qwen"):
            perf.SYSTEM=name
            perf.PHASE="setup"
            adapter=Tianyi(persona) if name=="tianyi" else systems.QwenRag(perf.LiveProvider())
            if name=="tianyi":
                adapter.vector_cache.clear()
                adapter.logdir=perf.DEST/"work"/"fresh-writes"/persona
                if adapter.logdir.exists():raise RuntimeError("冷写入输出已存在，拒绝缓存重跑")
            perf.PHASE="cold_ingest"
            started=time.perf_counter()
            for turn in histories[persona][:40]:adapter.ingest(turn)
            if name=="qwen":adapter._flush("cold-write")
            row=dict(system=name,persona=persona,turns=40,elapsed_ms=(time.perf_counter()-started)*1000,
                     note="按原策略正常阈值触发写入；不强迫旧策略抽取全部40轮。")
            results.append(row)
            save(perf.DEST/"cold-write.json",results)
            save(perf.DEST/"cold-write-calls.json",perf.CALLS)
            print(name,persona,round(row["elapsed_ms"]),flush=True)
            if name=="tianyi":adapter.loop.close()

if __name__=="__main__":main()
