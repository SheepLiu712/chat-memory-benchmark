"""天依文本聊天长期记忆适配；按合成会话边界和项目压缩阈值推进。"""
import asyncio
import copy
import json
import os
import uuid
import time
from functools import partial
from unittest.mock import patch
import requests
from src.domain.memory_record import MemoryRecord
import chromadb
from chromadb.config import Settings
from datetime import datetime
from pathlib import Path
from run import CONFIG, SKILLS, OUT, SERVER, DATA, save
from bench22 import systems
from bench22.release import jl
from src.agent.skills.adapters.memory import AgentMemory
from src.agent.skills.contracts import SkillInvocation
from src.agent.skills.cognitive.intentional_memory import ExplicitMemoryIntentSkill
from src.agent.skills.cognitive.jargon_recognition import JargonRecognitionSkill
from src.agent.skills.cognitive.topic_extraction import TopicExtractionSkill
from src.agent.skills.memory_retrieval import MemoryQuery, MemoryRetrievalSkill
from src.agent.skills.memory_write import MemoryWriteSkill, MemoryFact, MemoryScope, MemoryBasis
from src.domain.agent import CancellationToken
from src.infrastructure.models.service import LLMService
from src.infrastructure.persistence.database import DatabaseManager
from src.infrastructure.persistence.database.vector_store import ChromaVectorStore


class Tianyi:
    def __init__(self, persona):
        self.persona = persona
        self.turns = []
        self.tail = False
        self.progress = self.compacted = 0
        self.summary = ""
        self.loop = asyncio.new_event_loop()
        self.sessions = [r["会话"] for r in jl(DATA / "histories" / (persona+".jsonl"))]
        self.logdir = OUT / "writes" / persona
        # 新运行独占索引，恢复时仅按可见前缀重新投影冻结的写入文本。
        tmp = OUT / "storage" / persona / uuid.uuid4().hex
        conf = copy.deepcopy(CONFIG["llm_service"])
        conf["prompt_manager"]["template_dir"] = str(SERVER / "res/agent/prompts")
        for model in conf["available_llms"].values():
            model["api_key"] = os.environ["QWEN_API_KEY"]
        conf["available_audio_models"] = conf["available_vlms"] = {}
        service = LLMService(conf)
        vc = copy.deepcopy(CONFIG["agent_runtime"]["vector_store"])
        vc["vector_store_path"] = str(tmp / "vector")
        vc["embedding_model"]["api_key"] = os.environ["SILICONFLOW_API_KEY"]
        self.vector_cache = {}
        self.failed_vector = None
        for old_path in tmp.parent.glob("*/vector"):
            if old_path == tmp/"vector":
                continue
            client = chromadb.PersistentClient(path=str(old_path),settings=Settings(anonymized_telemetry=False))
            saved = client.get_collection(vc["collection_name"]).get(include=["documents","embeddings"])
            self.vector_cache.update(zip(saved["documents"],saved["embeddings"]))
        self.vectors = ChromaVectorStore(vc)
        self.embedding_client = self.vectors._embedding_function
        self.real_embed = self.embedding_client._embed
        self.embedding_client._embed = self.cached_embed
        self.db = DatabaseManager(dict(sql_db_folder=str(tmp),sql_db_file="memory.sqlite",memory_store={}))
        maintenance = SKILLS["cognitive_maintenance"]
        self.comp = maintenance["conversation_compaction"]
        self.summarizer = service.register_llm_module("bench.summary",self.comp["llm_module"])
        self.memory = AgentMemory(dict(memory_writer=SKILLS["memory_write"], user_profile=maintenance["user_profile"]),
                                  service,database_manager=self.db,vector_store=self.vectors)
        self.writer = MemoryWriteSkill(SKILLS["memory_write"],llm_service=service,memory_store=self.db.memory_store,
                                       vector_store=self.vectors,characters=("luotianyi",))
        self.intent = ExplicitMemoryIntentSkill(SKILLS["explicit_memory_intent"])
        self.inv = SkillInvocation("luotianyi",persona,"benchmark-"+persona,CancellationToken())
        self.topic = TopicExtractionSkill(SKILLS["topic_extraction"],service,understanding=JargonRecognitionSkill(SKILLS["jargon_recognition"]))
        self.reader = MemoryRetrievalSkill({},memories={"luotianyi":self.memory},singing=None,knowledge=None)
        self.sources = {}

    def cached_embed(self, text):
        if text not in self.vector_cache:
            try:
                for attempt in range(4):
                    try:
                        self.vector_cache[text] = self.real_embed(text)
                        break
                    except requests.HTTPError as error:
                        if error.response is None or error.response.status_code not in (429,502,503,504) or attempt==3:
                            raise
                        time.sleep(2**attempt)
            except requests.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 400:
                    self.failed_vector = dict(status=400,provider_message=exc.response.json().get("message"),text=text)
                raise
        return self.vector_cache[text]

    def prefetch(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.vector_cache))
        for i in range(0,len(missing),32):
            group = missing[i:i+32]
            response = requests.post(self.embedding_client.base_url+"/embeddings",
                headers={"Authorization":"Bearer "+self.embedding_client.api_key},
                json={"model":self.embedding_client.model,"input":group},timeout=45)
            response.raise_for_status()
            rows = sorted(response.json()["data"],key=lambda r:r["index"])
            assert len(rows)==len(group)
            for text, row in zip(group,rows):
                self.vector_cache[text]=row["embedding"]

    def maintain(self, end, compact, now):
        previous = self.progress
        segment = self.turns[previous:end]
        conv = "\n".join(f"user: {t['user']}\nagent: {t['assistant']}" for t in segment)
        path = self.logdir / f"{end:05}-{previous:05}-{'c' if compact else 's'}.json"
        from src.domain.agent.maintenance import MaintenanceCandidate, MaintenanceMemoryType
        if path.exists():
            record = json.loads(path.read_text(encoding="utf8"))
        else:
            candidates = self.loop.run_until_complete(self.memory.extract_maintenance_candidates(history=self.summary,current_dialogue=conv)) if conv else ()
            summary = self.summary
            if compact:
                text = "\n".join(f"[{t['time'][:10]}]user: {t['user']}\n[{t['time'][:10]}]agent: {t['assistant']}" for t in self.turns[self.compacted:end])
                summary = self.loop.run_until_complete(self.summarizer.generate_response(forget_conversation_days=self.comp["forget_conversation_days"],current_date=now[:10],current_summary=self.summary,recent_conversation=text))
            record = dict(start=previous+1,end=end,candidates=[dict(kind=c.memory_type.value,content=c.content) for c in candidates],summary=summary)
            save(path,record)
        mid = f"{self.persona}:{end}:{previous}"
        candidates = tuple(MaintenanceCandidate(MaintenanceMemoryType(x["kind"]),x["content"]) for x in record["candidates"])
        self.prefetch([c.content for c in candidates])
        factory = partial(MemoryRecord,created_at=datetime.fromisoformat(now).replace(tzinfo=None))
        with patch("src.agent.skills.adapters.memory.writer.DomainMemoryRecord",factory):
            self.loop.run_until_complete(self.memory.write_maintenance_candidates(user_id=self.persona,maintenance_id=mid,candidates=candidates))
        self.sources[mid] = [previous+1,end]
        if compact:
            self.compacted = end
            self.summary = record["summary"]
        self.progress = max(previous,end)

    def ingest(self,t):
        if not self.tail:
            n = len(self.turns)
            if n and self.sessions[n] != self.sessions[n-1] and n > self.progress:
                self.maintain(n,False,self.turns[-1]["time"])
        self.turns.append(t)
        if self.tail:
            return
        explicit = self.intent.detect(t["user"])
        if explicit:
            fact = MemoryFact("explicit_memory",str(t["turn"]),datetime.fromisoformat(t["time"]),explicit,MemoryScope.USER,MemoryBasis.USER_REQUEST)
            self.failed_vector = None
            try:
                result = self.loop.run_until_complete(self.writer.commit_fact(self.inv,fact=fact))
            except requests.HTTPError:
                if not self.failed_vector or self.failed_vector["text"] != explicit:
                    raise
                # 固定历史的下一轮仍可回放，保留生产代码已经提交的正本以及缺失的向量。
                save(OUT/"write-errors"/self.persona/f"{t['turn']}.json",dict(turn=t["turn"],**self.failed_vector))
            else:
                save(self.logdir / f"explicit-{t['turn']}.json",dict(turn=t["turn"],content=explicit,ids=result.memory_ids))
        n = len(self.turns)
        if (n-self.compacted)*2 > self.comp["raw_conversation_context_limit"]:
            self.maintain(n-self.comp["not_zip_conversation_count"]//2,True,t["time"])

    def mark(self):
        return len(self.turns)

    def begin_tail(self):
        self.tail = True

    def rewind(self,mark):
        del self.turns[mark:]
        self.tail = False

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        assert cutoff_turn == len(self.turns)
        recent = self.turns[-6:]
        history = "\n".join(systems.fmt_base(t,now) for t in recent)
        decision = self.loop.run_until_complete(self.topic.extract(question,conversation_history=history))
        clues = decision.memory_queries
        self.failed_vector = None
        try:
            hits = self.loop.run_until_complete(self.reader.search(self.inv,query=MemoryQuery(clues))).hits if clues else ()
        except requests.HTTPError:
            if not self.failed_vector:
                raise
            return systems.Retrieval("", [], dict(clues=clues,hits=[],written_through=self.progress,
                                                  retrieval_error=self.failed_vector))
        blocks = [systems.SYS_BASE,"【过去的聊天片段】"]+[h.rendered_text for h in hits]+["【最近的对话】",history]
        details = [dict(content=h.rendered_text,id=h.memory_record_id,score=h.score,query=h.query,
                        batch=self.sources.get((h.record.metadata or {}).get("maintenance_id")) if h.record else None) for h in hits]
        return systems.Retrieval("\n\n".join(blocks),[t["turn"] for t in recent],dict(clues=clues,hits=details,written_through=self.progress))
