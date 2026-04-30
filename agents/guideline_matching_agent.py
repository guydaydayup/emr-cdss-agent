# ============================================================
# 指南匹配 Agent (RAG)
# ============================================================
"""
基于 RAG（检索增强生成）检索最新的临床指南和专家共识。
使用 ChromaDB 向量数据库存储和检索临床指南文档。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from loguru import logger

from agents.base import BaseAgent
from core.config import get_settings
from models.schemas import (
    AgentState,
    ClinicalGuideline,
)


class GuidelineMatchingAgent(BaseAgent):
    """
    指南匹配 Agent。

    功能:
    1. 基于患者诊断和症状，检索相关的临床指南
    2. 使用向量数据库进行语义相似度检索
    3. 返回与当前病例最相关的指南和推荐意见
    """

    def __init__(self):
        super().__init__()
        self.settings = get_settings()
        self._chroma_client = None
        self._collection = None
        self._embedding_model = None
        self._llm_client = None

    @property
    def name(self) -> str:
        return "guideline_matching_agent"

    @property
    def description(self) -> str:
        return "检索最新的临床指南和专家共识"

    def _init_embedding_model(self):
        """初始化 Embedding 模型"""
        if self._embedding_model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            emb_cfg = self.settings.embedding
            logger.info(f"正在加载 Embedding 模型: {emb_cfg.model_name}...")
            self._embedding_model = SentenceTransformer(
                emb_cfg.model_name,
                device=emb_cfg.device,
            )
            logger.info("Embedding 模型加载完成")
        except ImportError:
            logger.warning("sentence-transformers 未安装，将使用 LLM Embedding 替代")
            self._embedding_model = None

    def _init_chroma(self):
        """初始化 ChromaDB"""
        if self._chroma_client is not None:
            return

        try:
            import chromadb

            vdb_cfg = self.settings.vector_db
            persist_dir = vdb_cfg.persist_dir
            os.makedirs(persist_dir, exist_ok=True)

            self._chroma_client = chromadb.PersistentClient(path=persist_dir)
            self._collection = self._chroma_client.get_or_create_collection(
                name=vdb_cfg.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info(f"ChromaDB 初始化完成，集合: {vdb_cfg.collection_name}")
        except ImportError:
            logger.warning("chromadb 未安装，指南匹配功能不可用")
            self._chroma_client = None

    def _init_llm_client(self):
        """初始化 LLM 客户端"""
        if self._llm_client is not None:
            return

        try:
            from langchain_openai import ChatOpenAI

            llm_cfg = self.settings.llm
            self._llm_client = ChatOpenAI(
                base_url=llm_cfg.api_base,
                api_key=llm_cfg.api_key,
                model=llm_cfg.model_name,
                temperature=llm_cfg.temperature,
                max_tokens=llm_cfg.max_tokens,
            )
        except ImportError:
            self._llm_client = None

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """获取文本的 Embedding 向量"""
        if self._embedding_model is not None:
            return self._embedding_model.encode(texts).tolist()

        # 回退到 LLM Embedding
        raise RuntimeError("Embedding 模型不可用")

    def index_guidelines(self, guidelines_dir: str | Path):
        """
        将指南文档索引到向量数据库。

        Args:
            guidelines_dir: 指南文档目录（支持 .json 和 .txt 文件）
        """
        self._init_embedding_model()
        self._init_chroma()

        if self._collection is None:
            logger.error("ChromaDB 不可用，无法索引指南")
            return

        guidelines_path = Path(guidelines_dir)
        if not guidelines_path.exists():
            logger.warning(f"指南目录不存在: {guidelines_dir}")
            return

        documents = []
        metadatas = []
        ids = []

        for file_path in guidelines_path.glob("**/*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                if isinstance(data, list):
                    for i, item in enumerate(data):
                        doc_text = self._guideline_to_text(item)
                        documents.append(doc_text)
                        metadatas.append({
                            "title": item.get("title", ""),
                            "source": item.get("source", ""),
                            "year": item.get("publish_year", ""),
                            "type": "guideline",
                        })
                        ids.append(f"{file_path.stem}_{i}")
                elif isinstance(data, dict):
                    doc_text = self._guideline_to_text(data)
                    documents.append(doc_text)
                    metadatas.append({
                        "title": data.get("title", ""),
                        "source": data.get("source", ""),
                        "year": data.get("publish_year", ""),
                        "type": "guideline",
                    })
                    ids.append(file_path.stem)

            except Exception as e:
                logger.error(f"加载指南文件失败 {file_path}: {e}")

        # 处理 .txt 文件
        for file_path in guidelines_path.glob("**/*.txt"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

                documents.append(content)
                metadatas.append({
                    "title": file_path.stem,
                    "source": "本地文档",
                    "type": "guideline",
                })
                ids.append(file_path.stem)

            except Exception as e:
                logger.error(f"加载指南文件失败 {file_path}: {e}")

        if not documents:
            logger.warning("没有找到可索引的指南文档")
            return

        # 批量索引
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i : i + batch_size]
            batch_meta = metadatas[i : i + batch_size]
            batch_ids = ids[i : i + batch_size]

            embeddings = self._get_embeddings(batch_docs)

            self._collection.upsert(
                documents=batch_docs,
                metadatas=batch_meta,
                ids=batch_ids,
                embeddings=embeddings,
            )

        logger.info(f"指南索引完成，共索引 {len(documents)} 条文档")

    def _guideline_to_text(self, guideline: dict) -> str:
        """将指南字典转换为可检索的文本"""
        parts = []
        if guideline.get("title"):
            parts.append(f"标题: {guideline['title']}")
        if guideline.get("source"):
            parts.append(f"来源: {guideline['source']}")
        if guideline.get("publish_year"):
            parts.append(f"年份: {guideline['publish_year']}")
        if guideline.get("summary"):
            parts.append(f"摘要: {guideline['summary']}")
        if guideline.get("key_recommendations"):
            recs = "\n".join(f"- {r}" for r in guideline["key_recommendations"])
            parts.append(f"核心推荐:\n{recs}")
        if guideline.get("content"):
            parts.append(f"内容: {guideline['content']}")
        return "\n\n".join(parts)

    def _search_guidelines(self, query: str, top_k: int = 5) -> list[dict]:
        """
        检索相关临床指南。

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            相关指南列表
        """
        self._init_embedding_model()
        self._init_chroma()

        if self._collection is None:
            logger.warning("ChromaDB 不可用，返回空结果")
            return []

        query_embedding = self._get_embeddings([query])[0]

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        guidelines = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 1.0

                guidelines.append({
                    "title": metadata.get("title", "未知"),
                    "source": metadata.get("source", ""),
                    "publish_year": metadata.get("year", ""),
                    "content": doc,
                    "relevance_score": round(1.0 - distance, 4),
                })

        return guidelines

    def _build_search_query(self, state: AgentState) -> str:
        """构建指南检索查询"""
        parts = []

        if state.structured_emr:
            emr = state.structured_emr
            # 主诉
            parts.append(f"主诉: {emr.chief_complaint.symptom}")
            # 现病史关键信息
            if emr.present_illness.onset:
                parts.append(f"起病: {emr.present_illness.onset}")
            if emr.present_illness.associated_symptoms:
                parts.append(f"伴随症状: {', '.join(emr.present_illness.associated_symptoms)}")
            # 初步诊断
            if emr.diagnoses:
                diag_names = [d.disease_name for d in emr.diagnoses]
                parts.append(f"诊断: {', '.join(diag_names)}")
            # 检查结论
            for exam in emr.exam_results:
                if exam.conclusion:
                    parts.append(f"检查: {exam.exam_name} - {exam.conclusion}")

        return "；".join(parts)

    async def _llm_summarize_guidelines(
        self, query: str, raw_guidelines: list[dict]
    ) -> list[ClinicalGuideline]:
        """使用 LLM 对检索到的指南进行摘要和相关性评估"""
        self._init_llm_client()

        if self._llm_client is None:
            # 无 LLM 时直接返回原始结果
            return [
                ClinicalGuideline(
                    title=g["title"],
                    source=g.get("source", ""),
                    publish_year=g.get("publish_year"),
                    summary=g.get("content", "")[:500],
                    relevance_score=g.get("relevance_score", 0.0),
                )
                for g in raw_guidelines
            ]

        from langchain_core.messages import HumanMessage, SystemMessage

        guidelines_text = "\n\n---\n\n".join(
            f"【{g['title']}】({g.get('source', '')}, {g.get('publish_year', '')})\n"
            f"相关度: {g.get('relevance_score', 0)}\n"
            f"内容: {g.get('content', '')[:1000]}"
            for g in raw_guidelines
        )

        system_prompt = """你是一位医学指南分析专家。请根据患者的病情信息，对检索到的临床指南进行摘要和相关性评估。

请严格按照以下 JSON 格式输出：
```json
[
  {
    "title": "指南标题",
    "source": "来源",
    "publish_year": "年份",
    "summary": "与当前病例相关的摘要（200字以内）",
    "key_recommendations": ["推荐意见1", "推荐意见2"],
    "relevance_score": 0.85
  }
]
```

只保留与当前病例高度相关的指南（relevance_score > 0.3）。"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"患者病情: {query}\n\n检索到的指南:\n{guidelines_text}"),
        ]

        response = await self._llm_client.ainvoke(messages)

        try:
            import re
            json_match = re.search(r"```json\s*\n(.*?)\n\s*```", response.content, re.DOTALL)
            if json_match:
                guidelines_data = json.loads(json_match.group(1))
            else:
                guidelines_data = json.loads(response.content.strip())

            return [
                ClinicalGuideline(
                    title=g.get("title", ""),
                    source=g.get("source", ""),
                    publish_year=g.get("publish_year"),
                    summary=g.get("summary", ""),
                    key_recommendations=g.get("key_recommendations", []),
                    relevance_score=g.get("relevance_score", 0.0),
                )
                for g in guidelines_data
            ]
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"指南摘要解析失败: {e}")
            return []

    def run(self, state: AgentState) -> AgentState:
        """同步执行（占位）"""
        raise NotImplementedError("指南匹配 Agent 需要异步执行，请使用 run_async 方法")

    async def run_async(self, state: AgentState) -> AgentState:
        """
        异步执行指南匹配。

        Args:
            state: 当前 Agent 状态

        Returns:
            更新后的 Agent 状态
        """
        query = self._build_search_query(state)
        if not query:
            logger.warning("无法构建检索查询")
            return state

        logger.info(f"正在检索临床指南，查询: {query[:100]}...")

        try:
            # 向量检索
            raw_guidelines = self._search_guidelines(query, top_k=5)

            if not raw_guidelines:
                logger.info("未检索到相关临床指南")
                state.matched_guidelines = []
                return state

            logger.info(f"检索到 {len(raw_guidelines)} 条相关指南")

            # LLM 摘要和评估
            guidelines = await self._llm_summarize_guidelines(query, raw_guidelines)
            state.matched_guidelines = guidelines

            if state.structured_emr:
                state.structured_emr.matched_guidelines = guidelines

            logger.info(f"指南匹配完成，保留 {len(guidelines)} 条高相关指南")

        except Exception as e:
            logger.error(f"指南匹配失败: {e}")
            state.error = f"[{self.name}] 指南匹配失败: {e}"

        return state
