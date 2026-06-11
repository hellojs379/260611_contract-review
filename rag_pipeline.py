"""
RAG 파이프라인 (PyTorch-free)
- 시멘틱 청킹 : 법률 문서 조항 구조 기반 규칙 청킹
- Dense 검색   : OpenAI text-embedding-3-small
- Sparse 검색  : BM25 (rank-bm25, 순수 Python)
- 리랭킹       : GPT 기반 관련도 스코어링
"""
from __future__ import annotations

import re
import json
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


EMBED_MODEL = "text-embedding-3-small"
EMBED_DIMS  = 512   # 저장 효율 위해 축소 차원 사용


# ── 데이터 클래스 ──────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    text:         str
    doc_name:     str
    doc_filename: str
    chunk_index:  int
    embedding:    Optional[List[float]] = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = {
            "text":         self.text,
            "doc_name":     self.doc_name,
            "doc_filename": self.doc_filename,
            "chunk_index":  self.chunk_index,
        }
        if self.embedding is not None:
            d["embedding"] = self.embedding
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(
            text=d["text"],
            doc_name=d["doc_name"],
            doc_filename=d["doc_filename"],
            chunk_index=d["chunk_index"],
            embedding=d.get("embedding"),
        )


@dataclass
class RetrievedChunk:
    chunk:        Chunk
    hybrid_score: float
    dense_score:  float = 0.0
    sparse_score: float = 0.0
    rerank_score: Optional[float] = None


# ── 법률 문서 특화 규칙 청킹 ──────────────────────────────────────────────────

# 한국어/영어 계약서 조항 마커 패턴
_ARTICLE_RE = re.compile(
    r"(?:(?<=\n)|(?<=\r\n)|^)"           # 줄 시작
    r"(?="                                # lookahead
    r"제\s*\d+\s*조"                      # 제N조
    r"|Article\s+\d+"                     # Article N
    r"|Section\s+\d+"                     # Section N
    r"|\d+\.\s+[A-Z가-힣]"               # N. 대문자/한글 시작
    r")",
    re.IGNORECASE | re.MULTILINE,
)


def semantic_chunk(
    text:         str,
    doc_name:     str,
    doc_filename: str,
    min_chars:    int = 100,
    max_chars:    int = 1500,
) -> List[Chunk]:
    """
    법률 문서 조항 구조(제N조, Article N, Section N 등)를
    청크 경계로 사용하는 규칙 기반 시멘틱 청킹.
    조항 마커가 없으면 단락 경계로 폴백.
    """
    # 1차: 조항 마커 기준 분할
    parts = _ARTICLE_RE.split(text)
    if len(parts) <= 2:
        # 조항 마커가 없으면 빈 줄(단락) 기준 분할
        parts = re.split(r"\n{2,}", text)

    # 크기 제한 적용: 너무 짧으면 앞 버퍼에 병합
    buffer = ""
    raw: List[str] = []

    for part in parts:
        part = part.strip()
        if not part:
            continue
        if buffer and len(buffer) + len(part) + 2 > max_chars:
            if len(buffer) >= min_chars:
                raw.append(buffer)
            buffer = part
        else:
            buffer = (buffer + "\n\n" + part).strip() if buffer else part

    if buffer and len(buffer) >= min_chars:
        raw.append(buffer)

    # 너무 긴 청크 강제 분할
    final: List[str] = []
    for r in raw:
        if len(r) > max_chars:
            for s in range(0, len(r), max_chars):
                p = r[s:s + max_chars].strip()
                if p and len(p) >= min_chars:
                    final.append(p)
        else:
            final.append(r)

    if not final:
        return [Chunk(text.strip(), doc_name, doc_filename, 0)]

    return [Chunk(t, doc_name, doc_filename, i) for i, t in enumerate(final)]


# ── 임베딩 ────────────────────────────────────────────────────────────────────

def embed_chunks(chunks: List[Chunk], client) -> None:
    """
    임베딩이 없는 청크만 OpenAI API로 배치 임베딩 (인플레이스 업데이트).
    이미 embedding이 있는 청크는 건너뜀.
    """
    to_embed = [i for i, c in enumerate(chunks) if c.embedding is None]
    if not to_embed:
        return

    texts = [chunks[i].text for i in to_embed]
    embeddings: List[List[float]] = []

    BATCH = 100
    for start in range(0, len(texts), BATCH):
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts[start:start + BATCH],
            dimensions=EMBED_DIMS,
        )
        embeddings.extend([e.embedding for e in resp.data])

    for idx, emb in zip(to_embed, embeddings):
        chunks[idx].embedding = emb


# ── 하이브리드 검색 ────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Dense (OpenAI 임베딩 코사인 유사도) +
    Sparse (BM25 + 한국어 음절 바이그램) 하이브리드 검색기.
    """

    def __init__(self, chunks: List[Chunk], client, alpha: float = 0.6):
        """
        alpha: Dense 가중치 (1-alpha = BM25 가중치).
        청크에 embedding이 없으면 자동으로 API 호출하여 채움.
        """
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.client = client
        self.alpha  = alpha

        # 임베딩 보완 (인플레이스)
        embed_chunks(chunks, client)

        embs = np.array([c.embedding for c in chunks], dtype=float)
        norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
        self.dense_embs_norm = embs / norms

        self.bm25 = BM25Okapi([self._tok(c.text) for c in chunks])

    @staticmethod
    def _tok(text: str) -> List[str]:
        tokens  = re.findall(r"\w+", text.lower())
        bigrams = []
        for t in tokens:
            if any("가" <= ch <= "힣" for ch in t):
                bigrams.extend(t[i:i + 2] for i in range(len(t) - 1))
        return tokens + bigrams

    def search(self, query: str, top_k: int = 15) -> List[RetrievedChunk]:
        resp  = self.client.embeddings.create(
            model=EMBED_MODEL, input=[query], dimensions=EMBED_DIMS
        )
        q_emb = np.array(resp.data[0].embedding, dtype=float)
        q_emb /= np.linalg.norm(q_emb) + 1e-9

        dense  = np.dot(self.dense_embs_norm, q_emb)
        sparse = np.array(self.bm25.get_scores(self._tok(query)))

        def norm(a: np.ndarray) -> np.ndarray:
            lo, hi = a.min(), a.max()
            return (a - lo) / (hi - lo + 1e-9)

        combined = self.alpha * norm(dense) + (1 - self.alpha) * norm(sparse)
        top_idx  = np.argsort(combined)[::-1][:top_k]

        return [
            RetrievedChunk(
                chunk=self.chunks[i],
                hybrid_score=float(combined[i]),
                dense_score=float(dense[i]),
                sparse_score=float(sparse[i]),
            )
            for i in top_idx
        ]


# ── GPT 리랭킹 ────────────────────────────────────────────────────────────────

def rerank(
    query:      str,
    candidates: List[RetrievedChunk],
    client,
    top_k:      int = 5,
    model:      str = "gpt-4.1-mini",
) -> List[RetrievedChunk]:
    """
    GPT 기반 LLM 리랭킹.
    각 후보 청크의 질문 관련도를 0-10점으로 평가 후 상위 top_k 반환.
    GPT 호출 실패 시 hybrid_score 기준으로 폴백.
    """
    if not candidates:
        return []

    items_text = "\n\n".join(
        f"[{i + 1}] 출처: {rc.chunk.doc_name} / 청크 {rc.chunk.chunk_index + 1}\n"
        f"{rc.chunk.text[:500]}"
        for i, rc in enumerate(candidates)
    )

    prompt = (
        "계약서 검색 결과 리랭킹 시스템입니다. "
        "아래 질문에 대한 각 조항의 관련도를 0-10으로 평가하세요.\n\n"
        f"질문: {query}\n\n"
        f"조항 목록:\n{items_text}\n\n"
        f'각 조항의 관련도를 순서대로 JSON 배열로 반환하세요. 예: {{"scores": [8, 2, 7]}}'
    )

    try:
        resp   = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0,
            response_format={"type": "json_object"},
        )
        scores = json.loads(resp.choices[0].message.content).get("scores", [])
    except Exception:
        # 폴백: hybrid_score 사용
        scores = []

    for i, rc in enumerate(candidates):
        rc.rerank_score = float(scores[i]) if i < len(scores) else rc.hybrid_score * 10

    return sorted(candidates, key=lambda x: x.rerank_score, reverse=True)[:top_k]


# ── 풀 파이프라인 ─────────────────────────────────────────────────────────────

def retrieve(
    query:        str,
    chunk_pools:  List[List[Chunk]],
    client,
    top_k_hybrid: int   = 15,
    top_k_rerank: int   = 5,
    alpha:        float = 0.6,
    rerank_model: str   = "gpt-4.1-mini",
) -> List[RetrievedChunk]:
    """
    여러 청크 풀 통합 → 하이브리드 검색 → GPT 리랭킹.

    chunk_pools: 문서별 Chunk 리스트의 리스트.
    client:      OpenAI 클라이언트 인스턴스.
    """
    all_chunks = [c for pool in chunk_pools for c in pool]
    if not all_chunks:
        return []

    retriever  = HybridRetriever(all_chunks, client, alpha=alpha)
    candidates = retriever.search(query, top_k=top_k_hybrid)
    return rerank(query, candidates, client, top_k=top_k_rerank, model=rerank_model)
