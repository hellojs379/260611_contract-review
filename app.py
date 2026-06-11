import re
import copy
import html as _html
import traceback
import sys
import os

# Windows 환경에서 한국어 처리를 위해 UTF-8 강제 설정 (분석 시작 전에 반드시 실행)
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"]       = "1"
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import logging
# OpenAI SDK / httpx 내부 로그가 ASCII 스트림에 한국어를 쓰지 못하는 문제 방지
logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)

# ─── httpx 헤더 ASCII 인코딩 패치 ────────────────────────────────────────────
# Windows 한국어 환경에서 OpenAI SDK가 플랫폼 정보를 HTTP 헤더에 담을 때
# httpx가 ASCII 인코딩을 시도해 UnicodeEncodeError가 발생하는 문제를 방지.
# 비-ASCII 문자(한글 등)를 '?'로 대체하여 헤더 전송을 정상화.
try:
    import httpx._models as _httpx_m
    _orig_normalize = _httpx_m._normalize_header_value

    def _safe_normalize_header(v, encoding=None):
        if isinstance(v, str):
            try:
                return v.encode(encoding or "ascii")
            except (UnicodeEncodeError, UnicodeDecodeError):
                return v.encode("ascii", errors="replace")
        return _orig_normalize(v, encoding)

    _httpx_m._normalize_header_value = _safe_normalize_header
except Exception:
    pass

import streamlit as st
from openai import OpenAI, RateLimitError, AuthenticationError, APIError
import json
import smtplib
import pdfplumber
import io
from docx import Document
from docx.shared import Pt, RGBColor
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
import rag_pipeline as rag

load_dotenv()

# ─── 상수 ─────────────────────────────────────────────────────────────────────
BASELINE_JSON = Path(__file__).parent / "baseline_docs.json"
HISTORY_JSON  = Path(__file__).parent / "review_history.json"
MODEL         = "gpt-4.1"


# ─── 유틸 ─────────────────────────────────────────────────────────────────────

def get_client() -> OpenAI:
    api_key = (st.session_state.get("api_key") or "").strip()
    if not api_key:
        st.error("OpenAI API 키를 사이드바에 입력해 주세요.")
        st.stop()
    return OpenAI(api_key=api_key)


def extract_text(file_bytes: bytes, filename: str) -> str:
    """PDF 또는 DOCX에서 텍스트 추출"""
    if filename.lower().endswith(".pdf"):
        text_parts = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        return "\n\n".join(text_parts)
    elif filename.lower().endswith((".docx", ".doc")):
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    else:
        return file_bytes.decode("utf-8", errors="ignore")


def load_json(path: Path) -> list:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_json(path: Path, data: list):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_baseline_docs() -> list:
    return load_json(BASELINE_JSON)


def save_baseline_docs(docs: list):
    save_json(BASELINE_JSON, docs)


def load_history() -> list:
    return load_json(HISTORY_JSON)


def save_history(history: list):
    save_json(HISTORY_JSON, history)


def detect_contract_language(text: str) -> str:
    """계약서 주요 언어 감지 (한국어 / 영어)"""
    sample = text[:3000]
    korean = sum(1 for c in sample if "가" <= c <= "힣")
    alpha  = sum(1 for c in sample if c.isalpha())
    if alpha > 0 and korean / alpha > 0.25:
        return "한국어"
    return "영어(English)"


# ─── RAG 헬퍼 ─────────────────────────────────────────────────────────────────

def get_doc_chunks(doc: dict) -> list[rag.Chunk]:
    """저장된 청크 반환, 없으면 즉석 규칙 청킹 (임베딩 없이)."""
    if doc.get("chunks"):
        return [rag.Chunk.from_dict(c) for c in doc["chunks"]]
    chunks = rag.semantic_chunk(doc["text"], doc["name"], doc["filename"])
    doc["chunks"] = [c.to_dict() for c in chunks]
    return chunks


def ensure_baseline_embeddings(baseline_docs: list, client: OpenAI) -> bool:
    """
    기준 문서 청크에 임베딩이 없는 경우 계산하고 JSON에 저장.
    변경이 있으면 True 반환.
    """
    updated = False
    for doc in baseline_docs:
        chunks = get_doc_chunks(doc)
        missing = [c for c in chunks if c.embedding is None]
        if missing:
            rag.embed_chunks(missing, client)
            doc["chunks"] = [c.to_dict() for c in chunks]
            updated = True
    if updated:
        save_baseline_docs(baseline_docs)
    return updated


def _render_retrieved_chunks(retrieved: list[rag.RetrievedChunk], key_prefix: str):
    """검색·리랭킹된 청크를 컴팩트 형식으로 표시"""
    for i, rc in enumerate(retrieved, 1):
        rerank_val  = f"{rc.rerank_score:.1f}" if rc.rerank_score is not None else "-"
        hybrid_val  = f"{rc.hybrid_score:.3f}"
        header_html = (
            f"<div style='display:flex;align-items:center;gap:10px;margin:2px 0'>"
            f"<span style='font-weight:600;font-size:0.88em'>[{i}] {rc.chunk.doc_name}</span>"
            f"<code style='font-size:0.78em'>{rc.chunk.doc_filename} — 청크 {rc.chunk.chunk_index + 1}</code>"
            f"<span style='font-size:0.78em;color:#888'>리랭크 <b>{rerank_val}</b> · 하이브리드 <b>{hybrid_val}</b></span>"
            f"</div>"
        )
        st.markdown(header_html, unsafe_allow_html=True)
        with st.expander("조항 전문 보기", key=f"{key_prefix}_exp_{i}"):
            st.markdown(
                f"<div style='background:#f8f8f8;color:#111111;padding:8px 10px;"
                f"border-left:3px solid #c0392b;font-size:0.82em;"
                f"white-space:pre-wrap;line-height:1.4'>"
                f"{_html.escape(rc.chunk.text)}</div>",
                unsafe_allow_html=True,
            )


# ─── 프롬프트 ─────────────────────────────────────────────────────────────────

_ISSUES_SCHEMA = """\
[
  {{
    "type": "MISSING | UNFAVORABLE",
    "article": "조항 번호 — 계약서 원문에 표기된 형식 그대로 (예: 제3조, 제3조 제2항, Article 3.2)",
    "current_content": "현재 계약서의 해당 조항 원문 전체 (MISSING인 경우 빈 문자열)",
    "issue_description": "한솔제지에 불리한 이유 설명",
    "recommended_amendment": "한솔제지에 유리한 수정 권고안 — 반드시 __DETECTED_LANG__로 조문 형태 작성",
    "phrase_changes": [
      {{
        "delete": "current_content에서 삭제할 정확한 문구 (원문 그대로)",
        "insert": "delete 자리에 삽입할 새로운 문구"
      }}
    ],
    "risk_level": "HIGH | MEDIUM | LOW",
    "basis": "기준 문서 참조 또는 법적 근거"
  }}
]"""

_PHRASE_RULES = """\
[phrase_changes 작성 규칙]
• UNFAVORABLE 타입: phrase_changes에 삭제/삽입 문구 쌍을 1개 이상 반드시 작성하세요.
  - "delete"는 current_content 원문에서 그대로 복사한 문구여야 합니다 (검색에 사용됨).
  - "insert"는 delete 자리에 들어갈 새 문구입니다.
  - 예: 원문 "간접 손해를 포함한 손해를 배상" → delete "간접 손해를 포함한", insert "통상적인"
• MISSING 타입: phrase_changes는 빈 배열 []로 작성하세요."""

# ── 1단계: 기준 문서 비교 분석 ──────────────────────────────────────────────
ANALYSIS_PROMPT_STAGE1 = """당신은 한솔제지 법무팀 소속 5년차 사내변호사의 어시스턴트입니다.
모든 검토는 반드시 '한솔제지'에게 유리한 방향으로 이루어져야 합니다.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[언어 규칙 — 절대 준수]
이 계약서는 {detected_language}로 작성되었습니다.
• recommended_amendment는 반드시 {detected_language}로만 작성하세요.
• email_subject 및 email_body는 수신자가 한국인이므로 반드시 한국어로 작성하세요.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[기준 문서 목록]
{baseline_section}

[검토 대상 계약서: {new_filename}]
{new_text}

▶ 1단계 분석 범위: 기준 문서와의 비교
다음 두 가지 유형만 분석하세요:
1. 기준 문서에는 존재하지만 새 계약서에 누락된 조항 (한솔제지 보호 조항이 빠진 경우) → type: MISSING
2. 기준 문서 대비 새 계약서에서 한솔제지에 불리하게 변경된 조항 → type: UNFAVORABLE
   (책임 범위 확대, 권리 축소, 의무 강화 등 기준 문서와 실질적으로 다른 경우만)

반드시 아래 JSON 형식으로만 응답하세요.

{{
  "summary": "기준 문서 비교 검토 요약 (3-5문장, 한솔제지 관점)",
  "risk_level": "HIGH | MEDIUM | LOW",
  "issues": {issues_schema},
  "email_subject": "수정 요청 이메일 제목 (한국어)",
  "email_body": "수신자(한국인)에게 보낼 수정 요청 이메일 본문 (HTML, 한국어, 발신: 한솔제지 법무팀)"
}}

{phrase_rules}"""

# ── 2단계: 계약서 자체 심층 분석 ────────────────────────────────────────────
ANALYSIS_PROMPT_STAGE2 = """당신은 한솔제지 법무팀 소속 5년차 사내변호사의 어시스턴트입니다.
모든 검토는 반드시 '한솔제지'에게 유리한 방향으로 이루어져야 합니다.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[언어 규칙 — 절대 준수]
이 계약서는 {detected_language}로 작성되었습니다.
• recommended_amendment는 반드시 {detected_language}로만 작성하세요.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[1단계에서 이미 발견된 문제 조항 — 아래 조항은 2단계에서 중복 제시 금지]
{stage1_issues_summary}

[검토 대상 계약서: {new_filename}]
{new_text}

▶ 2단계 분석 범위: 계약서 자체의 한솔제지 불리 조항 심층 검토
기준 문서와 무관하게, 아래 항목들을 중심으로 한솔제지에 불리한 조항을 빠짐없이 발굴하세요.
단, 위 [1단계에서 이미 발견된 문제 조항]과 동일하거나 실질적으로 같은 문제는 반드시 제외하세요.

① 손해배상 — 간접손해·특별손해·결과적 손해 포함 여부, 배상 한도 부재 또는 과도한 상한
② 위약금·지체상금 — 한솔제지 부담 위약금의 과도한 수준, 지체상금율 과다
③ 면책 조항 — 상대방에게만 유리한 면책 범위, 한솔제지 면책이 과도하게 제한된 경우
④ 계약 해지·해제 — 상대방의 일방적 해지권, 한솔제지의 해지 사유 제한
⑤ 관할·준거법 — 한솔제지에 불리한 관할법원(원거리·상대방 소재지), 불리한 준거법
⑥ 지식재산권 귀속 — 한솔제지가 개발·기여한 성과물의 권리 귀속이 상대방에게 유리한 경우
⑦ 비밀유지 의무 — 한솔제지에만 과도하게 부과된 비밀유지, 기간 무제한 등
⑧ 대금·정산 조건 — 일방적 대금 감액권, 불합리한 정산 기준
⑨ 검수·하자담보 — 과도하게 긴 하자담보 기간, 주관적 검수 기준
⑩ 기타 일방적 조항 — 상대방에게만 유리한 계약 변경권, 우선협상권, 독점 조항 등

반드시 아래 JSON 형식으로만 응답하세요.

{{
  "summary": "계약서 자체 심층 분석 요약 (3-5문장, 한솔제지 관점)",
  "risk_level": "HIGH | MEDIUM | LOW",
  "issues": {issues_schema}
}}

{phrase_rules}"""

# ── 3단계: 수정 권고안 간 충돌·오류 검토 ────────────────────────────────────
ANALYSIS_PROMPT_STAGE3 = """당신은 한솔제지 법무팀 소속 5년차 사내변호사의 어시스턴트입니다.

▶ 3단계 분석 범위: 수정 권고안 간 충돌·오류 최종 검토
아래는 1단계(기준 문서 비교)와 2단계(자체 심층 분석)에서 도출된 모든 수정 권고안 목록입니다.
이 권고안들을 계약서에 모두 반영했을 때 발생할 수 있는 문제를 검토하세요:
  - 복수의 권고안 사이에 내용이 서로 충돌하거나 모순되는 경우
  - 한 권고안이 다른 조항(원문 또는 다른 권고안)과 논리적으로 어긋나는 경우
  - 동일 조항을 두 단계가 서로 다르게 수정하는 경우
  - 권고안 적용 시 계약 전체의 정합성이 깨지는 경우

충돌·오류가 없으면 conflicts를 빈 배열로 반환하세요.

[검토 대상 계약서: {new_filename}]
{new_text}

[1단계 수정 권고안 목록]
{amendments_stage1}

[2단계 수정 권고안 목록]
{amendments_stage2}

반드시 아래 JSON 형식으로만 응답하세요.

{{
  "has_conflicts": true | false,
  "conflicts": [
    {{
      "articles": ["충돌하는 조항 번호1", "조항 번호2"],
      "description": "충돌 또는 오류 내용 설명",
      "resolution": "한솔제지에 유리한 방향으로 해결 방안 제시"
    }}
  ],
  "final_review": "전체 수정 권고안에 대한 최종 검토 의견 (3-5문장)"
}}"""

# ── 이메일 생성 (1+2단계 종합) ──────────────────────────────────────────────
ANALYSIS_PROMPT_EMAIL = """당신은 한솔제지 법무팀 소속 5년차 사내변호사의 어시스턴트입니다.

아래 계약서 검토 결과(1단계 기준 문서 비교 + 2단계 심층 분석)를 종합하여
한솔제지 내부 현업부서 담당자에게 보내는 법무 검토 결과 공유 이메일을 작성하세요.

[검토 대상 계약서: {new_filename}]
[1단계 요약]
{summary_stage1}

[2단계 요약]
{summary_stage2}

[전체 수정 권고안 목록]
{all_amendments}

이메일 작성 기준:
• 발신: 한솔제지 법무팀 / 수신: 한솔제지 현업부서 담당자 (사내 내부 이메일)
• 전체를 한국어로 작성하세요.
• 목적: 계약서 법무 검토 결과를 현업에 공유하고, 상대방과의 협상·수정 요청 시 반영할 것을 안내
• 발견된 문제 조항과 법무팀 수정 권고안을 반드시 계약서 조항 번호 순서대로 나열하세요.
• 현업부서가 상대방에게 수정을 요청할 때 참고할 수 있도록 핵심 수정 포인트를 강조하세요.
• 사내 커뮤니케이션에 적합한 톤 — 전문적이되 협력적인 어조로 작성하세요.
• HTML 형식으로 작성하세요.

반드시 아래 JSON 형식으로만 응답하세요.

{{
  "email_subject": "이메일 제목 (한국어, 예: [법무팀 검토] {new_filename} 수정 요청 사항 공유)",
  "email_body": "이메일 본문 (HTML, 한국어)"
}}"""


CHAT_PROMPT = """당신은 한솔제지 법무팀 소속 5년차 사내변호사의 어시스턴트입니다.
검색·리랭킹된 계약서 조항을 참고하여 질문에 답변하세요.
모든 답변은 한솔제지에 유리한 관점을 유지하세요.

[검색·리랭킹된 관련 조항]
{context}

[이전 대화 (최근 4턴)]
{history}

[질문]
{question}

답변 형식:
- 참조한 문서와 조항을 [출처: 문서명 / 청크 N] 형식으로 명시
- 한솔제지 관점의 분석과 권고사항 포함
- 명확하고 구체적으로 답변"""


# ─── GPT 분석 ────────────────────────────────────────────────────────────────

def _call_gpt_analysis(client: OpenAI, prompt: str) -> dict:
    """GPT 호출 + JSON 파싱 공통 헬퍼"""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8000,
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"summary": "JSON 파싱 오류.", "risk_level": "UNKNOWN", "issues": []}


def _risk_max(a: str, b: str) -> str:
    order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1, "UNKNOWN": 0}
    return a if order.get(a, 0) >= order.get(b, 0) else b


def _article_sort_key(article: str) -> tuple:
    """조항 번호를 정렬 가능한 키로 변환 (제3조, Article 3.2, 3. 등 지원)"""
    nums = re.findall(r"\d+", article)
    return tuple(int(n) for n in nums) if nums else (9999,)


def _fmt_amendments(issues: list) -> str:
    """이슈 리스트를 조항 번호 순으로 정렬한 텍스트 요약으로 변환 (3단계·이메일 프롬프트용)"""
    sorted_issues = sorted(issues, key=lambda x: _article_sort_key(x.get("article", "")))
    lines = []
    for i, iss in enumerate(sorted_issues, 1):
        lines.append(
            f"{i}. [{iss.get('article', '')}] {iss.get('issue_description', '')}\n"
            f"   권고안: {iss.get('recommended_amendment', '')}"
        )
    return "\n".join(lines) if lines else "없음"


def analyze_contract(
    client: OpenAI,
    new_text: str,
    new_filename: str,
    baseline_docs: list,
    status_callback=None,
) -> dict:
    """
    2단계 자동 계약 분석:
      1단계 — 기준 문서 비교 (MISSING + 기준 대비 UNFAVORABLE)
      2단계 — 계약서 자체 심층 분석 (손해배상·위약금 등 UNFAVORABLE)
      이메일 — 1+2단계 종합 이메일 생성
    3단계(권고안 선택) · 4단계(충돌 검토)는 사용자가 직접 실행.
    status_callback(stage, msg): UI 진행 상태 표시용 (선택)
    """
    detected_language = detect_contract_language(new_text)
    # __DETECTED_LANG__ 플레이스홀더 방식: {{detected_language}} 의 부분 치환으로
    # {한국어} 가 생성되어 .format() 이 KeyError 를 내는 문제를 방지
    issues_schema_filled = _ISSUES_SCHEMA.replace("__DETECTED_LANG__", detected_language)
    phrase_rules_filled  = _PHRASE_RULES

    # 계약서 원문·기준 문서 텍스트의 중괄호를 이스케이프 — .format() 오작동 방지
    def _esc(s: str) -> str:
        return s.replace("{", "{{").replace("}", "}}")

    baseline_section_parts = []
    for doc in baseline_docs:
        baseline_section_parts.append(
            f"=== {doc['name']} ({doc['filename']}) ===\n{_esc(doc['text'][:8000])}"
        )
    baseline_section = (
        "\n\n".join(baseline_section_parts) if baseline_section_parts else "기준 문서 없음"
    )
    new_text_safe     = _esc(new_text[:12000])
    new_filename_safe = _esc(new_filename)

    # ── 1단계: 기준 문서 비교 ──────────────────────────────────────────────
    if status_callback:
        status_callback(1, "1단계: 기준 문서와 비교하여 누락·변경 조항 분석 중...")

    prompt1 = ANALYSIS_PROMPT_STAGE1.format(
        detected_language=detected_language,
        baseline_section=baseline_section,
        new_filename=new_filename_safe,
        new_text=new_text_safe,
        issues_schema=issues_schema_filled,
        phrase_rules=phrase_rules_filled,
    )
    r1 = _call_gpt_analysis(client, prompt1)

    # ── 2단계: 자체 심층 분석 (1단계 발견 조항 중복 제외) ────────────────────
    if status_callback:
        status_callback(2, "2단계: 손해배상·위약금·면책 등 불리한 조항 심층 분석 중...")

    issues1_preview = r1.get("issues") or []
    if issues1_preview:
        s1_lines = []
        for i, iss in enumerate(issues1_preview, 1):
            s1_lines.append(
                f"{i}. [{iss.get('article', '')}] {iss.get('issue_description', '')}"
            )
        stage1_issues_summary = "\n".join(s1_lines)
    else:
        stage1_issues_summary = "없음"

    prompt2 = ANALYSIS_PROMPT_STAGE2.format(
        detected_language=detected_language,
        stage1_issues_summary=_esc(stage1_issues_summary),
        new_filename=new_filename_safe,
        new_text=new_text_safe,
        issues_schema=issues_schema_filled,
        phrase_rules=phrase_rules_filled,
    )
    r2 = _call_gpt_analysis(client, prompt2)

    issues1 = r1.get("issues") or []
    issues2 = r2.get("issues") or []
    for iss in issues2:
        iss.setdefault("stage", 2)

    # ── 결과 병합 ──────────────────────────────────────────────────────────
    combined_summary = (
        f"【1단계 — 기준 문서 비교】\n{r1.get('summary', '')}\n\n"
        f"【2단계 — 심층 분석】\n{r2.get('summary', '')}"
    )
    combined_risk = _risk_max(
        r1.get("risk_level", "LOW"),
        r2.get("risk_level", "LOW"),
    )

    return {
        "summary":    combined_summary,
        "risk_level": combined_risk,
        "issues":     issues1 + issues2,
        "stage1":     r1,
        "stage2":     r2,
    }


def run_stage4(
    client: OpenAI,
    new_text: str,
    new_filename: str,
    selected_issues: list,
) -> dict:
    """
    4단계: 사용자가 선택한 수정 권고안들 간의 충돌·오류 검토
    """
    def _esc(s: str) -> str:
        return s.replace("{", "{{").replace("}", "}}")

    issues1_sel = [i for i in selected_issues if i.get("stage", 1) != 2]
    issues2_sel = [i for i in selected_issues if i.get("stage") == 2]
    prompt = ANALYSIS_PROMPT_STAGE3.format(
        new_filename=_esc(new_filename),
        new_text=_esc(new_text[:6000]),
        amendments_stage1=_esc(_fmt_amendments(issues1_sel)),
        amendments_stage2=_esc(_fmt_amendments(issues2_sel)),
    )
    return _call_gpt_analysis(client, prompt)


def chat_with_contract(
    client: OpenAI,
    question: str,
    new_contract_chunks: list[rag.Chunk],
    selected_docs: list[dict],
    chat_history: list[dict],
) -> tuple[str, list[rag.RetrievedChunk]]:
    """RAG 기반 챗봇 — (answer, retrieved_chunks) 반환"""
    baseline_chunks: list[rag.Chunk] = []
    for doc in selected_docs:
        baseline_chunks.extend(get_doc_chunks(doc))

    chunk_pools = [p for p in [new_contract_chunks, baseline_chunks] if p]
    retrieved   = rag.retrieve(
        query=question,
        chunk_pools=chunk_pools,
        client=client,
        top_k_hybrid=15,
        top_k_rerank=5,
        rerank_model=MODEL,
    )

    ctx_parts = []
    for i, rc in enumerate(retrieved, 1):
        ctx_parts.append(
            f"[{i}] 출처: {rc.chunk.doc_name} / 청크 {rc.chunk.chunk_index + 1}\n"
            f"{rc.chunk.text}"
        )
    context = "\n\n---\n\n".join(ctx_parts) if ctx_parts else "관련 조항을 찾지 못했습니다."

    history_text = ""
    for msg in chat_history[-8:]:
        role = "사용자" if msg["role"] == "user" else "어시스턴트"
        history_text += f"{role}: {msg['content'][:300]}\n"

    prompt = CHAT_PROMPT.format(
        context=context,
        history=history_text or "없음",
        question=question,
    )

    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2000,
        temperature=0.1,
    )
    return resp.choices[0].message.content, retrieved


# ─── 수정 권고안 주석 DOCX 생성 (Word 변경 내용 추적) ────────────────────────

def create_annotated_docx(
    original_text: str,
    issues: list,
    original_filename: str,
    original_file_bytes: bytes = None,
) -> bytes:
    """
    원본 계약서에 Word '변경 내용 추적' 형식으로 수정 권고안을 삽입한다.

    UNFAVORABLE 이슈:
      - 해당 단락에 노란 하이라이트 추가
      - phrase_changes가 있으면 단어 단위 w:del + w:ins 적용 (인라인)
      - phrase_changes가 없으면 아래 단락에 w:ins 형식 권고안 삽입
    MISSING 이슈:
      - 조항 헤더 아래에 w:ins 형식 권고안 단락 삽입
    미매칭 이슈 → 문서 말미 '수정 권고안 요약' 섹션에 추가.
    """
    from lxml import etree

    W      = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    XML_NS = "http://www.w3.org/XML/1998/namespace"
    AUTHOR = "한솔제지 법무팀"
    DATE   = "2024-01-01T00:00:00Z"
    _id    = [1]

    def nid() -> str:
        v = _id[0]; _id[0] += 1; return str(v)

    # ── ① w:ins 단락 생성 ────────────────────────────────────────────────────
    def make_ins_para(text: str, bold: bool = False, size_pt: int = 9) -> etree._Element:
        p       = etree.Element(f"{{{W}}}p")
        pPr     = etree.SubElement(p, f"{{{W}}}pPr")
        rPr_pPr = etree.SubElement(pPr, f"{{{W}}}rPr")
        im = etree.SubElement(rPr_pPr, f"{{{W}}}ins")
        im.set(f"{{{W}}}id", nid()); im.set(f"{{{W}}}author", AUTHOR); im.set(f"{{{W}}}date", DATE)
        ins = etree.SubElement(p, f"{{{W}}}ins")
        ins.set(f"{{{W}}}id", nid()); ins.set(f"{{{W}}}author", AUTHOR); ins.set(f"{{{W}}}date", DATE)
        r   = etree.SubElement(ins, f"{{{W}}}r")
        rPr = etree.SubElement(r, f"{{{W}}}rPr")
        clr = etree.SubElement(rPr, f"{{{W}}}color"); clr.set(f"{{{W}}}val", "C0392B")
        hpt = str(size_pt * 2)
        sz  = etree.SubElement(rPr, f"{{{W}}}sz");   sz.set(f"{{{W}}}val", hpt)
        szc = etree.SubElement(rPr, f"{{{W}}}szCs"); szc.set(f"{{{W}}}val", hpt)
        if bold: etree.SubElement(rPr, f"{{{W}}}b")
        t = etree.SubElement(r, f"{{{W}}}t")
        t.set(f"{{{XML_NS}}}space", "preserve"); t.text = text
        return p

    def insert_after(parent, ref, *elems):
        idx = list(parent).index(ref)
        for off, el in enumerate(elems, 1):
            parent.insert(idx + off, el)

    # ── ② 초록 하이라이트 적용 ───────────────────────────────────────────────
    def add_highlight(para_elem):
        for r in para_elem.findall(f"{{{W}}}r"):
            rPr = r.find(f"{{{W}}}rPr")
            if rPr is None:
                rPr = etree.Element(f"{{{W}}}rPr")
                r.insert(0, rPr)
            hl = etree.SubElement(rPr, f"{{{W}}}highlight")
            hl.set(f"{{{W}}}val", "green")

    # ── ③ 단어 단위 인라인 w:del + w:ins 적용 ───────────────────────────────
    def apply_inline_changes(para_elem, phrase_changes: list) -> int:
        """
        단락 내 특정 문구를 w:del로 삭제하고 w:ins로 대체.
        - 모든 <w:t> 하위 요소에서 텍스트 수집 (중첩 run 포함)
        - 공백 정규화 후 매칭
        - pPr 제외 모든 자식 제거 후 재구성
        성공적으로 적용된 변경 수 반환.
        """
        # 모든 w:t 하위 요소에서 텍스트 수집 (hyperlink/ins/del 내부 run 포함)
        full_text = ""
        for t_elem in para_elem.findall(f".//{{{W}}}t"):
            if t_elem.text:
                full_text += t_elem.text

        if not full_text.strip():
            return 0

        # 공백 정규화 (GPT가 반환한 delete 문구와 실제 문서의 공백 차이 흡수)
        full_text = re.sub(r"\s+", " ", full_text).strip()

        # 원본 서식(rPr) 백업 — 첫 번째 run에서
        first_r = para_elem.find(f".//{{{W}}}r")
        first_rPr = first_r.find(f"{{{W}}}rPr") if first_r is not None else None
        orig_rPr = copy.deepcopy(first_rPr) if first_rPr is not None else None

        # 변경 위치 탐색 (공백 정규화 후 매칭)
        positions = []
        for ch in phrase_changes:
            dp = re.sub(r"\s+", " ", (ch.get("delete") or "").strip())
            ip = (ch.get("insert") or "").strip()
            if not dp:
                continue
            idx = full_text.lower().find(dp.lower())
            if idx >= 0:
                positions.append((idx, full_text[idx:idx + len(dp)], ip))

        if not positions:
            return 0

        positions.sort(key=lambda x: x[0])
        merged = []
        for pos in positions:
            if not merged or pos[0] >= merged[-1][0] + len(merged[-1][1]):
                merged.append(pos)

        # pPr(단락 서식) 제외 모든 자식 제거 후 재구성
        for child in list(para_elem):
            local = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if local != "pPr":
                para_elem.remove(child)

        def make_normal_run(text: str):
            r = etree.SubElement(para_elem, f"{{{W}}}r")
            if orig_rPr is not None:
                r.append(copy.deepcopy(orig_rPr))
            rPr = r.find(f"{{{W}}}rPr")
            if rPr is None:
                rPr = etree.SubElement(r, f"{{{W}}}rPr")
                r.insert(0, rPr)
            # 초록 하이라이트 (불리 조항 정상 구간)
            hl = etree.SubElement(rPr, f"{{{W}}}highlight")
            hl.set(f"{{{W}}}val", "green")
            t = etree.SubElement(r, f"{{{W}}}t")
            t.set(f"{{{XML_NS}}}space", "preserve")
            t.text = text

        cur = 0
        for idx, del_text, ins_text in merged:
            if idx > cur:
                make_normal_run(full_text[cur:idx])

            # w:del — 삭제 문구 (빨간 취소선 + 초록 하이라이트)
            del_el = etree.SubElement(para_elem, f"{{{W}}}del")
            del_el.set(f"{{{W}}}id", nid())
            del_el.set(f"{{{W}}}author", AUTHOR)
            del_el.set(f"{{{W}}}date", DATE)
            r_d   = etree.SubElement(del_el, f"{{{W}}}r")
            rPr_d = etree.SubElement(r_d, f"{{{W}}}rPr")
            etree.SubElement(rPr_d, f"{{{W}}}strike")
            clr_d = etree.SubElement(rPr_d, f"{{{W}}}color")
            clr_d.set(f"{{{W}}}val", "FF0000")
            hl_d  = etree.SubElement(rPr_d, f"{{{W}}}highlight")
            hl_d.set(f"{{{W}}}val", "green")
            dt = etree.SubElement(r_d, f"{{{W}}}delText")
            dt.set(f"{{{XML_NS}}}space", "preserve")
            dt.text = del_text

            # w:ins — 삽입 문구 (파란색)
            if ins_text:
                ins_el = etree.SubElement(para_elem, f"{{{W}}}ins")
                ins_el.set(f"{{{W}}}id", nid())
                ins_el.set(f"{{{W}}}author", AUTHOR)
                ins_el.set(f"{{{W}}}date", DATE)
                r_i   = etree.SubElement(ins_el, f"{{{W}}}r")
                rPr_i = etree.SubElement(r_i, f"{{{W}}}rPr")
                clr_i = etree.SubElement(rPr_i, f"{{{W}}}color")
                clr_i.set(f"{{{W}}}val", "0070C0")
                it = etree.SubElement(r_i, f"{{{W}}}t")
                it.set(f"{{{XML_NS}}}space", "preserve")
                it.text = ins_text

            cur = idx + len(del_text)

        if cur < len(full_text):
            make_normal_run(full_text[cur:])

        return len(merged)

    # ── ④ 매칭: 부분 문자열 (article 번호 폴백 없음) ────────────────────────
    def substring_score(current: str, line: str) -> float:
        """current_content 앞부분이 line에 포함되는지 (부분 문자열, 순서 보존)"""
        if not current or not line:
            return 0.0
        c = re.sub(r"\s+", " ", current.lower().strip())
        l = re.sub(r"\s+", " ", line.lower().strip())
        for length in (60, 40, 20):
            if len(c) >= length and c[:length] in l:
                return length / 100.0
        return 0.0

    # ── ⑤ 문서 구성 ──────────────────────────────────────────────────────────
    inserted: set[int] = set()
    is_docx = original_filename.lower().endswith((".docx", ".doc"))

    if is_docx and original_file_bytes:
        doc = Document(io.BytesIO(original_file_bytes))
    else:
        doc = Document()
        tp = doc.add_paragraph(f"[수정 권고안 포함] {original_filename}")
        if tp.runs:
            tp.runs[0].bold = True
            tp.runs[0].font.size = Pt(14)
            tp.runs[0].font.color.rgb = RGBColor(0x1F, 0x35, 0x64)
        note = doc.add_paragraph(
            f"※ 초록 하이라이트=불리한 조항 / 빨간 취소선=삭제 / 파란색=삽입 (Word 변경 내용 추적). "
            f"생성: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )
        if note.runs:
            note.runs[0].font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        doc.add_paragraph("")
        for line in original_text.split("\n"):
            doc.add_paragraph(line if line.strip() else "")

    # ── Pass 1: UNFAVORABLE + phrase_changes → delete 문구로 단락 직접 탐색 ──
    # current_content 매칭보다 훨씬 정확한 위치 결정
    for i, issue in enumerate(issues):
        if issue.get("type") != "UNFAVORABLE" or i in inserted:
            continue
        p_changes = issue.get("phrase_changes") or []
        if not p_changes:
            continue
        first_del = re.sub(r"\s+", " ", (p_changes[0].get("delete") or "").strip())
        if len(first_del) < 5:
            continue

        for para in list(doc.paragraphs):
            if i in inserted:
                break
            para_norm = re.sub(r"\s+", " ", para.text.strip().lower())
            if not para_norm:
                continue
            if first_del.lower() in para_norm:
                applied = apply_inline_changes(para._element, p_changes)
                if applied > 0:
                    inserted.add(i)

    # ── Pass 2: 나머지 이슈 → substring_score >= 0.20 매칭 ──────────────────
    for para in list(doc.paragraphs):
        line = para.text.strip()
        if not line:
            continue

        best_idx, best_sc = -1, 0.0
        for idx, issue in enumerate(issues):
            if idx in inserted:
                continue
            if not issue.get("recommended_amendment", "").strip():
                continue
            curr = issue.get("current_content", "").strip()
            if not curr or len(curr) < 10:
                continue
            sc = substring_score(curr, line)
            if sc > best_sc:
                best_sc, best_idx = sc, idx

        if best_idx < 0 or best_sc < 0.20:
            continue

        issue   = issues[best_idx]
        amend   = issue.get("recommended_amendment", "").strip()
        p_ch    = issue.get("phrase_changes") or []
        i_type  = issue.get("type", "")
        article = issue.get("article", "")
        pe      = para._element
        parent  = pe.getparent()

        if i_type == "UNFAVORABLE":
            if p_ch:
                applied = apply_inline_changes(pe, p_ch)
                if applied > 0:
                    inserted.add(best_idx)
                else:
                    add_highlight(pe)
                    insert_after(parent, pe,
                        make_ins_para(f"▶ [수정 권고안 — {article}]", bold=True, size_pt=10),
                        make_ins_para(amend, size_pt=9),
                        make_ins_para(""),
                    )
                    inserted.add(best_idx)
            else:
                add_highlight(pe)
                insert_after(parent, pe,
                    make_ins_para(f"▶ [수정 권고안 — {article}]", bold=True, size_pt=10),
                    make_ins_para(amend, size_pt=9),
                    make_ins_para(""),
                )
                inserted.add(best_idx)
        else:  # MISSING — current_content 없으므로 Pass 2에서는 도달 불가 (방어 코드)
            insert_after(parent, pe,
                make_ins_para(f"▶ [추가 권고 — {article}]", bold=True, size_pt=10),
                make_ins_para(amend, size_pt=9),
                make_ins_para(""),
            )
            inserted.add(best_idx)

    # ── Pass 3: MISSING 이슈 — 조항 순서에 맞는 위치에 삽입 ─────────────────
    # current_content 가 없어 Pass 2 에서 건너뛰어진 '추가 권고' 조항을 처리한다.
    _art_hdr_re = re.compile(
        r"(?:제\s*\d+\s*조|Article\s+\d+|Section\s+\d+|\d+\.\s)",
        re.IGNORECASE,
    )
    # ①②③ … ⑳  (1-based 인덱스로 사용)
    _CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
    _circled_re = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")

    missing_issues = [
        (i, issues[i])
        for i in range(len(issues))
        if i not in inserted
        and issues[i].get("type") == "MISSING"
        and issues[i].get("recommended_amendment", "").strip()
    ]

    if missing_issues:
        all_paras = list(doc.paragraphs)

        # 각 단락의 조항 헤더 키 미리 계산 (None = 조항 헤더 아님)
        para_keys = []
        for p in all_paras:
            txt = p.text.strip()
            para_keys.append(_article_sort_key(txt) if (txt and _art_hdr_re.match(txt)) else None)

        def _article_base(article_str: str) -> str:
            """'제5조 제2항' → '제5조' 처럼 조 번호만 추출 (소문자 정규화)"""
            m = re.match(r"(제\s*\d+\s*조|Article\s+\d+|Section\s+\d+|\d+\.)", article_str, re.IGNORECASE)
            return re.sub(r"\s+", "", m.group(0).lower()) if m else article_str.lower().strip()

        for i, issue in missing_issues:
            amend      = issue.get("recommended_amendment", "").strip()
            article    = issue.get("article", "")
            target_key = _article_sort_key(article)
            art_base   = _article_base(article)

            # ── ① 기존 조항과 관련 여부 판단 ───────────────────────────────
            # 문서에서 art_base 에 해당하는 조항 헤더 단락 탐색
            matched_hdr_idx = None
            for pidx, (p, pk) in enumerate(zip(all_paras, para_keys)):
                if pk is None:
                    continue
                if _article_base(p.text.strip()) == art_base:
                    matched_hdr_idx = pidx
                    break

            if matched_hdr_idx is not None:
                # ── 관련 조항 발견 → 해당 조항의 마지막 단락 뒤에 항(①②③)으로 추가
                # 조항 헤더부터 다음 조항 헤더 직전까지의 단락 범위 확정
                art_end_idx = len(all_paras) - 1
                for pidx in range(matched_hdr_idx + 1, len(all_paras)):
                    if para_keys[pidx] is not None:  # 다음 조항 헤더
                        art_end_idx = pidx - 1
                        break

                # 해당 조항 내 기존 ①②③ 항 개수 카운트
                existing_count = sum(
                    1 for pidx in range(matched_hdr_idx, art_end_idx + 1)
                    if _circled_re.match(all_paras[pidx].text.strip())
                )
                next_num   = existing_count + 1
                circle_chr = _CIRCLED[next_num - 1] if next_num <= len(_CIRCLED) else f"({next_num})"

                # 해당 조항의 마지막 단락 바로 뒤에 삽입
                last_para  = all_paras[art_end_idx]
                pe         = last_para._element
                parent     = pe.getparent()
                insert_after(
                    parent, pe,
                    make_ins_para(f"▶ [추가 권고 — {article}]", bold=True, size_pt=10),
                    make_ins_para(f"{circle_chr} {amend}", size_pt=9),
                    make_ins_para(""),
                )
            else:
                # ── 관련 조항 없음 → 조항 순서 기준 위치에 신규 조항으로 삽입
                best_para = None
                for p, pk in zip(all_paras, para_keys):
                    if pk is not None and pk < target_key:
                        best_para = p

                if best_para is None:
                    body = doc.element.body
                    insert_after(
                        body,
                        body[-1],
                        make_ins_para(f"▶ [추가 권고 — {article}]", bold=True, size_pt=10),
                        make_ins_para(amend, size_pt=9),
                        make_ins_para(""),
                    )
                else:
                    pe     = best_para._element
                    parent = pe.getparent()
                    insert_after(
                        parent, pe,
                        make_ins_para(f"▶ [추가 권고 — {article}]", bold=True, size_pt=10),
                        make_ins_para(amend, size_pt=9),
                        make_ins_para(""),
                    )
            inserted.add(i)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()


# ─── 이메일 발송 ──────────────────────────────────────────────────────────────

def send_email(
    smtp_host: str,
    smtp_port: int,
    sender_email: str,
    sender_password: str,
    recipient_email: str,
    subject: str,
    body_html: str,
) -> bool:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = sender_email
    msg["To"]      = recipient_email
    msg.attach(MIMEText(body_html, "html", "utf-8"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, recipient_email, msg.as_string())
        return True
    except Exception as e:
        st.error(f"이메일 발송 실패: {e}")
        return False


# ─── UI 헬퍼 ─────────────────────────────────────────────────────────────────

RISK_COLOR       = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢", "UNKNOWN": "⚪"}
ISSUE_TYPE_LABEL = {"MISSING": "누락 조항", "UNFAVORABLE": "불리한 조항"}


def risk_badge(level: str) -> str:
    return f"{RISK_COLOR.get(level, '⚪')} {level}"


# ─── 페이지: 기준 문서 관리 ────────────────────────────────────────────────────

def page_baseline():
    st.header("📁 기준 문서 관리")
    st.caption("표준 계약서, 협약서 등 기준이 되는 법률 문서를 등록합니다.")

    baseline_docs = load_baseline_docs()

    with st.expander("➕ 새 기준 문서 추가", expanded=not baseline_docs):
        name_input = st.text_input("문서 이름 (예: 표준 소프트웨어 개발 용역 계약서)")
        uploaded   = st.file_uploader(
            "파일 선택 (PDF / DOCX)", type=["pdf", "docx", "doc"], key="baseline_upload"
        )

        if st.button("업로드", type="primary", disabled=not (name_input and uploaded)):
            client = get_client()
            with st.spinner("텍스트 추출 중..."):
                file_bytes = uploaded.read()
                try:
                    text = extract_text(file_bytes, uploaded.name)
                except Exception as e:
                    st.error(f"텍스트 추출 실패: {e}")
                    st.stop()

            with st.spinner("조항 단위 시멘틱 청킹 중..."):
                chunks = rag.semantic_chunk(text, name_input, uploaded.name)

            with st.spinner(f"청크 {len(chunks)}개 임베딩 중 (OpenAI API)..."):
                try:
                    rag.embed_chunks(chunks, client)
                except Exception as e:
                    st.error(f"임베딩 실패: {e}")
                    st.stop()

            doc_id    = f"doc_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            doc_entry = {
                "id":          doc_id,
                "name":        name_input,
                "filename":    uploaded.name,
                "text":        text,
                "chunks":      [c.to_dict() for c in chunks],
                "chunk_count": len(chunks),
                "uploaded_at": datetime.now().isoformat(),
            }
            baseline_docs.append(doc_entry)
            save_baseline_docs(baseline_docs)
            # 기준 문서 변경 시 retriever 캐시 무효화
            st.session_state.pop("_bsr", None)
            st.session_state.pop("_bsr_key", None)
            st.success(f"✅ '{name_input}' 등록 완료 — {len(chunks)}개 청크, 임베딩 완료")
            st.rerun()

    st.subheader(f"등록된 기준 문서 ({len(baseline_docs)}개)")
    if not baseline_docs:
        st.info("등록된 기준 문서가 없습니다. 위에서 추가하세요.")
        return

    for i, doc in enumerate(baseline_docs):
        col1, col2, col3 = st.columns([4, 2, 1])
        with col1:
            st.markdown(f"**{doc['name']}**  \n`{doc['filename']}`")
        with col2:
            st.caption(f"등록일: {doc['uploaded_at'][:10]}")
            chunk_cnt = doc.get("chunk_count") or len(doc.get("chunks", []))
            has_emb   = any(c.get("embedding") for c in doc.get("chunks", []))
            st.caption(f"청크: {chunk_cnt}개 | 임베딩: {'✅' if has_emb else '❌'}")
        with col3:
            if st.button("삭제", key=f"del_baseline_{i}"):
                baseline_docs.pop(i)
                save_baseline_docs(baseline_docs)
                st.session_state.pop("_bsr", None)
                st.session_state.pop("_bsr_key", None)
                st.rerun()
        st.divider()


# ─── 챗봇 섹션 ────────────────────────────────────────────────────────────────

def _show_chatbot(client: OpenAI, selected_docs: list[dict]):
    st.divider()
    st.subheader("💬 계약서 챗봇")
    st.caption(
        "검토 계약서와 기준 문서를 대상으로 "
        "**조항 청킹 → 하이브리드 서치 → GPT 리랭킹** 파이프라인으로 답변합니다."
    )

    col_reset, _ = st.columns([1, 5])
    if col_reset.button("🗑 대화 초기화", key="chat_reset"):
        st.session_state["chat_messages"] = []
        st.rerun()

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    # 이전 대화 표시
    for msg_idx, msg in enumerate(st.session_state["chat_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(
                    f"🔍 검색된 정보 — {len(msg['sources'])}개 청크 참조", expanded=False
                ):
                    _render_retrieved_chunks(
                        msg["sources"], key_prefix=f"hist_{msg_idx}"
                    )

    # 새 입력
    if user_input := st.chat_input("계약서에 대해 질문하세요..."):
        new_chunks = st.session_state.get("last_new_chunks", [])

        st.session_state["chat_messages"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🔍 관련 조항 검색 및 리랭킹 중..."):
                try:
                    answer, retrieved = chat_with_contract(
                        client,
                        user_input,
                        new_chunks,
                        selected_docs,
                        st.session_state["chat_messages"][:-1],
                    )
                except Exception as e:
                    st.error(f"오류: {e}")
                    st.stop()

            st.markdown(answer)
            if retrieved:
                with st.expander(
                    f"🔍 검색된 정보 — {len(retrieved)}개 청크 참조", expanded=False
                ):
                    _render_retrieved_chunks(retrieved, key_prefix="new_ans")

        st.session_state["chat_messages"].append({
            "role":    "assistant",
            "content": answer,
            "sources": retrieved,
        })
        st.rerun()


# ─── 페이지: 계약서 검토 ───────────────────────────────────────────────────────

def page_review():
    st.header("🔍 계약서 검토")
    st.caption("새 계약서를 업로드하면 기준 문서와 비교하여 문제점을 분석합니다.")

    client        = get_client()
    baseline_docs = load_baseline_docs()

    if not baseline_docs:
        st.warning("기준 문서가 없습니다. 먼저 '기준 문서 관리' 페이지에서 기준 문서를 등록해 주세요.")
        return

    doc_names      = [d["name"] for d in baseline_docs]
    selected_names = st.multiselect(
        "비교할 기준 문서 선택",
        options=doc_names,
        default=doc_names,
    )
    selected_docs = [d for d in baseline_docs if d["name"] in selected_names]

    new_file = st.file_uploader(
        "검토할 계약서 업로드 (PDF / DOCX)", type=["pdf", "docx", "doc"], key="review_upload"
    )

    if new_file:
        if st.button("🔍 검토 시작", type="primary"):
            file_bytes = new_file.read()
            new_text   = extract_text(file_bytes, new_file.name)

            status_box = st.empty()
            progress   = st.progress(0)

            _STAGE_ICON = {1: "🔎", 2: "⚖️"}
            _STAGE_PCT  = {1: 30, 2: 90}

            def update_status(stage: int, msg: str):
                icon = _STAGE_ICON.get(stage, "⏳")
                pct  = _STAGE_PCT.get(stage, 50)
                status_box.info(f"{icon} {msg}")
                progress.progress(pct)

            try:
                result = analyze_contract(
                    client, new_text, new_file.name, selected_docs,
                    status_callback=update_status,
                )
            except RateLimitError:
                status_box.empty(); progress.empty()
                st.error("API 할당량 초과. 잠시 후 다시 시도하세요.")
                st.stop()
            except AuthenticationError:
                status_box.empty(); progress.empty()
                st.error("인증 오류: API 키가 올바르지 않습니다.")
                st.stop()
            except APIError as e:
                status_box.empty(); progress.empty()
                st.error(f"OpenAI API 오류: {e}")
                st.stop()
            except Exception as e:
                status_box.empty(); progress.empty()
                st.error(f"분석 중 오류 발생: {e}")
                with st.expander("🔧 오류 상세 (개발자용)", expanded=False):
                    st.code(traceback.format_exc(), language="python")
                st.stop()

            progress.progress(100)
            status_box.success("✅ 1·2단계 분석 완료 — 아래에서 수정 권고안을 선택하세요 (3단계)")

            # 새 계약서 청킹 + 임베딩
            with st.spinner("새 계약서 청킹 및 임베딩 중..."):
                new_chunks = rag.semantic_chunk(
                    new_text, doc_name=new_file.name, doc_filename=new_file.name
                )
                rag.embed_chunks(new_chunks, client)

            st.session_state.update({
                "last_result":         result,
                "last_filename":       new_file.name,
                "last_orig_text":      new_text,
                "last_orig_bytes":     file_bytes,
                "last_new_chunks":     new_chunks,
                "last_selected_docs":  selected_names,
                "chat_messages":       [],
                # 3단계 이후 결과 초기화
                "s456_result":         None,
                "_issue_sel_filename": None,
            })

            history = load_history()
            history.insert(0, {
                "filename":    new_file.name,
                "reviewed_at": datetime.now().isoformat(),
                "risk_level":  result.get("risk_level", "UNKNOWN"),
                "issue_count": len(result.get("issues", [])),
                "result":      result,
            })
            save_history(history)

    # ── 결과 표시 ─────────────────────────────────────────────────────────────
    if "last_result" not in st.session_state:
        return

    result   = st.session_state["last_result"]
    filename = st.session_state.get("last_filename", "")

    saved_names  = st.session_state.get("last_selected_docs", selected_names)
    display_docs = [d for d in baseline_docs if d["name"] in saved_names]

    st.divider()
    st.subheader(f"검토 결과: {filename}")

    risk = result.get("risk_level", "UNKNOWN")
    col1, col2 = st.columns([1, 4])
    with col1:
        st.metric("위험도", risk_badge(risk))
        st.metric("발견된 이슈", f"{len(result.get('issues', []))}건")
    with col2:
        st.info(result.get("summary", ""))

    # ── 이슈 목록 + 이슈별 RAG 참조 근거 ─────────────────────────────────────
    issues = result.get("issues", [])
    # ── 공통 원본 변수 ──────────────────────────────────────────────────────────
    orig_text  = st.session_state.get("last_orig_text", "")
    orig_bytes = st.session_state.get("last_orig_bytes")

    if not issues:
        st.success("발견된 문제가 없습니다.")
    else:
        # ── 체크박스 상태 초기화 (새 파일 분석 시) ────────────────────────────
        if st.session_state.get("_issue_sel_filename") != filename:
            for _i in range(len(issues)):
                st.session_state[f"issue_sel_{_i}"] = True
            st.session_state["_issue_sel_filename"] = filename

        # ── 헤더 + 전체 선택/해제 ─────────────────────────────────────────────
        h_col, btn_col_all, btn_col_none = st.columns([5, 1, 1])
        h_col.subheader("발견된 이슈 — 3단계: 반영할 권고안 선택")
        h_col.caption("우측 체크박스로 4~6단계(충돌 검토·DOCX·이메일)에 반영할 항목을 선택하세요.")
        if btn_col_all.button("✅ 전체\n선택", key="sel_all", use_container_width=True):
            for _i in range(len(issues)):
                st.session_state[f"issue_sel_{_i}"] = True
            st.rerun()
        if btn_col_none.button("⬜ 전체\n해제", key="sel_none", use_container_width=True):
            for _i in range(len(issues)):
                st.session_state[f"issue_sel_{_i}"] = False
            st.rerun()

        # 기준 문서 청크 풀 (이슈별 RAG 참조 조항 검색용)
        baseline_pool: list[rag.Chunk] = []
        for doc in display_docs:
            baseline_pool.extend(get_doc_chunks(doc))

        # 계약서 조항 번호 순서로 정렬 (원본 인덱스 보존 — 체크박스 키에 사용)
        sorted_issues = sorted(
            enumerate(issues),
            key=lambda x: _article_sort_key(x[1].get("article", "")),
        )

        # ── 이슈 목록: 왼쪽=조항 상세, 오른쪽=선택 체크박스 ──────────────────
        for display_idx, (s_idx, issue) in enumerate(sorted_issues, 1):
            idx = display_idx  # 화면 표시용 번호
            issue_type  = issue.get("type", "")
            issue_label = ISSUE_TYPE_LABEL.get(issue_type, issue_type)
            i_risk      = issue.get("risk_level", "MEDIUM")
            stage_badge = " 〔2단계〕" if issue.get("stage") == 2 else " 〔1단계〕"
            header      = f"{idx}.{stage_badge} [{issue_label}] {issue.get('article', '')} — {risk_badge(i_risk)}"
            # s_idx는 원본 issues 리스트의 인덱스 (체크박스 키 일관성 유지)

            col_issue, col_sel = st.columns([11, 1])

            with col_issue:
                with st.expander(header, expanded=(i_risk == "HIGH")):
                    st.markdown("**현재 계약서 내용:**")
                    st.text(issue.get("current_content") or "（해당 조항 없음 — 추가 권고）")
                    st.markdown("**문제점:**")
                    st.write(issue.get("issue_description", ""))
                    st.markdown("**수정 권고안:**")
                    st.success(issue.get("recommended_amendment", ""))
                    st.caption(f"근거: {issue.get('basis', '')}")

                    # 이슈별 RAG 검색 근거
                    if baseline_pool:
                        query = (
                            f"{issue.get('article', '')} "
                            f"{issue.get('issue_description', '')} "
                            f"{issue.get('recommended_amendment', '')}"
                        )
                        with st.spinner("기준 문서에서 관련 조항 검색 중..."):
                            try:
                                ref_chunks = rag.retrieve(
                                    query=query,
                                    chunk_pools=[baseline_pool],
                                    client=client,
                                    top_k_hybrid=8,
                                    top_k_rerank=2,
                                    rerank_model=MODEL,
                                )
                            except Exception:
                                ref_chunks = []
                        if ref_chunks:
                            st.markdown("---")
                            st.markdown("**📌 검색된 기준 문서 참조 조항**")
                            _render_retrieved_chunks(ref_chunks, key_prefix=f"issue_{idx}")

            with col_sel:
                # 체크박스 상단 여백 — expander 헤더 높이에 맞춤
                st.markdown("<div style='margin-top:6px'></div>", unsafe_allow_html=True)
                st.checkbox(
                    "선택",
                    key=f"issue_sel_{s_idx}",
                    help="이 권고안을 4~6단계에 반영합니다",
                    label_visibility="collapsed",
                )

        # ── 4단계 시작 버튼 (4→5→6 자동 연속 실행) ─────────────────────────
        st.divider()
        selected_issues = [
            issues[_i] for _i in range(len(issues))
            if st.session_state.get(f"issue_sel_{_i}", True)
        ]
        st.caption(f"선택된 수정 권고안: **{len(selected_issues)}개** / 전체 {len(issues)}개")

        btn_label = f"🚀 4단계 시작: 선택한 {len(selected_issues)}개 권고안으로 충돌 검토·DOCX·이메일 생성"
        if st.button(btn_label, type="primary", disabled=len(selected_issues) == 0):
            s456 = {}

            # 4단계: 충돌·오류 검토
            with st.spinner("4단계: 선택된 권고안 간 충돌·오류 검토 중..."):
                try:
                    s456["stage4"] = run_stage4(client, orig_text, filename, selected_issues)
                except Exception as e:
                    st.error(f"4단계 오류: {e}")
                    s456["stage4"] = {}

            # 5단계: DOCX 생성 (선택된 이슈만)
            with st.spinner("5단계: 수정 권고안 주석 파일(DOCX) 생성 중..."):
                try:
                    s456["docx_bytes"] = create_annotated_docx(
                        orig_text, selected_issues, filename, orig_bytes
                    )
                except Exception as e:
                    st.error(f"5단계 DOCX 생성 오류: {e}")
                    s456["docx_bytes"] = None

            # 6단계: 이메일 생성 (선택된 이슈 기준)
            with st.spinner("6단계: 수정 요청 이메일 작성 중..."):
                try:
                    def _esc_e(s: str) -> str:
                        return s.replace("{", "{{").replace("}", "}}")
                    r1_sum = result.get("stage1", {}).get("summary", "")
                    r2_sum = result.get("stage2", {}).get("summary", "")
                    prompt_email = ANALYSIS_PROMPT_EMAIL.format(
                        new_filename=_esc_e(filename),
                        summary_stage1=_esc_e(r1_sum),
                        summary_stage2=_esc_e(r2_sum),
                        all_amendments=_esc_e(_fmt_amendments(selected_issues)),
                    )
                    r_email = _call_gpt_analysis(client, prompt_email)
                    s456["email_subject"] = r_email.get("email_subject", "")
                    s456["email_body"]    = r_email.get("email_body", "")
                except Exception as e:
                    st.error(f"6단계 이메일 생성 오류: {e}")
                    s456["email_subject"] = ""
                    s456["email_body"]    = ""

            s456["sel_count"] = len(selected_issues)
            st.session_state["s456_result"] = s456
            st.rerun()

        # ════════════════════════════════════════════════════════════════════
        # 4단계 결과: 충돌·오류 검토
        # ════════════════════════════════════════════════════════════════════
        s456 = st.session_state.get("s456_result") or {}
        stage4 = s456.get("stage4")
        if stage4 is not None:
            st.divider()
            sel_cnt = s456.get("sel_count", 0)
            st.subheader("⚠️ 4단계 — 수정 권고안 충돌·오류 검토 결과")
            st.caption(f"선택된 {sel_cnt}개 권고안 기준으로 검토")
            if stage4.get("final_review"):
                st.info(stage4["final_review"])
            conflicts = stage4.get("conflicts") or []
            if stage4.get("has_conflicts") and conflicts:
                for ci, cf in enumerate(conflicts, 1):
                    arts = " · ".join(cf.get("articles") or [])
                    with st.expander(f"충돌 {ci}: {arts}", expanded=True):
                        st.markdown(f"**내용:** {cf.get('description', '')}")
                        st.markdown(f"**해결 방안:** {cf.get('resolution', '')}")
            else:
                st.success("선택된 수정 권고안 간 충돌·오류가 발견되지 않았습니다.")

            # ════════════════════════════════════════════════════════════════
            # 5단계: DOCX 다운로드
            # ════════════════════════════════════════════════════════════════
            st.divider()
            st.subheader("📄 5단계 — 수정 권고안 주석 파일 (DOCX)")
            docx_bytes = s456.get("docx_bytes")
            if docx_bytes:
                stem = Path(filename).stem
                st.download_button(
                    label="📥 수정 권고안 주석 파일 다운로드 (.docx)",
                    data=docx_bytes,
                    file_name=f"{stem}_한솔제지_수정권고안.docx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument"
                        ".wordprocessingml.document"
                    ),
                    type="primary",
                )
            else:
                st.warning("DOCX 파일 생성에 실패했습니다.")

            # ════════════════════════════════════════════════════════════════
            # 6단계: 이메일 발송
            # ════════════════════════════════════════════════════════════════
            st.divider()
            st.subheader("📧 6단계 — 법무 검토 결과 이메일 발송 (현업부서용)")

            with st.form("email_form"):
                recipient    = st.text_input("수신자 이메일")
                subject      = st.text_input(
                    "이메일 제목", value=s456.get("email_subject", "계약서 수정 요청")
                )
                body         = st.text_area(
                    "이메일 본문", value=s456.get("email_body", ""), height=300
                )
                st.markdown("##### SMTP 설정")
                c1, c2       = st.columns(2)
                smtp_host    = c1.text_input("SMTP 서버",       value=os.getenv("SMTP_HOST",    "smtp.gmail.com"))
                smtp_port    = c2.number_input("포트",           value=int(os.getenv("SMTP_PORT", "587")), step=1)
                sender_email = c1.text_input("발신자 이메일",    value=os.getenv("SENDER_EMAIL",    ""))
                sender_pw    = c2.text_input("앱 비밀번호",      type="password",
                                             value=os.getenv("SENDER_PASSWORD", ""))
                submitted    = st.form_submit_button("📧 이메일 발송", type="primary")
                if submitted:
                    if not recipient:
                        st.error("수신자 이메일을 입력해 주세요.")
                    elif not sender_email or not sender_pw:
                        st.error("발신자 이메일과 앱 비밀번호를 입력해 주세요.")
                    else:
                        with st.spinner("이메일 발송 중..."):
                            ok = send_email(
                                smtp_host=smtp_host,
                                smtp_port=int(smtp_port),
                                sender_email=sender_email,
                                sender_password=sender_pw,
                                recipient_email=recipient,
                                subject=subject,
                                body_html=body,
                            )
                        if ok:
                            st.success(f"✅ {recipient} 로 이메일이 발송되었습니다.")

    # ── 챗봇 ──────────────────────────────────────────────────────────────────
    _show_chatbot(client, display_docs)


# ─── 페이지: 검토 이력 ────────────────────────────────────────────────────────

def page_history():
    st.header("📋 검토 이력")

    history = load_history()
    if not history:
        st.info("검토 이력이 없습니다.")
        return

    if st.button("전체 이력 삭제", type="secondary"):
        save_history([])
        st.rerun()

    for i, item in enumerate(history):
        risk = item.get("risk_level", "UNKNOWN")
        col1, col2, col3 = st.columns([4, 2, 1])
        with col1:
            st.markdown(f"**{item['filename']}**")
            st.caption(f"검토일: {item['reviewed_at'][:16].replace('T', ' ')}")
        with col2:
            st.markdown(f"위험도: {risk_badge(risk)}")
            st.caption(f"이슈: {item.get('issue_count', 0)}건")
        with col3:
            if st.button("상세", key=f"detail_{i}"):
                st.session_state.update({
                    "last_result":     item["result"],
                    "last_filename":   item["filename"],
                    "last_orig_text":  "",
                    "last_orig_bytes": None,
                    "last_new_chunks": [],
                    "page":            "🔍 계약서 검토",
                })
                st.rerun()
        st.divider()


# ─── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="계약서 검토 자동화",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # API 키 초기값: 세션에 없을 때만 한 번 주입
    # 우선순위: st.secrets(Streamlit Cloud) → 환경변수(.env) → 빈 문자열
    if "api_key" not in st.session_state:
        try:
            _initial_key = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            _initial_key = ""
        st.session_state["api_key"] = _initial_key or os.getenv("OPENAI_API_KEY", "")

    # ── 전역 커스텀 CSS ───────────────────────────────────────────────────────
    st.markdown("""
    <style>
    /* Streamlit 체크박스 — 녹색 테마 통일
       Streamlit 은 primary color 를 인라인 style 로 직접 주입하므로
       CSS 변수를 루트에서 덮어쓰는 방식으로 처리 */
    :root {
        --primary-color: #27ae60 !important;
    }
    /* 체크박스 checked 배경 + 테두리 강제 적용 */
    div[data-testid="stCheckbox"] > label > div[role="checkbox"],
    div[data-testid="stCheckbox"] > label > div[data-checked="true"] {
        background-color: #27ae60 !important;
        border-color: #27ae60 !important;
    }
    /* SVG 체크 아이콘 흰색 */
    div[data-testid="stCheckbox"] > label > div svg path {
        stroke: #ffffff !important;
    }
    /* 미선택 테두리 녹색 */
    div[data-testid="stCheckbox"] > label > div[data-checked="false"],
    div[data-testid="stCheckbox"] > label > div[role="checkbox"][aria-checked="false"] {
        border-color: #27ae60 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.title("⚖️ 계약서 검토 자동화")
        st.caption("사내변호사를 위한 AI 계약서 분석 도구")
        st.divider()

        # Secrets/환경변수로 키가 이미 주입된 경우 입력창 숨김
        try:
            _key_from_env = st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            _key_from_env = ""
        _key_from_env = _key_from_env or os.getenv("OPENAI_API_KEY", "")

        if _key_from_env:
            st.success("🔑 API 키 자동 로드됨", icon="✅")
        else:
            st.text_input(
                "OpenAI API Key",
                type="password",
                key="api_key",
                help="platform.openai.com 에서 발급한 sk-... 형태의 API 키를 입력하세요.",
            )

        st.divider()

        pages = ["📁 기준 문서 관리", "🔍 계약서 검토", "📋 검토 이력"]
        if "page" not in st.session_state:
            st.session_state["page"] = pages[0]

        for p in pages:
            if st.button(
                p,
                use_container_width=True,
                type="primary" if st.session_state["page"] == p else "secondary",
            ):
                st.session_state["page"] = p
                st.rerun()

        st.divider()
        st.metric("등록된 기준 문서", f"{len(load_baseline_docs())}개")
        st.metric("검토 이력", f"{len(load_history())}건")

        st.divider()
        st.caption("🤖 RAG 파이프라인")
        st.caption("• 조항 구조 기반 시멘틱 청킹")
        st.caption("• Dense (OpenAI 임베딩) + BM25")
        st.caption("• GPT 기반 LLM 리랭킹")

    current = st.session_state.get("page", pages[0])
    if current == "📁 기준 문서 관리":
        page_baseline()
    elif current == "🔍 계약서 검토":
        page_review()
    elif current == "📋 검토 이력":
        page_history()


if __name__ == "__main__":
    main()
