import ast
import os
import re
import tempfile
import uuid
import logging
from datetime import datetime
from typing import Any, Iterable

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document

from supabase import create_client, Client


ANSWER_INSTRUCTIONS = (
    "답변은 반드시 헤딩(# ## ###)을 사용하여 구조화해 주세요.\n"
    "주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분해 주세요.\n"
    "답변은 서술형으로 작성하되 존대말을 사용해 주세요.\n"
    "완전한 문장으로 서술해 주세요.\n"
    "구분선(---, ===, ___) 사용 금지.\n"
    "취소선(~~텍스트~~) 사용 금지.\n"
    "참조 표시나 출처 문구 사용 금지.\n"
)


def setup_logging() -> None:
    os.makedirs("logs", exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    log_file = os.path.join("logs", f"multi-users-chatbot_{today}.log")

    root = logging.getLogger()
    root.setLevel(logging.WARNING)

    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.WARNING)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)

    for noisy in ["httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"]:
        logging.getLogger(noisy).setLevel(logging.CRITICAL)


def remove_separators(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"~~(.*?)~~", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?m)^[ \t]*(-{3,}|={3,}|_{3,})[ \t]*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_llm(model_name: str, temperature: float = 0.7) -> Any:
    # 프롬프트 요구사항: 반드시 여기 써있는 model name 그대로 사용
    if model_name != "gpt-4o-mini":
        model_name = "gpt-4o-mini"
    return ChatOpenAI(model=model_name, temperature=temperature, streaming=True)


def stream_llm_answer(llm: Any, prompt: str) -> Iterable[str]:
    buffer = ""
    stream = llm.stream(prompt)
    for chunk in stream:
        part = getattr(chunk, "content", None)
        if part is None:
            part = str(chunk)
        buffer += part
        yield remove_separators(buffer)


def generate_followup_questions(model_name: str, answer_text: str) -> str:
    llm = get_llm(model_name, temperature=0.4)
    prompt = (
        "아래 답변을 바탕으로 사용자가 다음에 물어볼 수 있는 질문 3개를 한국어로 만들어 주세요.\n"
        "조건: 질문만 출력, 1) 2) 3) 번호 형식, 각 질문은 한 문장, 존대말.\n"
        "구분선/취소선/출처 문구 금지.\n\n"
        f"답변:\n{answer_text}\n"
    )

    text = ""
    try:
        for cleaned in stream_llm_answer(llm, prompt):
            text = cleaned
    except Exception:
        text = ""

    text = remove_separators(text)
    if not text:
        return (
            "1) 더 자세한 설명을 부탁드려도 될까요?\n"
            "2) 관련 절차나 준비물이 무엇인지 알려주실 수 있나요?\n"
            "3) 상황별로 주의할 점이 있다면 무엇인가요?"
        )
    return text


def build_ui_header() -> None:
    st.markdown(
        """
        <style>
          h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
          h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
          h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }

          .chat-bubble {
            padding: 0.85rem 1rem;
            border-radius: 14px;
            margin: 0.5rem 0;
            border: 1px solid rgba(255,105,180,0.25);
            background: rgba(255,105,180,0.06);
          }
          .chat-bubble.assistant {
            border-color: rgba(31,119,180,0.25);
            background: rgba(31,119,180,0.06);
          }

          div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: 0 !important;
            border-radius: 10px !important;
            padding: 0.55rem 0.9rem !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        if os.path.exists("대전광역시.png"):
            st.image("대전광역시.png", width=180)
        else:
            st.markdown("📚", unsafe_allow_html=True)

    with c2:
        st.markdown(
            """
            <div style="text-align:center; font-size:3.2rem !important; font-weight:800; line-height:1.05;">
              <span style="color:#1f77b4;">PDF 기반</span>
              <span style="color:#ffd700;"> 멀티유저 멀티세션</span>
              <span style="color:#1f77b4;"> RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.write("")


def ensure_session_state() -> None:
    st.session_state.setdefault("chat_history", [])  # list[dict{role, content}]
    st.session_state.setdefault("conversation_memory", [])  # list[dict{role, content}]
    st.session_state.setdefault("active_session_id", str(uuid.uuid4()))
    st.session_state.setdefault("session_saved", False)
    st.session_state.setdefault("rag_ready", False)
    st.session_state.setdefault("processed_files", [])  # list[str]
    st.session_state.setdefault("loaded_session_id", None)
    st.session_state.setdefault("vectordb_files", [])
    st.session_state.setdefault("_last_action", None)

    # Supabase Auth (Streamlit rerun 대비: 토큰을 session_state에 보관하고, 매 rerun마다 set_session)
    st.session_state.setdefault("supabase_access_token", None)
    st.session_state.setdefault("supabase_refresh_token", None)
    st.session_state.setdefault("user_id", None)
    st.session_state.setdefault("user_email", None)


def clear_chat_ui_start_over() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.session_saved = False
    st.session_state.rag_ready = False
    st.session_state.processed_files = []
    st.session_state.vectordb_files = []
    st.session_state.active_session_id = str(uuid.uuid4())
    st.session_state.loaded_session_id = None
    st.session_state._last_action = "cleared"


def logout() -> None:
    st.session_state.supabase_access_token = None
    st.session_state.supabase_refresh_token = None
    st.session_state.user_id = None
    st.session_state.user_email = None
    clear_chat_ui_start_over()
    st.rerun()


def add_to_memory(role: str, content: str) -> None:
    st.session_state.chat_history.append({"role": role, "content": content})
    st.session_state.conversation_memory.append({"role": role, "content": content})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]


def format_memory_for_prompt() -> str:
    mem = st.session_state.get("conversation_memory", [])
    lines = []
    for m in mem[-50:]:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            lines.append(f"사용자: {content}")
        elif role == "assistant":
            lines.append(f"어시스턴트: {content}")
    return "\n".join(lines).strip()


def apply_provider_api_keys_from_sidebar() -> None:
    # 프롬프트 요구사항: .env 대신 side bar 상단에서 키를 입력합니다.
    # Streamlit rerun 시에도 입력값을 다시 env에 반영하기 위해 매 실행마다 동기화합니다.
    openai_key = st.session_state.get("openai_api_key") or ""
    anthropic_key = st.session_state.get("anthropic_api_key") or ""
    gemini_key = st.session_state.get("gemini_api_key") or ""

    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    if anthropic_key:
        os.environ["ANTHROPIC_API_KEY"] = anthropic_key
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key


OPENAI_API_KEY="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"
SUPABASE_ANON_KEY="eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InF4Y2poc3duZW5saG1vd2ZxYnlrIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzMzNzcwMjMsImV4cCI6MjA4ODk1MzAyM30.NP4DQbcgU2BxEWInPr8B3_2srAKTgc1ouI6OjKdXQ88"
SUPABASE_URL="https://qxcjhswnenlhmowfqbyk.supabase.co"


def get_supabase_client() -> Client:
    supabase_url = SUPABASE_URL
    supabase_anon_key = SUPABASE_ANON_KEY
    supabase_service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not supabase_url or (not supabase_anon_key and not supabase_service_role_key):
        raise RuntimeError("SUPABASE_URL / (SUPABASE_ANON_KEY 또는 SUPABASE_SERVICE_ROLE_KEY) 환경 변수가 필요합니다.")

    # 기본은 anon key를 권장합니다. (service role key는 환경에 따라 RLS 우회를 유발할 수 있습니다.)
    supabase_key = supabase_anon_key or supabase_service_role_key
    supabase = create_client(supabase_url, supabase_key)

    # 로그인 여부/상관없이 client 생성은 가능하지만, 실제 RLS/데이터 접근은 JWT가 필요합니다.
    access_token = st.session_state.get("supabase_access_token")
    refresh_token = st.session_state.get("supabase_refresh_token")
    if access_token and refresh_token:
        try:
            supabase.auth.set_session(access_token, refresh_token)
        except Exception:
            # 토큰이 만료되었을 경우 login 화면으로 자연스럽게 돌아가도록 처리
            st.session_state.supabase_access_token = None
            st.session_state.supabase_refresh_token = None
            st.session_state.user_id = None
            st.session_state.user_email = None

    return supabase


def is_logged_in(supabase: Client) -> bool:
    user = supabase.auth.get_user()
    if not user or not getattr(user, "id", None):
        return False
    st.session_state.user_id = str(user.id)
    st.session_state.user_email = getattr(user, "email", None)
    return True


def fetch_sessions(supabase: Client) -> list[dict]:
    res = (
        supabase.table("sessions")
        .select("session_id, session_title, created_at")
        .order("created_at", desc=True)
        .execute()
    )
    return res.data or []


def get_session_row(supabase: Client, session_id: str) -> dict | None:
    res = (
        supabase.table("sessions")
        .select("session_id, session_title, chat_history")
        .eq("session_id", session_id)
        .limit(1)
        .execute()
    )
    rows = res.data or []
    return rows[0] if rows else None


def insert_session_row(supabase: Client, session_id: str, session_title: str, chat_history: list[dict]) -> None:
    supabase.table("sessions").insert(
        {
            "session_id": session_id,
            "user_id": st.session_state.user_id,
            "session_title": session_title,
            "chat_history": chat_history,
        }
    ).execute()


def update_session_chat_history(supabase: Client, session_id: str, chat_history: list[dict]) -> None:
    supabase.table("sessions").update({"chat_history": chat_history}).eq("session_id", session_id).execute()


def delete_session_data(supabase: Client, session_id: str) -> None:
    # FK를 강제하지 않으므로, vector_documents와 sessions를 둘 다 삭제
    supabase.table("vector_documents").delete().eq("session_id", session_id).execute()
    supabase.table("sessions").delete().eq("session_id", session_id).execute()


def get_vector_file_names(supabase: Client, session_id: str) -> list[str]:
    res = (
        supabase.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .order("file_name", desc=False)
        .execute()
    )
    rows = res.data or []
    files = sorted({r.get("file_name") for r in rows if r.get("file_name")})
    return files


def vector_docs_exist(supabase: Client, session_id: str) -> bool:
    res = (
        supabase.table("vector_documents")
        .select("id")
        .eq("session_id", session_id)
        .eq("user_id", st.session_state.user_id)
        .limit(1)
        .execute()
    )
    return bool((res.data or []))


def vector_docs_exist_for_file(supabase: Client, session_id: str, file_name: str) -> bool:
    res = (
        supabase.table("vector_documents")
        .select("id")
        .eq("session_id", session_id)
        .eq("user_id", st.session_state.user_id)
        .eq("file_name", file_name)
        .limit(1)
        .execute()
    )
    return bool(res.data or [])


def safe_parse_embedding(v: Any) -> list[float] | None:
    if v is None:
        return None
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, tuple):
        return [float(x) for x in v]
    if isinstance(v, str):
        s = v.strip()
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except Exception:
            return None
    return None


def build_vector_documents_from_pdfs(
    supabase: Client,
    uploaded_files: list,
    session_id: str,
) -> None:
    embeddings = OpenAIEmbeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    if not uploaded_files:
        raise RuntimeError("업로드된 PDF 파일이 없습니다.")

    to_process = []
    for uf in uploaded_files:
        file_name = uf.name
        if vector_docs_exist_for_file(supabase, session_id, file_name):
            continue
        to_process.append(uf)

    if not to_process:
        st.info("선택한 파일의 벡터 DB가 이미 존재합니다. 재처리하지 않습니다.")
        st.session_state.processed_files = get_vector_file_names(supabase, session_id)
        st.session_state.rag_ready = True
        return

    all_rows: list[dict] = []
    for uf in to_process:
        file_name = uf.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uf.getbuffer())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            chunks = splitter.split_documents(docs)

            for idx, c in enumerate(chunks):
                page_number = c.metadata.get("page", None) if isinstance(c.metadata, dict) else None
                content = c.page_content or ""
                if not content.strip():
                    continue

                all_rows.append(
                    {
                        "session_id": session_id,
                        "user_id": st.session_state.user_id,
                        "file_name": file_name,
                        "chunk_index": idx,
                        "page_number": page_number,
                        "content": content,
                        "metadata": c.metadata or {},
                    }
                )
        finally:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                logging.getLogger(__name__).warning("임시 PDF 삭제 실패", exc_info=True)

    if not all_rows:
        raise RuntimeError("PDF에서 텍스트 청크를 생성하지 못했습니다.")

    batch_size = 10
    for i in range(0, len(all_rows), batch_size):
        batch = all_rows[i : i + batch_size]
        texts = [r["content"] for r in batch]
        batch_embeddings = embeddings.embed_documents(texts)

        insert_rows = []
        for r, emb in zip(batch, batch_embeddings):
            insert_rows.append(
                {
                    "session_id": r["session_id"],
                    "user_id": r["user_id"],
                    "file_name": r["file_name"],
                    "chunk_index": r["chunk_index"],
                    "page_number": r["page_number"],
                    "content": r["content"],
                    "embedding": emb,
                    "metadata": r["metadata"],
                }
            )

        supabase.table("vector_documents").insert(insert_rows).execute()

    st.session_state.processed_files = get_vector_file_names(supabase, session_id)
    st.session_state.rag_ready = True


def retrieve_documents_via_rpc(
    supabase: Client,
    session_id: str,
    question: str,
    k: int = 10,
) -> list[Document]:
    embeddings = OpenAIEmbeddings()
    query_embedding = embeddings.embed_query(question)

    rpc_res = supabase.rpc(
        "match_vector_documents",
        {
            "p_session_id": session_id,
            "query_embedding": query_embedding,
            "match_count": k,
        },
    ).execute()

    rows = rpc_res.data or []
    docs = []
    for r in rows:
        docs.append(
            Document(
                page_content=r.get("content") or "",
                metadata={
                    "file_name": r.get("file_name"),
                    "chunk_index": r.get("chunk_index"),
                    "similarity": r.get("similarity"),
                },
            )
        )
    return docs


def retrieve_documents_fallback(
    supabase: Client,
    session_id: str,
    question: str,
    k: int = 10,
) -> list[Document]:
    embeddings = OpenAIEmbeddings()
    query_embedding = embeddings.embed_query(question)
    q_norm = sum(x * x for x in query_embedding) ** 0.5
    if q_norm == 0:
        return []

    res = (
        supabase.table("vector_documents")
        .select("content,file_name,chunk_index,embedding")
        .eq("session_id", session_id)
        .eq("user_id", st.session_state.user_id)
        .limit(200)
        .execute()
    )
    rows = res.data or []

    scored: list[tuple[float, dict]] = []
    for r in rows:
        emb = safe_parse_embedding(r.get("embedding"))
        if not emb or len(emb) != len(query_embedding):
            continue
        dot = sum(a * b for a, b in zip(query_embedding, emb))
        norm = sum(x * x for x in emb) ** 0.5
        if norm == 0:
            continue
        sim = dot / (q_norm * norm)
        scored.append(
            (
                float(sim),
                {
                    "content": r.get("content") or "",
                    "file_name": r.get("file_name"),
                    "chunk_index": r.get("chunk_index"),
                    "similarity": sim,
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]
    return [
        Document(
            page_content=t["content"],
            metadata={"file_name": t["file_name"], "chunk_index": t["chunk_index"], "similarity": t["similarity"]},
        )
        for _, t in top
    ]


def retrieve_documents(supabase: Client, session_id: str, question: str, k: int = 10) -> list[Document]:
    try:
        return retrieve_documents_via_rpc(supabase, session_id, question, k=k)
    except Exception as e:
        logging.getLogger(__name__).warning("RPC retrieval 실패, fallback 사용: %s", e, exc_info=True)
        return retrieve_documents_fallback(supabase, session_id, question, k=k)


def generate_session_title(model_name: str, first_question: str, first_answer: str) -> str:
    llm = get_llm(model_name, temperature=0.3)
    prompt = (
        "아래 첫 질문과 첫 답변을 기반으로, 이 대화를 잘 나타내는 20자 내외의 한국어 세션 제목을 만들어 주세요.\n"
        "조건: 한 줄로만 출력, 따옴표/마크다운/번호 금지.\n\n"
        f"첫 질문:\n{first_question}\n\n"
        f"첫 답변:\n{first_answer}\n"
    )
    out = llm.invoke(prompt)
    title = getattr(out, "content", str(out))
    title = remove_separators(title)
    title = title.strip()
    if not title:
        title = "새 세션"
    return title


def save_session_if_needed(supabase: Client, model_name: str) -> None:
    if st.session_state.session_saved:
        return

    chat_history = st.session_state.chat_history
    if len(chat_history) < 2:
        return

    first_user = next((m.get("content", "") for m in chat_history if m.get("role") == "user"), "")
    first_assistant = next((m.get("content", "") for m in chat_history if m.get("role") == "assistant"), "")
    if not first_user or not first_assistant:
        return

    session_title = generate_session_title(model_name, first_user, first_assistant)
    insert_session_row(supabase, st.session_state.active_session_id, session_title, chat_history)

    st.session_state.session_saved = True
    st.session_state.loaded_session_id = st.session_state.active_session_id
    st.session_state._last_action = "saved"


def refresh_session_after_update(supabase: Client) -> None:
    if not st.session_state.session_saved:
        return
    update_session_chat_history(supabase, st.session_state.active_session_id, st.session_state.chat_history)


def load_session_into_ui(supabase: Client, session_id: str) -> None:
    row = get_session_row(supabase, session_id)
    if not row:
        st.warning("선택한 세션을 불러올 수 없습니다(세션 레코드 없음).")
        return

    st.session_state.active_session_id = session_id
    st.session_state.chat_history = row.get("chat_history") or []
    st.session_state.conversation_memory = list(st.session_state.chat_history)
    st.session_state.session_saved = True
    st.session_state.processed_files = get_vector_file_names(supabase, session_id)
    st.session_state.rag_ready = bool(st.session_state.processed_files) or vector_docs_exist(supabase, session_id)
    st.session_state.loaded_session_id = session_id
    st.session_state._last_action = "loaded"


def main() -> None:
    setup_logging()
    ensure_session_state()

    st.set_page_config(page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇", page_icon="📚", layout="wide")
    build_ui_header()

    supabase = get_supabase_client()
    model_name = "gpt-4o-mini"

    logged_in = is_logged_in(supabase)
    if logged_in:
        st.session_state._last_action = st.session_state.get("_last_action")

    sessions = []
    label_to_id: dict[str, str] = {}
    session_options: list[str] = []
    options: list[str] = []
    id_to_label: dict[str, str] = {}

    if logged_in:
        sessions = fetch_sessions(supabase)
        new_session_label = "새 세션(현재 대화)"

        for s in sessions:
            title = s.get("session_title") or "세션"
            sid = str(s.get("session_id"))
            label = title
            if label in label_to_id:
                label = f"{title} ({sid[:8]})"
            label_to_id[label] = sid
            session_options.append(label)

        options = [new_session_label] + session_options
        id_to_label = {v: k for k, v in label_to_id.items()}

    with st.sidebar:
        st.markdown("## API Keys")
        st.text_input("OpenAI API Key", type="password", key="openai_api_key")
        st.text_input("Anthropic API Key", type="password", key="anthropic_api_key")
        st.text_input("Gemini API Key", type="password", key="gemini_api_key")

        apply_provider_api_keys_from_sidebar()

        st.markdown("---")

        if not logged_in:
            st.markdown("## Supabase 로그인")
            tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

            with tab_login:
                login_email = st.text_input("Email", key="login_email")
                login_password = st.text_input("Password", type="password", key="login_password")
                if st.button("로그인", use_container_width=True):
                    try:
                        if not login_email or not login_password:
                            st.warning("Email과 Password를 입력해 주세요.")
                            st.stop()

                        resp = supabase.auth.sign_in_with_password({"email": login_email, "password": login_password})
                        if resp.session:
                            st.session_state.supabase_access_token = resp.session.access_token
                            st.session_state.supabase_refresh_token = resp.session.refresh_token
                            st.session_state.user_id = str(resp.user.id)
                            st.session_state.user_email = resp.user.email
                            clear_chat_ui_start_over()
                            st.rerun()
                        else:
                            st.error("로그인 성공 여부를 확인할 수 없습니다. (세션이 없습니다.)")
                    except Exception as e:
                        logging.getLogger(__name__).warning("로그인 실패", exc_info=True)
                        st.error(f"로그인 중 오류가 발생했습니다: {e}")

            with tab_signup:
                signup_email = st.text_input("Email", key="signup_email")
                signup_password = st.text_input("Password", type="password", key="signup_password")
                if st.button("회원가입", use_container_width=True):
                    try:
                        if not signup_email or not signup_password:
                            st.warning("Email과 Password를 입력해 주세요.")
                            st.stop()

                        resp = supabase.auth.sign_up({"email": signup_email, "password": signup_password})
                        # 일부 설정(email confirmation)에 따라 session이 없을 수 있습니다.
                        if resp.session:
                            st.session_state.supabase_access_token = resp.session.access_token
                            st.session_state.supabase_refresh_token = resp.session.refresh_token
                            st.session_state.user_id = str(resp.user.id)
                            st.session_state.user_email = resp.user.email
                            clear_chat_ui_start_over()
                            st.rerun()
                        else:
                            st.info("회원가입은 완료되었습니다. 확인 메일/절차가 필요할 수 있습니다.")
                    except Exception as e:
                        logging.getLogger(__name__).warning("회원가입 실패", exc_info=True)
                        st.error(f"회원가입 중 오류가 발생했습니다: {e}")

            st.info("로그인 후 세션 저장/로드 및 채팅을 사용할 수 있습니다.")
            st.stop()

        # 로그인된 경우
        st.markdown("## Supabase 사용자")
        st.write(f"이메일: {st.session_state.user_email or 'unknown'}")
        st.write(f"User ID: {st.session_state.user_id}")
        if st.button("로그아웃", use_container_width=True):
            logout()

        st.markdown("---")
        st.markdown("## 세션 관리")

        uploaded_files = st.file_uploader(
            "PDF 파일 업로드",
            type=["pdf"],
            accept_multiple_files=True,
            key="_pdfs_multi_users",
        )

        if st.button("파일 처리하기", use_container_width=True):
            try:
                build_vector_documents_from_pdfs(
                    supabase=supabase,
                    uploaded_files=uploaded_files or [],
                    session_id=st.session_state.active_session_id,
                )
                st.success("PDF 처리 및 벡터 저장이 완료되었습니다.")
            except Exception as e:
                logging.getLogger(__name__).warning("PDF 처리 실패", exc_info=True)
                st.error(f"PDF 처리 중 오류가 발생했습니다: {e}")

        if st.session_state.processed_files:
            st.markdown("**처리된 파일 목록**")
            for fn in st.session_state.processed_files:
                st.text(f"- {fn}")

        st.markdown("---")
        st.markdown("## 저장된 세션")

        # 저장/로딩 직후에만 selectbox를 현재 세션에 동기화(사용자 수동 선택은 덮어쓰지 않음)
        new_session_label = options[0] if options else "새 세션(현재 대화)"
        active_label = id_to_label.get(st.session_state.active_session_id)
        if st.session_state.get("_last_action") in ("saved", "loaded"):
            st.session_state["_session_select_multi_users"] = active_label or new_session_label
            st.session_state._last_action = None
        elif "_session_select_multi_users" not in st.session_state:
            st.session_state["_session_select_multi_users"] = active_label or new_session_label

        selected_label = st.selectbox(
            "세션 선택",
            options=options or [new_session_label],
            index=0,
            key="_session_select_multi_users",
        )

        selected_session_id = label_to_id.get(selected_label)
        if selected_session_id and selected_session_id != st.session_state.active_session_id:
            load_session_into_ui(supabase, selected_session_id)

        if st.button("세션저장", use_container_width=True):
            try:
                save_session_if_needed(supabase, model_name)
                st.success("세션 저장이 완료되었습니다.")
            except Exception as e:
                logging.getLogger(__name__).warning("세션 저장 실패", exc_info=True)
                st.error(f"세션 저장 중 오류가 발생했습니다: {e}")

        if st.button("세션로드", use_container_width=True):
            if selected_session_id:
                try:
                    load_session_into_ui(supabase, selected_session_id)
                    st.success("세션을 불러왔습니다.")
                except Exception as e:
                    logging.getLogger(__name__).warning("세션 로드 실패", exc_info=True)
                    st.error(f"세션 로드 중 오류가 발생했습니다: {e}")
            else:
                st.warning("불러올 세션을 선택해 주세요.")

        if st.button("세션삭제", use_container_width=True):
            if selected_session_id:
                try:
                    delete_session_data(supabase, selected_session_id)
                    st.success("세션과 벡터 DB를 삭제했습니다.")
                    clear_chat_ui_start_over()
                    st.rerun()
                except Exception as e:
                    logging.getLogger(__name__).warning("세션 삭제 실패", exc_info=True)
                    st.error(f"세션 삭제 중 오류가 발생했습니다: {e}")
            else:
                st.warning("삭제할 세션을 선택해 주세요.")

        if st.button("화면초기화", use_container_width=True):
            clear_chat_ui_start_over()
            st.rerun()

        st.markdown("---")
        if st.button("vectordb", use_container_width=True):
            try:
                st.session_state.vectordb_files = get_vector_file_names(supabase, st.session_state.active_session_id)
                if not st.session_state.vectordb_files:
                    st.warning("현재 세션에 저장된 벡터 문서가 없습니다.")
                else:
                    st.markdown("**현재 vectordb 파일명**")
                    for fn in st.session_state.vectordb_files:
                        st.text(f"- {fn}")
            except Exception as e:
                logging.getLogger(__name__).warning("vectordb 조회 실패", exc_info=True)
                st.error(f"vectordb 조회 중 오류가 발생했습니다: {e}")

    # 채팅 UI 출력
    for m in st.session_state.chat_history:
        role = m.get("role", "")
        content = m.get("content", "")
        cls = "assistant" if role == "assistant" else "user"
        st.markdown(f'<div class="chat-bubble {cls}">', unsafe_allow_html=True)
        st.markdown(content)
        st.markdown("</div>", unsafe_allow_html=True)

    user_q = st.chat_input("질문을 입력해 주세요.")
    if not user_q:
        return

    question = remove_separators(user_q)
    add_to_memory("user", question)

    if not st.session_state.rag_ready:
        st.error("먼저 PDF 파일을 처리해 주세요(벡터 DB 필요).")
        return

    assistant_placeholder = st.empty()
    final_answer = ""

    try:
        docs = retrieve_documents(supabase, st.session_state.active_session_id, question, k=10)
        context = "\n\n".join([d.page_content for d in docs if getattr(d, "page_content", "")])
        mem_text = format_memory_for_prompt()
        prompt = (
            ANSWER_INSTRUCTIONS
            + "\n"
            + "아래는 PDF에서 검색된 내용과 이전 대화 맥락입니다. 이를 활용해 답변해 주세요.\n\n"
            + f"이전 대화 맥락:\n{mem_text}\n\n"
            + f"PDF 검색 내용:\n{context}\n\n"
            + f"질문:\n{question}\n"
        )

        llm = get_llm(model_name)
        for partial in stream_llm_answer(llm, prompt):
            final_answer = partial
            assistant_placeholder.markdown(final_answer)

        final_answer = remove_separators(final_answer)
        followups = generate_followup_questions(model_name, final_answer)
        final_with_followups = (
            final_answer + "\n\n### 💡 다음에 물어볼 수 있는 질문들\n" + remove_separators(followups)
        )
        add_to_memory("assistant", final_with_followups)

        save_session_if_needed(supabase, model_name)
        refresh_session_after_update(supabase)

        st.rerun()
    except Exception as e:
        logging.getLogger(__name__).warning("답변 생성 실패", exc_info=True)
        st.error(f"답변 생성 중 오류가 발생했습니다: {e}")


if __name__ == "__main__":
    main()

