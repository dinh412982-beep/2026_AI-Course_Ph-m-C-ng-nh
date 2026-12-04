"""
app.py
------
Buoc 3-4 trong pipeline: nhan cau hoi tu frontend -> TACH TU bang
underthesea (giong het buoc tao du_lieu_luat_sbert.pkl) -> encode bang
SBERT 'keepitreal/vietnamese-sbert' -> tim cac doan luat gan nghia nhat
trong Postgres/pgvector -> buff diem theo tu khoa (giong notebook goc) ->
ghep thanh cau tra loi.

QUAN TRONG: du lieu trong du_lieu_luat_sbert.pkl duoc encode tu text DA
TACH TU (word_tokenize format="text"), khong phai text tho. Neu bo buoc
tach tu nay, vector cau hoi va vector database se khong cung khong gian
ngu nghia -> tim kiem sai. Xem backend/prepare_data.py de biet chi tiet
buoc tao du lieu goc.

Endpoint chinh:
    POST /api/chat   { "question": "..." }
    ->   { "answer": "...", "matches": [ {category, content, similarity}, ... ] }
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

import psycopg2
from flask import Flask, jsonify, request
from flask_cors import CORS
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer
from underthesea import word_tokenize

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://chatbot:chatbot@localhost:5432/luat_db"
)
# QUAN TRONG: model nay phai CUNG voi model da dung de tao
# du_lieu_luat_sbert.pkl (da xac nhan: keepitreal/vietnamese-sbert).
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "keepitreal/vietnamese-sbert")

# Cac tham so nay lay dung gia tri da duoc test trong notebook goc cua
# nguoi dung (tim_kiem_nang_cao). Co the chinh qua bien moi truong.
TOP_K = int(os.environ.get("TOP_K", 2))
MIN_SIMILARITY = float(os.environ.get("MIN_SIMILARITY", 0.45))
KEYWORD_BUFF = float(os.environ.get("KEYWORD_BUFF", 0.28))
BUFF_SCORE_CAP = float(os.environ.get("BUFF_SCORE_CAP", 0.98))
# So ung vien lay tu DB truoc khi buff/loc theo tu khoa. Notebook goc chi
# lay dung TOP_K ung vien roi moi buff (candidate_k = TOP_K). Co the tang
# CANDIDATE_K de buff co co hoi "vot" them ket qua dung nhung bi pgvector
# xep hang thap hon TOP_K ban dau -- day la cai tien tuy chon, khong bat
# buoc phai bat.
CANDIDATE_K = int(os.environ.get("CANDIDATE_K", TOP_K))
MAX_TOOL_CALLS = int(os.environ.get("MAX_TOOL_CALLS", 4))
MAX_HISTORY_TURNS = int(os.environ.get("MAX_HISTORY_TURNS", 10))
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", 500))

STOP_WORDS = {"gì", "bị", "cho", "của", "với", "như", "tại", "vào", "để", "và", "hay"}

app = Flask(__name__)
CORS(app)

print(f"[startup] Đang tải embedding model '{EMBEDDING_MODEL_NAME}' ...")
model = SentenceTransformer(EMBEDDING_MODEL_NAME)
print("[startup] Model đã sẵn sàng.")


def get_connection():
    conn = psycopg2.connect(DATABASE_URL)
    register_vector(conn)
    return conn


def segment(text: str) -> str:
    """Tách từ tiếng Việt, đúng bước đã dùng khi tạo du_lieu_luat_sbert.pkl."""
    return word_tokenize(text, format="text")


def keyword_overlap_ratio(question_raw: str, content: str):
    """Trả (số từ khóa khớp, tổng số từ khóa) giữa câu hỏi gốc và nội dung.

    Giữ nguyên logic từ notebook gốc: lọc từ có độ dài >= 2 ký tự và
    không thuộc STOP_WORDS, rồi đếm số từ khóa xuất hiện trong nội dung.
    """
    keywords = [w for w in question_raw.lower().split() if len(w) >= 2 and w not in STOP_WORDS]
    if not keywords:
        return 0, 0
    matched = sum(1 for kw in keywords if kw in content.lower())
    return matched, len(keywords)


def search_similar(question_raw: str, top_k: int = TOP_K, candidate_k: int = CANDIDATE_K):
    query_vec = model.encode(segment(question_raw))

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT category, content, 1 - (embedding <=> %s) AS similarity
                FROM legal_documents
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (query_vec, query_vec, candidate_k),
            )
            rows = cur.fetchall()
    finally:
        conn.close()

    results = []
    for category, content, score in rows:
        matched, total = keyword_overlap_ratio(question_raw, content)
        if total > 0:
            ratio = matched / total
            if ratio >= 0.5 or (total == 1 and matched == 1):
                score = min(score + KEYWORD_BUFF, BUFF_SCORE_CAP)
        results.append({"category": category, "content": content, "similarity": float(score)})

    results.sort(key=lambda r: r["similarity"], reverse=True)
    return results[:top_k]


def build_answer(matches: list) -> str:
    filtered = [m for m in matches if m["similarity"] > MIN_SIMILARITY]
    if not filtered:
        return "Không tìm thấy điều luật nào phù hợp với câu hỏi của bạn."

    lines = [
        f"📌 [Độ chính xác: {m['similarity']:.0%}] {m['content']}"
        for m in filtered
    ]
    return "\n\n".join(lines)


_SESSION_LOCK = threading.Lock()
_SESSIONS = {}


def create_session_id():
    import uuid
    return str(uuid.uuid4())


def get_session_history(session_id: str):
    if not session_id:
        return []
    with _SESSION_LOCK:
        state = _SESSIONS.get(session_id)
        if state is None:
            state = {"history": [], "updated_at": time.time()}
            _SESSIONS[session_id] = state
        state["history"] = state["history"][-MAX_HISTORY_TURNS:]
        while len(_SESSIONS) > MAX_SESSIONS:
            oldest = min(_SESSIONS, key=lambda key: _SESSIONS[key]["updated_at"])
            _SESSIONS.pop(oldest, None)
        return list(state["history"])


def save_session_turn(session_id: str, question: str, answer: str):
    if not session_id:
        return
    with _SESSION_LOCK:
        state = _SESSIONS.setdefault(session_id, {"history": [], "updated_at": time.time()})
        state["history"].append({"question": question, "answer": answer})
        state["history"] = state["history"][-MAX_HISTORY_TURNS:]
        state["updated_at"] = time.time()


SEARCH_TOOL = {
    "name": "search_similar",
    "description": (
        "Tra cứu dữ liệu pháp luật giao thông thật trong PostgreSQL/pgvector bằng "
        "SBERT. Dùng cho câu hỏi mức phạt, hành vi vi phạm, xử phạt hoặc căn cứ pháp lý."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Câu truy vấn đã hiểu ngữ cảnh."},
            "top_k": {"type": "integer", "description": "Số điều luật muốn lấy, tối đa 5."},
        },
        "required": ["query"],
    },
}

SYSTEM_INSTRUCTION = (
    "Bạn là Trợ lý AI tra cứu luật giao thông đường bộ Việt Nam. "
    "Có thể trò chuyện trực tiếp hoặc gọi công cụ search_similar. "
    "Không tự bịa mức phạt, điều khoản, hình thức xử phạt hoặc căn cứ pháp lý. "
    "Chỉ dùng dữ liệu pháp luật do công cụ trả về. "
    "Chỉ sử dụng kết quả có similarity đạt ngưỡng MIN_SIMILARITY được công cụ gửi kèm. "
    "Không coi similarity là phần trăm độ chính xác pháp lý. "
    "Dùng lịch sử hội thoại để hiểu câu hỏi nối tiếp. "
    "Nếu thiếu phương tiện hoặc hành vi cụ thể, hãy hỏi lại thay vì đoán. "
    "Câu so sánh có thể gọi công cụ nhiều lần rồi tổng hợp. "
    "Trả lời tự nhiên bằng tiếng Việt và trích dẫn điều, khoản có trong dữ liệu."
)


class LegalRetrievalError(RuntimeError):
    pass


def execute_search_tool(args: dict):
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("Thiếu truy vấn tra cứu.")
    try:
        top_k = max(1, min(int(args.get("top_k", TOP_K)), 5))
    except (TypeError, ValueError):
        top_k = TOP_K
    try:
        matches = search_similar(query, top_k=top_k)
    except Exception as exc:
        raise LegalRetrievalError("Không thể truy xuất cơ sở dữ liệu pháp luật.") from exc
    relevant = [
        {
            "category": item["category"],
            "content": item["content"],
            "similarity": item["similarity"],
        }
        for item in matches
        if item["similarity"] >= MIN_SIMILARITY
    ]
    return {
        "threshold": MIN_SIMILARITY,
        "query_used": query,
        "matches": relevant,
        "retrieval_status": "found" if relevant else "insufficient",
    }


def gemini_api_error(exc: Exception):
    if isinstance(exc, urllib.error.HTTPError):
        status = exc.code
        body = exc.read().decode("utf-8", errors="replace")
        try:
            message = json.loads(body).get("error", {}).get("message", "")
        except Exception:
            message = ""
        if status == 429:
            return "Gemini API đã hết quota hoặc đang bị giới hạn tần suất. Vui lòng thử lại sau.", 429
        if status in (401, 403):
            return "Gemini API từ chối xác thực. Vui lòng kiểm tra GEMINI_API_KEY.", 502
        if status == 400:
            return "Gemini API không thể xử lý yêu cầu. Vui lòng thử lại.", 400
        detail = f" Chi tiết: {message}" if message else ""
        return f"Gemini API đang gặp lỗi (HTTP {status}).{detail}", 502
    if isinstance(exc, TimeoutError):
        return "Gemini API phản hồi quá chậm. Vui lòng thử lại.", 504
    return f"Lỗi khi gọi Gemini API: {exc}", 500


def generate_agent_answer(question: str, history: list, api_key: str):
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    contents = []
    for turn in history:
        contents.append({"role": "user", "parts": [{"text": turn["question"]}]})
        contents.append({"role": "model", "parts": [{"text": turn["answer"]}]})
    contents.append({"role": "user", "parts": [{"text": question}]})

    all_matches = {}
    tool_calls = 0

    for _ in range(MAX_TOOL_CALLS + 1):
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": contents,
            "tools": [{"functionDeclarations": [SEARCH_TOOL]}],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            res_data = json.loads(resp.read().decode("utf-8"))

        candidates = res_data.get("candidates") or []
        if not candidates:
            block_reason = res_data.get("promptFeedback", {}).get("blockReason")
            if block_reason:
                raise RuntimeError(f"Gemini từ chối yêu cầu: {block_reason}")
            raise RuntimeError("Gemini không trả về candidates.")

        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        function_calls = [part["functionCall"] for part in parts if part.get("functionCall")]

        if not function_calls:
            answer_text = "\n".join(part.get("text", "") for part in parts if part.get("text")).strip()
            if not answer_text:
                raise RuntimeError(
                    f"Gemini không trả về nội dung (finishReason={candidate.get('finishReason', 'không rõ')})."
                )
            return answer_text, list(all_matches.values())

        if tool_calls >= MAX_TOOL_CALLS:
            raise RuntimeError("Gemini đã yêu cầu gọi công cụ vượt giới hạn cho phép.")

        contents.append({"role": "model", "parts": parts})
        response_parts = []
        for call in function_calls:
            if tool_calls >= MAX_TOOL_CALLS:
                break
            tool_calls += 1
            name = call.get("name")
            args = call.get("args") or {}
            if name != "search_similar":
                tool_response = {
                    "error": "Công cụ không được khai báo.",
                    "matches": [],
                    "retrieval_status": "denied",
                }
            else:
                tool_response = execute_search_tool(args)
                for match in tool_response["matches"]:
                    all_matches[match["content"]] = match

            response_parts.append({
                "functionResponse": {
                    "name": "search_similar",
                    "response": tool_response,
                }
            })

        if not response_parts:
            raise RuntimeError("Gemini trả về functionCall không hợp lệ.")
        contents.append({"role": "user", "parts": response_parts})

    raise RuntimeError("Gemini không kết thúc sau vòng gọi công cụ.")


def generate_llm_answer(
    question: str,
    matches: list,
    api_key: str,
    smalltalk_context: str = None,
) -> str:
    """Backward-compatible wrapper for the existing answer API."""
    answer, _ = generate_agent_answer(question, [], api_key)
    return answer


# ---------------------------------------------------------------------------
# Trả lời sẵn cho các câu xã giao thông thường (chào hỏi, cảm ơn, hỏi bot là
# ai...) thay vì đưa vào tìm kiếm vector - tránh việc SBERT "đoán bừa" ra 1
# điều luật không liên quan chỉ vì cosine similarity tình cờ vượt ngưỡng.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Trả lời sẵn cho các câu xã giao thông thường (chào hỏi, cảm ơn, hỏi bot là
# ai, hỏi về chức năng website...) theo quy chuẩn Trợ lý AI Giao Thông
# ---------------------------------------------------------------------------
GREETINGS_EXACT = {
    "alo", "chao", "chào", "hi", "hello", "hey",
    "xin chao", "xin chào", "hi bot", "chao bot", "chào bot",
    "hello bot", "chao ban", "chào bạn",
}
GREETINGS_PREFIX = (
    "xin chào", "xin chao", "chào bạn", "chao ban",
    "chào bot", "chao bot", "hi bot", "hello bot", "alo bot",
)

FUNCTION_QUERIES = (
    "web nay lam duoc gi", "web này làm được gì",
    "website nay lam duoc gi", "website này làm được gì",
    "web co chuc nang gi", "web có chức năng gì",
    "website co chuc nang gi", "website có chức năng gì",
    "ban co chuc nang gi", "bạn có chức năng gì",
    "ban lam duoc gi", "bạn làm được gì",
    "bạn có thể làm gì", "ban co the lam gi",
    "chuc nang cua web", "chức năng của web",
    "chuc nang cua website", "chức năng của website",
    "chuc nang", "chức năng",
    "tinh nang", "tính năng",
    "huong dan su dung", "hướng dẫn sử dụng",
    "cach su dung", "cách sử dụng",
    "huong dan", "hướng dẫn",
)

THANKS = ("cam on", "cảm ơn", "thanks", "thank you")
BYE = ("tam biet", "tạm biệt", "bye", "goodbye")
WHO_ARE_YOU = ("ban la ai", "bạn là ai", "may la ai", "mày là ai", "ai day", "ai đấy")


def detect_smalltalk(question_raw: str):
    """Trả về câu trả lời sẵn nếu câu hỏi là xã giao thông thường, hoặc
    None nếu không khớp (lúc đó sẽ đi tiếp vào tìm kiếm vector như bình
    thường)."""
    q = question_raw.lower().strip().strip("!.,?~ ")

    # 1. Hỏi về chức năng website / bot
    if any(fq in q for fq in FUNCTION_QUERIES):
        return (
            "Hệ thống giúp bạn tra cứu nhanh luật giao thông mà không cần tài khoản. Bạn có thể sử dụng các chức năng sau:\n"
            "- Nhập trực tiếp tình huống vi phạm vào khung chat để tôi tra cứu mức phạt.\n"
            "- Xem mục **Mức phạt phổ biến** ở thanh công cụ để cập nhật nhanh các lỗi thường gặp (nồng độ cồn, tốc độ...).\n"
            "- Xem mục **Văn bản pháp luật** để đọc toàn văn Nghị định 100, Nghị định 123 và các luật liên quan."
        )

    # 2. Chào hỏi
    is_greeting_exact = q in GREETINGS_EXACT
    is_greeting_start = any(q.startswith(prefix) for prefix in GREETINGS_PREFIX) and not any(
        kw in q for kw in ("phạt", "phat", "bao nhiêu", "bao nhieu", "luật", "luat", "xe", "lỗi", "loi")
    )
    if is_greeting_exact or is_greeting_start:
        return (
            "Xin chào! Tôi là Trợ lý AI tra cứu luật giao thông. "
            "Bạn đang cần kiểm tra mức phạt cho hành vi vi phạm nào (Ví dụ: vượt đèn đỏ ô tô, nồng độ cồn xe máy...)?"
        )

    # 3. Hỏi bot là ai
    if any(w in q for w in WHO_ARE_YOU):
        return (
            "Tôi là Trợ lý AI Giao Thông, hệ thống tư vấn và tra cứu luật giao thông đường bộ Việt Nam "
            "công khai, miễn phí cho người dân. Nhiệm vụ của tôi là giải đáp tình huống giao thông "
            "và cung cấp mức phạt chính xác dựa trên các văn bản pháp luật hiện hành."
        )

    # 4. Cảm ơn & Tạm biệt
    if any(t in q for t in THANKS):
        return "Không có gì, rất vui được hỗ trợ bạn! Bạn có cần kiểm tra thêm mức phạt cho hành vi nào khác không?"
    if q in BYE or any(b in q for b in BYE):
        return "Tạm biệt bạn! Chúc bạn tham gia giao thông an toàn và vạn dặm bình an."

    return None


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    session_id = str(payload.get("session_id") or "").strip()
    if not session_id:
        session_id = create_session_id()

    if not question:
        return jsonify({
            "error": "Thiếu trường 'question' trong request.",
            "session_id": session_id,
        }), 400

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return jsonify({
            "error": "Thiếu biến môi trường GEMINI_API_KEY trong backend.",
            "session_id": session_id,
        }), 503

    history = get_session_history(session_id)

    try:
        app.logger.info(
            "Gọi Gemini: model=%s, session=%s, history_turns=%d",
            os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            session_id[:8],
            len(history),
        )
        answer, matches = generate_agent_answer(question, history, api_key)
    except LegalRetrievalError:
        app.logger.exception("Lỗi truy xuất dữ liệu pháp luật")
        return jsonify({
            "error": "Không thể truy xuất cơ sở dữ liệu pháp luật lúc này. Không có kết quả pháp luật nào được tạo ra.",
            "session_id": session_id,
            "matches": [],
        }), 503
    except (urllib.error.HTTPError, TimeoutError, urllib.error.URLError) as exc:
        err_msg, status = gemini_api_error(exc)
        app.logger.error("Lỗi Gemini API: %s", err_msg)
        return jsonify({"error": err_msg, "session_id": session_id, "matches": []}), status
    except Exception as exc:  # noqa: BLE001
        err_msg = str(exc)
        app.logger.error("Lỗi khi gọi Gemini API: %s", err_msg)
        return jsonify({
            "error": f"Lỗi khi điều phối AI: {err_msg}",
            "session_id": session_id,
            "matches": [],
        }), 500

    save_session_turn(session_id, question, answer)
    return jsonify({"answer": answer, "matches": matches, "session_id": session_id})


if __name__ == "__main__":
    # Chạy dev server (không dùng khi deploy thật, Dockerfile đã dùng gunicorn)
    app.run(host="0.0.0.0", port=8000, debug=True)
