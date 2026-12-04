# Chatbot tra cứu pháp luật giao thông Việt Nam

Hệ thống chatbot hỗ trợ tra cứu quy định giao thông đường bộ bằng ngôn ngữ tiếng Việt. Dự án kết hợp Vietnamese-SBERT, PostgreSQL/pgvector và Gemini Function Calling để vừa duy trì hội thoại, vừa truy xuất dữ liệu pháp luật từ cơ sở dữ liệu hiện có.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Flask](https://img.shields.io/badge/Backend-Flask-lightgrey.svg)
![Gemini](https://img.shields.io/badge/AI-Gemini%202.5%20Flash-4285F4.svg)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Tính năng](#tính-năng)
- [Công nghệ](#công-nghệ)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Luồng xử lý](#luồng-xử-lý)
- [Cơ chế truy xuất pháp luật](#cơ-chế-truy-xuất-pháp-luật)
- [Giao diện](#giao-diện)
- [Dữ liệu và kiểm thử](#dữ-liệu-và-kiểm-thử)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [API](#api)
- [Hướng phát triển](#hướng-phát-triển)

---

## Tổng quan

Người dùng có thể đặt câu hỏi bằng cách diễn đạt đời thường, ví dụ:

```text
Xe máy vượt đèn đỏ bị phạt bao nhiêu?
Không đội mũ bảo hiểm khi lái xe máy thì xử lý thế nào?
Nếu người vi phạm chưa đủ 18 tuổi thì sao?
```

Hệ thống thực hiện các nhiệm vụ sau:

- Truy xuất nội dung điều luật liên quan từ PostgreSQL/pgvector.
- Duy trì ngữ cảnh hội thoại theo `session_id`.
- Cho phép Gemini trò chuyện trực tiếp hoặc gọi công cụ tra cứu.
- Trả về câu trả lời cùng danh sách điều luật được truy xuất.
- Giới hạn vòng Function Calling để tránh lặp vô hạn.

**SBERT và pgvector là nguồn truy xuất pháp luật. Gemini là lớp hội thoại và tổng hợp dữ liệu**, không thay thế cơ sở dữ liệu pháp luật.

### Đối tượng sử dụng

- Người tham gia giao thông muốn tra cứu quy định.
- Sinh viên hoặc nhà phát triển nghiên cứu RAG và AI Agent.
- Người muốn tham khảo hệ thống Flask, PostgreSQL/pgvector và Gemini.

> Kết quả mang tính hỗ trợ tra cứu, không thay thế tư vấn pháp luật chuyên môn.

---

## Tính năng

- Tra cứu pháp luật bằng câu hỏi tiếng Việt tự nhiên.
- Tách từ bằng Underthesea trước khi mã hóa.
- Tìm kiếm ngữ nghĩa bằng `keepitreal/vietnamese-sbert`.
- Truy vấn vector và reranking theo từ khóa.
- Gemini tự quyết định trả lời trực tiếp hay gọi `search_similar`.
- Hỗ trợ hội thoại nhiều lượt trong một phiên.
- Hỗ trợ so sánh nhiều hành vi qua nhiều function call.
- Hỏi lại khi câu hỏi chưa rõ phương tiện hoặc hành vi.
- Trả về cả câu trả lời và danh sách `matches`.
- Xử lý lỗi API key, quota, timeout và truy xuất database.

| Chức năng | Trạng thái |
|---|---|
| SBERT + PostgreSQL/pgvector | Đã triển khai |
| Gemini hội thoại và tổng hợp | Đã triển khai |
| Gemini Function Calling | Đã triển khai |
| Quản lý lịch sử theo session | Trong bộ nhớ, tối đa 10 lượt/session |
| Câu so sánh nhiều hành vi | Gemini có thể gọi công cụ nhiều lần |
| Fast-path câu xã giao cứng | Có hàm cũ `detect_smalltalk()`, luồng `/api/chat` hiện để Gemini điều phối |

---

## Công nghệ

| Thành phần | Công nghệ | Vai trò |
|---|---|---|
| Backend | Python 3.11, Flask, Gunicorn | REST API và điều phối luồng agent |
| AI API | Google Gemini 2.5 Flash | Hội thoại và Function Calling |
| Embedding | Sentence Transformers + `keepitreal/vietnamese-sbert` | Mã hóa văn bản 768 chiều |
| Tiền xử lý | Underthesea 6.8.4 | Tách từ ghép tiếng Việt |
| Database | PostgreSQL 16 | Lưu điều luật và vector |
| Vector search | pgvector | Tìm kiếm cosine distance |
| Frontend | HTML, Tailwind CSS, JavaScript | Giao diện chat |
| Web server | nginx | Phục vụ giao diện |
| Triển khai | Docker Compose | Chạy database, backend và frontend |

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    U[Người dùng] --> F[Frontend HTML/CSS/JavaScript]
    F -->|POST /api/chat| B[Flask Backend]

    B --> G[Gemini 2.5 Flash]
    G -->|Trả lời trực tiếp hoặc functionCall| B

    B -->|Gọi công cụ search_similar| T[search_similar]
    T --> UTT[Underthesea]
    UTT --> SB[Vietnamese-SBERT 768D]
    SB --> PG[(PostgreSQL + pgvector)]

    DOCX[data/btl_nlp.docx] --> PRE[prepare_data.py]
    PRE --> PKL[du_lieu_luat_sbert.pkl]
    PKL --> IMP[import_data.py]
    IMP --> PG

    PG -->|Điều luật và similarity| T
    T -->|functionResponse| G
    G -->|Câu trả lời| B
    B -->|answer + matches + session_id| F
    F --> U
```

### Trách nhiệm của từng thành phần

- **Gemini**: phân tích yêu cầu, duy trì hội thoại và tổng hợp câu trả lời.
- **Underthesea**: tách từ tiếng Việt để truy vấn nhất quán với dữ liệu đã encode.
- **Vietnamese-SBERT**: mã hóa văn bản thành vector 768 chiều.
- **PostgreSQL/pgvector**: lưu nội dung điều luật và tìm vector tương đồng.
- **Backend**: kiểm tra đầu vào, thực thi công cụ, giới hạn vòng lặp và xử lý lỗi.

---

## Luồng xử lý

```mermaid
flowchart TD
    A[Người dùng nhập câu hỏi] --> B[Frontend gửi question và session_id]
    B --> C[Backend kiểm tra dữ liệu đầu vào]
    C --> D{Có GEMINI_API_KEY?}
    D -->|Không| E[Trả lỗi 503]
    D -->|Có| F[Lấy tối đa 10 lượt lịch sử của session]
    F --> G[Gemini phân tích câu hỏi]

    G --> H{Gemini có cần tra cứu?}
    H -->|Không| I[Tạo câu trả lời giao tiếp trực tiếp]
    H -->|Có| J[Gemini tạo functionCall search_similar]

    J --> K[Backend kiểm tra tên công cụ]
    K --> L[Underthesea tách từ]
    L --> M[Vietnamese-SBERT mã hóa vector]
    M --> N[pgvector tìm ứng viên theo cosine distance]
    N --> O[Backend áp dụng keyword boost và MIN_SIMILARITY]

    O --> P{Còn cần gọi công cụ?}
    P -->|Có| J
    P -->|Không| Q[Gemini tổng hợp câu trả lời]
    I --> Q

    Q --> R[Backend lưu lượt hội thoại]
    R --> S[Trả answer, matches và session_id]
    S --> T[Frontend hiển thị kết quả]
```

Mỗi request giới hạn tối đa 4 function call. Công cụ không hợp lệ được chặn ở backend; Gemini không thể thực thi mã Python tùy ý.

### Vòng đời Function Calling

```text
Gemini generateContent
  -> functionCall("search_similar")
  -> Backend thực thi search_similar()
  -> Underthesea -> SBERT -> PostgreSQL/pgvector
  -> functionResponse
  -> Gemini tạo câu trả lời cuối
```

---

## Cơ chế truy xuất pháp luật

### 1. Tách từ

Câu hỏi được xử lý bằng:

```python
underthesea.word_tokenize(text, format="text")
```

Ví dụ: `mũ bảo hiểm` → `mũ_bảo_hiểm`.

Chuẩn tách từ này phải được dùng đồng nhất khi tạo dữ liệu embedding, truy vấn và thêm điều luật mới.

### 2. Embedding

`keepitreal/vietnamese-sbert` mã hóa câu hỏi và dữ liệu pháp luật thành vector 768 chiều.

### 3. Vector search

Bảng `legal_documents` gồm:

```text
id          SERIAL PRIMARY KEY
category    TEXT
content     TEXT NOT NULL
embedding   VECTOR(768)
created_at  TIMESTAMPTZ
```

Backend truy vấn cosine similarity bằng:

```sql
1 - (embedding <=> query_vector) AS similarity
```

### 4. Reranking

- Lấy tối đa `CANDIDATE_K = 50` ứng viên.
- Tách stop words và từ khóa trong câu hỏi.
- Tính tỷ lệ từ khóa xuất hiện trong nội dung điều luật.
- Cộng điểm `KEYWORD_BUFF = 0.28` khi tỷ lệ khớp đạt ít nhất 50%.
- Giới hạn điểm tối đa là `BUFF_SCORE_CAP = 0.98`.
- Trả tối đa `TOP_K = 2` kết quả.
- Chỉ giữ kết quả có `similarity >= 0.45`.

Similarity không được coi là xác suất hoặc phần trăm độ chính xác pháp lý.

---

## Giao diện

### Giao diện chính

![Giao diện chatbot](background.png)

### Ví dụ hội thoại

![Ví dụ tra cứu luật](chat.png)

Hai ảnh trên là ảnh minh họa thực tế đã có trong repository.

---

## Dữ liệu và kiểm thử

Database hiện tại có 81 bản ghi trong `legal_documents`, mỗi bản ghi có vector embedding.

`backend/evaluate.py` đang dùng 6 câu truy vấn để đánh giá:

- Recall@1.
- Recall@2.
- Recall@5.
- MRR.
- Tác dụng của keyword boosting.

README không ghi số liệu cố định vì bộ kiểm thử chỉ có 6 câu và kết quả có thể thay đổi theo dữ liệu hoặc tham số. Chạy lại bằng:

```bash
docker compose exec backend python evaluate.py
```

Test Agent nằm trong `backend/test_agent.py`, kiểm tra:

- Function Calling hai lượt.
- Thực thi công cụ.
- Lịch sử không bị lẫn giữa hai session.
- Câu hỏi không gọi công cụ vẫn nhận câu trả lời trực tiếp.

Chạy test:

```bash
docker compose exec backend python test_agent.py
```

---

## Cấu trúc thư mục

```text
.
├── backend/
│   ├── app.py             # API, Gemini, session và truy xuất
│   ├── test_agent.py      # Test agent
│   ├── evaluate.py        # Đánh giá truy xuất
│   ├── prepare_data.py    # DOCX -> embedding -> PKL
│   ├── import_data.py     # PKL -> PostgreSQL
│   ├── add_entry.py       # Thêm nhanh một điều luật
│   ├── export_data.py     # Xuất dữ liệu ra DOCX
│   ├── check_rank.py      # Kiểm tra thứ hạng
│   ├── check_vectors.py   # Kiểm tra vector
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html
│   └── Dockerfile
├── db/
│   └── init.sql
├── data/
│   ├── btl_nlp.docx
│   └── du_lieu_luat_sbert.pkl
├── background.png
├── chat.png
├── docker-compose.yml
├── .env.example
├── .gitignore
└── README.md
```

---

## Cài đặt và chạy

### Yêu cầu

- Docker Desktop hoặc Docker Engine.
- Docker Compose.
- Gemini API key.

### 1. Tạo cấu hình

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux/macOS:

```bash
cp .env.example .env
```

Điền khóa trong `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Không commit `.env` hoặc ghi API key thật vào README.

### 2. Khởi động hệ thống

```bash
docker compose up --build -d
docker compose ps
```

Các service:

- `chatbot_db`.
- `chatbot_backend`.
- `chatbot_frontend`.

### 3. Nạp dữ liệu pháp luật

Khi database mới chưa có dữ liệu:

```bash
docker compose exec backend python import_data.py
```

Chỉ chạy lại `prepare_data.py` khi nguồn DOCX thay đổi:

```bash
docker compose exec backend python prepare_data.py \
  --docx /app/data/btl_nlp.docx \
  --out /app/du_lieu_luat_sbert.pkl
```

Sau đó nạp PKL vào PostgreSQL:

```bash
docker compose exec backend python import_data.py
```

### 4. Truy cập

- Giao diện: http://localhost:8080
- Backend: http://localhost:8000
- Health check: http://localhost:8000/api/health

---

## API

### Health check

```http
GET /api/health
```

### Chat

```http
POST /api/chat
Content-Type: application/json
```

```json
{
  "question": "Xe máy vượt đèn đỏ bị phạt bao nhiêu?",
  "session_id": "optional-session-id"
}
```

Phản hồi:

```json
{
  "answer": "Câu trả lời do Gemini tổng hợp",
  "matches": [],
  "session_id": "session-id"
}
```

### Biến môi trường

| Biến | Mặc định | Vai trò |
|---|---:|---|
| `POSTGRES_USER` | `chatbot` | Tài khoản PostgreSQL |
| `POSTGRES_PASSWORD` | `chatbot` | Mật khẩu PostgreSQL |
| `POSTGRES_DB` | `luat_db` | Tên database |
| `EMBEDDING_MODEL_NAME` | `keepitreal/vietnamese-sbert` | Model embedding |
| `TOP_K` | `2` | Số kết quả trả về |
| `MIN_SIMILARITY` | `0.45` | Ngưỡng lọc kết quả |
| `KEYWORD_BUFF` | `0.28` | Điểm cộng từ khóa |
| `BUFF_SCORE_CAP` | `0.98` | Điểm tối đa sau reranking |
| `CANDIDATE_K` | `50` | Số ứng viên từ pgvector |
| `MAX_TOOL_CALLS` | `4` | Giới hạn function call |
| `MAX_HISTORY_TURNS` | `10` | Giới hạn lịch sử/session |
| `MAX_SESSIONS` | `500` | Giới hạn session trong bộ nhớ |
| `GEMINI_API_KEY` | bắt buộc | API key Gemini |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model Gemini |

---

## Hướng phát triển

- Lưu lịch sử bằng Redis hoặc PostgreSQL thay vì bộ nhớ tiến trình.
- Mở rộng bộ đánh giá Retrieval và lưu kết quả có thể tái lập.
- Thêm reranking BM25 hoặc cross-encoder.
- Theo dõi latency của SBERT, pgvector và Gemini.
- Thêm đánh giá mức độ bám dữ liệu để giảm hallucination.
- Cải thiện giao diện hiển thị điều, khoản và căn cứ pháp lý.
- Hỗ trợ tra cứu nhiều văn bản và ngày hiệu lực.

## Giới hạn hiện tại

- Lịch sử hội thoại có thể mất khi container backend restart.
- `detect_smalltalk()` tồn tại trong mã nguồn nhưng không còn là luồng điều phối chính.
- Hệ thống không tự tra cứu văn bản pháp luật mới trên internet.
- Không đảm bảo độ chính xác tuyệt đối ngoài dữ liệu đã nạp.
- Gemini phụ thuộc quota, timeout và trạng thái API key.
