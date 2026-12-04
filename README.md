# Trợ lý AI tra cứu pháp luật giao thông Việt Nam

Chatbot tra cứu quy định giao thông đường bộ bằng tiếng Việt. Dự án kết hợp **Vietnamese-SBERT**, **PostgreSQL/pgvector** và **Google Gemini Function Calling** để vừa hội thoại tự nhiên, vừa trả lời dựa trên dữ liệu pháp luật đã lưu trong hệ thống.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Flask](https://img.shields.io/badge/Backend-Flask-lightgrey.svg)
![Gemini](https://img.shields.io/badge/AI-Gemini%202.5%20Flash-4285F4.svg)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL%2016%20%2B%20pgvector-336791.svg)
![Docker](https://img.shields.io/badge/Deployment-Docker%20Compose-2496ED.svg)

## Tính năng

- Trả lời câu hỏi pháp luật giao thông bằng ngôn ngữ tự nhiên.
- Hiểu câu hỏi nối tiếp và duy trì ngữ cảnh theo từng phiên hội thoại.
- Gemini có thể trò chuyện trực tiếp hoặc tự gọi công cụ `search_similar`.
- Hỗ trợ so sánh nhiều hành vi vi phạm trong một câu hỏi.
- Tự hỏi lại khi câu hỏi chưa rõ phương tiện hoặc hành vi.
- Truy xuất dữ liệu pháp luật thật bằng Vietnamese-SBERT và pgvector.
- Chỉ sử dụng kết quả đạt ngưỡng similarity để kết luận mức phạt.
- Giới hạn số lần gọi công cụ, số lượt lịch sử và số session.
- Giữ tương thích với API hiện tại: `answer`, `matches`, bổ sung `session_id`.

## Công nghệ

| Thành phần | Công nghệ |
|---|---|
| Giao diện | HTML, Tailwind CSS, JavaScript |
| Backend | Python 3.11, Flask, Gunicorn |
| AI điều phối | Google Gemini 2.5 Flash |
| Embedding | `keepitreal/vietnamese-sbert` |
| Tách từ tiếng Việt | underthesea |
| Cơ sở dữ liệu vector | PostgreSQL 16, pgvector |
| Triển khai | Docker Compose, nginx |

## Kiến trúc hệ thống

```text
Người dùng
   |
   v
Frontend HTML/JavaScript
   | POST /api/chat + session_id
   v
Flask Backend
   |
   +-- Gemini API
   |      +-- Phân tích ý định
   |      +-- Trả lời trực tiếp hoặc gọi search_similar
   |
   +-- Công cụ search_similar()
          +-- underthesea word_tokenize
          +-- Vietnamese-SBERT encode
          +-- PostgreSQL/pgvector cosine search
          +-- Keyword boosting và MIN_SIMILARITY
          +-- Trả kết quả thật cho Gemini
   |
   v
Câu trả lời tiếng Việt + danh sách điều luật truy xuất
```

Gemini đóng vai trò não điều phối và tổng hợp. Mọi mức phạt, hình thức xử phạt và căn cứ pháp lý trong câu trả lời về pháp luật đều phải bắt nguồn từ kết quả của `search_similar()`.

## Gemini Function Calling

Backend khai báo công cụ `search_similar(query, top_k)` cho Gemini. Vòng xử lý có các bước:

1. Gửi câu hỏi, lịch sử phiên và danh sách công cụ cho Gemini.
2. Gemini quyết định trả lời trực tiếp hoặc gọi công cụ.
3. Backend kiểm tra tên công cụ và tham số hợp lệ.
4. Backend thực thi truy vấn SBERT/PostgreSQL/pgvector.
5. Chỉ gửi cho Gemini các kết quả đạt `MIN_SIMILARITY`.
6. Backend gửi `functionResponse` trở lại Gemini.
7. Gemini phân tích kết quả và tạo câu trả lời cuối.

Mỗi yêu cầu được giới hạn tối đa 4 function call. Lịch sử được giới hạn 10 lượt và bộ session được giới hạn 500 phiên trong bộ nhớ.

## Nguồn dữ liệu và giới hạn

- Dữ liệu pháp luật được giữ nguyên trong PostgreSQL/pgvector.
- Embedding model hiện tại là `keepitreal/vietnamese-sbert`.
- Hệ thống không tạo dữ liệu luật giả hoặc thay thế database hiện có.
- Không tự thay đổi cấu trúc bảng hoặc embedding model.
- Khi không tìm thấy dữ liệu phù hợp, chatbot thông báo chưa đủ căn cứ.
- Điểm similarity không được trình bày như phần trăm độ chính xác pháp lý.

## Cấu trúc thư mục

```text
.
├── backend/
│   ├── app.py
│   ├── test_agent.py
│   ├── evaluate.py
│   ├── prepare_data.py
│   ├── import_data.py
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html
│   └── Dockerfile
├── db/
│   └── init.sql
├── data/
├── docker-compose.yml
├── .env.example
└── README.md
```

## Cài đặt

### Yêu cầu

- Docker Desktop hoặc Docker Engine
- Docker Compose
- Gemini API key

### 1. Tạo file cấu hình

Trên Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Trên macOS hoặc Linux:

```bash
cp .env.example .env
```

Mở `.env` và cấu hình:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Không commit `.env`. File này đã được loại khỏi Git bằng `.gitignore`.

### 2. Khởi động Docker

```bash
docker compose up --build -d
```

### 3. Nạp dữ liệu pháp luật

Nếu database chưa được nạp dữ liệu:

```bash
docker compose exec backend python import_data.py
```

Chỉ tạo lại embedding khi cần cập nhật dữ liệu từ file DOCX:

```bash
docker compose exec backend python prepare_data.py \
  --docx /app/data/btl_nlp.docx \
  --out /app/du_lieu_luat_sbert.pkl
```

Sau đó nạp lại dữ liệu vào PostgreSQL:

```bash
docker compose exec backend python import_data.py
```

### 4. Truy cập

- Giao diện: http://localhost:8080
- Backend: http://localhost:8000
- Health check: http://localhost:8000/api/health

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
  "answer": "Câu trả lời dựa trên dữ liệu truy xuất...",
  "matches": [],
  "session_id": "session-id"
}
```

Nếu không gửi `session_id`, backend tạo một ID mới và trả lại trong response.

## Kiểm thử

Chạy test agent trong container:

```bash
docker compose exec backend python test_agent.py
```

Chạy đánh giá truy xuất SBERT:

```bash
docker compose exec backend python evaluate.py
```

Các tình huống cần kiểm thử:

- Xin chào và hỏi bot là ai.
- Hỏi mức phạt khi vượt đèn đỏ.
- Hỏi tiếp: người vi phạm chưa đủ 18 tuổi thì sao?
- So sánh vượt đèn đỏ và không đội mũ bảo hiểm.
- Câu hỏi không có dữ liệu trong database.
- Câu hỏi thiếu phương tiện hoặc hành vi.
- Thiếu, sai hoặc hết quota Gemini API.
- Hai session khác nhau không dùng chung lịch sử.

## Biến môi trường

| Biến | Mặc định | Mô tả |
|---|---:|---|
| `POSTGRES_USER` | `chatbot` | Tài khoản PostgreSQL |
| `POSTGRES_PASSWORD` | `chatbot` | Mật khẩu PostgreSQL |
| `POSTGRES_DB` | `luat_db` | Tên database |
| `EMBEDDING_MODEL_NAME` | `keepitreal/vietnamese-sbert` | Model embedding |
| `TOP_K` | `2` | Số kết quả trả về |
| `MIN_SIMILARITY` | `0.45` | Ngưỡng similarity |
| `KEYWORD_BUFF` | `0.28` | Mức cộng điểm theo từ khóa |
| `CANDIDATE_K` | `50` | Số ứng viên lấy từ pgvector |
| `MAX_TOOL_CALLS` | `4` | Giới hạn function call mỗi yêu cầu |
| `MAX_HISTORY_TURNS` | `10` | Giới hạn lượt lịch sử đưa vào Gemini |
| `MAX_SESSIONS` | `500` | Giới hạn session trong bộ nhớ |
| `GEMINI_API_KEY` | bắt buộc | API key Gemini |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model Gemini |

## Lưu ý vận hành

- Không công khai API key trong source code hoặc commit.
- Không hạ `MIN_SIMILARITY` chỉ để chatbot trả lời nhiều câu hơn.
- Không thay embedding model nếu file pkl hiện tại được tạo bằng model khác.
- Lịch sử hiện được lưu trong bộ nhớ backend. Với nhiều instance hoặc restart container, nên dùng Redis hoặc database session trong tương lai.
