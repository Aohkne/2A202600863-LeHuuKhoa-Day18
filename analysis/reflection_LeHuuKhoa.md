# Individual Reflection — Lab 18: Production RAG

**Họ tên:** Lê Hữu Khoa
**MSSV:** 2A202600863
**LLM backend dùng:** NVIDIA NIM (`https://integrate.api.nvidia.com/v1`, model `openai/gpt-oss-120b`) thay cho OpenAI trực tiếp — toàn bộ M4 (RAGAS judge) và M5 (enrichment) đều chạy qua endpoint này.

---

## Phần 1: Mapping bài giảng → code

| Lecture Concept | Module | Hàm cụ thể | Observation |
|----------------|--------|-------------|-------------|
| Semantic chunking (cosine similarity giữa câu) | M1 | `chunk_semantic()` (all-MiniLM-L6-v2, threshold=0.85) | Trên toàn corpus 26 docs: basic (paragraph, 500 char) tạo **51 chunks** (avg 410 ký tự), semantic (threshold 0.5 trong test, 0.85 default) tạo **208 chunks** nhỏ hơn nhiều (avg 99 ký tự, min 6) — threshold thấp tách câu mạnh hơn vì đòi hỏi độ tương đồng cao mới gộp. |
| Parent-child hierarchy | M1 | `chunk_hierarchical()` (parent=2048, child=256) | 26 docs → **11 parents**, **87 children** (avg child 241 ký tự, luôn < parent vì child_size giới hạn cứng 256). Đây là chunking dùng thật trong `pipeline.py` (index child, trả về parent context). |
| Structure-aware (giữ header) | M1 | `chunk_structure_aware()` | 106 chunks theo section, avg 197 ký tự nhưng **max 789** — một số section dài (bảng phân cấp phê duyệt) không bị cắt, đúng mục tiêu "giữ nguyên bảng/list". Nhưng đây cũng là nguyên nhân case #4 trong failure analysis: hierarchical chunking (256 char) lại cắt giữa bảng đó vì pipeline dùng hierarchical, không dùng structure-aware cho mua_sam.md. |
| BM25 (Vietnamese segmentation) + Dense fusion | M2 | `segment_vietnamese()`, `reciprocal_rank_fusion()` | underthesea nối từ ghép bằng `_` (`"nghỉ_phép"`) — phải `replace("_", " ")` thì BM25 tokenize bằng `split()` mới khớp query 2 từ rời. RRF với `k=60` giải quyết vấn đề BM25 và Dense có scale điểm số khác nhau (BM25: TF-IDF-like, có thể >10; Dense: cosine 0-1) — RRF chỉ dùng **rank**, không dùng raw score, nên không cần chuẩn hoá. |
| Cross-encoder reranking | M3 | `CrossEncoderReranker.rerank()` (bge-reranker-v2-m3) | Test với câu hỏi "nghỉ phép": doc đúng được rerank_score **0.99**, hai doc sai chỉ **0.02** và **0.0007** — phân biệt rất rõ so với cosine similarity thông thường (thường chỉ cách nhau 0.1-0.2). Latency: **model load lần đầu ~9.4s** (cold start), các lần sau **~20-50ms/batch** — phải load model 1 lần ở `_load_model()` rồi cache, không load lại mỗi query. |
| RAGAS 4 metrics | M4 | `evaluate_ragas()` | Naive: F=0.71/AR=0.47/CP=0.92/CR=0.74. Production: F=0.77/AR=0.45/CP=0.83/CR=0.78. **Answer Relevancy thấp nhất ở cả 2 baseline** — đào sâu vào bottom-5 thì thấy nhiều case answer ĐÚNG nhưng relevancy vẫn thấp (case #3: answer khớp ground truth 100% nhưng answer_relevancy=0.038) → đây là hạn chế đo lường của metric (sinh câu hỏi ngược từ answer rồi so embedding), không phải lỗi pipeline thật. |
| Contextual embeddings / enrichment | M5 | `_enrich_single_call()` (combined mode, 1 API call/chunk) | 100 chunks enrich trong **584.9s** (~5.85s/chunk, sequential — chưa parallelize). 1/100 chunk enrichment fail với lỗi JSON parse (`Expecting value: line 13 column 16 (char 800)` — model cắt JSON giữa dòng vì max_tokens=800 không đủ cho 1 đoạn dài), pipeline fallback về raw text cho chunk đó đúng như thiết kế (`except Exception` → `return {}`). |

## Phần 2: Khó khăn & giải quyết

**Lỗi #1 — Python 3.14 + RAGAS 0.1.x asyncio không tương thích**
- Exact error: `RuntimeError: There is no current event loop in thread 'MainThread'` (từ `asyncio.as_completed()` trong `ragas/executor.py:38`).
- Debug: `raise_exceptions=True` để thấy traceback thật (mặc định `evaluate_ragas()` nuốt exception, trả về toàn 0.0 — phải tạm bypass try/except để thấy lỗi gốc). Lần fix đầu (pre-set event loop bằng `asyncio.set_event_loop()`) **tạo deadlock mới** (process treo, CPU gần 0%) vì futures bind vào loop cũ còn `asyncio.run()` luôn tạo loop mới — không hề liên quan.
- Cách giải quyết: monkeypatch `Executor.results()` trong `m4_eval.py` để di chuyển lệnh gọi `asyncio.as_completed()` vào **trong** coroutine mà `asyncio.run()` thực thi, để nó dùng đúng loop đang chạy thay vì loop "current" bị tạo riêng. Đây là vấn đề tương thích ngược của thư viện `ragas` 0.1.x với Python mới hơn 3.11 mà README cảnh báo, chỉ là tôi gặp lỗi khác (deadlock) trước khi tìm ra lỗi đúng (RuntimeError).
- Kiến thức thiếu → bổ sung: chưa hiểu rõ `asyncio.as_completed()` cần loop "current" tại thời điểm construct future, không phải tại thời điểm await — phải đọc CPython source `asyncio/tasks.py` để xác nhận.

**Lỗi #2 — Sai tên model trên NVIDIA NIM**
- Exact error: `404 page not found` khi gọi `model="gpt-oss-120b"`.
- Debug: test trực tiếp bằng `curl` tới endpoint trước khi tích hợp vào code, tránh debug mù trong code Python.
- Cách giải quyết: NVIDIA NIM catalog yêu cầu prefix namespace — đúng phải là `model="openai/gpt-oss-120b"`.

**Lỗi #3 — Answer bị truncate giữa câu (case #5 trong failure analysis)**
- Exact symptom: answer trả về `"...là 200.000."` thay vì `"200.000.000 VNĐ/năm"`.
- Root cause: `gpt-oss-120b` là reasoning model, tiêu hao một phần `max_tokens` cho `reasoning_content` trước khi sinh `content` — với `max_tokens=500` (đặt trong `pipeline.run_query()`), model hết token budget giữa câu trả lời.
- Cách giải quyết (đề xuất, đã ghi vào failure_analysis.md): tăng `max_tokens` lên 800-1000 cho các bước sinh câu trả lời cuối cùng khi dùng reasoning model.

## Phần 3: Action Plan cho project

```markdown
## Project: [RAG nội bộ doanh nghiệp — điền tên project cụ thể của bạn]

### Hiện tại
- RAG pipeline hiện tại: chunking cơ bản theo đoạn văn + dense-only search, chưa có rerank/enrichment (tương tự "naive baseline" trong lab này).
- Known issues: answer_relevancy thấp với câu trả lời ngắn/trực tiếp (do cách đo của RAGAS, không phải lỗi thật); context_precision có thể giảm khi thêm hybrid search nếu không kiểm soát top-k trước rerank; bảng/danh sách phân cấp trong tài liệu dễ bị cắt sai nếu chunking không table-aware.

### Plan áp dụng
1. [x] Chunking strategy: **Hierarchical (parent 2048 / child 256)** làm baseline cho hầu hết tài liệu — retrieve chính xác ở child, trả context đầy đủ ở parent. Bổ sung rule riêng cho section chứa bảng/danh sách phân cấp (không chunk giữa bảng) — học từ case #4 thất bại trong lab.
2. [x] Search: **Hybrid BM25 + Dense qua RRF** — vì corpus tiếng Việt có nhiều thuật ngữ chính xác (số tiền, mốc thời gian) mà BM25 bắt tốt hơn dense thuần, nhưng dense cần cho câu hỏi diễn đạt khác wording. Đo được trong lab: production context_recall (0.78) > naive dense-only (0.74).
3. [x] Reranking: **Có**, dùng `bge-reranker-v2-m3` qua `sentence_transformers.CrossEncoder` (không dùng FlagEmbedding — không tương thích transformers>=5.0). Tăng `RERANK_TOP_K` từ 3 lên 5 để giảm rủi ro mất ý quan trọng như case #2.
4. [ ] Evaluation: **RAGAS 4 metrics** làm thước đo chính, nhưng luôn đọc raw answer của bottom-N thất bại thay vì tin tuyệt đối vào worst_metric — lab cho thấy 2/5 case bottom-5 có worst_metric chẩn đoán sai root cause thật (case #2 và #5).
5. [ ] Enrichment: **Combined single-call mode** (`_enrich_single_call`, 1 API call/chunk) để tiết kiệm chi phí — nhưng cần tăng `max_tokens` (800+) và xử lý JSON parse fail gracefully (đã có pattern fallback từ lab này).

### Timeline
- Tuần 1: Migrate chunking sang hierarchical + table-aware rule cho bảng/danh sách.
- Tuần 2: Thêm hybrid search (BM25 + Dense + RRF) và reranker, đo lại RAGAS baseline trước/sau.
- Tuần 3: Thêm enrichment (combined mode) cho corpus, review chi phí API thực tế trước khi bật production.
- Tuần 4: Failure analysis định kỳ trên bottom-N mỗi lần thay đổi pipeline, không chỉ chạy 1 lần.
```
