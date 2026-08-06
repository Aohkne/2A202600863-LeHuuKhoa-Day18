# Individual Reflection — Lab 18: Production RAG

**Họ tên:** Lê Hữu Khoa
**MSSV:** 2A202600863
**LLM backend:** Ban đầu phát triển/test với NVIDIA NIM (`openai/gpt-oss-120b`), lần chạy cuối để nộp bài chuyển sang **OpenAI `gpt-4o-mini`** trực tiếp — `config.py` chỉ đọc `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` từ `.env` nên đổi backend không cần sửa 1 dòng code nào ở M4/M5/pipeline. Việc đổi model giữa 2 lần chạy vô tình tạo ra một quan sát thú vị (xem cuối Phần 1).

---

## Phần 1: Mapping bài giảng → code

| Lecture Concept | Module | Hàm cụ thể | Observation |
|----------------|--------|-------------|-------------|
| Semantic chunking (cosine similarity giữa câu) | M1 | `chunk_semantic()` (all-MiniLM-L6-v2, threshold=0.85) | Trên toàn corpus 26 docs: basic (paragraph, 500 char) tạo **51 chunks** (avg 410 ký tự), semantic (threshold 0.5 trong test, 0.85 default) tạo **208 chunks** nhỏ hơn nhiều (avg 99 ký tự, min 6) — threshold thấp tách câu mạnh hơn vì đòi hỏi độ tương đồng cao mới gộp. |
| Parent-child hierarchy | M1 | `chunk_hierarchical()` (parent=2048, child=256) | 26 docs → **11 parents**, **87 children** (avg child 241 ký tự, luôn < parent vì child_size giới hạn cứng 256). Đây là chunking dùng thật trong `pipeline.py` (index child, trả về parent context). |
| Structure-aware (giữ header) | M1 | `chunk_structure_aware()` | 106 chunks theo section, avg 197 ký tự nhưng **max 789** — một số section dài (bảng phân cấp phê duyệt) không bị cắt, đúng mục tiêu "giữ nguyên bảng/list". Nhưng đây cũng là nguyên nhân case #4 trong failure analysis: hierarchical chunking (256 char) lại cắt giữa bảng đó vì pipeline dùng hierarchical, không dùng structure-aware cho mua_sam.md. |
| BM25 (Vietnamese segmentation) + Dense fusion | M2 | `segment_vietnamese()`, `reciprocal_rank_fusion()` | underthesea nối từ ghép bằng `_` (`"nghỉ_phép"`) — phải `replace("_", " ")` thì BM25 tokenize bằng `split()` mới khớp query 2 từ rời. RRF với `k=60` giải quyết vấn đề BM25 và Dense có scale điểm số khác nhau (BM25: TF-IDF-like, có thể >10; Dense: cosine 0-1) — RRF chỉ dùng **rank**, không dùng raw score, nên không cần chuẩn hoá. |
| Cross-encoder reranking | M3 | `CrossEncoderReranker.rerank()` (bge-reranker-v2-m3) | Test với câu hỏi "nghỉ phép": doc đúng được rerank_score **0.99**, hai doc sai chỉ **0.02** và **0.0007** — phân biệt rất rõ so với cosine similarity thông thường (thường chỉ cách nhau 0.1-0.2). Latency: **model load lần đầu ~9.4s** (cold start), các lần sau **~20-50ms/batch** — phải load model 1 lần ở `_load_model()` rồi cache, không load lại mỗi query. |
| RAGAS 4 metrics | M4 | `evaluate_ragas()` | **Lần chạy chính thức (gpt-4o-mini, 20 câu):** Naive F=0.8433/AR=0.2405/CP=0.9250/CR=0.9250. Production F=0.6375/AR=0.1655/CP=0.9583/CR=0.7667. Production chỉ thắng 1/4 metric (Context Precision) — điều tra bottom-5 (xem `failure_analysis.md`) cho thấy nguyên nhân chính là `chunk_hierarchical()` cắt cứng theo ký tự làm cụt câu và cắt giữa bảng markdown, không phải lỗi thuật toán RRF/rerank. |
| Contextual embeddings / enrichment | M5 | `_enrich_single_call()` (combined mode, 1 API call/chunk) | 100 chunks enrich trong **375.9s** (~3.76s/chunk, sequential — chưa parallelize) với gpt-4o-mini. Ở lần thử nghiệm trước với gpt-oss-120b (120B reasoning model) mất ~5.85s/chunk — model nhỏ hơn nhưng nhanh hơn đáng kể cho tác vụ enrichment đơn giản (extract JSON), không cần model reasoning lớn cho việc này. |

**Quan sát thêm — đổi LLM backend làm thay đổi profile RAGAS rõ rệt, thậm chí đổi chiều kết luận:** Ở lần thử nghiệm trước với `gpt-oss-120b` (NVIDIA NIM): Naive F=0.7071/CR=0.7417, Production F=0.7721/CR=0.7833 — Production thắng cả Faithfulness lẫn Context Recall. Ở lần chạy chính thức với `gpt-4o-mini` (OpenAI): Naive F=0.8433/CR=0.9250, Production F=0.6375/CR=0.7667 — **Production thua cả 2 metric đó**. Cùng 1 pipeline, cùng 1 test set, chỉ đổi model mà kết luận "production tốt hơn naive" đảo ngược hoàn toàn. Nguyên nhân: `gpt-4o-mini` trả lời "Không tìm thấy" bảo thủ hơn khi context có mâu thuẫn/bị cắt cụt (case #2, #3, #4 trong failure analysis), và corpus nhỏ (26 doc) khiến naive baseline (chunk to, mạch lạc) vốn đã gần như bão hoà retrieval — thêm hybrid+rerank+chunk nhỏ chỉ làm tăng rủi ro cắt vỡ câu/bảng mà lợi ích chưa bù được. Bài học quan trọng nhất của lab: **RAGAS score không chỉ phản ánh chất lượng retrieval, mà phụ thuộc nặng vào "tính cách" của LLM answer-generator lẫn quy mô corpus** — không thể kết luận "kiến trúc phức tạp hơn luôn thắng" mà không kiểm tra lại trên chính model/dữ liệu thật sẽ dùng production.

## Phần 2: Khó khăn & giải quyết

*(Lỗi #2 và #3 xảy ra trong giai đoạn phát triển ban đầu khi còn dùng NVIDIA NIM; lần chạy chấm điểm cuối dùng OpenAI `gpt-4o-mini` nên không còn gặp lại 2 lỗi đó, nhưng vẫn giữ lại vì là bài học thật đã tốn thời gian debug.)*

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
- Known issues: chunking cắt cứng theo số ký tự dễ cắt cụt câu và cắt giữa bảng markdown — lab này chứng minh đây không phải lỗi lý thuyết mà là root cause thật khiến 4/5 case bottom-5 sai (xem `failure_analysis.md`); corpus nhỏ/thuật ngữ trùng lặp giữa nhiều tài liệu (vd "5.000.000 VNĐ ... phê duyệt" xuất hiện ở cả chính sách mua sắm lẫn tạm ứng) dễ khiến hybrid search trộn nhầm ngữ cảnh giữa 2 tài liệu không liên quan.

### Plan áp dụng
1. [x] Chunking strategy: **Hierarchical (parent 2048 / child 256)** nhưng phải sửa để cắt theo ranh giới câu (không cắt cứng theo index như `ptext[i:i+child_size]` hiện tại), và thêm rule tách atomic cho block bảng markdown trước khi hierarchical-split phần còn lại — bài học trực tiếp từ case #3 (câu bị cụt đầu) và #5 (bảng bị cắt mất dòng quan trọng) trong lab.
2. [x] Search: **Hybrid BM25 + Dense qua RRF**, nhưng cần thêm bước lọc/boost theo `metadata.category` (rút ra từ câu hỏi hoặc M5 auto-metadata) trước khi merge — lab cho thấy RRF thuần theo rank không đủ để tránh trộn nhầm 2 tài liệu có từ vựng giống nhau (case #5: lẫn `mua_sam.md` với `tam_ung.md`). Không mặc định coi "thêm hybrid+rerank luôn thắng dense-only" — với corpus nhỏ (~26 doc) cần benchmark lại trên RAGAS thật vì lab này đo được production **thua** naive ở Faithfulness (−0.21) và Context Recall (−0.16), chỉ thắng Context Precision (+0.03).
3. [x] Reranking: **Có**, dùng `bge-reranker-v2-m3` qua `sentence_transformers.CrossEncoder` (không dùng FlagEmbedding — không tương thích transformers>=5.0). Tăng `RERANK_TOP_K` từ 3 lên 5 để giảm rủi ro mất ý quan trọng như case #1.
4. [ ] Evaluation: **RAGAS 4 metrics** làm thước đo chính, nhưng luôn đọc raw answer + raw context của bottom-N thất bại thay vì tin tuyệt đối vào worst_metric — lab cho thấy 3/5 case bottom-5 có worst_metric ("faithfulness") không phản ánh đúng root cause thật (case #1: thực chất thiếu recall; case #3: answer đúng 100% nhưng context bị cụt khiến judge không verify được; case #4: giới hạn suy luận của prompt strict-quote, không phải hallucination).
5. [ ] Enrichment: **Combined single-call mode** (`_enrich_single_call`, 1 API call/chunk) để tiết kiệm chi phí — nhưng cần benchmark xem context-prepend của enrichment có thực sự cải thiện retrieval hay chỉ làm loãng chunk vốn đã nhỏ (256 ký tự); test trên model rẻ (gpt-4o-mini) trước khi cam kết dùng model reasoning lớn cho production.

### Timeline
- Tuần 1: Migrate chunking sang hierarchical + table-aware rule cho bảng/danh sách.
- Tuần 2: Thêm hybrid search (BM25 + Dense + RRF) và reranker, đo lại RAGAS baseline trước/sau.
- Tuần 3: Thêm enrichment (combined mode) cho corpus, review chi phí API thực tế trước khi bật production.
- Tuần 4: Failure analysis định kỳ trên bottom-N mỗi lần thay đổi pipeline, không chỉ chạy 1 lần.
```
