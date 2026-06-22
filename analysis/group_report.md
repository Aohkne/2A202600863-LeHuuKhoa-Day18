# Lab Report — Lab 18: Production RAG

**Học viên:** Lê Hữu Khoa (2A202600863) — bài tập cá nhân
**Ngày:** 2026-06-22
**LLM backend:** NVIDIA NIM (`openai/gpt-oss-120b`) thay cho OpenAI

## Modules & Tests

| Module | Hoàn thành | Tests pass |
|--------|-----------|-----------|
| M1: Chunking | ☑ | 13/13 |
| M2: Hybrid Search | ☑ | 5/5 |
| M3: Reranking | ☑ | 5/5 |
| M4: Evaluation | ☑ | 4/4 |
| M5: Enrichment | ☑ | 10/10 |
| **Tổng** | | **37/37** |

## Kết quả RAGAS

| Metric | Naive | Production | Δ |
|--------|-------|-----------|---|
| Faithfulness | 0.7071 | 0.7721 | +0.0650 |
| Answer Relevancy | 0.4730 | 0.4470 | −0.0260 |
| Context Precision | 0.9167 | 0.8333 | −0.0834 |
| Context Recall | 0.7417 | 0.7833 | +0.0416 |

## Key Findings

1. **Biggest improvement:** Faithfulness (+0.065) và Context Recall (+0.042) — hybrid search (BM25 + Dense + RRF) tìm được nhiều context liên quan hơn dense-only, giúp LLM trả lời đúng và bám sát nguồn hơn.
2. **Biggest challenge:** Context Precision giảm (−0.083) khi thêm hybrid search — retrieve top-20 từ 2 nguồn (BM25 + Dense) rồi mới rerank xuống top-3 đưa vào nhiều chunk nhiễu hơn so với dense-only top-3 trực tiếp của naive baseline. Rerank giúp nhưng chưa triệt tiêu hết noise.
3. **Surprise finding:** 2/5 case trong bottom-5 thất bại có `worst_metric` (Diagnostic Tree) **chẩn đoán sai root cause thật** — case "55 triệu phê duyệt" bị gắn nhãn faithfulness thấp (nghi LLM hallucinate) nhưng thực ra do chunking cắt rời bảng phân cấp; case "bảo hiểm PVI" bị gắn context_precision thấp nhưng nguyên nhân thật là answer bị **truncate vì max_tokens** không đủ cho reasoning model. Bài học: luôn đọc raw answer/context của failures, không tin tuyệt đối vào metric thấp nhất.

## Presentation Notes

1. **RAGAS scores (naive vs production):** Production thắng 2/4 metrics (Faithfulness, Context Recall), thua 2/4 (Answer Relevancy, Context Precision) — minh chứng "thêm component không tự động thắng mọi metric", phải đánh đổi precision/recall khi mở rộng retrieval.
2. **Biggest win — module nào, tại sao:** M2 Hybrid Search — RRF kết hợp BM25 (bắt số liệu/thuật ngữ chính xác tiếng Việt) với Dense (bắt ngữ nghĩa) giải quyết được các câu hỏi numeric/lookup mà dense-only của naive baseline có thể bỏ sót.
3. **Case study — 1 failure, Error Tree:** Xem `analysis/failure_analysis.md` case #4 (mua thiết bị 55 triệu) — root cause là chunking cắt rời bảng phân cấp phê duyệt, không phải lỗi LLM hay retrieval.
4. **Next optimization nếu có thêm 1 giờ:** Table-aware chunking cho các bảng/danh sách phân cấp; tăng `RERANK_TOP_K` 3→5; tăng `max_tokens` answer generation lên 800+ để tránh truncation với reasoning model.
