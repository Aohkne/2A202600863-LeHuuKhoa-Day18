# Lab Report — Lab 18: Production RAG

**Học viên:** Lê Hữu Khoa (2A202600863) — bài tập cá nhân
**Ngày:** 2026-08-06 (lần chạy chấm điểm cuối; phát triển ban đầu 2026-06-22 với NVIDIA NIM)
**LLM backend (lần chạy chính thức):** OpenAI `gpt-4o-mini` — `config.py` đọc backend từ `.env` (`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL`), tương thích cả NVIDIA NIM lẫn OpenAI trực tiếp.

## Modules & Tests

| Module | Hoàn thành | Tests pass |
|--------|-----------|-----------|
| M1: Chunking | ☑ | 13/13 |
| M2: Hybrid Search | ☑ | 5/5 |
| M3: Reranking | ☑ | 5/5 |
| M4: Evaluation | ☑ | 4/4 |
| M5: Enrichment | ☑ | 10/10 |
| **Tổng** | | **37/37** |

## Kết quả RAGAS (20 câu, `reports/ragas_report.json`)

| Metric | Naive | Production | Δ |
|--------|-------|-----------|---|
| Faithfulness | 0.8433 | 0.6375 | −0.2058 |
| Answer Relevancy | 0.2405 | 0.1655 | −0.0750 |
| Context Precision | 0.9250 | 0.9583 | +0.0333 |
| Context Recall | 0.9250 | 0.7667 | −0.1583 |

## Key Findings

1. **Biggest improvement:** Context Precision (+0.033) — rerank top-20→top-3 (`bge-reranker-v2-m3`) thực sự lọc được chunk liên quan nhất trong số các chunk trả về.
2. **Biggest challenge:** Production thua naive ở 3/4 metric, đặc biệt Faithfulness (−0.206) và Context Recall (−0.158). Điều tra bottom-5 (rebuild lại pipeline, xem trực tiếp context/answer thật — xem `analysis/failure_analysis.md`) cho thấy root cause chính là **`chunk_hierarchical()` cắt cứng theo 256 ký tự**, gây ra 2 lỗi cụ thể: (a) cắt cụt đầu/giữa câu (case #3: answer đúng 100% nhưng RAGAS faithfulness chấm 0 vì context chứng minh bị cụt chữ), (b) cắt giữa bảng markdown khiến dòng quan trọng nhất bị rơi ra ngoài chunk (case #5: bảng thẩm quyền phê duyệt mất dòng "Trên 50tr → CEO"). Case #5 còn lộ thêm lỗi thứ 2: hybrid search trộn nhầm chunk từ `tam_ung.md` (chính sách khác) vào vì trùng cụm từ "5.000.000 VNĐ ... phê duyệt".
3. **Surprise finding:** Đổi LLM backend (gpt-oss-120b → gpt-4o-mini) **đảo ngược kết luận** — với gpt-oss-120b, production từng thắng Faithfulness và Context Recall; với gpt-4o-mini, production thua cả hai. gpt-4o-mini bảo thủ hơn: gặp context mâu thuẫn (2 phiên bản chính sách mật khẩu, case #2) hoặc chỉ có câu khẳng định dạng positive (case #4) thì trả lời "Không tìm thấy" thay vì suy luận. Bài học: so sánh kiến trúc RAG chỉ đáng tin khi cố định cùng 1 LLM judge/generator.
4. Thêm nữa: 3/5 case bottom-5 có `worst_metric` từ Diagnostic Tree **không phản ánh đúng root cause** (bị gắn "faithfulness thấp" nhưng thực chất là recall gap, chunk-cut artifact, hoặc giới hạn suy luận của prompt) — không nên tin tuyệt đối vào metric thấp nhất, luôn đọc raw context/answer.

## Presentation Notes

1. **RAGAS scores (naive vs production):** Production chỉ thắng 1/4 metric (Context Precision), thua 3/4 — minh chứng rõ ràng "thêm component (hybrid search, rerank, enrichment) không tự động thắng", nhất là khi chunking nền tảng có bug (cắt cứng theo ký tự).
2. **Biggest win — module nào, tại sao:** M3 Reranking — `bge-reranker-v2-m3` là module duy nhất cải thiện metric (context_precision), vì nó lọc đúng nhất trong số các chunk có sẵn, không phụ thuộc chất lượng chunk đầu vào.
3. **Case study — 1 failure, Error Tree:** Xem `analysis/failure_analysis.md` case #5 (mua thiết bị 55 triệu) — lỗi kép: bảng phân cấp phê duyệt bị cắt mất dòng quan trọng (M1) + hybrid search trộn nhầm tài liệu tạm ứng vào (M2).
4. **Next optimization nếu có thêm 1 giờ:** Sửa `chunk_hierarchical()` cắt theo ranh giới câu thay vì index thô; table-aware chunking (giữ nguyên bảng markdown trong 1 chunk); thêm metadata category filter trước khi merge RRF để tránh trộn nhầm tài liệu.
