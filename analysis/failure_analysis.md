# Failure Analysis — Lab 18: Production RAG

**Học viên:** Lê Hữu Khoa (2A202600863) · Bài tập cá nhân
**LLM backend:** NVIDIA NIM — `openai/gpt-oss-120b` (thay cho OpenAI)

---

## RAGAS Scores

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 0.7071 | 0.7721 | +0.0650 |
| Answer Relevancy | 0.4730 | 0.4470 | −0.0260 |
| Context Precision | 0.9167 | 0.8333 | −0.0834 |
| Context Recall | 0.7417 | 0.7833 | +0.0416 |

Production thắng ở Faithfulness và Context Recall (hybrid search + rerank tìm đủ context hơn), nhưng thua Naive ở Context Precision và Answer Relevancy — phân tích bên dưới giải thích tại sao "thêm component" không tự động thắng mọi metric.

## Bottom-5 Failures

### #1 — avg 0.403, worst: context_precision (0.000)
- **Question:** Nhân viên được tài trợ khóa học 25 triệu, nghỉ việc sau 8 tháng hoàn thành khóa học. Phải hoàn trả bao nhiêu?
- **Expected:** Phải hoàn trả 100% chi phí = 25.000.000 VNĐ (nghỉ trước hạn cam kết 1 năm).
- **Got:** "...nếu nhân viên nghỉ việc trước khi hoàn thành 1 năm... phải hoàn trả 100% chi phí... 25.000.000 VNĐ (toàn bộ chi phí đã tài trợ)." → **Answer thực ra ĐÚNG.**
- **Error Tree:** Output đúng? **Có** → Context đúng? Có nhưng **lẫn nhiều chunk không liên quan** (chunk_size hierarchical child=256 cắt nhỏ, hybrid trả về top-20 rồi mới rerank top-3, một số chunk về "chi phí tài trợ tối đa 30tr" hoặc mục khác bị lọt vào) → Root cause: **retrieval over-fetches** trước khi rerank.
- **Diagnosis:** Too many irrelevant chunks (context_precision đo đúng từng chunk có liên quan hay không — answer đúng không cứu được precision nếu LLM phải "lọc" qua nhiều noise).
- **Suggested fix:** Giảm `BM25_TOP_K`/`DENSE_TOP_K` trước rerank, hoặc thêm metadata filter theo `category` trước khi hybrid search.

### #2 — avg 0.506, worst: faithfulness (0.333)
- **Question:** Nếu cần mua một chiếc laptop 30 triệu cho nhân viên mới, ai phê duyệt và cần gì từ phòng CNTT?
- **Expected:** Director phê duyệt (5-50tr) + xác nhận cấu hình từ CNTT + **đính kèm ≥3 báo giá** (vì >10tr).
- **Got:** Director phê duyệt + xác nhận CNTT — nhưng **thiếu hoàn toàn yêu cầu "3 báo giá"**.
- **Error Tree:** Output đúng? **Sai một phần (thiếu ý)** → Context đúng? **Không đủ** — chunk chứa điều khoản "3 báo giá" không được retrieve → Query OK? Có, nhưng top-3 sau rerank không phủ hết toàn bộ quy trình mua sắm (nằm ở section khác trong `mua_sam.md`) → Root cause: **retrieval/recall gap**, không phải LLM bịa.
- **Diagnosis:** Diagnostic Tree gắn nhãn "LLM hallucinating" (faithfulness thấp nhất) nhưng thực tế root cause gần với **context_recall** hơn — đây là điểm cần lưu ý: worst_metric không luôn map đúng root cause, phải đọc context thực tế.
- **Suggested fix:** Tăng `RERANK_TOP_K` từ 3 → 5, hoặc structure-aware chunk theo cả section "Quy trình mua sắm" thay vì hierarchical cắt cứng 256 ký tự.

### #3 — avg 0.526, worst: answer_relevancy (0.038)
- **Question:** Nhân viên thử việc có được nghỉ phép năm không?
- **Expected:** KHÔNG, phải xin nghỉ không lương được trưởng phòng phê duyệt.
- **Got:** "Không. Theo quy định, nhân viên đang trong thời gian thử việc không được hưởng ngày phép năm; nếu cần nghỉ việc riêng họ phải xin nghỉ không lương và được trưởng phòng phê duyệt." → **Answer gần như khớp 100% với ground truth.**
- **Error Tree:** Output đúng? **Có, rất đúng** → Context đúng? Có → Root cause: **không phải lỗi pipeline** mà là lỗi đo lường — `answer_relevancy` tạo câu hỏi giả định ngược từ answer rồi so cosine similarity với câu hỏi gốc; answer ngắn/đi thẳng vào "Không" khiến câu hỏi sinh ngược lệch hướng so với câu hỏi gốc.
- **Diagnosis:** False positive của metric, không phải failure thật.
- **Suggested fix:** Không sửa pipeline; nếu muốn answer_relevancy ổn định hơn, có thể prompt LLM answer lặp lại 1 phần câu hỏi trong câu trả lời đầu tiên (giúp embedding similarity cao hơn) — đánh đổi với văn phong tự nhiên.

### #4 — avg 0.540, worst: faithfulness (0.000)
- **Question:** Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt?
- **Expected:** Trên 50.000.000 VNĐ → chỉ cần Tổng Giám đốc (CEO) phê duyệt.
- **Got:** "...cần phê duyệt của Tổng Giám đốc (CEO)... Từ 5.000.000 VNĐ trở lên: cần thêm phê duyệt của Kế toán trưởng... cần **hai cấp phê duyệt**: CEO và Kế toán trưởng."
- **Error Tree:** Output sai? **Có** — thêm yêu cầu "Kế toán trưởng" không có trong ground truth → Context đúng? Câu chữ "Từ 5tr trở lên cần thêm phê duyệt Kế toán trưởng" **có thật trong context** (không bịa) → Root cause: bảng phân cấp phê duyệt trong `mua_sam.md` bị **structure-aware chunking cắt rời** khỏi ngữ cảnh "ngưỡng cao hơn thì áp dụng thay thế ngưỡng thấp", khiến LLM hiểu nhầm các điều kiện **cộng dồn** thay vì **thay thế**.
- **Diagnosis:** Faithfulness thấp ở đây thực chất do **chunking làm mất quan hệ ngữ nghĩa giữa các dòng trong bảng phân cấp** — LLM trung thành với context nhưng context đã bị tách sai.
- **Suggested fix:** Giữ nguyên bảng/danh sách phân cấp phê duyệt trong 1 chunk duy nhất (không chunk giữa bảng); cân nhắc table-aware chunking riêng cho các bảng markdown.

### #5 — avg 0.548, worst: context_precision (0.000)
- **Question:** Bảo hiểm sức khỏe PVI có hạn mức bao nhiêu cho nhân viên?
- **Expected:** 200.000.000 VNĐ/năm, gồm nội trú, ngoại trú và nha khoa.
- **Got:** "**Hạn mức bảo hiểm sức khỏe PVI cho nhân viên là 200.000.**" → **Câu trả lời bị CẮT CỤT giữa số** (200.000 thay vì 200.000.000 VNĐ/năm).
- **Error Tree:** Output đúng? **Không — bị truncate** → Context đúng? Đúng, context chứa đủ "200.000.000 VNĐ/năm" → Query OK? Có → Root cause: **`max_tokens=500` trong `run_query()` không đủ cho model reasoning (`openai/gpt-oss-120b`)** — model tiêu phần lớn token budget cho reasoning trước khi sinh answer, answer bị cắt giữa câu.
- **Diagnosis:** Generation bug, không liên quan retrieval (mặc dù worst_metric báo context_precision — một lần nữa minh chứng Diagnostic Tree chỉ là heuristic, cần xem raw answer để chẩn đoán đúng).
- **Suggested fix:** Tăng `max_tokens` lên 800–1000 cho các model reasoning, hoặc set `reasoning_effort="low"`/tắt reasoning nếu NVIDIA NIM endpoint hỗ trợ, để dành token budget cho phần trả lời cuối.

## Case Study (Error Tree walkthrough chi tiết)

**Question chọn phân tích:** #4 — "Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt?"

1. **Output đúng?** Không — answer liệt kê thêm "Kế toán trưởng" không có trong ground truth.
2. **Context đúng?** Có — câu "Từ 5.000.000 VNĐ trở lên: cần thêm phê duyệt Kế toán trưởng" tồn tại thật trong `mua_sam.md`, không phải LLM bịa.
3. **Query rewrite OK?** Có — query rõ ràng, retrieval lấy đúng đoạn về ngưỡng phê duyệt.
4. **Fix ở bước:** Chunking (M1) — bảng phân cấp phê duyệt (5tr / 10tr / 50tr) bị cắt rời từng dòng, mất quan hệ "ngưỡng cao hơn áp dụng thay thế ngưỡng thấp hơn". Đây là lỗi **representation**, không phải lỗi retrieval hay generation.

**Nếu có thêm 1 giờ, sẽ optimize:**
- Viết 1 chunking rule riêng cho bảng/danh sách phân cấp (giữ nguyên cả bảng trong 1 chunk, không split theo header/đoạn).
- Tăng `max_tokens` answer generation lên 800+ để tránh truncation như case #5.
- Thêm bước "retrieve nhiều, rerank chặt" (tăng top-k trước rerank, giữ top-k sau rerank nhỏ) để cải thiện context_precision mà không hại recall.
