# Failure Analysis — Lab 18: Production RAG

**Học viên:** Lê Hữu Khoa (2A202600863) · Bài tập cá nhân
**LLM backend (lần chạy chấm điểm cuối):** OpenAI `gpt-4o-mini` (`config.py` đọc `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL` từ `.env`, ban đầu code được phát triển và test với NVIDIA NIM `openai/gpt-oss-120b` — chỉ cần đổi 3 biến env để chuyển backend, không đụng code).

---

## RAGAS Scores (20 câu, `reports/ragas_report.json` + `reports/naive_baseline_report.json`)

| Metric | Naive Baseline | Production | Δ |
|--------|---------------|------------|---|
| Faithfulness | 0.8433 | 0.6375 | **−0.2058** |
| Answer Relevancy | 0.2405 | 0.1655 | −0.0750 |
| Context Precision | 0.9250 | 0.9583 | +0.0333 |
| Context Recall | 0.9250 | 0.7667 | **−0.1583** |

**Kết quả bất ngờ so với kỳ vọng "production luôn thắng naive":** Production chỉ thắng đúng 1/4 metric (Context Precision). Điều tra bottom-5 bên dưới cho thấy nguyên nhân không nằm ở logic thuật toán (RRF, rerank đều hoạt động đúng theo test), mà ở **kích thước chunk quá nhỏ (hierarchical child=256 ký tự)** kết hợp với **corpus 26 tài liệu có nhiều đoạn văn bản na ná nhau về từ vựng** (nhiều file cùng nói về "phê duyệt", "5.000.000 VNĐ", "thâm niên"...). Với naive baseline, mỗi câu trả lời được cấp nguyên 1 đoạn paragraph mạch lạc (chunk_basic, trung bình dài hơn) nên LLM ít bị nhiễu hơn — bài học chính: **thêm component (hybrid search, rerank, enrichment) không tự động thắng nếu chunking nền tảng bị vỡ.**

Toàn bộ context/answer dưới đây được trích xuất lại trực tiếp từ pipeline thật (rebuild BM25 index + tái sử dụng Qdrant collection `lab18_production` đã enrich, gọi lại `run_query()`), không phải suy đoán.

## Bottom-5 Failures

### #1 — avg 0.417, worst: faithfulness (0.000)
- **Question:** Khi phát hiện malware trên máy, nhân viên có nên tự xử lý không?
- **Expected:** KHÔNG được tự xử lý — phải báo cáo trong vòng **1 giờ** qua helpdesk@cty.vn/hotline CNTT; tự ý xử lý bị coi là vi phạm nghiêm trọng.
- **Got:** "Nhân viên không nên tự xử lý malware mà không có sự hướng dẫn của đội CNTT." — **hướng đúng nhưng thiếu 2 chi tiết bắt buộc:** thời hạn báo cáo (1 giờ) và mức độ vi phạm.
- **Context thực tế (3 chunk sau rerank):** chunk 1 có "hotline CNTT nội bộ... Tuyệt đối không tự ý xử lý malware"; chunk 2 nói về hậu quả kỷ luật; chunk 3 là bảng SLA theo mức độ nghiêm trọng (Nghiêm trọng/Trung bình/Thấp) — **câu "báo cáo trong vòng 1 giờ" nằm ở một câu khác trong `bao_mat_su_co.md` không lọt vào top-3 sau rerank.**
- **Error Tree:** Output đúng? Đúng một phần (thiếu ý) → Context đúng? Có nhưng **thiếu 1 câu quan trọng (SLA báo cáo)** → Root cause: **context_recall gap**, không phải LLM bịa — nhưng Diagnostic Tree vẫn gắn nhãn "faithfulness/hallucinating" vì đó là metric thấp nhất, một lần nữa cho thấy worst_metric chỉ là heuristic.
- **Suggested fix:** Tăng `RERANK_TOP_K` (3→5) hoặc gộp cả bảng SLA + quy tắc báo cáo vào cùng 1 chunk (table-aware chunking cho `bao_mat_su_co.md`).

### #2 — avg 0.458, worst: faithfulness (0.000)
- **Question:** Bao lâu phải đổi mật khẩu một lần?
- **Expected:** 120 ngày (chính sách v2.0 hiện hành); 90 ngày là chính sách v1 **đã bị thay thế**.
- **Got:** "Không tìm thấy."
- **Context thực tế:** chunk 1 nói rõ "**mỗi 120 ngày**" (v2.0), chunk 2 nói "**mỗi 90 ngày**" (v1, `mat_khau_v1.md`), chunk 3 nói rõ "...đã được thay thế bởi Chính sách mật khẩu v2.0 từ 01/07/2024". **Retrieval thực ra lấy đủ cả 3 mảnh cần thiết để suy luận đúng** (kể cả câu disambiguation).
- **Error Tree:** Output đúng? Không (từ chối trả lời) → Context đúng? **Đủ, đúng, có cả câu giải thích version nào hiện hành** → Root cause: đây là **lỗi generation**, không phải retrieval — gpt-4o-mini gặp 2 con số mâu thuẫn (90 vs 120) trong cùng context và chọn an toàn "Không tìm thấy" thay vì áp dụng logic "v2.0 thay thế v1 → dùng 120".
- **Diagnosis:** Model quá thận trọng khi context có version cũ/mới xung đột — prompt hiện tại (`"Trả lời CHỈ dựa trên context"`) không hướng dẫn cách xử lý version conflict.
- **Suggested fix:** Thêm 1 câu vào system prompt: "Nếu context có nhiều phiên bản chính sách, luôn ưu tiên phiên bản được nêu là hiện hành/thay thế phiên bản cũ." Hoặc lọc theo metadata `effective_date`/`version` trước khi đưa vào context.

### #3 — avg 0.458, worst: faithfulness (0.000)
- **Question:** Nhân viên thử việc có được nghỉ phép năm không?
- **Expected:** KHÔNG, phải xin nghỉ không lương được trưởng phòng phê duyệt.
- **Got:** "Nhân viên thử việc không có quyền hưởng chế độ nghỉ phép năm. Họ chỉ có thể xin nghỉ không lương khi cần nghỉ việc riêng và phải được trưởng phòng phê duyệt." → **Answer khớp gần như 100% với ground truth.**
- **Context thực tế:** chunk 1 bắt đầu bằng `"hỉ phép năm**. Trường hợp cần nghỉ việc riêng..."` — **câu bị cắt cụt ngay từ đầu**, mất chữ đầu "(không được ngh)ỉ phép năm" do `chunk_hierarchical()` cắt cứng theo `ptext[i:i+256]` không tôn trọng ranh giới câu/từ.
- **Error Tree:** Output đúng? **Rất đúng** → Context đúng? Đúng nhưng **bị cắt mất phần đầu câu khẳng định chính** → Root cause: RAGAS faithfulness (LLM-as-judge) không thể xác nhận claim "thử việc không được nghỉ phép năm" vì câu chứng minh trong context đã bị cắt cụt mất chủ ngữ/động từ phủ định → chấm 0 dù answer đúng.
- **Diagnosis:** Đây là **bug thật trong M1** (`chunk_hierarchical`), không phải lỗi đo lường thuần tuý như từng nghĩ ban đầu — cắt chunk theo ký tự thô làm hỏng cả nội dung lẫn khả năng verify.
- **Suggested fix:** Sửa `chunk_hierarchical()` để cắt child theo ranh giới câu/từ gần nhất (`re.split` theo dấu câu) thay vì `ptext[i:i+child_size]` cắt mù.

### #4 — avg 0.500, worst: faithfulness (0.000)
- **Question:** Nhân viên thử việc có được hưởng bảo hiểm sức khỏe PVI không?
- **Expected:** KHÔNG — thử việc chỉ có BHXH bắt buộc, chưa có PVI.
- **Got:** "Không tìm thấy."
- **Context thực tế:** chunk 1 nói thử việc "được tham gia bảo hiểm xã hội bắt buộc" (không nhắc PVI); chunk 2 nói "Công ty cung cấp gói bảo hiểm sức khỏe toàn diện qua PVI Insurance cho **tất cả nhân viên chính thức**" — vế loại trừ thử việc chỉ **ngụ ý** qua chữ "chính thức", không có câu phủ định tường minh nào như "thử việc KHÔNG được PVI".
- **Error Tree:** Output đúng? Không (từ chối) → Context đúng? Có nhưng **chỉ có câu khẳng định dạng positive** (chỉ nói ai ĐƯỢC, không nói ai KHÔNG) → Root cause: prompt "chỉ trả lời dựa trên context, không có → nói không tìm thấy" **chặn đúng loại suy luận loại trừ** cần thiết ở đây (chính thức ⇒ không phải thử việc).
- **Diagnosis:** Không phải retrieval miss, không phải hallucination — là giới hạn của prompt strict-quote kết hợp cách viết chính sách chỉ nêu điều kiện positive.
- **Suggested fix:** Nới prompt cho phép suy luận loại trừ có căn cứ ("nếu chính sách chỉ nêu đối tượng áp dụng, có thể kết luận đối tượng không được nêu bị loại trừ"), hoặc yêu cầu tài liệu HR viết rõ câu phủ định cho từng exception (tốt hơn về lâu dài cho mọi hệ RAG).

### #5 — avg 0.527, worst: context_recall (0.000)
- **Question:** Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt?
- **Expected:** Trên 50.000.000 VNĐ → chỉ cần **Tổng Giám đốc (CEO)** phê duyệt (theo `mua_sam.md`).
- **Got:** "Cần phê duyệt của Kế toán trưởng." — **sai hoàn toàn, không nhắc CEO.**
- **Context thực tế (3 chunk sau rerank):**
  1. `mua_sam.md` — đoạn quy trình đề xuất (không có bảng ngưỡng).
  2. **`tam_ung.md`** — "Tạm ứng dưới 5.000.000 VNĐ: trưởng phòng phê duyệt. Từ 5.000.000 VNĐ trở lên: cần thêm phê duyệt Kế toán trưởng." → **đây là chính sách TẠM ỨNG (cash advance), hoàn toàn khác với mua sắm thiết bị**, nhưng bị retrieve vào vì trùng cụm từ "5.000.000 VNĐ ... phê duyệt".
  3. `mua_sam.md` — đúng bảng "Thẩm quyền phê duyệt" nhưng bị cắt tại `"Dưới 5.000.000 VNĐ | Trư..."` — **dòng "Trên 50.000.000 VNĐ | Tổng Giám đốc (CEO)" đã bị cắt rời ra ngoài chunk** vì hierarchical child=256 ký tự nhỏ hơn cả bảng 3 dòng (~350+ ký tự).
- **Error Tree:** Output sai? Có → Context đúng? **Sai kép**: (a) bảng đúng bị cắt mất dòng quan trọng nhất, (b) 1/3 chunk lấy nhầm từ tài liệu khác (`tam_ung.md`) do trùng lexical → Root cause: **table chunking bug (M1) + cross-document lexical confusion (M2 hybrid search không phân biệt category)**.
- **Diagnosis:** Đây là lỗi thật 100%, không phải artifact đo lường — kết hợp 2 module cùng góp phần gây sai.
- **Suggested fix:** (1) Table-aware/atomic chunking cho mọi bảng markdown trong `data/` (không chia theo ký tự); (2) thêm bước lọc theo `metadata.source`/category trước khi hybrid-merge để tránh trộn 2 tài liệu không liên quan; (3) tăng `RERANK_TOP_K`.

## Case Study (Error Tree walkthrough chi tiết)

**Question chọn phân tích:** #5 — "Muốn mua thiết bị trị giá 55 triệu cần ai phê duyệt?"

1. **Output đúng?** Không — trả lời "Kế toán trưởng", bỏ sót hoàn toàn "CEO".
2. **Context đúng?** Không — 1/3 chunk đến từ `tam_ung.md` (chính sách tạm ứng, không liên quan mua sắm thiết bị); chunk đúng tài liệu (`mua_sam.md`) thì bị cắt mất đúng dòng cần thiết ("Trên 50tr → CEO").
3. **Query rewrite / retrieval OK?** Không hoàn toàn — BM25 + Dense đều bắt được cụm "5.000.000 VNĐ" và "phê duyệt" xuất hiện ở cả 2 tài liệu khác nhau, RRF không có tín hiệu nào để phân biệt ngữ cảnh (mua sắm thiết bị vs tạm ứng tiền mặt).
4. **Fix ở bước nào:** Chunking (M1) — bảng phân cấp bị cắt giữa chừng; và Search (M2) — thiếu tín hiệu category/document-type để tránh trộn nhầm 2 chính sách có từ vựng giống nhau.

**Nếu có thêm 1 giờ, sẽ tối ưu:**
- Viết chunking rule riêng giữ nguyên toàn bộ bảng markdown trong 1 chunk (regex tách theo `|---|` table block trước khi hierarchical-split phần còn lại).
- Sửa `chunk_hierarchical()` cắt theo ranh giới câu (`re.split(r'(?<=[.\n])', ptext)` rồi gộp tới gần `child_size`) thay vì cắt cứng theo index — sẽ sửa được cả case #3 (câu bị cụt đầu).
- Thêm prompt guidance cho 2 loại lỗi generation lặp lại: (a) version conflict → ưu tiên bản mới, (b) positive-only policy → cho phép suy luận loại trừ có căn cứ.
- Thêm metadata `category` (mua_sam/tam_ung/nghi_phep/...) lúc index và filter/boost theo category suy ra từ câu hỏi trước khi merge RRF.
