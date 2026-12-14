# Lộ trình Legal RAG

**Mốc hiện tại** — Phase 3 đã đưa context budget và kiểm tra trích dẫn vào
đường chat. Bộ kiểm thử dùng backend mô phỏng để đi qua đủ các bước và ca lỗi.
[Replay truy hồi Phase 2](evaluation.md#phase-2-baseline-replay) · [Chạy Phase 3](execution.md#run-the-grounded-rag-demo)

Mục tiêu là xây hệ thống hỏi đáp pháp luật tiếng Việt có thể truy xuất, trả lời
kèm căn cứ, đánh giá lỗi và triển khai lại từ cùng một phiên bản code, dữ liệu
và model. DRiLL tiếp tục là benchmark truy hồi. Thiết kế và thay đổi phục vụ
nghiên cứu truy hồi vẫn theo giao thức thực nghiệm hiện tại. [Kiến trúc](ARCHITECTURE.md) · [Research plan](research_plan.md)

## Hiện trạng sau audit

| Nhóm kỹ năng | Trạng thái tại audit | Ưu tiên tiếp theo |
| --- | --- | --- |
| Data engineering và schema | `PARTIALLY IMPLEMENTED` | P0. Có corpus enriched, export và kiểm tra ground truth. Cần manifest raw/derived và kiểm tra schema lồng nhau. [Dataset](dataset.md) |
| Document processing | `COMPLETED` cho HTML và các chunker hiện có | P1. Thử bổ sung tiêu đề vào chunk dưới dạng ablation. PDF tổng quát và OCR thuộc Phase 11. [Chunking](../src/drill_ir/preprocessing/chunking.py) |
| Retrieval và NLP | `COMPLETED` cho BM25, dense, FAISS, WRRF, cross-encoder và batch inference | P0. Chuẩn hóa artifact và đường truyền evidence. P1 cho metadata filtering khi có use case đã xác định. [Retrieval factory](../src/drill_ir/retrieval/factory.py) |
| Fine-tuning | `COMPLETED` cho cross-encoder, hard negatives và mixed precision | P2 cho các lần huấn luyện thêm. Tiếp tục dùng checkpoint đã chọn. Trọng số checkpoint trong workspace audit chưa có, khả năng tải lại từ remote là `UNKNOWN`. [Reranker training](../src/drill_ir/reranking/training.py) |
| Retrieval evaluation | `PARTIALLY IMPLEMENTED` | P0. Có Precision/Recall/F2, kiểm tra recall theo cutoff và phân tích theo query. Bổ sung Hit Rate, MRR và nDCG. [Evaluation](evaluation.md) |
| RAG và citation | `PARTIALLY IMPLEMENTED` | Có context budgeting, kiểm tra citation nguyên văn, provider interface và luồng FastAPI chạy qua LangGraph. LangChain `ChatOpenAI` adapter được dùng cho các lời gọi chat. Chưa đo chất lượng câu trả lời RAG bằng model thật. [Workflow](../src/drill_ir/demo/langgraph_workflow.py) · [Provider](../src/drill_ir/rag/provider.py) |
| RAG evaluation và hallucination | `NOT IMPLEMENTED` | P0. Dùng `relevant_laws` làm gold evidence, thêm evaluator, rubric và mẫu review người. Đáp án chuyên gia đã xác minh chưa có trong dữ liệu local được audit. [Thiết kế đánh giá RAG](evaluation.md#rag-evaluation-design) |
| LangGraph và LangChain | `PARTIALLY IMPLEMENTED` | LangGraph điều phối workflow legal QA ở serving; LangChain cung cấp chat-model adapter. Chưa có durable checkpoint hoặc tool calling vì hiện chưa có yêu cầu nghiệp vụ cần chúng. [Workflow](../src/drill_ir/demo/langgraph_workflow.py) · [Provider](../src/drill_ir/rag/provider.py) |
| Backend, frontend và storage | `PARTIALLY IMPLEMENTED` | P0 cho hợp đồng chat/citation. P1 cho retrieval API, history và feedback. [Demo](../demo/README.md) |
| Serving, kiểm thử, triển khai và quan sát | `NEEDS IMPROVEMENT` | P0 cho test tính đúng. P1 cho CI, dependency lock, inference smoke và đo latency/usage. Có Docker smoke và profile inference trong working tree tại audit. [Execution](execution.md) |
| Security và reliability | `PARTIALLY IMPLEMENTED` | P0 cho input, deadline, secret và prompt-injection cases. Auth, rate limit theo client và chính sách lưu dữ liệu là điều kiện mở public. [Kiến trúc](ARCHITECTURE.md) |
| OCR, VLM, tài chính | `NOT IMPLEMENTED` cho PDF/scan ingestion tổng quát. `OPTIONAL` cho VLM và tài chính | P2 cho PDF/OCR. P3 cho VLM và domain mới. |

P0 là yêu cầu cốt lõi, P1 là cải tiến quan trọng, P2 là mở rộng khi có nhu cầu
và P3 là hướng tùy chọn. `UNKNOWN` đánh dấu thông tin còn thiếu bằng chứng.

## Thứ tự triển khai và tiêu chí nghiệm thu

| Phase | Ưu tiên và phụ thuộc | Tiêu chí nghiệm thu |
| --- | --- | --- |
| **1. Audit và Data Quality** | P0 · tiếp theo | Định danh raw và enriched bằng hash. Validation xác nhận schema, ánh xạ `(id, aid)`, query IDs, gold evidence và JSON/Parquet round-trip. Xuất báo cáo nguồn, metadata cần xác minh và query trùng qua split. |
| **2. Chuẩn hóa retrieval** | P0 · sau 1 | Chạy hoặc replay baseline bằng config, split và artifact đã ghi phiên bản. Có Precision@K, Recall@K, F2, Hit Rate@K, MRR@K, nDCG@K và báo cáo từng query. Kiểm thử metric tính tay và so reranker trên cùng candidates. |
| **3. Baseline end-to-end RAG** | P0 · sau 2 | Pipeline dùng chung retrieval/reranking, chọn đoạn bằng chứng theo token budget, stream câu trả lời và kiểm tra citation. Test trường hợp thiếu bằng chứng, citation ngoài context, timeout và nội dung nguồn chứa chỉ dẫn. Có fake provider và smoke với một backend thật. |
| **4. RAG Evaluation và hallucination** | P0 · sau 3 | So Oracle, Standard và Reranked RAG trên cùng tập query. Xuất artifact theo query, phân loại lỗi theo stage và kiểm tra claim/citation. Judge có rubric, structured output và báo cáo hiệu chỉnh bằng review người. |
| **5. LangGraph** | P1 · sau 3, dùng ca lỗi từ 4 | Graph tái sử dụng stage đã kiểm thử. Có ca routing, clarify/resume, cô lập phiên và recovery. Bổ sung durable checkpoint khi một ca cần khôi phục qua request hoặc khởi động lại. |
| **6. Backend và frontend** | P0 cho chat/citation, P1 cho lịch sử và feedback · sau 3 | FastAPI và React hiển thị đúng evidence, trạng thái stream, lỗi và hủy request. Retrieval API có kiểu. History và feedback có persistence khi đã chốt chính sách lưu. |
| **7. Serving và tối ưu inference** | P1 · sau 3 và 6 | Đo TTFT, TPOT, latency P50/P95/P99, throughput và RAM/VRAM trên cấu hình phần cứng ghi rõ. Dùng cùng workload để so batching, quantization hoặc vLLM khi cần. |
| **8. Software Engineering và Testing** | P0 xuyên suốt · củng cố sau 3–7 | Unit, contract, integration và smoke chạy từ checkout sạch. Tập hồi quy bảo vệ ID, citation, context budget, lỗi provider, cancellation và prompt injection. |
| **9. Docker, CI/CD và deployment** | P1 · sau 6 và test tối thiểu của 8 | CI build và chạy CPU smoke. Cấu hình deploy ghi rõ artifact mounts, secret, readiness, phiên bản image và thao tác rollback. |
| **10. Monitoring và performance** | P1 · sau 7 và 9 | Có request ID, trace theo stage, latency, usage, lỗi, abstention và feedback. Load test ghi workload và kết quả để đối chiếu khi tối ưu. |
| **11. OCR, VLM và Document Intelligence** | P2–P3 · sau khi text RAG ổn định | Pilot có mẫu PDF text, scan và bảng. Đo lỗi ký tự/số điều, độ đúng hàng/cột và truy được về trang gốc. Khảo sát PyMuPDF, Docling và PaddleOCR trước khi chọn thêm VLM. |
| **12. Tài liệu tài chính** | P3 · sau khi schema evidence và ingestion ổn định | Pilot dùng pipeline chung với adapter domain, schema và bộ đánh giá tài chính riêng. |

## Phạm vi Phase 1

1. Chốt manifest và đường dẫn cho corpus benchmark gốc, corpus enriched và
   query files. Lưu dataset/schema version, SHA-256, nguồn và quan hệ dẫn xuất.
   Ghi rõ trạng thái nếu bản raw chưa có local.
2. Kiểm tra schema lồng nhau, ID/trật tự, nhãn truy hồi và tương đương giữa
   JSON/Parquet. Giữ báo cáo theo `aid` cho ca trống, trùng, bị dính hoặc nghi lệch.
3. Ghi nhận cặp query trùng qua split và chuẩn bị cách đo sensitivity bên cạnh
   split lịch sử. Định nghĩa mức tin cậy tối thiểu cho metadata dùng làm citation.
4. Bàn giao một quy trình validation có thể chạy lại cùng báo cáo thực đo.

Đợt này dùng lại hàng đợi xác minh và các báo cáo nguồn đã có. Validation mới
xác nhận định danh, schema, ground truth và split trên snapshot local. Chuẩn
bị `sensitivity_excluded_dev_qids` cho Phase 2 và giữ nguyên split đối chiếu.
[Manifest](../configs/data/drill_v1.json) · [Cách chạy](execution.md#validate-a-pinned-dataset-snapshot)

Điểm nghẽn đã quan sát là trọng số model và tài nguyên máy local. Dùng fixture
cho test nhanh và replay artifact cho chẩn đoán trước khi chạy GPU. Ưu tiên
model sẵn có và backend có chi phí thấp. Kaggle phục vụ batch evaluation,
inference và fine-tuning có kiểm soát. [Tài nguyên và cách chạy](execution.md)

## Quyết định Phase 2

Baseline giữ checkpoint `1234` và cửa sổ `448/64`. `law_name`,
`article_number` và `article_title` được nối bằng `aid` sau khi chọn evidence
để làm rõ nguồn cho LLM và giao diện. Thiết lập này đo giá trị của metadata
ở bước sinh câu trả lời. Nếu sau này thử thêm tiêu đề vào index, so ablation
trên cùng corpus, split và các metric đầu ra. Chỉ cân nhắc fine-tune theo
biểu diễn mới khi cải thiện được xác nhận bằng đánh giá, cùng chi phí inference
đã đo. [Kiến trúc](ARCHITECTURE.md) · [Cách đo](execution.md#replay-the-selected-baseline-and-profile-chat)

## Quyết định Phase 3

Giữ tập Điều do baseline chọn. Với mỗi Điều, ưu tiên chunk có điểm
cross-encoder cao nhất, ghi offset và kiểm tra phần nguyên văn đã gửi. Chat
stream trạng thái và nguồn khi xử lý. Phát nội dung trả lời sau khi kiểm tra
trích dẫn toàn lượt. Cách này tăng thời gian trước khi người dùng thấy câu
trả lời và tránh phát bản nháp có trích dẫn sai. Phase 4 sẽ đo tỷ lệ trả lời,
tỷ lệ từ chối và mức bằng chứng hỗ trợ cho kết luận. [Giao thức đánh giá](evaluation.md#rag-evaluation-design)

## Mốc tích hợp LangGraph và LangChain

Theo yêu cầu phát triển ứng dụng, FastAPI hiện dùng LangGraph để điều phối
rewrite, clarification, retrieval, context packing, generation, citation
validation và suggestions. Scope classification vẫn chạy trước graph để giữ
nguyên hành vi HTTP 503 khi phân loại lỗi. Các lời gọi model đồng bộ và streaming
đều đi qua LangChain `ChatOpenAI`; prompt, timeout, `max_retries=0`, retrieval,
reranking và citation policy được giữ nguyên. Đây là thay đổi ở serving/demo,
không tham gia training hoặc experiment runner. Chưa có số đo so sánh latency
trước/sau hay live RAG evaluation sau khi tích hợp.
