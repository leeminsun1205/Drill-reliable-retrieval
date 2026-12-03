# Kiến trúc DRiLL và Legal RAG

## Hiện trạng

Repo có một đường thí nghiệm retrieval và một đường demo. Experiment runner
đọc YAML, nạp corpus/query và split, chạy retrieval/fusion/reranking rồi lưu
dự đoán theo `qid` và `aid` để đánh giá. Baseline thực dụng dùng VnCoreNLP BM25,
VietLegal-Harrier, multilingual-E5-large, WRRF `k=10` với trọng số `0.15/0.65/0.20`,
fixed token window `448/64`, reference expansion tắt, cross-encoder pool 50
checkpoint `1234`, LightGBM `enhanced_v2` và multiclass–Ridge. Các kết quả đã lưu
gắn với cấu hình, split và corpus của từng lần chạy. [Experiment runner](../src/drill_ir/experiment/run.py) · [Baseline](../README.md#current-pipeline-and-measured-result)

FastAPI phục vụ React, readiness ở `/api/health` và NDJSON stream ở `/api/chat`.
Demo có phân loại phạm vi câu hỏi, rewrite theo lịch sử, yêu cầu làm rõ,
bằng chứng và sinh câu trả lời qua OpenAI-compatible API. React lưu lịch sử ở
trình duyệt. Prototype LangGraph chạy qua CLI riêng với dependency được inject.
Docker/Compose có profile smoke, CPU và GPU trong working tree được audit.
[API](../src/drill_ir/demo/api.py) · [Demo adapter](../src/drill_ir/demo/pipeline_adapter.py) · [Runtime](execution.md#docker-demo)

Các điểm nối của đường phục vụ hiện tại.

- Loader truy hồi hiện giữ `aid`, `law_id` và `text`. Sau khi chọn evidence,
  demo nối tên văn bản, số điều, tên điều và nhãn dự thảo từ corpus theo `aid`.
  Metadata đi vào prompt và panel nguồn. Reference index hiện dùng vị trí mặc
  định để tạo số điều và tiếp tục tắt trong baseline. [Metadata loader](../src/drill_ir/demo/citation_metadata.py) · [Reference index](../src/drill_ir/structure/references.py)
- Demo adapter lấy xếp hạng Điều và chunk, rồi tạo artifact tạm theo request
  cho tầng LTR. Giữ parity của ranking bằng fixture trước khi đổi đường chuyển
  dữ liệu hoặc tối ưu latency. [Demo adapter](../src/drill_ir/demo/pipeline_adapter.py)
- Prompt demo cắt 5.000 ký tự trên mỗi Điều. Evidence gửi cho model cần được
  lưu đúng theo đoạn thực tế, với tổng ngân sách token và citation verifier.
  [Generation](../src/drill_ir/demo/answering.py)
- API xuất timing trong sự kiện kết thúc. CLI đo các phân vị latency của
  lượt trả lời và báo riêng kết quả của các lượt điều hướng.
  [Profiling](execution.md#replay-the-selected-baseline-and-profile-chat)

## Thiết kế đích

```mermaid
flowchart LR
    Source[Raw and enriched inputs] --> Validate[Validate and record provenance]
    Validate --> Index[Versioned corpus and index]
    Query[FastAPI chat or offline evaluation] --> Process[Process query and history]
    Process --> Retrieve[Retrieve candidates]
    Index --> Retrieve
    Retrieve --> Rerank[Rerank and select evidence]
    Rerank --> Pack[Pack context within token budget]
    Pack --> Generate[Generate via provider]
    Generate --> Verify[Verify citations and decide final status]
    Pack --> Verify
    Verify --> Output[Response, citations, and structured events]
```

Offline xây corpus và index từ đầu vào có version. Online xử lý query và lịch
sử, gọi retrieval/reranking dùng chung với experiment runner, chọn đoạn theo
budget rồi sinh câu trả lời. Runner đánh giá gọi cùng stage và lưu artifacts
riêng cho từng chế độ. Giao thức `qid` và danh sách `aid` tiếp tục dùng cho dự
đoán DRiLL. [Dataset](dataset.md) · [Giao thức đánh giá](evaluation.md#rag-evaluation-design)

| Hợp đồng dự kiến | Trường và quy tắc chính |
| --- | --- |
| **Corpus và manifest** | Dataset/schema version, hash, nguồn, biến đổi và `id`/`aid` ổn định. Artifact index mang corpus fingerprint, model/tokenizer và chunking config. Từ chối nạp index khi fingerprint không khớp. |
| **Evidence** | `aid`, `law_id`, số điều/tiêu đề nullable, `chunk_id` và offset trong nội dung Điều của phiên bản đã ghi, đoạn text thực tế, rank/score, provenance và trạng thái xác minh. Citation có thể mở đúng đoạn và văn bản nguồn khi có link đã xác minh. |
| **Context** | Tính token của instructions, lịch sử, câu hỏi, evidence và phần dành cho output theo giới hạn backend. Giữ đúng span sau khi cắt và ghi lý do evidence bị loại để phân tích. |
| **Provider** | Nhận messages, model, deadline và giới hạn output. Trả tokens hoặc text hoàn chỉnh, usage khi có và lỗi đã chuẩn hóa. Cần hỗ trợ fake provider để kiểm thử. |
| **Response và stream** | Trạng thái cuối gồm trả lời, cần làm rõ, ngoài phạm vi, thiếu căn cứ hoặc lỗi. Evidence và delta có thể stream. Citation chỉ được đánh dấu đã kiểm tra sau bước verification. UI phân biệt văn bản đang stream với kết quả cuối. |

Khi thử tiêu đề Điều như ablation retrieval, giữ corpus/split và cấu hình so
sánh cố định và ghi lại chỗ thay đổi body span do budget. `none`, `first` và
`all` là phương án thử nghiệm. Ngân sách document `448` khi đó tính cả tiêu
đề, prefix và special token, với overlap `64` trên phần nội dung. Giới hạn
`512` của cặp query/chunk ở reranker là ngân sách riêng. Phase 2 dùng tiêu đề
ở evidence sau xếp hạng. [Chunking](../src/drill_ir/preprocessing/chunking.py) · [Research protocol](research_plan.md#baseline-progression)

## Ranh giới module và lựa chọn công nghệ

| Vị trí | Trách nhiệm | Lựa chọn |
| --- | --- | --- |
| `src/drill_ir/data/`, `preprocessing/` | Validation, nguồn, schema, normalization và chunking | Tái sử dụng code hiện có. Ingestion PDF/scan nằm ở lớp data khi Phase 11 bắt đầu. |
| `src/drill_ir/retrieval/`, `reranking/`, `experiment/` | Xây và dùng index, ranking, thí nghiệm tái lập | Giữ BM25, Sentence Transformers, FAISS, RRF và reranker hiện có. Xem Qdrant nếu cần cập nhật index hoặc lọc payload trong serving. |
| `src/drill_ir/rag/` dự kiến | Evidence, context, provider, citation và workflow chia sẻ | Bắt đầu bằng hàm Python và adapter OpenAI-compatible. Ollama, vLLM và HF trực tiếp có thể thêm sau khi đo hoặc xác định yêu cầu backend. LangGraph dùng cho routing có state và resume. LangChain chỉ dùng tại các tích hợp giảm được mã adapter. |
| `src/drill_ir/evaluation/`, `analysis/` | Đánh giá retrieval, câu trả lời và phân tích lỗi | Dùng engine metric hiện có, thêm evaluator theo `aid` và rubric claim. RAGAS là tùy chọn cho một số metric reference-free. |
| `src/drill_ir/demo/`, `demo/web/` | HTTP, schema request/response, giao diện chat | Giữ FastAPI + React và NDJSON. Cân nhắc SSE nếu có consumer cần. Dùng SQLite khi cần lưu lịch sử/feedback phía server và đánh giá PostgreSQL theo nhu cầu đồng thời. |
| `data/`, `results/`, `configs/`, `scripts/`, `tests/` | Dữ liệu local, artifact, cấu hình, entry points và kiểm thử | Giữ layout hiện tại. Dùng file versioned cho corpus, checkpoint manifests và kết quả. Data, cache, model weights và secret ở ngoài Git. |

Các stage lõi dùng cấu hình model minh bạch và dependency injection. Thiết lập
deadline theo stage, retry có giới hạn cho lỗi tạm thời trước khi phát output,
và kết thúc stream có trạng thái khi lỗi xảy ra sau khi phát output. Luồng xử
lý phải giải phóng tài nguyên khi client hủy. Chỉ workflow quyết định hành động
tool. Văn bản truy xuất thuộc lớp dữ liệu không đáng tin cậy. Log thường ngày
dùng request ID, phiên bản, timing, usage và mã lỗi. Lưu raw prompt hoặc query
chỉ trong artifact đánh giá được chỉ định và kiểm soát truy cập.

Chọn topology triển khai sau khi có số đo. Docker chạy demo trên môi trường
local/server có quản lý. Kaggle chạy script thí nghiệm cùng repo trên GPU.
Mở public cần auth, rate limit theo client, cấu hình secret, readiness và chính
sách lưu lịch sử. [Lộ trình và tiêu chí](ROADMAP.md) · [Execution](execution.md)
