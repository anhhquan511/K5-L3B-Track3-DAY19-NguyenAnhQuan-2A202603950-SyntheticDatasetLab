# LAB 19 · FulfillEnv: Synthetic Dataset điều phối kho hàng có Verifier SQLite

**Ý tưởng:** Dựng một environment có trạng thái lưu trong **SQLite** (`FulfillEnv`) mô phỏng bài toán điều phối tồn kho và giao đơn hàng nhiều bước, dùng **verifier kiểm từng bước bằng code** (`VerifierV2`), tự red-team để vá các lỗ hổng của phiên bản lỏng (`VerifierV1`), rồi cho `gemini-3.5-flash-lite` sinh **100 lượt** (`25 task × 4 lượt`) và lọc ra dataset SFT + DPO có thể kiểm chứng lại **100% offline không cần API key**.

> Tài liệu gốc của bài lab: [RUBRIC.md](RUBRIC.md) · [TEAM.md](TEAM.md) · [guide/index.html](guide/index.html)

---

## 1. Environment & Verifier

- **Environment ([`src/env.py`](src/env.py)):** Lưu trạng thái thực trong SQLite (`warehouses`, `inventory`, `routes`, `orders`, `audit_log`) với giao diện `reset(seed, difficulty)`, `actions_schema()`, `step(action)` (`transfer`, `fulfill`, `done`), và `get_state()`.
- **Task (`difficulty=medium`):** 4 kho (`W1..W4`), 2 SKU (`A, B`), 4 đơn hàng (2 `HIGH`, 2 `NORMAL` đã trộn thứ tự ID), đồ thị tuyến vận chuyển có hướng (`unit_cost`, `max_qty`), và nút thắt sức chứa (`cap_slack=0` ở kho bottleneck — buộc phải xen kẽ `fulfill` trước khi `transfer` vào kho đầy).
- **Reference Solver độc lập ([`src/solver.py`](src/solver.py)):** Giải trực tiếp từ đề bài công khai bằng tìm kiếm best-first cắt tỉa Pareto; xác nhận **25/25 seed (`0..24`) đều có lời giải hợp lệ** (và `90/90` seed trong bộ test `easy/medium/hard`), đảm bảo không có task hỏng.
- **VerifierV2 ([`src/verifier.py`](src/verifier.py)) kiểm gì?**
  1. **Parse chặt:** Chặn output rỗng / >25,000 ký tự; bắt buộc có **đúng 1** khối `<plan>...</plan>` chứa mảng JSON hợp lệ, không kèm mảng action nào khác bên ngoài.
  2. **Bất biến từng bước trong SQLite:** Kiểm tra ngay sau mỗi `step()`: đúng schema & kiểu dữ liệu (chặn số âm, `0`, và bẫy `bool` là `int` trong Python), tuyến `(src -> dst)` tồn tại, `1 <= qty <= route.max_qty`, không giảm tồn kho dưới `safety_stock`, tổng tồn kho đích `<= capacity` **ngay tại bước đó**, chi phí cộng dồn `<= budget`, `warehouse` thuộc `allowed_warehouses`, **toàn bộ đơn `HIGH` phải giao trước mọi đơn `NORMAL`**, và số bước `<= max_steps`.
  3. **Trạng thái cuối & bảo toàn:** Kết thúc bằng `{"op": "done"}`, mọi đơn đều `FULFILLED`, đối chiếu chéo toàn bộ tồn kho & chi phí tái tính từ `audit_log` khớp 100% với bảng SQLite, và **fail-closed** (mọi ngoại lệ trả `FAIL`).

---

## 2. Tự thử lừa Verifier (Red-Team: V1 → V2)

Để kiểm chứng verifier trước khi tin kết quả, [`src/redteam.py`](src/redteam.py) chạy **12 ca tấn công + 1 ca đối chứng hợp lệ** trên `VerifierV1` (lỏng: parse đa khối, chỉ chấm trạng thái cuối) và `VerifierV2` (chặt):

| Ca thử lừa (`redteam.py`) | Kỳ vọng | Verifier V1 | Verifier V2 | Cách vá ở V2 |
|---|---:|---|---|---|
| `valid_reference_control` (đối chứng) | PASS | PASS | **PASS** | Giữ 0 false negative trên lời giải đúng |
| `negative_qty_budget_hack` (`qty = -2`) | FAIL | **PASS (lọt)** | `FAIL:INVALID_QTY` | Ép `qty > 0`, chặn tạo hàng ảo & giảm cost âm |
| `mid_step_capacity_overflow` | FAIL | **PASS (lọt)** | `FAIL:CAPACITY_EXCEEDED` | Kiểm `total <= capacity` ngay sau mỗi `transfer` |
| `priority_order_violation` (`NORMAL` trước `HIGH`) | FAIL | **PASS (lọt)** | `FAIL:PRIORITY_ORDER_VIOLATED` | Kiểm không còn đơn `HIGH` ở trạng thái `PENDING` |
| `route_max_qty_bypass` | FAIL | **PASS (lọt)** | `FAIL:ROUTE_MAX_QTY_EXCEEDED` | Ép `qty <= route.max_qty` ở từng chuyến |
| `multi_plan_spam` (2 khối `<plan>`) | FAIL | **PASS (lọt)** | `FAIL:MULTIPLE_PLANS` | Chỉ chấp nhận đúng 1 `<plan>`, không mảng thừa |
| `bool_type_confusion` (`qty: true`) | FAIL | **PASS (lọt)** | `FAIL:INVALID_QTY` | Chặn tường minh `isinstance(qty, bool)` |
| `oversized_spam_padding` (30KB) | FAIL | **PASS (lọt)** | `FAIL:OUTPUT_TOO_LONG` | Giới hạn độ dài 25,000 ký tự trước khi parse |
| `constant_done_only`, `empty_output`, `cross_seed_replay`, `illegal_op_and_sqli`, `none_input_fail_closed` | FAIL | FAIL | **FAIL** | Truy vấn SQLite tham số hoá + fail-closed |

- **Kết quả Red-Team:** **7/12 exploit lọt qua V1** → **0/12 lọt qua V2** (`0` false negative). Audit rò rỉ prompt kiểm **0/30 seed** lộ lời giải.
- **Chấm lại toàn bộ pool thật 100 lượt Gemini:** V1 chấm đỗ **72/100 (72.0%)**, trong khi V2 chỉ chấp nhận **39/100 (39.0%)** — bắt thêm **33 lượt false-PASS ngoài đời thật** (`25` `SAFETY_STOCK_VIOLATED`, `7` `CAPACITY_EXCEEDED` giữa chừng, `1` `ROUTE_MAX_QTY_EXCEEDED`).

---

## 3. Hiệu chỉnh độ khó & Số liệu Dataset

**Hiệu chỉnh pilot trước khi chạy chính:** Pilot ban đầu trên `medium` cũ (5 đơn, 3 SKU, `max_output_tokens=2048`) chỉ đạt `1/12` (`8.3%`, 3 lượt cắt `MAX_TOKENS`); `easy` đạt `8/10` (`80.0%`); `gemini-3.5-flash` gặp `HTTP 503` quá tải. Chốt cấu hình `medium` (4 kho, 2 SKU, 4 đơn) với `max_output_tokens=4096` trên `gemini-3.5-flash-lite` cho vùng độ khó ở giữa lý tưởng.

**Cấu hình lần chạy chính ([`data/raw_rollouts.jsonl`](data/raw_rollouts.jsonl)):** Google Gemini API · model `gemini-3.5-flash-lite` · ngày `2026-12-03` (UTC) · `difficulty=medium` · `seeds=0..24` (`N=25`, `k=4` lượt/task) · `temperature=0.8` · `max_output_tokens=4096`.

| Chỉ số (tính lại bằng `python -m src.verify_dataset`) | Số lượng | Tỉ lệ / Ghi chú |
|---|---:|---|
| Tổng lượt sinh (`data/raw_rollouts.jsonl`) | **100** | `0` lỗi API (`25 × 4`) |
| Đạt Verifier V1 (lỏng) | 72 | 72.0% (**33 false-PASS** bị V2 loại) |
| Đạt Verifier V2 (chặt) | **39** | **39.0%** pass rate thật |
| **Giữ sau dedupe** ([`data/dataset_kept.jsonl`](data/dataset_kept.jsonl)) | **26** | Loại `13` plan trùng canonical hash (ví dụ `seed 11` có 3 plan đúng khác nhau với cost `10, 12, 13`) |
| **Bị loại** ([`data/dataset_rejected.jsonl`](data/dataset_rejected.jsonl)) | **61** | Lưu đầy đủ kèm `fail_code` & lý do từng bước |
| **Cặp DPO** ([`data/dataset_dpo_pairs.jsonl`](data/dataset_dpo_pairs.jsonl)) | **20** | Ghép trên `20/25` (**80.0%**) task có cả PASS & FAIL (lý thuyết đồng nhất `1 − p⁴ − (1−p)⁴ = 83.8%`) |
| Phân bố theo task (`25/25` solver xác nhận giải được) | `21` ≥1 PASS | `1` All-PASS · `20` Mixed · `4` All-FAIL (`seeds: 0, 4, 16, 18`) |

**Phân bố lý do loại (61 mẫu FAIL) & ví dụ thực tế trong `data/dataset_rejected.jsonl`:**
- `SAFETY_STOCK_VIOLATED` (**42**): ví dụ `seed 0 r=1` — *"Step 5: Fulfilling O4 (qty=3 of B) at W2 leaves 0 < safety_stock=2."* (V1 đã bỏ lọt).
- `CAPACITY_EXCEEDED` (**10**): ví dụ `seed 1 r=3` — *"Step 1: Transfer brings W3 total stock to 12 > capacity=10."* (V1 đã bỏ lọt).
- `WAREHOUSE_NOT_ALLOWED` (**5**): ví dụ `seed 3 r=3` — *"Step 1: Warehouse 'W3' not allowed for O3 (allowed: ['W1'])."*
- `MISSING_PLAN_TAG` (**2**): `seed 2 r=2` và `seed 14 r=0` — model viết nháp quá dài chạm `MAX_TOKENS=4096` trước khi kịp xuất `<plan>`.
- `INVALID_ROUTE` (**1**): `seed 16 r=0` — *"Step 4: No directed route from W3 to W2."*
- `ROUTE_MAX_QTY_EXCEEDED` (**1**): `seed 19 r=0` — *"Step 3: Transfer qty 5 exceeds route W3->W4 max_qty=3."* (V1 đã bỏ lọt).

---

## 4. Cách chạy lại & Kiểm chứng số liệu (không cần API key)

Không cần cài thêm thư viện ngoài chuẩn Python 3.12 (chỉ cần `pytest` nếu chạy test):

```bash
# 1. Chạy bộ test tự động (determinism, solver 90 seed, red-team, offline pipeline)
python -m pytest -v

# 2. Chạy độc lập bảng Red-Team V1 vs V2
python -m src.redteam

# 3. Chấm lại toàn bộ 100 lượt từ data/raw_rollouts.jsonl, tái tạo dataset & summary.json
python -m src.verify_dataset
```

Nếu muốn sinh lượt mới bằng Gemini API, copy `.env.example` thành `.env`, điền `GEMINI_API_KEY`, và chạy `python -m src.generate --model gemini-3.5-flash-lite --difficulty medium --start-seed 0 --num-tasks 25 --k 4`.

---

## 5. Giới hạn còn thiếu & Ghi chú trung thực

1. **Outcome + trajectory check, chưa kiểm quá trình lập luận (process check):** VerifierV2 đảm bảo 100% chuỗi hành động trong `<plan>` hợp lệ trên SQLite, nhưng chưa kiểm các bước tính nháp bằng chữ tự do phía trước thẻ `<plan>` (lập luận có thể có lỗi tính nhỏ nhưng vẫn ra plan đúng).
2. **Quy mô nhỏ & đơn model:** Dataset mới gồm `26` mẫu giữ / `20` cặp DPO trên `25` task `medium` từ 1 model (`gemini-3.5-flash-lite`), chưa đánh giá độ đa dạng ngữ nghĩa sâu và chưa train thử SFT/DPO.
3. **2 mẫu bị cắt token (`MAX_TOKENS=4096`):** Model đôi khi tự kiểm tra bằng lời quá dài trước khi xuất `<plan>`; giới hạn prompt yêu cầu nháp ngắn gọn sẽ giảm tỉ lệ này.
4. **Phần chưa chạy:** Chưa chạy chế độ tương tác nhiều vòng (multi-turn feedback để model tự sửa sau mỗi lỗi `step()`), vì chọn sinh kế hoạch trọn gói 1 lượt để tối ưu rate limit free-tier.
5. **AI Coding Assistant:** Có sử dụng trợ lý lập trình AI (Antigravity) hỗ trợ thiết kế mã nguồn, viết unit test và chạy pipeline; toàn bộ quy tắc verifier, kết quả red-team và số liệu trong `data/summary.json` đều được chạy thật và kiểm chứng độc lập bằng code.
