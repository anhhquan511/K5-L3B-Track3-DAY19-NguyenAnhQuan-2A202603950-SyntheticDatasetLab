# Team

LAB 19 · Dataset từ environment của bạn. Nhóm 1–3 người · 105 phút trong buổi · nộp 12:45–13:00.

Hai phần: **environment** (task + verifier) và **dataset** (sinh → chấm → lọc). Nộp ba thứ: code, dataset, README một trang. Cách chấm: [RUBRIC.md](RUBRIC.md).

## Thông tin nhóm

- Tên nhóm (`TenNhom`, không dấu, không khoảng trắng): `NguyenAnhQuan`
- Lớp: `L3B`
- Nơi nộp (repo, notebook hoặc thư mục; hình thức tự do, miễn người khác mở ra và hiểu được): `https://github.com/anhhquan511/K5-L3B-Track3-DAY19-NguyenAnhQuan-2A202603950-SyntheticDatasetLab`
- Task nhóm chọn: `FulfillEnv` — Môi trường SQLite điều phối tồn kho và giao đơn hàng nhiều bước có ràng buộc `safety_stock`, sức chứa kho ngay giữa chừng, tuyến có hướng (`unit_cost`, `max_qty`), ngân sách và thứ tự ưu tiên `HIGH` trước `NORMAL`.

## Thành viên

Họ tên đầy đủ và MSSV của mọi thành viên. Nhóm một người chỉ điền dòng 1; nhóm hai người để trống dòng 3.

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Nguyễn Anh Quân | 2A202603950 | Toàn bộ: Environment, Verifier & Red-team, Dataset & README |
|   2 |           |      |     |
|   3 |           |      |     |

## Cá nhân

## NguyenAnhQuan-2A202603950

### Phần việc phụ trách

Thực hiện độc lập cả Phần 1 và Phần 2:
- **Phần 1 (Environment, Reference Solver, Verifier & Red-team):** `src/env.py`, `src/solver.py`, `src/verifier.py`, `src/redteam.py`, `tests/test_lab19.py`.
- **Phần 2 (Sinh, chấm, lọc dataset & Báo cáo):** `src/generate.py`, `src/verify_dataset.py`, `data/raw_rollouts.jsonl`, `data/dataset_kept.jsonl`, `data/dataset_rejected.jsonl`, `data/dataset_dpo_pairs.jsonl`, `data/summary.json`, `README.md`.

### Đóng góp cụ thể

- **Task & Environment (`FulfillEnv`):** Tạo môi trường stateful chạy trên SQLite (`warehouses`, `inventory`, `routes`, `orders`, `audit_log`) với đầy đủ `reset(seed, difficulty)`, `actions_schema()`, `step(action)` và `get_state()`. Kèm `src/solver.py` độc lập chứng minh **25/25 seed (`0..24`)** của dataset đều giải được (và `90/90` seed trong test `easy/medium/hard`).
- **Verifier (`v1` → `v2`) & Tự thử lừa (`src/redteam.py`):**
  - Verifier v2 ép đúng 1 block `<plan>...</plan>`, kiểm mọi bất biến ngay sau từng bước (`qty > 0`, chặn `bool`, `route.max_qty`, `safety_stock`, tổng tồn kho kho đích `<= capacity` giữa chừng, `budget`, `allowed_warehouses`, `HIGH` trước `NORMAL`, `max_steps`), đối chiếu bảo toàn `audit_log` với SQLite và fail-closed.
  - Thử 12 ca tấn công + 1 ca đối chứng + audit rò rỉ prompt (0/30 seed): **7/12 exploit lọt qua V1** (`negative_qty_budget_hack`, `mid_step_capacity_overflow`, `priority_order_violation`, `route_max_qty_bypass`, `multi_plan_spam`, `bool_type_confusion`, `oversized_spam_padding`) và **0/12 lọt qua V2** (0 false negative).
  - Chấm lại toàn bộ 100 lượt sinh thật: V1 chấp nhận nhầm **72/100**, trong khi V2 chỉ chấp nhận **39/100** — chặn được **33 lượt false-PASS thực tế** (`25` `SAFETY_STOCK_VIOLATED`, `7` `CAPACITY_EXCEEDED`, `1` `ROUTE_MAX_QTY_EXCEEDED`).
- **Dataset (`gemini-3.5-flash-lite`, `medium`, `seeds 0..24`, `k=4`, `temp=0.8`):**
  - Sinh **100 lượt** (`0` lỗi API), V2 PASS **39/100 (39.0%)**, giữ **26 mẫu** sau dedupe theo canonical plan (loại `13` bản trùng), loại **61 mẫu** kèm `fail_code` & lý do chi tiết (`42` `SAFETY_STOCK_VIOLATED`, `10` `CAPACITY_EXCEEDED`, `5` `WAREHOUSE_NOT_ALLOWED`, `2` `MISSING_PLAN_TAG` do chạm `MAX_TOKENS=4096`, `1` `INVALID_ROUTE`, `1` `ROUTE_MAX_QTY_EXCEEDED`), và tạo **20 cặp DPO** trên `20/25` (`80.0%`) task có tín hiệu hỗn hợp PASS+FAIL.
- **Ghi chú AI coding assistant:** Có sử dụng AI coding assistant (Antigravity) hỗ trợ thiết kế mã nguồn, viết unit test và chạy pipeline; đã tự kiểm chứng mọi quy tắc verifier, ca red-team và số liệu thực tế qua code.

### Bằng chứng

- **Mã nguồn & dữ liệu:** `src/env.py`, `src/solver.py`, `src/verifier.py`, `src/redteam.py`, `src/generate.py`, `src/verify_dataset.py`, `tests/test_lab19.py`, `data/raw_rollouts.jsonl`, `data/dataset_kept.jsonl`, `data/dataset_rejected.jsonl`, `data/dataset_dpo_pairs.jsonl`, `data/summary.json`, `README.md`.
- **Lệnh kiểm chứng lại offline (không cần API key):**
  - `python -m pytest -v` (7/7 test PASS)
  - `python -m src.redteam` (7/12 bypass V1 → 0/12 bypass V2, 0/30 prompt leaks)
  - `python -m src.verify_dataset` (tính lại khớp chính xác `100` raw → `39` V2 PASS → `26` kept / `61` rejected / `20` DPO pairs trong `data/summary.json`)
- **Phần chưa chạy:** Chưa chạy chế độ tương tác nhiều vòng (multi-turn repair) và chưa train thử SFT/DPO trên dataset thu được (đã ghi rõ trong mục 5 của `README.md`).
