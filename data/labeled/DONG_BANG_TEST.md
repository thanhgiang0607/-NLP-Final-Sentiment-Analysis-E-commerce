# Tập test đã đóng băng (12/12/2026)

**Không ai sửa nhãn tập test sau ngày này**, kể cả khi thấy mô hình "đúng mà bị chấm sai". Nhãn test chỉ dùng để chấm điểm cuối cùng.

| | |
|---|---|
| File đáp án | `data/labeled/test_w3_gold.jsonl` (600 câu, khớp `data/splits/test_ids.txt`) |
| Nội dung | 1.724 bộ ba: Tích cực 1.244, Tiêu cực 459, Trung lập 21; khía cạnh ẩn 405; 3 câu spam |
| Nguồn | Bản **gán chính** trong `labeling/exports/w3_final/w3_*_chinh.json` (Drive `exports/w3_final/`) |
| SHA-256 `test_w3_gold.jsonl` | `e3715e2d5e91753ceb02cf79e0efd09efc10674086d45eec53cab37f21ad9866` |

Kiểm tra file chưa bị đổi: `shasum -a 256 data/labeled/test_w3_gold.jsonl`

## Đã làm gì trước khi đóng băng

1. 4 người gán chính 600 câu (guideline v1, gợi ý từ lexicon), 180 câu gán chéo.
2. **Độ đồng thuận chính thức** (đo trước khi rà soát đáp án): bộ ba F1 **0,724**, Kappa theo từ 0,832
   (`reports/agreement/w3/`). Lần đo đầu, trước khi chuẩn hóa 16 chỗ lệch luật trong bản chéo của A: 0,702 (`reports/agreement/w3_goc/`).
3. Quét tự động cả 600 câu gán chính theo luật v1 → sửa **9 chỗ** (9 câu), xem tay 7 câu bị đánh dấu → sửa **1 câu** (681365: bỏ Spam nhầm).
   Danh sách: `reports/agreement/w3_final/w3_final_thay_doi.csv`, `w3_final_da_xem.csv`.
4. Không họp sửa từng câu lệch ranh giới. Khi báo cáo, ghi cả F1 khớp chính xác và F1 nới lỏng.

Lưu ý: số đồng thuận trong `reports/agreement/w3_final/w3_agreement.csv` được tính **sau** khi rà soát nên không dùng làm số chính thức.
