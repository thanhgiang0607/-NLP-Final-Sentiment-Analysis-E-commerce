# Tập val đã đóng băng (15/12/2026)

**Không ai sửa nhãn tập val sau ngày này.** Val dùng để chọn mô hình, chỉnh tham số và đo Triplet F1 sau mỗi vòng active learning; nhãn đổi giữa chừng thì các vòng không so được với nhau.

| | |
|---|---|
| File đáp án | `data/labeled/val_w4_gold.jsonl` (400 câu, khớp `data/splits/val_ids.txt`) |
| Nội dung | 1.211 bộ ba: Tích cực 854, Tiêu cực 343, Trung lập 14; khía cạnh ẩn 323; 4 câu spam |
| Người gán chính | A 110, B 127, C 52, D 111 câu |
| Nguồn | Bản **gán chính đã rà soát** trong `labeling/exports/w4/w4_*_chinh.json` (Drive `exports/w4/`) |
| SHA-256 `val_w4_gold.jsonl` | `6a3313e1aa2fc9fec3a3fccdf2d4a60d9658889b94644f16908958a2618f14fe` |

Kiểm tra file chưa bị đổi: `shasum -a 256 data/labeled/val_w4_gold.jsonl`

`labeling/ls_to_dataset.py` dừng lại nếu nhãn val (hoặc test) khác file đáp án.

## Đã làm gì trước khi đóng băng

1. 4 người gán chính 1.000 câu w4 (val 400 + train 600, guideline v1, gợi ý từ lexicon), 152 câu gán chéo.
2. **Độ đồng thuận w4** (đo trên 150 câu gán chéo): bộ ba F1 **0,722**, F1 nới lỏng 0,831, Kappa theo từ 0,857 (`reports/agreement/w4/`).
   Rà soát chỉ sửa bản gán chính, không đụng câu gán chéo, nên số này không đổi trước/sau rà soát.
3. Sửa tay 4 câu gán sai kiểu nhãn (2 ý kiến nối nhau, cụm chồng nhau): 11614648, 15927099, 4662125, 14708064.
4. Quét tự động cả 1.000 câu gán chính theo luật v1 (giống tập test) → sửa 27 chỗ (24 câu; 14 câu val). Danh sách: `reports/agreement/w4/w4_ra_soat_tu_dong.csv`.
5. Xem tay 13 câu val bị đánh dấu → sửa 6 câu (`w4_ra_soat_tay.csv`): bỏ cụm chấm sao / lời khuyên / ý định (`Xứng đáng 5 sao`, `Nên mua`, `sẽ quay lại lần nữa`, `chấm 6 sao`), bỏ khía cạnh `tiki trading`, bỏ tích Spam nhầm ở 1 câu không có ý kiến (5995261).
   Các câu train bị đánh dấu (`w4_can_xem.csv`) chưa xem tay: train không đóng băng, có thể sửa sau.

## Tập train

**Không đóng băng**: đợt 2 (tuần 5) thêm ~1.400 câu active learning vào train. 598 câu train đợt 1 được chốt bằng commit git.
