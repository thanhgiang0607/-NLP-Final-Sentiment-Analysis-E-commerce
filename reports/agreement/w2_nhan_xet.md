# Nhận xét kết quả đồng thuận pilot (tuần 2)

4 người (A, B, C, D) gán cùng 100 câu, trong đó 97 câu được dùng để so sánh (3 câu bị loại vì có người đánh dấu spam). Số liệu lấy từ `w2_agreement.csv` và `w2_disagreements.csv`.

| Chỉ số | Khớp chính xác | Khớp nới lỏng |
|---|---|---|
| Cụm khía cạnh | 0,739 | 0,831 |
| Cụm ý kiến | 0,685 | 0,901 |
| Cặp nối | 0,534 | 0,720 |
| Bộ ba (số chính) | 0,519 | 0,700 |

Cảm xúc khớp khoảng 97% (Kappa 0,921).

## Nhận xét chung

- **Cảm xúc** nhóm gán gần như giống nhau, không phải vấn đề.
- **Chỗ lệch chính là ranh giới cụm ý kiến.** Điểm bộ ba tăng từ 0,519 lên 0,700 khi chỉ cần các cụm chồng nhau, nghĩa là mọi người thấy cùng một ý nhưng cắt dài ngắn khác nhau.
- **Việc nối chưa thống nhất** (0,534): có người nối khía cạnh, có người để ẩn.
- Điểm bộ ba 0,519 thấp hơn mục tiêu 0,7 của tập test. Với pilot thì chấp nhận được, vì mục đích là tìm ra chỗ guideline chưa rõ.
- Các cặp có B (0,41 đến 0,48) thấp hơn cặp A–C, A–D, C–D (khoảng 0,59). Nguyên nhân chính là B hay bỏ từ chỉ mức độ khỏi cụm ý kiến và chọn Tích cực cho những câu "tạm ổn".

## Đề xuất chốt ở buổi họp

- Từ chỉ mức độ (`rất`, `hơi`, `khá`) có nằm trong cụm ý kiến không.
- "Tạm ổn", "tạm chấp nhận" là Trung lập hay Tích cực.
- Cụm ý kiến dài thì lấy đến đâu.
- Khi nào nối khía cạnh, khi nào để ẩn.
- Cùng 6 câu hỏi mở ở `guideline.md` §8.
