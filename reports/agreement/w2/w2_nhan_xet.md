# Nhận xét kết quả đồng thuận pilot (tuần 2)

4 người (A Giang, B Phúc, C Dũng, D Hằng) gán cùng 100 câu, theo `guideline.md` v0, không có gợi ý. 97 câu được dùng để so sánh (3 câu bị loại vì có người đánh dấu spam). Số liệu lấy từ `w2_agreement.csv` và `w2_disagreements.csv` (cùng thư mục).

| Chỉ số | Khớp chính xác | Khớp nới lỏng |
|---|---|---|
| Cụm khía cạnh | 0,739 | 0,831 |
| Cụm ý kiến | 0,685 | 0,901 |
| Cặp nối | 0,534 | 0,720 |
| Bộ ba (số chính) | 0,519 | 0,700 |

- Kappa theo từ (BIO): **0,683** (trung bình các cặp), **Fleiss 0,680** (cả 4 người cùng lúc).
- Cảm xúc: trên các cụm ý kiến mà 2 người **bôi trùng nhau**, khớp 97,1% (Kappa 0,921). Con số này không tính các cụm chỉ một người bôi.
- "Khớp nới lỏng": hai cụm chỉ cần chồng lên nhau, không cần trùng đúng vị trí.

## Nhận xét chung

- **Cảm xúc** nhóm gán gần như giống nhau, không phải vấn đề.
- **Chỗ lệch chính là ranh giới cụm ý kiến.** Cụm ý kiến tăng từ 0,685 lên 0,901 và bộ ba từ 0,519 lên 0,700 khi chỉ cần các cụm chồng nhau. Nghĩa là mọi người thấy cùng một ý nhưng cắt dài ngắn khác nhau.
- **Việc nối chưa thống nhất.** Cặp nối khớp nới lỏng (0,720) vẫn thấp hơn rõ so với cụm khía cạnh (0,831) và cụm ý kiến (0,901): ngoài ranh giới, còn có chỗ người nối khía cạnh, người để ẩn.
- 95/97 câu có ít nhất một cặp gán khác nhau (488 dòng trong `w2_disagreements.csv`).
- Điểm bộ ba 0,519 thấp hơn mục tiêu 0,7 của tập test. Với pilot thì chấp nhận được, vì mục đích là tìm ra chỗ guideline chưa rõ hoặc chưa được làm theo.

## Theo từng cặp

| Cặp | Bộ ba (chính xác) | Bộ ba (nới lỏng) |
|---|---|---|
| A–C | 0,588 | 0,784 |
| A–D | 0,595 | 0,757 |
| C–D | 0,586 | 0,731 |
| A–B | 0,457 | 0,660 |
| B–C | 0,479 | 0,662 |
| B–D | 0,410 | 0,609 |

Các cặp có B (0,41 đến 0,48) thấp hơn các cặp còn lại (khoảng 0,59). Hai nguyên nhân chính đều là **gán lệch so với guideline v0**, không phải guideline thiếu luật:

| | A | B | C | D | Luật trong guideline v0 |
|---|---|---|---|---|---|
| Cụm ý kiến mở đầu bằng từ chỉ mức độ (`rất`, `hơi`, `khá`, `quá`...) | 50 | 28 | 39 | 52 | §5.2: cụm ý kiến **gồm** từ phủ định và từ chỉ mức độ đi liền (`khá cẩn thận`, `hơi chán`, `quá lâu`) |
| Cụm có "tạm" gán Trung lập / Tích cực | 5 / 0 | 0 / 5 | 5 / 0 | 4 / 1 | §4: `tạm được` là **OP_NEU** |

B cũng gán ít bộ ba nhất (275, so với A 298, C 284, D 310).

## Câu lệch nhiều nhất (xem ở buổi họp)

Cả 15 câu đều lệch ở **cả 6 cặp**. Cột cuối là tổng số bộ ba chỉ một người trong cặp có, cộng qua 6 cặp. Phần lớn là câu dài, nhiều ý.

| review_id | Câu (đầu câu) | Bộ ba lệch |
|---|---|---|
| 2687469 | Áo rất đẹp, chất lượng tốt, có logo thương hiệu uy tín, mình… | 60 |
| 9564675 | Gần 2 năm trước mình mua đôi màu da bò, mang thích quá, giờ… | 45 |
| 14783364 | Màu trắng nhưng đc cái khó bị bẩn. Kiểu màu trắng sữa. Chất… | 45 |
| 7919033 | Ông nào chê tai nghe không được như ý thì là do tiền nào của… | 44 |
| 11042132 | Cắm sim vào là chạy ngon Thao tác thay đổi pass dễ dàng và n… | 42 |
| 15211451 | Giao hàng rất nhanh, có hộp và phụ kiện kèm theo rất đẹp, rấ… | 42 |
| 14473853 | Trước mình mua dùng thử dòng 25g thấy nhẹ mặt ráo nhanh quyế… | 40 |
| 19292696 | Đặt màu tím thì giao hàng ra màu trắng ngà, muốn hỗ trợ đổi… | 40 |
| 2692827 | Mình mua về để đựng nước sôi vì thấy nhựa PP chịu nhiệt tốt… | 38 |
| 8613435 | Ko nhìn được, bị mờ, hình ảnh bị nhòe ko xem được gây phản c… | 38 |
| 10902370 | Viên giặt 3in1 tiện lợi vô cùng, nhanh hơn hẳn nước giặt hay… | 36 |
| 6333291 | Ban đầu rờ vào thì vải khá mịn và mát, cá nhân mình thấy mỏn… | 31 |
| 2543224 | Mình đặt lúc hơn12h mà 2h đã giao rồi, với giá này thì máy i… | 30 |
| 13330571 | Hàng đẹp. Chất lượng, Chất da xịn mền nói chung rất là ưng.… | 28 |
| 14106823 | Cực kỳ hài lòng từ khâu đặt hàng, vận chuyển cho tới chất lư… | 26 |

Xem chi tiết từng cặp: lọc `review_id` trong `w2_disagreements.csv` (cột `only_1`, `only_2`).

## Đề xuất cho buổi họp

1. **Nhắc lại luật đã có** (không cần bàn lại): từ chỉ mức độ nằm trong cụm ý kiến (§5.2); "tạm ổn", "tạm được", "tạm chấp nhận" là Trung lập (§4). Không gán lại pilot (số đồng thuận pilot giữ nguyên để báo cáo); từ đợt test tuần 3 cả nhóm gán theo hai luật này.
2. **Chốt 6 câu hỏi mở ở `guideline.md` §8.** Hai chỗ lệch thấy trong pilot thuộc các câu hỏi này:
   - cụm ý kiến dài lấy đến đâu → câu hỏi 5;
   - khi nào nối khía cạnh, khi nào để ẩn (nhất là qua dấu chấm) → câu hỏi 2. Lấy ví dụ từ bảng câu lệch ở trên.
3. Xem lần lượt 15 câu ở bảng trên và thống nhất đáp án, đưa vào §9 của guideline v1.
