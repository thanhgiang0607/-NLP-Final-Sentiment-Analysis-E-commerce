# Guideline gán nhãn ASTE — v1 (sau pilot tuần 2)

> Ví dụ đánh dấu **[thật]** lấy từ dữ liệu Tiki (có `review_id`), **[tự đặt]** lấy từ kế hoạch.
> v0 rút ra từ 8 câu gán thử. v1 chốt 6 câu hỏi mở của v0 bằng kết quả pilot 100 câu (4 người gán độc lập, §10):
> mỗi luật ở §8 chọn theo **cách đa số người gán đã làm**, có ghi số người.

## 1. Mục tiêu

Với mỗi bình luận, rút ra các **bộ ba** `(cụm khía cạnh, cụm ý kiến, cảm xúc)`.

Ví dụ [thật]: *"Hàng ổn đóng gói khá cẩn thận, nhưng dịch vụ ship bên tiki hơi chán"* cho 3 bộ ba:


| Khía cạnh    | Ý kiến       | Cảm xúc  |
| ------------ | ------------ | -------- |
| Hàng         | ổn           | Tích cực |
| đóng gói     | khá cẩn thận | Tích cực |
| dịch vụ ship | hơi chán     | Tiêu cực |




## 2. Nguyên tắc chung

1. Đọc **cả câu** trước khi bôi.
2. Gán theo **ý thật của khách**, không theo số sao.
3. **Không sửa văn bản** trong Label Studio, kể cả lỗi chính tả (`phù hopjwj nh cầu` vẫn bôi nguyên). Nhãn lưu theo vị trí ký tự.
4. Không bôi dấu câu (`. , ! ?`) vào đầu hoặc cuối cụm từ.
5. Mỗi bộ ba = 1 khía cạnh + 1 ý kiến + **1 mũi tên nối**. Quên kéo mũi tên thì ý kiến bị hiểu thành khía cạnh ẩn.
6. **Mỗi từ chỉ có 1 nhãn.** Không bôi cùng một chữ vừa là `ASPECT` vừa là `OP_POS` (pilot có câu 13330571 bị bôi `xịn` 2 lần; BIO không biểu diễn được).
7. Bôi khía cạnh **chỉ khi có ý kiến về nó**. `shop` trong *"Tks shop"*, `giá` trong *"đánh giá"* không bôi.



## 3. Thao tác trong Label Studio


| Việc                                       | Cách làm                                                                                                                                                      |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bôi cụm khía cạnh                          | Phím `a`, bôi cụm từ                                                                                                                                          |
| Bôi ý kiến tích cực / trung lập / tiêu cực | Phím `p` / `u` / `n`, bôi cụm từ                                                                                                                              |
| Nối                                        | Chọn cụm khía cạnh → nút **Create Relation** (hoặc `Alt+R`) → bấm cụm ý kiến (mũi tên đi **từ khía cạnh sang ý kiến**, kể cả khi ý kiến đứng trước khía cạnh) |
| Gửi câu                                    | Nút **Submit** hoặc `Ctrl+Enter`                                                                                                                              |
| Câu không có ý kiến nào                    | Bấm **Submit** trống (không bấm Skip)                                                                                                                         |
| Câu spam                                   | Tích ô **Spam / vô nghĩa (loại bỏ)**, Submit (§7)                                                                                                             |
| Gợi ý có sẵn (từ tuần 3)                   | Là **gợi ý từ từ điển**, hay sai ranh giới: sửa / xoá / thêm cho đúng guideline rồi mới Submit                                                                |
| Xuất dữ liệu                               | Export kiểu **JSON**. **Không dùng JSON-MIN** vì mất quan hệ                                                                                                  |




## 4. Bốn loại nhãn


| Nhãn     | Là gì                                                                                                | Ví dụ [thật]                                                                                                |
| -------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `ASPECT` | Đối tượng được nhận xét                                                                              | `thời gian giao hàng`, `đóng gói`, `Giao hàng`, `dịch vụ ship`, `giá cả`                                    |
| `OP_POS` | Ý kiến tích cực. `ổn`**,** `ok` **là Tích cực**                                                      | `khá cẩn thận`, `xài tốt`, `cứng cáp`, `ổn`                                                                 |
| `OP_NEU` | Đánh giá mức trung bình: **mọi cụm có "tạm"** (`tạm ổn`, `tạm được`, `tạm chấp nhận`), `bình thường` | `tạm được` trong *"Hàng dùng tạm được"* (14195254), `bình thường` trong *"Sản phẩm bình thường"* (12862034) |
| `OP_NEG` | Ý kiến tiêu cực                                                                                      | `quá lâu`, `hơi chán`, `Dễ bị thấm nước`, `để cho có`                                                       |


Pilot: "tạm" được 3/4 người gán Trung lập (A, C, D), 1 người gán Tích cực. **"tạm" luôn là Trung lập.**

## 5. Quy tắc ranh giới cụm từ



### 5.1. Cụm khía cạnh

- Lấy **cụm từ ngắn nhất mà vẫn đủ nghĩa**, chỉ đúng thứ đang được đánh giá. Thường là cụm danh từ (`chất vải`, `giá cả`), nhưng cũng có thể là cụm động từ chỉ một hoạt động/dịch vụ (`đóng gói`, `Giao hàng`, `đổi hàng`). [thật]
- **Bỏ** phần chỉ "của ai, ở đâu, cái nào": `bên tiki`, `của shop`, `này`.
  - Đúng: `dịch vụ ship`, `shipper` (trong *"shipper của tiki"*, 3/4 người). Sai: `dịch vụ ship bên tiki`. [thật]
- Bôi **đối tượng được đánh giá**, không bôi chủ thể làm hành động.
  - *"Shop đóng gói cẩn thận"* → khía cạnh là `đóng gói`, không phải `Shop`. [thật]
- Danh từ ghép giữ nguyên: `chất vải`, `thời gian giao hàng`.
- **Động từ sử dụng không phải khía cạnh**: `uống`, `cầm`, `mặc`, `dùng` thuộc về cụm ý kiến (§5.2), không bôi `ASPECT`.
- Ý kiến dính liền sau danh từ thì tách ra: *"Hàng chính hãng"* → `Hàng` (ASPECT) + `chính hãng` (OP_POS), không bôi `Hàng chính hãng` thành khía cạnh.



### 5.2. Cụm ý kiến

Cụm ý kiến = **phần lõi** + các từ đi liền sau đây (nếu có), theo đúng thứ tự trong câu:


| Thành phần                                                                                         | Có lấy không  | Ví dụ [thật]                                                                                                         |
| -------------------------------------------------------------------------------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Động từ sử dụng** đứng ngay trước (`xài`, `dùng`, `sử dụng`, `mặc`, `chạy`, `đeo`, `ăn`, `uống`) | **Lấy**       | `chạy tốt` (16292654, 4/4), `mặc thoải mái` (2814178, 3/4), `sử dụng tốt` (12703708, 3/4), `xài tốt` (11565224, 3/4) |
| **Từ phủ định**                                                                                    | **Lấy**       | `không đảm bảo hàng mới`, `không bị trơn trượt`                                                                      |
| **"bị"** trước ý chê                                                                               | **Lấy**       | `bị nhòe`, `bị lằn mông`, `Dễ bị thấm nước`                                                                          |
| **Từ chỉ mức độ** trước/sau (`rất`, `hơi`, `khá`, `quá`, `cực kỳ`, `lắm`)                          | **Lấy**       | `khá cẩn thận`, `hơi chán`, `quá lâu`, `Cực kì hài lòng`                                                             |
| **"cũng"**                                                                                         | **Không lấy** | *"shipper của tiki cũng lịch sự"* → `lịch sự` (3/4)                                                                  |
| Chủ ngữ, trạng ngữ thời gian, vế điều kiện (`… thì`), từ nối (`là`, `mà`)                          | Không lấy     | *"thử dùng thì ổn"* → `ổn`                                                                                           |
| Tiểu từ cuối câu (`nhé`, `nha`, `ạ`, `á`, `thôi`)                                                  | Không lấy     | *"Mic cũng để cho có thôi"* → `để cho có`                                                                            |


- **Nhiều ý kiến nối bằng** `và` **/ dấu phẩy thì tách riêng**: *"dùng rất tốt và bền"* → `dùng rất tốt`, `bền` (3/4 người tách).
- Động từ sử dụng chỉ lấy khi **đi liền** với ý kiến (cho phép có từ mức độ/phủ định ở giữa: `dùng khá ổn`). Cách bởi `thì`, dấu phẩy… thì không lấy.
- Cụm ý kiến thường **1–4 từ**. Pilot: trung bình 2,3 từ ở 3/4 người. Cụm dài hơn 5 từ thì xem lại có đang ôm cả chủ ngữ / lý do / so sánh không.



## 6. Quy tắc nối

1. **Chỉ nối khi khía cạnh và ý kiến cùng một câu**. Không nối xuyên qua dấu chấm, `!`, `?` hay xuống dòng; nối qua dấu phẩy được.
  - *"Không có màng nilon cho hộp sản phẩm. Dễ bị thấm nước..."* → `Dễ bị thấm nước` để khía cạnh ẩn. [thật]
  - Pilot: 3/4 người không nối qua dấu chấm lần nào (§8 câu 2).
2. **Một khía cạnh nhiều ý kiến**: nối nhiều mũi tên từ cùng khía cạnh.
  - *"Dt xài tốt, đẹp, cứng cáp"* → `Dt` nối với cả `xài tốt`, `đẹp`, `cứng cáp` (3 mũi tên). [thật]
3. **Nhiều khía cạnh một ý kiến**: nối mỗi khía cạnh với ý kiến đó.
  - *"Cực kỳ hài lòng từ khâu đặt hàng, vận chuyển cho tới chất lượng"* → `Cực kỳ hài lòng` nối với `khâu đặt hàng`, `vận chuyển`, `chất lượng` (14106823, 4/4). [thật]
4. **Khía cạnh ẩn**: ý kiến không nói rõ khen cái gì thì **bôi ý kiến, không nối**.
  - *"Dễ sử dụng nhưng thời gian giao hàng quá lâu"* → `Dễ sử dụng` là OP_POS không nối. [thật]
  - *"Rất hài lòng!"* đứng riêng → không nối (3487837). [thật]



## 7. Các trường hợp đặc biệt


| Trường hợp                                     | Cách gán                                                                                          | Ví dụ                                                                                                                                                                                                                              |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Câu hỏi**                                    | Không bôi, Submit trống                                                                           | *"cho mình hỏi... có phải bản 365 ko?"* [thật]                                                                                                                                                                                     |
| **Mô tả khách quan**                           | Không bôi                                                                                         | *"Áo màu xanh, size M"* [tự đặt]                                                                                                                                                                                                   |
| **Mong muốn**                                  | Không bôi                                                                                         | *"Mong shop giao nhanh hơn"* [tự đặt]                                                                                                                                                                                              |
| **Ý định, lời hứa, lời khuyên**                | Không bôi                                                                                         | `sẽ ủng hộ shop`, `Đã mua lại lần 3`, `nên mua`, `Tiếp tục ủng hộ tiki` [thật] (§8 câu 6)                                                                                                                                          |
| **Chấm sao / điểm**                            | Không bôi                                                                                         | `vote 5*` (13416405), `đánh giá 5*` (11809711), `5*****`** (3003116): 3/4 người không bôi [thật]                                                                                                                                   |
| **Chưa dùng nên chưa đánh giá**                | Không bôi                                                                                         | *"chưa sử dụng nhiều nên không bàn chất lượng"* (13552880, 3/4) [thật]                                                                                                                                                             |
| **Kể sự việc ngụ ý chê**                       | Bôi OP_NEG, lấy vế ngắn nhất nói ra điều sai (§8 câu 3)                                           | `giao hàng ra màu trắng ngà` (19292696) [thật]                                                                                                                                                                                     |
| **Mỉa mai**                                    | Gán theo ý thật (tiêu cực)                                                                        | *"Giao nhanh thật, 2 tuần mới tới"* [tự đặt]                                                                                                                                                                                       |
| **Phủ định**                                   | Từ phủ định nằm **trong** cụm ý kiến                                                              | `không đảm bảo hàng mới` [thật]                                                                                                                                                                                                    |
| **Ý kiến về Tiki / sàn / giao hàng / đổi trả** | Bôi bình thường như ý kiến về sản phẩm                                                            | `hệ thống hay bị đơ`; *"Tiki exchange là hình thức ***"* (19547415) → bôi, không phải spam [thật]                                                                                                                                  |
| **Spam**                                       | Tích ô Spam, không bôi                                                                            | Quảng cáo, mời chào (*"AE qua nhóm mình săn sale…"*, 20223857), **kể cả khi có lẫn ý kiến thật** (20172079, 4/4 người). Câu viết cho đủ chữ để lấy xu, không có nội dung (*"đánh giá vui để được xu"*, 13085120) [thật] (§8 câu 4) |
| **Review viết bằng tiếng nước ngoài**          | Tích ô Spam, không bôi (mô hình chỉ học tiếng Việt). Tiếng Việt **không dấu** vẫn gán bình thường | *"These jeans are very comfortable…"* (3372001) [thật]                                                                                                                                                                             |
| **Tên người**                                  | Đã được ẩn thành `<NAME>`, không bôi. Thấy tên thật chưa bị ẩn thì ghi `review_id` báo Giang      | `<NAME>` [thật]                                                                                                                                                                                                                    |
| **Lỗi gõ, viết tắt, không dấu**                | Bôi nguyên văn                                                                                    | `phù hopjwj nh cầu`, `can than`, `giao hang` [thật]                                                                                                                                                                                |




## 8. Sáu câu hỏi mở của v0: đã chốt sau pilot


| #   | Câu hỏi                                                 | Luật v1                                                                                                                                                                            | Căn cứ từ pilot                                                                                               |
| --- | ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 1   | Có tính **động từ sử dụng** vào cụm ý kiến không?       | **Có**, khi đi liền ngay trước ý kiến: `xài tốt`, `chạy êm`, `mặc thoải mái`. Không lấy khi cách bởi `thì`: *"thử dùng thì ổn"* → `ổn`. Động từ sử dụng không bao giờ là khía cạnh | `máy chạy tốt` 4/4, `sử dụng tốt`, `xài tốt`, `mặc thoải mái` 3/4                                             |
| 2   | Có nối **qua dấu chấm** không?                          | **Không.** Ý kiến ở câu sau không có khía cạnh riêng thì để ẩn                                                                                                                     | 3/4 người không nối qua dấu chấm lần nào; luật đơn giản, dễ làm giống nhau                                    |
| 3   | Câu **kể sự việc ngụ ý chê** có bôi không, dài tới đâu? | **Có bôi** (OP_NEG). Lấy **vế ngắn nhất nói ra điều sai**, bỏ vế điều kiện phía trước: *"Đặt màu tím thì giao hàng ra màu trắng ngà"* → `giao hàng ra màu trắng ngà`, khía cạnh ẩn | 19292696: 4/4 có bôi, 2/4 chọn đúng vế này, 1 người ôm cả câu                                                 |
| 4   | Review **vừa quảng cáo vừa có ý kiến thật** có là spam? | **Có, là spam**: có nội dung quảng cáo / mời chào thì tích Spam cả câu. Review chê Tiki, sàn **không** phải spam                                                                   | 20172079: 4/4 tích Spam; 19547415: 2/4 bôi, 1 spam                                                            |
| 5   | **Ranh giới cụm ý kiến dài**                            | Lõi + động từ sử dụng + phủ định + "bị" + mức độ (§5.2). Không lấy "cũng", chủ ngữ, vế điều kiện, tiểu từ. Nhiều ý kiến thì tách                                                   | Lệch ranh giới là lỗi lớn nhất (bộ ba 0,519 → 0,700 khi nới lỏng); 3/4 người bỏ "cũng", tách "rất tốt và bền" |
| 6   | **Ý định / lời hứa / lời khuyên** có bôi không?         | **Không bôi**: `sẽ ủng hộ shop`, `mua lại`, `nên mua`, chấm sao                                                                                                                    | `Đã mua lại lần 3`, `vote 5`*, `thật sự nên mua`: 3/4 không bôi                                               |




## 9. Ví dụ đã gán (đáp án tham khảo)



### 9.1. 8 câu gán thử (v0, đã sửa theo luật v1)


| review_id | Câu                                                                                                                                          | Bộ ba                                                                                                                                                                                          |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 18418965  | Dễ sử dụng nhưng thời gian giao hàng quá lâu. Shop đóng gói cẩn thận                                                                         | (∅, Dễ sử dụng, +) · (thời gian giao hàng, quá lâu, −) · (đóng gói, cẩn thận, +)                                                                                                               |
| 16770197  | Hàng ổn đóng gói khá cẩn thận, nhưng dịch vụ ship bên tiki hơi chán                                                                          | (Hàng, ổn, +) · (đóng gói, khá cẩn thận, +) · (dịch vụ ship, hơi chán, −)                                                                                                                      |
| 20068874  | Không có màng nilon cho hộp sản phẩm. Dễ bị thấm nước và không đảm bảo hàng mới.                                                             | (hộp sản phẩm, Không có màng nilon, −) · (∅, Dễ bị thấm nước, −) · (∅, không đảm bảo hàng mới, −). Không nối qua dấu chấm (câu hỏi 2)                                                          |
| 20190530  | Giao hàng đúng như thời gian để xuất, hàng đóng gói cẩn thận, hàng đúng như mô tả, nhìn sản phẩm đúng cũng hãng nha, giá cả trả góp cũng tốt | (Giao hàng, đúng như thời gian để xuất, +) · (đóng gói, cẩn thận, +) · (hàng, đúng như mô tả, +) · (sản phẩm, đúng cũng hãng, +) · (giá cả trả góp, tốt, +). Bỏ "cũng" trước `tốt` (câu hỏi 5) |
| 16874154  | Dt xài tốt, đẹp, cứng cáp, sẽ ủng hộ shop nữa                                                                                                | (Dt, xài tốt, +) · (Dt, đẹp, +) · (Dt, cứng cáp, +). Không bôi `sẽ ủng hộ shop nữa`                                                                                                            |
| 19778668  | Hàng đẹp, thử dùng thì ổn, nhưng đặt mua màu trắng giao màu đen                                                                              | (Hàng, đẹp, +) · (Hàng, ổn, +) · (∅, giao màu đen, −). "thử dùng" cách bởi "thì" nên không lấy                                                                                                 |
| 11302991  | cho mình hỏi, ... có phải bản 365 ko?                                                                                                        | không có bộ ba                                                                                                                                                                                 |
| 20172079  | TỐP NHẬN HÀNG ĐẦU TIÊN... Bịp lắm nha... AE săn sale qua mình nhé                                                                            | Spam (câu hỏi 4)                                                                                                                                                                               |




### 9.2. Câu lấy từ pilot


| review_id | Câu                                                                                                                                | Bộ ba                                                                                                                  |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 16292654  | …hình ảnh đẹp, máy chạy tốt                                                                                                        | (hình ảnh, đẹp, +) · (máy, chạy tốt, +)                                                                                |
| 2814178   | …quần mặc thoải mái nhưng bị lằn mông bạn nào…                                                                                     | (quần, mặc thoải mái, +) · (quần, bị lằn mông, −)                                                                      |
| 14168032  | Mặc khá thoải mái. Chất lượng phù hợp giá…                                                                                         | (∅, Mặc khá thoải mái, +) · …                                                                                          |
| 15548973  | Đã mua lại lần 3, dùng rất tốt và bền, ngon nhé                                                                                    | (∅, dùng rất tốt, +) · (∅, bền, +) · (∅, ngon, +). Không bôi `Đã mua lại lần 3`                                        |
| 19315613  | Hàng chính hãng dùng khá ổn, độ bền còn xem thời gian…                                                                             | (Hàng, chính hãng, +) · (Hàng, dùng khá ổn, +)                                                                         |
| 11809711  | Đóng gói kỹ, có phiếu bảo hành, shipper của tiki cũng lịch sự! Chưa dùng thử nên tạm thời nhìn bên ngoài đánh giá 5*               | (Đóng gói, kỹ, +) · (shipper, lịch sự, +). Không bôi `đánh giá 5`*                                                     |
| 8613435   | Ko nhìn được, bị mờ, hình ảnh bị nhòe ko xem được…                                                                                 | (∅, Ko nhìn được, −) · (∅, bị mờ, −) · (hình ảnh, bị nhòe, −) · (hình ảnh, ko xem được, −) · …                         |
| 7919033   | …con này giá rẻ nên không đòi hỏi nhiều được… Mic cũng để cho có thôi…                                                             | (giá, rẻ, +) · (Mic, để cho có, −) · …                                                                                 |
| 19292696  | Đặt màu tím thì giao hàng ra màu trắng ngà, muốn hỗ trợ đổi hàng thì không hổ trợ. Còn trả hàng thì quy trình phức tạp, đợi dài cổ | (∅, giao hàng ra màu trắng ngà, −) · (đổi hàng, không hổ trợ, −) · (trả hàng, phức tạp, −) · (trả hàng, đợi dài cổ, −) |
| 14106823  | Cực kỳ hài lòng từ khâu đặt hàng, vận chuyển cho tới chất lượng sản phẩm…                                                          | (khâu đặt hàng, Cực kỳ hài lòng, +) · (vận chuyển, Cực kỳ hài lòng, +) · (chất lượng, Cực kỳ hài lòng, +)              |
| 13085120  | Mình đặt hộ nên chưa uống , đánh giá vui để được xu                                                                                | Spam                                                                                                                   |


Ký hiệu: `+` Tích cực, `−` Tiêu cực, `∅` khía cạnh ẩn. Câu gốc giữ nguyên chính tả ("để xuất", "cũng hãng", "hổ trợ").

## 10. Kết quả pilot (tuần 2)

4 người gán độc lập 100 câu theo v0, không có gợi ý; 97 câu dùng để so (3 câu có người tích Spam). Chi tiết: `reports/agreement/w2/`.


| Chỉ số (trung bình 6 cặp) | Khớp chính xác | Khớp nới lỏng |
| ------------------------- | -------------- | ------------- |
| Cụm khía cạnh             | 0,739          | 0,831         |
| Cụm ý kiến                | 0,685          | 0,901         |
| Cặp nối                   | 0,534          | 0,720         |
| **Bộ ba**                 | **0,519**      | 0,700         |


Kappa theo từ 0,683 (Fleiss 4 người: 0,680). Cảm xúc khớp 97,1% (Kappa 0,921) trên các cụm ý kiến hai người bôi trùng nhau.

Lệch chủ yếu ở **ranh giới cụm ý kiến** (0,685 → 0,901 khi nới lỏng), tiếp theo là **nối hay để ẩn**. Cảm xúc gần như không lệch. Các luật ở §5.2, §7 và §8 nhắm vào đúng hai chỗ này. Mục tiêu cho tập test tuần 3: **bộ ba ≥ 0,7**.