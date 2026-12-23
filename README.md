# Trích xuất ý kiến từ bình luận sản phẩm Tiki (ASTE tiếng Việt)

Đồ án cuối kỳ môn Xử lý ngôn ngữ tự nhiên. Từ một bình luận, hệ thống trích ra các bộ ba
**(cụm khía cạnh, cụm ý kiến, cảm xúc)**. Ví dụ:

> "Áo đẹp nhưng giao hàng chậm" → (Áo, đẹp, Tích cực), (giao hàng, chậm, Tiêu cực)

Khi câu không nêu khía cạnh, bộ ba có khía cạnh ẩn (∅), ví dụ "Rất đáng tiền" → (∅, đáng tiền, Tích cực).

Dự án chỉ dùng cho học tập. Nhóm không liên kết với Tiki.

## Cách làm

1. **Tìm cụm (gán nhãn BIO, 9 nhãn):** đánh dấu các cụm khía cạnh và các cụm ý kiến
   (Tích cực / Trung lập / Tiêu cực) trong câu.
2. **Nối cặp:** với mỗi cặp (khía cạnh, ý kiến) trong cùng câu, mô hình cho xác suất hai cụm đi với nhau.
3. **Ghép bộ ba:** mỗi cụm ý kiến chọn khía cạnh có xác suất cao nhất nếu xác suất đó ≥ ngưỡng θ.
   Nếu không có khía cạnh nào đạt ngưỡng, khía cạnh là ∅.

| Bước | Các mô hình đã thử |
|---|---|
| Tìm cụm | Luật + từ điển (baseline), CRF, BiLSTM-CRF, ViSoBERT |
| Nối cặp | Logistic Regression (LR), SVM, Random Forest (RF), ViSoBERT |

Ngoài ra dự án có:
- giải thích dự đoán của bộ nối cặp bằng SHAP và LIME, kiểm tra độ tin cậy của lời giải thích bằng phép xoá đặc trưng;
- gom các cụm khía cạnh thành chủ đề (giá, giao hàng, chất lượng…);
- web app Streamlit để demo.

## Dữ liệu

- Crawl từ API công khai của Tiki: 24 ngành hàng, 1.380 sản phẩm, 110.877 bình luận.
  Sau khi làm sạch còn 24.963 bình luận.
- Đã ẩn thông tin cá nhân trong nội dung bình luận (tên người, số điện thoại, email → `<NAME>`, `<PHONE>`, `<EMAIL>`)
  và không lưu tên hay ID người mua.
- Bốn thành viên tự gán nhãn trên Label Studio theo [guideline](labeling/guideline.md):

| Tập | Số câu | Ghi chú |
|---|---:|---|
| Train | 598 + 700 | 598 câu do người gán; 700 câu do LLM gán, người kiểm tra (vòng 1 active learning) |
| Val | 396 | dùng để chọn mô hình và tham số |
| Test | 597 | chỉ chấm **một lần** sau khi đã chốt mô hình |

Dữ liệu đã gán nằm trong `data/labeled/`. Dữ liệu thô (`data/raw/`) và mô hình đã train (`models/`) không đưa
lên git vì nặng; nhóm chia sẻ qua Google Drive.

## Kết quả chính (Triplet F1, khớp chính xác)

| Mô hình (tìm cụm + nối cặp) | Val | Test |
|---|---:|---:|
| Luật + từ điển | 0,443 | 0,488 |
| CRF + LR | 0,573 | 0,566 |
| BiLSTM-CRF + LR | 0,582 | **0,590** |
| ViSoBERT + ViSoBERT | 0,591 | 0,580 |

- ViSoBERT được train với 3 seed (Span F1 val 0,736 ± 0,002). Bảng trên dùng seed đã chọn trên val
  (tìm cụm seed 42, nối cặp seed 1).
- Paired bootstrap trên test:
  - Mọi mô hình học máy đều tốt hơn baseline luật (p < 0,0001).
  - BiLSTM-CRF + LR tốt hơn CRF + LR (p = 0,005).
  - ViSoBERT và BiLSTM-CRF + LR khác nhau không có ý nghĩa thống kê (p = 0,37).

Chi tiết nằm trong `reports/models/` và notebook `06_evaluation.ipynb`.

## Cấu trúc thư mục

```
src/crawler/        crawl bình luận Tiki
src/preprocessing/  làm sạch, ẩn thông tin cá nhân, teencode, tokenizer
labeling/           cấu hình Label Studio, guideline, lexicon, bôi nháp, chia tập, độ đồng thuận, active learning
src/models/         baseline luật, CRF, BiLSTM-CRF, ViSoBERT, bộ nối cặp, predict.py (pipeline đầy đủ)
src/evaluation/     độ đo ASTE, bootstrap, đường cong học, phân tích câu khó
src/explain/        SHAP, LIME, phép xoá đặc trưng
src/clustering/     gom khía cạnh thành chủ đề
app/                web app Streamlit
notebooks/          01 crawl → 08 gom chủ đề, chạy theo thứ tự số
reports/            bảng, hình, kết quả dùng trong báo cáo
```

## Cài đặt và chạy

Đã chạy được trên Python 3.13 và 3.14. ViSoBERT được train trên Colab (GPU T4). Các mô hình còn lại chạy được trên CPU.

```bash
python3 -m pip install -r requirements.txt

# Chép mô hình từ Drive vào models/ (crf_tagger.crfsuite, pairer_*.joblib, bilstm_crf.pt,
# visobert_tagger/, visobert_pair/)

# Trích bộ ba cho một câu
python3 src/models/predict.py --text "Áo đẹp nhưng giao hàng chậm"

# Chấm một mô hình trên val
python3 src/models/predict.py --tagger crf --pairer lr --data data/labeled/aste_val.jsonl --out pred.jsonl
python3 src/evaluation/aste_metrics.py --gold data/labeled/aste_val.jsonl --pred pred.jsonl

# Web app
streamlit run app/streamlit_app.py
```

Lệnh train từng mô hình được ghi ở đầu mỗi file trong `src/models/`.

## Phân công công việc

Cả bốn thành viên đều gán nhãn. Ngoài ra mỗi người phụ trách chính một mảng.

| Thành viên | Vai trò chính | Công việc | Số câu tự gán |
|---|---|---|---:|
| **Giang** (nhóm trưởng) | Dữ liệu, gom chủ đề, tích hợp | Crawl dữ liệu Tiki; làm sạch và ẩn thông tin cá nhân; EDA; gom khía cạnh thành chủ đề; chấm test một lần cho mọi mô hình và chạy paired bootstrap; đường cong học và phân tích câu khó; sửa lỗi tokenizer ViSoBERT; notebook 01, 02, 03, 07, 08; quản lý repo và duyệt PR | 397 |
| **Phúc** | Gán nhãn và web app | Cấu hình Label Studio; viết guideline (v0 → v1 sau pilot); đo độ đồng thuận (Cohen's kappa); xuất bộ dữ liệu từ Label Studio; web app Streamlit (trang sản phẩm, trang phân tích bình luận, trang tải CSV, hiển thị SHAP/LIME) | 479 |
| **Dũng** | Luật, ML truyền thống, đánh giá | Lexicon (v1, v2); bôi nháp bằng lexicon; chia tập và đóng băng ID test/val; active learning; baseline luật; CRF; bộ nối cặp LR/SVM/RF; độ đo ASTE ba cấp; notebook 04, 06 | 289 |
| **Hằng** | Deep learning và giải thích | Từ điển teencode; tokenizer; kiểm tra môi trường GPU; BiLSTM-CRF; ViSoBERT tìm cụm và nối cặp (3 seed, Colab T4); pipeline `predict.py`; SHAP, LIME và phép xoá đặc trưng; notebook 00, 05 | 426 |

Kế hoạch chi tiết theo tuần: [PROJECT_PLAN.md](PROJECT_PLAN.md), [TEAM_ASSIGNMENT.md](TEAM_ASSIGNMENT.md).
Quy ước Git: [CONTRIBUTING.md](CONTRIBUTING.md).

## Giấy phép

Mã nguồn theo giấy phép [MIT](LICENSE). Nội dung bình luận thuộc về người viết trên Tiki và chỉ dùng cho mục đích học tập.
