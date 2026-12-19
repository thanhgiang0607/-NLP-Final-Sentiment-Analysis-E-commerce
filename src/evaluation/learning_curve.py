"""Đường cong học (Chương 4, mục 4.5): CRF + LR huấn luyện trên một phần tập train, đo Triplet F1 trên Validation.

  - Lấy ngẫu nhiên 25 / 50 / 75 / 100% của 1.298 câu train (598 người gán + 700 LLM gán), mỗi mức 3 seed
    (mức 100% chỉ 1 lần vì không có ngẫu nhiên).
  - Thêm điểm "chỉ 598 câu người gán" để so với khi bổ sung 700 câu LLM gán.
  - Mỗi lần: train CRF (c1 = 0,1, c2 = 0,05) và LR (C = 1), chọn ngưỡng θ trên val như pipeline chính.
Mô hình tạm được lưu trong thư mục tạm, KHÔNG ghi đè models/. Chỉ dùng Validation, không dùng Test.

    python3 src/evaluation/learning_curve.py      # → reports/models/learning_curve.json (vài phút trên CPU)
"""
import json
import random
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import DATA, REPORTS, TRAIN_FILES, VAL_FILE, assemble, evaluate_records, load_jsonl  # noqa: E402
from src.models.crf_tagger import CRFTagger  # noqa: E402
from src.models.ml_pairing import Pairer, pair_f1_gold, tune_threshold  # noqa: E402

FRACS, SEEDS = (0.25, 0.5, 0.75, 1.0), (42, 1, 2)


def run(rows, val, tmp, tag):
    t0 = time.time()
    tagger = CRFTagger.train(rows, Path(tmp) / f"{tag}.crfsuite")
    pairer = Pairer.fit(rows, "lr")
    pairer.threshold = tune_threshold(pairer, val)
    texts = [r["content"] for r in val]
    preds = [assemble(s, pairer.score(t, s), pairer.threshold) for t, s in zip(texts, tagger.predict_many(texts))]
    r = evaluate_records([{"review_id": g["review_id"], **p} for g, p in zip(val, preds)], val)
    return {"n_train": len(rows), "span_f1": round(r["span"]["f1"], 4), "pair_f1_gold": pair_f1_gold(pairer, val)["f1"],
            "triplet_f1": round(r["triplet"]["f1"], 4), "nguong": pairer.threshold, "giay": round(time.time() - t0)}


def main():
    train, val = load_jsonl(TRAIN_FILES), load_jsonl(VAL_FILE)
    human = load_jsonl(DATA / "aste_train.jsonl")
    out = {"mo_hinh": "CRF + LR", "tap_danh_gia": "validation", "muc": []}
    with tempfile.TemporaryDirectory() as tmp:
        r = run(human, val, tmp, "human")
        out["chi_nguoi_gan"] = r
        print("598 câu người gán:", r, flush=True)
        for f in FRACS:
            for s in (SEEDS if f < 1 else SEEDS[:1]):
                rows = random.Random(s).sample(train, round(f * len(train))) if f < 1 else train
                r = {"ti_le": f, "seed": s, **run(rows, val, tmp, f"{f}_{s}")}
                out["muc"].append(r)
                print(r, flush=True)
    p = REPORTS / "models" / "learning_curve.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", p)


if __name__ == "__main__":
    main()
