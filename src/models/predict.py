"""Ghép 2 giai đoạn thành bộ ba ASTE (PROJECT_PLAN §7.4, báo cáo mục 3.1.5–3.1.6).

Một hàm dùng chung cho đánh giá, active learning và app:
    from src.models.predict import Pipeline
    pipe = Pipeline(tagger="crf", pairer="lr")          # tagger: rule | crf | bilstm | visobert
    out = pipe.predict("Chất vải mỏng quá, shop tư vấn nhiệt tình")   # pairer: rule | lr | svm | rf | visobert
    # → {"spans": [...], "triplets": [{"aspect": {...} | None, "opinion": {...}, "polarity": "NEG", "score": 0.93}]}

Chấm một tổ hợp trên val (mặc định) hoặc test (chỉ chạy 1 lần cho mô hình cuối):
    python3 src/models/predict.py --tagger crf --pairer svm
    python3 src/models/predict.py --tagger visobert --pairer visobert --data data/labeled/aste_test.jsonl --out pred.jsonl
    python3 src/models/predict.py --text "Áo đẹp nhưng giao hàng chậm"

Định dạng đầu ra giống aste_*.jsonl nên chấm thẳng bằng src/evaluation/aste_metrics.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import (  # noqa: E402
    MODELS, VAL_FILE, assemble, evaluate_records, load_jsonl, to_span, write_jsonl,
)

TAGGERS = ("rule", "crf", "bilstm", "visobert")
PAIRERS = ("rule", "lr", "svm", "rf", "visobert")


def load_tagger(name: str):
    """Trả về đối tượng có .predict_many(texts) -> list[list[Span]]."""
    if name == "crf":
        from src.models.crf_tagger import CRFTagger
        return CRFTagger.load()
    if name == "bilstm":
        from src.models.bilstm_crf import BiLSTMCRFTagger
        return BiLSTMCRFTagger.load()
    if name == "visobert":
        from src.models.transformer_tagger import load_tagger as load_vs, predict_spans

        class _VS:
            def __init__(self):
                self.tok, self.model, self.dev = load_vs(MODELS / "visobert_tagger")

            def predict_many(self, texts):
                return predict_spans(texts, self.tok, self.model, self.dev)

            def predict(self, text):
                return self.predict_many([text])[0]
        return _VS()
    raise ValueError(f"tagger không hỗ trợ: {name}")


def load_pairer(name: str):
    """Trả về đối tượng có .score(text, spans) -> [(a, op, p)] và .threshold."""
    if name in ("lr", "svm", "rf"):
        from src.models.ml_pairing import Pairer
        return Pairer.load(name)
    if name == "visobert":
        from src.models.transformer_pairing import TransformerPairer
        return TransformerPairer.load()
    raise ValueError(f"pairer không hỗ trợ: {name}")


class Pipeline:
    def __init__(self, tagger: str = "crf", pairer: str = "lr", threshold: float | None = None):
        if (tagger == "rule") != (pairer == "rule"):
            raise ValueError("Baseline luật tự tìm cụm và tự nối: dùng --tagger rule --pairer rule")
        self.names = (tagger, pairer)
        if tagger == "rule":
            from src.models import rule_baseline
            self._rule = rule_baseline
            self.tagger = self.pairer = None
            self.threshold = 0.5
        else:
            self._rule = None
            self.tagger = load_tagger(tagger)
            self.pairer = load_pairer(pairer)
            self.threshold = self.pairer.threshold if threshold is None else threshold

    def predict_many(self, texts: list[str]) -> list[dict]:
        if self._rule:
            return [self._rule.predict(t) for t in texts]
        all_spans = self.tagger.predict_many(texts)
        return [assemble(spans, self.pairer.score(t, spans), self.threshold) for t, spans in zip(texts, all_spans)]

    def predict(self, text: str) -> dict:
        return self.predict_many([text])[0]

    def triplets(self, text: str) -> list[tuple[str | None, str, str]]:
        """Dạng gọn cho app: [(khía cạnh | None, ý kiến, POS/NEU/NEG)]."""
        return [((t["aspect"] or {}).get("text"), t["opinion"]["text"], t["polarity"])
                for t in self.predict(text)["triplets"]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tagger", default="crf", choices=TAGGERS)
    ap.add_argument("--pairer", default="lr", choices=PAIRERS)
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--data", type=Path, default=VAL_FILE)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--text", help="dự đoán 1 câu rồi thoát")
    a = ap.parse_args()
    pipe = Pipeline(a.tagger, a.pairer, a.threshold)
    if a.text:
        print(json.dumps(pipe.predict(a.text), ensure_ascii=False, indent=1))
        return
    if "test" in a.data.name:
        print("! Đang chấm trên TEST: chỉ chạy một lần cho mỗi mô hình cuối cùng, sau khi đã chốt mọi lựa chọn trên val.")
    gold = load_jsonl(a.data)
    preds = [{"review_id": g["review_id"], **p} for g, p in zip(gold, pipe.predict_many([g["content"] for g in gold]))]
    from aste_metrics import report
    print(f"{a.tagger} + {a.pairer} trên {a.data.name} (ngưỡng {pipe.threshold})")
    report(evaluate_records(preds, gold))
    if a.out:
        write_jsonl(a.out, preds)
        print(f"→ {a.out}")


if __name__ == "__main__":
    main()
