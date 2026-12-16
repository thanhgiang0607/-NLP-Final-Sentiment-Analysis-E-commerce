"""Nối quan hệ khía cạnh – ý kiến bằng học máy truyền thống (giai đoạn 2, PROJECT_PLAN §7.2).

Mỗi cặp ứng viên (khía cạnh, ý kiến) trong cùng câu là 1 mẫu: nối (1) / không nối (0).
Ba bộ phân loại dùng chung bộ đặc trưng: Logistic Regression, Linear SVM, Random Forest.

    python3 src/models/ml_pairing.py train --model lr            # lr | svm | rf
    python3 src/models/ml_pairing.py train --model all           # cả 3, in bảng so sánh
    python3 src/models/ml_pairing.py train --model svm --human-only

Mỗi mô hình được đo 2 cách trên val:
  (1) Pair F1 trên CỤM VÀNG → lỗi của riêng bước nối;
  (2) Triplet F1 đầu-cuối với cụm do CRF dự đoán (models/crf_tagger.crfsuite) → tổ hợp CRF + X.
Ngưỡng nối được chỉnh trên val (cụm vàng) rồi lưu kèm mô hình.

Dùng trong code:
    from src.models.ml_pairing import Pairer
    pairer = Pairer.load("lr")                           # models/pairer_lr.joblib
    scored = pairer.score(text, spans)                   # [(khía cạnh, ý kiến, xác suất nối)]

Kết quả: models/pairer_{lr,svm,rf}.joblib và reports/models/pairing_val.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import (  # noqa: E402
    ASPECT, DATA, MODELS, REPORTS, TRAIN_FILES, VAL_FILE, assemble, candidate_pairs, gold_links, gold_spans,
    link_key, load_jsonl, sent_ids, tok_range,
)
from ls_common import Span, words  # noqa: E402
from preannotate import canon  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402

CONTRAST = {"nhưng", "tuy", "mà", "còn", "song"}
REPORT_PATH = REPORTS / "models" / "pairing_val.json"
KINDS = ("lr", "svm", "rf")


def pair_features(text: str, spans: list[Span]) -> list[tuple[Span, Span, dict]]:
    """Đặc trưng của mọi cặp ứng viên trong câu (Bảng 3.3 của báo cáo)."""
    toks = words(text)
    low = [canon(text[a:b]) for a, b in toks]
    sid = sent_ids(text, toks)
    pos = {s: tok_range(s, toks) for s in spans}
    asps = [s for s in spans if s.label == ASPECT]
    out = []
    for a, op in candidate_pairs(text, spans):
        oa, ob = pos[op]
        same = [x for x in asps if sid[pos[x][0]] == sid[oa]]
        gaps = {x: max(pos[x][0] - ob, oa - pos[x][1], 0) for x in same}
        before = [x for x in same if pos[x][1] <= oa]
        after = [x for x in same if pos[x][0] >= ob]
        aa, ab = pos[a]
        lo, hi = (ab, oa) if ab <= oa else (ob, aa)
        between = low[lo:hi]
        g = gaps[a]
        f = {
            "gap": min(g, 10), "gap_log": math.log1p(g), "adjacent": g == 0, "asp_before": ab <= oa,
            "nearest": g == min(gaps.values()),
            "nearest_before": bool(before) and a == max(before, key=lambda s: pos[s][0]),
            "nearest_after": bool(after) and a == min(after, key=lambda s: pos[s][0]),
            "asp_between": sum(lo <= pos[s][0] < hi for s in asps if s != a),
            "op_between": sum(lo <= pos[s][0] < hi for s in spans if s.label != ASPECT and s != op),
            "comma": "," in between, "contrast": any(w in CONTRAST for w in between),
            "pol=" + op.label: 1, "n_asp": len(same), "n_op_sent": sum(s.label != ASPECT and sid[pos[s][0]] == sid[oa] for s in spans),
            "asp=" + canon(a.text): 1, "asp_len": min(ab - aa, 5), "op_len": min(ob - oa, 6),
            "op_first=" + low[oa]: 1,
        }
        for w in set(between[:6]):  # bag-of-words các từ ở giữa (tối đa 6 từ đầu)
            f["bw=" + w] = 1
        f["dir_gap"] = f"{'A' if f['asp_before'] else 'O'}{min(g, 4)}"
        out.append((a, op, f))
    return out


def make_classifier(kind: str):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    if kind == "lr":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    if kind == "svm":
        return LinearSVC(class_weight="balanced", C=0.1, max_iter=20000)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=-1, random_state=42)
    raise ValueError(kind)


class Pairer:
    def __init__(self, kind: str, vec, clf, threshold: float = 0.5):
        self.kind, self.vec, self.clf, self.threshold = kind, vec, clf, threshold

    # ----- huấn luyện / lưu -----
    @classmethod
    def fit(cls, rows: list[dict], kind: str) -> "Pairer":
        from sklearn.feature_extraction import DictVectorizer
        X, y = [], []
        for r in rows:
            gold = gold_links(r)
            for a, op, f in pair_features(r["content"], gold_spans(r)):
                X.append(f)
                y.append(int(link_key(a, op) in gold))
        vec = DictVectorizer()
        clf = make_classifier(kind)
        clf.fit(vec.fit_transform(X), y)
        return cls(kind, vec, clf)

    def save(self, path: Path | None = None) -> Path:
        path = path or MODELS / f"pairer_{self.kind}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kind": self.kind, "vec": self.vec, "clf": self.clf, "threshold": self.threshold}, path)
        return path

    @classmethod
    def load(cls, kind_or_path: str | Path = "lr") -> "Pairer":
        p = Path(kind_or_path)
        if not p.suffix:
            p = MODELS / f"pairer_{kind_or_path}.joblib"
        d = joblib.load(p)
        return cls(d["kind"], d["vec"], d["clf"], d["threshold"])

    # ----- dự đoán -----
    def proba(self, feats: list[dict]) -> np.ndarray:
        X = self.vec.transform(feats)
        if self.kind == "svm":  # SVM không có xác suất: đưa khoảng cách tới siêu phẳng qua sigmoid
            return 1 / (1 + np.exp(-self.clf.decision_function(X)))
        return self.clf.predict_proba(X)[:, 1]

    def score(self, text: str, spans: list[Span]) -> list[tuple[Span, Span, float]]:
        cands = pair_features(text, spans)
        if not cands:
            return []
        probs = self.proba([f for *_, f in cands])
        return [(a, op, float(p)) for (a, op, _), p in zip(cands, probs)]

    def predict(self, text: str, spans: list[Span]) -> dict:
        return assemble(spans, self.score(text, spans), self.threshold)

    def coefficients(self, k: int = 15) -> dict:
        """Giải thích toàn cục (§8.2): hệ số LR/SVM hoặc độ quan trọng của RF."""
        names = self.vec.get_feature_names_out()
        w = self.clf.feature_importances_ if self.kind == "rf" else self.clf.coef_[0]
        order = np.argsort(w)
        return {"noi": [(names[i], round(float(w[i]), 3)) for i in order[::-1][:k]],
                "khong_noi": [(names[i], round(float(w[i]), 3)) for i in order[:k]] if self.kind != "rf" else []}


# ---------- đánh giá ----------

def pair_f1_gold(pairer: Pairer, rows: list[dict], threshold: float | None = None) -> dict:
    """Pair F1 khi cho trước cụm vàng (đo riêng bước nối, có cả quy tắc ghép của mục 3.1.5)."""
    thr = pairer.threshold if threshold is None else threshold
    tp = n_p = n_g = 0
    for r in rows:
        out = assemble(gold_spans(r), pairer.score(r["content"], gold_spans(r)), thr)
        P = {(t["aspect"]["start"], t["aspect"]["end"], t["opinion"]["start"], t["opinion"]["end"])
             for t in out["triplets"] if t["aspect"]}
        G = gold_links(r)
        tp, n_p, n_g = tp + len(P & G), n_p + len(P), n_g + len(G)
    p, rr = (tp / n_p if n_p else 0.0), (tp / n_g if n_g else 0.0)
    return {"p": round(p, 4), "r": round(rr, 4), "f1": round(2 * p * rr / (p + rr), 4) if p + rr else 0.0}


def tune_threshold(pairer: Pairer, rows: list[dict]) -> float:
    grid = [round(x, 2) for x in np.arange(0.2, 0.81, 0.05)]
    best = max(grid, key=lambda t: (pair_f1_gold(pairer, rows, t)["f1"], -abs(t - 0.5)))
    return best


def end_to_end(pairer: Pairer, rows: list[dict], tagger) -> dict:
    from src.models.common import evaluate_records
    preds = [pairer.predict(r["content"], tagger.predict(r["content"])) for r in rows]
    res = evaluate_records(preds, rows)
    return {k: round(res[k]["f1"], 4) for k in ("span", "pair", "triplet", "  POS", "  NEU", "  NEG",
                                                "  khía cạnh rõ", "  khía cạnh ẩn", "  0–2 từ", "  3–5 từ", "  ≥ 6 từ")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", default="all", choices=KINDS + ("all",))
    t.add_argument("--train", nargs="+", type=Path, default=TRAIN_FILES)
    t.add_argument("--human-only", action="store_true")
    t.add_argument("--val", type=Path, default=VAL_FILE)
    t.add_argument("--no-e2e", action="store_true", help="bỏ đo đầu-cuối với CRF")
    a = ap.parse_args()

    train = load_jsonl([DATA / "aste_train.jsonl"] if a.human_only else a.train)
    val = load_jsonl(a.val)
    tagger = None
    if not a.no_e2e:
        from src.models.crf_tagger import MODEL_PATH, CRFTagger
        if MODEL_PATH.exists():
            tagger = CRFTagger.load()
        else:
            print("! Chưa có models/crf_tagger.crfsuite (chạy crf_tagger.py train trước) → bỏ đo đầu-cuối")
    kinds = KINDS if a.model == "all" else (a.model,)
    report = {}
    print(f"Train: {len(train)} câu · Val: {len(val)} câu")
    print(f"{'Mô hình':8}{'ngưỡng':>8}{'Pair F1 (cụm vàng)':>20}{'Span':>8}{'Pair':>8}{'Triplet':>9}")
    for k in kinds:
        pairer = Pairer.fit(train, k)
        pairer.threshold = tune_threshold(pairer, val)
        gold = pair_f1_gold(pairer, val)
        e2e = end_to_end(pairer, val, tagger) if tagger else {}
        path = pairer.save()
        report[k] = {"threshold": pairer.threshold, "pair_gold_spans": gold, "crf_end_to_end": e2e,
                     "top_features": pairer.coefficients(10), "model": str(path.name)}
        print(f"{k:8}{pairer.threshold:>8}{gold['f1']:>20.3f}"
              + (f"{e2e['span']:>8.3f}{e2e['pair']:>8.3f}{e2e['triplet']:>9.3f}" if e2e else ""))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(REPORT_PATH.read_text()) if REPORT_PATH.exists() else {}
    old.update(report)
    REPORT_PATH.write_text(json.dumps(old, ensure_ascii=False, indent=1))
    print(f"→ models/pairer_*.joblib, {REPORT_PATH}")


if __name__ == "__main__":
    main()
