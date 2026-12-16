"""CRF tìm cụm từ (giai đoạn 1, PROJECT_PLAN §7.2): mỗi từ của words() nhận 1 trong 9 nhãn BIO.

    python3 src/models/crf_tagger.py train                   # train trên aste_train + aste_train_llm, đo trên val
    python3 src/models/crf_tagger.py train --human-only      # chỉ 598 câu người gán
    python3 src/models/crf_tagger.py grid                    # dò c1, c2 trên val
    python3 src/models/crf_tagger.py eval --data data/labeled/aste_val.jsonl
    python3 src/models/crf_tagger.py token-lr                # đối chứng: Logistic Regression đoán từng từ độc lập

Dùng trong code:
    from src.models.crf_tagger import CRFTagger
    tagger = CRFTagger.load()                      # models/crf_tagger.crfsuite
    spans = tagger.predict("Áo mặc mát, giao hàng nhanh")   # list[Span]

Đặc trưng mỗi từ: từ (chữ thường), từ đã chuẩn hoá teencode/emoji (tokenizer.normalize_word), cửa sổ ±2 từ,
bigram, nhãn gợi ý của lexicon (preannotate) ±2, viết hoa, chữ số, dấu câu, đầu câu, từ phủ định / mức độ.
Kết quả: models/crf_tagger.crfsuite và reports/models/crf_tagger_val.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import (  # noqa: E402
    DATA, MODELS, REPORTS, TRAIN_FILES, VAL_FILE, gold_spans, load_jsonl, sent_ids, span_prf,
)
from src.preprocessing.tokenizer import bio_to_spans, normalize_word  # noqa: E402
from ls_common import Span, bio_tags, words  # noqa: E402
from preannotate import annotate, canon  # noqa: E402

import pycrfsuite  # noqa: E402

MODEL_PATH = MODELS / "crf_tagger.crfsuite"
REPORT_PATH = REPORTS / "models" / "crf_tagger_val.json"
NEGATORS = {"không", "ko", "k", "kg", "chưa", "chẳng", "chả", "đừng", "hông", "hok"}
INTENSIFIERS = {"rất", "hơi", "khá", "quá", "lắm", "cực", "siêu", "vô_cùng", "cực_kỳ", "thật", "ghê", "dã_man"}


def token_features(text: str) -> tuple[list[tuple[int, int]], list[dict]]:
    toks = words(text)
    raw = [text[a:b] for a, b in toks]
    low = [canon(w) for w in raw]
    norm = [normalize_word(w, raw[i - 1] if i else None) for i, w in enumerate(raw)]
    lex = bio_tags(text, annotate(text)[0])  # gợi ý của lexicon làm đặc trưng
    sid = sent_ids(text, toks)
    feats = []
    for i, w in enumerate(low):
        f = {"b": 1.0, "w": w, "n": norm[i], "lex": lex[i], "title": raw[i][:1].isupper(),
             "digit": w.isdigit(), "punct": not w[0].isalnum(), "emo": norm[i].startswith("emo"),
             "neg": w in NEGATORS or norm[i] == "không", "int": w in INTENSIFIERS,
             "sent_start": i == 0 or sid[i] != sid[i - 1], "suf2": w[-2:]}
        for d in (-2, -1, 1, 2):
            j = i + d
            if 0 <= j < len(low):
                f[f"w{d:+d}"] = low[j]
                f[f"n{d:+d}"] = norm[j]
                f[f"lex{d:+d}"] = lex[j]
                if abs(d) == 1:
                    f[f"neg{d:+d}"] = low[j] in NEGATORS
            else:
                f[f"w{d:+d}"] = "<pad>"
        if i > 0:
            f["w-1|w"] = low[i - 1] + "|" + w
        if i + 1 < len(low):
            f["w|w+1"] = w + "|" + low[i + 1]
        feats.append({k: v for k, v in f.items() if v is not False})
    return toks, feats


class CRFTagger:
    def __init__(self, path: Path = MODEL_PATH):
        self.path = Path(path)
        self.tagger = pycrfsuite.Tagger()
        self.tagger.open(str(self.path))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "CRFTagger":
        return cls(path)

    @staticmethod
    def train(rows: list[dict], path: Path = MODEL_PATH, c1: float = 0.1, c2: float = 0.05,
              max_iter: int = 150) -> "CRFTagger":
        trainer = pycrfsuite.Trainer(verbose=False)
        for r in rows:
            _, feats = token_features(r["content"])
            trainer.append(feats, bio_tags(r["content"], gold_spans(r)))
        trainer.set_params({"c1": c1, "c2": c2, "max_iterations": max_iter,
                            "feature.possible_transitions": True})
        path.parent.mkdir(parents=True, exist_ok=True)
        trainer.train(str(path))
        return CRFTagger(path)

    def tags(self, text: str) -> list[str]:
        _, feats = token_features(text)
        return self.tagger.tag(feats) if feats else []

    def predict(self, text: str) -> list[Span]:
        return bio_to_spans(text, self.tags(text))

    def predict_many(self, texts: list[str]) -> list[list[Span]]:
        return [self.predict(t) for t in texts]

    def top_features(self, k: int = 15) -> dict:
        """Giải thích: đặc trưng trạng thái và chuyển nhãn có trọng số lớn nhất (§8.2)."""
        info = self.tagger.info()
        state = sorted(info.state_features.items(), key=lambda x: -abs(x[1]))
        trans = sorted(info.transitions.items(), key=lambda x: -abs(x[1]))
        by_label: dict[str, list] = {}
        for (attr, label), w in state:
            if len(by_label.setdefault(label, [])) < k:
                by_label[label].append((attr, round(w, 3)))
        return {"state": by_label, "transitions": [(f"{a}→{b}", round(w, 3)) for (a, b), w in trans[:k]]}


def evaluate_tagger(tagger, rows: list[dict]) -> dict:
    pred = tagger.predict_many([r["content"] for r in rows])
    return span_prf(pred, [gold_spans(r) for r in rows])


def print_report(rep: dict, title: str = "") -> None:
    print(title)
    for k, v in rep.items():
        print(f"  {k:8} P {v['p']:.3f}  R {v['r']:.3f}  F1 {v['f1']:.3f}  (n={v['n']})")


# ---------- đối chứng: Logistic Regression theo từng từ ----------

def token_lr(train: list[dict], val: list[dict]) -> dict:
    """Cùng đặc trưng nhưng đoán từng từ độc lập → hay sinh I- không có B- (vì sao cần mô hình chuỗi)."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for r in train:
        _, feats = token_features(r["content"])
        X += feats
        y += bio_tags(r["content"], gold_spans(r))
    vec = DictVectorizer()
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(vec.fit_transform(X), y)
    preds, bad = [], 0
    for r in val:
        _, feats = token_features(r["content"])
        tags = list(clf.predict(vec.transform(feats))) if feats else []
        bad += sum(t.startswith("I-") and (i == 0 or tags[i - 1][2:] != t[2:]) for i, t in enumerate(tags))
        preds.append(bio_to_spans(r["content"], tags))
    rep = span_prf(preds, [gold_spans(r) for r in val])
    rep["invalid_I_tags"] = bad
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "grid", "token-lr"):
        p = sub.add_parser(name)
        p.add_argument("--train", nargs="+", type=Path, default=TRAIN_FILES)
        p.add_argument("--human-only", action="store_true", help="chỉ dùng aste_train.jsonl (598 câu người gán)")
        p.add_argument("--val", type=Path, default=VAL_FILE)
        p.add_argument("--c1", type=float, default=0.1)
        p.add_argument("--c2", type=float, default=0.05)
        p.add_argument("--model", type=Path, default=MODEL_PATH)
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, default=VAL_FILE)
    e.add_argument("--model", type=Path, default=MODEL_PATH)
    a = ap.parse_args()

    if a.cmd == "eval":
        if "test" in a.data.name:
            print("! Đang chấm trên TEST: chỉ chạy một lần cho mô hình cuối cùng.")
        print_report(evaluate_tagger(CRFTagger.load(a.model), load_jsonl(a.data)), f"CRF trên {a.data.name}")
        return

    train = load_jsonl([DATA / "aste_train.jsonl"] if a.human_only else a.train)
    val = load_jsonl(a.val)
    print(f"Train: {len(train)} câu · Val: {len(val)} câu")
    if a.cmd == "token-lr":
        rep = token_lr(train, val)
        print_report({k: v for k, v in rep.items() if isinstance(v, dict)}, "Logistic Regression theo từng từ (val)")
        print(f"  Nhãn I- không hợp lệ (đứng sau O hoặc khác loại): {rep['invalid_I_tags']}")
        return
    if a.cmd == "grid":
        tmp = MODELS / "crf_grid.crfsuite"
        results = []
        for c1, c2 in itertools.product([0.01, 0.05, 0.1, 0.3], [0.01, 0.05, 0.1]):
            f1 = evaluate_tagger(CRFTagger.train(train, tmp, c1, c2), val)["overall"]["f1"]
            results.append((f1, c1, c2))
            print(f"  c1={c1:<5} c2={c2:<5} Span F1 {f1:.3f}")
        tmp.unlink(missing_ok=True)
        f1, c1, c2 = max(results)
        print(f"→ tốt nhất c1={c1}, c2={c2} (Span F1 {f1:.3f}); train lại: crf_tagger.py train --c1 {c1} --c2 {c2}")
        return
    tagger = CRFTagger.train(train, a.model, a.c1, a.c2)
    rep = evaluate_tagger(tagger, val)
    print_report(rep, "CRF trên val")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"train_files": [str(p.name) for p in a.train] if not a.human_only else ["aste_train.jsonl"],
                                       "n_train": len(train), "c1": a.c1, "c2": a.c2, "val": rep,
                                       "top_features": tagger.top_features(10)}, ensure_ascii=False, indent=1))
    print(f"→ {a.model}, {REPORT_PATH}")


if __name__ == "__main__":
    main()
