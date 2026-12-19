"""Triplet F1 trên các nhóm câu khó của Validation (Chương 4, mục 4.4).

Nhóm câu (định nghĩa giống labeling/active_learning.py, nhưng đánh dấu theo văn bản và nhãn vàng,
không theo dự đoán, để mọi mô hình được chấm trên cùng một tập câu):
  - phu_dinh:  câu có từ phủ định trong từ điển (không, chưa, chẳng, ko, k, hok...)
  - nhung:     câu có "nhưng" hoặc "tuy nhiên"
  - trung_lap: đáp án có ít nhất một bộ ba trung lập
  - xa:        đáp án có cặp khía cạnh – ý kiến cách nhau hơn 5 từ
  - teencode:  câu có từ được chuẩn hóa teencode (ko → không, sp → sản phẩm...)
  - emoji:     câu có emoji
Mỗi nhóm so với phần còn lại của Validation. Chỉ dùng Validation.

    python3 src/evaluation/hard_cases.py      # → reports/models/hard_cases_val.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "labeling")]
from src.models.common import REPORTS, VAL_FILE, evaluate_records, load_jsonl  # noqa: E402
from src.models.predict import Pipeline  # noqa: E402
from src.preprocessing.tokenizer import normalize_word  # noqa: E402
from ls_common import words  # noqa: E402
from preannotate import NEG, canon  # noqa: E402

COMBOS = [("rule", "rule", "Luật"), ("crf", "lr", "CRF + LR"), ("bilstm", "lr", "BiLSTM-CRF + LR"),
          ("visobert", "visobert", "ViSoBERT + ViSoBERT")]
FAR = 5
NAMES = {"phu_dinh": "Có phủ định", "nhung": "Có “nhưng” / “tuy nhiên”", "trung_lap": "Có ý kiến trung lập",
         "xa": "Có cặp cách xa > 5 từ", "teencode": "Có teencode", "emoji": "Có emoji"}


def gap(text, t):
    a, o = t["aspect"], t["opinion"]
    if a is None:
        return 0
    lo, hi = min(a["end"], o["end"]), max(a["start"], o["start"])
    return len(words(text[lo:hi])) if lo < hi else 0


def flags(r):
    text = r["content"]
    toks = [text[a:b] for a, b in words(text)]
    low = [canon(w) for w in toks]
    norm = [normalize_word(w, toks[i - 1] if i else None) for i, w in enumerate(toks)]
    return {
        "phu_dinh": any(tuple(low[i:i + n]) in NEG for i in range(len(low)) for n in (1, 2, 3)),
        "nhung": "nhưng" in low or "tuy nhiên" in " ".join(low),
        "trung_lap": any(t["polarity"] == "NEU" for t in r["triplets"]),
        "xa": any(gap(text, t) > FAR for t in r["triplets"]),
        "teencode": any(w.isalpha() and n != w.lower() and not n.startswith("emo") for w, n in zip(toks, norm)),
        "emoji": any(n.startswith("emo") for n in norm),
    }


def main():
    val = load_jsonl(VAL_FILE)
    F = [flags(r) for r in val]
    preds = {}
    for t, p, name in COMBOS:
        out = Pipeline(t, p).predict_many([r["content"] for r in val])
        preds[name] = [{"review_id": g["review_id"], **o} for g, o in zip(val, out)]
    res = {"tap": "validation", "nhom": {}}
    for key, label in NAMES.items():
        for side, keep in ((label, True), ("Không " + label[0].lower() + label[1:], False)):
            idx = [i for i, f in enumerate(F) if f[key] == keep]
            gold = [val[i] for i in idx]
            row = {"so_cau": len(idx), "so_bo_ba": sum(len(g["triplets"]) for g in gold)}
            for name in preds:
                r = evaluate_records([preds[name][i] for i in idx], gold)
                row[name] = round(r["triplet"]["f1"], 4)
            res["nhom"].setdefault(key, {})[side] = row
    p = REPORTS / "models" / "hard_cases_val.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for key, d in res["nhom"].items():
        for side, row in d.items():
            print(f"{side:34} câu {row['so_cau']:4} bộ ba {row['so_bo_ba']:5} | " + "  ".join(f"{n} {row[n]:.3f}" for _, _, n in COMBOS))
    print("→", p)


if __name__ == "__main__":
    main()
