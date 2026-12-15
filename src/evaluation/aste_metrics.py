"""Đánh giá ASTE 3 cấp (PROJECT_PLAN §8.1): cụm từ, cặp (khía cạnh, ý kiến), bộ ba.

    python src/evaluation/aste_metrics.py --gold data/labeled/aste_val.jsonl --pred pred.jsonl

File dự đoán: mỗi dòng 1 câu, có "review_id", "spans", "triplets" giống aste_*.jsonl.
Câu có trong gold mà không có trong pred được tính là dự đoán rỗng.

Quy ước:
  - Mọi chỉ số "khớp chính xác" so theo vị trí ký tự (start, end).
  - span: cụm từ đúng vị trí + đúng nhãn (ASPECT / OP_POS / OP_NEU / OP_NEG).
  - aspect / opinion: chỉ xét vị trí, không xét cảm xúc. *_partial: hai cụm chồng lên nhau là đúng.
  - pair: (khía cạnh, ý kiến), có tính cả cặp khía cạnh ẩn (None, ý kiến).
  - triplet: đúng cả khía cạnh, ý kiến và cảm xúc. Đây là chỉ số dùng để xếp hạng mô hình.
  - Phân tích sâu (bộ ba): theo cảm xúc, khía cạnh ẩn / rõ, khoảng cách khía cạnh – ý kiến
    (0–2 / 3–5 / ≥ 6 từ). Mỗi nhóm lọc bộ ba dự đoán và bộ ba đáp án theo cùng điều kiện,
    nên P/R/F1 của nhóm đo riêng phần đó. Cột n = số bộ ba đáp án trong nhóm (n nhỏ thì F1 kém tin cậy,
    vd Trung lập chỉ ~1%).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "labeling"))
from ls_common import words  # noqa: E402

DIST_BINS = (("0–2 từ", 0, 2), ("3–5 từ", 3, 5), ("≥ 6 từ", 6, 10**9))


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def se(s):
    return (s["start"], s["end"]) if s else None


def spans(r, aspect):
    return {se(s) for s in r["spans"] if (s["label"] == "ASPECT") == aspect}


def pairs(r):
    return {(se(t["aspect"]), se(t["opinion"])) for t in r["triplets"]}


def triplets(r):
    return {(se(t["aspect"]), se(t["opinion"]), t["polarity"]) for t in r["triplets"]}


def prf(tp_p, tp_g, n_p, n_g):
    p, r = (tp_p / n_p if n_p else 0.0), (tp_g / n_g if n_g else 0.0)
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "n": n_g}


def exact(pred, gold):
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    return prf(tp, tp, sum(map(len, pred)), sum(map(len, gold)))


def partial(pred, gold):
    hit = lambda a, B: any(a[0] < b[1] and b[0] < a[1] for b in B)
    return prf(sum(hit(a, g) for p, g in zip(pred, gold) for a in p),
               sum(hit(b, p) for p, g in zip(pred, gold) for b in g),
               sum(map(len, pred)), sum(map(len, gold)))


def distance(text, trip):
    """Số từ (words()) nằm giữa khía cạnh và ý kiến; None nếu khía cạnh ẩn."""
    a, o = trip[0], trip[1]
    if a is None:
        return None
    lo, hi = min(a[1], o[1]), max(a[0], o[0])
    return len(words(text[lo:hi])) if lo < hi else 0


def groups(text):
    """Các nhóm phân tích sâu: tên → hàm lọc bộ ba (aspect, opinion, polarity)."""
    out = {f"  {pol}": (lambda t, pol=pol: t[2] == pol) for pol in ("POS", "NEU", "NEG")}
    out["  khía cạnh rõ"] = lambda t: t[0] is not None
    out["  khía cạnh ẩn"] = lambda t: t[0] is None
    for name, lo, hi in DIST_BINS:
        out["  " + name] = lambda t, lo=lo, hi=hi: t[0] is not None and lo <= distance(text, t) <= hi
    return out


def evaluate(pred, gold):
    """pred, gold: list record cùng thứ tự, mỗi record có "spans" và "triplets" như aste_*.jsonl
    (gold cần thêm "content" để tính khoảng cách)."""
    lab = lambda r: {(s["start"], s["end"], s["label"]) for s in r["spans"]}
    out = {"span": exact([lab(r) for r in pred], [lab(r) for r in gold])}
    for name, asp in (("aspect", True), ("opinion", False)):
        P, G = [spans(r, asp) for r in pred], [spans(r, asp) for r in gold]
        out[name], out[name + "_partial"] = exact(P, G), partial(P, G)
    out["pair"] = exact([pairs(r) for r in pred], [pairs(r) for r in gold])
    TP, TG = [triplets(r) for r in pred], [triplets(r) for r in gold]
    out["triplet"] = exact(TP, TG)
    names = list(groups("")) if gold else []
    for name in names:
        P, G = [], []
        for p, g, r in zip(TP, TG, gold):
            keep = groups(r.get("content", ""))[name]
            P.append({t for t in p if keep(t)})
            G.append({t for t in g if keep(t)})
        out[name] = exact(P, G)
    return out


def report(res):
    print(f"{'':16}{'P':>7}{'R':>7}{'F1':>7}{'n':>7}")
    for k, v in res.items():
        print(f"{k:16}{v['p']:7.3f}{v['r']:7.3f}{v['f1']:7.3f}{v['n']:7d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    gold = load(a.gold)
    pred = {str(r["review_id"]): r for r in load(a.pred)}
    report(evaluate([pred.get(str(g["review_id"]), {"spans": [], "triplets": []}) for g in gold], gold))
