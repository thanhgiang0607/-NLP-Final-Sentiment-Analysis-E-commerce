"""Đánh giá ASTE 3 cấp: cụm từ, cặp (khía cạnh, ý kiến), bộ ba.

    python src/evaluation/aste_metrics.py --gold data/labeled/aste_val.jsonl --pred pred.jsonl
"""

import argparse
import json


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
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def exact(pred, gold):
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    return prf(tp, tp, sum(map(len, pred)), sum(map(len, gold)))


def partial(pred, gold):
    hit = lambda a, B: any(a[0] < b[1] and b[0] < a[1] for b in B)
    return prf(sum(hit(a, g) for p, g in zip(pred, gold) for a in p),
               sum(hit(b, p) for p, g in zip(pred, gold) for b in g),
               sum(map(len, pred)), sum(map(len, gold)))


def evaluate(pred, gold):
    """pred, gold: list record cùng thứ tự, mỗi record có "spans" và "triplets" như aste_*.jsonl."""
    lab = lambda r: {(s["start"], s["end"], s["label"]) for s in r["spans"]}
    out = {"span": exact([lab(r) for r in pred], [lab(r) for r in gold])}
    for name, asp in (("aspect", True), ("opinion", False)):
        P, G = [spans(r, asp) for r in pred], [spans(r, asp) for r in gold]
        out[name], out[name + "_partial"] = exact(P, G), partial(P, G)
    out["pair"] = exact([pairs(r) for r in pred], [pairs(r) for r in gold])
    out["triplet"] = exact([triplets(r) for r in pred], [triplets(r) for r in gold])
    return out


def report(res):
    print(f"{'':16}{'P':>7}{'R':>7}{'F1':>7}")
    for k, v in res.items():
        print(f"{k:16}{v['p']:7.3f}{v['r']:7.3f}{v['f1']:7.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    gold = load(a.gold)
    pred = {str(r["review_id"]): r for r in load(a.pred)}
    report(evaluate([pred.get(str(g["review_id"]), {"spans": [], "triplets": []}) for g in gold], gold))
