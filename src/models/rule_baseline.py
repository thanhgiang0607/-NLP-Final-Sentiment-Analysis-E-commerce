"""Baseline luật (PROJECT_PLAN §7.2): từ điển + POS (underthesea) + mẫu câu.

    python src/models/rule_baseline.py --data data/labeled/aste_val.jsonl [--out pred_rule_val.jsonl]
"""

import argparse
import json
import sys
from pathlib import Path

from underthesea import pos_tag

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "labeling"), str(ROOT / "src" / "evaluation")]

from aste_metrics import evaluate, load, report  # noqa: E402
from ls_common import words  # noqa: E402
from preannotate import ASP, FLIP, NOT, OP, canon, match, opinion  # noqa: E402

BREAK = {",", ".", "!", "?", ";", "nhưng", "mà"}
GLUE = {"thì", "rất", "hơi", "khá", "cũng"}
NOUN = {"N", "Nc"}


def find_spans(low):
    found, i = [], 0
    while i < len(low):
        size, n, neg, j = opinion(low, i)
        a, m = match(low, i, ASP), match(low, i, NOT)
        if m and m >= max(size, a):
            i += m
        elif size and size >= a:
            pol = OP[tuple(low[j:j + n])]
            found.append([i, i + size, "OP_" + (FLIP[pol] if neg else pol).upper()])
            i += size
        elif a:
            found.append([i, i + a, "ASPECT"])
            i += a
        else:
            i += 1
    return found


def noun_tokens(text, toks):
    """Chỉ số các từ được underthesea gắn danh từ."""
    out, pos = set(), 0
    for w, tag in pos_tag(text):
        a = text.find(w, pos)
        if a < 0:
            continue
        pos = a + len(w)
        if tag in NOUN:
            out |= {k for k, (x, y) in enumerate(toks) if a <= x and y <= pos}
    return out


def predict(text):
    toks = words(text)
    low = [canon(text[a:b]) for a, b in toks]
    clause = [0] * len(toks)
    for k in range(1, len(toks)):
        clause[k] = clause[k - 1] + (low[k - 1] in BREAK or "\n" in text[toks[k - 1][1]:toks[k][0]])
    found = find_spans(low)
    asp = [s for s in found if s[2] == "ASPECT"]
    nouns, links = None, []
    for op in (s for s in found if s[2] != "ASPECT"):
        left = [a for a in asp if a[1] <= op[0] and clause[a[0]] == clause[op[0]]]
        pat = [a for a in left if all(w in GLUE for w in low[a[1]:op[0]])]
        a = (pat or left or [None])[-1]
        if a is None and op[0] and clause[op[0] - 1] == clause[op[0]]:
            nouns = noun_tokens(text, toks) if nouns is None else nouns
            k = op[0]
            while k and k - 1 in nouns and clause[k - 1] == clause[op[0]] and not any(x[0] <= k - 1 < x[1] for x in found):
                k -= 1
            if k < op[0]:
                a = [k, op[0], "ASPECT"]
                asp.append(a)
        links.append((a, op))
    span = lambda s: {"start": toks[s[0]][0], "end": toks[s[1] - 1][1], "label": s[2],
                      "text": text[toks[s[0]][0]:toks[s[1] - 1][1]]}
    used = {id(a) for a, _ in links if a}
    spans = sorted((span(s) for s in asp if id(s) in used), key=lambda s: s["start"])
    spans = sorted(spans + [span(op) for _, op in links], key=lambda s: s["start"])
    trip = [{"aspect": span(a) if a else None, "opinion": span(op), "polarity": op[2][3:]} for a, op in links]
    return {"spans": spans, "triplets": trip}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "labeled" / "aste_val.jsonl"))
    ap.add_argument("--out")
    a = ap.parse_args()
    gold = load(a.data)
    pred = [{"review_id": g["review_id"], **predict(g["content"])} for g in gold]
    report(evaluate(pred, gold))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pred)
