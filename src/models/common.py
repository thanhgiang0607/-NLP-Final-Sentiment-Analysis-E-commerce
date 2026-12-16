"""Hàm dùng chung cho các mô hình ASTE (src/models/*).

- Đọc dữ liệu aste_*.jsonl, đổi giữa dict ↔ Span.
- Tách câu (không nối quan hệ qua dấu chấm / xuống dòng, đúng guideline v1).
- Sinh cặp ứng viên (khía cạnh, ý kiến) trong cùng câu — dùng cho mọi bộ nối quan hệ.
- Chấm điểm bằng src/evaluation/aste_metrics.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "labeling", ROOT / "src" / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ls_common import ASPECT, Span, words  # noqa: E402

DATA = ROOT / "data" / "labeled"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
# Train mặc định = 598 câu người gán + 700 câu LLM gán (active learning vòng 1), xem mục 2.5.
TRAIN_FILES = [DATA / "aste_train.jsonl", DATA / "aste_train_llm.jsonl"]
VAL_FILE = DATA / "aste_val.jsonl"
TEST_FILE = DATA / "aste_test.jsonl"
SENT_END = {".", "!", "?", "…"}
TYPES = ["ASPECT", "OP_POS", "OP_NEU", "OP_NEG"]


def load_jsonl(paths) -> list[dict]:
    paths = [paths] if isinstance(paths, (str, Path)) else paths
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def to_span(d: dict, text: str | None = None) -> Span:
    return Span(d["start"], d["end"], d["label"], d.get("text") or (text or "")[d["start"]:d["end"]])


def gold_spans(rec: dict) -> list[Span]:
    return [to_span(s, rec["content"]) for s in rec["spans"]]


def span_dict(s: Span) -> dict:
    return {"start": s.start, "end": s.end, "label": s.label, "text": s.text}


def sent_ids(text: str, toks: list[tuple[int, int]] | None = None) -> list[int]:
    """Câu thứ mấy của từng từ: tách ở . ! ? … và xuống dòng."""
    toks = words(text) if toks is None else toks
    out, s = [], 0
    for i, (a, b) in enumerate(toks):
        if i and "\n" in text[toks[i - 1][1]:a]:
            s += 1
        out.append(s)
        if text[a:b] in SENT_END:
            s += 1
    return out


def tok_range(span: Span, toks: list[tuple[int, int]]) -> tuple[int, int]:
    idx = [i for i, (a, b) in enumerate(toks) if a < span.end and b > span.start]
    return (idx[0], idx[-1] + 1) if idx else (0, 0)


def candidate_pairs(text: str, spans: list[Span]) -> list[tuple[Span, Span]]:
    """Mọi cặp (khía cạnh, ý kiến) nằm trong cùng một câu. Trên nhãn vàng bao phủ 100% cặp đúng."""
    toks = words(text)
    sid = sent_ids(text, toks)
    pos = {s: tok_range(s, toks) for s in spans}
    asps = [s for s in spans if s.label == ASPECT]
    return [(a, op) for op in spans if op.label != ASPECT
            for a in asps if sid[pos[a][0]] == sid[pos[op][0]]]


def gold_links(rec: dict) -> set[tuple[int, int, int, int]]:
    return {(t["aspect"]["start"], t["aspect"]["end"], t["opinion"]["start"], t["opinion"]["end"])
            for t in rec["triplets"] if t["aspect"]}


def link_key(a: Span, op: Span) -> tuple[int, int, int, int]:
    return (a.start, a.end, op.start, op.end)


def assemble(spans: list[Span], scored: list[tuple[Span, Span, float]], threshold: float = 0.5) -> dict:
    """Ghép bộ ba (mục 3.1.5): mỗi ý kiến nối với khía cạnh có điểm ≥ ngưỡng cao nhất;
    không có → khía cạnh ẩn; khía cạnh không nối với ý kiến nào bị bỏ."""
    best: dict[Span, tuple[float, Span]] = {}
    for a, op, p in scored:
        if p >= threshold and p > best.get(op, (-1.0, None))[0]:
            best[op] = (p, a)
    linked = {a for _, a in best.values()}
    keep = [s for s in spans if s.label != ASPECT or s in linked]
    trips = []
    for op in sorted((s for s in keep if s.label != ASPECT), key=lambda s: s.start):
        p, a = best.get(op, (None, None))
        trips.append({"aspect": span_dict(a) if a else None, "opinion": span_dict(op),
                      "polarity": op.label[3:], "score": round(p, 4) if p is not None else None})
    return {"spans": [span_dict(s) for s in sorted(keep, key=lambda s: s.start)], "triplets": trips}


def span_prf(pred: list[list[Span]], gold: list[list[Span]]) -> dict:
    """Span F1 (đúng vị trí + đúng nhãn), tổng và theo từng loại."""
    def prf(tp, n_p, n_g):
        p, r = (tp / n_p if n_p else 0.0), (tp / n_g if n_g else 0.0)
        return {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "n": n_g}
    key = lambda s: (s.start, s.end, s.label)
    tot, per = [0, 0, 0], {t: [0, 0, 0] for t in TYPES}
    for ps, gs in zip(pred, gold):
        P, G = {key(s) for s in ps}, {key(s) for s in gs}
        for acc, Pk, Gk in [(tot, P, G)] + [(per[t], {k for k in P if k[2] == t}, {k for k in G if k[2] == t}) for t in TYPES]:
            acc[0] += len(Pk & Gk); acc[1] += len(Pk); acc[2] += len(Gk)
    return {"overall": prf(*tot), **{t: prf(*v) for t, v in per.items()}}


def evaluate_records(pred: list[dict], gold: list[dict]) -> dict:
    """Chấm đầu ra (spans + triplets) bằng aste_metrics (span / pair / triplet + phân tích sâu)."""
    from aste_metrics import evaluate
    return evaluate(pred, gold)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
