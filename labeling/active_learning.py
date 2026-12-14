"""Một vòng active learning cho đợt 2 (PROJECT_PLAN.md §5.4, người chạy: C).

Train mô hình nhỏ trên tập train đã gán → dự đoán kho chưa gán → chọn ~700 câu:
  70% mô hình phân vân nhất, 20% câu "khó" theo luật, 10% ngẫu nhiên
→ xuất JSON task Label Studio có `predictions` (cụm từ + quan hệ bôi sẵn) để đưa vào make_tasks.py.

Mô hình (chạy CPU, vài phút):
  - Tìm cụm từ: CRF (python-crfsuite) gắn BIO theo từ; đặc trưng gồm từ xung quanh và nhãn gợi ý của lexicon.
  - Nối quan hệ: Logistic Regression cho từng cặp (khía cạnh, ý kiến) trong cùng câu (guideline: không nối qua dấu chấm).
Độ không chắc chắn của 1 câu = trung bình của
  (a) entropy nhãn BIO (chuẩn hoá về 0–1), lấy trung bình 3 từ phân vân nhất,
  (b) 1 − 2·|p − 0,5| của cặp có xác suất gần 0,5 nhất (0 nếu câu không có cặp nào).

Vòng 1 (train = train đợt 1 đã gán ở tuần 4):
    python3 labeling/active_learning.py --round vong1 --n 700
    python3 labeling/make_tasks.py --input data/processed/al_vong1.json --phase w5_vong1 \\
        --quota A=230 B=240 D=230 --checker C --check-n 70
Vòng 2: chạy lại ls_to_dataset.py để aste_train.jsonl có thêm câu vòng 1, rồi --round vong2.

Sau khi người gán sửa xong 1 vòng, đo tỉ lệ bộ ba gợi ý được giữ nguyên (B kiểm tra "bấm theo máy"):
    python3 labeling/active_learning.py --round vong1 --kept-from labeling/exports/w5_vong1

Đầu ra:
  data/processed/al_<vòng>.json              task Label Studio có gợi ý (đầu vào make_tasks.py)
  data/splits/al_<vòng>_ids.txt              ID đã chọn (vòng sau không chọn lại; ls_to_dataset coi là train)
  reports/active_learning/al_<vòng>_chon.csv lý do chọn từng câu
  reports/active_learning/al_log.csv         mỗi vòng 1 dòng: số câu train, F1 trên val, tỉ lệ giữ nguyên
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd
import pycrfsuite
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labeling"))
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

from ls_common import ASPECT, Span, bio_tags, parse_result, read_json, spans_to_result, words, write_json  # noqa: E402
from preannotate import NEG, annotate, canon  # noqa: E402
from tokenizer import bio_to_spans  # noqa: E402

SPLITS = ROOT / "data" / "splits"
LABELED = ROOT / "data" / "labeled"
REPORT = ROOT / "reports" / "active_learning"
SENT_END = {".", "!", "?", "…"}
CONTRAST = {"nhưng", "tuy", "mà", "còn"}
SHARE = {"khong_chac": 0.7, "kho": 0.2, "ngau_nhien": 0.1}
FAR = 5  # khía cạnh và ý kiến cách nhau hơn 5 từ = "xa"


# ---------- dữ liệu ----------

def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        if not p.exists():
            sys.exit(f"Không thấy {p}. Chạy ls_to_dataset.py trước để có dữ liệu đã gán.")
        rows += [json.loads(line) for line in p.open(encoding="utf-8")]
    return rows


def read_ids(path: Path) -> set[str]:
    return set(path.read_text().split()) if path.exists() else set()


def to_span(d: dict) -> Span:
    return Span(d["start"], d["end"], d["label"], d["text"])


def sent_ids(text: str, toks: list[tuple[int, int]]) -> list[int]:
    """Câu thứ mấy của từng từ: tách ở . ! ? … và xuống dòng."""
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
    return idx[0], idx[-1] + 1


# ---------- tìm cụm từ: CRF ----------

def token_features(text: str) -> tuple[list[tuple[int, int]], list[dict]]:
    toks = words(text)
    low = [canon(text[a:b]) for a, b in toks]
    lex = bio_tags(text, annotate(text)[0])  # gợi ý của lexicon làm đặc trưng
    sid = sent_ids(text, toks)
    feats = []
    for i, w in enumerate(low):
        raw = text[toks[i][0]:toks[i][1]]
        f = {"b": 1.0, "w": w, "lex": lex[i], "title": raw[:1].isupper(), "digit": w.isdigit(),
             "punct": not w[0].isalnum(), "sent_start": i == 0 or sid[i] != sid[i - 1]}
        for d in (-2, -1, 1, 2):
            j = i + d
            if 0 <= j < len(low):
                f[f"w{d:+d}"] = low[j]
                f[f"lex{d:+d}"] = lex[j]
            else:
                f[f"w{d:+d}"] = "<pad>"
        if i > 0:
            f["w-1|w"] = low[i - 1] + "|" + w
        if i + 1 < len(low):
            f["w|w+1"] = w + "|" + low[i + 1]
        feats.append({k: v for k, v in f.items() if v is not False})
    return toks, feats


def train_tagger(rows: list[dict], path: Path) -> None:
    trainer = pycrfsuite.Trainer(verbose=False)
    for r in rows:
        _, feats = token_features(r["content"])
        trainer.append(feats, bio_tags(r["content"], [to_span(s) for s in r["spans"]]))
    trainer.set_params({"c1": 0.1, "c2": 0.05, "max_iterations": 150, "feature.possible_transitions": True})
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer.train(str(path))


def tag(tagger: pycrfsuite.Tagger, text: str) -> tuple[list[Span], float]:
    """→ (cụm từ dự đoán, độ không chắc (a) của câu)."""
    toks, feats = token_features(text)
    if not toks:
        return [], 0.0
    tags = tagger.tag(feats)
    labels = tagger.labels()
    ents = []
    for t in range(len(toks)):
        ps = [tagger.marginal(y, t) for y in labels]
        ents.append(-sum(p * math.log(p) for p in ps if p > 0) / math.log(len(labels)))
    top = sorted(ents, reverse=True)[:3]
    return bio_to_spans(text, tags), sum(top) / len(top)


# ---------- nối quan hệ: Logistic Regression ----------

def candidates(text: str, spans: list[Span]) -> list[tuple[Span, Span, dict]]:
    """Mọi cặp (khía cạnh, ý kiến) trong cùng câu, kèm đặc trưng."""
    toks = words(text)
    sid = sent_ids(text, toks)
    pos = {s: tok_range(s, toks) for s in spans}
    asps = [s for s in spans if s.label == ASPECT]
    out = []
    for op in (s for s in spans if s.label != ASPECT):
        oa, ob = pos[op]
        same = [a for a in asps if sid[pos[a][0]] == sid[oa]]
        gaps = {a: max(pos[a][0] - ob, oa - pos[a][1], 0) for a in same}
        before = [a for a in same if pos[a][1] <= oa]
        for a in same:
            aa, ab = pos[a]
            lo, hi = (ab, oa) if ab <= oa else (ob, aa)
            between = [canon(text[x:y]) for x, y in toks[lo:hi]]
            f = {
                "gap": min(gaps[a], 10), "gap_log": math.log1p(gaps[a]), "asp_before": ab <= oa,
                "nearest": gaps[a] == min(gaps.values()),
                "nearest_before": bool(before) and a == max(before, key=lambda s: pos[s][0]),
                "asp_between": sum(lo <= pos[s][0] < hi for s in asps if s != a),
                "op_between": sum(lo <= pos[s][0] < hi for s in spans if s.label != ASPECT and s != op),
                "comma": "," in between, "contrast": any(w in CONTRAST for w in between),
                "pol=" + op.label: 1, "asp=" + canon(a.text): 1, "n_asp": len(same),
            }
            out.append((a, op, f))
    return out


def train_pairer(rows: list[dict]) -> tuple[DictVectorizer, LogisticRegression]:
    X, y = [], []
    for r in rows:
        gold = {(t["aspect"]["start"], t["opinion"]["start"]) for t in r["triplets"] if t["aspect"]}
        for a, op, f in candidates(r["content"], [to_span(s) for s in r["spans"]]):
            X.append(f)
            y.append(int((a.start, op.start) in gold))
    vec = DictVectorizer()
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(vec.fit_transform(X), y)
    return vec, clf


def predict(text: str, tagger, vec, clf) -> dict:
    spans, u_span = tag(tagger, text)
    cands = candidates(text, spans)
    probs = clf.predict_proba(vec.transform([f for *_, f in cands]))[:, 1] if cands else []
    best = {}  # ý kiến → (p, khía cạnh) tốt nhất
    for (a, op, _), p in zip(cands, probs):
        if p >= 0.5 and p > best.get(op, (0, None))[0]:
            best[op] = (p, a)
    linked = {a for _, a in best.values()}
    keep = [s for s in spans if s.label != ASPECT or s in linked]  # guideline: khía cạnh chỉ bôi khi có ý kiến
    idx = {s: i for i, s in enumerate(keep)}
    pairs = [(idx[a], idx[op]) for op, (_, a) in best.items()]
    triplets = {((a.start, a.end) if a else None, (op.start, op.end), op.label)
                for op in keep if op.label != ASPECT
                for a in [best[op][1] if op in best else None]}
    u_pair = max((1 - 2 * abs(p - 0.5) for p in probs), default=0.0)
    toks = words(text)
    gaps = [max(tok_range(a, toks)[0] - tok_range(o, toks)[1], tok_range(o, toks)[0] - tok_range(a, toks)[1], 0)
            for o, (_, a) in best.items()]
    low = [canon(text[x:y]) for x, y in toks]
    hard = {
        "phu_dinh": any(tuple(low[i:i + n]) in NEG for i in range(len(low)) for n in (1, 2, 3)),
        "nhung": "nhưng" in low or "tuy nhiên" in " ".join(low),
        "trung_lap": any(s.label == "OP_NEU" for s in keep),
        "xa": any(g > FAR for g in gaps),
    }
    return {"spans": keep, "pairs": pairs, "triplets": triplets,
            "u_span": u_span, "u_pair": u_pair, "score": (u_span + u_pair) / 2, "hard": hard}


def gold_triplets(r: dict) -> set:
    return {((t["aspect"]["start"], t["aspect"]["end"]) if t["aspect"] else None,
             (t["opinion"]["start"], t["opinion"]["end"]), t["opinion"]["label"]) for t in r["triplets"]}


def f1(pred: list[set], gold: list[set]) -> float:
    tp = sum(len(p & g) for p, g in zip(pred, gold))
    n_p, n_g = sum(map(len, pred)), sum(map(len, gold))
    return 2 * tp / (n_p + n_g) if n_p + n_g else 0.0


# ---------- chọn câu ----------

def select(cands: list[dict], n: int, max_per_product: int, seed: int) -> list[dict]:
    want = {k: round(n * v) for k, v in SHARE.items()}
    want["ngau_nhien"] = n - want["khong_chac"] - want["kho"]
    taken, per_product, chosen = set(), Counter(), []

    def take(pool, k, group):
        got = 0
        for c in pool:
            if got == k:
                break
            if c["review_id"] in taken or per_product[c["product_id"]] >= max_per_product:
                continue
            taken.add(c["review_id"])
            per_product[c["product_id"]] += 1
            chosen.append({**c, "nhom": group})
            got += 1
        return got

    take(sorted(cands, key=lambda c: -c["score"]), want["khong_chac"], "khong_chac")
    hard = [c for c in cands if any(c["hard"].values())]
    take(sorted(hard, key=lambda c: (-sum(c["hard"].values()), -c["score"])), want["kho"], "kho")
    rest = cands[:]
    random.Random(seed).shuffle(rest)
    take(rest, n - len(chosen), "ngau_nhien")
    return chosen


# ---------- tỉ lệ gợi ý được giữ nguyên ----------

def kept_ratio(round_name: str, export_dir: Path) -> None:
    tasks = read_json(ROOT / "data" / "processed" / f"al_{round_name}.json")
    pred = {}
    for t in tasks:
        text = t["data"]["content"]
        _, trip, _, _ = parse_result(t["predictions"][0]["result"], text)
        pred[str(t["data"]["review_id"])] = {(x.aspect and (x.aspect.start, x.aspect.end), (x.opinion.start, x.opinion.end), x.polarity) for x in trip}
    kept = n_pred = n_ann = untouched = n = 0
    for path in sorted(export_dir.glob("*_chinh.json")):
        for it in read_json(path):
            rid = str(it["data"]["review_id"])
            anns = [a for a in it.get("annotations", []) if not a.get("was_cancelled")]
            if rid not in pred or not anns:
                continue
            _, trip, spam, _ = parse_result(anns[-1]["result"], it["data"]["content"])
            if spam:
                continue
            got = {(x.aspect and (x.aspect.start, x.aspect.end), (x.opinion.start, x.opinion.end), x.polarity) for x in trip}
            kept += len(pred[rid] & got)
            n_pred += len(pred[rid])
            n_ann += len(got)
            untouched += pred[rid] == got
            n += 1
    if not n:
        sys.exit(f"Không có câu nào của al_{round_name}.json trong {export_dir}/*_chinh.json")
    keep_p = kept / n_pred if n_pred else 0
    print(f"{n} câu đã sửa: giữ nguyên {kept}/{n_pred} bộ ba gợi ý ({keep_p:.1%}); "
          f"bộ ba gợi ý chiếm {kept / n_ann if n_ann else 0:.1%} đáp án cuối; {untouched / n:.1%} câu không sửa gì")
    print("Giữ nguyên quá cao (vd > 90%) mà F1 val không tăng → nghi người gán bấm theo máy, so với 70 câu không nháp của C.")
    log_row(round_name, {"so_cau_da_sua": n, "ti_le_giu_nguyen": f"{keep_p:.3f}", "ti_le_cau_khong_sua": f"{untouched / n:.3f}"})


def log_row(round_name: str, values: dict) -> None:
    path = REPORT / "al_log.csv"
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    row = next((r for r in rows if r["vong"] == round_name), None)
    if row is None:
        row = {"vong": round_name}
        rows.append(row)
    row.update(values)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ---------- main ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="Một vòng active learning: train → chấm kho chưa gán → chọn câu có gợi ý")
    ap.add_argument("--round", required=True, help="tên vòng, ví dụ vong1, vong2")
    ap.add_argument("--n", type=int, default=700)
    ap.add_argument("--train", nargs="+", type=Path, default=[LABELED / "aste_train.jsonl"])
    ap.add_argument("--val", type=Path, default=LABELED / "aste_val.jsonl")
    ap.add_argument("--pool", type=Path, default=ROOT / "data" / "processed" / "clean.csv")
    ap.add_argument("--max-per-product", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--kept-from", type=Path, help="thư mục export đã sửa của vòng này → chỉ đo tỉ lệ giữ nguyên")
    args = ap.parse_args()

    if args.kept_from:
        kept_ratio(args.round, args.kept_from)
        return

    if (SPLITS / f"al_{args.round}_ids.txt").exists():
        sys.exit(f"Vòng {args.round} đã chọn rồi (data/splits/al_{args.round}_ids.txt). Đặt tên vòng khác hoặc xoá file nếu chắc chắn chạy lại.")

    train = load_rows(args.train)
    frozen = read_ids(SPLITS / "test_ids.txt") | read_ids(SPLITS / "val_ids.txt")
    leak = sorted({r["review_id"] for r in train} & frozen)
    if leak:
        sys.exit(f"{len(leak)} câu train nằm trong test/val (vd {leak[:3]}). Không train trên test/val.")
    print(f"Train: {len(train)} câu, {sum(len(r['triplets']) for r in train)} bộ ba")

    model_path = ROOT / "models" / f"al_{args.round}.crfsuite"
    train_tagger(train, model_path)
    tagger = pycrfsuite.Tagger()
    tagger.open(str(model_path))
    vec, clf = train_pairer(train)

    log = {"ngay": date.today().isoformat(), "so_cau_train": len(train)}
    if args.val.exists():
        val = load_rows([args.val])
        preds = [predict(r["content"], tagger, vec, clf) for r in val]
        span_f1 = f1([{(s.start, s.end, s.label) for s in p["spans"]} for p in preds],
                     [{(s["start"], s["end"], s["label"]) for s in r["spans"]} for r in val])
        trip_f1 = f1([p["triplets"] for p in preds], [gold_triplets(r) for r in val])
        print(f"Val ({len(val)} câu): Span F1 {span_f1:.3f}, Triplet F1 {trip_f1:.3f} (khớp chính xác)")
        log |= {"span_f1_val": f"{span_f1:.3f}", "triplet_f1_val": f"{trip_f1:.3f}"}
    else:
        print(f"! Chưa có {args.val.name}, bỏ qua đánh giá trên val")

    used = set().union(*(read_ids(p) for p in SPLITS.glob("*_ids.txt")))
    for p in LABELED.glob("aste_*.jsonl"):
        used |= {json.loads(line)["review_id"] for line in p.open(encoding="utf-8")}
    pool = pd.read_csv(args.pool, dtype={"review_id": str, "product_id": str})
    pool = pool[~pool.review_id.isin(used)].reset_index(drop=True)
    print(f"Kho chưa gán: {len(pool)} câu (đã bỏ {len(used)} ID đã chia/đã gán). Đang chấm…")

    cands = []
    for r in pool.itertuples(index=False):
        p = predict(r.content, tagger, vec, clf)
        cands.append({"review_id": r.review_id, "product_id": r.product_id, "content": r.content,
                      "rating": int(r.rating), "category": r.category, "product_name": r.product_name, **p})
    chosen = select(cands, min(args.n, len(cands)), args.max_per_product, args.seed)

    tasks = [{"data": {k: c[k] for k in ("review_id", "content", "rating", "product_name", "category")},
              "predictions": [{"model_version": f"al_{args.round}", "score": round(c["score"], 4),
                               "result": spans_to_result(c["spans"], c["pairs"])}]} for c in chosen]
    write_json(args.out / f"al_{args.round}.json", tasks)
    (SPLITS / f"al_{args.round}_ids.txt").write_text("\n".join(c["review_id"] for c in chosen) + "\n")
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"review_id": c["review_id"], "nhom": c["nhom"], "score": round(c["score"], 4),
                   "u_span": round(c["u_span"], 4), "u_pair": round(c["u_pair"], 4),
                   **{k: int(v) for k, v in c["hard"].items()}, "category": c["category"], "rating": c["rating"],
                   "so_cum_goi_y": len(c["spans"]), "content": c["content"]} for c in chosen]
                 ).to_csv(REPORT / f"al_{args.round}_chon.csv", index=False, encoding="utf-8-sig")

    groups = Counter(c["nhom"] for c in chosen)
    low = sum(c["rating"] <= 3 for c in chosen) / len(chosen)
    pool_low = (pool.rating <= 3).mean()
    mean = lambda xs: sum(xs) / len(xs) if xs else 0
    print(f"Chọn {len(chosen)} câu: {dict(groups)}; 1–3 sao {low:.1%} (kho {pool_low:.1%}); "
          f"độ không chắc TB {mean([c['score'] for c in chosen]):.3f} (kho {mean([c['score'] for c in cands]):.3f}); "
          f"{sum(not c['spans'] for c in chosen) / len(chosen):.0%} câu không có gợi ý")
    log_row(args.round, log | {"so_cau_chon": len(chosen), **{f"chon_{k}": v for k, v in groups.items()},
                               "ti_le_1_3_sao": f"{low:.3f}"})
    print(f"→ {args.out / f'al_{args.round}.json'}, data/splits/al_{args.round}_ids.txt, reports/active_learning/")


if __name__ == "__main__":
    main()
