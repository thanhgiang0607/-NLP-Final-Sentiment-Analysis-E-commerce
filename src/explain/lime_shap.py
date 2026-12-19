"""Giải thích mô hình ASTE (PROJECT_PLAN §8.2).

Toàn cục (global):
  - CRF: đặc trưng trạng thái và chuyển nhãn có trọng số lớn nhất cho từng nhãn BIO.
  - LR / SVM / RF nối quan hệ: hệ số (hoặc độ quan trọng) của từng đặc trưng cặp.
Cục bộ (local), cho từng bộ ba dự đoán:
  - LR / SVM: SHAP tuyến tính, φ_i = w_i · (x_i − E[x_i]), kỳ vọng lấy trên các cặp ứng viên của val
    (đúng công thức của shap.LinearExplainer khi coi các đặc trưng độc lập; không cần cài thư viện shap).
  - ViSoBERT-pair (hoặc bất kỳ bộ nối nào): LIME theo từ — xoá ngẫu nhiên các từ ngoài hai cụm, đo xác suất nối,
    khớp hồi quy tuyến tính có trọng số theo độ gần với câu gốc → mức đóng góp của từng từ.
  - Kiểm tra xoá (deletion test): xoá top-k từ quan trọng nhất so với xoá k từ ngẫu nhiên → log-odds nối giảm bao nhiêu;
    lệnh `deletion` chạy trên các cặp của val và lấy trung bình.

    python3 src/explain/lime_shap.py global --pairer lr
    python3 src/explain/lime_shap.py local --text "Chất vải mỏng quá, shop tư vấn nhiệt tình" --pairer lr
    python3 src/explain/lime_shap.py local --text "..." --tagger visobert --pairer visobert --method lime
    python3 src/explain/lime_shap.py deletion --pairer rf --n 200 --k 2     # → reports/models/deletion_rf.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import ASPECT, REPORTS, VAL_FILE, gold_spans, load_jsonl, words  # noqa: E402
from ls_common import Span  # noqa: E402

import numpy as np  # noqa: E402


# ---------- toàn cục ----------

def crf_global(k: int = 10) -> dict:
    from src.models.crf_tagger import CRFTagger
    return CRFTagger.load().top_features(k)


def pairer_global(kind: str = "lr", k: int = 15) -> dict:
    from src.models.ml_pairing import Pairer
    return Pairer.load(kind).coefficients(k)


# ---------- SHAP tuyến tính cho LR / SVM ----------

@lru_cache(maxsize=4)
def _background_mean(kind: str) -> np.ndarray:
    """E[x] của vector đặc trưng trên mọi cặp ứng viên (cụm vàng) của val."""
    from src.models.ml_pairing import Pairer, pair_features
    p = Pairer.load(kind)
    feats = [f for r in load_jsonl(VAL_FILE) for *_, f in pair_features(r["content"], gold_spans(r))]
    return np.asarray(p.vec.transform(feats).mean(axis=0)).ravel()


def linear_shap(pairer, text: str, spans: list[Span], a: Span, op: Span, k: int = 8) -> list[tuple[str, float]]:
    """Đóng góp (theo log-odds với LR, theo điểm quyết định với SVM) của từng đặc trưng vào việc nối (a, op).
    Tên đặc trưng kèm giá trị của nó trong cặp này: đặc trưng VẮNG mặt cũng có đóng góp
    (φ = w · (0 − E[x]) ≠ 0), vd "bw=, [không]" = không có dấu phẩy ở giữa."""
    from src.models.ml_pairing import pair_features
    if pairer.kind == "rf":
        raise ValueError("SHAP tuyến tính chỉ dùng cho lr / svm")
    f = next(f for x, y, f in pair_features(text, spans) if x == a and y == op)
    x = pairer.vec.transform([f]).toarray().ravel()
    phi = pairer.clf.coef_[0] * (x - _background_mean(pairer.kind))
    names = pairer.vec.get_feature_names_out()
    order = np.argsort(-np.abs(phi))[:k]

    numeric = {"gap", "gap_log", "asp_between", "op_between", "n_asp", "n_op_sent", "asp_len", "op_len"}

    def label(i):  # đặc trưng số: ghi giá trị; đặc trưng có / không (one-hot, cờ): ghi có / không
        v = x[i]
        return f"{names[i]} [= {v:g}]" if names[i] in numeric else f"{names[i]} [{'có' if v else 'không'}]"
    return [(label(i), round(float(phi[i]), 3)) for i in order if phi[i] != 0]


# ---------- LIME theo từ (mọi bộ nối) ----------

def _drop_words(text: str, keep: list[bool], toks: list[tuple[int, int]]) -> tuple[str, dict[int, int]]:
    """Xoá các từ có keep=False; trả về câu mới và bảng đổi vị trí ký tự cũ → mới."""
    out, shift, pos_map, last = [], 0, {}, 0
    for (s, e), k in zip(toks, keep):
        out.append(text[last:s])
        if k:
            pos_map[s] = s - shift
            out.append(text[s:e])
            pos_map[e] = e - shift
        else:
            shift += e - s
        last = e
    out.append(text[last:])
    return "".join(out), pos_map


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _pair_probs(pairer, variants: list[tuple[str, Span, Span, list[Span]]]) -> np.ndarray:
    """Xác suất nối (a, op) cho nhiều biến thể câu cùng lúc (gọn hơn gọi score() từng câu).
    variants: (câu, a, op, các cụm còn lại)."""
    if hasattr(pairer, "vec"):  # LR / SVM / RF: dựng vector đặc trưng của đúng cặp rồi dự đoán một lần
        from src.models.ml_pairing import pair_features
        feats = [next(f for x, y, f in pair_features(t, [a, o] + rest) if x == a and y == o)
                 for t, a, o, rest in variants]
        return np.asarray(pairer.proba(feats))
    from src.models.transformer_pairing import mark  # ViSoBERT: câu đánh dấu cặp
    return np.asarray(pairer.proba([mark(t, a, o) for t, a, o, _ in variants]))


def _variant(text, keep, toks, spans, a, op):
    new, mp = _drop_words(text, keep, toks)
    sh = lambda s: Span(mp[s.start], mp[s.end], s.label, s.text)
    rest = [sh(s) for s in spans if s not in (a, op) and s.start in mp and s.end in mp]
    return new, sh(a), sh(op), rest


def _free_words(toks, a, op) -> list[int]:
    """Chỉ số các từ nằm ngoài hai cụm (LIME và deletion test không xoá từ trong hai cụm)."""
    inside = lambda s, e: a.start <= s and e <= a.end or op.start <= s and e <= op.end
    return [i for i, (s, e) in enumerate(toks) if not inside(s, e)]


def _lime(pairer, text, spans, a, op, n_samples=300, seed=0) -> list[tuple[int, float]]:
    """[(chỉ số từ, hệ số)] sắp theo |hệ số| giảm dần. Mục tiêu hồi quy là log-odds của xác suất nối."""
    rng = random.Random(seed)
    toks = words(text)
    free = _free_words(toks, a, op)
    if not free:
        return []
    masks, variants = [], []
    for n in range(n_samples):
        m = [True] * len(toks)
        if n:  # mẫu đầu = câu gốc
            for i in free:
                m[i] = rng.random() > 0.3
        masks.append([int(m[i]) for i in free])
        variants.append(_variant(text, m, toks, spans, a, op))
    X = np.array(masks, float)
    y = _logit(_pair_probs(pairer, variants))  # log-odds: tránh bão hoà khi xác suất gần 0 hoặc 1
    w = np.exp(-((1 - X.mean(1)) ** 2) / 0.25)  # mẫu càng giống câu gốc càng nặng
    Xb = np.hstack([X, np.ones((len(X), 1))])
    coef = np.linalg.lstsq(Xb * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0][:-1]
    return [(free[i], float(coef[i])) for i in np.argsort(-np.abs(coef))]


def lime_words(pairer, text: str, spans: list[Span], a: Span, op: Span,
               n_samples: int = 300, seed: int = 0) -> list[tuple[str, float]]:
    """Mức đóng góp (log-odds) của từng từ ngoài hai cụm vào xác suất nối (a, op)."""
    toks = words(text)
    return [(text[toks[i][0]:toks[i][1]], round(c, 3)) for i, c in _lime(pairer, text, spans, a, op, n_samples, seed)]


def deletion_test(pairer, text: str, spans: list[Span], a: Span, op: Span, k: int = 2, seed: int = 0,
                  n_samples: int = 300) -> dict:
    """Xoá k từ LIME cho là quan trọng nhất (đẩy về phía nối) so với xoá k từ ngẫu nhiên ngoài hai cụm.
    Đo mức GIẢM log-odds của xác suất nối (xác suất gần 1 bị bão hoà nên không dùng trực tiếp).
    Lời giải thích đáng tin nếu xoá top-k làm giảm nhiều hơn xoá ngẫu nhiên."""
    toks = words(text)
    free = _free_words(toks, a, op)
    contrib = [(i, c) for i, c in _lime(pairer, text, spans, a, op, n_samples, seed) if c > 0][:k]
    if len(free) < k or not contrib:
        return {}
    top = {i for i, _ in contrib}
    rnd = set(random.Random(seed + 1).sample(free, len(top)))
    keep = lambda drop: [i not in drop for i in range(len(toks))]
    variants = [_variant(text, keep(set()), toks, spans, a, op), _variant(text, keep(top), toks, spans, a, op),
                _variant(text, keep(rnd), toks, spans, a, op)]
    p = _pair_probs(pairer, variants)
    lo = _logit(p)
    return {"p_goc": round(float(p[0]), 4), "giam_top_k": round(float(lo[0] - lo[1]), 3),
            "giam_ngau_nhien": round(float(lo[0] - lo[2]), 3), "k": len(top),
            "tu_top_k": [text[toks[i][0]:toks[i][1]] for i in sorted(top)]}


def deletion_eval(pairer_name: str = "rf", n: int = 200, k: int = 2, seed: int = 0, n_samples: int = 300) -> dict:
    """Deletion test trên tập validation: các cặp mà bộ nối quyết định NỐI (p ≥ ngưỡng) trên cụm vàng,
    có ít nhất k từ ngoài hai cụm. Lấy ngẫu nhiên n cặp (seed cố định). Kết quả: reports/models/deletion_<bộ nối>.json."""
    from src.models.predict import load_pairer
    pairer = load_pairer(pairer_name)
    cands = []
    for r in load_jsonl(VAL_FILE):
        text, spans = r["content"], gold_spans(r)
        for a, op, prob in pairer.score(text, spans):
            if prob >= pairer.threshold and len(_free_words(words(text), a, op)) >= k:
                cands.append((text, spans, a, op))
    rng = random.Random(seed)
    sample = rng.sample(cands, min(n, len(cands)))
    rows = [d for t, sp, a, op in sample if (d := deletion_test(pairer, t, sp, a, op, k, seed, n_samples))]
    top = np.array([d["giam_top_k"] for d in rows])
    rnd = np.array([d["giam_ngau_nhien"] for d in rows])
    res = {"bo_noi": pairer_name, "k": k, "so_cap_ung_vien": len(cands), "so_cap_do": len(rows),
           "giam_logodds_top_k_tb": round(float(top.mean()), 3), "giam_logodds_ngau_nhien_tb": round(float(rnd.mean()), 3),
           "ty_le_top_k_giam_nhieu_hon": round(float((top > rnd).mean()), 3),
           "ty_le_bang_nhau": round(float(np.isclose(top, rnd).mean()), 3),
           "ty_le_ngau_nhien_giam_nhieu_hon": round(float((rnd > top).mean()), 3),
           "giam_logodds_top_k_trung_vi": round(float(np.median(top)), 3),
           "giam_logodds_ngau_nhien_trung_vi": round(float(np.median(rnd)), 3)}
    out = REPORTS / "models" / f"deletion_{pairer_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


# ---------- giải thích mọi bộ ba của một câu ----------

def explain_text(text: str, tagger: str = "crf", pairer: str = "lr", method: str = "auto") -> list[dict]:
    from src.models.predict import Pipeline
    pipe = Pipeline(tagger, pairer)
    from src.models.common import to_span
    spans = pipe.tagger.predict(text)
    out = pipe.predict(text)
    res = []
    for t in out["triplets"]:
        if not t["aspect"]:
            res.append({"triplet": (None, t["opinion"]["text"], t["polarity"]), "giai_thich": "khía cạnh ẩn"})
            continue
        a, op = to_span(t["aspect"], text), to_span(t["opinion"], text)
        m = method if method != "auto" else ("shap" if pipe.names[1] in ("lr", "svm") else "lime")
        why = linear_shap(pipe.pairer, text, spans, a, op) if m == "shap" else lime_words(pipe.pairer, text, spans, a, op)[:8]
        res.append({"triplet": (a.text, op.text, t["polarity"]), "p_noi": t["score"], "phuong_phap": m, "dong_gop": why})
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("global")
    g.add_argument("--pairer", default="lr", choices=["lr", "svm", "rf"])
    l = sub.add_parser("local")
    l.add_argument("--text", required=True)
    l.add_argument("--tagger", default="crf")
    l.add_argument("--pairer", default="lr")
    l.add_argument("--method", default="auto", choices=["auto", "shap", "lime"])
    d = sub.add_parser("deletion", help="deletion test trên val (xoá top-k từ theo LIME so với k từ ngẫu nhiên)")
    d.add_argument("--pairer", default="rf", choices=["lr", "svm", "rf", "visobert"])
    d.add_argument("--n", type=int, default=200)
    d.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "deletion":
        print(json.dumps(deletion_eval(a.pairer, a.n, a.k), ensure_ascii=False, indent=1))
    elif a.cmd == "global":
        print(json.dumps({"crf": crf_global(), "pairer": pairer_global(a.pairer)}, ensure_ascii=False, indent=1))
    else:
        for r in explain_text(a.text, a.tagger, a.pairer, a.method):
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
