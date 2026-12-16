"""Giải thích mô hình ASTE (PROJECT_PLAN §8.2).

Toàn cục (global):
  - CRF: đặc trưng trạng thái và chuyển nhãn có trọng số lớn nhất cho từng nhãn BIO.
  - LR / SVM / RF nối quan hệ: hệ số (hoặc độ quan trọng) của từng đặc trưng cặp.
Cục bộ (local), cho từng bộ ba dự đoán:
  - LR / SVM: SHAP tuyến tính, φ_i = w_i · (x_i − E[x_i]), kỳ vọng lấy trên các cặp ứng viên của val
    (đúng công thức của shap.LinearExplainer khi coi các đặc trưng độc lập; không cần cài thư viện shap).
  - ViSoBERT-pair (hoặc bất kỳ bộ nối nào): LIME theo từ — xoá ngẫu nhiên các từ ngoài hai cụm, đo xác suất nối,
    khớp hồi quy tuyến tính có trọng số theo độ gần với câu gốc → mức đóng góp của từng từ.
  - Kiểm tra xoá (deletion test): xoá top-k từ quan trọng nhất so với xoá k từ ngẫu nhiên → xác suất nối giảm bao nhiêu.

    python3 src/explain/lime_shap.py global --pairer lr
    python3 src/explain/lime_shap.py local --text "Chất vải mỏng quá, shop tư vấn nhiệt tình" --pairer lr
    python3 src/explain/lime_shap.py local --text "..." --tagger visobert --pairer visobert --method lime
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import ASPECT, VAL_FILE, gold_spans, load_jsonl, words  # noqa: E402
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
    """Đóng góp (theo log-odds) của từng đặc trưng vào quyết định nối cặp (a, op)."""
    from src.models.ml_pairing import pair_features
    if pairer.kind == "rf":
        raise ValueError("SHAP tuyến tính chỉ dùng cho lr / svm")
    f = next(f for x, y, f in pair_features(text, spans) if x == a and y == op)
    x = pairer.vec.transform([f]).toarray().ravel()
    phi = pairer.clf.coef_[0] * (x - _background_mean(pairer.kind))
    names = pairer.vec.get_feature_names_out()
    order = np.argsort(-np.abs(phi))[:k]
    return [(names[i], round(float(phi[i]), 3)) for i in order if phi[i] != 0]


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


def lime_words(pairer, text: str, spans: list[Span], a: Span, op: Span,
               n_samples: int = 300, seed: int = 0) -> list[tuple[str, float]]:
    """Mức đóng góp của từng từ (ngoài hai cụm) vào xác suất nối (a, op)."""
    rng = random.Random(seed)
    toks = words(text)
    inside = [a.start <= s and e <= a.end or op.start <= s and e <= op.end for s, e in toks]
    free = [i for i, x in enumerate(inside) if not x]
    if not free:
        return []
    masks, probs = [], []
    for n in range(n_samples):
        m = [True] * len(toks)
        if n:  # mẫu đầu = câu gốc
            for i in free:
                m[i] = rng.random() > 0.3
        new, mp = _drop_words(text, m, toks)
        a2 = Span(mp[a.start], mp[a.end], a.label, a.text)
        o2 = Span(mp[op.start], mp[op.end], op.label, op.text)
        others = [Span(mp[s.start], mp[s.end], s.label, s.text) for s in spans
                  if s not in (a, op) and s.start in mp and s.end in mp]
        p = next((p for x, y, p in pairer.score(new, [a2, o2] + others) if x == a2 and y == o2), 0.0)
        masks.append([int(m[i]) for i in free])
        probs.append(p)
    X = np.array(masks, float)
    p = np.clip(np.array(probs), 1e-4, 1 - 1e-4)
    y = np.log(p / (1 - p))  # log-odds: tránh bão hoà khi xác suất gần 0 hoặc 1
    w = np.exp(-((1 - X.mean(1)) ** 2) / 0.25)  # mẫu càng giống câu gốc càng nặng
    Xb = np.hstack([X, np.ones((len(X), 1))])
    coef = np.linalg.lstsq(Xb * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0][:-1]
    order = np.argsort(-np.abs(coef))
    return [(text[toks[free[i]][0]:toks[free[i]][1]], round(float(coef[i]), 3)) for i in order]


def deletion_test(pairer, text: str, spans: list[Span], a: Span, op: Span, k: int = 2, seed: int = 0) -> dict:
    """Xoá top-k từ theo LIME so với xoá k từ ngẫu nhiên: xác suất nối giảm bao nhiêu."""
    toks = words(text)
    contrib = lime_words(pairer, text, spans, a, op)
    if not contrib:
        return {}
    base = next(p for x, y, p in pairer.score(text, spans) if x == a and y == op)

    def drop(targets):
        keep = [text[s:e] not in targets for s, e in toks]
        for i, (s, e) in enumerate(toks):  # không xoá từ trong hai cụm
            if a.start <= s and e <= a.end or op.start <= s and e <= op.end:
                keep[i] = True
        new, mp = _drop_words(text, keep, toks)
        a2, o2 = Span(mp[a.start], mp[a.end], a.label, a.text), Span(mp[op.start], mp[op.end], op.label, op.text)
        return next((p for x, y, p in pairer.score(new, [a2, o2]) if x == a2 and y == o2), 0.0)

    top = {w for w, c in contrib[:k] if c > 0}
    rnd = set(random.Random(seed).sample([w for w, _ in contrib], min(k, len(contrib))))
    return {"p_goc": round(base, 3), "xoa_top_k": round(drop(top), 3), "xoa_ngau_nhien": round(drop(rnd), 3)}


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
    a = ap.parse_args()
    if a.cmd == "global":
        print(json.dumps({"crf": crf_global(), "pairer": pairer_global(a.pairer)}, ensure_ascii=False, indent=1))
    else:
        for r in explain_text(a.text, a.tagger, a.pairer, a.method):
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
