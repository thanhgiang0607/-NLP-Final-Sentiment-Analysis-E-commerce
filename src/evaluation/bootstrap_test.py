"""Paired bootstrap trên dự đoán Test đã lưu (không chạy lại mô hình): khoảng tin cậy 95% của Triplet F1
và kiểm định chênh lệch giữa từng cặp mô hình.

Lấy mẫu lại theo câu (có hoàn lại), cùng một tập chỉ số câu cho mọi mô hình trong mỗi lần lặp (paired),
tính lại Triplet F1 micro trên mẫu, lặp B lần. p hai phía = 2 · min(P(Δ ≤ 0), P(Δ ≥ 0)).

    python3 src/evaluation/bootstrap_test.py            # → reports/models/bootstrap_test.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
sys.path.insert(0, str(ROOT / "labeling"))
from aste_metrics import triplets  # noqa: E402

# Tên file dự đoán theo notebook 06: reports/models/pred_test_<tên>.jsonl
MODELS = ["rule", "crf_lr", "crf_svm", "crf_rf", "bilstm-crf_lr", "visobert_visobert"]
NAMES = {"rule": "Luật", "crf_lr": "CRF + LR", "crf_svm": "CRF + SVM", "crf_rf": "CRF + RF",
         "bilstm-crf_lr": "BiLSTM-CRF + LR", "visobert_visobert": "ViSoBERT + ViSoBERT"}
# Cặp cần kiểm định: mỗi mô hình học so với luật, và giữa các mô hình đại diện của từng nhóm
PAIRS = [("rule", m) for m in MODELS[1:]] + [("crf_lr", "bilstm-crf_lr"), ("crf_lr", "visobert_visobert"),
                                            ("bilstm-crf_lr", "visobert_visobert")]
B, SEED = 10_000, 0


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def counts(pred, gold):
    """Mỗi câu: (số bộ ba đúng, số bộ ba dự đoán, số bộ ba đáp án)."""
    P = {r["review_id"]: triplets(r) for r in pred}
    return np.array([[len(P.get(g["review_id"], set()) & triplets(g)), len(P.get(g["review_id"], set())), len(triplets(g))]
                     for g in gold], dtype=float)


def f1(c):  # c: (..., 3) tổng theo câu
    tp, npred, ngold = c[..., 0], c[..., 1], c[..., 2]
    p, r = tp / np.maximum(npred, 1), tp / np.maximum(ngold, 1)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)


def main():
    gold = load(ROOT / "data" / "labeled" / "aste_test.jsonl")
    C = {m: counts(load(ROOT / "reports" / "models" / f"pred_test_{m}.jsonl"), gold) for m in MODELS}
    idx = np.random.default_rng(SEED).integers(0, len(gold), size=(B, len(gold)))
    boot = {m: f1(C[m][idx].sum(1)) for m in MODELS}          # B giá trị F1 / mô hình
    point = {m: float(f1(C[m].sum(0))) for m in MODELS}
    res = {"so_cau": len(gold), "B": B, "seed": SEED, "mo_hinh": {}, "so_sanh": []}
    for m in MODELS:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        res["mo_hinh"][NAMES[m]] = {"triplet_f1": round(point[m], 4), "ci95": [round(lo, 4), round(hi, 4)]}
    for a, b in PAIRS:
        d = boot[b] - boot[a]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        res["so_sanh"].append({"A": NAMES[a], "B": NAMES[b], "delta_B_tru_A": round(point[b] - point[a], 4),
                               "ci95": [round(lo, 4), round(hi, 4)], "p": round(float(p), 4)})
    out = ROOT / "reports" / "models" / "bootstrap_test.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res["mo_hinh"].items():
        print(f"{k:22} F1 {v['triplet_f1']:.4f}  CI95 [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    for s in res["so_sanh"]:
        print(f"{s['B']:20} − {s['A']:16} Δ {s['delta_B_tru_A']:+.4f}  CI95 [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  p = {s['p']:.4f}")
    print("→", out)


if __name__ == "__main__":
    main()
