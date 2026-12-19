"""Gom cụm khía cạnh thành chủ đề và tổng hợp khen / chê theo chủ đề (PROJECT_PLAN §7.5, §10 #7).

Cụm khía cạnh là văn bản tự do ("vải", "chất vải", "chất liệu", "ship", "shipper", "giao hàng"...).
Để thống kê "bao nhiêu người chê chất liệu" cần gom chúng thành chủ đề.

Cách làm cuối cùng: LUẬT TỪ KHOÁ có thứ tự (TOPIC_RULES) → 14 chủ đề cố định + "khác".
Vì sao không phân cụm tự động: lệnh `compare` so phân cụm Agglomerative (TF-IDF ký tự / ViSoBERT) với
chủ đề tham chiếu của 116 cụm phổ biến (reports/clustering/ref_topics.json; LLM đề xuất, nhóm rà lại).
Trên train + val, sau rà tay (19/12): TF-IDF ARI 0,267 (gom theo mặt chữ: "giá"–"giày"), ViSoBERT cụm đứng
riêng 0,079, ViSoBERT theo ngữ cảnh 0,478 — dù đã chọn k tốt nhất theo chính tham chiếu; luật từ khoá đạt 0,494 mà
không cần chọn k, chủ đề có tên sẵn và ổn định khi thêm dữ liệu → dùng luật.

    python3 src/clustering/aspect_clustering.py summary                  # dữ liệu đã gán: độ phủ, khen/chê theo chủ đề
    python3 src/clustering/aspect_clustering.py summary --source pool --n 3000   # bình luận chưa gán, bộ ba do mô hình trích
    python3 src/clustering/aspect_clustering.py compare                  # so phân cụm tự động với tham chiếu (cần transformers)

Dùng trong app:
    from src.clustering.aspect_clustering import TopicMap, summarize
    TopicMap.load().topic("chất liệu vải")     # → "Chất liệu"
    summarize([pipe.predict(t) for t in texts])  # → {chủ đề: {"POS": n, "NEU": n, "NEG": n, "top_opinions": [...]}}

Kết quả: models/aspect_topics.json (cụm → chủ đề), reports/clustering/topic_summary.csv, uncovered.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import DATA, MODELS, REPORTS, load_jsonl  # noqa: E402
from src.preprocessing.tokenizer import normalize_word  # noqa: E402
from ls_common import words  # noqa: E402

TOPIC_PATH = MODELS / "aspect_topics.json"
OUT_DIR = REPORTS / "clustering"
REF_PATH = OUT_DIR / "ref_topics.json"
# KHÔNG dùng aste_test.jsonl: luật, độ phủ và thí nghiệm ARI chỉ xây / đo trên train + val (test chỉ dùng một lần)
LABELED = [DATA / f for f in ("aste_train.jsonl", "aste_train_llm.jsonl", "aste_val.jsonl")]
CLEAN = Path(__file__).resolve().parents[2] / "data" / "processed" / "clean.csv"
IMPLICIT = "Chung (khía cạnh ẩn)"
OTHER = "Khác"

# Thứ tự quan trọng: luật đứng trước thắng ("nhân viên giao hàng" → Giao hàng, không phải Dịch vụ;
# "chất lượng âm thanh" → Tính năng, không phải Chất lượng). Khớp theo nguyên từ, trên cụm đã chuẩn hoá.
TOPIC_RULES: list[tuple[str, list[str]]] = [
    ("Giao hàng", ["giao", "giao hàng", "giao hành", "ship", "shipper", "shiper", "vận chuyển", "nhận hàng",
                   "người giao", "đơn vị vận chuyển", "chuyển phát", "gia hàng", "gửi", "gửi hàng"]),
    ("Đóng gói", ["đóng gói", "đóng hàng", "gói hàng", "gói", "bao bì", "bọc", "bao bọc", "bọc hàng", "thùng",
                  "hộp", "vỏ hộp", "chống sốc", "carton", "tem niêm phong", "seal"]),
    ("Giá", ["giá", "giá cả", "giá tiền", "giá thành", "tầm giá", "tiền", "khuyến mãi", "giảm giá", "sale",
             "voucher", "chi phí"]),
    ("Shop & dịch vụ", ["shop", "tiki", "dịch vụ", "tư vấn", "nhân viên", "chăm sóc khách hàng", "cskh",
                        "bảo hành", "phiếu bảo hành", "đổi trả", "hỗ trợ", "phản hồi", "làm ăn", "người bán",
                        "nhà bán", "seller", "bán hàng", "quà tặng", "quà"]),
    ("Hạn dùng & chính hãng", ["date", "hạn sử dụng", "hsd", "hạn dùng", "xuất xứ", "chính hãng", "nguồn gốc",
                               "hàng thật", "hàng giả", "tem", "auth", "hạn", "thương hiệu", "hãng"]),
    ("Mùi vị", ["mùi", "vị", "hương", "mùi vị", "hương vị", "mùi hương"]),
    ("Tính năng & hiệu năng", ["pin", "sạc", "tốc độ", "âm thanh", "loa", "bass", "tiếng", "âm lượng", "mic",
                               "sóng", "mạng", "wifi", "kết nối", "bắt sóng", "tín hiệu", "bluetooth",
                               "giữ nhiệt", "giữ lạnh", "giữ nóng", "làm lạnh", "làm mát", "công suất",
                               "cài đặt", "lắp đặt", "phần mềm", "chức năng", "tính năng", "hiệu năng",
                               "camera", "màn hình", "hình ảnh", "độ phân giải", "góc nhìn", "scan", "mực in",
                               "mực", "cảm biến", "độ nhạy", "click", "hướng dẫn sử dụng", "sử dụng", "hoạt động", "vận hành",
                               "gió", "đun", "nấu", "rửa", "hút", "thấm dầu", "tia nước", "độ ồn"]),
    ("Kích cỡ", ["size", "kích thước", "kích cỡ", "cỡ", "form", "độ dài", "chiều dài", "dung tích"]),
    ("Mẫu mã & màu sắc", ["mẫu", "mẫu mã", "màu", "màu sắc", "thiết kế", "kiểu dáng", "kiểu", "hình thức",
                          "hoa văn", "họa tiết", "ngoại hình", "bề ngoài", "bên ngoài", "style", "dáng"]),
    ("Chất liệu", ["vải", "chất liệu", "chất vải", "da", "nhựa", "inox", "gỗ", "cotton", "len", "thun",
                   "kim loại", "thép", "sứ", "thủy tinh", "lót", "co giãn", "đàn hồi", "độ đàn hồi", "chun", "nếp"]),
    ("Chi tiết & hoàn thiện", ["đường may", "đường chỉ may", "may", "chỉ", "hoàn thiện", "gia công", "khóa",
                               "dây kéo", "nút", "cúc", "keo", "nắp", "nắp đậy", "quai", "tay cầm", "đế",
                               "dây", "ngăn", "miếng dán", "chân", "bánh xe", "con lăn"]),
    ("Sách: nội dung & bản in", ["nội dung", "cốt truyện", "bản dịch", "dịch", "tác giả", "bìa", "giấy",
                                 "trang", "in ấn", "minh họa", "chữ", "boxset"]),
    ("Chất lượng & độ bền", ["chất lượng", "chất", "bền", "độ bền", "giặt"]),
    ("Sản phẩm (chung)", ["sản phẩm", "hàng", "đồ", "món", "thiết bị", "áo", "quần", "giày", "giầy", "dép",
                          "vớ", "túi", "ví", "bình", "nồi", "ấm", "ly", "ca", "cốc", "bếp", "tủ lạnh", "tủ",
                          "quạt", "gối", "thảm", "máy", "chuột", "bàn phím", "phím", "máy in", "máy tính",
                          "tai nghe", "cáp", "sách", "truyện", "kính", "sữa", "son", "dầu", "kem", "đồng hồ",
                          "điện thoại", "ốp", "nệm", "chăn", "balo", "nước", "rau", "đèn", "bút", "vở", "sản phảm",
                          "phụ kiện", "remote", "vòng", "ống hút", "chảo", "khay", "vali", "cân", "tạ", "gel",
                          "kẹp", "chuông", "cây lau nhà", "bộ lau", "cặp", "box"]),
]
# Ngoại lệ khớp nguyên cụm, xét trước luật: tên sản phẩm chứa từ khoá của chủ đề khác.
EXACT = {"máy in": "Sản phẩm (chung)", "bộ phát wifi": "Sản phẩm (chung)", "in": "Tính năng & hiệu năng",
         "máy giặt": "Sản phẩm (chung)", "máy hút bụi": "Sản phẩm (chung)", "nồi cơm": "Sản phẩm (chung)",
         "nồi cơm điện": "Sản phẩm (chung)", "hộp cơm": "Sản phẩm (chung)", "ấm đun": "Sản phẩm (chung)",
         "ấm đun nước": "Sản phẩm (chung)", "quạt hút": "Sản phẩm (chung)", "kem chống nắng": "Sản phẩm (chung)"}
# Sửa theo kết quả rà tay 220 cụm phổ biến (19/12, reports/clustering/review/). Cụm đa nghĩa cần ngữ cảnh
# ("da", "in", "trang", "bên ngoài", "hình ảnh", "nhân viên") giữ nguyên: luật theo cụm không phân biệt được.
_PART, _GEN, _FEAT, _SVC = "Chi tiết & hoàn thiện", "Sản phẩm (chung)", "Tính năng & hiệu năng", "Shop & dịch vụ"
EXACT.update({
    "chất": "Chất liệu", "lắp đặt": _SVC, "hướng dẫn sử dụng": _SVC, "hàng tặng": _SVC,
    "nước": _FEAT, "giặt": _FEAT, "cơm": _FEAT, "bộ nhớ": _FEAT,
    "phím": _PART, "phím bàn phím": _PART, "đèn led": _PART, "khay lẩu": _PART, "thân bình": _PART,
    "lắp ráp": _PART, "chốt": _PART, "cán cầm": _PART,
    "loa": _GEN, "camera": _GEN, "durex": _GEN, "hang": _GEN, "mđt": _GEN, "tả": _GEN, "kcn dạng mới": _GEN,
    "viên nén": _GEN, "viên giặt": _GEN, "miếng lau nhà": _GEN, "miếng dán": _GEN, "quần vải thun": _GEN,
    "áo thun": _GEN, "nếp": _GEN,
    "bài học": "Sách: nội dung & bản in", "bao nhựa": "Đóng gói", "phí giao hàng": "Giá",
})
TOPICS = [t for t, _ in TOPIC_RULES] + [OTHER, IMPLICIT]


def normalize(phrase: str) -> str:
    toks = [phrase[a:b] for a, b in words(phrase)]
    norm = [normalize_word(w, toks[i - 1] if i else None) for i, w in enumerate(toks)]
    return " ".join(w for w in norm if re.search(r"\w", w)).strip()


_PATTERNS = [(t, re.compile(r"(?<!\w)(?:" + "|".join(sorted(map(re.escape, kws), key=len, reverse=True)) + r")(?!\w)"))
             for t, kws in TOPIC_RULES]


def rule_topic(phrase: str | None) -> str:
    if not phrase:
        return IMPLICIT
    key = normalize(phrase)
    if key in EXACT:
        return EXACT[key]
    for t, pat in _PATTERNS:
        if pat.search(key):
            return t
    return OTHER


class TopicMap:
    """Cụm khía cạnh → chủ đề. Dùng bảng đã lưu (có thể sửa tay) rồi mới tới luật."""

    def __init__(self, mapping: dict[str, str] | None = None):
        self.mapping = mapping or {}

    @classmethod
    def load(cls, path: Path = TOPIC_PATH) -> "TopicMap":
        p = Path(path)
        return cls(json.loads(p.read_text(encoding="utf-8"))["mapping"] if p.exists() else {})

    def topic(self, phrase: str | None) -> str:
        if not phrase:
            return IMPLICIT
        return self.mapping.get(normalize(phrase)) or rule_topic(phrase)


def summarize(outputs: list[dict], topic_map: TopicMap | None = None, top: int = 5) -> dict:
    """Tổng hợp bộ ba (đầu ra predict.py hoặc bản ghi aste_*.jsonl) theo chủ đề:
    số lần khen / trung lập / chê và các ý kiến hay gặp nhất."""
    tm = topic_map or TopicMap.load()
    stat: dict[str, Counter] = defaultdict(Counter)
    ops: dict[str, Counter] = defaultdict(Counter)
    for out in outputs:
        for t in out["triplets"]:
            topic = tm.topic((t["aspect"] or {}).get("text"))
            stat[topic][t["polarity"]] += 1
            ops[topic][(normalize(t["opinion"]["text"]), t["polarity"])] += 1
    res = {}
    for topic in sorted(stat, key=lambda k: -sum(stat[k].values())):
        c = stat[topic]
        res[topic] = {"POS": c["POS"], "NEU": c["NEU"], "NEG": c["NEG"], "total": sum(c.values()),
                      "top_opinions": [(o, p, n) for (o, p), n in ops[topic].most_common(top)]}
    return res


# ---------- dữ liệu ----------

def load_outputs(source: str, n: int, tagger: str, pairer: str) -> list[dict]:
    if source == "labeled":
        return load_jsonl(LABELED)
    import pandas as pd
    from src.models.predict import Pipeline
    df = pd.read_csv(CLEAN, dtype={"review_id": str}).sample(n, random_state=42)
    return Pipeline(tagger, pairer).predict_many(df["content"].tolist())


def cmd_summary(a) -> None:
    outs = load_outputs(a.source, a.n, a.tagger, a.pairer)
    cnt = Counter(normalize(t["aspect"]["text"]) for o in outs for t in o["triplets"] if t["aspect"])
    cnt.pop("", None)
    mapping = {p: rule_topic(p) for p in cnt}
    total = sum(cnt.values())
    covered = sum(c for p, c in cnt.items() if mapping[p] != OTHER)
    top300 = cnt.most_common(300)
    cov300 = sum(c for p, c in top300 if mapping[p] != OTHER) / sum(c for _, c in top300)
    print(f"{len(outs)} bình luận · {total} lần nhắc khía cạnh rõ · {len(cnt)} cụm khác nhau")
    print(f"Độ phủ của luật (không rơi vào '{OTHER}'): {covered / total:.1%} số lần nhắc; "
          f"{cov300:.1%} trong 300 cụm phổ biến nhất")

    summ = summarize(outs, TopicMap(mapping))
    print(f"\n{'Chủ đề':26}{'Tổng':>6}{'Khen':>6}{'TL':>5}{'Chê':>6}{'% chê':>7}  Ý kiến hay gặp")
    for topic, s in summ.items():
        tops = ", ".join(f"{o}({n})" for o, _, n in s["top_opinions"][:3])
        print(f"{topic:26}{s['total']:>6}{s['POS']:>6}{s['NEU']:>5}{s['NEG']:>6}{s['NEG'] / s['total']:>7.0%}  {tops}")

    MODELS.mkdir(parents=True, exist_ok=True)
    TOPIC_PATH.write_text(json.dumps({"method": "rules", "source": a.source, "topics": TOPICS, "mapping": mapping},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "topic_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chu_de", "tong", "khen", "trung_lap", "che", "y_kien_hay_gap"])
        for topic, s in summ.items():
            w.writerow([topic, s["total"], s["POS"], s["NEU"], s["NEG"],
                        "; ".join(f"{o} [{p}] ×{n}" for o, p, n in s["top_opinions"])])
    with open(OUT_DIR / "uncovered.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cum_khia_canh", "so_lan"])
        w.writerows([(p, c) for p, c in cnt.most_common() if mapping[p] == OTHER])
    print(f"\n→ {TOPIC_PATH}, {OUT_DIR / 'topic_summary.csv'}, {OUT_DIR / 'uncovered.csv'} (cụm chưa có luật, để bổ sung từ khoá)")


# ---------- so sánh với phân cụm tự động ----------

def _embed(phrases: list[str], kind: str) -> "np.ndarray":
    import numpy as np
    if kind == "tfidf":
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize as l2
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(phrases)
        word = TfidfVectorizer(analyzer="word", token_pattern=r"\w+", sublinear_tf=True).fit_transform(phrases)
        return l2(hstack([char, 0.7 * word]).tocsr()).toarray()
    import torch
    from transformers import AutoModel
    from src.preprocessing.tokenizer import load_visobert_tokenizer
    tok = load_visobert_tokenizer("uitnlp/visobert")  # AutoTokenizer của transformers 5 cắt vụn âm tiết
    model = AutoModel.from_pretrained("uitnlp/visobert").eval()
    vecs = []
    with torch.no_grad():
        if kind == "visobert":  # cụm đứng riêng, trung bình sub-token (bỏ <s>)
            for i in range(0, len(phrases), 64):
                enc = tok(phrases[i:i + 64], padding=True, return_tensors="pt")
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).clone()
                m[:, 0] = 0
                vecs.append(((h * m).sum(1) / m.sum(1)).numpy())
            X = np.vstack(vecs)
        else:  # visobert-ctx: trung bình vector của cụm trong tối đa 20 câu chứa nó
            occ = {p: [] for p in phrases}
            for r in load_jsonl(LABELED):
                for t in r["triplets"]:
                    if t["aspect"] and (k := normalize(t["aspect"]["text"])) in occ and len(occ[k]) < 20:
                        occ[k].append((r["content"], t["aspect"]["start"], t["aspect"]["end"]))
            for p in phrases:
                vs = []
                for text, s, e in occ[p]:
                    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=256, return_tensors="pt")
                    off = enc.pop("offset_mapping")[0].tolist()
                    h = model(**enc).last_hidden_state[0]
                    idx = [i for i, (a, b) in enumerate(off) if b > a and a < e and b > s]
                    if idx:
                        vs.append(h[idx].mean(0).numpy())
                vecs.append(np.mean(vs, 0))
            X = np.vstack(vecs)
            X = X - X.mean(0)  # bỏ hướng chung của vector BERT
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def cmd_compare(a) -> None:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))
    gold = {p: t for t, ps in ref.items() for p in ps}
    cnt = Counter(normalize(t["aspect"]["text"]) for r in load_jsonl(LABELED) for t in r["triplets"] if t["aspect"])
    phrases = [p for p, c in cnt.most_common(800) if c >= 2 and p]
    idx = [i for i, p in enumerate(phrases) if p in gold]
    g = [gold[phrases[i]] for i in idx]
    print(f"{len(phrases)} cụm (≥ 2 lần) · {len(idx)} cụm có chủ đề tham chiếu ({len(ref)} chủ đề)")
    rows = []
    for kind in a.embed:
        X = _embed(phrases, kind)
        best = None
        for k in range(20, 161, 10):
            lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
            ari = adjusted_rand_score(g, [lab[i] for i in idx])
            if best is None or ari > best[1]:
                best = (k, ari, silhouette_score(X, lab, metric="cosine"))
        rows.append({"embed": kind, "k": best[0], "ari": round(best[1], 3), "silhouette": round(float(best[2]), 3)})
        print(f"  Agglomerative + {kind:13} ARI tốt nhất {best[1]:.3f} (k = {best[0]}, silhouette {best[2]:.3f})")
    rule_ari = adjusted_rand_score(g, [rule_topic(phrases[i]) for i in idx])
    rows.append({"embed": "luật từ khoá", "k": len({rule_topic(phrases[i]) for i in idx}), "ari": round(rule_ari, 3)})
    print(f"  Luật từ khoá (không chọn k)    ARI {rule_ari:.3f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "compare_clustering.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"→ {OUT_DIR / 'compare_clustering.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--source", choices=["labeled", "pool"], default="labeled")
    s.add_argument("--n", type=int, default=3000, help="số bình luận lấy từ clean.csv khi --source pool")
    s.add_argument("--tagger", default="crf")
    s.add_argument("--pairer", default="lr")
    c = sub.add_parser("compare")
    c.add_argument("--embed", nargs="+", default=["tfidf", "visobert", "visobert-ctx"],
                   choices=["tfidf", "visobert", "visobert-ctx"])
    a = ap.parse_args()
    cmd_summary(a) if a.cmd == "summary" else cmd_compare(a)


if __name__ == "__main__":
    main()
