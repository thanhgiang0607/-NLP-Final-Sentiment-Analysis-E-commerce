"""Gom các cụm khía cạnh cùng nghĩa thành chủ đề (PROJECT_PLAN §7.5).

Cụm khía cạnh là văn bản tự do ("vải", "chất vải", "chất liệu", "ship", "shipper", "giao hàng"...).
Để thống kê "bao nhiêu người chê chất liệu" cần gom chúng thành chủ đề:

  1. Lấy cụm khía cạnh: từ dữ liệu đã gán (--source labeled) hoặc trích bằng mô hình trên kho chưa gán
     (--source pool, mặc định CRF + LR trên clean.csv).
  2. Chuẩn hoá (chữ thường, teencode, bỏ dấu câu) rồi đếm tần suất; giữ cụm xuất hiện ≥ --min-freq lần.
  3. Biểu diễn: TF-IDF n-gram ký tự (2–4, bắt "ship"/"shipper", "chất liệu"/"chất liệu vải") + TF-IDF từ;
     tuỳ chọn --embed visobert: trung bình embedding ViSoBERT của cụm.
  4. Phân cụm Agglomerative (cosine, average linkage); chọn số chủ đề k theo silhouette.
  5. Đặt tên chủ đề = cụm xuất hiện nhiều nhất trong nhóm.

    python3 src/clustering/aspect_clustering.py --source labeled
    python3 src/clustering/aspect_clustering.py --source pool --n 5000 --min-freq 3
    python3 src/clustering/aspect_clustering.py --source labeled --k 25          # cố định số chủ đề

Kết quả: models/aspect_topics.json ({cụm: chủ đề}), reports/clustering/aspect_clusters.csv và silhouette theo k.
Dùng trong app:
    from src.clustering.aspect_clustering import TopicMap
    TopicMap.load().topic("chất liệu vải")   # → tên chủ đề chứa cụm này (vd "chất lượng")
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import DATA, MODELS, REPORTS, load_jsonl  # noqa: E402
from src.preprocessing.tokenizer import normalize_word  # noqa: E402
from ls_common import words  # noqa: E402

import numpy as np  # noqa: E402

TOPIC_PATH = MODELS / "aspect_topics.json"
OUT_DIR = REPORTS / "clustering"
LABELED = [DATA / f for f in ("aste_train.jsonl", "aste_train_llm.jsonl", "aste_val.jsonl", "aste_test.jsonl")]


def normalize(phrase: str) -> str:
    toks = [phrase[a:b] for a, b in words(phrase)]
    norm = [normalize_word(w, toks[i - 1] if i else None) for i, w in enumerate(toks)]
    return " ".join(w for w in norm if re.search(r"\w", w)).strip()


def aspects_labeled() -> Counter:
    return Counter(normalize(t["aspect"]["text"]) for r in load_jsonl(LABELED)
                   for t in r["triplets"] if t["aspect"])


def aspects_pool(n: int, tagger: str, pairer: str, seed: int = 42) -> Counter:
    import pandas as pd
    from src.models.predict import Pipeline
    df = pd.read_csv(ROOT_CLEAN, dtype={"review_id": str})
    df = df.sample(min(n, len(df)), random_state=seed)
    pipe = Pipeline(tagger, pairer)
    cnt = Counter()
    for out in pipe.predict_many(df["content"].tolist()):
        cnt.update(normalize(t["aspect"]["text"]) for t in out["triplets"] if t["aspect"])
    return cnt


ROOT_CLEAN = Path(__file__).resolve().parents[2] / "data" / "processed" / "clean.csv"


def vectorize(phrases: list[str], embed: str = "tfidf") -> np.ndarray:
    if embed == "visobert":
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("uitnlp/visobert")
        model = AutoModel.from_pretrained("uitnlp/visobert").eval()
        vecs = []
        with torch.no_grad():
            for i in range(0, len(phrases), 64):
                enc = tok(phrases[i:i + 64], padding=True, return_tensors="pt")
                h = model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1)
                vecs.append(((h * m).sum(1) / m.sum(1)).numpy())
        X = np.vstack(vecs)
        return X / np.linalg.norm(X, axis=1, keepdims=True)
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as l2
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(phrases)
    word = TfidfVectorizer(analyzer="word", token_pattern=r"\w+", sublinear_tf=True).fit_transform(phrases)
    return l2(hstack([char, 0.7 * word]).tocsr()).toarray()


def cluster(X: np.ndarray, ks: list[int]) -> tuple[np.ndarray, int, list[tuple[int, float]]]:
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    scores, best = [], (None, -1.0, None)
    for k in ks:
        if k >= len(X):
            break
        lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
        s = silhouette_score(X, lab, metric="cosine")
        scores.append((k, round(float(s), 4)))
        if s > best[1]:
            best = (lab, s, k)
    return best[0], best[2], scores


class TopicMap:
    def __init__(self, mapping: dict[str, str]):
        self.mapping = mapping

    @classmethod
    def load(cls, path: Path = TOPIC_PATH) -> "TopicMap":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["mapping"])

    def topic(self, phrase: str | None) -> str:
        if not phrase:
            return "chung (khía cạnh ẩn)"
        key = normalize(phrase)
        if key in self.mapping:
            return self.mapping[key]
        # chưa gặp: thử bỏ dần từ đầu ("chất liệu vải này" → "liệu vải này" → ...) rồi từ cuối
        toks = key.split()
        for i in range(1, len(toks)):
            for sub in (" ".join(toks[i:]), " ".join(toks[:-i])):
                if sub in self.mapping:
                    return self.mapping[sub]
        return "khác"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["labeled", "pool"], default="labeled")
    ap.add_argument("--n", type=int, default=5000, help="số bình luận lấy từ clean.csv khi --source pool")
    ap.add_argument("--tagger", default="crf")
    ap.add_argument("--pairer", default="lr")
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--max-phrases", type=int, default=800)
    ap.add_argument("--embed", choices=["tfidf", "visobert"], default="tfidf")
    ap.add_argument("--k", type=int, help="cố định số chủ đề (mặc định chọn theo silhouette)")
    a = ap.parse_args()

    cnt = aspects_labeled() if a.source == "labeled" else aspects_pool(a.n, a.tagger, a.pairer)
    cnt.pop("", None)
    items = [(p, c) for p, c in cnt.most_common(a.max_phrases) if c >= a.min_freq]
    phrases = [p for p, _ in items]
    freq = dict(items)
    print(f"{sum(cnt.values())} lần nhắc khía cạnh, {len(cnt)} cụm khác nhau → giữ {len(phrases)} cụm (≥ {a.min_freq} lần)")
    X = vectorize(phrases, a.embed)
    ks = [a.k] if a.k else list(range(10, min(61, len(phrases)), 2))
    labels, k, scores = cluster(X, ks)
    groups: dict[int, list[str]] = {}
    for p, l in zip(phrases, labels):
        groups.setdefault(int(l), []).append(p)
    names = {l: max(ps, key=lambda p: freq[p]) for l, ps in groups.items()}
    mapping = {p: names[int(l)] for p, l in zip(phrases, labels)}

    MODELS.mkdir(parents=True, exist_ok=True)
    TOPIC_PATH.write_text(json.dumps({"source": a.source, "k": k, "embed": a.embed, "mapping": mapping},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "aspect_clusters.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["chu_de", "cum_khia_canh", "so_lan", "tong_lan_chu_de"])
        for l in sorted(groups, key=lambda l: -sum(freq[p] for p in groups[l])):
            tot = sum(freq[p] for p in groups[l])
            for p in sorted(groups[l], key=lambda p: -freq[p]):
                w.writerow([names[l], p, freq[p], tot])
    (OUT_DIR / "silhouette.json").write_text(json.dumps(scores))
    print(f"Chọn k = {k} (silhouette {dict(scores).get(k)})")
    for l in sorted(groups, key=lambda l: -sum(freq[p] for p in groups[l]))[:12]:
        ps = sorted(groups[l], key=lambda p: -freq[p])
        print(f"  {names[l]:<18} {sum(freq[p] for p in ps):5} lần: {', '.join(ps[:7])}")
    print(f"→ {TOPIC_PATH}, {OUT_DIR / 'aspect_clusters.csv'}")


if __name__ == "__main__":
    main()
