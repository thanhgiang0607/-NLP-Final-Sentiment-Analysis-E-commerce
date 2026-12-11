"""Chọn và đóng băng ID pilot / test / val từ clean.csv (PROJECT_PLAN.md §5.2).

    python3 labeling/split_data.py --input data/processed/clean.csv --pilot 100 --test 600 --val 400 --out data/splits

Đầu ra trong --out: pilot_ids.txt, test_ids.txt, val_ids.txt (mỗi dòng 1 review_id)
và stats.csv (số câu theo tập × ngành × rating). Cùng --seed thì ra giống hệt.

Chọn thêm train đợt 1 (tuần 4) từ phần còn lại, KHÔNG đụng tới pilot/test/val đã đóng băng:
    python3 labeling/split_data.py --input data/processed/clean.csv --train 600 --out data/splits
→ train_ids.txt + stats_train.csv. Số câu mỗi ngành theo tỉ lệ tự nhiên (không sàn 30 câu), vẫn lấy dư
1–3 sao và ≤ 3 câu/sản phẩm.
"""

import argparse
from pathlib import Path

import pandas as pd

LOW_SHARE = 0.3
MIN_PER_CATEGORY = 30
MAX_PER_PRODUCT = 3


def quotas(counts, total):
    fixed = {c: n for c, n in counts.items() if n * total / counts.sum() < MIN_PER_CATEGORY}
    fixed = {c: min(n, MIN_PER_CATEGORY) for c, n in fixed.items()}
    rest = counts.drop(list(fixed))
    share = rest / rest.sum() * (total - sum(fixed.values()))
    q = share.astype(int)
    q[(share - q).sort_values(ascending=False).index[: total - sum(fixed.values()) - q.sum()]] += 1
    return {**fixed, **q.to_dict()}


def pick(group, n):
    low = group[group.rating <= 3]
    n_low = min(len(low), round(n * LOW_SHARE))
    high = group[group.rating > 3].head(n - n_low)
    low = low.head(n - len(high))
    return pd.concat([low, high])


def prop(counts, total):
    """Chia `total` theo tỉ lệ `counts` (làm tròn theo phần dư lớn nhất), không có sàn mỗi ngành."""
    share = counts / counts.sum() * total
    q = share.astype(int)
    q[(share - q).sort_values(ascending=False).index[: total - q.sum()]] += 1
    return q.to_dict()


def pick_train(df, n, out):
    """Train đợt 1: theo tỉ lệ tự nhiên của ngành (không sàn 30 câu như test), vẫn lấy dư 1–3 sao."""
    used = set()
    for name in ("pilot", "test", "val"):
        used |= {int(x) for x in (out / f"{name}_ids.txt").read_text().split()}
    rest = df[~df.review_id.isin(used)]
    pool = rest.groupby("product_id").head(MAX_PER_PRODUCT)
    avail = pool.category.value_counts()
    q = prop(rest.category.value_counts(), n)
    # ngành không đủ câu (sau giới hạn mỗi sản phẩm) thì lấy hết, phần thiếu chia lại cho ngành còn dư
    while any(q[c] > avail[c] for c in q):
        short = sum(q[c] - avail[c] for c in q if q[c] > avail[c])
        q = {c: min(k, avail[c]) for c, k in q.items()}
        extra = prop(pd.Series({c: k for c, k in q.items() if k < avail[c]}), short)
        q = {c: k + extra.get(c, 0) for c, k in q.items()}
    chosen = pd.concat([pick(pool[pool.category == c], k) for c, k in q.items() if k])
    assert len(chosen) == n and not set(chosen.review_id) & used
    (out / "train_ids.txt").write_text("\n".join(map(str, chosen.review_id)) + "\n")
    pd.crosstab(chosen.category, chosen.rating, margins=True).to_csv(out / "stats_train.csv")
    print(f"train: {n} câu, {(chosen.rating <= 3).mean():.1%} câu 1–3 sao, {chosen.category.nunique()} ngành → {out}/train_ids.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--pilot", type=int, default=100)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=int, help="chỉ chọn thêm N câu train từ phần chưa dùng")
    args = ap.parse_args()

    df = pd.read_csv(args.input).sample(frac=1, random_state=args.seed)
    if args.train:
        return pick_train(df, args.train, Path(args.out))
    sizes = {"pilot": args.pilot, "test": args.test, "val": args.val}
    total = sum(sizes.values())

    pool = df.groupby("product_id").head(MAX_PER_PRODUCT)
    q = quotas(df.category.value_counts(), total)
    chosen = pd.concat([pick(pool[pool.category == c], n) for c, n in q.items()])
    chosen = chosen.assign(low=chosen.rating <= 3).sort_values(["category", "low", "product_id"], kind="stable")

    assert len(chosen) == sum(sizes.values())
    order = sorted(((j + 0.5) / n, name) for name, n in sizes.items() for j in range(n))
    chosen["split"] = [name for _, name in order[: len(chosen)]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in sizes:
        ids = chosen[chosen.split == name].review_id
        (out / f"{name}_ids.txt").write_text("\n".join(map(str, ids)) + "\n")

    stats = pd.crosstab([chosen.split, chosen.category], chosen.rating, margins=True)
    stats.to_csv(out / "stats.csv")
    print(chosen.groupby("split").agg(so_cau=("review_id", "size"), ti_le_1_3_sao=("low", "mean"), so_nganh=("category", "nunique")))
    print(f"Toàn bộ clean.csv: {(df.rating <= 3).mean():.1%} câu 1–3 sao")


if __name__ == "__main__":
    main()
