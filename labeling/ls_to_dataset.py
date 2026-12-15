from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labeling"))
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))

from ls_common import Span, Triplet, bio_tags, parse_result, read_json, words  # noqa: E402
from tokenizer import bio_to_spans  # noqa: E402

FILE_RE = re.compile(r"^(?P<phase>.+)_(?P<person>[A-Za-z0-9]+)_chinh\.json$")
SPLITS = ("train", "val", "test")
# Tập đã đóng băng: nhãn phải khớp đúng file đáp án (xem data/labeled/DONG_BANG_*.md)
FROZEN = {
    "test": (ROOT / "data" / "labeled" / "test_w3_gold.jsonl", "exports/w3_final"),
    "val": (ROOT / "data" / "labeled" / "val_w4_gold.jsonl", "exports/w4"),
}


def span_dict(s: Span | None) -> dict | None:
    return None if s is None else {"start": s.start, "end": s.end, "label": s.label, "text": s.text}


def triplet_dict(t: Triplet) -> dict:
    return {"aspect": span_dict(t.aspect), "opinion": span_dict(t.opinion), "polarity": t.polarity}


def triplet_key(t: dict) -> tuple:
    a = t["aspect"]
    return ((a["start"], a["end"]) if a else None, (t["opinion"]["start"], t["opinion"]["end"]), t["polarity"])


def load_split_ids(folder: Path) -> dict[str, str]:
    owner = {}
    for name in SPLITS:
        path = folder / f"{name}_ids.txt"
        if not path.exists():
            continue
        for rid in path.read_text().split():
            if rid in owner:
                sys.exit(f"review_id {rid} nằm trong cả {owner[rid]}_ids.txt và {name}_ids.txt")
            owner[rid] = name
    return owner


def load_main_labels(folders: list[Path]) -> tuple[list[dict], Counter]:
    rows, seen, skipped = [], {}, Counter()
    for folder in folders:
        files = sorted(folder.glob("*_chinh.json"))
        if not files:
            sys.exit(f"Không có file *_chinh.json trong {folder}")
        for path in files:
            m = FILE_RE.match(path.name)
            if not m:
                print(f"! Bỏ qua {path.name}: tên không đúng quy ước <đợt>_<người>_chinh.json")
                continue
            items = read_json(path)
            if items and "annotations" not in items[0]:
                sys.exit(f"{path.name} không phải export JSON đầy đủ (có thể là JSON-MIN). Export lại bằng JSON.")
            for it in items:
                data = it["data"]
                rid = str(data["review_id"])
                anns = [a for a in it.get("annotations", []) if not a.get("was_cancelled")]
                if not anns:
                    skipped["chưa gán"] += 1
                    continue
                if rid in seen:
                    sys.exit(f"review_id {rid} có trong cả {seen[rid]} và {path.name}")
                seen[rid] = path.name
                ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
                text = data["content"]
                spans, triplets, is_spam, warns = parse_result(ann.get("result", []), text)
                for w in warns:
                    print(f"  ! {path.name} {rid}: {w}")
                if is_spam:
                    skipped["spam"] += 1
                    continue
                rows.append({
                    "review_id": rid, "content": text, "batch": m["phase"], "labeled_by": m["person"],
                    "category": data.get("category"), "rating": data.get("rating"),
                    "spans": [span_dict(s) for s in spans], "triplets": [triplet_dict(t) for t in triplets],
                    "_spans": spans,
                })
    return rows, skipped


def check_frozen(split: str, rows: list[dict]) -> None:
    gold_path, folder = FROZEN[split]
    if not gold_path.exists() or not rows:
        return
    gold = {}
    for line in gold_path.open(encoding="utf-8"):
        r = json.loads(line)
        if not r["is_spam"]:
            gold[str(r["review_id"])] = {triplet_key(t) for t in r["triplets"]}
    got = {r["review_id"]: {triplet_key(t) for t in r["triplets"]} for r in rows}
    bad = sorted(rid for rid in gold.keys() | got.keys() if gold.get(rid) != got.get(rid))
    if bad:
        sys.exit(f"Tập {split} đã đóng băng nhưng {len(bad)} câu khác {gold_path.name} (vd {bad[:5]}). "
                 f"Dùng đúng thư mục {folder} (bản đã rà soát), không sửa nhãn {split}.")


def write_bio(path: Path, rows: list[dict]) -> int:
    mismatch = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            text = r["content"]
            tags = bio_tags(text, r["_spans"])
            back = {(s.start, s.end, s.label) for s in bio_to_spans(text, tags)}
            if back != {(s.start, s.end, s.label) for s in r["_spans"]}:
                mismatch += 1
            f.write(f"# review_id = {r['review_id']}\n")
            for (a, b), tag in zip(words(text), tags):
                f.write(f"{text[a:b]}\t{tag}\n")
            f.write("\n")
    return mismatch


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Label Studio (*_chinh.json) → data/labeled/aste_*.jsonl + bio_*.txt")
    ap.add_argument("--exports", nargs="+", required=True, type=Path, help="các thư mục export (mỗi thư mục 1 đợt)")
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "splits")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "labeled")
    args = ap.parse_args()

    split_of = load_split_ids(args.splits)
    rows, skipped = load_main_labels(args.exports)
    for r in rows:
        r["split"] = split_of.get(r["review_id"], "train")

    by_split = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    for split in FROZEN:
        check_frozen(split, by_split[split])

    args.out.mkdir(parents=True, exist_ok=True)
    keys = ["review_id", "content", "split", "batch", "labeled_by", "category", "rating", "spans", "triplets"]
    print(f"Bỏ qua: {dict(skipped) or 'không có'}")
    for split, part in by_split.items():
        if not part:
            continue
        with (args.out / f"aste_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({k: r[k] for k in keys}, ensure_ascii=False) + "\n")
        mismatch = write_bio(args.out / f"bio_{split}.txt", part)
        pol = Counter(t["polarity"] for r in part for t in r["triplets"])
        implicit = sum(t["aspect"] is None for r in part for t in r["triplets"])
        print(f"{split:5s}: {len(part):4d} câu, {sum(pol.values()):4d} bộ ba "
              f"(POS {pol['POS']}, NEG {pol['NEG']}, NEU {pol['NEU']}; khía cạnh ẩn {implicit}), "
              f"đợt {sorted({r['batch'] for r in part})}"
              + (f"  ! {mismatch} câu BIO không đổi ngược về đúng cụm từ (cụm chồng nhau?)" if mismatch else ""))
    missing = [s for s in ("test", "val") if split_of and not by_split[s]]
    if missing:
        print(f"Chưa có nhãn cho: {', '.join(missing)}")
    print(f"→ {args.out}/aste_*.jsonl, bio_*.txt")


if __name__ == "__main__":
    main()
