"""ViSoBERT nối quan hệ khía cạnh – ý kiến (giai đoạn 2, PROJECT_PLAN §7.3).

Mỗi cặp ứng viên được đánh dấu ngay trong câu rồi phân loại nối / không nối bằng vector token đầu câu:
    "<a> Chất vải </a> <o> mỏng quá </o> , shop tư vấn nhiệt tình"   → nối
    "Chất vải mỏng quá , shop <a> tư vấn </a> nhiệt tình" + "<o> mỏng quá </o>" → không nối
Encoder uitnlp/visobert + 4 token đặc biệt <a> </a> <o> </o> + đầu phân loại 2 lớp (sequence classification).

Train trên cặp lấy từ CỤM VÀNG của train, chọn epoch theo Pair F1 trên val (cụm vàng), rồi chỉnh ngưỡng:
    python3 src/models/transformer_pairing.py train                       # GPU: ~10–15 phút
    python3 src/models/transformer_pairing.py train --epochs 5 --lr 2e-5 --batch-size 16 --seed 42
    python3 src/models/transformer_pairing.py train --limit 40 --epochs 1   # chạy thử nhanh trên CPU
    python3 src/models/transformer_pairing.py eval                         # Pair F1 (cụm vàng) + đầu-cuối với CRF

Dùng trong code / predict.py:
    from src.models.transformer_pairing import TransformerPairer
    pairer = TransformerPairer.load()                       # models/visobert_pair
    scored = pairer.score(text, spans)                      # [(khía cạnh, ý kiến, xác suất nối)]

Cần: torch, transformers, sentencepiece (Colab / Kaggle có sẵn).
Kết quả: models/visobert_pair/ (kèm pair_config.json chứa ngưỡng) và reports/models/visobert_pair_val.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import (  # noqa: E402
    DATA, MODELS, REPORTS, TRAIN_FILES, VAL_FILE, candidate_pairs, gold_links, gold_spans, link_key, load_jsonl,
)
from ls_common import Span  # noqa: E402
from src.preprocessing.tokenizer import load_visobert_tokenizer  # noqa: E402

MODEL_NAME = "uitnlp/visobert"
OUT_MODEL = MODELS / "visobert_pair"
REPORT_PATH = REPORTS / "models" / "visobert_pair_val.json"
MARKERS = ["<a>", "</a>", "<o>", "</o>"]


def mark(text: str, a: Span, op: Span) -> str:
    """Chèn <a> </a> quanh khía cạnh và <o> </o> quanh ý kiến (theo vị trí ký tự gốc)."""
    ins = sorted([(a.start, " <a> "), (a.end, " </a> "), (op.start, " <o> "), (op.end, " </o> ")],
                 key=lambda x: (x[0], not x[1].startswith(" </")), reverse=True)
    for pos, m in ins:
        text = text[:pos] + m + text[pos:]
    return " ".join(text.split())


def make_examples(rows: list[dict]) -> list[tuple[str, int]]:
    out = []
    for r in rows:
        gold = gold_links(r)
        for a, op in candidate_pairs(r["content"], gold_spans(r)):
            out.append((mark(r["content"], a, op), int(link_key(a, op) in gold)))
    return out


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TransformerPairer:
    def __init__(self, tok, model, device, threshold: float = 0.5, max_length: int = 256):
        self.tok, self.model, self.device = tok, model, device
        self.threshold, self.max_length = threshold, max_length

    @classmethod
    def load(cls, model_dir: str | Path = OUT_MODEL) -> "TransformerPairer":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model_dir = Path(model_dir)
        tok = load_visobert_tokenizer(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        cfg = json.loads((model_dir / "pair_config.json").read_text()) if (model_dir / "pair_config.json").exists() else {}
        dev = _device()
        return cls(tok, model.to(dev).eval(), dev, cfg.get("threshold", 0.5))

    def proba(self, texts: list[str], batch_size: int = 64) -> list[float]:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tok(texts[i:i + batch_size], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                out += torch.softmax(self.model(**enc).logits, -1)[:, 1].cpu().tolist()
        return out

    def score(self, text: str, spans: list[Span]) -> list[tuple[Span, Span, float]]:
        cands = candidate_pairs(text, spans)
        if not cands:
            return []
        probs = self.proba([mark(text, a, op) for a, op in cands])
        return [(a, op, p) for (a, op), p in zip(cands, probs)]


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from src.models.ml_pairing import pair_f1_gold, tune_threshold

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_rows = load_jsonl([DATA / "aste_train.jsonl"] if args.human_only else args.train)
    val_rows = load_jsonl(args.val)
    if args.limit:
        train_rows, val_rows = train_rows[:args.limit], val_rows[:max(10, args.limit // 2)]
    examples = make_examples(train_rows)
    pos = sum(y for _, y in examples)
    print(f"Train: {len(train_rows)} câu → {len(examples)} cặp ({pos} nối) · Val: {len(val_rows)} câu")

    tok = load_visobert_tokenizer(args.model_name)
    tok.add_special_tokens({"additional_special_tokens": MARKERS})
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    model.resize_token_embeddings(len(tok))
    dev = _device()
    model.to(dev)

    def collate(batch):
        enc = tok([t for t, _ in batch], padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in batch])
        return enc

    loader = DataLoader(examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    pairer = TransformerPairer(tok, model, dev)
    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        model.eval()
        pairer.threshold = 0.5
        f1 = pair_f1_gold(pairer, val_rows)["f1"]
        history.append({"epoch": ep, "loss": round(tot / max(1, len(loader)), 4), "val_pair_f1_gold": f1})
        print(f"  epoch {ep}  loss {tot / max(1, len(loader)):.4f}  val Pair F1 (cụm vàng) {f1:.3f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best = f1
            args.out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(args.out))
            tok.save_pretrained(str(args.out))
    best_pairer = TransformerPairer.load(args.out)
    best_pairer.threshold = tune_threshold(best_pairer, val_rows)
    gold_rep = pair_f1_gold(best_pairer, val_rows)
    (args.out / "pair_config.json").write_text(json.dumps({"threshold": best_pairer.threshold, "base": args.model_name}))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"n_train": len(train_rows), "n_pairs": len(examples), "seed": args.seed,
                                       "lr": args.lr, "epochs": args.epochs, "threshold": best_pairer.threshold,
                                       "pair_gold_spans": gold_rep, "history": history}, ensure_ascii=False, indent=1))
    print(f"Tốt nhất: ngưỡng {best_pairer.threshold}, Pair F1 (cụm vàng) {gold_rep['f1']:.3f} → {args.out}, {REPORT_PATH}")


def evaluate(args) -> None:
    from src.models.ml_pairing import end_to_end, pair_f1_gold
    rows = load_jsonl(args.data)
    pairer = TransformerPairer.load(args.out)
    print(f"Ngưỡng {pairer.threshold} · Pair F1 (cụm vàng): {pair_f1_gold(pairer, rows)}")
    from src.models.crf_tagger import MODEL_PATH, CRFTagger
    if MODEL_PATH.exists():
        print("Đầu-cuối CRF + ViSoBERT-pair:", end_to_end(pairer, rows, CRFTagger.load()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model-name", default=MODEL_NAME)
    t.add_argument("--train", nargs="+", type=Path, default=TRAIN_FILES)
    t.add_argument("--human-only", action="store_true")
    t.add_argument("--val", type=Path, default=VAL_FILE)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--max-length", type=int, default=256)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--limit", type=int, default=0, help="chỉ dùng N câu train (chạy thử)")
    t.add_argument("--out", type=Path, default=OUT_MODEL)
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, default=VAL_FILE)
    e.add_argument("--out", type=Path, default=OUT_MODEL)
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
