"""ViSoBERT tagger (bước 1 của pipeline ASTE): câu → cụm ASPECT / OP_POS / OP_NEU / OP_NEG.

Encoder (uitnlp/visobert) + 1 lớp Linear 9 nhãn BIO trên từng sub-token (token classification).
Phần căn nhãn đã có sẵn trong src/preprocessing/tokenizer.py (align_visobert, visobert_to_tags, bio_to_spans).

Train trên aste_train.jsonl + aste_train_llm.jsonl (1.298 câu; --human-only: 598 câu), đo trên aste_val.jsonl (KHÔNG đụng aste_test.jsonl, đã đóng băng):
    python3 src/models/transformer_tagger.py train
    python3 src/models/transformer_tagger.py train --epochs 12 --lr 3e-5 --batch-size 16 --seed 42
    python3 src/models/transformer_tagger.py eval  --model-dir models/visobert_tagger      # đo lại trên val

Dùng trong code (cho pipeline, active learning):
    from src.models.transformer_tagger import load_tagger, predict_spans
    tok, model, device = load_tagger("models/visobert_tagger")
    spans = predict_spans(["Áo mặc mát, giao hàng nhanh"], tok, model, device)[0]   # list[Span]

Kết quả: models/visobert_tagger/ (trọng số tốt nhất theo Span F1 trên val) và reports/models/visobert_tagger_val.json.
Chỉ chấm bước tìm cụm (Span F1: đúng vị trí + đúng loại). Bộ ba (nối cặp) chấm ở bước 2.
Cần: torch, transformers (Kaggle / Colab đã có sẵn; train ~10 phút GPU).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labeling"))
from ls_common import Span
from src.preprocessing.tokenizer import (
    ID2LABEL, IGNORE, LABEL2ID, LABELS, align_visobert, bio_to_spans, load_visobert_tokenizer, visobert_to_tags,
)

MODEL_NAME = "uitnlp/visobert"
DATA = ROOT / "data" / "labeled"
OUT_MODEL = ROOT / "models" / "visobert_tagger"
OUT_REPORT = ROOT / "reports" / "models" / "visobert_tagger_val.json"
TYPES = ["ASPECT", "OP_POS", "OP_NEU", "OP_NEG"]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_spans(rec: dict) -> list[Span]:
    return [Span(s["start"], s["end"], s["label"], s.get("text", rec["content"][s["start"]:s["end"]]))
            for s in rec["spans"]]


def encode(records: list[dict], tok, max_length: int = 256) -> list[dict]:
    return [align_visobert(r["content"], gold_spans(r), tok, max_length) for r in records]


def collate(batch: list[dict], pad_id: int):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), IGNORE, dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        mask[i, :k] = 1
        lab[i, :k] = torch.tensor(b["labels"])
    return ids, mask, lab


def span_key(s: Span) -> tuple[int, int, str]:
    return (s.start, s.end, s.label)


def span_f1(pred: list[list[Span]], gold: list[list[Span]]) -> dict:
    def prf(tp, n_p, n_g):
        p = tp / n_p if n_p else 0.0
        r = tp / n_g if n_g else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "n_gold": n_g, "n_pred": n_p}

    tp = n_p = n_g = 0
    per = {t: [0, 0, 0] for t in TYPES}
    for ps, gs in zip(pred, gold):
        P, G = {span_key(s) for s in ps}, {span_key(s) for s in gs}
        tp, n_p, n_g = tp + len(P & G), n_p + len(P), n_g + len(G)
        for t in TYPES:
            Pt, Gt = {k for k in P if k[2] == t}, {k for k in G if k[2] == t}
            per[t][0] += len(Pt & Gt)
            per[t][1] += len(Pt)
            per[t][2] += len(Gt)
    return {"overall": prf(tp, n_p, n_g), "by_type": {t: prf(*v) for t, v in per.items()}}


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tagger(model_dir: str | Path = OUT_MODEL):
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = load_visobert_tokenizer(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))
    dev = _device()
    return tok, model.to(dev).eval(), dev


def predict_spans(texts: list[str], tok, model, device, batch_size: int = 32,
                  max_length: int = 256) -> list[list[Span]]:
    """Câu → danh sách cụm (vị trí ký tự gốc)."""
    import torch
    encs = [align_visobert(t, None, tok, max_length) for t in texts]
    out: list[list[Span]] = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(encs), batch_size):
            chunk = encs[i:i + batch_size]
            ids, mask, _ = collate(chunk, tok.pad_token_id)
            pred = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).cpu()
            for j, e in enumerate(chunk):
                text = texts[i + j]
                tags = visobert_to_tags(e["word_ids"], pred[j, :len(e["input_ids"])].tolist(), text)
                out.append(bio_to_spans(text, tags))
    return out


def evaluate(records: list[dict], tok, model, device) -> tuple[dict, list[list[Span]]]:
    preds = predict_spans([r["content"] for r in records], tok, model, device)
    return span_f1(preds, [gold_spans(r) for r in records]), preds


def train(args) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = _device()
    print(f"thiết bị: {dev} | mô hình: {args.model_name}")

    tok = load_visobert_tokenizer(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(dev)

    train_files = [DATA / "aste_train.jsonl"] if args.human_only else [DATA / "aste_train.jsonl", DATA / "aste_train_llm.jsonl"]
    train_recs = [r for f in train_files for r in load_jsonl(f)]
    val_recs = load_jsonl(DATA / "aste_val.jsonl")
    print(f"train {len(train_recs)} câu | val {len(val_recs)} câu")
    train_enc = encode(train_recs, tok)
    loader = DataLoader(train_enc, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, tok.pad_token_id))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    best, best_report, history = -1.0, None, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum = time.time(), 0.0
        for ids, mask, lab in loader:
            loss = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=lab.to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            loss_sum += loss.item()
        rep, _ = evaluate(val_recs, tok, model, dev)
        f1 = rep["overall"]["f1"]
        history.append({"epoch": ep, "loss": round(loss_sum / len(loader), 4), "val_span_f1": f1})
        print(f"epoch {ep:>2}/{args.epochs} | loss {loss_sum / len(loader):.4f} | val Span F1 {f1:.4f} "
              f"| {time.time() - t0:.0f}s")
        if f1 > best:
            best, best_report = f1, rep
            OUT_MODEL.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT_MODEL)
            tok.save_pretrained(OUT_MODEL)

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": args.model_name, "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
              "epochs": args.epochs, "n_train": len(train_recs), "n_val": len(val_recs),
              "best_val": best_report, "history": history}
    OUT_REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print_report(best_report)
    print(f"\nĐã lưu mô hình tốt nhất: {OUT_MODEL}\nBáo cáo: {OUT_REPORT}")


def print_report(rep: dict) -> None:
    o = rep["overall"]
    print(f"\nVal Span F1 {o['f1']:.4f} (P {o['precision']:.4f}, R {o['recall']:.4f}; "
          f"gold {o['n_gold']}, đoán {o['n_pred']})")
    for t, v in rep["by_type"].items():
        print(f"  {t:<7} F1 {v['f1']:.4f} (P {v['precision']:.4f}, R {v['recall']:.4f}; gold {v['n_gold']})")


def run_eval(args) -> None:
    tok, model, dev = load_tagger(args.model_dir)
    rep, _ = evaluate(load_jsonl(DATA / "aste_val.jsonl"), tok, model, dev)
    print_report(rep)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train trên aste_train.jsonl, chọn epoch tốt nhất theo val")
    t.add_argument("--model-name", default=MODEL_NAME)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--human-only", action="store_true", help="chỉ dùng 598 câu người gán (mặc định: + 700 câu LLM = 1.298)")
    e = sub.add_parser("eval", help="đo lại trên aste_val.jsonl bằng mô hình đã lưu")
    e.add_argument("--model-dir", default=str(OUT_MODEL))
    args = ap.parse_args()
    train(args) if args.cmd == "train" else run_eval(args)


if __name__ == "__main__":
    main()
