"""BiLSTM-CRF tìm cụm từ (giai đoạn 1, PROJECT_PLAN §7.3): mô hình học sâu không dùng Transformer.

Mỗi từ của words() được biểu diễn bằng ghép của:
  - embedding từ đã chuẩn hoá (tokenizer.normalize_word: chữ thường, teencode, emoji), khởi tạo ngẫu nhiên;
  - char-CNN trên chữ cái của từ gốc (bắt lỗi gõ, từ kéo dài, không dấu);
  - embedding nhãn gợi ý của lexicon (preannotate) — đưa tri thức từ điển vào giống CRF.
→ BiLSTM 2 chiều → lớp tuyến tính 9 nhãn → CRF (Viterbi khi dự đoán).

    python3 src/models/bilstm_crf.py train                    # train + aste_train_llm, chọn epoch theo Span F1 val
    python3 src/models/bilstm_crf.py train --epochs 40 --seed 1
    python3 src/models/bilstm_crf.py eval --data data/labeled/aste_val.jsonl

Dùng trong code:
    from src.models.bilstm_crf import BiLSTMCRFTagger
    tagger = BiLSTMCRFTagger.load()            # models/bilstm_crf.pt
    spans = tagger.predict("Áo mặc mát, giao hàng nhanh")

Chạy được trên CPU (vài phút). Kết quả: models/bilstm_crf.pt và reports/models/bilstm_crf_val.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.common import (  # noqa: E402
    DATA, MODELS, REPORTS, TRAIN_FILES, VAL_FILE, gold_spans, load_jsonl, span_prf,
)
from src.preprocessing.tokenizer import LABELS, bio_to_spans, normalize_word  # noqa: E402
from ls_common import bio_tags, words  # noqa: E402
from preannotate import annotate  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402

MODEL_PATH = MODELS / "bilstm_crf.pt"
REPORT_PATH = REPORTS / "models" / "bilstm_crf_val.json"
L2I = {l: i for i, l in enumerate(LABELS)}
PAD, UNK = "<pad>", "<unk>"


# ---------- tiền xử lý ----------

def featurize(text: str) -> dict:
    toks = words(text)
    raw = [text[a:b] for a, b in toks]
    norm = [normalize_word(w, raw[i - 1] if i else None) for i, w in enumerate(raw)]
    lex = bio_tags(text, annotate(text)[0])
    return {"raw": raw, "norm": norm, "lex": lex}


class Vocab:
    def __init__(self, items, min_freq: int = 1, specials=(PAD, UNK)):
        cnt = Counter(items)
        self.itos = list(specials) + sorted(w for w, c in cnt.items() if c >= min_freq and w not in specials)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __call__(self, w):
        return self.stoi.get(w, 1)

    def __len__(self):
        return len(self.itos)


# ---------- CRF ----------

class CRF(nn.Module):
    """CRF tuyến tính: điểm chuyển nhãn + log-likelihood (forward) + Viterbi. Batch-first, có mask."""

    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.trans = nn.Parameter(torch.zeros(n, n))  # trans[i, j] = điểm đi từ nhãn i sang j
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        with torch.no_grad():  # cấm I-X ngay sau O / nhãn khác loại và ở đầu câu
            for j, lj in enumerate(LABELS):
                if lj.startswith("I-"):
                    self.start[j] = -1e4
                    for i, li in enumerate(LABELS):
                        if li[2:] != lj[2:]:
                            self.trans[i, j] = -1e4

    def nll(self, em: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = em.shape
        maskf = mask.float()
        # điểm của chuỗi nhãn đúng
        score = self.start[tags[:, 0]] + em[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, T):
            s = self.trans[tags[:, t - 1], tags[:, t]] + em[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + s * maskf[:, t]
        last = tags.gather(1, (mask.sum(1) - 1).unsqueeze(1)).squeeze(1)
        score = score + self.end[last]
        # log tổng mọi chuỗi (forward)
        alpha = self.start + em[:, 0]
        for t in range(1, T):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0) + em[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(mask[:, t:t + 1], nxt, alpha)
        logz = torch.logsumexp(alpha + self.end, dim=1)
        return (logz - score).mean()

    def decode(self, em: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        B, T, _ = em.shape
        score = self.start + em[:, 0]
        back = []
        for t in range(1, T):
            s = score.unsqueeze(2) + self.trans.unsqueeze(0)
            best, idx = s.max(1)
            nxt = best + em[:, t]
            score = torch.where(mask[:, t:t + 1], nxt, score)
            back.append(idx)
        score = score + self.end
        out = []
        lens = mask.sum(1).tolist()
        for b in range(B):
            y = [int(score[b].argmax())]
            for t in range(lens[b] - 1, 0, -1):
                y.append(int(back[t - 1][b, y[-1]]))
            out.append(y[::-1])
        return out


class BiLSTMCRF(nn.Module):
    def __init__(self, n_words, n_chars, n_lex, word_dim=100, char_dim=30, char_filters=50,
                 lex_dim=16, hidden=128, dropout=0.5):
        super().__init__()
        self.wemb = nn.Embedding(n_words, word_dim, padding_idx=0)
        self.cemb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)
        self.lemb = nn.Embedding(n_lex, lex_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(word_dim + char_filters + lex_dim, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, len(LABELS))
        self.crf = CRF(len(LABELS))

    def emissions(self, w, c, l):
        B, T, C = c.shape
        ch = self.cemb(c.view(B * T, C)).transpose(1, 2)
        ch = torch.relu(self.conv(ch)).max(2).values.view(B, T, -1)
        x = self.drop(torch.cat([self.wemb(w), ch, self.lemb(l)], -1))
        h, _ = self.lstm(x)
        return self.out(self.drop(h))


# ---------- đóng gói ----------

class BiLSTMCRFTagger:
    def __init__(self, model: BiLSTMCRF, vocabs: dict, config: dict):
        self.model, self.vocabs, self.config = model.eval(), vocabs, config

    def tensors(self, feats: list[dict], tags: list[list[str]] | None = None):
        wv, cv, lv = self.vocabs["word"], self.vocabs["char"], self.vocabs["lex"]
        T = max(1, max(len(f["norm"]) for f in feats))
        C = max(1, min(20, max((len(w) for f in feats for w in f["raw"]), default=1)))
        B = len(feats)
        w = torch.zeros(B, T, dtype=torch.long)
        c = torch.zeros(B, T, C, dtype=torch.long)
        l = torch.zeros(B, T, dtype=torch.long)
        y = torch.zeros(B, T, dtype=torch.long)
        m = torch.zeros(B, T, dtype=torch.bool)
        for b, f in enumerate(feats):
            n = len(f["norm"])
            if n == 0:
                m[b, 0] = True  # câu rỗng: 1 vị trí giả để CRF không lỗi
                continue
            m[b, :n] = True
            w[b, :n] = torch.tensor([wv(x) for x in f["norm"]])
            l[b, :n] = torch.tensor([lv(x) for x in f["lex"]])
            for t, word in enumerate(f["raw"]):
                ids = [cv(ch) for ch in word.lower()[:C]]
                c[b, t, :len(ids)] = torch.tensor(ids)
            if tags is not None:
                y[b, :n] = torch.tensor([L2I[x] for x in tags[b]])
        return w, c, l, y, m

    def predict_many(self, texts: list[str], batch_size: int = 64) -> list:
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i + batch_size]
                feats = [featurize(t) for t in chunk]
                w, c, l, _, m = self.tensors(feats)
                paths = self.model.crf.decode(self.model.emissions(w, c, l), m)
                for t, f, p in zip(chunk, feats, paths):
                    out.append(bio_to_spans(t, [LABELS[k] for k in p[:len(f["norm"])]]))
        return out

    def predict(self, text: str):
        return self.predict_many([text])[0]

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "config": self.config,
                    "vocabs": {k: v.itos for k, v in self.vocabs.items()}}, path)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "BiLSTMCRFTagger":
        d = torch.load(path, map_location="cpu", weights_only=False)
        vocabs = {}
        for k, itos in d["vocabs"].items():
            v = Vocab([])
            v.itos, v.stoi = itos, {w: i for i, w in enumerate(itos)}
            vocabs[k] = v
        model = BiLSTMCRF(len(vocabs["word"]), len(vocabs["char"]), len(vocabs["lex"]), **d["config"])
        model.load_state_dict(d["state"])
        return cls(model, vocabs, d["config"])


def train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train_rows = load_jsonl([DATA / "aste_train.jsonl"] if args.human_only else args.train)
    val_rows = load_jsonl(args.val)
    feats = [featurize(r["content"]) for r in train_rows]
    tags = [bio_tags(r["content"], gold_spans(r)) for r in train_rows]
    vocabs = {"word": Vocab([w for f in feats for w in f["norm"]], min_freq=1),
              "char": Vocab([ch for f in feats for w in f["raw"] for ch in w.lower()]),
              "lex": Vocab(LABELS)}
    config = {"word_dim": args.word_dim, "hidden": args.hidden, "dropout": args.dropout}
    model = BiLSTMCRF(len(vocabs["word"]), len(vocabs["char"]), len(vocabs["lex"]), **config)
    tagger = BiLSTMCRFTagger(model, vocabs, config)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    gold_val = [gold_spans(r) for r in val_rows]
    best, best_rep, bad, history = -1.0, None, 0, []
    idx = list(range(len(train_rows)))
    print(f"Train: {len(train_rows)} câu · Val: {len(val_rows)} câu · từ vựng {len(vocabs['word'])} từ")
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(idx)
        t0, tot = time.time(), 0.0
        for i in range(0, len(idx), args.batch_size):
            b = idx[i:i + args.batch_size]
            w, c, l, y, m = tagger.tensors([feats[k] for k in b], [tags[k] for k in b])
            # thay ngẫu nhiên 5% từ bằng <unk> để mô hình quen với từ chưa gặp
            w = w.masked_fill((torch.rand(w.shape) < 0.05) & m, 1)
            loss = model.crf.nll(model.emissions(w, c, l), y, m)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        rep = span_prf(tagger.predict_many([r["content"] for r in val_rows]), gold_val)
        f1 = rep["overall"]["f1"]
        history.append({"epoch": ep, "loss": round(tot / len(idx), 4), "val_span_f1": f1})
        print(f"  epoch {ep:2d}  loss {tot / len(idx):7.3f}  val Span F1 {f1:.3f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, best_rep, bad = f1, rep, 0
            tagger.save(args.model)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  dừng sớm (không cải thiện {args.patience} epoch)")
                break
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"n_train": len(train_rows), "seed": args.seed, "config": config,
                                       "best_val": best_rep, "history": history}, ensure_ascii=False, indent=1))
    print(f"Tốt nhất Span F1 {best:.3f} → {args.model}, {REPORT_PATH}")
    for k, v in best_rep.items():
        print(f"  {k:8} P {v['p']:.3f}  R {v['r']:.3f}  F1 {v['f1']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", type=Path, default=TRAIN_FILES)
    t.add_argument("--human-only", action="store_true")
    t.add_argument("--val", type=Path, default=VAL_FILE)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--patience", type=int, default=6)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--word-dim", type=int, default=100)
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--dropout", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--model", type=Path, default=MODEL_PATH)
    e = sub.add_parser("eval")
    e.add_argument("--data", type=Path, default=VAL_FILE)
    e.add_argument("--model", type=Path, default=MODEL_PATH)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        rows = load_jsonl(a.data)
        rep = span_prf(BiLSTMCRFTagger.load(a.model).predict_many([r["content"] for r in rows]),
                       [gold_spans(r) for r in rows])
        for k, v in rep.items():
            print(f"  {k:8} P {v['p']:.3f}  R {v['r']:.3f}  F1 {v['f1']:.3f}  (n={v['n']})")


if __name__ == "__main__":
    main()
