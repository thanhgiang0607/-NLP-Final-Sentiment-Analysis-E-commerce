"""Tiền xử lý lớp 2 (PROJECT_PLAN.md §6): cụm từ ↔ BIO ↔ sub-token, giữ vị trí ký tự gốc.

Tách từ bằng words() của labeling/ls_common.py, giống agreement.py, nên BIO hai bên giống nhau.

Dùng trong code:
    from src.preprocessing.tokenizer import (spans_to_bio, bio_to_spans, align_visobert,
                                             align_phobert, normalize_sentence)
    tags = spans_to_bio(text, spans)                 # cụm từ → 1 nhãn BIO mỗi từ
    spans = bio_to_spans(text, tags)                 # ngược lại
    enc = align_visobert(text, spans, tok)           # input_ids, labels (-100 cho sub-token phụ), word_ids
    enc = align_phobert(text, spans, tok)            # tách từ bằng pyvi; spans=None khi chỉ dự đoán
    feats = normalize_sentence(text)                 # đặc trưng cho CRF / BiLSTM (teencode, emoji...)

Chạy test (cụm từ → BIO → cụm từ phải ra đúng như cũ):
    python3 src/preprocessing/tokenizer.py --test data/processed/preannotated_20.json
    python3 src/preprocessing/tokenizer.py --test exports/w2/w2_*_pilot.json                     # 4 file export pilot
    python3 src/preprocessing/tokenizer.py --test exports/w2/w2_*_pilot.json --model visobert    # cần transformers
    python3 src/preprocessing/tokenizer.py --test exports/w2/w2_*_pilot.json --model phobert     # cần transformers + pyvi

exports/w2/ = thư mục chứa 4 file export tải từ Drive exports/w2/ (đổi đường dẫn theo máy mình).
--test nhận file task có gợi ý (predictions) hoặc file export Label Studio (annotations).
In số câu khớp 100% và liệt kê từng câu lệch (cụm thiếu / thừa).
BIO và ViSoBERT phải khớp 100%. PhoBERT thường thấp hơn: cụm cắt ngang từ ghép của pyvi
(vd chỉ bôi "giá" trong "đánh_giá") bị lệch ranh giới. Đó là mức trần của PhoBERT, ghi số này vào báo cáo.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "labeling"))
from ls_common import ASPECT, Span, bio_tags, parse_result, read_json, words  # noqa: E402

# 9 nhãn BIO, đúng thứ tự trong notebook 00
LABELS = ["O", "B-ASP", "I-ASP", "B-POS", "I-POS", "B-NEU", "I-NEU", "B-NEG", "I-NEG"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
IGNORE = -100  # PyTorch bỏ qua nhãn này khi tính loss
STOP_PUNCT = set(",.;:!?…()[]\"'")  # dấu câu ngắt, không nối vào cụm khi dính chung sub-token

TAG_TO_LABEL = {"ASP": ASPECT, "POS": "OP_POS", "NEU": "OP_NEU", "NEG": "OP_NEG"}


# ---------- 1. Cụm từ ↔ BIO ----------

def spans_to_bio(text: str, spans: list[Span]) -> list[str]:
    """Cụm từ → 1 nhãn BIO cho mỗi từ của words(text). Dùng lại bio_tags() để khớp agreement.py."""
    return bio_tags(text, spans)


def bio_to_spans(text: str, tags: list[str]) -> list[Span]:
    """Nhãn BIO theo từ → cụm từ (vị trí ký tự gốc).
    I-X đứng sau O hoặc sau nhãn khác loại thì coi như B-X (mô hình hay dự đoán kiểu này)."""
    toks = words(text)
    spans, cur = [], None  # cur = [start, end, loại]
    for (a, b), tag in zip(toks, tags):
        typ = tag[2:] if tag != "O" else None
        if typ and tag.startswith("I-") and cur and cur[2] == typ:
            cur[1] = b  # nối tiếp cụm đang mở
            continue
        if cur:
            spans.append(cur)
        cur = [a, b, typ] if typ else None
    if cur:
        spans.append(cur)
    return [Span(a, b, TAG_TO_LABEL[t], text[a:b]) for a, b, t in spans]


# ---------- 2. ViSoBERT (fast tokenizer, có offset) ----------

# ---------- 2a. Sửa tokenizer ViSoBERT trên transformers >= 5 ----------

def fix_visobert_tokenizer(tok):
    """ViSoBERT dùng sentencepiece kiểu BPE, nhưng transformers >= 5 dựng lại nó như Unigram nên cắt vụn
    âm tiết: "tốt" → ▁t + ốt, "hàng" → ▁h + àng (dù ▁tốt, ▁hàng có sẵn trong từ điển). Hàm này thay
    model của tokenizer bằng BPE đúng: thứ tự gộp (merge) lấy theo id trong từ điển (id tăng dần đúng thứ tự
    của sentencepiece). Đã kiểm tra: khớp sentencepiece gốc 1.689/1.694 câu train + val.
    Không làm gì nếu tokenizer đã đúng (transformers 4.x hoặc đã sửa), nên gọi bao nhiêu lần cũng được.
    """
    if tok.tokenize("tốt hàng") == ["▁tốt", "▁hàng"]:
        return tok
    from tokenizers import models
    vocab = tok.get_vocab()
    skip = set(tok.get_added_vocab()) | set(tok.all_special_tokens)
    merges = []
    for w, r in vocab.items():
        if w in skip:
            continue
        for i in range(1, len(w)):
            a, b = w[:i], w[i:]
            if a in vocab and b in vocab and a not in skip and b not in skip:
                merges.append((r, vocab[a], vocab[b], a, b))
    merges = [(a, b) for *_, a, b in sorted(merges)]
    tok.backend_tokenizer.model = models.BPE(vocab=vocab, merges=merges, unk_token=tok.unk_token, fuse_unk=True)
    assert tok.tokenize("tốt hàng") == ["▁tốt", "▁hàng"], "sửa tokenizer ViSoBERT không thành công"
    return tok


def load_visobert_tokenizer(name_or_dir):
    """Dùng hàm này thay cho AutoTokenizer với ViSoBERT.
    - Tên trên Hugging Face ("uitnlp/visobert"): AutoTokenizer rồi sửa.
    - Thư mục mô hình đã lưu: đọc thẳng tokenizer.json (AutoTokenizer của transformers 5 không mở lại được
      tokenizer BPE đã sửa), rồi sửa nếu là mô hình cũ lưu tokenizer lỗi.
    """
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if (Path(name_or_dir) / "tokenizer.json").exists():
        tok = PreTrainedTokenizerFast.from_pretrained(str(name_or_dir))
    else:
        tok = AutoTokenizer.from_pretrained(str(name_or_dir))
    return fix_visobert_tokenizer(tok)


def align_visobert(text: str, spans: list[Span] | None, tok, max_length: int = 256) -> dict:
    """Mã hoá câu cho ViSoBERT. Nhãn của từ gán cho sub-token ĐẦU của từ đó,
    các sub-token còn lại và <s>, </s> = -100. spans=None khi chỉ dự đoán (không có nhãn).

    Trả về input_ids, attention_mask, labels và word_ids (sub-token thuộc từ thứ mấy, None = token đặc biệt).
    """
    toks = words(text)
    tags = spans_to_bio(text, spans) if spans is not None else ["O"] * len(toks)
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_length)

    word_ids, labels, prev = [], [], None
    for s, e in enc["offset_mapping"]:
        w = None
        if e > s:  # token đặc biệt có offset (0, 0)
            w = next((i for i, (a, b) in enumerate(toks) if a < e and b > s), None)
        word_ids.append(w)
        if w is None or w == prev:
            labels.append(IGNORE)
        else:
            labels.append(LABEL2ID[tags[w]])
        if w is not None:
            prev = w
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
        "word_ids": word_ids,
    }


def visobert_to_tags(word_ids: list, pred_ids: list[int], text: str) -> list[str]:
    """Dự đoán theo sub-token → nhãn theo từ (lấy sub-token đầu). Từ bị cắt (sau max_length) = O.

    Một sub-token có thể chứa nhiều từ: `***` (3 từ `*`), `/7` (`/` + `7`), `5*`. Khi đó word_ids chỉ
    ghi từ đầu; các từ còn lại nằm chung token với từ đứng trước nên lấy nhãn nối tiếp (I-) của từ đó,
    trừ dấu câu ngắt (`,` `.` ...) vì người gán không bôi dấu câu cuối cụm (vd token `1,`).
    Câu đã lọc 10–80 từ nên không bị cắt ở max_length=256; nếu có bị cắt thì đuôi cũng chỉ là I- nối tiếp.
    """
    spans_w = words(text)
    # dấu câu ngắt = dấu câu đứng cuối chữ (sau nó là khoảng trắng/hết câu); "." trong "39.990k" không tính
    stop = [text[a:b] in STOP_PUNCT and (b == len(text) or text[b].isspace()) for a, b in spans_w]
    tags, seen = ["O"] * len(spans_w), set()
    for w, p in zip(word_ids, pred_ids):
        if w is not None and w not in seen:
            tags[w] = ID2LABEL[int(p)]
            seen.add(w)
    for w in range(1, len(spans_w)):
        if w not in seen and tags[w - 1] != "O" and not stop[w]:
            tags[w] = "I-" + tags[w - 1][2:]
    return tags


# ---------- 3. PhoBERT (cần tách từ bằng pyvi, tokenizer không có offset) ----------

def _pyvi_char_spans(text: str) -> list[tuple[int, int]]:
    """Vị trí ký tự gốc của từng từ do pyvi tách. pyvi thêm khoảng trắng trước dấu câu
    và nối âm tiết bằng '_', nên phải dò lại trên câu gốc."""
    from pyvi import ViTokenizer

    out, p, n = [], 0, len(text)
    for t in ViTokenizer.tokenize(text).split():
        while p < n and text[p].isspace():
            p += 1
        start = p
        for c in t:
            if p < n and text[p] == c:
                p += 1
            elif c == "_" and p < n and text[p].isspace():
                while p < n and text[p].isspace():
                    p += 1
            else:
                raise ValueError(f"pyvi đổi ký tự ở vị trí {p}: {t!r}")
        out.append((start, p))
    return out


def phobert_groups(text: str) -> list[list[int]]:
    """Gom các từ của words(text) thành từ ghép theo pyvi, vd [chất], [vải], [tư, vấn].
    Chỉ dựa vào văn bản (không dùng nhãn), để lúc train, lúc dự đoán và lúc chấm test tách giống nhau."""
    toks = words(text)
    try:
        segs = _pyvi_char_spans(text)
    except ValueError:
        return [[i] for i in range(len(toks))]  # pyvi lỗi → mỗi từ 1 nhóm

    groups, last_seg = [], None
    for i, (a, _) in enumerate(toks):
        seg = next((k for k, (s, e) in enumerate(segs) if s <= a < e), None)
        if seg is None or seg != last_seg or not groups:
            groups.append([i])
        else:
            groups[-1].append(i)
        last_seg = seg
    return groups


def _group_text(text: str, toks, group: list[int]) -> str:
    """Ghép các từ trong nhóm: có khoảng trắng ở giữa thì nối bằng '_', liền nhau (2.5) thì giữ nguyên."""
    s = text[toks[group[0]][0]:toks[group[0]][1]]
    for prev, cur in zip(group, group[1:]):
        gap = text[toks[prev][1]:toks[cur][0]]
        s += ("_" if gap else "") + text[toks[cur][0]:toks[cur][1]]
    return s



def align_phobert(text: str, spans: list[Span] | None, tok, max_length: int = 256) -> dict:
    """Mã hoá câu cho PhoBERT. Nhãn của từ ghép = nhãn của âm tiết đầu, gán cho sub-token đầu.
    Cụm từ cắt ngang từ ghép sẽ bị lệch ranh giới: đó là mức trần của PhoBERT do tách từ.
    Trả về input_ids, attention_mask, labels, groups (dùng khi dự đoán) và seg_text (câu đã tách từ)."""
    toks = words(text)
    tags = spans_to_bio(text, spans) if spans is not None else None
    groups = phobert_groups(text)

    ids, labels = [tok.cls_token_id], [IGNORE]
    for g in groups:
        pieces = tok.tokenize(_group_text(text, toks, g)) or [tok.unk_token]
        if len(ids) + len(pieces) > max_length - 1:
            break  # câu quá dài: cắt bớt, chừa chỗ cho </s>
        ids += tok.convert_tokens_to_ids(pieces)
        first = LABEL2ID[tags[g[0]]] if tags else 0
        labels += [first] + [IGNORE] * (len(pieces) - 1)
    ids.append(tok.sep_token_id)
    labels.append(IGNORE)
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
        "groups": groups,
        "seg_text": " ".join(_group_text(text, toks, g) for g in groups),
    }


def phobert_to_tags(groups: list[list[int]], labels: list[int], pred_ids: list[int], n_words: int) -> list[str]:
    """Dự đoán của PhoBERT (theo sub-token) → nhãn theo từ của words(text).
    Từ ghép B-X → âm tiết đầu B-X, các âm tiết sau I-X."""
    first_preds = [int(p) for l, p in zip(labels, pred_ids) if l != IGNORE]
    tags = ["O"] * n_words
    for g, p in zip(groups, first_preds):
        tag = ID2LABEL[p]
        tags[g[0]] = tag
        for i in g[1:]:
            tags[i] = "O" if tag == "O" else "I-" + tag[2:]
    return tags


# ---------- 4. Chuẩn hoá từng từ cho CRF / BiLSTM ----------

TEENCODE = json.load(open(Path(__file__).with_name("teencode_dict.json"), encoding="utf-8"))
EMO_POS = set("👍❤♥💕💖💯👌😍🥰😊🙂😁😄😀😃😘🤩🥳😆☺👏🌟⭐")
EMO_NEG = set("👎😡😠🤬😤😞😢😭💔😒🙁☹😩😫😔😕😑😐")


def normalize_word(w: str, prev: str | None = None) -> str:
    """Chuẩn hoá 1 từ làm đặc trưng: chữ thường, teencode, ký tự lặp, emoji.
    Không xoá từ nào nên vẫn khớp 1–1 với nhãn BIO. Không tra teencode khi từ trước là số (5 kg, 500 k)."""
    if len(w) == 1 and not w.isalnum():
        if w in EMO_POS:
            return "emo_pos"
        if w in EMO_NEG:
            return "emo_neg"
        if unicodedata.category(w) in ("So", "Mn", "Cf"):  # emoji khác, ký tự ghép emoji (❤️ có thêm U+FE0F)
            return "emo"
        return w  # dấu câu giữ nguyên
    w = w.lower()
    w = re.sub(r"(\D)\1{2,}", r"\1", w)  # đẹppppp → đẹp (không đụng số 1000)
    if prev is not None and prev[:1].isdigit():
        return w
    return TEENCODE.get(w, w)


def normalize_sentence(text: str) -> list[str]:
    toks = [text[a:b] for a, b in words(text)]
    return [normalize_word(w, toks[i - 1] if i else None) for i, w in enumerate(toks)]


# ---------- 5. Test ----------

def load_items(path: Path) -> list[tuple[str, str, list[Span]]]:
    """Đọc file task có gợi ý (predictions) hoặc file export Label Studio (annotations)."""
    items = []
    for t in read_json(path):
        text = t["data"]["text"] if "text" in t["data"] else t["data"]["content"]
        res = (t.get("annotations") or t.get("predictions") or [{}])[0].get("result", [])
        spans, _, _, _ = parse_result(res, text)
        items.append((str(t["data"].get("review_id", t.get("id"))), text, spans))
    return items


def run_test(paths: list[Path], model: str | None) -> None:
    tok = None
    if model:
        from transformers import AutoTokenizer
        name = {"visobert": "uitnlp/visobert", "phobert": "vinai/phobert-base-v2"}[model]
        tok = AutoTokenizer.from_pretrained(name)
        if model == "visobert":
            tok = fix_visobert_tokenizer(tok)

    total, ok, bad = 0, 0, []
    for path in paths:
        for rid, text, spans in load_items(path):
            total += 1
            want = [(s.start, s.end, s.label) for s in spans]
            tags = spans_to_bio(text, spans)
            if model == "visobert":
                enc = align_visobert(text, spans, tok)
                tags = visobert_to_tags(enc["word_ids"], [max(l, 0) for l in enc["labels"]], text)
            elif model == "phobert":
                enc = align_phobert(text, spans, tok)
                tags = phobert_to_tags(enc["groups"], enc["labels"], [max(l, 0) for l in enc["labels"]], len(tags))
            got = [(s.start, s.end, s.label) for s in bio_to_spans(text, tags)]
            if got == want:
                ok += 1
            else:
                bad.append((path.name, rid, text, want, got))

    print(f"Khớp 100%: {ok}/{total} câu" + (f" (qua {model})" if model else ""))
    for name, rid, text, want, got in bad:
        print(f"\n[{name}] review_id={rid}\n  {text[:120]!r}")
        print("  thiếu:", [(text[a:b], l) for a, b, l in want if (a, b, l) not in got])
        print("  thừa :", [(text[a:b], l) for a, b, l in got if (a, b, l) not in want])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # để Windows in được tiếng Việt
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True, help="file JSON task/export Label Studio")
    ap.add_argument("--model", choices=["visobert", "phobert"], help="test luôn phần căn sub-token")
    args = ap.parse_args()
    run_test([Path(p) for p in args.test], args.model)


if __name__ == "__main__":
    main()