"""Tiền xử lý lớp 1 (PROJECT_PLAN.md §6): làm sạch review trước khi đem đi gán nhãn.

    python3 src/preprocessing/cleaner.py --input data/raw/tiki_reviews.csv --out data/processed/clean.csv

Văn bản ra ở bước này là văn bản CỐ ĐỊNH: đã đem đi gán nhãn rồi thì không sửa nữa
(vị trí ký tự của cụm từ phụ thuộc vào nó). Muốn đổi luật → phải làm trước khi chia file gán.

Dùng lại từ chỗ khác (app, notebook):
    from src.preprocessing.cleaner import clean_text, clean_dataframe
    clean_text("Sp tốt lắm  shop ơi 0912 345 678")  # → "Sp tốt lắm shop ơi <PHONE>"

Các bước cho một câu (clean_text):
  1. Unicode NFC, bỏ ký tự vô hình, khoảng trắng lạ → dấu cách
  2. Bỏ thẻ HTML, giải mã &amp; ..., bỏ URL (http..., www...)
  3. Ẩn thông tin cá nhân: email → <EMAIL>, số điện thoại → <PHONE>, tên người → <NAME>
  4. Quy một kiểu bỏ dấu: hoà → hòa, khoá → khóa, khoẻ → khỏe, thuỷ → thủy (giữ nguyên quý, quỳ)
  5. \\r\\n → \\n, gộp khoảng trắng thừa, bỏ dòng trống
Các bước cho cả bảng (clean_dataframe): bỏ review rỗng → làm sạch → bỏ spam quảng cáo thuần
→ lọc 10–80 từ → bỏ trùng nội dung (giữ câu đầu tiên).
"""

import argparse
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_COLS = ["review_id", "product_id", "product_name", "category", "rating", "content", "n_words"]
MIN_WORDS, MAX_WORDS = 10, 80

# ---------- 1–2. Unicode, HTML, URL ----------
_INVISIBLE = re.compile("[​‌‎‏⁠﻿­]")  # giữ ‍ (nối emoji)
_ODD_SPACE = re.compile("[  -   　\t\f\v]")
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]{0,200})?/?>")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)

# ---------- 3. Thông tin cá nhân ----------
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Số di động / cố định VN: 0xx xxx xxxx, +84 xx xxx xxxx, cho phép cách bằng dấu cách . -
_PHONE = re.compile(r"(?<![\w.])(?:\+84|84|0)(?:[\s.-]?\d){8,10}(?![\w])")
_UP = "A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
_LO = "a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
_NAME_WORD = f"[{_UP}][{_LO}]+"
_NAMES = lambda lo, hi: rf"{_NAME_WORD}(?:[ ]+{_NAME_WORD}){{{lo - 1},{hi - 1}}}"  # tên trên cùng 1 dòng
_END = rf"(?![{_LO}{_UP}\w])"
# Chỉ che khi có từ báo hiệu rõ (che nhầm làm hỏng văn bản vĩnh viễn, sót thì ít hại hơn):
#   "shipper tên Lưu Anh Quân", "nhân viên lắp đặt tên Dư", "tên mình là Mai"
_TEN_NAME = re.compile(
    rf"((?:[Ss]hipp?er|[Nn]hân viên(?:[ ]+[{_LO}]+){{0,2}}|[Bb]ạn|[Aa]nh|[Cc]hị|[Ee]m|[Mm]ình|[Tt]ôi|[Tt]ớ)"
    rf"[ ]+tên(?:[ ]+là)?[ ]+|[Tt]ên[ ]+(?:mình|em|tôi|tớ)[ ]+là[ ]+)({_NAMES(1, 4)}){_END}"
)
#   "Mình là Ngọc Nam 🤗": chỉ che ở đầu câu ("xe mình là Vios" giữ nguyên) và khi sau tên không còn chữ thường ("Mình là Sinh viên…" giữ nguyên)
_LA_NAME = re.compile(
    rf"(?:(?<=^)|(?<=[.!?…\n])|(?<=[.!?…,\n] ))((?:[Mm]ình|[Tt]ôi|[Ee]m|[Tt]ớ)[ ]+là[ ]+)({_NAMES(1, 4)}){_END}(?![ ]*[{_LO}\d])"
)
#   "tên:Ngô Quang Vinh", "Họ tên: Lê Văn A", "người nhận: Mai" (dạng khai thông tin, có dấu hai chấm)
_COLON_NAME = re.compile(
    rf"((?:[Hh]ọ[ ]+)?(?:[Tt]ên|[Nn]gười nhận)(?:[ ]+(?:khách hàng|người nhận|kh))?[ ]*:[ ]*)({_NAMES(1, 4)}){_END}"
)
#   "shiper Trương Anh Tuấn" (≥ 2 từ viết hoa, để không che "ship Now", "shipper Tiki")
_SHIPPER_NAME = re.compile(rf"((?:[Ss]hipp?er)[ ]+)({_NAMES(2, 4)}){_END}")
#   "bạn Phương Huyền", "chị Hạ Linh", "Chị Phụng." (không dùng em/chú/bác: hay là sản phẩm, tác giả)
_KIN_NAME = re.compile(rf"(?<![{_LO}{_UP}])((?:[Aa]nh|[Cc]hị|[Bb]ạn|[Cc]ô)[ ]+)({_NAMES(1, 3)}){_END}(?![ ]+[{_UP}])")
# Chữ ký viết hoa trước tim: "NGỌC NAM ❤️"
_CAPS_SIGN = re.compile(rf"(?:(?<=^)|(?<=[.!?\n]\s)|(?<=[.!?\n]))([{_UP}]{{2,}}(?:[ ]+[{_UP}]{{2,}}){{1,3}})(?=\s*[❤♥💕💖😘])")
# Từ viết hoa đứng sau "anh/chị/bạn…" nhưng không phải tên người
_NOT_NAME = {
    "Tiki", "Tikinow", "Now", "Shop", "Shipper", "Ship", "Trading", "Sony", "Samsung", "Apple", "Xiaomi",
    "Oppo", "Nokia", "Toshiba", "Lazada", "Shopee", "Grab", "Việt", "Sài", "Hà", "Bắc", "Ơi", "Ạ", "Này",
    "Nhé", "Nha", "Rất", "Giao", "Cảm", "Cám", "Thanks", "Thank", "Ok", "Oke", "Anh", "Chị", "Em", "Bạn",
    "Cô", "Nên", "Mua", "Sao", "Shipper", "Admin", "Ad",
}


def _mask_name(m):
    if m.group(2).split()[0] in _NOT_NAME:
        return m.group(0)
    return m.group(1) + "<NAME>"


def mask_pii(text):
    text = _EMAIL.sub("<EMAIL>", text)
    text = _PHONE.sub("<PHONE>", text)
    for pat in (_COLON_NAME, _TEN_NAME, _LA_NAME, _SHIPPER_NAME, _KIN_NAME):
        text = pat.sub(_mask_name, text)
    text = _CAPS_SIGN.sub("<NAME>", text)
    return text


# ---------- 4. Kiểu bỏ dấu ----------
# Dấu đặt trên nguyên âm thứ hai ở vần oa/oe/uy cuối từ (kiểu cũ) → đặt trên nguyên âm đầu (kiểu mới),
# giống canon() trong labeling/preannotate.py. Không đổi sau "q" (quý, quỳ, quả giữ nguyên).
_MARKS = "̣̀́̉̃"  # huyền, sắc, hỏi, ngã, nặng
_TONE_STYLE = re.compile(r"(?<![qQ])([oO])([aAeE])([̣̀́̉̃])(?![\ẁ-ͯ])"
                         r"|(?<![qQ])([uU])([yY])([̣̀́̉̃])(?![\ẁ-ͯ])")


def fix_tone_style(text):
    """hoà → hòa, khoá → khóa, khoẻ → khỏe, thuỷ → thủy (giữ hoa/thường)."""
    nfd = unicodedata.normalize("NFD", text)

    def swap(m):
        if m.group(1):
            return m.group(1) + m.group(3) + m.group(2)
        return m.group(4) + m.group(6) + m.group(5)

    return unicodedata.normalize("NFC", _TONE_STYLE.sub(swap, nfd))


# ---------- 5. Khoảng trắng ----------
def tidy_space(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def clean_text(text):
    """Làm sạch 1 review. Trả về chuỗi (có thể rỗng)."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE.sub("", text)
    text = _ODD_SPACE.sub(" ", text)
    text = _HTML_TAG.sub(" ", html.unescape(text))
    text = _URL.sub(" ", text)
    text = mask_pii(text)
    text = fix_tone_style(text)
    return tidy_space(text)


def count_words(text):
    """Số từ (âm tiết) có chữ hoặc số; emoji, dấu câu đứng riêng không tính."""
    return sum(1 for t in text.split() if any(ch.isalnum() for ch in t))


# ---------- Spam quảng cáo ----------
# Chỉ những mẫu quảng cáo / tuyển dụng / rao vặt rõ ràng. Câu vừa rao vừa có ý kiến thật thì GIỮ
# (guideline.md câu hỏi mở số 4): coi là spam chỉ khi KHÔNG có từ ý kiến nào trong lexicon.
_AD = re.compile(
    r"tuyển\s+(?:nhân viên|ctv|cộng tác viên)|việc làm tại nhà|làm việc tại nhà|trả công|qua nhóm mình"
    r"|tăng (?:sub|view|follow|like)|zalo\.me|chiết khấu %? ?cao|cảm ơn quý khách đã ủng hộ|kiếm tiền online",
    re.I,
)


def _load_opinion_words():
    path = ROOT / "labeling" / "lexicon.json"
    if not path.exists():
        return set()
    lex = json.loads(path.read_text(encoding="utf-8"))
    return {fix_tone_style(w.lower()) for k in ("op_pos", "op_neg", "op_neu") for w in lex.get(k, [])}


_OPINION = _load_opinion_words()


def has_opinion(text):
    low = " " + re.sub(r"[^\w\s]", " ", text.lower()) + " "
    low = re.sub(r"\s+", " ", low)
    return any(f" {w} " in low for w in _OPINION)


def is_spam(text):
    return bool(_AD.search(text)) and not has_opinion(text)


def dedupe_key(text):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


# ---------- Cả bảng ----------
def clean_dataframe(df, verbose=True):
    """Trả về (bảng đã sạch với cột OUT_COLS, dict thống kê số câu còn lại sau mỗi bước)."""
    stats = {"thô": len(df)}
    df = df[df["content"].fillna("").str.strip() != ""].copy()
    stats["bỏ review rỗng"] = len(df)

    df["content"] = df["content"].map(clean_text)
    df = df[df["content"] != ""]
    stats["sau làm sạch (bỏ câu rỗng sau khi làm sạch)"] = len(df)

    df = df[~df["content"].map(is_spam)]
    stats["bỏ spam quảng cáo"] = len(df)

    df["n_words"] = df["content"].map(count_words)
    df = df[df["n_words"].between(MIN_WORDS, MAX_WORDS)]
    stats[f"lọc {MIN_WORDS}–{MAX_WORDS} từ"] = len(df)

    df = df[~df["content"].map(dedupe_key).duplicated()]
    stats["bỏ trùng nội dung"] = len(df)

    if verbose:
        prev = None
        for step, n in stats.items():
            drop = "" if prev is None else f"  (−{prev - n:,})"
            print(f"{step:<45} {n:>8,}{drop}")
            prev = n
    return df[OUT_COLS].reset_index(drop=True), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", default="data/raw/tiki_reviews.csv")
    ap.add_argument("--out", default="data/processed/clean.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out, _ = clean_dataframe(df)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8")
    print(f"→ {args.out}: {len(out):,} câu")
    print("Theo ngành:", out["category"].value_counts().to_dict())
    print("Theo rating:", out["rating"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
