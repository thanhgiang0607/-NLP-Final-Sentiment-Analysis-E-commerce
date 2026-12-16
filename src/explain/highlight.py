"""Bôi màu kết quả ASTE thành HTML (dùng trong app Streamlit và notebook 07).

    from src.explain.highlight import spans_html, weights_html, triplets_html
    html = spans_html(text, out["spans"])                       # khía cạnh xanh dương, ý kiến xanh / vàng / đỏ
    html = weights_html(text, [("nhưng", -0.4), ("thì", 0.3)])   # bôi từ theo mức đóng góp (LIME / SHAP)
    html = triplets_html(out["triplets"])                        # bảng bộ ba

Trong Streamlit: st.markdown(html, unsafe_allow_html=True). Trong notebook: IPython.display.HTML(html).
Chạy thử: python3 src/explain/highlight.py "Chất vải mỏng quá, shop tư vấn nhiệt tình" > demo.html
"""
from __future__ import annotations

import html as _html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import src.models.common  # noqa: E402,F401  (thêm labeling/ vào sys.path)
from ls_common import words  # noqa: E402

COLORS = {  # nền, chữ
    "ASPECT": ("#dbeafe", "#1e40af"),
    "OP_POS": ("#dcfce7", "#166534"),
    "OP_NEU": ("#fef3c7", "#92400e"),
    "OP_NEG": ("#fee2e2", "#991b1b"),
}
NAMES = {"ASPECT": "Khía cạnh", "OP_POS": "Tích cực", "OP_NEU": "Trung lập", "OP_NEG": "Tiêu cực"}
POL_LABEL = {"POS": "OP_POS", "NEU": "OP_NEU", "NEG": "OP_NEG"}


def _get(s, k):
    return s[k] if isinstance(s, dict) else getattr(s, k)


def spans_html(text: str, spans, show_legend: bool = True) -> str:
    """Câu gốc, các cụm được bôi màu theo nhãn (nhận dict của aste_*.jsonl hoặc Span)."""
    spans = sorted(spans, key=lambda s: _get(s, "start"))
    out, pos = [], 0
    for s in spans:
        a, b, lab = _get(s, "start"), _get(s, "end"), _get(s, "label")
        if a < pos:  # bỏ cụm chồng lấn
            continue
        bg, fg = COLORS.get(lab, ("#eee", "#333"))
        out.append(_html.escape(text[pos:a]))
        out.append(f'<span title="{NAMES.get(lab, lab)}" style="background:{bg};color:{fg};'
                   f'padding:1px 4px;border-radius:4px;font-weight:600">{_html.escape(text[a:b])}</span>')
        pos = b
    out.append(_html.escape(text[pos:]))
    body = "".join(out).replace("\n", "<br>")
    legend = ""
    if show_legend:
        legend = '<div style="margin-top:6px;font-size:12px">' + " ".join(
            f'<span style="background:{bg};color:{fg};padding:1px 6px;border-radius:4px;margin-right:4px">{NAMES[k]}</span>'
            for k, (bg, fg) in COLORS.items()) + "</div>"
    return f'<div style="line-height:1.9;font-size:15px">{body}{legend}</div>'


def weights_html(text: str, weights, max_abs: float | None = None) -> str:
    """Bôi từng từ theo mức đóng góp: xanh = đẩy về 'nối' / nhãn đang xét, đỏ = đẩy ngược lại.
    weights: list (từ, giá trị) như kết quả lime_words(); từ không có trong danh sách để trắng."""
    w = {}
    for word, v in weights:
        w[word] = w.get(word, 0.0) + float(v)
    m = max_abs or max((abs(v) for v in w.values()), default=1.0) or 1.0
    out, pos = [], 0
    for a, b in words(text):
        out.append(_html.escape(text[pos:a]))
        tok, v = text[a:b], w.get(text[a:b], 0.0)
        alpha = min(1.0, abs(v) / m) * 0.75
        color = f"rgba(22,163,74,{alpha:.2f})" if v > 0 else f"rgba(220,38,38,{alpha:.2f})"
        tip = f' title="{v:+.3f}"' if v else ""
        out.append(f'<span{tip} style="background:{color};padding:1px 2px;border-radius:3px">{_html.escape(tok)}</span>')
        pos = b
    out.append(_html.escape(text[pos:]))
    return f'<div style="line-height:1.9;font-size:15px">{"".join(out)}</div>'


def triplets_html(triplets) -> str:
    """Bảng bộ ba: khía cạnh | ý kiến | cảm xúc | xác suất nối."""
    rows = []
    for t in triplets:
        asp = (t["aspect"] or {}).get("text") if isinstance(t, dict) else None
        op, pol = t["opinion"]["text"], t["polarity"]
        bg, fg = COLORS[POL_LABEL[pol]]
        score = t.get("score")
        rows.append(f"<tr><td>{_html.escape(asp) if asp else '<i>∅ (ẩn)</i>'}</td><td>{_html.escape(op)}</td>"
                    f'<td><span style="background:{bg};color:{fg};padding:1px 6px;border-radius:4px">'
                    f"{NAMES[POL_LABEL[pol]]}</span></td><td>{'' if score is None else f'{score:.2f}'}</td></tr>")
    head = "<tr><th>Khía cạnh</th><th>Ý kiến</th><th>Cảm xúc</th><th>P(nối)</th></tr>"
    return f'<table style="border-collapse:collapse;font-size:14px">{head}{"".join(rows)}</table>'


if __name__ == "__main__":
    from src.models.predict import Pipeline
    text = " ".join(sys.argv[1:]) or "Chất vải mỏng quá, shop tư vấn nhiệt tình"
    out = Pipeline("crf", "lr").predict(text)
    print("<meta charset='utf-8'>" + spans_html(text, out["spans"]) + triplets_html(out["triplets"]))
