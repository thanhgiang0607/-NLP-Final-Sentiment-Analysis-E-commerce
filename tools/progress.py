"""Đếm ô [x] / [ ] của từng người trong TEAM_ASSIGNMENT.md → thanh tiến độ.

Cách đếm:
  - "### Tuần N"            → đang ở tuần N
  - "#### A – Giang: ..."   → các ô bên dưới là của Giang (đến heading kế tiếp)
  - mọi dòng "- [x]" / "- [ ]" (kể cả ô con thụt vào) đều tính 1 việc
  - % mỗi người = trung bình % các tuần đã có checklist (tuần chưa viết checklist thì chưa tính)

Chạy:
  python3 tools/progress.py                      # in bảng markdown
  python3 tools/progress.py --svg progress.svg   # vẽ thêm ảnh SVG (GitHub Action dùng)
"""
import argparse
import re
from html import escape
from pathlib import Path

PEOPLE = {"A": "Giang", "B": "Phúc", "C": "Dũng", "D": "Hằng"}
WEEK_RE = re.compile(r"^###\s+Tuần\s+(\d+)")
PERSON_RE = re.compile(r"^####\s+([ABCD])\s*[–-]")
BOX_RE = re.compile(r"^\s*[-*]\s+\[([ xX])\]")


def count(md_text):
    """→ {"A": {1: [xong, tổng], 2: [...]}, ...}"""
    stats = {k: {} for k in PEOPLE}
    week = person = None
    for line in md_text.splitlines():
        if m := WEEK_RE.match(line):
            week, person = int(m.group(1)), None
        elif m := PERSON_RE.match(line):
            person = m.group(1)
        elif line.startswith("#"):
            person = None
        elif person and week and (m := BOX_RE.match(line)):
            s = stats[person].setdefault(week, [0, 0])
            s[0] += m.group(1) != " "
            s[1] += 1
    return stats


def total(weeks):
    """% = trung bình % từng tuần (mỗi tuần nặng như nhau, dù tuần đó nhiều hay ít ô)."""
    done = sum(d for d, _ in weeks.values())
    n = sum(t for _, t in weeks.values())
    pct = round(100 * sum(d / t for d, t in weeks.values()) / len(weeks)) if weeks else 0
    return done, n, pct


def text_bar(pct, width=20):
    k = round(width * pct / 100)
    return "█" * k + "░" * (width - k)


def to_markdown(stats):
    weeks = sorted({w for p in stats.values() for w in p})
    head = "| Người | Tiến độ | % | " + " | ".join(f"Tuần {w}" for w in weeks) + " |"
    sep = "|---|---|---|" + "---|" * len(weeks)
    rows = [head, sep]
    for k, name in PEOPLE.items():
        done, n, pct = total(stats[k])
        cells = [f"{stats[k][w][0]}/{stats[k][w][1]}" if w in stats[k] else "–" for w in weeks]
        rows.append(f"| **{k}** {name} | `{text_bar(pct)}` | {pct}% ({done}/{n}) | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def to_svg(stats):
    W, ROW, TOP, BAR_X, BAR_W = 640, 46, 44, 120, 300
    H = TOP + ROW * len(PEOPLE) + 10
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
        "<style>"
        ".t{fill:#1f2328}.m{fill:#59636e}.bg{fill:#eaeef2}.fg{fill:#1f883d}.box{fill:#ffffff;stroke:#d1d9e0}"
        "@media (prefers-color-scheme:dark){.t{fill:#f0f6fc}.m{fill:#9198a1}.bg{fill:#262c36}"
        ".fg{fill:#3fb950}.box{fill:#0d1117;stroke:#3d444d}}"
        "</style>",
        f'<rect class="box" x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8"/>',
        '<text class="t" x="20" y="28" font-size="15" font-weight="600">Tiến độ từng người</text>',
        f'<text class="m" x="{W - 20}" y="28" font-size="12" text-anchor="end">'
        "đếm ô đã tích trong TEAM_ASSIGNMENT.md</text>",
    ]
    for i, (k, name) in enumerate(PEOPLE.items()):
        y = TOP + i * ROW
        done, n, pct = total(stats[k])
        weeks = " · ".join(f"T{w} {d}/{t}" for w, (d, t) in sorted(stats[k].items()))
        out += [
            f'<text class="t" x="20" y="{y + 20}" font-size="14" font-weight="600">{k} · {escape(name)}</text>',
            f'<rect class="bg" x="{BAR_X}" y="{y + 8}" width="{BAR_W}" height="14" rx="7"/>',
            f'<rect class="fg" x="{BAR_X}" y="{y + 8}" width="{BAR_W * pct / 100:.1f}" height="14" rx="7"/>'
            if pct else "",
            f'<text class="t" x="{BAR_X + BAR_W + 12}" y="{y + 20}" font-size="14" font-weight="600">{pct}%</text>',
            f'<text class="m" x="{BAR_X + BAR_W + 58}" y="{y + 20}" font-size="12">{done}/{n} việc</text>',
            f'<text class="m" x="{BAR_X}" y="{y + 38}" font-size="11">{escape(weeks)}</text>',
        ]
    out.append("</svg>")
    return "\n".join(x for x in out if x) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="TEAM_ASSIGNMENT.md")
    ap.add_argument("--svg", help="ghi thêm ảnh SVG ra đường dẫn này")
    args = ap.parse_args()
    stats = count(Path(args.file).read_text(encoding="utf-8"))
    print(to_markdown(stats))
    if args.svg:
        Path(args.svg).write_text(to_svg(stats), encoding="utf-8")


if __name__ == "__main__":
    main()
