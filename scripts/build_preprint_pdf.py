#!/usr/bin/env python3
"""Render docs/PAPER_EN.md + figures into an arXiv/NeurIPS-style academic preprint PDF."""

from __future__ import annotations

import html
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs/PAPER_EN.md"
OUT_PDF = ROOT / "docs/DWC_v2_1_Preprint_EN.pdf"


def convert_inline(text: str) -> str:
    # Protect math spans ($...$) and inline code (`...`) first
    tokens: list[str] = []

    def stash(m: re.Match[str], kind: str) -> str:
        idx = len(tokens)
        raw = m.group(0)
        if kind == "code":
            inner = html.escape(m.group(1))
            tokens.append(f"<code>{inner}</code>")
        else:
            tokens.append(html.escape(raw))
        return f"\x00T{idx}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: stash(m, "code"), text)
    text = re.sub(r"\$\$[^$]+\$\$|\$(?!\s)[^$\n]+?(?<!\s)\$", lambda m: stash(m, "math"), text)
    text = html.escape(text)
    text = text.replace("&amp;nbsp;", "&nbsp;")
    # Bold + italic
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    # Restore stashed tokens
    for idx, val in enumerate(tokens):
        text = text.replace(f"\x00T{idx}\x00", val)
    return text


def md_to_html(md: str) -> tuple[str, str]:
    lines = md.splitlines()
    title = "Decentralized Weight Control (DWC-v2.1)"
    body: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped or stripped == "---":
            i += 1
            continue

        # Title
        if stripped.startswith("# ") and not body:
            title = stripped[2:].strip()
            i += 1
            continue

        # Display math block $$...$$
        if stripped.startswith("$$"):
            block = [stripped]
            while not (len(block) > 1 and block[-1].endswith("$$")) and not (len(block) == 1 and stripped.endswith("$$") and len(stripped) > 2):
                i += 1
                if i >= n:
                    break
                block.append(lines[i].strip())
            body.append(f'<div class="math-block">{html.escape(" ".join(block))}</div>')
            i += 1
            continue

        # Headings
        if stripped.startswith("### "):
            body.append(f"<h3>{convert_inline(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("## "):
            cls = ' class="appendix-start"' if stripped[3:].strip() == "Appendix" else ""
            body.append(f"<h2{cls}>{convert_inline(stripped[3:])}</h2>")
            i += 1
            continue

        # Image
        img_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if img_m:
            caption, rel = img_m.group(1), img_m.group(2)
            img_path = (MD_PATH.parent / rel).resolve()
            body.append(
                f'<figure><img src="{img_path.as_uri()}" alt="{html.escape(caption)}">'
                f"<figcaption>{convert_inline(caption)}</figcaption></figure>"
            )
            i += 1
            continue

        # Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            header = [c.strip() for c in stripped.strip("|").split("|")]
            aligns = []
            for seg in lines[i + 1].strip().strip("|").split("|"):
                s = seg.strip()
                if s.startswith(":") and s.endswith(":"):
                    aligns.append("center")
                elif s.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows_html = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                tds = "".join(
                    f'<td style="text-align:{aligns[min(j, len(aligns)-1)]}">{convert_inline(c)}</td>'
                    for j, c in enumerate(cells)
                )
                rows_html.append(f"<tr>{tds}</tr>")
                i += 1
            ths = "".join(
                f'<th style="text-align:{aligns[min(j, len(aligns)-1)]}">{convert_inline(h)}</th>'
                for j, h in enumerate(header)
            )
            body.append(f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>")
            continue

        # Unordered or ordered list
        if re.match(r"^(?:[-*] |\d+\. )", stripped):
            ordered = bool(re.match(r"^\d+\. ", stripped))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < n:
                s = lines[i].strip()
                if ordered and re.match(r"^\d+\. ", s):
                    items.append(re.sub(r"^\d+\. ", "", s))
                    i += 1
                elif not ordered and re.match(r"^[-*] ", s):
                    items.append(s[2:])
                    i += 1
                elif lines[i].startswith("  ") and s and items:
                    items[-1] += " " + s
                    i += 1
                else:
                    break
            lis = "".join(f"<li>{convert_inline(it)}</li>" for it in items)
            body.append(f"<{tag}>{lis}</{tag}>")
            continue

        # Skip markdown author lines placed between title and Abstract (rendered in header)
        if not body and (stripped.startswith("**Yusuke Maeda**") or stripped.startswith("AwakeningOS ·")):
            i += 1
            continue

        # Abstract label
        if stripped == "**Abstract**":
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            abs_lines = []
            while i < n and lines[i].strip() and lines[i].strip() != "---":
                abs_lines.append(lines[i].strip())
                i += 1
            body.append(
                f'<div class="abstract"><div class="abstract-title">Abstract</div>'
                f'<p>{convert_inline(" ".join(abs_lines))}</p></div>'
            )
            continue

        # Normal paragraph (or table caption)
        para = [stripped]
        i += 1
        while i < n and lines[i].strip() and not lines[i].strip().startswith(("#", "|", "![", "$$", "---", "- ", "* ")) and not re.match(r"^\d+\. ", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        joined = " ".join(para)
        if joined.startswith("**Table "):
            body.append(f'<p class="table-caption">{convert_inline(joined)}</p>')
        else:
            body.append(f"<p>{convert_inline(joined)}</p>")

    return title, "\n".join(body)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.72in 0.78in 0.72in;
    @bottom-center {{
      content: counter(page);
      font-family: "Liberation Serif", Georgia, "Times New Roman", serif;
      font-size: 9pt;
      color: #444;
    }}
  }}
  body {{
    font-family: "Liberation Serif", Georgia, "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.44;
    color: #161b22;
    max-width: 100%;
    margin: 0;
  }}
  .paper-header {{
    text-align: center;
    border-top: 2.2pt solid #172c40;
    border-bottom: 1pt solid #172c40;
    padding: 14pt 8pt 12pt 8pt;
    margin-bottom: 14pt;
  }}
  .paper-header p {{
    text-align: center;
  }}
  .paper-title {{
    font-size: 15.5pt;
    font-weight: 700;
    line-height: 1.25;
    color: #111827;
    margin: 0 0 8pt 0;
  }}
  .paper-meta {{
    font-size: 9.5pt;
    color: #374151;
    margin: 0;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 2.5pt solid #00786e;
    padding: 9pt 12pt;
    margin: 0 12pt 14pt 12pt;
    font-size: 9.2pt;
    line-height: 1.42;
  }}
  .abstract-title {{
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-size: 8.5pt;
    color: #00786e;
    margin-bottom: 4pt;
  }}
  .abstract p {{ margin: 0; text-align: justify; }}
  h2 {{
    font-size: 12pt;
    font-weight: 700;
    color: #172c40;
    border-bottom: 0.6pt solid #cbd5e1;
    padding-bottom: 2pt;
    margin: 14pt 0 6pt 0;
    page-break-after: avoid;
  }}
  h2.appendix-start {{ page-break-before: always; }}
  h3 {{
    font-size: 10.4pt;
    font-weight: 700;
    color: #1e293b;
    margin: 10pt 0 4pt 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6.5pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 3pt;
    text-align: justify;
  }}
  code {{
    font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}
  .math-block {{
    text-align: center;
    margin: 7pt 0;
    overflow-x: visible;
  }}
  .table-caption {{
    font-size: 8.9pt;
    color: #1e293b;
    margin: 10pt 0 3.5pt 0;
    page-break-after: avoid;
    text-align: left;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.0pt;
    line-height: 1.3;
    margin: 0 0 10pt 0;
    page-break-inside: avoid;
  }}
  thead tr {{
    border-top: 1.2pt solid #172c40;
    border-bottom: 0.8pt solid #172c40;
    background: #f8fafc;
  }}
  tbody tr {{
    border-bottom: 0.35pt solid #e2e8f0;
  }}
  tbody tr:last-child {{
    border-bottom: 1.2pt solid #172c40;
  }}
  th, td {{
    padding: 3.5pt 4.5pt;
    vertical-align: top;
  }}
  figure {{
    margin: 9pt 0 11pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 0.4pt solid #e2e8f0;
  }}
  figcaption {{
    font-size: 8.5pt;
    color: #475569;
    margin-top: 4pt;
    font-style: italic;
  }}
  .katex {{ font-size: 1.0em; }}
</style>
</head>
<body>
  <div class="paper-header">
    <div class="paper-title">{title}</div>
    <p style="font-size:11pt;font-weight:700;color:#111827;margin:4pt 0 3pt 0;">Yusuke Maeda</p>
    <p class="paper-meta">AwakeningOS &nbsp;·&nbsp; Preprint (December 2026) &nbsp;·&nbsp; Code &amp; Artifacts: <a href="https://github.com/AwakeningOS/decentralized-weight-control" style="color:#00786e;text-decoration:none;">github.com/AwakeningOS/decentralized-weight-control</a></p>
  </div>
  {body}
  <script>
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: "$$", right: "$$", display: true}},
        {{left: "$", right: "$", display: false}}
      ],
      throwOnError: false
    }});
  </script>
</body>
</html>
"""


def main() -> None:
    title, body = md_to_html(MD_PATH.read_text(encoding="utf-8"))
    html_doc = HTML_TEMPLATE.format(title=html.escape(title), body=body)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html_doc)
        html_path = Path(f.name)
    try:
        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--allow-file-access-from-files",
                "--virtual-time-budget=8000",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        html_path.unlink(missing_ok=True)
    print(f"Built {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
