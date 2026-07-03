"""Render APPROACH.md to a compact 2-page PDF (reportlab).

Handles the subset of Markdown this doc uses: #/##/### headings, paragraphs,
`- ` bullets, ``` code fences, **bold**, and `inline code`.
"""
from __future__ import annotations

import html
import os
import re
import sys

from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer)

SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "APPROACH.md")
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "APPROACH.pdf")


def _inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)
    return text


def build() -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["Normal"], fontSize=8.3,
                          leading=10.6, spaceAfter=3, alignment=TA_LEFT)
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=15, leading=17,
                        spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=10.5,
                        leading=12, spaceBefore=7, spaceAfter=2,
                        textColor="#1a3c66")
    h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontSize=9,
                        leading=11, spaceBefore=4, spaceAfter=1)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=10,
                            bulletIndent=2, spaceAfter=2)
    code = ParagraphStyle("code", parent=styles["Code"], fontSize=7,
                          leading=8, backColor="#f4f4f4", borderPadding=3)

    story = []
    lines = open(SRC, encoding="utf-8").read().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(block), code))
            story.append(Spacer(1, 3))
        elif ln.startswith("### "):
            story.append(Paragraph(_inline(ln[4:]), h3))
        elif ln.startswith("## "):
            story.append(Paragraph(_inline(ln[3:]), h2))
        elif ln.startswith("# "):
            story.append(Paragraph(_inline(ln[2:]), h1))
        elif ln.strip().startswith("- "):
            story.append(Paragraph(_inline(ln.strip()[2:]), bullet,
                                   bulletText="•"))
        elif ln.strip():
            story.append(Paragraph(_inline(ln.strip()), body))
        i += 1

    doc = SimpleDocTemplate(OUT, pagesize=A4, topMargin=12 * mm,
                            bottomMargin=12 * mm, leftMargin=15 * mm,
                            rightMargin=15 * mm, title="SHL Recommender — Approach")
    doc.build(story)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
