#!/usr/bin/env python3
"""Tokenization example (report Figure 5.4) as a vector PDF.

The same sentence in English, Malayalam and Amharic, split by the GPT-5 tokenizer (``o200k_base``, the encoding of
https://platform.openai.com/tokenizer), drawn in the style of that page: one coloured box per token. A character that
is split across several byte-level tokens (each Ge'ez character: three bytes in UTF-8, two tokens) is drawn once, over
one box per token, since those tokens cannot be displayed on their own.

The figure is typeset with XeLaTeX, which shapes Malayalam correctly (matplotlib does not); fonts are embedded.

    python scripts/make_tokenization_example.py OUT.pdf        # needs tiktoken and xelatex
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import tiktoken

SENTENCES = [
    ("English", "People should benefit from AI, regardless of the language they speak."),
    ("Malayalam", "ആളുകൾ ഏത് ഭാഷ സംസാരിക്കുന്നവരായാലും, AI-യിൽ നിന്ന് പ്രയോജനം നേടണം."),
    ("Amharic", "ሰዎች የሚናገሩት ቋንቋ ምንም ይሁን ምን ከ AI ተጠቃሚ መሆን አለባቸው።"),
]
# colours of the tokenizer page, in the order it cycles through them
PALETTE = ["D2C4EE", "C5E8C7", "F9DCAD", "F4B5B5", "B9DCE9"]
# macOS system fonts, close to the tokenizer page's sans-serif look (font files, so fontspec finds them)
FONTS = {"latin": "{Helvetica Neue}",
         "malayalam": "[Script=Malayalam, Path=/System/Library/Fonts/Supplemental/]{Malayalam Sangam MN.ttc}",
         "amharic": "[Script=Ethiopic, Path=/System/Library/Fonts/Supplemental/]{KefaIII.ttf}"}


def segments(text: str, enc) -> list[tuple[str, int]]:
    """Split ``text`` into (string, number of tokens) units: one token, or one character that several tokens share
    (a token boundary falls inside the character's UTF-8 bytes)."""
    toks = [enc.decode_single_token_bytes(t) for t in enc.encode(text)]
    out, buf, n = [], b"", 0
    for t in toks:
        buf += t
        n += 1
        try:
            s = buf.decode("utf-8")
        except UnicodeDecodeError:
            continue
        out.append((s, n))
        buf, n = b"", 0
    assert not buf
    return out


def tex_escape(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#").replace(" ", r"\ ")


def build_tex(enc) -> tuple[str, dict]:
    parts, counts = [], {}
    for i, (lang, text) in enumerate(SENTENCES):
        segs = segments(text, enc)
        ntok = sum(n for _, n in segs)
        counts[lang] = ntok
        own = r"\latin" if lang == "English" else "\\" + lang.lower()
        k, boxes = 0, []
        for s, n in segs:
            if boxes and s.startswith(" "):
                boxes.append(r"\allowbreak")         # lines break only between words, as on the tokenizer page
            f = r"\latin" if s.isascii() else own        # Latin pieces (", AI", "-") in the Latin font, as on the page
            body = f + "{}" + tex_escape(s)
            if n == 1:
                boxes.append(rf"\tok{{tc{k % 5}}}{{{body}}}")
            else:
                rules = "".join(rf"\textcolor{{tc{(k + j) % 5}}}{{\rule[-6pt]{{\dimexpr\tokw/{n}\relax}}{{20pt}}}}" for j in range(n))
                boxes.append(rf"\sharedtok{{{rules}}}{{{body}}}")
            k += n
        if i:
            parts.append(r"\par\vspace{16pt}{\color{rule}\rule{\linewidth}{0.6pt}}\par\vspace{12pt}")
        parts.append(
            rf"{{\latin\bfseries\fontsize{{22}}{{26}}\selectfont {lang}}}\par\vspace{{10pt}}" "\n"
            rf"{{\latin\begin{{tabular}}{{@{{}}p{{72pt}}l@{{}}}}\fontsize{{15}}{{18}}\selectfont Tokens & \fontsize{{15}}{{18}}\selectfont Characters\\[3pt]"
            rf"\fontsize{{30}}{{34}}\selectfont {ntok} & \fontsize{{30}}{{34}}\selectfont {len(text)}\end{{tabular}}}}\par\vspace{{12pt}}" "\n"
            rf"\panel{{{'%' + chr(10) + ('%' + chr(10)).join(boxes)}}}")
    colors = "\n".join(rf"\definecolor{{tc{j}}}{{HTML}}{{{c}}}" for j, c in enumerate(PALETTE))
    tex = r"""\documentclass[border=4pt]{standalone}
\usepackage{fontspec}
\usepackage{xcolor}
\usepackage{tikz}
\newfontfamily\latin LATIN
\newfontfamily\malayalam MALAYALAM
\newfontfamily\amharic AMHARIC
\definecolor{ink}{HTML}{414141}
\definecolor{panel}{HTML}{F8F8F8}
\definecolor{rule}{HTML}{E5E5E5}
COLORS
\setlength{\fboxsep}{0pt}
\newcommand{\tokstrut}{\rule[-6pt]{0pt}{20pt}}
% one token: a coloured box around its text
\newcommand{\tok}[2]{\colorbox{#1}{\tokstrut\color{ink}#2}}
% one character shared by several tokens: drawn once, over one coloured rule per token (#1), at least 1.35em wide
\newlength\tokw
\newcommand{\sharedtok}[2]{\settowidth\tokw{#2}\ifdim\tokw<1.35em\setlength\tokw{1.35em}\fi
  \rlap{#1}\makebox[\tokw]{\tokstrut\color{ink}#2}}
\newcommand{\panel}[1]{\par\noindent\begin{tikzpicture}\node[fill=panel, rounded corners=7pt, inner sep=12pt,
  text width=\dimexpr\linewidth-24pt\relax, align=left]{\fontsize{14}{24}\selectfont\raggedright #1};\end{tikzpicture}}
\begin{document}
\begin{minipage}{640pt}
BODY
\end{minipage}
\end{document}
"""
    tex = (tex.replace("LATIN", FONTS["latin"]).replace("MALAYALAM", FONTS["malayalam"])
           .replace("AMHARIC", FONTS["amharic"]).replace("COLORS", colors).replace("BODY", "\n".join(parts)))
    return tex, counts


def main(out: str):
    enc = tiktoken.get_encoding("o200k_base")
    tex, counts = build_tex(enc)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "fig.tex").write_text(tex)
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"], cwd=d,
                           capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:]); sys.exit("xelatex failed")
        shutil.copy(Path(d) / "fig.pdf", out)
    print("wrote", out, counts)


if __name__ == "__main__":
    main(sys.argv[1])
