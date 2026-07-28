#!/usr/bin/env python3
"""
style_check.py - measure machine-cadence indicators in the thesis chapters.

Run from the project root:
    python style_check.py "thesis chapters"

Reports, per chapter:
  * sentence-length mean / sd, and the share of short and long sentences
  * counts of the antithesis constructions ("rather than", "X, not Y")
  * em-dash and semicolon density per 1000 words
  * how many paragraphs close on a summary-cue sentence

Targets (normal academic prose):
  mean 20-25 words | short(<12) 20-30% | long(>35) around 10%
  em dash under ~5 per 1000 words

The point of this script is to make the style pass measurable and repeatable, so
progress survives across sessions. Re-run it after each chapter and log the
numbers in PROJECT_STATE.
"""
import re
import sys
import glob
import os
import statistics as st

CHAPTERS = ["0abstract", "1introduction", "2litReview", "3myChapter",
            "4anotherChapter", "5summaryAndConclusions", "appendix"]

CUE = re.compile(
    r"^(This|That|These|The result|The consequence|The effect|The lesson|"
    r"The mechanism|The point|It is|What |Reporting |Taken together)", re.I)


def strip_tex(t: str) -> str:
    # Strip comments, but not escaped percent signs: "\%" is a literal percent
    # in the text, and treating it as a comment marker silently deletes the rest
    # of the line, including sentence-ending periods.
    t = re.sub(r"(?<!\\)%.*", "", t)
    # Strip float/math environments only. enumerate/itemize are NOT stripped:
    # objectives, conclusions and future-work items are prose the reader reads,
    # and excluding them hid ~40 sentences of Chapter 5 from every measurement.
    t = re.sub(r"\\begin\{(equation|align|table|figure|tabular)\*?\}"
               r".*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})?", " ", t)
    t = re.sub(r"[${}\\~]", " ", t)
    return re.sub(r"\s+", " ", t)


def sentences(text: str):
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3]


def analyse(path: str) -> dict | None:
    raw = open(path, encoding="utf-8").read()
    clean = strip_tex(raw)
    sents = sentences(clean)
    if not sents:
        return None
    lens = [len(s.split()) for s in sents]
    words = len(clean.split()) or 1

    paras = [p for p in re.split(r"\n\s*\n", raw)
             if p.strip() and not p.strip().startswith(
                 ("\\begin", "\\end", "\\item", "%", "\\section",
                  "\\subsection", "\\label", "\\caption"))]
    cue_hits = cue_total = 0
    for p in paras:
        ps = sentences(strip_tex(p))
        if len(ps) < 2:
            continue
        cue_total += 1
        if CUE.match(ps[-1].strip()):
            cue_hits += 1

    return {
        "n": len(lens),
        "mean": st.mean(lens),
        "sd": st.pstdev(lens),
        "short": sum(x < 12 for x in lens) * 100 / len(lens),
        "long": sum(x > 35 for x in lens) * 100 / len(lens),
        "rather_than": len(re.findall(r"rather than", clean, re.I)),
        "x_not_y": len(re.findall(r", not (a|an|the|as) ", clean, re.I)),
        "emdash_1k": raw.count("---") * 1000 / words,
        "semi_1k": clean.count(";") * 1000 / words,
        "cue": (cue_hits * 100 // cue_total) if cue_total else 0,
    }


def main() -> None:
    root = sys.argv[1] if len(sys.argv) > 1 else "thesis chapters"
    print(f"{'chapter':<24}{'sents':>6}{'mean':>7}{'sd':>6}"
          f"{'short%':>8}{'long%':>7}{'rthr':>6}{'X,notY':>8}"
          f"{'dash/1k':>9}{'semi/1k':>9}{'cue%':>6}")
    print("-" * 96)
    for name in CHAPTERS:
        path = os.path.join(root, name + ".tex")
        if not os.path.exists(path):
            continue
        r = analyse(path)
        if not r:
            continue
        print(f"{name:<24}{r['n']:>6}{r['mean']:>7.1f}{r['sd']:>6.1f}"
              f"{r['short']:>8.0f}{r['long']:>7.0f}{r['rather_than']:>6}"
              f"{r['x_not_y']:>8}{r['emdash_1k']:>9.1f}{r['semi_1k']:>9.1f}"
              f"{r['cue']:>6}")
    print("-" * 96)
    print("targets:  mean 20-25 | short 20-30% | long ~10% | dash/1k under 5")


if __name__ == "__main__":
    main()
