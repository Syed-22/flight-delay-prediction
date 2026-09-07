"""Static checks for report/main.tex, covering the faults that stop a compile.

Run from the project root, after flatten.py:
    python .claude/skills/flight-report/assets/lint_report.py

There is usually no LaTeX toolchain on this machine, so this stands in for a
trial build. Exit code 1 means do not hand the report over.
"""
import re
import sys
from collections import Counter
from pathlib import Path

doc = Path("report/main.tex").read_text(encoding="utf-8")
lines = doc.split("\n")
problems = []


def strip_comments(text: str) -> str:
    """Remove comments, keeping escaped percent signs."""
    out = []
    for ln in text.split("\n"):
        i, esc = None, False
        for k, ch in enumerate(ln):
            if ch == "\\":
                esc = not esc
                continue
            if ch == "%" and not esc:
                i = k
                break
            esc = False
        out.append(ln if i is None else ln[:i])
    return "\n".join(out)


body = strip_comments(doc)

# 1. environments balance, per name
begins = Counter(re.findall(r"\\begin\{([^}]+)\}", body))
ends = Counter(re.findall(r"\\end\{([^}]+)\}", body))
for env in set(begins) | set(ends):
    if begins[env] != ends[env]:
        problems.append(f"environment {env!r}: {begins[env]} begin vs {ends[env]} end")

# 2. document environment exactly once
if begins["document"] != 1 or ends["document"] != 1:
    problems.append("document environment must appear exactly once")

# 3. line break followed by a non-length bracket
for m in re.finditer(r"\\\\\s*\[\s*[^0-9.]", body):
    problems.append(f"line {body[:m.start()].count(chr(10)) + 1}: "
                    r"\\ followed by a non-length bracket")

# 4. inline math delimiters balance
if body.count("$") % 2:
    problems.append("odd number of $ - unbalanced inline math")

# 5. unescaped specials in running text. Arguments that are never typeset -
# citation keys, labels, file names - legitimately contain underscores, so they
# are removed before the check rather than reported as faults.
text_only = re.sub(r"\$[^$]*\$", "", body)
text_only = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", text_only, flags=re.S)
text_only = re.sub(r"\\(cite|ref|label|bibitem|includegraphics|graphicspath|input)"
                   r"(\[[^]]*\])?\{[^}]*\}", "", text_only)
text_only = re.sub(r"\\texttt\{[^}]*\}", "", text_only)
for ch, name in [("_", "underscore"), ("#", "hash"), ("&", "ampersand")]:
    for m in re.finditer(r"(?<!\\)" + re.escape(ch), text_only):
        ln = text_only[:m.start()].count("\n") + 1
        problems.append(f"unescaped {name} near text line {ln}")

# 6. bare percent sign used as a unit (would comment out the rest of the line)
for i, ln in enumerate(lines, 1):
    for m in re.finditer(r"(?<!\\)%", ln):
        before = ln[:m.start()].rstrip()
        if before and before[-1].isdigit():
            problems.append(f"line {i}: digit followed by an unescaped % ")

# 7. citations resolve to bibitems
cited = set()
for m in re.findall(r"\\cite\{([^}]*)\}", body):
    cited |= {k.strip() for k in m.split(",")}
defined = set(re.findall(r"\\bibitem\{([^}]+)\}", body))
if cited - defined:
    problems.append(f"undefined citations: {sorted(cited - defined)}")

# 8. references resolve to labels
refs = set(re.findall(r"\\ref\{([^}]+)\}", body))
labels = set(re.findall(r"\\label\{([^}]+)\}", body))
if refs - labels:
    problems.append(f"undefined references: {sorted(refs - labels)}")

# 9. every included graphic exists
for g in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", body):
    if not (Path("report/figures") / g).exists():
        problems.append(f"missing figure file: {g}")

# 10. tabular column counts match the rows
for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", body, re.S):
    cols = len(re.findall(r"[lcr]", m.group(1)))
    for row in m.group(2).split("\\\\"):
        row = re.sub(r"\\(multicolumn|cmidrule)(\[[^]]*\])?(\{[^}]*\})*", "", row)
        if "&" not in row:
            continue
        n = row.count("&") + 1
        if n > cols:
            problems.append(f"tabular row has {n} cells for {cols} columns: "
                            f"{row.strip()[:60]}")

# 11. no em or en dashes anywhere. Single hyphens are fine, including inside
# \cmidrule column specs, so only doubled hyphens are flagged.
for m in re.finditer(r"--", body):
    ln = body[:m.start()].count("\n") + 1
    kind = "em dash" if body[m.start():m.start() + 3] == "---" else "en dash"
    problems.append(f"line {ln}: {kind} - {body[max(0, m.start() - 30):m.start() + 25]!r}")

print(f"checked report/main.tex - {len(lines):,} lines\n")
print(f"environments: {sum(begins.values())} begin / {sum(ends.values())} end")
print(f"citations   : {len(cited)} used, {len(defined)} defined")
print(f"references  : {len(refs)} used, {len(labels)} labels")
print(f"figures     : {len(re.findall(r'includegraphics', body))} included\n")

if problems:
    print(f"{len(problems)} problem(s):")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
print("no blocking problems found")
