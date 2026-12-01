#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""What the docs have to keep true, checked mechanically.

    python3 tools/check_docs.py

- a number in a table row belongs to a named run: every `.txt`, `.log` or `.json`
  a doc names is a capture that exists in `docs/evidence/` on the machine that
  measured it. That directory is not published, so when it is absent the check
  says so and skips this rule rather than passing silently.
- every markdown table is rectangular;
- the Chinese docs do not drift into translated-English phrasing or notebook
  wording ("today", "in this run", "as an aside"), and do not use 词元 for Token;
- no prose paragraph is hard-wrapped onto several lines.

Exits non-zero when a rule is broken.
"""

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = [os.path.join(ROOT, p) for p in
        ("README.md", "README.zh-CN.md", "CONTRIBUTING.md", "CONTRIBUTING.zh-CN.md",
         "CHANGELOG.md", "CHANGELOG.zh-CN.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")))
EVID = os.path.join(ROOT, "docs", "evidence")
BANNED_ZH = ["词元", "哈希", "锚点", "门禁", "探针", "基线", "冷启动", "今天", "本次",
             "顺便", "我们", "这就是为什么", "鲁棒性", "显著性", "显著地", "落地",
             "赋能", "抓手"]
NAME_RE = re.compile(r"`([A-Za-z0-9_.-]+\.(?:log|txt|json))`")
NOT_A_CAPTURE = {"CMakeCache.txt", "CMakeLists.txt", "compile_commands.json",
                 "idf_component.yml", "sdkconfig.defaults", "VERSION",
                 "FLASHING.txt"}

problems = 0


def report(msg):
    global problems
    problems += 1
    print(msg)


have = set(os.listdir(EVID)) if os.path.isdir(EVID) else None
if have is None:
    print("note: docs/evidence/ is not present (it is not published); "
          "skipping the check that named captures exist")

for path in DOCS:
    if not os.path.exists(path):
        report("%s: listed doc is missing" % os.path.relpath(path, ROOT))
        continue
    text = open(path, encoding="utf-8").read()
    lines = text.splitlines()
    rel = os.path.relpath(path, ROOT)

    if have is not None:
        for m in NAME_RE.finditer(text):
            n = m.group(1)
            if n in NOT_A_CAPTURE:
                continue
            if n not in have:
                report("%s: names a capture that does not exist: %s" % (rel, n))

    block, start = [], 0
    for i, ln in enumerate(lines + [""]):
        if ln.startswith("|"):
            if not block:
                start = i + 1
            block.append(ln)
        else:
            if len(block) > 1 and len({b.count("|") for b in block}) != 1:
                report("%s:%d: table row count varies: %s"
                       % (rel, start, [b.count("|") for b in block]))
            block = []

    if rel.endswith(".zh-CN.md"):
        for w in BANNED_ZH:
            c = text.count(w)
            if c:
                report("%s: wording to avoid, %r x%d" % (rel, w, c))

    fenced = [False] * len(lines)
    inside = False
    for i, ln in enumerate(lines):
        if ln.startswith("```"):
            inside = not inside
        fenced[i] = inside
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not ln or not nxt or fenced[i]:
            continue
        if ln.startswith(("#", "|", " ", "```", "-", "*", ">")) or \
           nxt.startswith(("#", "|", " ", "```", "-", "*", ">")):
            continue
        if re.search(r"[:：.。?！)`\]”」\"']\s*$", ln):
            continue
        report("%s:%d: paragraph hard-wrapped: ...%s" % (rel, i + 1, ln[-40:]))

print("checked %d docs; problems: %d" % (len(DOCS), problems))
sys.exit(1 if problems else 0)
