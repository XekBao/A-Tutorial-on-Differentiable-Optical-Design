"""Verify bilingual chapter pairs, navigation, math, examples and expected outputs."""

import doctest
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def math_blocks(body):
    # The first chapter labels the three states in the reader's language.
    return [re.sub(r"\\text\{[^}]*\}", "", m)
            for m in re.findall(r"\$\$.*?\$\$|\$[^$\n]+\$", body, re.S)]


def main():
    folders = (ROOT / "zh-CN", ROOT / "en")
    zh, en = ({p.name for p in d.glob("*.md")} for d in folders)
    require(zh == en and "README.md" in zh, f"Missing translation for {zh ^ en}")
    require(len(zh) > 1, "No chapters found")
    landing = (ROOT / "README.md").read_text(encoding="utf8")
    totals = [0, 0]
    indexes = [(d / "README.md").read_text(encoding="utf8") for d in folders]
    for name in sorted(zh):
        pair = [d / name for d in folders]
        docs = [p.read_text(encoding="utf8") for p in pair]
        examples = []
        for i, (path, doc) in enumerate(zip(pair, docs)):
            require(f"](../{folders[1-i].name}/{name})" in doc, f"Missing language link in {path}")
            for url in re.findall(r"\]\(([^)]+)\)", doc):
                if "://" not in url:
                    require((path.parent / url.split("#")[0]).exists(), f"{path}: broken link {url}")
            if name == "README.md":
                continue
            require(f"]({path.parent.name}/{name})" in landing, f"Missing bilingual index entry for {path}")
            require(f"]({path.name})" in indexes[i], f"Missing index entry for {path}")
            checks = doctest.DocTestParser().get_examples(doc)
            # Localized exception messages may differ between the two editions.
            examples.append([(re.sub(r'raise ValueError\(".*?"\)', "raise ValueError()", ex.source),
                              ex.want) for ex in checks])
            result = doctest.testfile(str(path), module_relative=False, encoding="utf8")
            require(result.failed == 0 and result.attempted > 0, f"Check failed in {path}")
            totals[i] += result.attempted
        if name != "README.md":
            require(examples[0] == examples[1], f"Example mismatch in {name}")
            require(math_blocks(docs[0]) == math_blocks(docs[1]), f"Formula mismatch in {name}")
    print(f"{len(zh)-1} chapter pairs passed. Chinese: {totals[0]}, English: {totals[1]} examples.")


if __name__ == "__main__":
    main()
