"""Check that every plugin in this marketplace follows the marketplace's rules (README.md, "Rules for
every plugin"). Run it before a push; the "marketplace checks" workflow runs it on every push and
pull request.

1. Every task starts with the plugin's version check. Every skill (skills/<skill>/SKILL.md) of every
   plugin the catalogue (.claude-plugin/marketplace.json) lists:
   - carries scripts/plugin_version.py with the code of tools/version-check/plugin_version.py (its
     docstrings and comments may differ) and "<the plugin's name>-version-check" as its AGENT;
   - begins with a "## First, once per task" section (its first ## section) whose first step is the
     version check of tools/version-check/SKILL-step.md, word for word (line breaks may differ),
     and which says what a run with no one to answer does (no update).
   A plugin's agents (agents/*.md) and commands (commands/*.md) name plugin_version.py: they run the
   check too. A plugin with no skill, agent or command has nowhere to run it, which breaks the rule.
2. One version per plugin: its plugin.json gives one, every SKILL.md's metadata.version is the same,
   and a catalogue entry that gives a version gives that one.

    python tools/check_plugins.py [--root <the marketplace's folder>]

Prints what it found for each plugin; exit code 1 when anything breaks a rule, else 0. Standard
library only.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECTION = "## First, once per task"
STEP = re.compile(r"<!-- the step: from here -->\s*(.*?)\s*<!-- the step: to here -->", re.S)
ITEM = re.compile(r"^\s*\d+\.\s")


def words(text: str) -> str:
    return " ".join(text.split())


def code_of(source: str) -> tuple[str, object]:
    """A version check's code, without its docstrings and with its AGENT value masked, and that value."""
    tree = ast.parse(source)
    agent = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                node.body = b[1:]
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "AGENT" for t in node.targets):
            agent = node.value.value if isinstance(node.value, ast.Constant) else ast.dump(node.value)
            node.value = ast.Constant("AGENT")
    return ast.dump(tree), agent


def lines_of(path: Path) -> list:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")


def frontmatter_version(lines: list):
    """metadata.version in a SKILL.md's frontmatter, or None."""
    if not lines or lines[0].strip() != "---":
        return None
    meta = False
    for ln in lines[1:]:
        if ln.strip() == "---":
            break
        if re.match(r"^metadata:\s*$", ln):
            meta = True
        elif meta and re.match(r"^\S", ln):
            meta = False
        elif meta and (m := re.match(r"""^\s+version:\s*["']?([^"'\s]+)["']?\s*$""", ln)):
            return m.group(1)
    return None


def first_section(lines: list) -> tuple:
    """(heading, its lines) of the first ## section after the frontmatter, code blocks skipped."""
    i = 0
    if lines and lines[0].strip() == "---":
        i = next((k for k in range(1, len(lines)) if lines[k].strip() == "---"), len(lines)) + 1
    fence, head, start = False, None, 0
    for k in range(i, len(lines)):
        if lines[k].lstrip().startswith("```"):
            fence = not fence
        elif not fence and lines[k].startswith("## "):
            if head is not None:
                return head, lines[start:k]
            head, start = lines[k].strip(), k + 1
    return head, (lines[start:] if head is not None else [])


def check_skill(skill: Path, name: str, version, kit_code: str, step: str) -> list:
    problems = []
    md = skill / "SKILL.md"
    lines = lines_of(md)
    v = frontmatter_version(lines)
    if v != version:
        problems.append(f"{md.name}: metadata.version is {v}, plugin.json's {version}")
    head, sec = first_section(lines)
    text = "\n".join(sec)
    if head != SECTION:
        problems.append(f"{md.name}: its first section is {head!r}, not {SECTION!r} (the version check comes first)")
    elif ITEM.sub("", step, count=1) not in words(text):          # (its number: below)
        problems.append(f"{md.name}: the {SECTION!r} section lacks the version check of "
                        "tools/version-check/SKILL-step.md, word for word")
    else:
        k = next((i for i, ln in enumerate(sec) if ITEM.match(ln)), len(sec))
        if not words("\n".join(sec[k:])).startswith(step):
            first = words(sec[k])[:60] if k < len(sec) else "none"
            problems.append(f"{md.name}: the version check is not the section's first step (that is {first!r})")
        if not (re.search(r"unattended", text, re.I) and re.search(r"\bno update\b", text, re.I)):
            problems.append(f"{md.name}: the {SECTION!r} section does not say that a run with no one to "
                            "answer (unattended) makes no update")
    script = skill / "scripts" / "plugin_version.py"
    if not script.is_file():
        problems.append("scripts/plugin_version.py is missing (copy tools/version-check/plugin_version.py)")
    else:
        try:
            code, agent = code_of(script.read_text(encoding="utf-8"))
        except SyntaxError as e:
            problems.append(f"scripts/plugin_version.py does not parse: {e}")
        else:
            if code != kit_code:
                problems.append("scripts/plugin_version.py: its code is not tools/version-check/plugin_version.py's "
                                "(only docstrings, comments and AGENT may differ)")
            if agent != f"{name}-version-check":
                problems.append(f"scripts/plugin_version.py: AGENT is {agent!r}, not {name + '-version-check'!r}")
    return [f"skills/{skill.name}/{p}" for p in problems]


def check_plugin(root: Path, entry: dict, kit_code: str, step: str) -> tuple:
    """(what was found, the problems) for one catalogue entry."""
    name, src = entry.get("name"), entry.get("source")
    if not isinstance(src, str) or not src.startswith("./"):
        return "", [f"its source ({json.dumps(src)}) is not in this repository: it cannot be checked here"]
    folder = (root / src).resolve()
    pj = folder / ".claude-plugin" / "plugin.json"
    if not pj.is_file():
        return "", [f"{src}/.claude-plugin/plugin.json is missing"]
    plugin = json.loads(pj.read_text(encoding="utf-8"))
    version, problems = plugin.get("version"), []
    if plugin.get("name") != name:
        problems.append(f"plugin.json names it {plugin.get('name')!r}, the catalogue {name!r}")
    if not version:
        problems.append("plugin.json gives no version")
    if entry.get("version") and entry["version"] != version:
        problems.append(f"the catalogue gives version {entry['version']}, plugin.json {version}")
    skills = sorted(p.parent for p in folder.glob("skills/*/SKILL.md"))
    runners = sorted(folder.glob("agents/*.md")) + sorted(folder.glob("commands/*.md"))
    if not skills and not runners:
        problems.append("it has no skill, agent or command to run the version check in")
    for s in skills:
        problems += check_skill(s, name, version, kit_code, step)
    for r in runners:
        if "plugin_version.py" not in r.read_text(encoding="utf-8"):
            problems.append(f"{r.relative_to(folder).as_posix()}: does not run the version check (plugin_version.py)")
    found = f"{version}, {len(skills)} skill{'s' * (len(skills) != 1)}" + (f", {len(runners)} agents/commands" if runners else "")
    return found, problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check that every plugin in this marketplace follows its rules.")
    ap.add_argument("--root", default=str(ROOT), help="the marketplace's folder (default: this repository)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    kit = root / "tools" / "version-check"
    catalogue = json.loads((root / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    kit_code, kit_agent = code_of((kit / "plugin_version.py").read_text(encoding="utf-8"))
    m = STEP.search((kit / "SKILL-step.md").read_text(encoding="utf-8"))
    if not m or kit_agent != "<plugin>-version-check":
        print("tools/version-check is broken: SKILL-step.md has no marked step, or plugin_version.py's AGENT "
              "is not \"<plugin>-version-check\"")
        return 1
    step = words(m.group(1))
    bad, listed = 0, set()
    for entry in catalogue.get("plugins") or []:
        listed.add(str(entry.get("source", "")).removeprefix("./").rstrip("/"))
        found, problems = check_plugin(root, entry, kit_code, step)
        print(f"{entry.get('name')} {found}: " + ("follows the rules" if not problems else f"{len(problems)} problems"))
        for p in problems:
            print(f"  - {p}")
        bad += bool(problems)
    for d in sorted((root / "plugins").glob("*/.claude-plugin/plugin.json")):
        rel = d.parent.parent.relative_to(root).as_posix()
        if rel not in listed:
            print(f"(not in the catalogue, not checked: {rel})")
    n = len(catalogue.get("plugins") or [])
    print(f"\n{bad} of {n} plugins break the marketplace's rules" if bad else
          f"\nall {n} plugins follow the marketplace's rules")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
