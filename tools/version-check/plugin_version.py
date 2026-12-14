"""Is this plugin the newest version? Check it, and update it when the user says yes.

    python scripts/plugin_version.py             # check (changes nothing)
    python scripts/plugin_version.py --update    # update the installed plugin (only on the user's word)

The check compares the version Claude Code has installed (its installed_plugins.json) with the
newest one in the marketplace the plugin was installed from: the marketplace's catalogue and the
plugin's plugin.json, two small files read from GitHub (read-only; nothing about the user or their
songs is sent), or from the marketplace's own folder when it is a local one. With GitHub out of
reach it reads the marketplace's copy on this computer, as of its last refresh. It prints one line
to act on, then the same as JSON. The line starts with the status:

  behind      a newer version is in the marketplace: recommend the update and ask the user
  up-to-date  the installed version is the newest
  updated     the plugin was updated after this conversation loaded it: do the task with the new
              copy (the line names its SKILL.md and scripts folder)
  unknown     could not tell (offline with no local copy, a copy not installed from a
              marketplace, a source this cannot read): go on with the installed version

--update runs Claude Code's own commands, `claude plugin marketplace update <marketplace>` and
`claude plugin update <plugin>@<marketplace> --scope <scope>`, reads installed_plugins.json again
and names the new copy's SKILL.md and scripts folder (Claude Code itself loads the new version at
its next start). It never accepts a command a marketplace declares (no --yes): an update that needs
one is left to the user. Exit code 0 when the installed plugin is the newest afterwards, else 1.
Standard library only.

This is the marketplace's copy (tools/version-check). Every skill of every plugin carries it as
scripts/plugin_version.py, with <plugin> in AGENT set to the plugin's name and its code unchanged:
tools/check_plugins.py checks that.
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <plugin>/skills/<skill>/scripts
PLUGIN_ROOT = HERE.parents[2]
SKILL = HERE.parent.name
TIMEOUT_S = 6.0
AGENT = "<plugin>-version-check"     # the reads' User-Agent: nothing about the user (<plugin>: its name)
GITHUB = re.compile(r"^(?:https?://|ssh://)?(?:git@)?(?:www\.)?github\.com[:/]+([\w.-]+)/([\w.-]+?)(?:\.git)?/*$", re.I)


def vkey(v) -> tuple:
    """A version to compare by: 1.4.10 comes after 1.4.9, 1.4 is 1.4.0, and a pre-release
    (1.5.0-beta) comes before its release."""
    s = str(v or "").strip().lstrip("vV").split("+")[0]
    core, _, pre = s.partition("-")
    nums = [int(m.group()) if (m := re.match(r"\d+", p)) else 0 for p in core.split(".")]
    while len(nums) > 1 and nums[-1] == 0:
        nums.pop()
    tag = tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre.split(".")) if pre else ()
    return tuple(nums), 0 if pre else 1, tag


def newer(a, b) -> bool:
    """Is version a newer than version b?"""
    return vkey(a) > vkey(b)


def is_version(v) -> bool:
    return bool(re.match(r"[vV]?\d", str(v or "").strip()))


def read_json(path) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def locate(root) -> dict | None:
    """Where an installed copy sits: <plugins>/cache/<marketplace>/<plugin>/<version>. None for any
    other copy (a development folder loaded with --plugin-dir, a copy of the scripts)."""
    up = Path(root).resolve().parents
    if len(up) < 4 or up[2].name.lower() != "cache":
        return None
    return {"plugin": up[0].name, "marketplace": up[1].name, "plugins_dir": up[3]}


def _same(a, b) -> bool:
    try:
        return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))
    except (OSError, TypeError, ValueError):
        return False


def registry_entry(plugins_dir, key: str, root=None, scope: str | None = None) -> dict | None:
    """The plugin's entry in installed_plugins.json, in the scope of the copy at `root` (else
    user-wide), the newest if there are several."""
    data = read_json(Path(plugins_dir) / "installed_plugins.json") or {}
    entries = (data.get("plugins") or {}).get(key) or []
    if isinstance(entries, dict):              # (an older layout: one entry, no list)
        entries = [entries]
    entries = [e for e in entries if isinstance(e, dict)]
    if not entries:
        return None
    if scope is None:
        here = next((e for e in entries if root is not None and _same(e.get("installPath"), root)), None)
        scope = (here or {}).get("scope") or "user"
    pick = [e for e in entries if (e.get("scope") or "user") == scope] or entries
    return max(pick, key=lambda e: vkey(e.get("version")))


def github_repo(source) -> tuple[str, str, str] | None:
    """(owner, repo, ref) of a source on GitHub: {"source": "github", "repo": "owner/repo"} or a git
    URL on github.com. None for any other source."""
    if not isinstance(source, dict):
        return None
    kind = source.get("source")
    if kind == "github" and str(source.get("repo", "")).strip().count("/") == 1:
        owner, repo = str(source["repo"]).strip().split("/")
    elif kind in ("git", "url", "git-subdir") and isinstance(source.get("url"), str):
        m = GITHUB.match(source["url"].strip())
        if not m:
            return None
        owner, repo = m.groups()
    else:
        return None
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    return owner, repo, str(source.get("sha") or source.get("ref") or "HEAD")


def raw_url(owner: str, repo: str, ref: str, path: str) -> str:
    q = urllib.parse.quote
    return f"https://raw.githubusercontent.com/{q(owner)}/{q(repo)}/{q(ref, safe='/')}/{q(path.strip('/'), safe='/')}"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return r.read(1 << 20)


def _entry(catalogue: dict | None, plugin: str) -> dict | None:
    return next((p for p in (catalogue or {}).get("plugins") or []
                 if isinstance(p, dict) and p.get("name") == plugin), None)


def _plugin_json_path(catalogue: dict, src: str) -> str | None:
    """Where a plugin with a relative source keeps its plugin.json inside the marketplace."""
    root = (catalogue.get("metadata") or {}).get("pluginRoot") or ""
    if src.startswith(("./", "../")) or not root:
        root = "."
    path = posixpath.normpath(posixpath.join(root, src, ".claude-plugin", "plugin.json"))
    return None if path.startswith(("..", "/")) else path


def _entry_version(catalogue: dict, entry: dict, read, fetch) -> str | None:
    """A catalogue entry's version: its plugin's plugin.json, else the version the entry gives.
    `read(path)` reads a file of the marketplace; `fetch` reads a URL (None: only local files)."""
    src, pj = entry.get("source"), None
    if isinstance(src, str):
        path = _plugin_json_path(catalogue, src)
        pj = read(path) if path else None
    elif fetch is not None and (gh := github_repo(src)):
        sub = str(src.get("path") or "").strip("/")
        pj = json.loads(fetch(raw_url(*gh, posixpath.join(sub, ".claude-plugin", "plugin.json") if sub
                                      else ".claude-plugin/plugin.json")))
    v = pj.get("version") if isinstance(pj, dict) else None
    return v or entry.get("version")


def latest_version(mkt: dict, plugin: str, fetch) -> tuple[str | None, str | None, str]:
    """The newest version of `plugin` in a marketplace: (version, where it was read, why not; with the
    marketplace's copy on this computer, why GitHub was not read, "" when its source is not GitHub)."""
    source = mkt.get("source") or {}
    why = "the marketplace's source is not one this can read"
    gh = github_repo(source)
    if gh:
        try:
            cat = json.loads(fetch(raw_url(*gh, ".claude-plugin/marketplace.json")))
            entry = _entry(cat, plugin)
            if entry is None:
                return None, None, f"{plugin} is not in the marketplace's catalogue on GitHub"
            v = _entry_version(cat, entry, lambda p: json.loads(fetch(raw_url(*gh, p))), fetch)
            if v:
                return v, "github", ""
            why = "the marketplace on GitHub gives no version for the plugin"
        except Exception as e:      # (a dropped or garbled answer too: an http.client error once stopped the check)
            why = f"GitHub could not be reached ({type(e).__name__})"
    local = source.get("source") == "directory" and source.get("path")
    folder = Path(local) if local else (Path(mkt["installLocation"]) if mkt.get("installLocation") else None)
    if folder is not None:
        cat = read_json(folder / ".claude-plugin" / "marketplace.json")
        entry = _entry(cat, plugin)
        if entry is not None:
            v = _entry_version(cat, entry, lambda p: read_json(folder / p), None)
            if v:
                return v, ("directory" if local else "local"), (why if gh else "")
    return None, None, why


def decide(installed, latest, running) -> str:
    if not is_version(installed) or not is_version(latest):
        return "unknown"
    if newer(latest, installed):
        return "behind"
    if is_version(running) and newer(installed, running):
        return "updated"
    return "up-to-date"


def check(root=None, fetch=None) -> dict:
    """What the plugin at `root` (this one) is, what is installed and what is newest."""
    root = Path(root or PLUGIN_ROOT).resolve()
    own = read_json(root / ".claude-plugin" / "plugin.json") or {}
    info = {"status": "unknown", "plugin": own.get("name"), "marketplace": None, "running": own.get("version"),
            "installed": None, "latest": None, "latest_from": None, "scope": None}
    where = locate(root)
    if where is None:
        info["reason"] = f"this copy is not one installed from a marketplace: {root}"
        return info
    key = f"{where['plugin']}@{where['marketplace']}"
    info.update(plugin=where["plugin"], marketplace=where["marketplace"], plugins_dir=str(where["plugins_dir"]))
    entry = registry_entry(where["plugins_dir"], key, root)
    if entry is None:
        info["reason"] = f"{key} is not in Claude Code's list of installed plugins"
        return info
    installed, path = entry.get("version"), entry.get("installPath")
    if not is_version(installed) and path:
        installed = (read_json(Path(path) / ".claude-plugin" / "plugin.json") or {}).get("version")
    info.update(installed=installed, scope=entry.get("scope") or "user", install_path=path,
                project=entry.get("projectPath"))
    if path:
        skill = Path(path) / "skills" / SKILL
        info.update(skill_md=str(skill / "SKILL.md"), scripts=str(skill / "scripts"))
    mkt = (read_json(where["plugins_dir"] / "known_marketplaces.json") or {}).get(where["marketplace"]) or {}
    latest, source, why = latest_version(mkt, where["plugin"], fetch or _fetch)
    info.update(latest=latest, latest_from=source)
    if source == "local":
        info["local_copy_from"] = mkt.get("lastUpdated")
        info["local_because"] = why                 # (why not GitHub; "" when the marketplace is not on GitHub)
    info["status"] = decide(installed, latest, info["running"])
    if info["status"] == "unknown":
        info["reason"] = why or "no version number to compare"
    return info


def message(info: dict) -> str:
    """The line to act on."""
    p, s = info.get("plugin") or "the plugin", info["status"]
    where = f"the {info.get('marketplace')} marketplace"
    if info.get("latest_from") == "local":          # (not "GitHub was out of reach" for a marketplace elsewhere)
        because = info.get("local_because", "GitHub could not be reached")
        where += (f" (its copy on this computer, from {info.get('local_copy_from') or 'its last refresh'}"
                  + (f": {because}" if because else "") + ")")
    if s == "behind":
        return (f"behind: {p} {info['installed']} is installed and {info['latest']} is the newest in {where}. "
                f"Recommend the update and ask the user; on yes run: python \"{HERE / 'plugin_version.py'}\" --update")
    if s == "updated":
        return (f"updated: {p} {info['installed']} is installed (the newest), but this conversation loaded "
                f"{info['running']}. Do the task with {info['installed']}, without asking: read {info.get('skill_md')} "
                f"(its \"First, once per task\" part is done) and run the scripts in {info.get('scripts')}.")
    if s == "up-to-date":
        if is_version(info.get("latest")) and newer(info["installed"], info["latest"]):   # (not "the newest": a marketplace behind this copy)
            return f"up-to-date: {p} {info['installed']} is installed, newer than {info['latest']}, the newest in {where}."
        return f"up-to-date: {p} {info['installed']} is installed, the newest in {where}."
    return f"unknown: could not tell whether a newer {p} is out ({info.get('reason')}). Go on with the installed version."


def find_cli() -> str | None:
    """Claude Code's command line: the one running this conversation (CLAUDE_CODE_EXECPATH), else
    `claude` on the PATH or in its usual install folders."""
    p = os.environ.get("CLAUDE_CODE_EXECPATH")
    if p and Path(p).is_file() and Path(p).name.lower().startswith("claude"):
        return p
    p = shutil.which("claude")
    if p:
        return p
    for folder in (Path.home() / ".local" / "bin", Path.home() / ".claude" / "local"):
        for name in ("claude.exe", "claude"):
            if (folder / name).is_file():
                return str(folder / name)
    return None


def _run(cmd: list[str], cwd=None) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        return -1, f"{type(e).__name__}: {e}"
    return r.returncode, (r.stdout or "") + "\n" + (r.stderr or "")


def update(info: dict, run=None, cli: str | None = None) -> tuple[bool, list[str], dict]:
    """Update the installed plugin with Claude Code's own commands: (newest afterwards, lines to
    print, the new copy). `cli` "" means no command line was found."""
    if info["status"] in ("up-to-date", "updated"):
        return True, ["nothing to update. " + message(info)], {}
    if not info.get("plugins_dir") or not info.get("installed"):
        return False, ["not updated: " + message(info)], {}
    key, scope = f"{info['plugin']}@{info['marketplace']}", info.get("scope") or "user"
    steps = [["plugin", "marketplace", "update", info["marketplace"]], ["plugin", "update", key, "--scope", scope]]
    by_hand = "\n".join("  claude " + " ".join(s) for s in steps)
    cli = find_cli() if cli is None else cli
    if not cli:
        return False, ["not updated: Claude Code's command line was not found. The user can update the plugin "
                       "in Claude Code (/plugin, then the plugin, then Update) or in a terminal:", by_hand], {}
    project = info.get("project")
    cwd = project if scope in ("project", "local") and project and Path(project).is_dir() else None
    lines = []
    for s in steps:
        code, out = (run or _run)([cli, *s], cwd)
        last = next((x.strip() for x in reversed(out.splitlines()) if x.strip()), "")
        lines.append(f"claude {' '.join(s)}: exit {code}" + (f" ({last})" if last else ""))
    entry = registry_entry(info["plugins_dir"], key, scope=scope) or {}
    now, target = entry.get("version"), info.get("latest")
    if is_version(now) and (not newer(target, now) if is_version(target) else newer(now, info["installed"])):
        skill = Path(entry.get("installPath") or "") / "skills" / SKILL
        new = {"version": now, "skill_md": str(skill / "SKILL.md"), "scripts": str(skill / "scripts")}
        lines.append(f"updated: {info['plugin']} {info['installed']} -> {now}. Do the rest of the task with {now}: "
                     f"read {new['skill_md']} (its \"First, once per task\" part is done) and run the scripts in "
                     f"{new['scripts']}. Claude Code itself loads {now} at its next start.")
        return True, lines, new
    lines.append(f"not updated: {info['plugin']} is still {now or info['installed']}. Tell the user, and go on with "
                 f"the installed version. They can update it themselves (/plugin in Claude Code) or in a terminal:")
    lines.append(by_hand)
    return False, lines, {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Is this plugin the newest version? Check it (changes nothing), "
                                             "or update it when the user says yes.")
    ap.add_argument("--update", action="store_true",
                    help="update the installed plugin to the newest version (only on the user's word)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        info = check()
    except Exception as e:                          # (any fault: an unknown, never a traceback)
        info = {"status": "unknown", "plugin": None, "reason": f"the check failed: {type(e).__name__}: {e}"}
    if args.update:
        ok, lines, new = update(info)
        print("\n".join(lines))
        print(json.dumps({"updated": bool(new), "newest": ok, **new}, ensure_ascii=True))
        return 0 if ok else 1
    print(message(info))
    print(json.dumps(info, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
