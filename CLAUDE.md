# claude-plugins

A Claude Code plugin marketplace. Before adding or changing a plugin, read README.md, "Rules for
every plugin": every task an agent is given that uses a plugin starts with that plugin's version
check, and each plugin keeps one version number, raised on every release. Copy the check and its
SKILL.md step from `tools/version-check/`. Run `python tools/check_plugins.py` before a push.
