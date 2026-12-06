# The version check at the start of every task

A rule of this marketplace (README, "Rules for every plugin"): every skill of every plugin begins its
SKILL.md with the section below, as its first `##` section, and the version check is its first step,
word for word as it stands between the two markers (line breaks may differ; the markers stay out of
SKILL.md). The opening sentence and any steps after the first are the plugin's own: a question to ask
once per task, a check of what is installed. The section also says what a run with no one to answer
does: no update. The skill carries `scripts/plugin_version.py`, a copy of `plugin_version.py` here
with `<plugin>` in its `AGENT` set to the plugin's name. A plugin's agents and commands run the same
check before their task. `tools/check_plugins.py` checks all of it.

---

## First, once per task

Do these before anything else in a task the user gives you, and only once for the whole task: a
request for several things gets one check, never one per thing. A follow-up on the same work is the
same task.

<!-- the step: from here -->
1. **Is the plugin the newest version?** Run `python scripts/plugin_version.py` (Setup says
   where the scripts are). Its line starts with the status:
   - `behind`: a newer version is in the marketplace. Recommend updating and ask the user, with
     both versions ("<newest> of the plugin is out, you have <installed>: update it first?").
     Yes: run `python scripts/plugin_version.py --update`, then read the SKILL.md it names and do
     the whole task with that version and its scripts folder (this section is then done: do not
     run it again). No, or the update fails: do the task with the installed version.
   - `updated`: the plugin was updated after this conversation loaded it. Do the task with the
     new copy it names (its SKILL.md and scripts folder), without asking.
   - `up-to-date`, or `unknown` (offline, a development copy): go on, and say nothing about it.
<!-- the step: to here -->
2. (the plugin's own steps, if it has any)

With no one to answer (an unattended or scheduled run): no update; say what was skipped.
