# armingrudd's Claude Code plugins

A [Claude Code](https://claude.com/claude-code) plugin marketplace. Each plugin lives in
its own folder under [`plugins/`](plugins) and has its own README.

## Add the marketplace

```
claude plugin marketplace add armingrudd/claude-plugins
```

or, inside a Claude Code session: `/plugin marketplace add armingrudd/claude-plugins`.

Then install any plugin from it by name, `<plugin>@armingrudd`:

```
claude plugin install beat-saber-mapper@armingrudd
claude plugin install song-remixer@armingrudd
```

`/plugin` inside a session lists everything in the marketplace. To get a newer version,
refresh the marketplace, then update the plugin, and restart Claude:

```
claude plugin marketplace update armingrudd
claude plugin update beat-saber-mapper@armingrudd
```

Every plugin here also checks for a newer version at the start of each task and, if you say
yes, does this update for you (a rule of this marketplace, below).

## Plugins

| Plugin | What it does |
| --- | --- |
| [beat-saber-mapper](plugins/beat-saber-mapper) | Makes Beat Saber custom songs and levels: a whole song from an audio file, the missing levels of a song you already have, merging duplicate maps of a song, putting your own copy of the audio under a downloaded map, evening out levels that are too alike, checking levels (timing against the music too) and fixing them, and a 3D preview that marks every problem, inside Claude. |
| [song-remixer](plugins/song-remixer) | Makes a remix of a song with heavy beats, for Beat Saber and for dancing, from the song's own voice, band, drums and bass: a new form (drops, a peak, a breakdown, a final) at the song's own tempo and key, a heavier kick made from the original's own, the original's balance and depth kept; checked by measurement (the beat on its grid, the voice the original's own samples, harmony, loudness) and delivered as one tagged file with a cover, in the song's own format (MP3, WAV, FLAC or Ogg). |

## Rules for every plugin

Every plugin in this marketplace follows these, the ones still to come too.
[`tools/check_plugins.py`](tools/check_plugins.py) checks them on every push and pull request
(the "marketplace checks" workflow); run `python tools/check_plugins.py` before a push.

1. **Every task starts with the plugin's version check.** Whenever an agent is given a task that
   uses the plugin, it first runs the plugin's version check, once for the whole task. When a newer
   version is in the marketplace, it recommends the update and asks; with a yes it updates the
   plugin and does the task with the new version. With no one to answer (an unattended or
   scheduled run) it makes no update and says so. Each skill carries the check as
   `scripts/plugin_version.py` and begins its SKILL.md with the step that runs it, word for word;
   the plugin's agents and commands run it too. Copy both from
   [`tools/version-check/`](tools/version-check).
2. **One version number per plugin**, raised on every release: the same in its `plugin.json`, in
   every SKILL.md's `metadata.version`, and in the catalogue when the catalogue gives one. The
   version check compares these numbers, so a release that keeps the old one is never offered.

## Layout

```
.claude-plugin/marketplace.json   the marketplace: lists every plugin and where it lives
plugins/<name>/                   one plugin each, with its own .claude-plugin/plugin.json and README
tools/check_plugins.py            checks that every plugin follows the rules above
tools/version-check/              the version check every skill carries, and the SKILL.md step that runs it
.github/workflows/                checks and evals, one set per plugin, and the marketplace's checks
```

## License

MIT, unless a plugin's own folder says otherwise.
