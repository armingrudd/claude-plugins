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
```

`/plugin` inside a session lists everything in the marketplace. To get a newer version,
refresh the marketplace, then update the plugin, and restart Claude:

```
claude plugin marketplace update armingrudd
claude plugin update beat-saber-mapper@armingrudd
```

beat-saber-mapper also checks for a newer version at the start of each task and, if you say
yes, does this update for you.

## Plugins

| Plugin | What it does |
| --- | --- |
| [beat-saber-mapper](plugins/beat-saber-mapper) | Makes Beat Saber custom songs and levels: a whole song from an audio file, the missing levels of a song you already have, merging duplicate maps of a song, putting your own copy of the audio under a downloaded map, evening out levels that are too alike, checking levels (timing against the music too) and fixing them, and a 3D preview that marks every problem, inside Claude. |

## Layout

```
.claude-plugin/marketplace.json   the marketplace: lists every plugin and where it lives
plugins/<name>/                   one plugin each, with its own .claude-plugin/plugin.json and README
.github/workflows/                checks and evals, one set per plugin
```

## License

MIT, unless a plugin's own folder says otherwise.
