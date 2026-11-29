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

`/plugin` inside a session lists everything in the marketplace. To get newer versions,
run `claude plugin marketplace update armingrudd`.

## Plugins

| Plugin | What it does |
| --- | --- |
| [beat-saber-mapper](plugins/beat-saber-mapper) | Makes Beat Saber custom songs and levels: a whole song from an audio file, the missing levels of a song you already have, merging duplicate maps of a song, checking or fixing levels, and a 3D preview that marks every problem, inside Claude. |

## Layout

```
.claude-plugin/marketplace.json   the marketplace: lists every plugin and where it lives
plugins/<name>/                   one plugin each, with its own .claude-plugin/plugin.json and README
.github/workflows/                checks and evals, one set per plugin
```

## License

MIT, unless a plugin's own folder says otherwise.
