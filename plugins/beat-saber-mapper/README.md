# beat-saber-mapper

A Claude Code plugin (and plain Python scripts) for Beat Saber custom songs:

- **Song from audio only**: give it an `.ogg`/`.egg`/`.mp3`/`.wav`/`.flac` and get a
  complete custom song folder with Easy to Expert+ (or only the levels you ask for), in
  the file format you choose (v2, v3 or v4).
- **Fill in missing levels** of a song you already have, easier and harder ones: a song
  that only has Expert+ gets Easy to Expert, and one that stops at Hard gets Expert and
  Expert+. Each new level is built from the audio and tuned so it rates between the levels
  the song already has. (If you would rather have an easier level that stays close to the
  mapper's original, a second method thins the song's hardest human level instead.)
- **Merge** several maps of the same song into one song: the recordings are
  lined up (even different edits), every level is rated and relabelled in
  order, and your scores move with them.
- **Your own audio under a song**: swap a downloaded map's audio for your own copy of the
  track (bought or ripped). The recordings are lined up piece by piece (another edit, a shifted
  start, a slightly fast rip, a tempo map), every level moves onto your recording, and parts
  your version has that the old one lacked (the album version of a radio edit) are filled at
  each level's own density. A different remix gets new levels that borrow the old mapper's
  favourite phrases. The old audio waits until you have checked the result.
- **Even out a ladder**: when a song's levels are too alike (an Easy that plays like a Hard,
  Hard and Expert the same), human levels are moved to the label they play like or set aside,
  and the gaps are made from the audio, evenly between the levels that stay.
- **Walls for idle stretches**: a long spoken intro or quiet break gets walls on the beat.
- **Check / rate** any level.
- **Fix walls** in human-made levels that cover cubes (e.g. mod-only wall art that the
  unmodded game draws across the lanes).
- **Preview and review** any song's levels in 3D with the music, right inside Claude (or
  any browser), before you play: see below.

## Preview and review

![The preview playing a generated song: picking Expert+ from the level list (each level with its rating and an AI-generated mark), turning effects off in the View menu for the plain review look, and the sabers cutting through the drop](docs/preview.webp)

<sub>A made-up demo track mapped by the plugin; rebuilt with `tools/demo/record_demo.py`.</sub>

`preview.py` shows a song's levels (Standard, and One Saber, No Arrows and Lawless ones if it
has them) flying at you with the song playing: cubes, arcs,
chains, bombs and walls, in the map's own colours, in a scene after the map's environment
(eight families of the plugin's own shapes: square or triangle frame tunnels, crossing
lasers over open space, spiral stairs, ray fans, open sky, a spooky graveyard, a concert
stage) lit by the map's own light show (or, if it has none, by lights that pulse with the hits), with the
game's glow and haze in the lights' colours. The scene fills the window, with the song's cover
and details, the level picker and a player dock floating over it (they fade while it plays). Cubes are glossy and glowing, rise and turn into place as they come and split
with sparks when cut; the sabers are neon tubes with a trail, as in the game. It is built for
judging a level, not only watching it:

- **Problems on the level.** Flow breaks, cubes in walls, two cubes on one spot, bombs on
  a cube, hands swinging into each other, crossed hands, swings blocked by another cube,
  cubes hidden behind a wall or out of reach behind one, and arcs curving through a cube
  are found for every level. The cube pulses yellow as it comes, the timeline marks each
  one, and the review panel lists them (click one, or press N, to jump there).
- **Problems vs. style.** A cube in a wall is wrong in any level. Most of the rest are
  rules human mappers break on purpose, so in a human-made level they show as quiet
  *style notes* (dashed, grey, can be hidden) and only generated levels, which promise the
  strict rules, get them as problems.
- **Sabers.** Both blades swing through every cut like a player's (modelled on real players: the
  blade turns about the hand, from raised to through the cube to along the cut), as hard as the
  beat: a strong hit in the music (or an accent in the map) is smashed, a soft one is a light swing; wound up against the cut,
  speeding into the cube, following through, and brought back in an arc for the next one (a
  down-up stream becomes a pendulum, a reset shows as a loop back). Drawn like the game's (a
  white-hot core in a coloured glow, a ribbon trail), so resets, long reaches and the hands'
  rhythm can be seen, not just guessed from the cubes.
- **Every level's numbers.** Each level button shows the 1-5 rating and its problem count;
  the panel shows cubes per second, the busiest 16/8/4 beats, swings per second, note
  speed and reaction time.
- **Dodging walls.** The view moves like a player's head: it leans left or right out of a
  wall's way or ducks under an overhead one, starting just before the wall arrives and easing
  back after; the hands (and sabers) go with the body. D turns it off.
- **Two levels side by side** at the same moment (⇆ in the level list), to check the
  step between them.
- **For Claude when it reviews levels** (not in the page's menus): each hand's path to its
  next cube, a contact sheet of the next 12 hit moments in one picture, and a loop over a
  stretch, all through the page's `window.preview` and its address.
- Speed 0.25-1, hit sounds on or off (a drum-like kick and snare with a short sword cut on every
  cut, as hard as the cut, panned to its hand and timed on the audio clock; synthesized in the
  page, not taken from the game), a timeline with the level's density, walls and marks; cubes rise
  into their row as they come and flash when cut.
- **Live.** With `--serve` the page reloads itself when the level files change, keeping its
  place, so a regenerated level shows up while you look at it.
- **For Claude too.** The view can be set in the address (`#level=Hard&beat=128&strip=12`)
  and driven from `window.preview`, so Claude can look at its own levels in its browser
  pane, find the weak spots and fix them before you play.

```
python preview.py "<CustomLevels>/<song>" --serve        # http://127.0.0.1:8765/, on this computer only
python preview.py "<CustomLevels>/<song>" --out song.html # one file with the audio packed in
```

Ask Claude *"show me the levels"* after it makes them. In the Claude desktop app it opens
the preview in its own browser pane.

Everything is based on what human mappers do, measured from 826 hand-made levels of 189
songs (official Beat Games maps and custom maps) and their audio.

## How a level is built

1. **Rhythm.** Hits are chosen on the beat grid, bar by bar: beat 1 first, then 3, then 2
   and 4, then half and quarter beats, each only where something really sounds. Easy keeps
   a steady pulse, harder levels add the music's syncopation; loud sections get more hits.
2. **Moves.** Every bar plays a short move: one of the song's own (Claude looks at the
   song's official video and writes a small moves file for it, which stays with your copy
   of the song), general moves for its type of music, or an *idiom*, a 4-hit pattern that
   many human maps share. The plugin ships the method, not moves for particular songs.
   The same look at the video gives the song its **look**: the environment and colours that
   fit it (a graveyard at night for a horror song, warm light for a summer hit). With no
   video, Claude goes by the song's genre, lyrics and artist and the mood in the audio (major
   or minor, energy); without a look file the tool picks one from the audio's mood. The
   colours are checked so the two hands stay easy to tell apart.
3. **Accents.** The strongest beats get both hands at once, swinging the same way on the
   very strongest.
4. **Spots.** Every cube goes on a spot human mappers use for that hand and swing at that
   difficulty: down cuts in the bottom row, nothing at eye height in the middle below
   Expert, no top row on Easy/Normal.
5. **Elements.** Arcs where a sound is held, chains on drum rolls, a few bombs and walls
   where nothing needs reaching.
6. **Safety.** Strict forehand/backhand flow (a hand never turns less than 90° between cuts
   within a second), never crossed hands or hands swinging into
   each other, never a cube on the side another cube's swing enters from, nothing hidden
   behind a wall.
7. **Order.** When a level is added to a song that already has some, it is made denser and
   faster, or sparser and slower, until the rating model puts it above every easier level
   of that song and below every harder one. Mappers label difficulty very differently, so
   the song's own levels are the yardstick, not the label.

What the human maps look like, in numbers:
[`difficulty-rules.md`](skills/beat-saber-difficulties/references/difficulty-rules.md);
mapping guides, official vs custom maps and player ratings:
[`mapping-research.md`](skills/beat-saber-difficulties/references/mapping-research.md).
Raw aggregates: [`corpus-stats.json`](skills/beat-saber-difficulties/references/corpus-stats.json)
and the rating model [`difficulty-model.json`](skills/beat-saber-difficulties/references/difficulty-model.json)
(no map content, no song names).

## How good is it?

Scripts are in `tools/`; the generator never sees the level it is compared with.

**Does it play like a human map?** (`tools/audit.py`) About 50 features of each generated
level (swing directions, rows and lanes, rhythm, two-hand shapes, hand travel, variety,
arcs/chains/bombs/walls) are compared with 138 official songs. All five levels were built
for each of 47 test songs (`--simulate`, nothing written); the table counts the features
whose median over those levels falls inside the official 10th-90th percentile range:

| | Easy | Normal | Hard | Expert | Expert+ |
|---|---|---|---|---|---|
| Features inside the range (of 51) | 50 | 50 | 50 | 51 | 50 |

The ones outside are marginal or on purpose: a little more straight-down on Easy and
straight-up on Normal, no cubes at eye height in the middle on Hard, no stacked cubes on
Expert+. Before the generator was rebuilt around this comparison, 7-21 features per
difficulty were outside.

**Whole songs from audio only** (`tools/eval_from_audio.py`, 135 human levels of 47 custom
songs; the generator gets nothing but the audio file):

| median | Generated | Naive (strongest sounds) | Human |
|---|---|---|---|
| Generated swings at a moment a human used | **68%** | 58% | – |
| Swings per second | 3.25 | 3.17 | 3.31 |
| Levels with errors (`check.py`) | **0** | 7 | – |
| Levels of each song rated in the right order | **88/88** | – | – |

Generated levels rate about half a step easier than custom maps with the same label
(2.8 vs 3.5 on the 1-5 scale): they follow the official maps' note speeds and patterns,
and custom mappers label harder.

**The second method, easier levels thinned from the hardest one** (`tools/evaluate.py`,
62 human Easy/Normal/Hard levels):

| median | Generated | Naive (every n-th note) | Human |
|---|---|---|---|
| Swings at a moment the human also used | **81%** | 63% | – |
| Flow breaks per 100 swings | **0** | 30 | 3.1 |
| Swings that land on a sound in the music | **91%** | 87% | 91% |
| Swings on whole beats | **85%** | 54% | 81% |

**Beat finding** (`tools/eval_beats.py`): tempo right (or exactly double/half) on 47/47
songs; 84% of human notes sit within 35 ms of the tracked half-beat grid.

**Difficulty rating** (`difficulty.py`, held out song by song): levels of a song put in
the right order 99.8% of the time, exact label 76%.

**Self-test** (`tools/selftest.py`): builds a whole song from a synthetic drum track and
checks every level and every promise above, writes it in all three file formats and reads
each back, and fills a two-level song with the three missing levels and checks their order.
Uses no real music; run it after any change.

Caveats: numbers cannot say whether a level is *fun*; play one before trusting it for many
songs. The Easy to Hard rules mostly describe Beat Games' house style, because few custom
songs have those levels.

## Install

### As a Claude Code plugin

It is part of the [armingrudd marketplace](../../README.md):

```
claude plugin marketplace add armingrudd/claude-plugins
claude plugin install beat-saber-mapper@armingrudd
```

or, inside a session: `/plugin marketplace add armingrudd/claude-plugins`, then
`/plugin install beat-saber-mapper@armingrudd`.

Then ask Claude things like *"make a Beat Saber song from this mp3"*, *"this custom
song has no Expert, add the missing levels"* or *"I have three versions of the same
song, merge them"*. It needs Python 3.10+ with `numpy` and `soundfile` on the computer
that holds the songs, so use it in Claude Code or the Claude desktop app, not in a
browser-only chat.

### Just the scripts

```
git clone https://github.com/armingrudd/claude-plugins
cd claude-plugins/plugins/beat-saber-mapper
pip install -r requirements.txt
# optional, to follow the singer's voice (arcs on held notes, arced bursts on repeated syllables):
# pip install demucs     (with an NVIDIA GPU, first: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128)
cd skills/beat-saber-difficulties/scripts

python create_song.py "song.mp3" --out "<CustomLevels>"                 # whole song from audio
python create_song.py "song.mp3" --out "<CustomLevels>" --difficulties Hard --format v4   # one level, newest file format
python create_song.py --into "<CustomLevels>/<song>" --dry-run           # plan every missing level, easier and harder
python create_song.py --into "<CustomLevels>/<song>"                     # add them, built from the audio (undo: restore.py)
python create_song.py --into "<CustomLevels>/<song>" --moves moves.json  # with this song's own moves
python create_song.py "song.mp3" --out "<CustomLevels>" --moves moves.json --look look.json   # its own moves and look
python generate.py    "<CustomLevels>/<song>" --dry-run                  # the second method: plan easier levels thinned from the hardest map
python generate.py    "<CustomLevels>/<song>"                            # add them (undo: restore.py)
python merge.py --find "<CustomLevels>"                                  # find duplicates
python merge.py "<CustomLevels>/<song A>" "<CustomLevels>/<song B>" --dry-run
python merge.py "<CustomLevels>/<song A>" "<CustomLevels>/<song B>"      # merge (undo: unmerge.py)
python check.py       "<CustomLevels>/<song>"                            # check
python difficulty.py rate "<CustomLevels>/<song>"                        # rate 1-5
python fix_walls.py   "<CustomLevels>/<song>" --dry-run                  # walls that cover cubes (undo: --undo)
python fix_cubes.py   "<CustomLevels>/<song>" --dry-run                  # older generated levels: crossovers, hidden cubes (undo: --undo)
python fix_arcs.py    "<CustomLevels>/<song>" --dry-run                  # arcs that end in the air: end on a cube or go (undo: --undo)
python preview.py     "<CustomLevels>/<song>" --serve --open             # watch and review the levels in the browser
```

Close Beat Saber first. Human-made levels are never overwritten; every change
can be undone (`restore.py`, `unmerge.py`).

## What it runs and touches

So you know exactly what installing it means:

- **It is one skill and a set of Python scripts.** No hooks, no background processes, no
  MCP servers, nothing that runs by itself. The scripts run only when Claude (or you) run
  them.
- **No internet access.** The scripts never download or upload anything. The one thing
  that opens a port is `preview.py --serve`, and only on 127.0.0.1 (this computer), while
  you or Claude run it; the preview page loads nothing from the internet. For a song's own
  moves and look, the skill tells Claude to *watch* the official music video in your browser and
  write down what the dancers do and what it looks like; it never downloads a video.
- **Files it reads and writes:** the song folders you point it at, inside Beat Saber's
  `CustomLevels`. It adds level files, edits `Info.dat`, and keeps a backup of everything
  it changes in a `.bsmapper` folder inside the song (`restore.py` puts it back).
  `merge.py` also moves scores between songs in the game's `PlayerData.dat`, after backing
  it up, and moves the merged originals to a folder next to `CustomLevels`.
- **No personal data, no telemetry, no credentials.**
- **One third-party library:** the preview's 3D view uses [three.js](https://threejs.org) (MIT),
  shipped inside the plugin (`skills/beat-saber-difficulties/scripts/vendor/three`, with its
  license). It is packed into the page or served by `preview.py`; nothing is downloaded when
  you use it. Browsers without WebGL get the 2D drawing instead.
- **Not included:** any music, any map, or any content from the game. Only aggregate
  numbers measured from maps (`corpus-stats.json`), and the default colour palette of each
  game environment (`environment-colors.json`: a few RGB numbers per environment, the same
  palettes community map editors use), so the preview shows a map in its environment's colours.

Not affiliated with or endorsed by Beat Games or Meta. "Beat Saber" is their trademark and
is used here only to say what the tool is for.

## Tests

```
python tools/selftest.py                               # builds a song from a synthetic drum track, checks every promise
python tools/footprint_check.py "<CustomLevels>"       # before pushing: no title, artist, mapper, lyric line or quoted lyric of your library in the plugin
claude plugin validate --strict .                      # manifest and layout
claude plugin eval . --scaffold --allow-tools Bash     # behaviour: three cases in evals/ (uses your Claude account)
```

The eval cases: adding easier levels to a hard-only song, finding a cube inside a wall,
and staying out of an unrelated request. Their fixture is a tiny synthetic song written
by each case's `fixture.sh` (no real music). The first two run the scripts, so they need
a shell that Claude Code can sandbox: run them on macOS, Linux or WSL (on plain Windows
the run is refused), with `claude` signed in and a working `python` on the PATH.

## Supported

- PC Beat Saber custom songs with `Info.dat` v2 (beatmaps v2 or v3) or `Info.dat` v4
  (beatmaps v4, tempo in `AudioData.dat`, shared lightshow file), including songs with
  tempo changes; audio in anything libsndfile reads. Merging takes v2/v3 songs only.
- New songs can be written in any of the three formats (`--format v2|v3|v4`, default v3);
  v2 has no arcs or chains because the format has none. Levels added to an existing song
  follow that song's format.
- Not supported: official/DLC songs, Quest standalone
  installs, 360°/90° and One Saber modes (only Standard).

## Plugin layout

```
.claude-plugin/          plugin manifest and icon
skills/beat-saber-difficulties/
  SKILL.md               instructions Claude follows
  references/            learned rules, aggregate stats, rating model, song-moves.md
                         (how to give a song its own moves), moves/ (moves by type of music)
  scripts/               bsmap.py (read/write maps), audio.py (onsets, beats, alignment),
                         metrics.py, analyze_corpus.py, difficulty.py,
                         placement.py (rhythm, moves, spots), elements.py (arcs, chains,
                         bombs, walls), create_song.py, generate.py, merge.py, unmerge.py,
                         check.py, fix_walls.py, fix_cubes.py, fix_arcs.py, cover_art.py, restore.py, swap_audio.py (your own
                         recording under a song), ladder.py (even out a ladder),
                         idle_walls.py, mapper_moves.py (a mapper's favourite phrases),
                         preview.py + preview_page.html + preview_gl.js (3D preview and review),
                         vendor/three (three.js, MIT, for the 3D view)
tools/                   audit.py (compare with human maps), show.py (read a level as text),
                         vendor_three.py (refresh the bundled three.js from its npm package),
                         selftest.py, footprint_check.py, evaluations against human maps,
                         demo/record_demo.py (rebuilds docs/preview.webp from a made-up track)
docs/                    preview.webp (the moving picture above)
```

## Thanks

The 3D view is built on [three.js](https://threejs.org) by the three.js authors (MIT).

To the mappers whose levels taught it: nothing of their maps is included here,
only aggregate numbers. Get custom songs from [BeatSaver](https://beatsaver.com).
Only map music you have the right to use.

## License

MIT
