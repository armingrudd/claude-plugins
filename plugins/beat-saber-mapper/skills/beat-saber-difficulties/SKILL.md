---
name: beat-saber-difficulties
description: Make Beat Saber custom songs and levels. Builds a complete song (Easy to Expert+) from just an audio file (ogg/egg/mp3/wav/flac), fills in whichever levels a custom song is missing (easier ones and harder ones alike), merges several BeatSaver maps of the same track into one song with its levels re-ranked, and checks levels or fixes walls that cover cubes. Use whenever someone wants to map or chart a song for Beat Saber, has a song file they want to play there, says a custom song is "too hard", "too easy", "only has Expert+" or "has no Expert", has duplicate versions of a song, wants levels rated, or asks about Beat Saber mapping rules (note density, NJS, reaction time, swing flow/parity), even if they don't say "difficulty", "map" or "skill".
license: MIT
compatibility: Needs Python 3.10+ with numpy and soundfile, and access to the song folders on the user's computer (Claude Code or the Claude desktop app). Close Beat Saber before changing its library.
metadata:
  author: armingrudd
  version: "1.0.0"
---

# Beat Saber difficulties

Six jobs, all built on what human mappers do: measured from 826 hand-made levels of
189 songs (official Beat Games maps and custom maps, with their audio; see
`references/difficulty-rules.md`):

| The user has / wants | Script |
|---|---|
| Just an audio file, wants a playable song | `create_song.py` (section A) |
| A custom song that is missing levels, **easier or harder** ("too hard", "only has Expert+", "no Expert", "stops at Hard") | `create_song.py --into` (section B) |
| Only when asked for it: an easier level that stays close to the mapper's own notes | `generate.py` (section C) |
| Several maps of the same song, wants one song | `merge.py` (section D; undo: `unmerge.py`) |
| A level to rate / check | `check.py`, `difficulty.py rate` (section E) |
| Cubes inside walls in a human-made level | `fix_walls.py` (section E; undo: `--undo`) |

## Limits (say these up front when relevant)

- Generated levels are good but not hand-crafted. Ask the user to play one
  before generating many, and to say if it feels too fast or awkward.
- Songs in the newest format (Info.dat v4, level files v4) work with `create_song.py --into`,
  `generate.py`, `check.py` and `fix_walls.py`: new levels are written in v4 too and use the
  song's own lightshow file. `merge.py` does not take v4 songs yet.
- **File format** is the user's choice with `create_song.py --format v2|v3|v4`. Default
  v3 (Info.dat v2 + v3 levels), which every game version since 1.20 and every tool reads;
  use it unless the user asks otherwise. v2 is for old tools and old game versions and has
  no arcs or chains (the format has none). v4 is the newest layout (Info.dat v4,
  AudioData.dat for tempo, one shared lightshow file). Levels added with `--into` follow
  the song: a v4 song takes only v4 levels, an older song v3 or v2. `generate.py` writes
  the format of the level it builds from. Generated v2 and v4 files are checked by reading
  them back, not in the game: ask the user to try one before making many.
- Not supported: official/DLC songs (packed game files), Quest standalone installs,
  modes other than Standard.
- Only map audio the user has the right to use; don't help redistribute
  copyrighted songs.

## Setup

The scripts are in `${CLAUDE_SKILL_DIR}/scripts` (if that was not replaced by a real path,
they are in the `scripts` folder next to this file). Commands below are written as
`python scripts/<name>.py`: run them with that folder's full path. They need Python 3.10+
with `numpy` and `soundfile` (`pip install numpy soundfile`); `generate.py`, `check.py`
and `fix_walls.py` also run without them (`--no-audio` where there is audio to skip).
Nothing here uses the network; the scripts only read and write the song folders you
point them at (and `merge.py` the game's `PlayerData.dat`, with a backup).

Custom songs live in `<Beat Saber>/Beat Saber_Data/CustomLevels/<song folder>/`
(Windows/Steam: `C:\Program Files (x86)\Steam\steamapps\common\Beat Saber\Beat Saber_Data\CustomLevels`).
Folder names contain brackets and spaces: always quote paths (PowerShell:
`-LiteralPath`). **Close Beat Saber before changing anything**; the scripts
that touch the library refuse while it runs.

## A. Song from audio only

```
python scripts/create_song.py "<audio file>" --out "<CustomLevels>" [--difficulties Easy,Normal] [--format v2|v3|v4] [--title T --artist A] [--dry-run]
```
- Finds the tempo, every beat (follows tempo drift in live recordings) and where the
  bars start, then builds **each level on its own** from the audio (`placement.py`) with
  that difficulty's own targets, moves and random seed. Nothing is copied between levels.
  (`--derived` instead builds Expert+ and thins it.)
- **Rhythm**: hits are chosen bar by bar, strong places first (beat 1, then 3, then 2 and
  4, then half and quarter beats). Easy keeps a steady pulse (mostly every two beats, like
  official Easy maps), harder levels add the music's own syncopation; loud sections get
  more hits, quiet ones fewer.
- **Moves**: every bar plays a short move: one of the song's own (see below), or an
  **idiom**, a 4-hit pattern that many human maps share (learned by `analyze_corpus.py`,
  stored in `corpus-stats.json`). `--style standard` uses idioms only. Bars that sound
  like an earlier bar may replay its moves (at most ~20% of bars).
- **Two hands on the strong beats** (about 17-20% of hit moments): on the very strongest
  both hands swing the same way; the rest use the other two-hand shapes human maps use,
  more of them on harder levels (same-way share: Easy 92%, Normal 85%, Hard 68%,
  Expert 57%, Expert+ 44%, as in official maps). A song move's own two-hand step is used
  on an accent when it fits.
- **Spots**: every cube goes on a spot human mappers use for that hand and swing at that
  difficulty, the nearest one to what the move asks for: down cuts in the bottom row (as
  96-100% of them are in official maps up to Expert, 87% on Expert+), no top row on
  Easy/Normal, nothing at eye height in the two middle lanes below Expert, no far-lane
  reaches on Easy/Normal.
- **The song's own moves** (do this before generating, when the user cares how it
  plays): look at the song's official music video in the user's browser, write down what
  the dancers do, and turn that into a small moves file for this one song. The method and
  the file format are in `references/song-moves.md`. Pass the file with `--moves <file>`;
  it is saved with the song (`<song folder>/.bsmapper/moves.json`) and found again on
  later runs. This skill ships no moves for any particular song: they are worked out per
  song and stay with the user's copy of it.
  With no moves file, the song's **type of music** (detected from the audio: pop,
  four-on-the-floor, hip-hop, rock, ballad) picks general moves from
  `references/moves/library.json`. Extend that library with general moves only.
  Tell the user which it was (the report's `moves` and `music_type`).
- **Game elements where they fit** (`--no-elements` to turn off): arcs only where
  a sound is held from one hit to the next (1-2 beats, other hand idle), chains on
  fast runs (Hard+), a few bombs on free beats away from the hands' paths, and
  walls where nothing needs reaching: a side wall keeps its lane clear, a middle
  wall keeps its whole side clear, a duck wall keeps everything above the bottom
  row clear. All well below what human maps use.
- Writes v3 levels (needed for arcs/chains), walls, a light show, a cover and
  Info.dat; converts mp3/wav/flac to the Ogg that Beat Saber needs.
- Title/artist come from the file's tags or a "Artist - Title" file name; pass
  them if neither has them. The folder is `<Artist> - <Title> (generated)`.
- If the tempo looks wrong (the report's `bpm` is half/double what the user
  expects, or notes feel off the beat), rerun with `--bpm <value>`.
- `--seed N` gives a different but equally valid variation.

## B. Fill in the missing levels of a song (easier AND harder)

This is the answer whenever a song the user already has lacks levels, in either direction:
it only has Expert+, it stops at Hard, it has no Expert, it is too hard or too easy.

```
python scripts/create_song.py --into "<song folder>" --dry-run      # plan, changes nothing
python scripts/create_song.py --into "<song folder>" [--difficulties Hard,Expert] [--moves <file>]
```
- With no `--difficulties` it adds **every level the song is missing**: a song with only
  Expert+ gets Easy, Normal, Hard and Expert; a song with Easy to Hard gets Expert and
  Expert+; a song with only Normal gets the other four. It never touches a level that exists.
- Each level is built from the song's audio exactly as in section A (rhythm, moves, accents,
  spots, elements). The existing map's own beat grid is used (none of its notes), which is
  more exact than tracking the beat again.
- **The levels stay in order.** Mappers disagree on labels (one mapper's "Hard" is another's
  "Expert"), so each new level is tuned, denser and faster or sparser and slower, until the
  rating model puts it above every easier level of the song and below every harder one. A
  harder level is also never sparser than the generated level below it.
- Read the report: each new level has `rated` (1 = Easy ... 5 = Expert+) and `in_order`.
  If `in_order` is false (the neighbours are too close, or a human "Expert" is already at
  the limit of what is playable), tell the user which level and why.
- A level whose slot is taken is left alone even if it is empty (some mappers put a
  lightshow with no cubes in the Easy slot). Say so; replace it only if the user asks.
- The new files are named `<Difficulty>Standard.audio.generated.dat`. Undo with
  `restore.py "<song folder>"`. After changing the generator or the song's moves file,
  `--into "<song folder>" --replace` builds the song's audio-made levels again.

## C. Alternative for easier levels only: thin the song's own map

Use this **only** when the user asks for an easier level that follows the mapper's own
notes and timing, or when the audio libraries are not available (it runs without them).
It thins a harder human level, so it can only make levels **easier** than one that exists;
it cannot add harder ones. For every other "this song is missing levels" request use
section B. To the user both are "add the missing levels": do not present them as two features.

```
python scripts/generate.py "<song folder>" --dry-run      # plan, changes nothing
python scripts/generate.py "<song folder>" [--targets Easy,Normal] [--source Expert]
```
- Default: every missing difficulty below the hardest level. Never overwrites a human
  level; `--replace` only rebuilds its own `*.generated.dat` files.
- Backs up Info.dat to `<song>/.bsmapper/`; `restore.py "<song folder>"` undoes.
- `--out <folder>` works on a copy instead.

## D. Merge versions of the same song

```
python scripts/merge.py --find "<CustomLevels>"                # list likely duplicates
python scripts/merge.py "<folder 1>" "<folder 2>" [...] --dry-run
python scripts/merge.py "<folder 1>" "<folder 2>" [...] [--base "<folder>"]
```
- Lines up the recordings piece by piece (different edits, rips and sample
  rates are fine; different recordings are refused), rates every level with
  the difficulty model and relabels them Easy..Expert+ in that order. With more
  than five levels it keeps the best spread, preferring human-made levels and
  **levels the player has scores on**.
- Base audio = the longest recording unless `--base` says otherwise. Parts of
  it that a level's own version doesn't contain (e.g. the album intro missing
  from a radio edit) are filled with generated notes at that level's difficulty
  (`--no-fill` to leave gaps). The labels say so, e.g. "Hard (<mapper> + generated)".
- Writes `<Artist> - <Title> (<mappers>)`, moves the originals to
  `CustomLevels (merged originals)` next to CustomLevels (the game doesn't see
  it), and moves scores/favourites in PlayerData.dat (backup inside the merged
  folder's `.bsmapper/`). Scores of dropped levels stay with the archived originals.
- Always show the dry-run table first (from → was → rated → now) and say which
  levels would be dropped; ask before merging if a dropped level matters.
- Undo: `python scripts/unmerge.py "<merged folder>"`.

## E. Check and rate

```
python scripts/check.py "<song folder>"          # PROBLEM = real error, note = unusual for that difficulty
python scripts/difficulty.py rate "<song folder>" # 1 = Easy ... 5 = Expert+, comparable across mappers
```
Mention problems in the user's human-made levels; fix them only when the user asks.
For "notes inside walls" use `fix_walls.py` (dry run first). It removes mod-placed wall
art (Noodle/Mapping Extensions), which the unmodded game draws in the lanes, and cuts
walls a cube passes through. It never touches cubes, and it backs each file up first.
```
python scripts/fix_walls.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_walls.py "<song folder>" --undo      # put the original level files back
```
The rating model orders levels of the same song correctly 99.7% of the time
(held-out songs); exact labels differ between mappers, so expect ±1.

## Explaining results to the user

Use plain words, not field names: "Easy: 494 notes, about 1.5 hits per second,
slow notes (you get 1.3 s to react)". After changing the library, list what is
now in the game and how to undo it.

## What the rules are based on

`references/mapping-research.md`: mapping guides and ranking criteria (with links),
the official Beat Games maps compared with custom maps, and BeatSaver player
ratings. Read it before changing how levels are built. Built in: steady bar-based
rhythm, moves and idioms, two-hand hits on strong beats (both the same way on the
strongest, more often on easy levels), strict forehand/backhand flow, comfortable turns,
no handclaps or crossed hands, never a cube on the side another cube's swing enters from,
spots that human maps use, nothing hidden behind walls.

**After any change to the generator, measure it** (nothing is written with `--simulate`).
These development tools are in the plugin's `tools/` folder (`${CLAUDE_PLUGIN_ROOT}/tools`;
they are not part of the skill folder itself):
```
python tools/audit.py --ref "<folder of human-made songs>" --gen "<CustomLevels>" --simulate 14
python tools/show.py "<song folder>" Hard --from 96 --bars 8     # read a level as text
```
`audit.py` compares ~50 features of generated levels (directions, rows, lanes, rhythm,
two-hand shapes, hand travel, variety, elements) with the human reference and lists the
ones outside the human 10th-90th percentile range. An empty list for every difficulty is
the bar to keep.

## Re-learning the rules

`python scripts/analyze_corpus.py "<CustomLevels>" --out <folder>`, then copy
`corpus-stats.json` over `references/corpus-stats.json` and refit the rating
model: `python scripts/difficulty.py fit <folder>/levels.csv`. Generated levels
(`*.generated.dat`) are ignored automatically. Keep `levels.csv` private: it names songs.

## Things to keep in mind

- Beat Saber saves scores by song **folder name** and difficulty. Only
  `merge.py`/`unmerge.py` change those, and they move the scores. Don't rename
  song folders by hand.
- Editing Info.dat changes the song's hash; online leaderboards won't match
  generated or merged levels. That is expected.
