---
name: beat-saber-difficulties
description: Make Beat Saber custom songs and levels. It builds a complete song (Easy to Expert+, One Saber if asked) from just an audio file, adds the levels a custom song is missing (easier and harder), merges several maps of one track into one song, puts the user's own audio under a downloaded map, evens out levels that are too alike, checks levels (timing against the music too) and fixes walls, sync and arcs, and previews levels in 3D with the song, every problem marked, right inside Claude. Use whenever someone wants to map or chart a song for Beat Saber, has a song file to play there, says a custom song is "too hard", "too easy", "only has Expert+", "has no Expert" or "out of sync", has duplicate versions of a song, wants their own (bought) audio under a downloaded map, says the levels feel the same, wants levels rated, wants to see or preview a level without the game, or asks about Beat Saber mapping rules (note density, NJS, reaction time, swing flow/parity), even if they don't say "difficulty", "map" or "skill".
license: MIT
compatibility: Needs Python 3.10+ with numpy and soundfile, and access to the song folders on the user's computer (Claude Code or the Claude desktop app). Close Beat Saber before changing its library.
metadata:
  author: armingrudd
  version: "1.9.4"
---

# Beat Saber difficulties

**The base: the mapping wiki.** The BSMG wiki's mapping, audio and lighting standards (and the
guides and videos it links) are this plugin's baseline and top priority: the generator, the checks,
the fixers and your own reviews follow them first. `references/mapping-wiki.md` holds them in our own
words with links to every page; read it before explaining or judging a level or changing how levels
are made. Where the user's own taste disagrees with the wiki, ask the user. Write and speak the wiki's
words (blocks, walls, arcs, chains, forehand, parity...), and the user's own words when talking to
the user (see the memories: they may say "cubes" and "chain" for a burst). One word differs on purpose:
in this plugin the **hook** is the song's catchiest sung line (its hook words, hook arcs); the wiki's
glossary uses "hook" for a one-hand pattern (an up then a down cut one lane apart). Say "the song's
hook" when it could be misread.

What it does, built on that base and on what human mappers do: measured from 826 hand-made levels of
189 songs (official Beat Games maps and custom maps, with their audio; see
`references/difficulty-rules.md`):

| The user has / wants | Script |
|---|---|
| Just an audio file, wants a playable song | `create_song.py` (section A) |
| A custom song that is missing levels, **easier or harder** ("too hard", "only has Expert+", "no Expert", "stops at Hard") | `create_song.py --into` (section B) |
| One Saber levels, only when the user asks for them (a new song, or added to one in the library) | `create_song.py --one-saber` (sections A and B) |
| Only when asked for it: an easier level that stays close to the mapper's own notes | `generate.py` (section C) |
| Several maps of the same song, wants one song | `merge.py` (section D; undo: `unmerge.py`) |
| A level to rate / check | `check.py`, `difficulty.py rate` (section E) |
| A level that feels out of sync ("the blocks come late in the chorus"), or blocks check.py finds with no sound under them or off the beat | `fix_timing.py` (section E; undo: `--undo`) |
| Blocks inside walls in a human-made level | `fix_walls.py` (section E; undo: `--undo`) |
| Note speeds out of the plugin's ranges, or a level no faster than the one below it ("Hard and Normal have the same speed"), check.py's speed notes | `fix_speed.py` (section E; undo: `--undo`) |
| An older generated song that check.py or the preview flags (crossovers, crossed arms too quick or too wide, hidden blocks, blocked swings, flow breaks, bombs on a saber's path or an arc, two hands cutting opposite ways in the top row or into each other in one lane); blocks drawn twice, in any level | `fix_cubes.py` (section E; undo: `--undo`) |
| Arcs that end in the air (no block of their colour where they end), in any level; an older generated song whose held notes and hook words have no arcs | `fix_arcs.py` (`--follow-voice`; section E; undo: `--undo`) |
| The mapping wiki's and the ranking criteria's limits check.py lists in an older generated song (multi-note hits, sliders, bombs on one spot, flash or fake walls, turned blocks) | `fix_wiki.py` (section E; undo: `--undo`) |
| The user wants their own or downloaded levels held to the plugin's strict rules (every rule a generated level keeps) | `--strict` on `check.py` and the fixers (section E) |
| To see / play a song's levels without the game, or to review what was generated | `preview.py` (section F) |
| Their own copy of a song's audio (bought, ripped) to put under a custom song; a longer or different version | `swap_audio.py` (section G; undo: `--undo`) |
| A song that starts at once (a block in the face the moment it starts; generated levels that skip its first beats), or a long silence at its start or end | `swap_audio.py --lead-in` (section G; undo: `--undo`) |
| A song whose levels are too alike ("Easy feels like Hard", "Hard and Expert are the same", a squeezed ladder) | `ladder.py` (section H; undo: `--undo`) |
| A long stretch with nothing to do (a spoken intro, a quiet break) | `idle_walls.py` (section I; undo: `--undo`) |
| Custom songs quieter or louder than the game's own, no length in the song list, a long quiet ending after the music (waiting for the song to end), a custom song they cannot tell from the game's own copy of it, or covers check.py notes (not square, too small or too large) | `upgrade_song.py` (section J; undo: `--undo`) |

## First, once per task

Do these two before anything else in a task the user gives you, and only once for the whole
task: a request for several songs (an album, a folder, "all my songs") gets one check and one
question, never one per song. A follow-up on the same songs ("make it faster") is the same task.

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
2. **May you watch the songs' music videos?** Only when the task would look at one (a new song's
   moves and look, section A; new moves or a new look for a song), and before you open YouTube or
   any other video page. Ask: "May I watch the official music video of <song> on YouTube, in the
   browser, for its dance moves and colours? Nothing is downloaded." (several songs: name them all
   in the one question). Yes: watch them as `references/song-moves.md` says. No: open no video
   page during this task, a live performance included, and make every song as if it had no
   video: no moves file (general moves for its type of music) and its look from what the song is
   and its mood (`references/song-look.md`, "No video"). Tell the user that is where the moves
   and look came from.

When both apply, ask them together, in one message. The answers hold for the whole task: every
song in it, and after an update. With no one to answer (an unattended or scheduled run), take
both as no: no update, no video.

## Limits (say these up front when relevant)

- Generated levels are good but not hand-crafted. Ask the user to play one
  before generating many, and to say if it feels too fast or awkward.
- **File format: the newest the user's game reads.** `create_song.py` finds the game (its Steam
  or Oculus install, or the game folder the song is made in; `--game "<Beat Saber folder>"` when it
  is somewhere else) and its version, and writes the newest format that version reads: Beat Saber
  1.40 and later v4 (Info.dat 4.0.1, level files 4.1.0), 1.34.5 to 1.39 v4 (4.0.0), 1.20 to 1.34
  v3, older v2. The report's `format` and `format_why` say which and why
  (`python scripts/game.py` prints it alone). **When it cannot tell the game's version** (no game
  found, a game it cannot read), it makes nothing, prints `FORMAT UNKNOWN` and stops with exit
  code 3: then ask the user which format to use, explaining the difference, and run again with
  `--format`:
  - **v4** (Beat Saber 1.34.5 and later): the newest. The song list shows the song's length, as
    for the game's own songs; tempo in AudioData.dat and one lightshow file for all levels. Older
    game versions cannot read it, nor some older community tools.
  - **v3** (Info.dat v2 with v3 level files; Beat Saber 1.20 and later): arcs and chains; every
    tool reads it; the song list shows no length.
  - **v2** (every version, every tool): no arcs and no chains (the format has none).

  Levels added with `--into` follow the song's level files: v4 files take v4 levels, older ones v3
  or v2 (a song upgrade_song.py gave Info.dat v4 over its v3 level files takes v3 levels).
  `generate.py` writes the format of the level it builds from. Every tool reads and changes all
  three (a v4 level is worked on as v3 data and written back as v4; `fix_wiki.py` lists a v2 level
  and leaves it: that format has no arcs or chains to keep with the blocks); `merge.py` keeps its
  base song's format.
- Not supported: official/DLC songs (packed game files), Quest standalone installs, and
  making levels in modes other than Standard and One Saber (the preview plays No Arrows and
  Lawless levels too). One Saber levels are checked and rated (`check.py`, `difficulty.py rate`),
  their walls and arcs fixed (`fix_walls.py`, `fix_arcs.py`), the generated ones by `fix_cubes.py`
  too, and `ladder.py` evens their ladder; `fix_timing.py`, `idle_walls.py` and `swap_audio.py`'s
  new beats work on Standard levels only.
- Only map audio the user has the right to use; don't help redistribute
  copyrighted songs.
- Generated levels are made by a program: if the user ever uploads one to BeatSaver, it must be
  declared AI-assisted (maps uploaded as human-made are deleted); such maps are hidden from the default
  search and never curated. Songs for the user's own game need no upload (they go into CustomLevels).

## Setup

The scripts are in `${CLAUDE_SKILL_DIR}/scripts` (if that was not replaced by a real path,
they are in the `scripts` folder next to this file). Commands below are written as
`python scripts/<name>.py`: run them with that folder's full path. They need Python 3.10+
with `numpy` and `soundfile` (`pip install numpy soundfile`); `generate.py` (`--no-audio`),
`fix_walls.py`, `difficulty.py rate` and `restore.py` also run without them. Audio: mp3,
ogg/egg, wav or flac (an m4a/aac or wma file must be converted first).
The scripts use no internet (`preview.py --serve` only listens on 127.0.0.1), except the
optional separators and word aligner below, which download their models once, and
`plugin_version.py`, which reads the newest version number from the plugin's marketplace on
GitHub (nothing about the user is sent). You use the internet for two things, both read-only:
the song's timed lyrics from lrclib.net, and, when the user says yes ("First, once per task"),
watching its music video in the user's browser. The scripts read and write the song folders
you point them at (and `merge.py` the game's `PlayerData.dat`, with a backup), plus their
caches (separated voices, word times) in `%LOCALAPPDATA%/beat-saber-mapper` or
`~/.cache/beat-saber-mapper`.

**Optional: follow the voice and the instruments** (`vocals.py`). With a free separator
installed, the generator splits the song into its voice and its instruments and follows them:
where each sung note starts, notes the singer holds (an arc: one saber follows the voice while
the other keeps the beat), syllables sung again and again ("ku-u-u-u": an arced burst, one saber
cutting a block on each syllable as fast as it is sung, the blocks linked by arcs), flow arcs from
one cut to the next while the voice sings on or a lead instrument holds its note, chains on bass
hits and instrument flourishes, more of them on harder levels. Two separators, both large
installs (PyTorch), so ask the user before installing either:
- **Demucs** (`pip install demucs`; model ~80 MB): the voice, and the drums, bass and other
  instruments as parts (the report's `parts`): their hits the mix buries (a hi-hat under a loud
  synth) are places for blocks, as human mappers use them, and check.py counts them as sounds.
- **MelBand-RoFormer**, a much cleaner voice (`pip install "audio-separator[gpu]"`, or
  `audio-separator[cpu]` with no NVIDIA GPU; its model, ~0.9 GB, is downloaded once into
  `%LOCALAPPDATA%/beat-saber-mapper/models`): used for the voice when installed, with Demucs
  still giving the parts. Recommend both.

On a computer with an NVIDIA GPU, first
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`, so they run on
the GPU in seconds instead of minutes. Separated voices and parts are kept in
`%LOCALAPPDATA%/beat-saber-mapper/vocals` (or `~/.cache/beat-saber-mapper/vocals`); a voice an older
model separated (Demucs) is separated again by RoFormer once it is installed, and the word times
follow the voice they were found in. Without a separator, songs are built from the mixed song alone.
The report's `voice` line says which (and the model); tell the user. Warnings about CUDA 13
libraries that onnxruntime prints when audio-separator loads are harmless (the voice model runs in
PyTorch). `python scripts/vocals.py "<song>"` lists what the voice does (sung notes, held notes, runs). Before
saying a separator is not installed or offering to install it, check with
`python -m pip show demucs audio-separator torch`: `pip install` often puts them in the user's own
packages folder, which Python leaves out when started with `-I` or `-s`. The scripts add that folder
back themselves, so never reinstall because of an import error under `-I`.

**Optional: a beat model** (`beat_model.py`: Beat This!, `pip install beat-this`, on the same
PyTorch; its model is downloaded once). The plugin's own tracker follows the song's strongest
onsets, and where those are its off-beats (hi-hats, an off-beat bass) its beat sits half a beat
off the music's: blocks on the "and", every dance count late. With the model installed the
tracked beat is pulled onto the beats it hears (same tempo; the onsets still set the exact time),
it follows a tempo change the model hears (a slower chorus, a medley's parts), and its downbeats
give the bars' beat 1 when the moves file has no `bar_line` (and put a `bar_line` read half a beat
off on the right beat). A model counting a 6/8 song's dotted beat in two eighths, or one whose beat
wavers between two levels of the song's, still puts the beat on the music's (its bars; its
downbeats).
In the library it put 12 songs whose generated blocks sat on their human mapper's off-beats back on
the beat and moved none off it. The report's `beat_model` says whether it was used, how many of its
beats sit on the beat before and after and any `tempo_changes`; `bars_from` where beat 1 came from.
Ask before installing it.

Custom songs live in `<Beat Saber>/Beat Saber_Data/CustomLevels/<song folder>/` (Windows/Steam:
`C:\Program Files (x86)\Steam\steamapps\common\Beat Saber\Beat Saber_Data\CustomLevels`). Folder
names contain brackets and spaces: always quote paths (PowerShell: `-LiteralPath`). **Close Beat
Saber before changing anything**: `merge.py` and `unmerge.py` refuse while it runs (on Windows);
before any other change to the library, check yourself (Windows: `Get-Process "Beat Saber"`) and ask
the user to close it.

## A. Song from audio only

**The steps, in this order** (for any song with singing; an instrumental skips 1 and is built with
`--instrumental`):

1. **Timed lyrics** from lrclib.net (below), saved as an `.lrc` file.
2. **The song's own moves and look** from its official music video (below), saved as a
   moves file and a look file, when the user said yes to the video ("First, once per task").
   With a no: no moves file, and a look file from what the song is.
3. **Build** with `create_song.py`. Build into a folder of your own first when the user
   wants to approve each song, and copy the song folder into `CustomLevels` once they do.
4. **Check, audit and preview** (sections E and F): `check.py` (timing against the music
   included) and `audit.py`; fix what they list (`fix_timing.py` for blocks with no sound under
   them), look at the levels yourself, then show them to the user and ask them to play one, once,
   in practice mode, and say what felt off (first impressions find what repeats hide). Review in the
   wiki's order: timing first, then blocks with no sound, dangerous patterns, vision blocks, parity
   breaks, representation and emphasis, unfair patterns, difficulty spikes, awkward patterns, fun
   (`references/mapping-wiki.md`, "Judging, testing and publishing"); report findings in that order.

**The audio is prepared first** (built in): official songs start their first block about 2 s in
and end about a second after the music is last heard. So the silence at the song's start is cut
down to 2 s, a song whose music starts at once gets a short silent lead-in (no block in the player's
face the moment the song starts), and the song ends 1.5 s after its music is last heard (30 dB
under the level it mostly plays at): the silence after that is cut, and a quiet tail (a fade-out
going on past hearing, a long ring or a noise after the last note) is cut and faded out over those
1.5 s (`quiet_tail_s`: how long the song went on after its music was last heard; `cut_end_s`). A
recording that starts or stops mid-sound (cut from a longer one) fades in over 2 ms there (no click
after the lead-in) or out over its last 1.5 s (0.5 s when it stops quietly), and one that stops at
once gets 1.5 s of silence after it (`fade_in_s`, `fade_out_s`, `tail_added_s`). Where a level's last
block would then come 2 s or less before the song ends (a song that stops on its last hit), silence
is added after it up to 3 s after that block (`end_silence_added_s`; the ranking criteria ask more
than 2 s, the mapping wiki plans 3-4 s). The game's `song.egg` is this
prepared audio; the timed lyrics move with it (pass the `.lrc` timed to the recording as it is).
The report's `audio_prep` says what was done (`shift_s`: how much later everything sounds than in
the recording). The audio is also brought to the loudness of the game's own songs (`loudness.py`:
-6 LUFS in the file, which the game plays 5 dB quieter, at its own songs' -11 LUFS; the report's
`audio.loudness`: the gain, and any peak limiting, at most 3 dB). Inside the song nothing changes:
a verse stays as much quieter than the chorus as the artist made it. With `--into` the song's audio
stays as it is (its levels are timed to it). When
its music starts at once, the new levels leave out its first 2 s or so and the report's `lead_in`
says so: offer `swap_audio.py --lead-in` (section G), which gives the song the same lead-in,
moves every level with it and gives the generated levels their opening beats.

**On the editor's grid** (built in): a new song's beats are put on its levels' whole beats, so that
every block on a beat or a share of one sits on an editor's grid lines, where a mapper puts it (the
wiki's audio set-up). Its audio gets a little more silence before the music, or up to 0.25 s less
(the music still starts 1.75 s in or more), so that the sounds on its beats fall on the grid's beats
(the report's `grid.lead_in_change_s`); the tracked beats, and the blocks whose sound is within 12 ms
of their place on the grid (the analysis times a sound to 11.6 ms), go on the lines. A band recorded
without a click drifts from one tempo (a live drummer): where its beat moves more than 30 ms against
the one tempo's grid, the song gets a **tempo map**, regions of steady tempo changing on bar lines
four bars apart or more, the first from 0:00 at the tempo the music starts at (the silence before the
music puts a whole beat of it there), kept only when it puts clearly more of the song's sounds on the
grid's lines than the one tempo's grid would (`grid.tempo_map`: where each region starts, and its tempo). A studio band's sounds keep one place in
the beat and get none, however a beat tracker wanders around them: its beats are that one grid's
(where a tracker followed a bass swelling after the kicks in a drop, took an outro's hits on the half
beats for the beat, or rushed and came back, they go back on it; the report's `studio_grid` says how
many, and names a part that keeps its tracked beats: an intro recorded off the rest's grid, an intro or
ending at a tempo of its own). The map times nothing: every
object sounds where it would without it. It is written as each format keeps tempo changes (v4:
`AudioData.dat`; v3: each level's `bpmEvents`, and `BPMInfo.dat` as the official editor keeps it); a
v2 song gets none (its levels would carry it as BPM events not every game version reads).
`grid.blocks_on_grid`: the share of the hardest level's blocks within 12 ms of a quarter or a third of
the grid's beat (the others are on sounds the voice or the band puts between them). A song with a tempo
map takes no `swap_audio.py --retempo`, and `idle_walls.py` leaves its levels; a v4 one takes no
`swap_audio.py` swap or lead-in either (to put another recording under it, build it again from that
one), and a v3 one's levels end up on one steady tempo after a swap (section G).

```
python scripts/create_song.py "<audio file>" --out "<folder>" [--lyrics <file.lrc>] [--moves <file>] [--look <file>] [--music-type pop|rock|hiphop|four_on_floor|ballad] [--instrumental] [--difficulties Easy,Normal] [--format v2|v3|v4] [--game "<Beat Saber folder>"] [--mark-custom] [--title T --artist A] [--folder-name N] [--seed N] [--dry-run]
```
Each level is built on its own from the audio, with that difficulty's own targets: rhythm
from the music's strong beats, moves bar by bar, two-hand hits on the strongest ones, every
block on a sound, arcs and arced bursts on the voice. `references/how-levels-are-built.md`
has every rule; read it to explain a level, not to run anything. `--derived` instead builds
Expert+ and thins it; `--style standard` uses only patterns common to human maps (no moves);
`--no-elements` leaves out arcs, chains and bombs. `--instrumental` for a song with no singing
(lrclib's result says `"instrumental": true`, or the user says so): a voice separator takes a violin
or a sax for a voice, and with this the generator follows it as the song's lead instrument all
through (kept with the song for later builds). `--mark-custom` ends the song's subtitle with
"[Custom]": for a song that is also one of the game's own songs (section J). **A song built again**
(from scratch, replacing one in the library) keeps its folder's name, and so its play counts, scores
and favourites (the game keeps them by folder name): when the output folder or the game's CustomLevels
has the song as this tool built it before (the same artist, and the same audio file or the same title
and subtitle) under another name (its title written otherwise then), the new folder gets that name, and
the report's `folder_kept` says so. Install it in place of the old folder (close Beat Saber; move the
old one aside first, ask the user). `--folder-name` sets the name yourself. **One Saber levels only on request**: a new song
gets Standard levels only; pass `--one-saber` only when the user asks for One Saber levels. It adds
them (every block for one saber, flowing as human One Saber levels do; how-levels-are-built.md, "One
Saber levels"), built with the same moves, lyrics and voice; the report's `one_saber` lists them.

**Read the report and tell the user, in plain words:** which moves (`moves`, `music_type`) and which
look (`look`, and why) were used; whether the voice was separated (`voice`, `parts`) and lyrics used
(`lyrics_gaps`, `lyrics_unwritten`, `lyrics_timing` and `lyrics_on_voice`: see below); where the
beat and the bars came from (`beat_model`, `bars_from`, `bar_notes`); whether a lead instrument (a
violin, a sax, a synth lead) plays where nobody sings (`lead`: how long; its held notes and phrases
get arcs as the voice's do, how-levels-are-built.md); what the audio prep did
(`audio_prep`); which elements suit the song (`elements`: how much it is sung, whether a lead
instrument holds its notes, and the factors for arcs, chains, walls and bombs, as official maps use
them: arcs where there is singing or a held lead, chains and walls mostly in rock, hip-hop and dance
songs, bombs mostly in electronic songs, hardly any of them in a ballad); each level's rating;
`density_catch_up` and `ladder_evened` when present (the steps each level was built busier, or calmer, to
keep the ladder even); `ladder_uneven` when two neighbouring levels still rate less than a step apart (a
song with few sounds: they play about the same, say so); `folder_kept` when the song was built before
under another folder name (below); per level `multi_hits` (stacks, windows and
towers the hard hits got: the wiki's bigger hits for bigger sounds), `sliders` and `njs_dips`, and
`njs_events` when the NJS dips in calm passages (format 4.1 only: the blocks float a little slower
there; ScoreSaber would not rank such a level); `long_intro` when the first thing to hit comes after a
long intro (the wiki suggests trimming it; no script cuts music: ask the user); `feel` when it is a triplet feel (blocks on the
thirds of the beat: a shuffle, a 6/8 song); `move_notes` (figures to redesign; a file with no
sections) when present, `moves_on_words` (where each move danced on its words was danced, or that
its words were not found) and per level `body_walls` (how many of the dance's leans and crouches got
their wall, and why the others did not);
`tempo_note` when the tempo it found is over 180 BPM: a dance song in double time and a fast rock song
sound alike to it, so when the song is felt at half (its dance, its video's counts), build it again with
`--bpm` at half and say so; the same when the beat model counts half a tempo found under 160 (a ballad
counted at double its beat: its levels come twice as busy as it moves). When even the top level is short of blocks
(Expert+ "feels like Expert" by density), the song has no more sounds for it and Expert+ differs by
speed (NJS): say so rather than filling it with blocks on no sound.

- **The song's timed lyrics** (do this with the moves for any song with singing): look the
  song up on lrclib.net, a free public lyrics database, by artist, title and length only:
  `https://lrclib.net/api/search?artist_name=<artist>&track_name=<title>`; save every result with
  `syncedLyrics` whose `duration` is within 2 s of the audio as an `.lrc` file of its own (results
  often share a length, and the first one can be the badly timed one); with several, compare them
  (**Badly timed lyrics**, below) and pass the best with `--lyrics <file>` (saved with the song as
  `.bsmapper/lyrics.lrc`). **Lyrics with no times**: when no result of this song has `syncedLyrics`
  but one has `plainLyrics` (its words with no time tags), save those as a `.txt` file and pass it
  with `--lyrics` all the same: the build times every line from the separated voice (it needs a
  separator and the word aligner, below), leaves out the lines that are not sung as written in this
  recording, and saves the timed lines as the song's lyrics. A line ending in a repeat mark ("x2") is
  sung that many times; section labels and bracketed notes are no lines. The report's `lyrics_timed`
  says how many lines were placed and why any were left out: tell the user the lyrics were timed from
  the voice. **Before deciding lrclib has no lyrics for a song**, search again with its
  title written other ways: lrclib finds a title as it is written, so a title written as one word
  finds none of the results that write it as two. Try its words joined and apart, other apostrophes
  and dashes (`'` and `’`, `-` and `–`), the title without its bracketed part, the title in the
  song's own script (a Persian or a Russian song), and `https://lrclib.net/api/search?q=<artist> <title>`
  (one search over every field). These also bring other songs: a result is this song when its artist
  and title match ours with letter case, spaces and punctuation left out. Save each as UTF-8
  straight from the response (`curl -o`, then read the JSON as UTF-8): passing it through a
  console can garble non-Latin lyrics (Persian, Russian, Korean...), and then no hook is found.
  What is not sung is taken out when the lyrics are read (built in): a section label ("Chorus
  x2") is no line, and when a quarter or more of the lines end in a bracketed phrase of
  three different words or more after the line's own words, those are translations and go (a
  sung echo, "(oh, yeah)", is short and comes now and then; a line that is all in brackets is a
  backing vocal answering the lead, and one word echoed over and over is an echo: both stay, even
  when a song has dozens). Look the file over anyway: other notes would mislead the word aligner and
  the hook search.
  **Lyrics that leave singing out.** With the voice separated, the report's `lyrics_gaps` lists
  stretches of 4 s or more where the voice sings but no line is (also printed as a warning). Synced
  lyrics often skip a repeated chorus, or have wrong times in a stretch; there the levels treat the
  singing as an instrument (no vocal entrances, no hook, no arcs). Where a label for a sung part
  ("Chorus 2x", not "Intro" or "Instrumental") stands for lines the lyrics do not write out, the
  voice's singing after it (before the next written line, up to 30 s for each time the label says
  it is sung) is mapped as singing with no words instead (`lyrics_unwritten`): vocal entrances and
  held notes, but no hook word or shout placed by its words. For each gap, and each stretch in
  `lyrics_unwritten`: if the lyrics show a skipped repeat, copy that chorus's lines in
  with times moved to where it is sung (line the separated voice up with the first chorus,
  `vocals.py` lists its notes), then build again; if the part is unclear, leave it out and say so. A
  gap can also be an instrument the separator took for a voice (a sax or synth lead in the intro or
  a solo): with no words there in the lyrics or the video, leave it. Without lyrics the vocal
  entrances come from the audio alone, which misses shouted or buried hooks. Tell the user whether
  lyrics were used.
  **Badly timed lyrics.** The result closest in length can still be timed wrong: lines that come
  faster than anyone sings (a stretch squeezed into a few seconds), most lines lasting under a
  second with the last one long before the song ends, or every line a few seconds early or late
  (timed to a version with a longer or shorter intro). The build prints `lyrics timing:` and the
  report's `lyrics_timing` says what it found (also a voice that sings on long after the last
  line, and a line sung after the pause the lyrics end it with: the line and its pause swapped in
  the file, so swap their two time tags there and build again). Then, and whenever lrclib has several results near the song's length, compare them all
  in one run on the separated voice:
  ```
  python scripts/align.py "<song folder or audio file>" --lyrics <a.lrc> <b.lrc> [...] --find-shift --summary --save <best.lrc>
  ```
  For each candidate it prints how many of its words the aligner is sure of (both looks, so a file
  timed a second early is not taken for a better one) and the same timing notes, and it names the
  best: the most sure words, less a little for each sung word another file has that it leaves out (a
  chorus, or the "oh-oh" chants the aligner is seldom sure of, which still get arcs; lines nobody
  sings, credits or an outro, count for nothing); of files about as sure, the one timed on the voice
  (where the aligner finds the lines' first words against their tags: a file timed early often gets
  a few more words sure) when it leaves out no more words; `--save`
  writes that one: build with it. Results with the same
  words but times up to a second apart are as good: the build moves the lines where they are sung.
  `--find-shift` first looks for the one constant shift that lines each candidate up with the voice:
  the voice's loudness picks the few shifts that fit it best (where the voice never stops, rap or a
  singer who sings on through the bars, they repeat every bar or two and the best of them can be a
  bar off), the aligner tries each, moves the surest a little while it gets surer, and the shift is
  kept only when the aligner is clearly surer of the words with it and it does not put the lines
  clearly further off the voice (it prints what it tried). When
  none of those is kept and the aligner is sure of under a third of the words as they are, it also
  tries a shift every 0.5 s within 8 s either way (the `grid`: lyrics timed to a version with a longer
  intro, where the loudness points elsewhere) and moves the surest the same way. Without
  the word aligner (torchaudio) it prints only each candidate's timing notes: take one with none. A
  candidate with crammed or squeezed stretches is wrong there whatever the shift: take another, or
  leave those lines out and say so. Files given with
  `--lyrics` are timed to the recording the song was made from, as lrclib times them; on a song
  folder the tools move them onto its audio (its lead-in), as they moved its own lyrics.
- **The song's own moves** (for every new song, before building, once the user said yes to the
  video: "First, once per task"): look at the song's official music video in the user's browser,
  read the dance count by count on the song's beat (a cookie or sign-in wall in the way:
  `references/song-moves.md`, "Getting to the video", says what to click and what to ask the user),
  and write it as this song's figures (poses on the counts: where each arm arrives and which way it
  moves, and where the body leans or goes down: walls make the player do it too) and the parts of
  the song each is danced in, by time or by the words a signature move is danced on (it then
  starts on the beat its first word is sung on, every time). The method and the file format are in
  `references/song-moves.md`; every song's figures come from its own video, so no two songs dance
  alike.
  Pass the file with `--moves <file>`; it is saved with the song
  (`<song folder>/.bsmapper/moves.json`) and found again on later runs. This skill ships no moves
  for any particular song: they are worked out per song and stay with the user's copy of it. With no
  moves file (no video, or the user said no to it), the song's **type of music** (detected from the
  audio: pop, four-on-the-floor, hip-hop, rock, ballad) picks general moves from
  `references/moves/library.json` (part of the plugin: never edit it; moves for a song go in that
  song's own moves file). Tell the user which it was (the report's `moves` and `music_type`).
  **When the measured type is clearly wrong** (a metal song typed a ballad, a ballad typed
  four-on-the-floor), pass the right one with `--music-type`. The audio finds only about half of
  rock and metal songs (metal with an orchestra or a choir over it, and rock with a kick on every beat,
  read as pop or four-on-the-floor): for a rock or metal band's song, pass `--music-type rock` unless the report
  already says rock. It sets the general moves (with no
  moves file), the look picked from the audio (with no look file), and how many chains, walls and
  bombs the levels get. The report then has `music_type` (the one used) and
  `music_type_measured`. The type the levels were built as, set or measured, is kept with the song
  (`.bsmapper/music_type.txt`), so levels made later (`--into`, `ladder.py`, `swap_audio.py`'s fills)
  are built as the same type, whatever a later version of the plugin would measure;
  `--into "<song folder>" --music-type <type>` sets it for a song already in the library. A song
  built before 1.7.1 without `--music-type` kept no type: its first `--into` keeps the type it
  measures, so when levels added to it come out as another type than its earlier ones (the report's
  `music_type`), pass the earlier one with `--music-type`.
- **The song's own look** (with the moves, in the same look at the video): the environment and the
  colours should fit the song. From the official music video (its setting, light, costumes, colours,
  mood); with no video (none, or the user said no to it), from what the song is (genre and era, the
  story of its lyrics and title, the artist's visual style) and the mood the tool measures (the
  report's `mood`: key, major/minor, energy, valence). Write a small look file for this one song
  (method, environments grouped by look, and format in `references/song-look.md`) and pass it with
  `--look <file>`; it is saved with the song (`.bsmapper/look.json`). With no look file a new song's
  look is picked from the audio's mood alone. The colours are checked so the hands stay easy to tell
  apart and visible and the walls show in the game (`color_notes`). Tell the user which look it was
  and why (the report's `look`).
- **Words placed exactly** (optional, with a separator and torchaudio: `align.py`): the timed lyrics
  are aligned to the separated voice (Meta's MMS aligner, a one-time 1.2 GB download; ask the user
  first), giving when each word is sung. Where it is sure, each chorus line's words get their place
  after the line's first hook word, and that place is used on every repeat. A word sung twice in a
  row ("zim zim", "tesh tesh") is an arced burst of doubles: both sabers cut both words, each
  carried by an arc from the first to the second (strong, not the strongest). A word it is not sure
  of gets no double rather than a wrong one. Lyrics in other scripts are romanized for it.
  `python scripts/align.py "<song>"` lists every word's time. The lines then start where the voice
  sings them: a line whose first word it is sure of starts there, the others move as the lines near
  them, or as the song's, when those agree (lyrics timed early or late all through, or in a part);
  the aligner then looks again with the lines there, in tighter windows, and each line keeps the
  look it fits better (how-levels-are-built.md, "The aligner's second look");
  the report's `lyrics_on_voice` says how many moved and how far, and the build keeps the moves in
  `.bsmapper/lyrics_on_voice.json` for check.py and the audit (the lyrics file stays as given). A
  line that runs on to the next line's tag over a pause in the singing (no empty tag before an
  instrumental) ends where the voice stops (`lyrics_stops`).
- **Words**: players often say "chain" for any rapid run of blocks. In the game a chain is one
  arrow block with a trail of slices cut in one swing; rapid separate blocks are a burst (short) or
  a stream (long). When a user's word could mean either, ask or show both; see
  references/elements.md for the names of everything in a level.
- Title/artist come from the file's tags or an "Artist - Title" file name; pass them if neither has
  them. Tags can be misspelled: compare them with the lyrics search result (or the official video)
  and pass `--title`/`--artist` when they differ. Store notes in the title go to the game's subtitle
  ("Sunrise (Radio Edit)" is shown as Sunrise / Radio Edit; also feat., remaster, version,
  soundtrack), "[Explicit]" is dropped. The folder is `<Artist> - <Title> (generated)`.
- The tempo is measured exactly (a steady grid over the whole song, ~0.03%; a whole BPM when its
  grid keeps within 5 ms of the measured one's from the song's middle to its ends, as for a song
  made at one; else the measured decimal, as the wiki keeps it), not rounded to the analysis frames.
  If it looks wrong (half/double what the user expects, or notes feel off the beat), rerun
  with `--bpm <value>`. A song written with a rounded BPM gets its exact one without moving
  anything: `swap_audio.py "<song folder>" --retempo`.
  Do not halve (or double) the tracked tempo on your own because the beat fit scores the
  other reading slightly higher: a song with a fast, driving hi-hat or snare is felt at the fast
  pulse, and at half the tempo its blocks follow the syncopated sixteenths and feel slow and
  on the wrong beats. Keep the tracker's reading and let the user's ear decide.
- `--hook-offset S`: when the user hears the hook's doubles land early (or late) against the
  singing, move the hook and the words placed after it by S seconds (later for S > 0). The hook
  is found by the hit it is sung on; a singer who comes in just after a hard bass hit can leave
  it a beat early. A hook shouted as a line of its own ("Go!") already goes where the voice
  starts it, and S moves it from there. Ask the user, do not guess.
- `--pace N`: every level N steps busier (about 10% more hits per step, with faster gaps and a
  little more speed) or calmer (N < 0), for a song that feels faster or slower than its density
  says ("it feels too slow" -> `--pace 1`). The ladder stays even. A level with no room for more
  hits (every sound its difficulty may use is taken: often Expert+, or a short song) only gets the
  faster notes: the report's `pace_no_room` lists those; tell the user.
- `--seed N` gives a different but equally valid variation.
- `--force` builds again over a song folder this tool made earlier (any other folder of that
  name is refused). The whole folder goes, its `.bsmapper` too: pass the same moves, look and
  lyrics files again (the copies in its `.bsmapper` will do). Ask the user first when they approved that song.
- Writes the newest format the user's game reads (`--format`: Limits), walls, a lightshow made for the song's
  environment with the lights it has, following the music by the BSMG wiki's lighting guides (the report's
  `lights`: what they follow, the drops with a dark beat before them; a v2 song is put in an older environment,
  as only v3 and v4 can light the newer ones: `references/song-look.md`, "Lights"; never Glass Desert, the
  360° environment), a cover (the art embedded in the audio file: mp3, flac, m4a, made square and 256-512 px
  as the mapping wiki wants, with Pillow; else a gradient; `cover_art.py <audio> <song folder>` gives an
  existing song its art) and Info.dat; converts mp3/wav/flac to the Ogg that Beat Saber needs.

## B. Fill in the missing levels of a song (easier AND harder)

This is the answer whenever a song the user already has lacks levels, in either direction:
it only has Expert+, it stops at Hard, it has no Expert, it is too hard or too easy.

```
python scripts/create_song.py --into "<song folder>" --dry-run      # plan, changes nothing
python scripts/create_song.py --into "<song folder>" [--difficulties Hard,Expert] [--moves <file>] [--look <file>]
```
- With no `--difficulties` it adds **every level the song is missing**: a song with only
  Expert+ gets Easy, Normal, Hard and Expert; a song with Easy to Hard gets Expert and
  Expert+; a song with only Normal gets the other four. It never touches a level that exists.
- Each level is built from the song's audio exactly as in section A (rhythm, moves, accents,
  spots, elements), on the beat tracked from the audio, the beat `check.py` judges timing by
  (none of the mapper's notes are used). The mapper's own grid is used only where it lands on
  the song's hits clearly more often, as on a song whose tempo changes (the report's
  `beat_grid` says which): a mapper's grid sits where their blocks sit, often a little after the
  hits, and some are typed a hair off the recording's tempo or set for another edit of it.
  A song with a **tempo map** (`BPMInfo.dat`, v4 `AudioData.dat`): the new levels follow it, and
  a v3 level also carries its tempos as its own BPM events, as the official editor writes them.
- **The levels stay in order.** Mappers disagree on labels (one mapper's "Hard" is another's
  "Expert"), so each new level is tuned, denser and faster or sparser and slower, until the
  rating model puts it above every easier level of the song and below every harder one. Where
  that order allows, it is also no busier than the song's own harder levels and busier than
  its easier ones, and a harder level is never sparser than the generated level below it.
- Read the report: each new level has `rated` (1 = Easy ... 5 = Expert+) and `in_order`.
  If `in_order` is false (the neighbours are too close, or a human "Expert" is already at
  the limit of what is playable), tell the user which level and why. A level's `density`, when
  present, says it plays fewer blocks than the song's own easier level (or more than its harder
  one) and why: most often the song has no more clear sounds for blocks, so it is harder by its
  speed. Tell the user.
- **`ladder_advice`** in the report (the dry run too): the song's own levels are off their labels
  (a "Normal" that plays like a Hard, a human "Expert" that rates like an Expert+, two levels the
  same), so the new levels are squeezed between them as labelled. Tell the user and offer
  `ladder.py` (section H) instead: it relabels or sets those aside and makes the rest evenly.
- A song with a **time offset** (a v2 Info.dat's `_songTimeOffset`) is refused: the game plays its
  levels that much off the audio, so levels built from the audio would be off its own levels by as
  much. `swap_audio.py` works the offset into every level when it moves the song onto audio (ask the
  user first).
- A level whose slot is taken is left alone even if it is empty (some mappers put a
  lightshow with no blocks in the Easy slot). Say so; replace it only if the user asks.
- **No lead-in** (the report's `lead_in`): the song's music starts at once, so the new levels
  leave out its first 2 s or so (a block the moment the song starts would hit the player in the
  face). Offer `swap_audio.py "<song folder>" --lead-in` (section G; with the user's own copy of
  the audio when they have one): silence before the music,
  every level, the mapper's too, moved later by exactly as much, and the generated levels given
  their opening beats. With the user's OK run it, check the song, then `--finish` it (`--into`
  refuses while a swap or lead-in waits).
- The new files are named `<Difficulty>Standard.audio.generated.dat`. Undo with
  `restore.py "<song folder>"`. After changing the song's moves, look or lyrics file,
  `--into "<song folder>" --replace` builds the song's audio-made levels again.
- **One Saber levels**, only when the user asks for them (`--into` alone adds Standard levels):
  `--into "<song folder>" --one-saber` adds the One Saber levels the song is missing
  (`<Difficulty>OneSaber.audio.generated.dat`; its two-hand levels stay as they are; `--replace`
  builds this tool's One Saber levels again). They are rated as One Saber levels are (without
  the crossover share: one saber cannot cross) and evened out against the song's own One Saber
  levels: one closer than 0.35 to the level below it, or to one of the song's own above it, is
  built a step or two busier or calmer (the report's `one_saber.ladder_evened`; each level's
  `rated`). Undo with `restore.py`.
- **`lyrics_moved`** in the report: the song's saved lyrics were in the recording's timing (a
  lead-in early); the build used them moved onto the audio. Tell the user, and offer to correct
  the song's `.bsmapper/lyrics.lrc` (move every time tag by the lead-in, with their OK).

## C. Alternative for easier levels only: thin the song's own map

Use this **only** when the user asks for an easier level that follows the mapper's own
notes and timing, or when the song has no audio file or the audio libraries are not available
(`--no-audio`; it runs without them).
It thins a harder human level, so it can only make levels **easier** than one that exists;
it cannot add harder ones. For every other "this song is missing levels" request use
section B. To the user both are "add the missing levels": do not present them as two features.

```
python scripts/generate.py "<song folder>" --dry-run      # plan, changes nothing
python scripts/generate.py "<song folder>" [--targets Easy,Normal] [--source Expert]
```
- Default: every missing difficulty below the hardest level. Never overwrites a human
  level; `--replace` only rebuilds its own `*.generated.dat` files.
- The blocks it keeps follow the rules of every generated level: one the harder level could put
  right behind or across another at its faster pace moves a lane, as `fix_cubes.py` would move it
  (with `--no-audio`, without numpy, they stay where the mapper put them).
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
  (`--no-fill` to leave gaps), each hand's swings alternating across the joins (a
  generated swing that would cut the way the mapper's last one did is left out). The
  labels say so, e.g. "Hard (<mapper> + generated)".
- Writes `<Artist> - <Title> (<mappers>)` (`(<mappers>, merged)` when that is a version's own
  folder: a song's id is its folder), moves the originals to
  `CustomLevels (merged originals)` next to CustomLevels (the game doesn't see
  it), and moves scores/favourites in PlayerData.dat (backup inside the merged
  folder's `.bsmapper/`). Scores of dropped levels stay with the archived originals. The merged
  song's other modes (One Saber, ...) are the base version's, so only its scores there move, and so
  are its records (moves, look, lyrics, type of music). A merge that fails half way puts the
  originals and PlayerData.dat back.
- Always show the dry-run table first (from → was → rated → now) and say which
  levels would be dropped; ask before merging if a dropped level matters.
- Undo: `python scripts/unmerge.py "<merged folder>"`. The originals come back, and each score
  of the merged song moves back to the level it was made from (PlayerData.dat is backed up first;
  a score with nowhere to go stays under the merged song's id). A merge written with `--out` moved
  nothing: there is nothing to put back (delete the copy). An unmerge that stops half way puts
  PlayerData.dat and every folder back as they were.

## E. Check and rate

```
python scripts/check.py "<song folder>"          # PROBLEM = real error, note = unusual for that difficulty
python scripts/difficulty.py rate "<song folder>" # 1 = Easy ... 5 = Expert+, comparable across mappers
python scripts/audit.py "<song folder>"           # second-by-second sync audit (--json: as data; --source: see below)
python scripts/sabers.py "<song folder>"           # every bomb's distance to the blades, as the preview swings and dodges them
```
Their times are the song's own audio's (as the game and the preview play it): for a generated song whose
audio got a lead-in or had silence cut at its start, both say by how much that is later or earlier than
the recording, its lyrics file and its video; take it off before comparing with them.
Besides the numbers per difficulty (`references/difficulty-rules.md`), check.py tests the mapping
wiki's and the ranking criteria's hard limits (`references/mapping-wiki.md`): multi-note hits (across
the swing, pointing different ways, a dot beside an arrow; none on Easy, two blocks at most on Normal
and Hard; sliders by the criteria), NJS events (within 25% of the base, smooth where blocks are in
view, no quick rises), walls (negative sizes, under 15 ms, over both middle lanes too low to crouch
under), arrows turned off their direction, bombs on one spot under 20 ms apart, more than five arcs at
once for a hand, red blocks in a One Saber level, objects outside the song, a hot start (under 1.5 s)
and a short outro (2 s or less after the last thing to hit: a note), and, for the whole song, a long
intro (a note), Glass Desert (the 360° environment) set for a Standard or One Saber level, and the
cover (missing, not square, under 256 or over 512 px: a note; `upgrade_song.py --cover` fits it).
Generated levels must pass them; in a human level they are notes (Glass Desert is a PROBLEM only in a
song whose levels that have it are all generated: the plugin chose it). **`--strict`** holds every level,
a mapper's and an official one too, to every rule a generated level keeps (their notes become problems,
each naming the fixer that mends it with `--strict`): for a user who wants downloaded levels as clean as
generated ones. The fixers take `--strict` too (`fix_cubes.py`, `fix_arcs.py`, `fix_wiki.py`,
`fix_walls.py`): changing a mapper's level that way is the user's call, so ask first. It also reports: a block
drawn twice (the same moment, spot, colour and direction: a copy in the file, which the player sees
as one block) as a PROBLEM in any level, a mapper's too (`fix_cubes.py` takes the copies out); a block
right behind another on the same spot, of the other colour, or of its own colour straight in front
of the eyes (the middle row's two centre lanes; not when one swing cuts both); in One Saber levels,
a block hidden on screen behind a nearer block for half its time there or more (the preview's own
camera: one saber keeps to a few lanes and the eye looks down them; human One Saber levels have 2
such blocks in 7,690). In a human-made level these are notes (the mapper's choice), except the copy.
Without `--levels` it also notes each ladder, Standard and One Saber, where two levels are out of
order or about the same level (rated as `difficulty.py rate` rates them, One Saber levels without the
crossover share); offer `ladder.py` (section H) for those. Each level's line shows its rating. A
measure off the usual range for the level's name (swings a second, the busiest 4 s, reaction time,
"by density it feels like") is a note only where the rating, which weighs every measure at once, reads
the level as another difficulty: then one note gives the rating and those measures ("rated 4.21: it
plays like Expert, as ..."); `--json` keeps each such measure under `feel`. NJS events in a level the
plugin made are no note (its build report says once that ScoreSaber does not rank them).
**Timing against the music** (check.py, from the song's audio and its separated voice and parts when
cached; `timing.py`): in a level made from the audio, a block with no sound under it (no hit,
syllable or buried hit of a separated part within 50 ms, where the voice starts a shouted word
counted as a syllable too, outside a steady run of blocks) or off the
beat on a faint sound (more than 30 ms off the beat grid's quarters and thirds, weaker than most
sounds around it, a part's buried hit included, and not a syllable the voice attacks) is a PROBLEM; in any level, so a human-made one too, a whole level or a stretch of
it that comes early or late is a PROBLEM when two measures agree (the lag that lines the blocks up
with the music, and the blocks' distance to the beat grid; either alone is fooled now and then by
a voice ahead of the beat or dense sixteenths). Good human maps sit about 10 ms after the
detected hits, so offsets are measured from there. Players feel 30 ms; a level "going out of
sync in the middle" is a drifting stretch. `fix_timing.py` puts it right (dry run first):
```
python scripts/fix_timing.py "<song folder>" --dry-run   # what it would re-time or move
python scripts/fix_timing.py "<song folder>"             # then for real (undo: --undo)
```
It works on the Standard and One Saber levels, as check.py checks them. It re-times a drifting level
or stretch as a whole (every block, bomb, wall, arc and chain, and in v2/v3 files its lights, by the
measured lag, so the patterns stay exactly as mapped; what the correction does not reach keeps its
beats exactly; a level thinned from it takes the same correction), and in levels made from the audio
moves each off-time block onto the nearest sound in time within 0.2 s (one on the beat first, else a
clear hit or a sung syllable) or takes it out (an arc's landing block only snaps onto the beat; an
arc's or chain's first block is never taken out), then smooths the flow as fix_cubes does and cuts
the walls as `fix_walls.py --only-generated` would (a wall a moved block now stands beside, and any
other it would cut). A block still off time after that gets a second look, smallest
change first: onto another sound in time, or onto a beat (a quarter or third) with a sound within
50 ms, up to 0.25 s away, else taken out. A bomb a moved block leaves on a saber's path moves to a
free cell or goes, as in fix_cubes. A level is changed only when its timing gets better and nothing
else gets worse (the preview's marks, the ladder's order); what it cannot do it says. Re-timing a
human-made level needs the user's OK, like any change to their levels.
**Audit every generated song before showing it** (`audit.py`): it checks every block and double
against the music and the separated voice (within 50 ms of a hit or a syllable attack; a steady run
of blocks and an arc's landing block need none, as in check.py), every arc against the voice (it
starts where a held note starts or on the hook's hit the word is sung on from, the voice sings under
it, it lands as the note ends on a block; one on a hook's hit that ends before the word is sung, over
silence or over an instrument's run left in the voice stem, is listed with when the word starts; a
flow arc, from a block to that hand's next block cut the
other way, passes where the voice sings through it or, outside the sung lines, a lead instrument
holds its note), every held note the level should follow (one that ends where no sound is in time to
land on gets no arc, by design), and every shouted one-word line (a down double on the shout, also
when it is sung on from the line before without a breath); a One Saber level, its blocks' timing only
(the voice's rules are a two-hand level's). For a song made from a recording whose
start was not changed (no `shift_s` in its `audio_prep`) you may pass the recording with `--source`:
converting it for the game changes which hits a detector finds a little. Where the prep cut or
padded the start, the recording is not on the song's timeline, and `--source` is ignored (it says
so). Fix what it lists before asking the user to play; held notes among powerful doubles show as "by
design", and so does what the build left without an arc on purpose (a held note past the level's budget
of voice arcs, singing under a dance danced on its words, a sung ending or hook word whose arc would take
a powerful double's down cut, singing the arc maker found no way to follow, with each hand's reason: the
build's record in the song's `.bsmapper/voice_record.json`, read while the song keeps the audio it was
built on, or that audio written again on the same clock by `upgrade_song.py`). Read those reasons too: a reason that comes up again and again is a fault to fix. Users notice arcs
that start or end off the voice and blocks off the beat at once, and stop
reviewing. Mention problems in the user's human-made levels; fix them only when the user asks. For
"notes inside walls" use `fix_walls.py` (dry run first). It removes mod-placed wall art
(Noodle/Mapping Extensions), which the unmodded game draws in the lanes, and cuts walls a block
passes through or is hidden behind, walls right beside a block on the side its swing comes from, and
walls that keep the player from a block (a crouch wall over a middle- or top-row block, a one-lane wall in
a middle lane with the block in its lane or beyond it), each just around that block, so check.py and
the preview find none of these left (a wall one row high hides only the blocks in its row). It never
touches blocks, and it backs each file up first. Levels this plugin generated are left alone unless
`--generated` (those too) or `--only-generated` (only those). In those, and with `--strict` in every
level, a wall to dodge in the first 1.5 s (a hot start, by the ranking criteria) goes when it is over by
2 s, else it starts at 2 s; blocks and bombs that early are only listed (the song needs a lead-in:
`swap_audio.py --lead-in`).
```
python scripts/fix_walls.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_walls.py "<song folder>" --undo      # put the original level files back
```
**Note speeds** (NJS): the plugin keeps Easy at 10, Normal 11-12, Hard 12-14, Expert 14-17 and Expert+ 16-19
(`bsmap.NJS_RANGE`), each level a step (1) faster than the one below it; check.py names a level out of them (a
problem in a generated level, a note in a mapper's or an official one, many of which keep 10 from Easy to Hard).
`fix_speed.py` puts a song's levels in them, the least change that does: a level in its range and faster than the
one below keeps its speed. Its reaction time stays where the wiki's jump allows (at most 1200 ms, 24-30 m), and
only Info.dat changes. Generated levels by default; `--all-levels` changes a mapper's or an official level's speed
too: only when the user asks for it.
```
python scripts/fix_speed.py "<song folder or CustomLevels>" [--all-levels] --dry-run   # then without --dry-run
python scripts/fix_speed.py "<song folder>" --undo                                    # Info.dat as before
```
Names the game's font has no letters for (Cyrillic, Greek, Persian, Japanese...) show as "?" in the song list:
check.py notes them, and `create_song.py` writes Cyrillic and Greek names in Latin letters (`bsmap.game_text`; the
report's `names`); for other scripts pass `--title`/`--artist` in Latin letters.
For an older **generated** song that `check.py` or the preview flags for quick crossovers, blocks
hidden behind another (vision blocks), swings blocked by another block, flow breaks, arcs whose two
blocks swing the same way, bombs on a saber's path or on an arc's, One Saber blocks hidden on
screen, or two-hand hits cutting opposite ways in the top row, use `fix_cubes.py` (dry run first)
instead of building it again: an approved song stays the song the user liked. A two-hand hit cut
opposite ways in the top row (a pose with one hand turned over: a figure come into on the other
swing, in songs generated before 1.5.3) is put right around it: over a few seconds one hand's blocks
turn over (the same spots, cut the other way; an arc between two of them turns too), or that hand
sits the pose out and the other plays it alone, whichever costs the flow least. It never makes a
flow break and keeps the hands' same-way repeats and sharp turns within check.py's limits; the
level is checked again as check.py checks it, and where the repair would bring a note or problem it
did not have (a ladder note too: two neighbouring levels about the same level), or cost a level
already below its density range more than 2% of its swings, it turns blocks only, else leaves those
poses (the report's `torn_turned`, `torn_sat_out`, `torn_check`). A
bomb on a saber's path moves to the nearest free cell at the same moment, or goes; a bomb on an
arc's path goes (bombs are only decoration in a generated level; the arc stays).
A One Saber block hidden behind a nearer one (as check.py and the preview judge it: at the speed the
level's NJS events set) moves where it shows, else the block in front of it does:
another lane of its row or a spot of another row (Easy and Normal keep to the two bottom rows), the move
that adds least to the hand's reach first (never into, behind or beside a wall). A block drawn twice loses its
copy in every level, a mapper's too: that is a file error, not style (the report's
`copies_removed`). It runs the same passes a new build runs, but keeps two-hand hits whole: a single
block in the way of a double moves, and between two doubles the later one moves as one piece (shape,
row and cut directions kept). Arcs and chains move with their blocks; an arc whose two blocks swing
the same way and cannot be turned is taken out (its blocks stay; the report's `arcs_removed`). A block
the passes take out goes back on the nearest spot of its hand's grid that breaks no rule and leaves
the flow no worse (taking the up out of down-up-down leaves down-down); only one with no such spot
is taken out (it says how many). A two-hand hit whose hands swing into each other is parted: one
block moves, else both (two blocks cutting inwards on one row: one up, one down), else, on Easy and
Normal, whose two rows leave no room for that, the smallest turn out of the inward cut that keeps
the hand's flow (both blocks, side by side). A stack (two blocks of one hand at one moment) is one
swing: it blocks nothing of its own and moves whole. v2, v3 and v4 files. Moved blocks may
land by a wall, so run `fix_walls.py --only-generated` after it (it leaves every human level as it
is: hidden and swing-side walls there are the mapper's style) and check again. Changing an approved song needs the
user's OK.
```
python scripts/fix_cubes.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_walls.py "<song folder>" --only-generated --keep-mod-walls
python scripts/fix_cubes.py "<song folder>" --undo      # put the levels back as they were
```
Arcs that end with no block of their colour read as broken (check.py reports them; in a
human-made level as a note). `fix_arcs.py` (dry run first, any level, v3 and v4) ends each on a
block or takes it out, whichever suits: a block a hair off (rounding) becomes its end (one on another
spot only with the way to it clear); the hand's
next block within a beat, the way to it clear, becomes its end (mappers let arcs trail off just
past the beat); else a block is added at its end where one fits (on the map's beat grid, read
from its own blocks there; the hand free, the spot free, the flow still alternating); else the arc
goes. An arc that runs on into another arc of its colour (a ribbon of arcs) is fine; dropping a
ribbon's last arc is redone until the ribbon lands or goes. In v4 files an arc has its first
block's colour (its end shape may name another). In a level this plugin made (with `--strict` in
every level) it also takes out an arc with a block in its way (on its curve, or the hand's next block
crowding where it lands: the preview's "arc" mark); its blocks stay. Changing a human-made level needs the user's OK.
With `--follow-voice` (levels made from the audio, v3 and v4 files, the voice separated already and the
song's timed lyrics in `.bsmapper/lyrics.lrc`) it also gives every held note, hook word and sung
line ending the audit lists with no arc the arc a new build gives it (`voice_arcs.py`: that
hand's blocks there make way, at most six, and a landing block goes on a sound where the singing
stops; the other hand keeps the beat; where the hand has only a dot where the singing starts, the
dot turns into the swing its flow needs, and where it has no block there, one is added on the
voice's attack, bottom row on its own side; both undone when the arc does not stay), and makes a
hook word's arc that lands before the word stops again to where it stops. The report counts the
blocks it added (`first_cubes_added`) and the dots it turned (`dots_turned`). A level is changed only if the audit's items drop and nothing
gets worse (preview marks, same-way arcs, blocks out of time, the ladder). Each item it leaves
without an arc is printed with each hand's reason (its block too early or too late for the
singing, no landing cut that turns far enough and swings the other way, the audit's items not
dropping...): tell the user which stay and why. It takes blocks out of an approved song (and adds or
turns an arc's first block): ask first.
```
python scripts/fix_arcs.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_arcs.py "<song folder>" --follow-voice --dry-run   # arcs over the singing, older generated songs
python scripts/fix_arcs.py "<song folder>" --undo      # put the levels back as they were
```
The mapping wiki's and the ranking criteria's limits that check.py lists (multi-note hits, sliders,
bombs on one spot, flash or fake walls, blocks turned off their direction) in an older generated song:
`fix_wiki.py` (dry run first) mends each the least way that keeps the hit. An awkward hit's arrows are
turned one way (the one that flows best from the hand's cut before into its cut after); a hit the level
may not have becomes a stack of two along the cut, else one block (the one the hand's path passes
closest; on Easy and Normal one in the two bottom rows first); a slider keeps what the criteria allow;
a bomb less than 20 ms after another on its spot goes, and so does a flash or fake wall; a turned block
is set straight. A block an arc starts or ends on is never taken away and turns with its arc; a chain's
first block stays. A change is kept only when the problem goes and no other comes (the preview's marks
too); what it cannot mend it lists (LEFT). Levels this plugin made, every level with `--strict` (ask
first); v3 and v4 files (a v2 level is listed and left).
```
python scripts/fix_wiki.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_wiki.py "<song folder>" --undo      # put the levels back as they were
```
Each fixer's `--undo` puts back the files as they were before that tool first changed them (when
another tool changed a file between two of its runs: before its latest run, and the message says
what to undo next). A file another fixer, `idle_walls.py`, an evened ladder (`ladder.py`, not
undone) or a hand edit in an editor changed after it stays as it is, and the message says what to
undo first; `--undo --force` puts it back anyway (not over a waiting ladder), which loses that
change (say so and ask first). While a swapped recording waits, `--undo` or `--finish` that first.
`restore.py` puts back the original of every file and takes out the added levels.

The rating model orders levels of the same song correctly 99.8% of the time
(held-out songs); exact labels differ between mappers, so expect ±1.

## F. Preview and review (in Claude, before playing)

After making or adding levels, offer a preview of them. Before you call your own levels finished,
look at them yourself ("Reviewing your own levels", below): that is your own work, not something to
post.

**When the user asks to see a song** ("show me ...", "open the preview"), put the page in front of
them as fast as you can, and do nothing else:
1. Stop the preview server you started earlier, if one still runs (one song at a time).
2. Start `python scripts/preview.py "<song folder>" --serve` as a background command. It prints
   `{"url": ...}` at once; the page itself comes a few seconds later, when it is built.
3. Open that address exactly as printed, with nothing after it (no `#level=` or `t=`), in your
   browser pane (the Claude desktop app's), even when the pane already shows it: a page left from
   before can hold another level and place. With no browser pane, add `--open` to step 2.
4. Say in one line which song is open. It opens paused on Hard (or the level nearest to it) at
   the start of the song; the user presses play.

Post nothing else: no screenshots, stills, files, tables or reviews, and no other level or place,
unless the user asks for them.

```
python scripts/preview.py "<song folder>" --serve [--difficulty Expert]   # run in the background; prints {"url": ...} at once
python scripts/preview.py "<song folder>" [--out <file.html>]            # one self-contained file (audio packed in) to keep or share
```
- `--serve` runs a small server on this computer only (127.0.0.1, default port 8765, any free one if
  taken). Start it as a background command and read the `url` it prints first; the levels' report
  follows when the page is built. The page is built again when the song's files change, and it
  **reloads itself when a level file changes** (once the files have settled), keeping its level and
  place, so regenerated levels appear by themselves. A page that another song's server takes over
  starts afresh instead. Stop the background command when done. It only reads the song folder.
- A local file (`--out`) opened in a preview pane may be shown as a still snapshot with no
  sound, so use `--serve` for anything interactive.
- The page: the levels in 3D with the song, in the game's colours and lighting, with sabers,
  hit sounds, a level picker with each level's rating and problem count, side-by-side
  compare, and a review panel listing every problem (click one to jump there). Everything
  it shows, its keys and its view options: `references/preview.md`. **Defaults:** every view
  option on, hit sounds on, and the page opens on Hard (or the level nearest to it) at the start
  of the song; change these only when the user asks (`--difficulty`, or address settings such as
  `&sabers=0`).
- Marked: every problem check.py reports for a level, by check.py's own rules, on its block (or
  at its moment: a wall's, a bomb's, an NJS event's): blocks in walls, outside the grid or turned
  off their direction, two blocks on one spot, bombs on a block, hands swinging into each other,
  crossed hands, a swing blocked by another block, flow breaks (a hand cutting the same way, < 90°
  apart, within 0.75 s; a dot is the swing the flow needs, the other way from the hand's cut before
  it, as the plugin builds levels; a dot the hand comes in on after a rest of 2 s goes either way),
  blocks hidden behind a wall, a wall on the side a block's swing comes from, blocks a wall keeps
  out of reach, a red block in a One Saber level,
  multi-note hits and sliders against the mapping wiki and the ranking criteria, NJS events against
  the wiki, arcs curving through a block, ending with no block or swinging the same way, more than
  five arcs at once, bombs where a hand reaches or stacked on one spot, walls against the format's
  rules, a hot start, objects outside the song; bombs
  on a saber's path (`sabers.py` moves the sabers exactly as the page does: in a generated level
  a bomb a blade swings within 0.4 m of, winding up, cutting, following through or waiting
  between cuts; in a human one a bomb the sabers cannot get around even dodging, a block cut
  right there); and
  the timing against the song (as check.py: blocks with no sound under them or off the beat on
  a faint sound in levels made from the audio, and where its blocks sit on the music's beat, a
  level or stretch early or late in any level). And the page's own: bombs on an arc's path. check.py's
  notes (warnings) are not marked: rates and shares over the whole level, bombs right next to a
  block, two hands cutting opposite ways in the top row, odd or cluttered hits, towers one after
  another, the song's end; nor the song's own problems (Info.dat, files, look) and the ladder's:
  run check.py for those.
  With Dodge on the sabers ease aside around every bomb they can, keeping 0.4 m from its centre
  (its spikes reach 0.3 m). An older generated song with bombs on a saber's path: `fix_cubes.py`
  moves each to a free cell at the same moment, or takes it out.
  **Severity**: a block in a wall or outside the grid, two blocks on one spot, a bomb on a block,
  a red block in One Saber and anything out of
  time are problems in any level; everything else is a problem in a
  generated level (it promises the strict rules) but only a **style note** in a human one,
  where mappers break those rules on purpose (Y hides style notes). Say it that way to
  the user: a human level full of style notes is not a broken level. Generated levels
  should have no marks; a rare flow break on a very busy Expert+ is a block where every
  direction that turns far enough would block another block or clash with the other hand.

**Reviewing your own levels** (open the served URL in your browser pane). Three tools are for
you only, not shown to the user (no switch, no key): **hand paths** (each hand's line to its
next block: long reaches, crossovers, zig-zags), the **contact sheet** (the next 12 hit moments
in one picture) and the **loop** (play a stretch again and again):
- Settings go in the address: `#level=Hard&t=62.5` (or `beat=128`: beats on the level's tempo map, as
  `seekBeat` and `problems()` count them), `&compare=Expert`, `&strip=12`
  (contact sheet from that moment), `&sabers=0` (sabers off), `&paths=1`, `&loop=60-68` (seconds),
  `&style=0`, `&fx=0` (plain look), `&dodge=0` (a still view). One screenshot of a contact sheet
  with sabers shows 12 hit moments, where both blades are, and any marks.
- `window.preview` in the page: `levels()` (ratings, problem and style-note counts, stats),
  `problems()` (index, time, beat, `sev` error/style, kind, text), `gotoProblem(i)`,
  `nextProblem()`, `level(name)`, `compare(name)`, `seek(t)`, `seekBeat(b)`, `strip(n)`,
  `sabers(on)`, `dodge(on)`, `head(t)` (the lean/crouch at a time), `paths(on)`, `styleNotes(on)`,
  `effects(on)`, `loop(a, b)` (`loop(null)` ends it), `play()`, `pause()`, `state()` (includes a
  `link` to the current view).
- Loop: read `levels()` and `problems()`, look at the contact sheet around each problem
  and at a few ordinary stretches, compare neighbouring levels for the step in difficulty.
  Fix by regenerating (`create_song.py --into ... --replace`, another `--seed`, a better
  moves file, or `--difficulties` for one level); the open page picks up the new files by
  itself. Then tell the user in words what you looked at and what changed. Your screenshots
  stay with you: post one only when the user asks. When you are done, open the plain URL
  again, so the pane is left on Hard at the start of the song.

## G. Put the user's own recording under a song

```
python scripts/swap_audio.py "<song folder>" "<audio file>" --dry-run   # how it lines up
python scripts/swap_audio.py "<song folder>" "<audio file>"             # swap (old files wait)
python scripts/swap_audio.py "<song folder>" --finish                   # delete the old audio for good
python scripts/swap_audio.py "<song folder>" --undo                     # or put everything back
python scripts/swap_audio.py "<song folder>" "<audio file>" --remake    # not the same recording
python scripts/swap_audio.py "<song folder>" --refill 96.6-194.2        # make filled parts again
python scripts/swap_audio.py "<song folder>" --retempo [BPM]           # exact BPM, nothing moves
python scripts/swap_audio.py "<song folder>" --retempo --undo          # put back what --retempo changed (--refill --undo too)
python scripts/swap_audio.py "<song folder>" --lead-in [--dry-run] [--no-fill]   # silence before the music, levels move
python scripts/swap_audio.py "<song folder>" "<audio file>" --lead-in   # the same, the audio made from the user's copy
```
- **Lead-in** (`--lead-in`, for a song that already has levels; a new song gets one when it is
  built): when the music starts at once, silence is added before it so it starts about 2 s in, in
  whole beats, so every level keeps its beat grid; a much longer silence at the start or end is cut,
  never into a level's objects (the first stays 2 s in or more, the last ends a second before the
  end or more). Every object of every level and mode, the lights, the song's lyrics and moves files,
  the preview start and a Cinema video's offset (`cinema-video.json`) move by exactly as much (what
  falls before a cut start goes), and the
  voice separated from the old audio moves with it, as do the sounds heard in it
  (`.bsmapper/sounds.json`: the moved audio, analysed again, misses a few faint hits, and the checks
  would call their blocks off the music). The report gives `lead_in_s` (in beats: `lead_in_beats`),
  where the music and the first object start now, and each level's problems (the same as before). It
  changes the mapper's levels too (only their timing): ask the user first. The generated levels
  (this plugin's, made while the song had no lead-in) leave out the music's first seconds; they then
  get their **opening from the audio, the rest of each level kept as it is**: the blocks, arcs and
  chains of the level `create_song.py --into --replace` would make now, up to a beat before the
  level's own first object, the last of them left out until each hand flows on into the level's own
  blocks as in a generated level and the join has no problem the level did not have (the report's
  `opening`: blocks added per level, none where none fit). `--no-fill` leaves the openings empty;
  building the levels again (`--into --replace`) is the other way, but it changes their whole
  layout: only when the user asks. The old audio and files wait as after a swap: check the song,
  then `--finish` (or `--undo`). The song's audio is encoded once more (Ogg Vorbis, quality ~0.7).
  **When the user has the file the song's audio was made from**, or another copy of the same
  recording and edit (a bought MP3 that was swapped in earlier), give it too
  (`"<audio file>" --lead-in`): it is lined up with the song's audio to the sample (the report's
  `source`: offset and match), and the new audio is made from it, encoded once instead of a second
  time; songs converted at a lower quality gain from it. It is refused when it is not the same
  recording and edit (another edit, a rip that drifts): swap it in first, then add the lead-in.
- Lines the old recording up with the new one in 4-second pieces, keeps the pieces that
  form long steady stretches (a chorus that matches another chorus for a moment is ignored),
  and follows a slow drift (a rip that runs 0.3% fast). Moves every object of every level and
  mode, lights included, onto the new recording; what the new one does not have is dropped.
- A song's **tempo map** (v2 `BPMInfo.dat`, v4 `AudioData.dat`) times its levels in the game.
  Levels added on a plain grid later (merged in, or made by this tool) may not follow it: each
  level is read the way that fits the old recording best (the report's `timing`), and all end
  up on one steady tempo over the new recording, with a matching single-region tempo file.
- **Longer recording** (album version of a radio edit): the new parts are filled from the
  audio-only generator on the song's beat grid, with a second of rest at each join. Each level
  is filled from the generated difficulty whose density there is closest to the level's own,
  going up the ladder (never the same fill for two levels when one within 25% is free), and never
  from a harder one than the level itself (its patterns would break the easier level's rules).
- **Check the filled parts**: the report's `timing` gives the signed distance to the music of
  the moved part and of the filled part for each level, and warns when they differ by more
  than 25 ms. Look at it every time: a fill off the beat while the rest is on it means the
  grid was wrong (fix: `--refill`).
- **Different recording** (another remix or edit, a sped-up rip; the swap refuses with "not the
  same recording"): `--remake` makes the Standard levels again from the new audio at its own
  tempo, and borrows the phrases the old human mapper used most as moves of the song
  (`mapper_moves.py`; `--no-style` to skip). The level author becomes beat-saber-mapper. The levels
  of other modes (One Saber...) were mapped to the old recording: they wait with it (the report's
  `other_modes_set_aside`); offer `create_song.py --into --one-saber` for the new one.
- AI-made levels (`*.generated.dat`) from an edit that was much shorter are better made again
  from the new audio (`create_song.py --into ... --replace`) than filled.
- **A song with a time offset** (a v2 Info.dat's `_songTimeOffset`: its levels play that much off
  its audio): `create_song.py --into` and `ladder.py --apply` refuse it, and `upgrade_song.py`
  leaves its length and end. Swapping it onto its own audio file
  (`swap_audio.py "<song folder>" "<song folder>/<its audio file>"`) works the offset into every
  level, each object sounding when it did, and sets it to 0 (the audio at the game's loudness, as
  in every swap); their messages name that command. It changes every level file: ask the user,
  then `--finish`.
- The old audio and files wait in `.bsmapper/audio-swap-pending/` until `--finish` (the user
  checks the song in the preview first) or `--undo`, which puts back the whole song, `.bsmapper`
  too. Earlier restore points belong to the old timing, so they wait there too and go with
  `--finish`; the song's own records stay (its moves, look, type of music and instrumental mark).
  `--dry-run` works with every action (`--finish`, `--undo`, `--retempo`, `--refill` too).

## H. Even out a song's ladder (its difficulty spread)

```
python scripts/ladder.py "<song folder>"            # the plan
python scripts/ladder.py "<song folder>" --apply [--keep Hard] [--rebuild Easy]
python scripts/ladder.py "<song folder>" --undo
```
- Rates every Standard level and plans an even ladder (each level a clear step above the one
  below; neighbours closer than 0.35 count as the same level). A human level far from its
  label moves to the label it plays like when that slot is free or AI-made (a "Normal" at 3.1
  becomes the Hard, an "Expert" at 5.1 the Expert+). Of two human levels that are the same
  level, the one further from its label is set aside; so is an Easy above 1.6. The hardest
  human level always stays. AI levels that do not fit are made again.
- The free slots are made from the audio, tuned to fall evenly between the levels that stay
  (a new level between two others aims at the even point; next to one on one side only, it
  keeps about 0.6 per difficulty from it).
- When the level made above the hardest human level still rates less than 0.35 above it (the song
  has no more sounds for a harder one), the human level moves up into that slot (a mapper's "Expert
  (name)" becomes "Expert+ (name)"), the level made there goes, and its old slot is made between the
  levels below and it (the result's `lifted`, with why). `--keep` on that level keeps it where it is.
- **One Saber levels** have a ladder of their own, rated the same way without the crossover share
  (one saber cannot cross). Of two One Saber levels closer than 0.35 or out of order, the one this
  plugin made (the higher one when both are) is made again from the audio, built between the One
  Saber levels that stay, a step or two busier or calmer; a mapper's or an official One Saber level
  is never changed (two of theirs too close: said, and left as they are). The plan's `one_saber`
  lists the ratings and what is made again and why, the result's `one_saber_now` the new ratings,
  `one_saber_notes` a level made again that gained little (the song has no more sounds for a busier
  one) and `one_saber_uneven` a pair still too close. The old file of a level made again is set
  aside with the rest.
- Show the plan and ask before `--apply` when human levels would be set aside: they are the
  mapper's work (kept in `.bsmapper/ladder-<time>/`, `--undo` puts them back).
- `--apply` is all or nothing: a build, or a step after it, that stops (an error, an exit) puts the
  song back. A plan that builds levels on a song with a time offset (`_songTimeOffset`) is refused
  before anything changes, as `create_song.py --into` refuses it (section G: its own audio swapped in
  works the offset in). `--undo` puts back the whole
  song (the song's records in `.bsmapper` and a lightshow the build wrote over too), the latest
  ladder only while the files it left (Info.dat, the levels it made) are still as it left them. When another tool changed one since (a fixer, levels added with
  `--into`, `upgrade_song.py`), it changes nothing and names the files: undo that change first, or
  `--undo --force`, which loses it (say so and ask first). Neither runs while an audio swap waits.
- Check every swapped or new song's ladder; mention flat spots and offer this.

## I. Walls for idle stretches

```
python scripts/idle_walls.py "<song folder>" --dry-run [--min-gap 8] [--levels Easy,Hard]
python scripts/idle_walls.py "<song folder>"            # --undo puts the files back
```
Stretches of 8+ seconds with no blocks (a spoken intro, a break; not the song's end) get walls
on the bars of the level's own grid, leaving the last two beats before the blocks clear: a side
wall every other bar on Easy, one per bar on Normal (now and then a corridor), side and centre
walls on Hard, plus a crouch wall every fourth bar on Expert and Expert+ (the centre and crouch
walls a little after their beat, crouches short and 3 s apart at least, as the mapping wiki asks:
the body follows the music a moment later). Silent bars stay empty;
stretches the mapper already filled with walls (a quarter of the time or more) are left alone, and
new walls keep clear of the mapper's own. v2, v3 and v4 levels without tempo changes.

Levels the generator builds have this built in, following the music: a stretch with no beat to
play (no drums, no singing, weak beats or hardly any sound) gets walls on its sounds instead of
blocks, the song's loudest four bars show the beat with walls beside the track, and a stretch of
8 s or more still left without blocks while the music sounds (a held chord) gets this tool's walls
(`how-levels-are-built.md`, walls). This tool is for human maps and for songs built before that.

## J. Older custom songs: loudness, length, quiet endings, covers, and a mark for songs the game has too

```
python scripts/upgrade_song.py "<song folder or CustomLevels>" --dry-run   # what it would do, per song
python scripts/upgrade_song.py "<song folder or CustomLevels>"             # --loudness, --length and --tail
python scripts/upgrade_song.py "<song folder>" --mark-custom               # or --unmark-custom
python scripts/upgrade_song.py "<song folder or CustomLevels>" --cover     # a cover square and 256-512 px
python scripts/upgrade_song.py "<song folder or CustomLevels>" --undo      # the latest run, put back (--dry-run: what it would)
```
- **`--loudness`**: the game plays its own songs at -11 LUFS and turns every custom song down 5 dB,
  as if it were at -6. A custom song made quieter or louder than that sounds quieter or louder
  than the game's own songs. This brings its audio to -6 LUFS in the file (the gain the whole song
  gets is the same everywhere; inside the song nothing changes), with peaks limited where the gain
  would clip them (at most 3 dB of limiting: a song that needs more stays that much quieter; the
  report's `quieter_by_db`). A song within 0.5 dB is left as it is, and so is one this brought as
  far as its peaks let it before (a second run limits nothing twice). Its separated voice and sound
  analysis come along (no new separation). `python scripts/loudness.py "<folder>"` measures songs
  without changing them (`vs_game_songs_db`: how much louder (+) or quieter (-) than the game's own).
  A song whose loudness falls inside the song (a quiet verse, a breakdown) keeps that: it is how the
  artist made it, and the game's own songs do the same. Audio that is not Ogg (a `.wav`, `.mp3`)
  goes into a new `.egg` file that Info.dat names; the song's build record follows the new file
  (nothing moved in time), so `audit.py` keeps reading it.
- **`--length`**: the game shows a song's length in the song list only for an Info.dat in the v4
  format. This writes Info.dat v4 (with AudioData.dat and an empty lightshow file it needs) and
  leaves every level file as it is: the game reads v2 and v3 level files under a v4 Info.dat as
  before (their own lights and tempo). Needs Beat Saber 1.34.5 or later (`game.py`); when the
  version cannot be found it stops with exit code 3: ask the user which version they play. The
  mods' data in Info.dat (labels, needed mods, contributors) keeps its meaning under v4's names.
- **`--tail`**: the game's own songs end about a second after their music is last heard (at most
  2.6 s); many custom songs go on for several seconds of a fade-out nobody hears any more, a long
  ring or noise, with nothing to play. This ends the song 1.5 s after its music is last heard (30 dB
  under the level it mostly plays at), faded out over those 1.5 s, as a new song is made, but never
  closer than 2 s after the last object of any of its levels, and only when that takes 1 s or more
  off. Its length (v4), tempo files and preview follow; the levels stay as they are. `check.py` notes a
  song that ends more than 3 s after its music and its last object.
- **`--cover`**: the mapping wiki wants a cover square, at least 256 px and best no more than 512 px
  (check.py notes one that is not). This makes it so: the middle square of a wider or taller picture,
  scaled into that range, in the cover's own file and format. Needs Pillow (`pip install pillow`):
  without it the cover stays as it is and the report says so. Not part of the default run.
- **`--mark-custom`**: the game has no mark of its own for custom songs, so a custom copy of one of
  its own songs looks the same in the list and in a search. This ends the custom song's subtitle
  (the small text after the title) with "[Custom]". Offer it for such songs; mark only the ones the
  user names.
- A custom song's ID is its folder name: scores, play counts and favourites stay. Each run keeps what
  it changes in the song's `.bsmapper/upgrade-<time>/`; `--undo` puts back the latest run's (Info.dat
  only when that run changed it), only while every file the run changed is still as it left it: when
  another tool changed one since, it changes nothing and names the files (undo that change first, or
  `--undo --force`, which loses it: ask first). Nothing is upgraded or undone while an audio swap waits.
  `restore.py` puts back the Info.dat a song had before its first generated levels: run this again
  after it. Close Beat Saber first (it refuses while the game runs) and ask the user before changing
  their library.

## Explaining results to the user

Use plain words, not field names: "Easy: 494 notes, about 1.5 hits per second,
slow notes (you get 1.3 s to react)". After changing the library, list what is
now in the game and how to undo it.

## What the rules are based on

`references/mapping-wiki.md`: **the base**: the BSMG wiki's mapping, audio and lighting standards
and the guides and videos it links, in our own words, with where the plugin applies each and where it
knowingly differs (an adaptation under CC BY-NC-SA 4.0, credited there; the rest of the plugin is MIT);
`references/mapping-research.md`: mapping guides and ranking criteria (with links), the
official Beat Games maps compared with custom maps, and BeatSaver player ratings;
`references/difficulty-rules.md`: the numbers per difficulty;
`references/how-levels-are-built.md`: every rule the generator follows.

**Reading levels closely** (read-only; these tools are in the plugin's `tools/` folder,
`${CLAUDE_PLUGIN_ROOT}/tools`, not in the skill folder):
```
python tools/show.py "<song folder>" Hard --from 96 --bars 8     # read a level as text
python tools/audit.py --ref "<folder of human-made songs>" --gen "<CustomLevels>"
```
`audit.py` compares ~50 features of generated levels (directions, rows, lanes, rhythm,
two-hand shapes, hand travel, variety, elements) with human-made ones and lists the ones
outside the human 10th-90th percentile range.

## Things to keep in mind

- **Never change the plugin itself**: not its scripts, references, tools or this file, and
  no helper files inside its folder. It is an installed release: an update installs a fresh
  copy, so an edit is lost, and it was never tested. When something comes out wrong in a song,
  fix that song with what belongs to the song: its own files in `.bsmapper/` (moves, look,
  lyrics), the scripts' options (`--hook-offset`, `--pace`, `--seed`, `--difficulties`,
  `--look`, ...), and the fixing tools (`ladder.py`, `fix_*.py`, `idle_walls.py`, each with
  `--undo`). Helper scripts of your own go in a scratch folder outside the plugin. Then tell
  the user plainly what the plugin got wrong (what, where in the song, what it should have
  done), so it can be fixed in the plugin itself.
- Measure what you report: timing against the music (`check.py`, and after a swap
  `swap_audio.timing_check`, the report's `timing`), ratings for every level, and the problems
  the preview finds. Check the parts the tool made (filled stretches, new levels) separately
  from the parts it moved.
- Beat Saber saves scores by song **folder name** and difficulty. Only
  `merge.py`/`unmerge.py` change those, and they move the scores. Don't rename
  song folders by hand.
- Editing Info.dat changes the song's hash; online leaderboards won't match
  generated or merged levels. That is expected.
