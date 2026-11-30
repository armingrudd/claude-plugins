---
name: beat-saber-difficulties
description: Make Beat Saber custom songs and levels. Builds a complete song (Easy to Expert+) from just an audio file (ogg/egg/mp3/wav/flac), fills in whichever levels a custom song is missing (easier ones and harder ones alike), merges several BeatSaver maps of the same track into one song with its levels re-ranked, puts the user's own copy of a song's audio under a custom song (lining every level up, filling a longer version), evens out a song whose levels are too alike, checks levels or fixes walls that cover cubes, and previews levels in 3D with the song (every problem marked) right inside Claude, so they can be watched and reviewed before playing. Use whenever someone wants to map or chart a song for Beat Saber, has a song file they want to play there, says a custom song is "too hard", "too easy", "only has Expert+" or "has no Expert", has duplicate versions of a song, wants to use their own (bought) audio file for a downloaded map, says the levels feel the same, wants levels rated, wants to see, watch or preview a level without the game, or asks about Beat Saber mapping rules (note density, NJS, reaction time, swing flow/parity), even if they don't say "difficulty", "map" or "skill".
license: MIT
compatibility: Needs Python 3.10+ with numpy and soundfile, and access to the song folders on the user's computer (Claude Code or the Claude desktop app). Close Beat Saber before changing its library.
metadata:
  author: armingrudd
  version: "1.2.1"
---

# Beat Saber difficulties

Ten jobs, all built on what human mappers do: measured from 826 hand-made levels of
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
| An older generated song that check.py now flags (crossovers, hidden cubes, blocked swings) | `fix_cubes.py` (section E; undo: `--undo`) |
| Arcs that end in the air (no cube of their colour where they end), in any level | `fix_arcs.py` (section E; undo: `--undo`) |
| To see / play a song's levels without the game, or to review what was generated | `preview.py` (section F) |
| Their own copy of a song's audio (bought, ripped) to put under a custom song; a longer or different version | `swap_audio.py` (section G; undo: `--undo`) |
| A song whose levels are too alike ("Easy feels like Hard", "Hard and Expert are the same", a squeezed ladder) | `ladder.py` (section H; undo: `--undo`) |
| A long stretch with nothing to do (a spoken intro, a quiet break) | `idle_walls.py` (section I; undo: `--undo`) |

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
Nothing here uses the internet (`preview.py --serve` only listens on 127.0.0.1), except the
optional voice separator below, which downloads its model once; the scripts only read and write the song folders you
point them at (and `merge.py` the game's `PlayerData.dat`, with a backup).

**Optional: follow the voice** (`vocals.py`). With the free Demucs separator installed, the
generator separates the song's voice from the music and follows it: where each sung note
starts, notes the singer holds (an arc: one saber follows the voice while the other keeps the
beat) and syllables sung again and again ("to-o-o-o": an arced burst, one saber cutting a cube
on each syllable as fast as it is sung, the cubes linked by arcs), more of them on harder levels. It is a large install (PyTorch), so ask the user before installing it:
`pip install demucs` (on a computer with an NVIDIA GPU, first
`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`, so it runs
on the GPU in seconds instead of a minute or two). Its model (~80 MB) is downloaded on first
use; separated voices are kept in `%LOCALAPPDATA%/beat-saber-mapper/vocals` (or
`~/.cache/beat-saber-mapper/vocals`). Without it, songs build as before from the mixed song.
The report's `voice` line says which; tell the user. `python scripts/vocals.py "<song>"` lists
what the voice does (held notes, runs). Before saying it is not installed or offering to
install it, check with `python -m pip show demucs torch`: `pip install` often puts them in the
user's own packages folder, which Python leaves out when started with `-I` or `-s`. The scripts
add that folder back themselves, so never reinstall because of an import error under `-I`.

Custom songs live in `<Beat Saber>/Beat Saber_Data/CustomLevels/<song folder>/`
(Windows/Steam: `C:\Program Files (x86)\Steam\steamapps\common\Beat Saber\Beat Saber_Data\CustomLevels`).
Folder names contain brackets and spaces: always quote paths (PowerShell:
`-LiteralPath`). **Close Beat Saber before changing anything**; the scripts
that touch the library refuse while it runs.

## A. Song from audio only

```
python scripts/create_song.py "<audio file>" --out "<CustomLevels>" [--moves <file>] [--look <file>] [--lyrics <file.lrc>] [--difficulties Easy,Normal] [--format v2|v3|v4] [--title T --artist A] [--dry-run]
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
- **Two hands on the strong beats** (about 17-20% of hit moments; a singer coming in strong on
  the beat, or just before it and landing on it, always gets one in place of a weaker beat, so a
  shouted hook is a powerful double hit): on the very strongest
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
  the dancers do (a cookie or sign-in wall in the way: `references/song-moves.md`, "Getting
  to the video", says what to click and what to ask the user), and turn that into a small moves file for this one song. The method and
  the file format are in `references/song-moves.md`. Pass the file with `--moves <file>`;
  it is saved with the song (`<song folder>/.bsmapper/moves.json`) and found again on
  later runs. This skill ships no moves for any particular song: they are worked out per
  song and stay with the user's copy of it.
  With no moves file, the song's **type of music** (detected from the audio: pop,
  four-on-the-floor, hip-hop, rock, ballad) picks general moves from
  `references/moves/library.json`. Extend that library with general moves only.
  Tell the user which it was (the report's `moves` and `music_type`).
- **Hit power** (built in): a hit's direction and place say how strong it feels. A down cut
  feels strongest, then an up cut, a sideways cut, a dot; two cubes cut down side by side in
  the middle on one row feel strongest of all, a sideways pair on mixed rows weak. So the song's
  strongest moments (the hook, the biggest drum hits, the final hit) get the strong shapes:
  before each powerful double the hands are set up so both come down on it, and the
  strongest single hits cut straight down or up, not sideways.
- **The ending** (built in): the song's final hit (the hardest hit in its last seconds) is a
  powerful down double with a breath before it; when the music only rings out after it,
  nothing is mapped there. It is played on every level: a hit too soon before it for a hand to
  swing again gives way to it. The finale's hits are doubles, so on a slow level only those a
  hand can reach (counted back from the last) are played, and a hand that has rested can start
  on either swing.
- **The most important hits come first** (built in): every hook, the finale and the ending's
  figure take their moment before anything else (a voice note starting just before a shout, a
  syllable of an arced burst); nothing crowds them.
- **No quick crossovers** (built in): right after one hand's cube, the other hand's cube is never
  in its lane or beyond (the arms would cross): within 0.6 s on Easy down to 0.15 s on Expert+
  (human maps: none on Easy/Normal, a few slower ones on harder levels). The check and preview mark any.
- **No sabers swinging into each other** (built in): a cube side by side with the other hand's
  cube and swinging toward it steps a lane outward when the spot is free, else turns away; this
  is checked again after the last pass that turns cubes.
- **No vision blocks** (built in): a cube never comes right behind a cube of the other colour on
  the same spot (it would hide its arrow until late); the check and the preview mark any.
- **Words placed exactly** (optional, with Demucs and torchaudio: `align.py`): the timed lyrics
  are aligned to the separated voice (Meta's MMS aligner, a one-time 1.2 GB download; ask the
  user first), giving when each word is sung. Where it is sure, each chorus line's words get
  their place after the line's first hook word, and that place is used on every repeat. A word
  sung twice in a row ("dance dance", "move move") is an arced burst of doubles: both sabers cut
  both words, each carried by an arc from the first to the second (strong, not the strongest). A word it is not sure of gets no double rather than a wrong one. Lyrics in other scripts
  are romanized for it. `python scripts/align.py "<song>"` lists every word's time.
- **Echo words** (built in, with timed lyrics): a word or two the chorus sings twice in a row
  ("run run", "move move"), besides the hook, is found by its sound like the hook and gets a
  lighter double each time it comes.
- **No empty stretches while the music plays** (built in): each two beats where the music plays
  get at least their best hit, so a quieter verse never goes silent for two seconds.
- **Every cube exactly on a sound** (built in): a cube's moment is a hit in the mix or a
  syllable the voice attacks within 50 ms of a beat-grid place, and the cube goes exactly on
  that sound, not on the grid (a band's hits drift from a strict grid by tens of milliseconds,
  which players feel as "beats feel off"); a grid place with nothing sounding near gets no cube.
- **The voice counts as a sound** (built in, with the voice separated and timed lyrics): a loud
  chorus buries the singer's syllables in the mix, so between the beats a syllable the separated
  voice attacks (its own onsets, within about 35 ms of the beat grid; not where a note's pitch
  settles, which comes 50-100 ms late and makes cubes feel out of sync) is a place for a cube,
  inside the lyrics' lines only. Without
  it a chorus comes out sparser than its verses. The check counts these syllables as sounds
  too when the voice was separated for the song already (it never separates anything itself).
- **Repeats keep their rhythm** (built in): a part played again takes as many hits as its first
  time and the same places, even a place whose sound is faint this time. Before a
  powerful double the hands may rest to arrive set up for it; when that rest would leave two
  seconds or more without cubes (Easy, a slow song), one hand cuts there anyway (a hand whose
  swing keeps it set up, or one that swings back on a heard sound in between).
- **No stretch busier than human maps** (built in): a double is two swings, so a run of doubles
  on every beat (an ending's figure, a chorus of stabs) can make the busiest 4 s busier than
  the busiest human maps of the difficulty (their 90th percentile; Easy 3.5 swings/s). There the
  lightest doubles become single cubes; the hook, the finale and the last hit go last.
- **Density catch-up** (built in): breaths before powerful doubles and a saber resting through
  an arced burst thin a level out; a level left lighter than the lighter human maps of its
  difficulty is built a step or two busier, unless that would make it as busy as the next
  level up (or an Easy rate above Easy). The report's `density_catch_up` says which.
- **An even ladder** (built in): a song with few sounds between the beats can leave one level
  much nearer the level below than the one above (cubes between beats need a sound under them,
  so a sparse song thins some difficulties more). A middle level whose step up is under 0.65 of
  its step to the next is built busier (at exactly half a small change elsewhere flipped a whole
  Normal between builds, and a Hard a third nearer Normal than Expert still played like Normal), a step at a time, toward the middle of its neighbours, never
  as busy as the next level; this runs twice, since a level made busier can leave the one below
  it low. The report's `ladder_evened` says which. When even the top level is short of cubes
  (Expert+ "feels like Expert" by density), the song has no more sounds for it; Expert+ still
  differs by speed (NJS). Tell the user rather than filling it with cubes on no sound.
- **The ending's figure, wherever it comes** (built in): the band often plays the figure the
  song ends on earlier too (the end of a chorus, the hits before a drop). The generator finds
  it by its sound and gives its strong hits the same powerful doubles as the finale; the strong
  hits of the bar after it, which the music plays lighter, get lighter doubles (split or
  diagonal shapes, not both coming down).
- **Repeats** (built in): a part that comes back (the chorus again) gets the rhythm it had and
  replays its cubes: the same on Easy and Normal, mirrored or turned to other angles on harder
  levels, so it reads as the same part but plays fresh.
- **Chains and arcs follow the voice and the melody** (built in): chains go where the voice or
  a melody runs on quickly from a hit, arcs where it holds a note started on the arc's first cube.
  With the voice separated (Setup, optional), they follow the singer exactly: an arc on each held
  note (the other saber keeps the beat), and an arced burst on each run of re-sung syllables:
  ONE saber cuts a cube on each syllable as quickly as they are sung (Expert+ every sixteenth,
  Normal about every other one), the cubes linked by arcs (continuing the arc of a note held
  just before), while the other saber rests. Runs sung right after a held note come first, and
  a run in a repeat of a part that has one gets one too (every chorus). Never over a powerful double (the hook and the
  finale come first).
- **Held notes in a rough voice** (built in, with the voice separated): a raspy or shouted voice
  ("Go!", a rough "to-mor-row") is only half pitched, and its wobble splits a held note into
  pieces. Held notes are found with the raspy stretches counted as sung (on the clear pitch
  next to them), a wobbling note and a short slide into it taken as one, and split where the
  voice attacks a new syllable (a line sung on one note, "over and over", is no held note; an
  attack that is also a hit in the mix is a drum bleeding into the voice, unless the voice dips
  40% or more around it: a syllable rapped on the beat); the voice's notes, syllable starts and runs
  still come from its clearly sung parts. The rhythm takes the hit each held note starts on (up
  to 0.2 s before its pitch settles, since a word starts with its consonant), a held note with
  no hit to start from gives its place to the next one, and the other hand's cubes in an arc's
  way step a lane outward. A shouted hook held out gets an arc from its powerful double: both
  sabers cut it, one follows the shout. A hook word sung straight on into its held last
  syllable ("to-mor-rooow") gets its arc from the hook's double too, and a note held in a hook
  line counts however short. An arc lands on a cube as the held note ends: the hand following it
  cuts the hit there (or its next cube comes within 0.65 s of the note's end, and no later than
  the next syllable the voice attacks: never on over the next words); with no such cube, no
  arc. With the voice separated and timed lyrics, every arc follows the voice: the looser arcs
  on a sound ringing on in the mix are not made (they land between lines over silence). An arc ending in the air with no cube reads as broken to players, and one
  running on over silence reads wrong; the check reports any arc with no cube at its end. The level follows as many held notes as human maps
  have arcs (about 3.5 a minute on Easy up to 9.5 on Expert+).
- **A line's sung ending gets ONE arc** (built in, with the voice and timed lyrics): a line
  ending in an exclamation ("my way, oh-ooh") is sung straight through at its end (0.6 s or
  more without a breath, never into the next line). Its arc starts where the exclamation starts:
  the voice's first new attack after the held word, or where it steps to another note when that
  comes clearly sooner (the word before it is a plain hit; an arc from it starts a hit early).
  That holds when the note is sung again about a beat after it starts ("way, oh-OOH"). When the
  voice holds on with no new attack within 1.15 beats (a slow "oh-ooooh" after a breath, as in
  a bridge), the arc starts with the held note itself; a start a beat or more into it reads as
  late. With no hit right there, a single cube goes exactly on it. The arc lands on a hit within
  0.15 s of where the singing stops (a plain one before the next line's first word); the start
  and landing hits are always taken. The cube arcs start and land on keep to their hand's side. No burst over each syllable (users find those
  pointless here). Every repeat of the line is mapped the same way; it replaces the held notes
  and runs inside it. The audit checks each ending has its arc, from that start, to its end.
- **Every hook word and shout sung on gets its arc, every time** (built in, with the voice):
  a hook hit the voice sings on from ("Go!" shouted out, the held "to-mor-rooow") gets an
  arc from its double to where the singing stops or the next clear syllable starts (0.5 to
  1.2 s), and the hit there is always taken so the arc lands on it. Each repeat of the hook
  gets the same, whether or not the voice tracker found a clean held note there. A short hook
  word (under 0.5 s) and one inside a run of powerful doubles (both hands busy) get none.
- **A held last word gets its arc too** (built in): any line whose last word is held out
  ("hold on tiiight", 1.4 s or more with at most 2.5 clear syllable breaks a second; a rapped
  ending has more) gets one arc from the word to where the singing stops. Hook words' arcs and
  these are not made on Easy (few arcs there; its hands stay free).
- **A held last word into a quiet stretch** (built in): a line's last word held 1.0 s or more
  (instead of 1.4) gets its arc when the band plays no hit for a second after it (the voice
  carrying the song into the next part). With no hit where the singing stops, the arc lands
  on a cube made on the voice's own last attack there. A sung ending's first cube is never
  given up to set up a big hit just after it (the big hit becomes a single for the other hand),
  and a cube in the arc's way may move a row up as well as a lane or two out.
- **A hand following an arc is not resting** (built in): an arc can run 2 s or more, but the
  landing cube still swings the other way (no reset because the hand made no cut meanwhile), and
  no cube is added for that hand while the arc runs (not even to set it up for a big hit). An
  arced burst over syllables that runs into a line's sung ending is left out (the ending gets
  its one arc), and a burst given up releases only the hands it took.
- **Sung endings land on a cube** (built in): when the singing stops right before the next
  line's first word (or a hook), the arc lands on that hit itself (a hit squeezed in just
  before it would be dropped for it, leaving the arc nowhere to land). A sung ending's arc may
  run up to 5 s (other arcs 2.8 s); its first and last hits are always taken (also off the beat).
  A hook word's arc with no hit where the voice stops lands on a cube made on the voice's last
  attack there; with no sound at all there (a quiet intro), it gets no arc, and the audit says
  so (by design: a cube needs a sound under it). An exclamation's arc needs 0.6 s (a shorter one is a stray
  flick). An arced burst needs at least 3 cubes, and a burst on a line the song sings three
  times or more but on fewer than half of its repeats is left out (a one-off reads as a stray).
- **No bomb where a hand reaches up** (built in): a bomb in the middle or top row is never
  placed a lane or less from a cube coming in that row within 1.2 s (the hand rises to where the
  bomb just was; a generated bomb there has no purpose). Low bombs beside low cubes stay allowed:
  human maps have them in about half their bombs. The check reports any; `fix_cubes.py` takes
  them out of songs made before this rule.
- **A shout lands on the voice** (built in): a line that is one shouted word ("Go!") is
  found on the beat, but singers often shout a little behind the drum. When the voice starts it
  0.06 s or more after that beat and its attack is heard there, the shout's down double (and
  the arc from it) goes on the voice's attack instead; a hit 0.1 s before the voice reads as
  early. With no attack heard there it stays on the beat (a cube needs a sound under it).
- **An arc never links two cubes that swing the same way** (built in): an arc from a down cube
  to a down cube makes the saber come back up along it with nothing to cut. The flow may let a
  hand rest and come down again before a big hit, but not along an arc: the arc's first cube
  turns (down to up), with the cubes that hand played since it last rested; where they lead
  back to a double, the single cube just before the arc's first one is left out instead; where
  the first cube is tied (half of a double, the end of the arc before it), the last cube turns
  (or, with a long run after it, the single cube right after it goes). The check reports any
  left ("arcs whose two cubes swing the same way"); `fix_cubes.py` fixes older songs the same way.
- **Held-note arcs only inside sung lines** (built in, with timed lyrics): in an intro or an
  outro the separated voice is backing sounds or instruments; an arc there runs over silence.
- **No stray held-note arcs in a chorus line** (built in): a short held note in a line that
  sings the hook ("you took me up") needs as long a hold as any other held note, and a note held
  just before a line's sung ending ("way" in "my way, oh-ooh") gets none: one arc per ending. A
  held-note arc on one chorus and not on its repeat reads as a stray arc.
- **No wall on a cube's swing side** (built in): a wall right beside a cube on the side its
  swing comes from (a "->" cube with a wall on its left) is cut short around that cube; the
  check reports any. `fix_walls.py --only-generated` does the same to songs made before this rule.
- **The other hand keeps clear of an arc** (built in): while one saber follows the voice on an
  arc, the other plays at least a lane beyond it on its own side.
- **Arced bursts only on a syllable sung again** (built in): a voice running on one note is
  a burst only where it holds a syllable out ("o-o-o", "oh-ooh", a last word sung on:
  "so lo-o-o-ong"), not a line rapped or sung on one note ("one step up, two steps
  back..."). Where the aligner hears two different words in it, or a word of several syllables,
  it is a line; where it heard none, the lyric line decides: a run must come where the line
  has an exclamation, a word sung twice, or its last word (placed by syllables).
- **Chains only on drum rolls** (built in): a chain is a sound that starts with a hit and breaks
  into a fast flutter (a snare or hand-drum roll, a flam, a stutter). The generator finds rolls
  in the audio (five or more even hits a thirty-second note apart) and puts a short chain on a
  few of them (Normal 2 ... Expert+ 6, none on Easy). A song without rolls gets no chains.
- **Words**: players often say "chain" for any rapid run of cubes. In the game a chain is one
  arrow cube with a trail of slices cut in one swing; rapid separate cubes are a burst (short) or
  a stream (long). When a user's word could mean either, ask or show both; see
  references/elements.md for the names of everything in a level.
- **The song's groove**: the generator learns how hard each sixteenth of the bar is hit in the
  bars around each moment. Offbeats a syncopated song keeps hitting hard (a reggaeton or Middle
  Eastern beat, a funk riff) count like beats there: they get cubes and can carry double hits.
- **The song's timed lyrics** (do this with the moves for any song with singing): look the
  song up on lrclib.net, a free public lyrics database, by artist, title and length only:
  `https://lrclib.net/api/search?artist_name=<artist>&track_name=<title>`; take a result with
  `syncedLyrics` whose `duration` is within 2 s of the audio, save that text as an `.lrc` file and
  pass `--lyrics <file>` (saved with the song as `.bsmapper/lyrics.lrc`). Save it as UTF-8
  straight from the response (`curl -o`, then read the JSON as UTF-8): passing it through a
  console can garble non-Latin lyrics (Persian, Russian, Korean...), and then no hook is found.
  What is not sung is taken out when the lyrics are read (built in): a section label ("Chorus
  x2") becomes a pause, and when a quarter or more of the lines end in a bracketed phrase of
  three words or more, those are translations and go (a sung echo, "(oh, yeah)", is short and
  comes now and then). Look the file over anyway: other notes would mislead the word aligner and
  the hook search.
  **Lyrics that leave singing out.** With the voice separated, the report's `lyrics_gaps` lists
  stretches of 4 s or more where the voice sings but no line is (also printed as a warning).
  Synced lyrics often skip a repeated chorus or write it as one label line ("Chorus 2x"), or
  have wrong times in a stretch; there the levels treat the singing as an instrument (no
  vocal entrances, no hook, no arcs). For each gap: if the lyrics show a skipped repeat, copy
  that chorus's lines in with times moved to where it is sung (line the separated voice up with
  the first chorus, `vocals.py` lists its notes), then build again; if the part is unclear, leave
  it out and say so. A gap can also be an instrument the separator took for a voice (a sax or
  synth lead in the intro or a solo): with no words there in the lyrics or the video, leave it.
  Lyrics in any script work; when they never sing the title's words (a title in Latin letters,
  lyrics in another script), the hook is the word that opens the most lines (a chorus that
  starts every line with it). The lyrics say where
  the singing is: outside the sung lines a melody note (an intro's flute, a synth lead) gets no
  double hit. Each line's first sung note is a vocal entrance. The hook (the lines with the
  title's words) is found by its sound: timed lyrics are often half a second or more off, so the
  generator takes the sung note near those lines that they all sound alike on, and every beat or
  groove hit that sounds like it is the hook again, also in chants the lyrics leave out (an
  outro). Every one becomes a powerful same-way double hit. The hook words are the title's
  words without little ones ("the", "you") and without a title word the song sings in more than
  twice as many lines as the others (an everyday word there, in nearly every line). A title
  phrase of three such words or more is one hook carried by its last sung word (each of them a
  powerful double would fill a whole line with them). A hook found by its sound needs the
  voice singing on it (a hit in a breath or at a line's time tag before the first word is not
  the hook). A hit that
  sounds like the hook but sits inside a line that does not sing it (another word held on the
  hook's note) is not the hook. A line sung again (every chorus) gets its hook wherever any
  repeat of it has one: the repeats are lined up by the separated voice around the hook, and a
  hook missing in one is added there (one already found nearby is never moved: the hooks found
  are a little off from chorus to chorus). A line that opens with the hook word gets its first word as the
  hook too (a powerful double, an arc where it is held), also where the hook's sound was not
  found there (sung over other backing). Its hit goes where the voice comes in after its breath
  near the line's time (a strong beat just before can be the last syllable of the line before).
  Where the aligner places the hook words, a hook found by its sound in that line further than
  0.4 s from them goes (a syllable before it on the same note), and a hook word it is sure of
  gets its hook. A line that sings the hook and still has none (a line of just the title, sung
  over other backing: too short for the aligner, unlike any other chorus by its sound) gets it
  on the strong hit near where the line's syllables put the word (never on the words after it)
  that the voice sings on from; no such hit, no hook. A hook found by its sound outside the sung lines needs the voice singing there
  (else an instrument sounded like it). A title of several hook words sung one after the other
  is the title, not a word sung twice: no pair of arced doubles. A hook's arc follows the voice
  over gaps of up to 0.1 s between syllables (two title words sung as one phrase). A hook moved by `--hook-offset`
  stays the hook of its line, and a word the chorus line template places between the beats
  keeps its spot even where the sound there is too faint for an ordinary cube (the first
  "dance dance" of a chorus gets its pair like the rest). A hook word in the middle of a
  line ("you took me up tomorrow, tomorrow") is looked for as far into the line as its syllables
  are, not at the line's start, and a line that sings it twice (often to different notes) has
  each place found by its own sound. A line that is one shouted word ("Go!") is a powerful
  double where the voice starts it: the line's first strong attack (raspy ones too) from 0.4 s
  before its time tag to 0.9 s after (tags are often half a second early), on the nearest hit. Every hook comes down: where only one of a hook and a stab of
  the ending's figure fits (Easy), the hook is taken; in a run of stabs on every beat, the run
  starts (or is broken) so the hooks come down; and a hand that cut just before and cannot swing
  again in time leaves that last ordinary cube out. An ordinary line's big first hit is not worth
  two empty seconds: there the hands play on and it may come up. Without lyrics the vocal entrances
  come from the audio alone, which misses shouted or buried hooks. Tell the user whether lyrics
  were used.
- **The song's own look** (with the moves, in the same look at the video): the environment
  and the colours should fit the song. From the official music video (its setting, light,
  costumes, colours, mood); with no video, from what the song is (genre and era, the story of
  its lyrics and title, the artist's visual style) and the mood the tool measures (the
  report's `mood`: key, major/minor, energy, valence). Write a small look file for this one
  song (method, environments grouped by look, and format in `references/song-look.md`) and
  pass it with `--look <file>`; it is saved with the song (`.bsmapper/look.json`). With no
  look file a new song's look is picked from the audio's mood alone. The colours are checked
  so the hands stay easy to tell apart and visible (`color_notes`). Tell the user which look
  it was and why (the report's `look`).
- **Game elements where they fit** (`--no-elements` to turn off): arcs only where
  a sound is held from one hit to the next: the mix keeps ringing, or a sung or bowed note
  (a voice, a violin) holds one steady tone over the gap (up to ~2.4 s, the other hand
  mostly resting); songs made mostly of held melody get a few more arcs. Chains on
  fast runs (Hard+), a few bombs on free beats away from the hands' paths, and
  walls where nothing needs reaching: a side wall keeps its lane clear, a middle
  wall keeps its whole side clear, a duck wall keeps everything above the bottom
  row clear. All well below what human maps use.
- Writes v3 levels (needed for arcs/chains), walls, a light show, a cover (the art embedded in
  the audio file: mp3, flac, m4a; else a gradient; `cover_art.py <audio> <song folder>` gives an
  existing song its art) and Info.dat; converts mp3/wav/flac to the Ogg that Beat Saber needs.
- Title/artist come from the file's tags or a "Artist - Title" file name; pass
  them if neither has them. Tags can be misspelled: compare them with the lyrics search result
  (or the official video) and pass `--title`/`--artist` when they differ. Store notes in the title go to the game's subtitle ("Sunrise
  (Radio Edit)" is shown as Sunrise / Radio Edit; also feat., remaster, version, soundtrack),
  "[Explicit]" is dropped. The folder is `<Artist> - <Title> (generated)`.
- The tempo is measured exactly (a steady grid over the whole song, ~0.03%; a whole BPM when it
  fits practically as well as the best), not rounded to the analysis frames (128 BPM used to come out 129.2).
  If it looks wrong (half/double what the user expects, or notes feel off the beat), rerun
  with `--bpm <value>`. A song written with a rounded BPM gets its exact one without moving
  anything: `swap_audio.py "<song folder>" --retempo`.
  Do not halve (or double) the tracked tempo on your own because the beat fit scores the
  other reading slightly higher: a song with a fast, driving hi-hat or snare is felt at the fast
  pulse, and at half the tempo its cubes follow the syncopated sixteenths and feel slow and
  on the wrong beats. Keep the tracker's reading and let the user's ear decide.
- `--hook-offset S`: when the user hears the hook's doubles land early (or late) against the
  singing, move the hook and the words placed after it by S seconds (later for S > 0). The hook
  is found by the hit it is sung on; a singer who comes in just after a hard bass hit can leave
  it a beat early. Ask the user, do not guess.
- `--pace N`: every level N steps busier (about 10% more hits per step, with faster gaps and a
  little more speed) or calmer (N < 0), for a song that feels faster or slower than its density
  says ("it feels too slow" -> `--pace 1`). The ladder stays even.
- `--seed N` gives a different but equally valid variation.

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
python scripts/audit.py "<song folder>" --source "<the mp3 it was made from>"   # second-by-second sync audit
```
**Audit every generated song before showing it** (`audit.py`): it checks every cube and double
against the music and the separated voice (within 50 ms of a hit or a syllable attack), every
arc against the voice (it starts where a held note starts or on the hook's hit the word is sung
on from, the voice sings under it, it lands as the note ends on a cube), every held note the
level should follow, and every shouted one-word line (a down double on the shout). Pass the
original recording with `--source`: converting it for the game changes which hits a detector
finds a little. Fix what it lists before asking the user to play; held notes among powerful
doubles show as "by design". Users notice arcs that start or end off the voice and cubes off
the beat at once, and stop reviewing.
Mention problems in the user's human-made levels; fix them only when the user asks.
For "notes inside walls" use `fix_walls.py` (dry run first). It removes mod-placed wall
art (Noodle/Mapping Extensions), which the unmodded game draws in the lanes, and cuts
walls a cube passes through. It never touches cubes, and it backs each file up first.
```
python scripts/fix_walls.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_walls.py "<song folder>" --undo      # put the original level files back
```
For an older **generated** song that `check.py` now flags for quick crossovers, cubes hidden
behind the other colour (vision blocks), swings blocked by another cube or arcs whose two cubes
swing the same way, use `fix_cubes.py`
(dry run first) instead of building it again: an approved song stays the song the user liked.
It runs the same passes a new build runs, but keeps two-hand hits whole: a single cube in the
way of a double moves, and between two doubles the later one moves as one piece (shape, row
and cut directions kept). Arcs and chains move with their cubes. A cube the passes take out
goes back on the nearest spot of its hand's grid that breaks no rule and leaves the flow no
worse (taking the up out of down-up-down leaves down-down); only one with no such spot is taken
out (it says how many). A two-hand hit left side by side with a hand cutting towards the other
is parted. v2 and v3 files (v4: not yet). Moved cubes may land by a wall, so run
`fix_walls.py --only-generated` after it (it leaves every human level as it is: hidden and
swing-side walls there are the mapper's style) and check again. Changing an approved song
needs the user's OK.
```
python scripts/fix_cubes.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_walls.py "<song folder>" --only-generated --keep-mod-walls
python scripts/fix_cubes.py "<song folder>" --undo      # put the levels back as they were
```
Arcs that end with no cube of their colour read as broken (check.py reports them; in a
human-made level as a note). `fix_arcs.py` (dry run first, any level, v3 and v4) ends each on a
cube or takes it out, whichever suits: a cube a hair off (rounding) becomes its end; the hand's
next cube within a beat, the way to it clear, becomes its end (mappers let arcs trail off just
past the beat); else a cube is added at its end where one fits (on the map's beat grid, read
from its own cubes there; the hand free, the spot free, the flow still alternating); else the arc
goes. An arc that runs on into another arc of its colour (a ribbon of arcs) is fine; dropping a
ribbon's last arc is redone until the ribbon lands or goes. In v4 files an arc has its first
cube's colour (its end shape may name another). In a level this plugin made it also takes out an
arc with a cube in its way (on its curve, or the hand's next cube crowding where it lands: the
preview's "arc" mark); its cubes stay. Changing a human-made level needs the user's OK.
```
python scripts/fix_arcs.py "<song folder>" --dry-run   # then without --dry-run
python scripts/fix_arcs.py "<song folder>" --undo      # put the levels back as they were
```
The rating model orders levels of the same song correctly 99.8% of the time
(held-out songs); exact labels differ between mappers, so expect ±1.

## F. Preview and review (in Claude, before playing)

After making or adding levels, offer to show them; when the user wants to see a song, or
before you call your own levels finished, look at them yourself.

```
python scripts/preview.py "<song folder>" --serve [--difficulty Expert]   # run in the background; prints {"url": ...}
python scripts/preview.py "<song folder>" [--out <file.html>]            # one self-contained file (audio packed in) to keep or share
```
- `--serve` runs a small server on this computer only (127.0.0.1, default port 8765, any
  free one if taken). Start it as a background command and read the `url` it prints.
  It rebuilds the page from the song's files on every load and the page **reloads itself
  when a level file changes**, keeping its level and place, so regenerated levels appear
  by themselves. Stop the background command when done. It only reads the song folder.
- **Show it inside Claude**: if you have a built-in browser / preview pane (e.g. the Claude
  desktop app), open the URL there. Otherwise add `--open` (the user's default browser).
  A local file opened in a preview pane may be shown as a still snapshot with no sound,
  so use `--serve` for anything interactive.
- The page: the levels flying at you in real 3D (WebGL, with the three.js library that ships
  with the plugin; without WebGL it falls back to a 2D drawing) with the song, in the colours the game would use (the environment's
  palette from `references/environment-colors.json`, then the map's own colours) and
  lit by its own light show (lasers, platform lights and the scene's structure; a level without one gets
  lights that pulse with the hits), with the game's glow (bloom). The scene follows the map's
  environment: environments that look alike share one of eight scene families (square or
  triangle frame tunnels, crossing lasers over open space, spiral stairs, ray fans, open sky,
  a spooky graveyard, a concert stage). These are the plugin's own shapes after the game's
  look, not copies of its art; the review panel names the environment and family, and
  `preview.environment("NiceEnvironment")` shows the level in another one (null: back). Cubes are glossy and
  glowing, rise and turn into place as they come and split with sparks when cut; arcs,
  chains, bombs and walls glow; sabers are neon tubes with a trail, as in the game. E switches to the plain look
  (contact sheets always use it). Also: a level dropdown (Standard levels first, then One
  Saber, No Arrows and Lawless ones in their own sections, played with one saber where the mode
  has one; 360°/90° levels are not shown) with each level's 1-5
  rating, a ⚠ count of problems and a · count of style notes; a review panel with stats
  (cubes per second, busiest 16/8/4 beats, swings per second, speed, reaction time, cut turns:
  degrees a cut turns from swinging straight back, part of the rating; saber travel: lanes and
  rows the hands move a second, for comparison) and
  the **problems list** (click one to jump there); problem cubes pulse yellow and are
  marked on the timeline. **Sabers** (H): both blades swing through every cut, so resets,
  (as real players move: the hands close to the body and the blade turning about the hand, from
  raised against the cut, through the cube, to along it; between cuts it stays where the last cut
  left it, and relaxes low and forward in pauses; on an arc the blade follows the arc from its
  head to its tail. Hard on strong beats: raised past upright, a
  late whip, a lunge, a rebound and a dip of the body; lighter, shorter swings on soft ones; the strength comes from the song's audio and the map's accents,
  `preview.cutStrengths()`),
  long reaches and hands crossing are easy to see. Side-by-side compare of two levels (⇆ in
  the level list or Shift with the level's key), speed 0.25-1, **hit sounds** (on by default, T or the
  switch turns them off: a drum-like kick and snare with a short sword cut on every cut, as hard as
  the cut, panned to the hand; made in the page, not the game's own sounds). The view options (effects, sabers, dodge, style notes, review panel) are switches in the
  View dropdown at the top right. **Defaults:** every view option on, hit sounds on, and the
  page opens on Hard (or the level nearest to it); change these only when the user asks
  (`--difficulty`, or address settings such as `&sabers=0`). Every control shows its key beside
  it (Space, ←/→, 1-9 and 0 for the first ten levels, N/B next/previous problem, −/+ speed, E, H, D, Y, S, T, F); the bottom bar
  uses icons for speed, hit sounds and volume. The 3D view fills the window: a song card (cover,
  artist, mapper, BPM) and the level picker float on top, the player dock (scrubber with time on
  hover) at the bottom, and both fade while the song plays untouched. Dodge: the view leans and ducks out of the walls' way, and the sabers ease aside around bombs (the body stays; a cluster of bombs is one thing to keep clear of, and a blade cutting a cube close by stays on its cube).
- Marked: flow breaks (a hand must cut the same way, < 90° apart, within 0.75 s), cubes in
  walls, two cubes on one spot, bombs on a cube, hands swinging into each other, crossed
  hands, a swing blocked by another cube, cubes hidden behind a wall, cubes a wall keeps out
  of reach, arcs curving through a cube. **Severity**: a cube in a wall, two cubes on one
  spot and a bomb on a cube are problems in any level; everything else is a problem in a
  generated level (it promises the strict rules) but only a **style note** in a human one,
  where mappers break those rules on purpose (Y hides style notes). Say it that way to
  the user: a human level full of style notes is not a broken level. Generated levels
  should have no marks; a rare flow break on a very busy Expert+ is a cube where every
  direction that turns far enough would block another cube or clash with the other hand.

**Reviewing your own levels** (open the served URL in your browser pane). Three tools are for
you only, not shown to the user (no switch, no key): **hand paths** (each hand's line to its
next cube: long reaches, crossovers, zig-zags), the **contact sheet** (the next 12 hit moments
in one picture) and the **loop** (play a stretch again and again):
- Settings go in the address: `#level=Hard&t=62.5` (or `beat=128`), `&compare=Expert`,
  `&strip=12` (contact sheet from that moment), `&sabers=0` (sabers off), `&paths=1`,
  `&loop=60-68` (seconds), `&style=0`, `&fx=0` (plain look), `&dodge=0` (a still view). One screenshot of a contact sheet with sabers shows
  12 hit moments, where both blades are, and any marks.
- `window.preview` in the page: `levels()` (ratings, problem and style-note counts, stats),
  `problems()` (index, time, beat, `sev` error/style, kind, text), `gotoProblem(i)`,
  `nextProblem()`, `level(name)`, `compare(name)`, `seek(t)`, `seekBeat(b)`, `strip(n)`,
  `sabers(on)`, `dodge(on)`, `head(t)` (the lean/duck at a time), `paths(on)`, `styleNotes(on)`, `effects(on)`, `loop(a, b)` (`loop(null)` ends it),
  `play()`, `pause()`, `state()` (includes a `link` to the current view).
- Loop: read `levels()` and `problems()`, look at the contact sheet around each problem
  and at a few ordinary stretches, compare neighbouring levels for the step in difficulty.
  Fix by regenerating (`create_song.py --into ... --replace`, another `--seed`, a better
  moves file, or `--difficulties` for one level); the open page picks up the new files by
  itself. Then tell the user what you looked at and what changed.

## G. Put the user's own recording under a song

```
python scripts/swap_audio.py "<song folder>" "<audio file>" --dry-run   # how it lines up
python scripts/swap_audio.py "<song folder>" "<audio file>"             # swap (old files wait)
python scripts/swap_audio.py "<song folder>" --finish                   # delete the old audio for good
python scripts/swap_audio.py "<song folder>" --undo                     # or put everything back
python scripts/swap_audio.py "<song folder>" "<audio file>" --remake    # not the same recording
python scripts/swap_audio.py "<song folder>" --refill 96.6-194.2        # make filled parts again
python scripts/swap_audio.py "<song folder>" --retempo [BPM]           # exact BPM, nothing moves
```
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
  going up the ladder (never the same fill for two levels when one within 25% is free).
- **Check the filled parts**: the report's `timing` gives the signed distance to the music of
  the moved part and of the filled part for each level, and warns when they differ by more
  than 25 ms. Look at it every time: a fill off the beat while the rest is on it means the
  grid was wrong (fix: `--refill`).
- **Different recording** (another remix or edit, a sped-up rip; the swap refuses with "not the
  same recording"): `--remake` makes the Standard levels again from the new audio at its own
  tempo, and borrows the phrases the old human mapper used most as moves of the song
  (`mapper_moves.py`; `--no-style` to skip). The level author becomes beat-saber-mapper.
- AI-made levels (`*.generated.dat`) from an edit that was much shorter are better made again
  from the new audio (`create_song.py --into ... --replace`) than filled.
- The old audio and files wait in `.bsmapper/audio-swap-pending/` until `--finish` (the user
  checks the song in the preview first) or `--undo`. Earlier restore points belong to the old
  timing, so they wait there too and go with `--finish`.

## H. Even out a song's ladder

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
- Show the plan and ask before `--apply` when human levels would be set aside: they are the
  mapper's work (kept in `.bsmapper/ladder-<time>/`, `--undo` puts them back).
- Check every swapped or new song's ladder; mention flat spots and offer this.

## I. Walls for idle stretches

```
python scripts/idle_walls.py "<song folder>" --dry-run [--min-gap 8] [--levels Easy,Hard]
python scripts/idle_walls.py "<song folder>"            # --undo puts the files back
```
Stretches of 8+ seconds with no cubes (a spoken intro, a break; not the song's end) get walls
on the bars of the level's own grid, leaving the last two beats before the cubes clear: a side
wall every other bar on Easy, one per bar on Normal (now and then a corridor), side and centre
walls on Hard, plus a duck wall every fourth bar on Expert and Expert+. Silent bars stay empty;
stretches the mapper already filled with walls (a quarter of the time or more) are left alone, and
new walls keep clear of the mapper's own. v2/v3 levels without tempo changes.

## Explaining results to the user

Use plain words, not field names: "Easy: 494 notes, about 1.5 hits per second,
slow notes (you get 1.3 s to react)". After changing the library, list what is
now in the game and how to undo it.

## What the rules are based on

`references/mapping-research.md`: mapping guides and ranking criteria (with links),
the official Beat Games maps compared with custom maps, and BeatSaver player
ratings. Read it before changing how levels are built. Built in: steady bar-based
rhythm, moves and idioms, two-hand hits on strong beats (both the same way on the
strongest, more often on easy levels), strict forehand/backhand flow, comfortable turns
(a hand never turns less than 90° between cuts within a second, two-hand hits included:
`placement.smooth_turns` checks the finished level), no handclaps or crossed hands, never a cube on the side another cube's swing enters from,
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

- **Every song is also a test of this skill.** When the user finds something off in a song,
  fix the cause in the scripts (not only that song), write the rule down here, and add a
  case to `tools/selftest.py`; then make the song again with the fixed scripts.
- Measure what you report: timing against the music (`swap_audio.timing_check`, the report's
  `timing`), ratings for every level, and the problems the preview finds. Check the parts
  the tool made (filled stretches, new levels) separately from the parts it moved.

- Beat Saber saves scores by song **folder name** and difficulty. Only
  `merge.py`/`unmerge.py` change those, and they move the scores. Don't rename
  song folders by hand.
- Editing Info.dat changes the song's hash; online leaderboards won't match
  generated or merged levels. That is expected.
