---
name: song-remix
description: Make a remix of a song from its audio file, with heavy beats for Beat Saber and for dancing. It separates the song into its voice, band, drums and bass and builds a new arrangement out of them at the song's own tempo and in its own key (a cold open, builds, drops, a peak without voice, a low breakdown and a final), with a heavier kick made from the original's own kick and the original's balance and depth kept, so the remix keeps the weight and character of the song. It checks the result (the beat where a beat finder hears it, the voice the original's own samples, the harmony under the voice, loudness, the arrangement's rules) and delivers it as one file in the song's own format (MP3, WAV, FLAC or Ogg), tagged, with a cover, named "<title> (Beat Saber Remix)". Use whenever someone wants a remix, an extended, club or dance version, a Beat Saber version or a heavier version of a song they have, even if they don't say "remix".
license: MIT
compatibility: Needs Python 3.10+ with numpy, scipy, soundfile and Pillow, and the song file on the user's computer (Claude Code or the Claude desktop app). Separating a song needs Demucs, and MelBand-RoFormer for a clean voice (optional installs with PyTorch, asked for first).
metadata:
  author: armingrudd
  version: "1.8.1"
---

# Song remix

A remix made the way a producer remixes a song they respect: from the song's **own** voice, band,
drums and bass, re-arranged into a dance form with a heavy beat under it. The voice is the original's
own samples (never re-sung, re-pitched or chopped into stutters), the band is the original's band, and
the new kick is made from the original's own kick, tuned and saturated. What changes is the form
(where each part of the song comes, a peak, a breakdown, drops), the weight of the beat, and the
transitions. `references/method.md` explains every rule and number.

## First, once per task

Do these two before anything else in a task the user gives you, and only once for the whole
task: a request for several songs gets one check and one question, never one per song. A follow-up
on the same remix ("make the drop heavier") is the same task.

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
2. **Can the song be separated?** `python -m pip show demucs audio-separator torch`. Demucs is
   needed (the drums and the bass); audio-separator (MelBand-RoFormer) gives a much cleaner voice.
   If either is missing, ask before installing: both are large (PyTorch; the RoFormer model is
   ~0.9 GB, downloaded once). With an NVIDIA GPU, first
   `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`, then
   `pip install demucs "audio-separator[gpu]"` (`[cpu]` without an NVIDIA GPU). Without them,
   parts separated elsewhere can be given (`separate.py --stems-from`). Never reinstall because of an
   import error under `python -I`: the scripts find packages in the user's own folder themselves.

When both apply, ask them together, in one message. The answers hold for the whole task: every
song in it, and after an update. With no one to answer (an unattended or scheduled run): no update
and no installs; say what was skipped.

## Limits (say these up front when relevant)

- Only remix audio the user has the right to use, for their own listening and playing (their own
  Beat Saber map, their own dancing); don't help publish or distribute a remix of someone else's song.
- Everything comes from the separated parts: what the separator leaves (a little reverb of the band
  in the voice, a breath of the voice in the band) comes along. A clean studio recording on a click
  remixes best; a live recording with a drifting tempo works (`analyze.py --parts`) but less tightly.
- One song per remix (no mashups), the song's own key (no transposing), and the voice at its own
  pitch. Another tempo is possible (`plan.py --bpm`, the voice keeps its pitch), but the original's
  own tempo keeps its character best: say so before changing it.
- **A slow song** (under about 110 BPM) remixed at its own tempo plays slow in Beat Saber. Once the
  analysis gives its tempo, ask the user which they want: the song's own tempo and character (this
  method), or faster (`plan.py --bpm`, up to 155; a song of 55-77 BPM can play in double time,
  nothing stretched, and one in a triplet feel (6/8, 12/8) of 85-103 BPM at a beat and a half for
  each of its beats, its triplet eighth the remix's eighth: plan's note names the tempos that keep
  the voice's stretch small). Users have turned down both a faithful remix of slow songs ("just the original,
  too slow for the game") and a fast synth party over a modern song ("toy music"), so ask. A remix
  freer than this method (new synth parts, chopped vocal hooks) is beyond this plugin: say so.
- **Over 155 BPM** the Beat Saber mapper hears a remix at half its tempo and maps it as a slow song:
  keep a remix at 155 BPM or under.
- The remix is checked by measurement (the beat, the voice, the harmony, the loudness, the rules),
  not by ear: the user listens and decides. Ask them to, before calling it done.

## Setup

The scripts are in `${CLAUDE_SKILL_DIR}/scripts` (if that was not replaced by a real path, they are
in the `scripts` folder next to this file). Commands below are written as `python scripts/<name>.py`:
run them with that folder's full path. They also run under `python -I` (isolated), which is the
safer way to run code on downloaded songs. Audio in: mp3, wav, flac, ogg or opus (an m4a/aac or wma
file must be converted first; say so); the remix comes out in the same format. No ffmpeg is needed.

**The project folder.** Each remix gets a folder of its own, outside the plugin (e.g.
`<the user's workspace>/remixes/<song>`): `src/` (the song, never changed), `work/` (everything
derived), `arrangement.json` (the remix: the file you edit) and `out/` (the remix). Never put a
project or a helper script inside the plugin's folder.

**What touches the internet**: `lyrics.py --fetch` asks lrclib.net (a free public lyrics database)
for the song by artist and title only; `plugin_version.py` reads the marketplace's version number on
GitHub; the separators download their models once. Nothing about the user or their files is sent.

## The steps

```
python scripts/prepare.py "<song file>" "<project>"            # 1. copy, decode, read tags and cover
python scripts/separate.py "<project>"                         # 2. voice, drums, bass, band
python scripts/analyze.py "<project>"                          # 3. grid, key, chords, sections
python scripts/lyrics.py "<project>" --fetch                   # 4. the sung lines, on the grid
python scripts/hits.py "<project>"                             # 5. the original's kick
python scripts/plan.py "<project>" [options]                   # 6. a first arrangement.json
python scripts/render.py "<project>"                           # 7. out/remix.wav
python scripts/check.py "<project>"                            # 8. measure it against the method
python scripts/export.py "<project>" --dest "<folder>"         # 10. one tagged file, the song's format
```
Step 9 is the user listening. Each step prints a report: read it and tell the user, in plain words,
what matters (below). A step that needs an earlier one says which.

### 1. prepare

Prints the song's format (the remix is delivered in it), title, artist, length and whether there is a
cover. When the tags lack the title or artist (it fell back to the file name) or have them wrong, give
`--title` and `--artist` (ask the user if unsure): lyrics are searched by them and the remix's tags
start from them. When it says the format is not one export writes (AIFF, ...), ask the user which
format they want the remix in (MP3, WAV, FLAC or Ogg), for `export.py --format`.

### 2. separate

Writes the parts, which add up to the original sample for sample. The voice's level is restored
exactly (the separator scales its outputs; the report says "voice level restored exactly"). A
missing Demucs stops here with what to ask the user.

### 3. analyze

Read the report's grid first: one tempo with a residual of a few ms is a song on a click. If the tempo
is half or double what the song feels like, run again with `--bpm`; if the bars are off (the chords
change in the middle of bars), give `--downbeat <seconds of a downbeat>`; a song in 3/4 whose bars
come out in 4 needs `--beats-per-bar 3`; a recording that changes tempo (a live take, a slow intro)
needs `--parts`. The feel line says how the beats divide: in two and four (straight), or in three
(triplet: a song in 6/8 or 12/8, its beat the dotted quarter, or a shuffle). In a triplet feel the
kit, the fills and the rolls play triplets; when the line says unclear, or is wrong for what the hats
and the strumming do, give `--feel straight` or `--feel triplet`. The tuning line says where the
recording sits against A440 (an old recording off tape can be up to half a semitone off): the chords
and the key are read on its own semitones and the kit's tuned drums follow it; near a quarter tone the
key's name may be a semitone off, the tuning is right. Then the key, the chord loop and the sections
table: original beat numbers (k), which parts play, loudness, chords, a letter per kind of section
(alike sections share it) and a guess of each one's role. Everything later uses these beat numbers.

### 4. lyrics

`--fetch` saves every lrclib result whose length fits and picks the one whose lines sit best on the
voice (also with one constant shift, never one that takes the lines opening a block, after an
instrumental break, off where the voice comes in: the report says how many do). `--lrc <files>` uses lyrics the user has; `--none` uses the
voice's own phrases (an instrumental, or no lyrics found: say so). The lines are where the voice can
be cut: a passage starts and ends between lines, never inside a word. A line ends where its singing
pauses for a second or more (what follows such a pause, a breath of the band left in the separated
voice, is not the line's). In legato singing, where each line runs into the next, a line starts where
the voice rises out of the breath before it, and is cut in that breath. The report lists the lines
with their beats and sections; don't quote lyrics back to the user beyond a few words to name a line.
Under them come the song's phrases, the sections `plan.py` drafts from: each starts on the downbeat its
phrase does. A chorus whose first line comes in before its downbeat (a pickup) starts on that downbeat;
a phrase sung again starts where its chords repeat the first time's, which can be half a bar off the
analysis' bars where the song has a bar of two beats. With no run of lines sung twice there are none,
and the analysis' sections stand.

### 5. hits

The original's own kick, averaged over the hits where it plays alone. "found" with a high correlation
is a clean kick: the remix's kick is built from it. No kick (no drums in the song): the remix makes
one of its own, tuned to the key; say so.

### 6. plan: the arrangement

`plan.py` drafts a complete remix from the analysis: the sections in a dance form, the original's
parts placed in each, drums and bass carried into sections that lack them (only where the chords
agree), the voice passages, the beat for each section's role, the transitions, the filters, the
levels. Its sections are the song's phrases (lyrics.py's list) when it has them, else the analysis'
table. Each fills whole bars of the remix: at a beat and a half for each of the original's beats, an
even number of the original's bars, so a section without voice is cut to that and a sung one plays its
last bar once more. A phrase's pickup is sung before its section, over the end of the one before; plan
notes where that falls over another line. Read its table, then make it this song's remix: the draft is
a start, not the remix.

- **The form**: `--form "A-B:role[:name] ..."` with the beat ranges of the phrases (or the analysis'
  table; plan notes a section that starts near a phrase but not on it) and the roles intro,
  verse, build, drop, peak, breakdown, final, outro. The usual shape: intro (the band, the beat
  coming in halfway), verse, build (the pre-chorus), drop (the chorus with the full beat), a shorter
  second verse, build, drop, **peak** (no voice, the heaviest beat, in the second half), **breakdown**
  (low and peaceful: the band and the voice only), a build out of it, **final** (the last chorus,
  the longest drop), outro. A section can be used twice; sections can be shortened (any whole bars).
  A is negative for a bar before the song's first beat (`-4-16:intro`, when the voice comes in at once).
- **A cold open** (`--cold-open A-B`): a hook line of the song (the chorus's or the outro's) sung over
  the low-passed intro before the beat comes in. Strong when the song has a line people know.
- **The heartbeat** (`--heartbeat`): the kick's "da-DUM" motif opens the song, races through the build
  out of the breakdown and slows to a stop at the end. For a song about the heart, a pulse, love, or a
  ballad's intimacy; not for every song.
- **The peak** (`--peak A-B`): 8 bars with no voice and the heaviest beat, after the second-to-last
  drop. By default the band of the original's longest passage without voice that no other section
  plays (a solo, an interlude: its own melody; plan's note says which), else the last chorus's first 8
  bars.
- **The tempo** (`--bpm`): the original's unless the user chose faster (Limits: a slow song, and the
  155 BPM ceiling). `plan.py` notes a tempo over 155 or under 110, and a voice stretched more than 10 %
  with the tempos that keep it near its own. A song in a triplet feel at a beat and a half for each of
  its beats (`q` 1.5, e.g. 144 BPM for one at 96) gets a straight kit, and its own drums are left out:
  their beat would fall every beat and a half of the remix's, and a beat finder follows it there.

Then edit `arrangement.json` itself for what the options don't cover (`references/arrangement.md`
has every field): move a passage of the voice, give a section other bars, add a gap before a drop,
an echo on a line's last word, a filter sweep, a crash. Keep to the method's rules
(`references/method.md`):

- **The song's own character**: its own tempo, its band, its voice, its depth. The remix adds weight
  and drive, it does not turn the song into another one. No new chords, no new melody, no synth
  leads replacing the band; few added sounds (impacts, risers, crashes) and only at transitions,
  those with a pitch (the impact, the toms) on the chords under them. Each kind at two transitions at
  most (the final's and the first drop's), not at every seam: the same whoosh between all the parts
  becomes a repeated noise. The parts without voice from different passages of the original.
- **Heavy beats**: a steady four-on-the-floor kick with a back-beat in the drops, the peak and the
  final; a shaker on the beat's division (16ths, triplets in a triplet feel), accented on the beat,
  in every groove; the original's drums kept under the new kit, as one kit. The beat must be found on
  the beat by a beat finder (Beat Saber maps are built on it): `check.py` measures that. In a triplet
  feel, no open hats: one on each beat's last third pulls a beat finder a third early.
- **The voice whole**: sung lines end whole; no lone syllables or fragments, no stutter chops, no
  re-pitching; a line may be echoed on its last word, when a breath comes before that word (one sung
  on out of the word before would be echoed with a bit of the line: render warns). Effects on the
  voice only at a few moments (an echo, a reverse swell), never on its pitch (no pitch shift,
  harmonizer, vocoder, auto-tune, tape stop or chorus).
- **The shape**: a peak in the second half, a low breakdown before the final, the final the
  longest and loudest stretch, no tape stops (a slowing to a stop of the whole mix).

`plan.py` refuses to overwrite an arrangement that exists (it may hold edits): `--force` drafts it
again, `--out <file>` writes a draft elsewhere to compare.

### 7. render

Writes `out/remix.wav` (24-bit) and prints each voice passage with the lines it holds, the balance it
set (voice, band, kit and bass on the reference section against the original's own balance, both
measured where the voice sings), the master's work and the loudness per section. A breakdown that
sits within 4 dB of the final (the voice carries the loudness, not the beat) is ridden down and
rises again through the build out of it, and a verse within 1 LU of the drops is ridden down to 1 LU
under them; the master's line says by how much. A passage that cuts through a line, or two that
overlap, is a warning: fix the arrangement. So is a passage that starts or ends where the voice still
sings (12 dB or less under its singing): a word is clipped there. About 10-30 s for a song.

### 8. check

`check.py` measures the remix (`references/checks.md` says what each number means and what to do):
1. **beat lock**: the remix's beats found by the Beat Saber mapper plugin's own beat finder (when that
   plugin is installed; else this plugin's), against the grid it was built on, section by section
   (a remix over 155 BPM is heard at half its tempo), and the margin it holds by (a thin one moves with
   a small change: lower the open hats); the sections without the kick as information (where the beat
   finder follows a band that plays off the grid, a map's cubes do too);
2. **the voice**: every passage the original's own samples (a residual far under -60 dB);
3. **harmony**: the band under the voice playing the chords the voice was sung over, and the added
   sounds (impacts, tom fills, echo repeats) on the chords under them;
4. **balance** against the original's own; 5. **loudness** by section and of the loud parts;
6. **colour**: the drops' spectrum by octave against the original's loudest sung section, and the
   drops' own balance (judge an older recording, thin in the lows, by this one);
7. **the rules**: whole lines, no overlaps, the voice cut where it is quiet, a peak in the second
   half, a low breakdown before the final, a shaker on the beat's division in the grooves, no lone
   fragments, no short sound at the voice's edges (a breath after the last word).

It draws `work/overview.png` (sections, waveform, loudness): show it to the user. Exit code 1 on a
hard failure (the beat off its grid, the voice not the original's, cut lines, overlaps): fix those
before the user listens.

### 9. The user listens

Ask the user to listen to `out/remix.wav` (and offer the overview picture) before exporting, and
change what they ask for in `arrangement.json`, then render and check again. What they say usually
means:

| The user says | What to change |
|---|---|
| "too far from the original", "it lowers the song's class", "sounds like a toy" | the original's tempo; the original's band in every section; the voice in whole verses and choruses; fewer added sounds (`levels.fx` down, fewer events); `kit.kick` "original" |
| "the beat is too light", "not heavy enough" | `levels.kit_over_original` +1.5 (up to +6), `bass_over_original` +1.5, `odrums_db` up in the drops |
| "the voice is buried" | `kit_over_original` down 1.5, or `voice_rides` +1.5 dB where it is buried |
| "the drop doesn't hit" | a gap of half a beat before it, an impact and a reverse crash on it, the build's high-pass sweep and riser (`events`, `filters`); two of each in a remix: move them from a drop that needs them less |
| "repetitive", "boring", "the same sounds between the parts" | fewer added sounds at the transitions (`check.py`'s rule names those over the limit); the parts without voice from other passages of the original (its solo, an interlude, the rest of its intro; the rule's note names an unused one); a peak from such a passage (`--peak`) |
| "too loud", "harsh", "pumping" | `master.target` down 1 (e.g. -6), `sidechain_band` lower |
| "too long", "too short" | the form: a second verse of 8 bars, one drop fewer or more, a shorter outro |
| "the transitions sound off", "out of harmony" | `check.py`'s harmony: the bars it lists (a passage over other chords: move it by whole bars), an added note off its chords, many echo repeats turned down (echo another line); a cold open over other chords than its own (plan's note): another line, or the band of its own bars under it |
| "the breakdown is boring" | the heartbeat in its second half, a reverse swell into its first line, an echo on its last line |
| "too slow for Beat Saber", "just the original, not a remix" | a faster tempo (`plan.py --bpm`, up to 155, or double time) and a busier beat; a freer remix (new synth parts, vocal chops) is beyond this plugin: say so |

### 10. export

`export.py` names the remix "<the original's main title> (Beat Saber Remix)" (without the release's
additions: " - Radio Edit", "(feat. ...)", "[Live]"; no English subtitle for a title in another
language), tags it from the original (artist, album artist, composer, lyricist; the album is the
remix's own title, this year, genre Electronic, its BPM and key; the original's artist, album and year
as "original" frames), writes the credits and section times in the comment, makes a cover from the
original's ("BEAT SABER REMIX" and the tempo on a band across it), and writes **one file, in the
original's own format**: an MP3 for an MP3 (320 kbps, whatever the original's bit rate), a WAV for a
WAV (24-bit, the master itself), a FLAC for a FLAC (24-bit, lossless), an Ogg Vorbis or Opus for an
Ogg Vorbis or Opus. Only descriptive text is taken from the original's tags: never its comments, store
or purchase identifiers, private frames or lyrics. `--dest` copies the file to a folder (ask where; the
user's Downloads is usual); a file of the same name there is replaced only with `--force`: ask first,
it may be a version the user keeps. `--title` and `--artist` override the tags.
`--format mp3|wav|flac|ogg|opus` writes another format: only when the user asks for one, or when the
original's format is none of these (export then stops and says so: ask the user which).

**Mapping it for Beat Saber** is the Beat Saber mapper plugin's work (`create_song.py` on the exported
file), and only when the user asks for it.

## Explaining results to the user

Plain words, not field names: "the remix is 3:45 at the original's 104 BPM, in A minor; the beat is
found on the grid in every drop; the voice is the original's own, in 4 passages; the loud parts sit
at -5 LUFS, about as loud as the original". Say what you changed and why, and what the check found.

## Things to keep in mind

- **Never change the plugin itself** (its scripts, references, tools or this file), and put no files
  inside its folder. It is an installed release: an update replaces it. When something comes out
  wrong, fix the remix with what belongs to it: `arrangement.json`, the scripts' options, the
  project's own files. Helper scripts of your own go in a scratch folder outside the plugin. Then tell
  the user plainly what the plugin got wrong (what, where in the song, what it should have done), so
  it can be fixed in the plugin itself.
- Measure what you report (`check.py`), and say what you could not measure: how it sounds is the
  user's call.
- Keep the user's earlier versions: before a big change, copy `arrangement.json` and `out/remix.wav`
  aside (or start a second project with `prepare.py`) when the user may want to compare; never
  overwrite a delivered file unasked.
