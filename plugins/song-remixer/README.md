# song-remixer

A Claude Code plugin (and plain Python scripts) that makes a remix of a song from its audio file:
a new arrangement with heavy beats, for Beat Saber and for dancing, built from the song's **own**
voice, band, drums and bass.

- **The song's own parts**: the song is separated into its voice (MelBand-RoFormer), drums and bass
  (Demucs) and the band (everything else), which add up to the original sample for sample. The voice
  in the remix is the original's own samples: never re-sung, re-pitched or chopped.
- **A new form**: the original's sections re-arranged into intro, verses, builds, drops, a **peak**
  without voice in the second half (from the original's own solo or interlude when the remix plays it
  nowhere else), a low **breakdown**, the **final** and an outro; optionally a cold open (a hook line
  over the low-passed intro) and a heartbeat motif. Drums and bass are carried into sections that lack
  them, only where the chords agree. Added transition sounds (impacts, risers, downlifters) at a few
  transitions only, not at every seam.
- **A heavy beat** from the original's own kick (averaged from its hits, its low end sunk to the
  key's root, saturated), four on the floor with a back-beat, sixteenths accented on the beat (so a
  beat finder, and a Beat Saber map, find the beat and not the offbeat), saturated together with the
  original's drums as one kit; sidechain on the bass and the band. A song in 6/8 or 12/8 is found to
  divide its beats in three, and its kit, fills and rolls play triplets; or it plays at a beat and a
  half for each of its beats, its triplet eighth the remix's eighth, with a straight kit.
- **Sections where the song's phrases start**: from its sung lines (the lines sung again, the chorus
  that comes in on a pickup, a verse sung again where its chords repeat, also half a bar off the bars
  where the song has a bar of two beats), each a whole number of the remix's bars.
- **The original's balance and depth kept**: the kit and the bass set against the voice as in the
  original, a little heavier; mastered loud (about -5 LUFS in the drops) with a soft clipper and a
  limiter.
- **Checked by measurement**: the beat found on the remix's grid (with the
  [Beat Saber mapper](../beat-saber-mapper)'s own beat finder when it is installed), the voice the
  original's own samples, the band under the voice playing the chords it was sung over, the balance,
  the loudness by section, the colour against the original, and the method's rules (whole lines, no
  overlaps, the voice cut where it is quiet, a peak in the second half, a low breakdown, a shaker on
  the beat's division, each added transition sound at a few transitions, no passage of the band again
  and again where no one sings), with an overview picture. The key and the chords are read on the recording's
  own tuning (an old recording can be up to half a semitone off A440), and each sung line is found where
  it starts, also in legato singing where the lines run into each other.
- **Delivered**: "<title> (Beat Saber Remix)" as one file in the original's own format (an MP3 at
  320 kbps for an MP3, a 24-bit WAV or FLAC for a WAV or FLAC, an Ogg Vorbis or Opus for an Ogg), tagged
  from the original (nothing private of the original's file copied) with a cover made from the
  original's.

The arrangement is a JSON file the agent drafts with `plan.py` and then edits: every section, passage
of the voice, hit and transition is in it, and `render.py` plays it.

## How a remix is made

```
python scripts/prepare.py "<song file>" "<project>"      copy the song, decode it, read its tags and cover
python scripts/separate.py "<project>"                   the voice, drums, bass and band
python scripts/analyze.py "<project>"                    beat grid, key, chords, sections, balance
python scripts/lyrics.py "<project>" --fetch             the sung lines (lrclib.net) found in the voice
python scripts/hits.py "<project>"                       the original's own kick
python scripts/plan.py "<project>" [--form ...]          a first arrangement.json, then edited
python scripts/render.py "<project>"                     out/remix.wav
python scripts/check.py "<project>"                      measured against the method
python scripts/export.py "<project>" --dest "<folder>"   one tagged file in the song's format, a cover
```
(`scripts/` is `skills/song-remix/scripts/`.) With the plugin installed, ask Claude for a remix of a
song file: the skill (`skills/song-remix/SKILL.md`) runs these, makes the arrangement this song's
own, and asks you to listen before it delivers. The method, every rule and number:
[`references/method.md`](skills/song-remix/references/method.md); the arrangement's fields:
[`references/arrangement.md`](skills/song-remix/references/arrangement.md); the checks:
[`references/checks.md`](skills/song-remix/references/checks.md).

## Install

### As a Claude Code plugin

```
claude plugin marketplace add armingrudd/claude-plugins
claude plugin install song-remixer@armingrudd
```
or `/plugin marketplace add armingrudd/claude-plugins` and `/plugin install song-remixer@armingrudd`
inside a session. The skill checks for a newer version at the start of each task and, if you say
yes, updates itself.

### Just the scripts

Python 3.10+:
```
pip install -r requirements.txt          # numpy, scipy, soundfile, Pillow
# to separate songs (PyTorch; with an NVIDIA GPU, first:
#   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128)
pip install demucs "audio-separator[gpu]"   # ([cpu] without an NVIDIA GPU)
```
Demucs gives the drums and the bass (its model ~80 MB); audio-separator's MelBand-RoFormer a much
cleaner voice (~0.9 GB, downloaded once into `%LOCALAPPDATA%/song-remixer/models` or
`~/.cache/song-remixer/models`; when the Beat Saber mapper plugin has already downloaded it, its copy
is used). Without them, `separate.py --stems-from <folder>` takes vocals, drums and bass separated
elsewhere. No ffmpeg is needed. Songs in: mp3, wav, flac, ogg (Vorbis or Opus); the remix comes out in the
song's format.

## What it runs and touches

- **Files**: the song file is copied into the project folder and never changed; everything else is
  written inside the project folder (`work/`, `arrangement.json`, `out/`), and `export.py --dest` copies
  the finished file to the folder you name (replacing a file there only with `--force`).
- **Internet**: `lyrics.py --fetch` asks lrclib.net for the song's synced lyrics by artist and title
  only; `plugin_version.py` reads the newest version number from this marketplace on GitHub; the
  separators download their models once. Nothing about you or your files is sent.
- **Tags**: only descriptive text and the front cover are read from the original's tags. Store frames
  that identify the copy (private frames, purchase data, store comments) are never read into the remix.

Only remix songs you have the right to use, for your own listening and playing.

## Tests

```
python tools/selftest.py
```
Builds a made-up song (no real music; a synthetic voice singing made-up syllables over a chord loop,
its parts written as they were mixed, so no separator is needed), tags it like a store download, and
runs every script on it, checking what each promises: the tempo, beat, key, chords and sections found,
the sung lines, the kick, the beat lock, the voice's samples, the rules, the file delivered for an
original in each format (WAV, MP3, FLAC, Ogg Vorbis, Opus, and one export does not write) with its tags
and cover, nothing private copied, the tags read from originals in each format, the title helpers, an
instrumental that starts before its first bar, the same song in 12/8 tuned 45 cents flat (the tuning,
the key and the chords found, the triplet feel, the kit in triplets, a line's end not run on to a stray
sound after it; and played at a beat and a half for each of its beats: a straight kit without its drums,
whole bars, the beat found at that tempo), the phrases found from sung lines (a pickup, a verse sung
again half a bar off the bars, a refrain that gives none), a voice singing legato for four minutes with its lyrics timed early (the lyrics' shift,
every line found where it starts, every cut in a breath), plan's notes on the tempo, the footprint check
and the version check. About two minutes; it runs on every push in GitHub Actions (Python 3.10 and 3.13), with
`claude plugin validate --strict` on the plugin and the marketplace.

`python tools/footprint_check.py "<folder>" [...] [--term "<text>"]` checks, before a push, that no
title, artist, album or composer from the tags of the songs in those folders (nor a remixer or a film
their titles name), no line of their .lrc lyrics and no piece of a line quoted as an example or used as
test data appears anywhere in the repository. Quotes are what stands in quote marks, and in Python every
string but a docstring; a piece made of everyday words and the repository's own words passes.

## Plugin layout

```
.claude-plugin/plugin.json, icon.png
skills/song-remix/SKILL.md               the workflow the agent follows
skills/song-remix/references/            method.md, arrangement.md, checks.md
skills/song-remix/scripts/
  prepare.py separate.py analyze.py lyrics.py hits.py plan.py render.py check.py export.py
  common.py        project paths, audio I/O, filters, loudness, the beat grid, keys and chords
  beats.py         onsets, tempo and the grid fit
  kit.py           the kit: the heavy kick from the original's, snare, hats, shaker, toms, effects
  dynamics.py      compressor, clipper, limiter, sidechain
  tags.py          reading and writing tags (ID3, RIFF INFO, Vorbis comments) and the cover
  plugin_version.py  is this the newest version (and --update)
  userpkgs.py      finds packages in the user's own folder under python -I
tools/selftest.py, tools/footprint_check.py
```

## License

MIT
