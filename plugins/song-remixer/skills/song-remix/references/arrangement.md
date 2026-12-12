# arrangement.json

The remix, as a file: which part of the original plays where, the beat, the transitions, the levels.
`plan.py` writes a first one; you edit it; `render.py` plays it. Every field is listed here. The
examples are made up (a song at 104 BPM in A minor, 4 beats a bar).

## Two kinds of beats

- **original beats `k`**: the analysis' numbers (`work/analysis.json`, the report's table). Beat 0 is
  a downbeat in the song's first bar; a bar before it (a pickup, a voice that comes in at once) has
  negative beats. `k` can be fractional (beat 37.5 is the "and" after beat 37; in a triplet feel
  37.333 and 37.667 are its thirds).
- **remix beats `b`**: the remix's own. Beat 0 is the first beat of the first section; negative beats
  are the lead-in (a cold open sings there). `q` remix beats pass for each original beat (1; 2 makes
  a double-time remix; 1.5 plays a song in a triplet feel with its triplet eighth as the remix's
  eighth, two of its bars three of the remix's).

Sections, the beat and the events use remix beats; the original's parts say which original beats
they play.

## Top level

```json
{
  "version": 1,
  "title": "Example Song (Beat Saber Remix)",
  "grid": { "bpm": 104.0, "t0": 0.5, "beats_per_bar": 4, "subdivision": 4 },
  "remix": { "bpm": 104.0, "q": 1.0, "lead_in": 4, "end": 256.0, "tail": 262.0, "key": "Am",
             "beats_per_bar": 4, "subdivision": 4, "seed": 11 },
  "sections": [ ... ], "band": [ ... ], "drums": [ ... ], "bass": [ ... ], "voice": [ ... ],
  "beat": { ... }, "events": [ ... ], "filters": [ ... ], "levels": { ... }, "master": { ... },
  "kit": { "kick": "original" }
}
```

| field | what it is |
|---|---|
| `title` | the remix's title (`export.py` names and tags the files by it) |
| `grid` | the original's beat grid, from the analysis (leave it; render.py warns when it is not the analysis' grid: analyze.py ran again after plan.py) |
| `remix.bpm` | the remix's tempo; another than `grid.bpm × q` stretches every part (WSOLA; the voice keeps its pitch) |
| `remix.q` | remix beats per original beat: 1, 2 (double time) or 1.5 (a triplet feel's triplet eighth as the remix's eighth) |
| `remix.lead_in` | beats before remix beat 0 (the file starts 0.05 s before them): room for a cold open's pickup |
| `remix.end` | the last section's end (remix beats) |
| `remix.tail` | where the music has rung out (remix beats): the file ends 2.5 s after it, its last 2 s fading |
| `remix.key` | the key the kick and toms are tuned to |
| `remix.subdivision` | how the remix's beats divide (from the analysis' feel): 4, straight (8ths and 16ths), or 3, a triplet feel (a song in 6/8 or 12/8 at its own tempo or in double time; at `q` 1.5 its triplets are the remix's 8ths: 4). The fills, the rolls, the repeats, the gap before a drop and the echo's delay follow it |
| `remix.seed` | the random seed of the hits' small variations |
| `kit.kick` | `"original"`: the kick built from the original's own (`hits.py`); anything else: a kick of its own |
| `kit.beater` | the kick's 3 ms beater click against the kick's peak (default 0.126, -18 dB): its top, the beat in the high bands for a beat finder. Where the original's drums play under the kit, their hits give the beat its top already, and a louder click changes the margin little (`check.py`) |

## sections

```json
{ "name": "drop 1", "role": "drop", "start": 48.0, "end": 80.0, "source": [48.0, 80.0] }
```
In order, end to end. `role` is one of intro, verse, build, drop, peak, breakdown, final, outro: the
beat patterns, the reverb on the voice, the original drums' boost and the sidechain depths follow it.
`name` is how `beat` and the levels' tables refer to the section. `source` (original beats) is a note
of where it came from; what plays is in `band`, `drums`, `bass` and `voice`. Each section fills whole
bars of the remix: the beat's patterns (`on`) lie on the remix's own bars, counted from its beat 0, so a
section of a bar and a half moves every pattern after it by half a bar.

## band, drums, bass: the original's parts

```json
"band":  [[0.0, 16.0, 0.0], [16.0, 48.0, 16.0], [48.0, 80.0, 48.0]],
"drums": [[48.0, 80.0, 48.0], [88.0, 96.0, 112.0]],
"bass":  [[16.0, 48.0, 16.0]]
```
Each block `[b0, b1, k0]`: remix beats b0 to b1 play the original's part from original beat k0 on. A
sung section whose bars fill no whole bars of the remix (an odd number of them at `q` 1.5) plays its last
bar once more: a second block from that bar's k0 (`plan.py` does that). At `q` 1.5 `plan.py` gives no
`drums` blocks: the original's beat would fall every beat and a half of the remix's.
Blocks next to each other cross-fade just before their shared bar line (the downbeat's attack stays
whole). A part with no block somewhere is silent there. To carry the drums of a chorus under a verse
that has none, give a block with the chorus's k0 at a bar offset where the chords agree (`plan.py`
does that, and says from where and how well the chords agree); the bass only where the chords agree
(it plays the chord's root).

## voice: passages of the original's voice

```json
{ "name": "verse 1, drop 1", "from": 15.0, "to": 79.0, "at": 15.0 }
{ "name": "cold open", "from": 232.0, "to": 248.0, "at": -2.0, "fade_out": 0.5, "gain_db": -1.0 }
```
Original beats `from` to `to` sung at remix beat `at` (the original's beat `from` lands on `at`). A
passage may start before its section: a phrase's first line sung before its downbeat (a pickup) comes in
over the end of the section before, as in the original.
The cut points snap to the quiet points between lines (within 2 beats; `"snap": false` cuts exactly
on the beats), so a passage never starts or ends inside a word; `render.py` lists the lines each
passage holds and warns when one is cut. Then a short sound at either edge is cut off (`"trim"`,
default true): a breath or a click after the last word (a quiet sound under 0.25 s after a gap), the
end of the line before ahead of the first word; heard alone, each is a fragment of voice. A short sung
word at the end stays (the line ends whole). `fade_in` (default 0.015 s), `fade_out` (0.08 s) and
`gain_db` (0) are optional. Passages must not overlap (a warning). Keep a passage's lines whole: a
passage from a beat before its first line to a beat after its last one.

## beat: the new kit, per section

```json
"beat": {
  "drop 1": [
    { "inst": "kick", "level": 1.0 },
    { "inst": "back", "level": 1.0, "on": [1, 3] },
    { "inst": "hats", "level": 0.7, "step": 0.25 },
    { "inst": "shaker", "level": 0.85, "step": 0.25 },
    { "inst": "ohats", "level": 0.6, "on": [0.5, 1.5, 2.5, 3.5] }
  ],
  "build 1": [
    { "inst": "kick", "level": 0.7, "to": -4 },
    { "inst": "shaker", "level": [0.5, 1.0], "step": 0.25, "from": 4, "to": -2 }
  ]
}
```
A list per section name. Each entry plays one instrument:

| key | meaning |
|---|---|
| `inst` | `kick`, `heartbeat` (a soft kick a 16th before the kick, a third in a triplet feel: "da-DUM"), `back` (snare and clap together: the back-beat), `snare`, `clap`, `hats` (closed), `ohats` (open), `shaker`, `ride` |
| `level` | a gain (1.0 = full); `[a, b]`: a ramp from a to b over the entry's span |
| `step` | every `step` beats (1: quarters, 0.5: eighths, 0.25: sixteenths; `"1/3"`: triplets, `"1/6"`: sixths, as a fraction, which adds up exactly) |
| `on` | instead of `step`: positions in each bar (`[1, 3]`: beats 2 and 4; `[0.5, 1.5, ...]`: the offbeats; fractions as `"2/3"`) |
| `from`, `to` | the span, in beats from the section's start; a negative `to` counts back from its end |
| `accent` | sixteenths, eighths, triplets and sixths are accented on the beat (16ths 0.62, 0.3, 0.42, 0.3; 8ths 0.62, 0.42; triplets 0.62, 0.3, 0.42; sixths 0.62, 0.26, 0.36, 0.26, 0.42, 0.26) unless `false`: a beat finder then hears the beat, not the offbeat |

A kick on every beat with a back-beat is the drop; a shaker on the beat's division (16ths, `"1/3"` in
a triplet feel) belongs in every groove. In a triplet feel, no `ohats`: on the beat's last third they
pull a beat finder a third early (`references/method.md`, The beat).

## events: transitions and effects

Each is `{ "type": ..., ... }`, in remix beats:

| type | fields | what it does |
|---|---|---|
| `crash` | `at`, `level` | a crash cymbal |
| `impact` | `at`, `level`, `note` | a deep sub drop with a low boom: the first beat of a drop. Its sub falls onto a note every chord under its tail has (29-58 Hz, in the recording's tuning); `note` ("D", "F#") sets it by hand |
| `reverse_crash` | `at`, `level` | a reversed crash ending at `at` |
| `riser` | `from`, `to`, `level` | a rising noise sweep |
| `downlifter` | `at`, `beats`, `level` | a falling sweep from `at` |
| `snare_roll` | `from`, `to`, `level` (start) | a roll speeding up (quarters, 8ths, 16ths, 32nds; in a triplet feel beats, 3rds, 6ths, 12ths) and swelling to full |
| `snare_fill` | `at`, `levels`, `step` | a hit per level, `step` apart, from `at`: four 16ths (three triplets in a triplet feel) |
| `tom_fill` | `at`, `n`, `step`, `level` | `n` hits `step` apart on the toms, down the tones of the chord under each hit, ending at `at`: eight 16ths (six triplets in a triplet feel); `n16` is `n`'s older name |
| `kick`, `heartbeat` | `at`, `level` | one hit |
| `gap` | `from`, `to` | the music stops (the voice and the effects go on): half a beat before a drop (a third in a triplet feel) |
| `beat_repeat` | `from`, `to`, `slice` (beats: 0.5, `"1/3"` in a triplet feel), `buses` | the first `slice` of the span repeated over it (default: the drum buses) |
| `echo` | `line` (index in `work/lines.json`) or `phrase` (the analysis') or `word: [k_on, k_end]`; `at`, `beats` (0.75; `"2/3"` in a triplet feel), `fb` (0.48), `taps` (5), `level`, `gate` (true) | the last word of a line thrown into a ping-pong echo, band-passed; `at` defaults to where that word is placed. The line must be one a passage holds whole, and its last word one that follows a breath: render warns about a word sung on out of the one before (every repeat would start with a cut-off bit of the line) and records each echo's dip ahead of its word (`echo_cuts`). Each repeat is turned down where its word clashes with the chord it lands on (`echo_gates`: each repeat's gain); `"gate": false` keeps them all |
| `reverse_swell` | `bus` (`band`, `voice`, or another bus), `src`, `beats`, `into`, `level`, `lp` | the reverb of `beats` beats of a bus from `src`, reversed, swelling into `into` |

An impact, a reverse crash and a riser go at two transitions at most in a remix, a downlifter and a beat
repeat at one (`common.SEAM_FX`): `plan.py` keeps to it and `check.py` checks it.

## filters: sweeps

```json
{ "buses": ["band", "odrums", "obass", "kick"], "type": "hp", "from": 63.5, "to": 72.0,
  "points": [[63.0, 20], [64.0, 20], [71.5, 380], [72.5, 380]] }
```
A low-pass (`lp`) or high-pass (`hp`) filter over `from` to `to` whose cut-off (Hz) moves through
`points` (`[remix beat, Hz]`, interpolated on a log scale); `order` 2 by default. Buses: `band`,
`odrums`, `obass`, `kick`, `snare`, `hats`, `ohats`, `shaker`, `ride`, `crash`, `toms`, `impact`,
`roll`, `riser`, `fx`, `vfx` (the voice's echoes), `voice`, and the groups `music` (the band, the
original's drums and bass, and the beat), `drums`, `kit`, `all`.

## levels

The balance is set on a **reference** section (`levels.reference`, remix beats; default: the first
sung drop) and holds everywhere else as the arrangement makes it. All optional; the defaults:

| field | default | meaning |
|---|---|---|
| `reference` | the first sung drop | `[b0, b1]` where the balance and the loudness target are set |
| `balance` | `"original"` | the kit and the bass against the voice as in the original (its loudest section with voice, drums and bass), heavier by the two below, both measured where the voice sings; any other value: `kit_vs_voice` and `bass_vs_voice` as given. An instrumental: against the band, its lead (`references/method.md`) |
| `kit_over_original` | 3.5 | dB the kit (the original's drums and the new kit) is louder against the voice than in the original; the result is held between -3 and 0 dB against the voice |
| `bass_over_original` | 3.0 | the same for the bass, held between -10 and -5 dB |
| `kit_vs_voice`, `bass_vs_voice` | -1.5, -8.5 | used when `balance` is not `"original"` (K-weighted dB) |
| `odrums_db` | drop, peak, final, intro, outro +2; verse, build +1 | the original's drums raised by role |
| `sidechain_bass`, `sidechain_band` | by role (bass 0.5 in the loud roles; band 0.08 to 0.2) | how deep the kick ducks them (0 to 1) |
| `kit` | kick +0.5, snare -3, hats -16, ohats -21, shaker -19, ride -16 | each new instrument against the original's drums on the reference (dB). The open hats sit on every "and": louder, they leave the beat finder's beat thin against its off-beat (`check.py`'s margin) |
| `fx` | crash -12, impact -7, riser -13, fx -11 | the effects' peaks (dB, before the master; the crash then moves with the kit) |
| `toms_vs_snare`, `roll_vs_snare`, `vfx_vs_voice` | 0.85, 0.6, 0.3 | peak ratios |
| `voice_hp` | 90 | the voice's high-pass (Hz) |
| `voice_compressor` | `"auto"` | on when the voice's loudest syllables jump out (over 13 dB above its sung level): 3:1 from 2 dB over that level, a limiter at +9 dB; its level on the reference is kept. `true` / `false` force it |
| `reverb_voice` | intro -14, breakdown -12, outro -16, end -14, else -24 | the hall on the voice by role (dB) |
| `band_rides`, `voice_rides` | `[]` (`plan.py` lifts the band 2 dB in a peak without voice) | `[[remix beat, dB, ramp seconds], ...]`: each point steps the level to that dB, held until the next |
| `drum_bus_drive` | 0.9 | the drum bus (the original's drums, kick, snare, toms) saturates together at this share of its loud peak on the reference |
| `verse_under_drop` | 1.0 | where a verse is not this many LU under the drops and the final (their median), the whole mix rides down there by the difference, back up over half a beat into what follows; 0: off |
| `breakdown_under_final` | 4.0 | where a breakdown before the final is not this many LU under it (the voice carries its loudness), the whole mix rides down there by the difference and back up through the build after it; 0: off |

Tables by role (`odrums_db`, `sidechain_*`, `reverb_voice`) also take a section's name, and `default`.

## master

| field | default | meaning |
|---|---|---|
| `bus_comp_ratio` | 2.0 | a slow bus compressor from 1 dB over the reference's level (1 or 0: off) |
| `target` | -5.0 | the reference's loudness (K-weighted, ungated, LUFS): loud and dense like a club mix, as loud as most mastered pop |
| `clip_ceiling`, `clip_knee` | -0.9, 1.5 | a soft clipper at 4x the sample rate, its knee starting 1.5 dB under -0.9 dBFS |
| `ceiling` | -1.0 | the peak limiter's ceiling (dBFS) |
