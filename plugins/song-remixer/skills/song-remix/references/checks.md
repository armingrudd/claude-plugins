# What check.py measures, and what to do about it

`python scripts/check.py "<project>"` prints seven parts, writes `work/check.json` and draws
`work/overview.png`. It exits with 1 on a hard failure (marked below): fix those before the user
listens. The rest are measurements to read against what is usual, and to tell the user about.

## 1. Beat lock (hard)

The remix's beats are found the way a Beat Saber map generator finds them: with the Beat Saber
mapper plugin's own beat finder when that plugin is installed (the line says which), else with this
plugin's grid fit, on the onsets weighed as that beat finder weighs them: every frequency bin alike,
so a broadband hit (a kick's click, a snare) counts more than a bass note's attack. (Weighed as the
analysis weighs them, the lows most, a band and a bass that pulse across the remix's beat, at a beat
and a half of it, outweighed the kick where the mapper heard the kick.) For each section the kick plays through: the share of the remix's beats with a
found beat within 25 ms, the median offset of the found beats, and **the margin**: the onset strength
on the beat against the strongest other position of the beat's division (the "and", a 16th; a third
in a triplet feel), as the beat finder sees it. The sections without the kit's kick (an intro before
the beat comes in, a breakdown of the band and the voice) are listed after them as information: a map
has cubes there too, on what the beat finder hears there, the original's band and drums.

- **Usual**: the tempo found is the remix's (within 0.2 %); 95-100 % on the grid in the drops, the
  peak and the final, offsets of a few ms (a beat finder lands on the attack: -10 to 0 ms).
- **The tempo found is another** (half, double, 3:2): hard failure. The beat is too weak against the
  band, or the hats push another feel: raise the kit (`levels.kit_over_original` +1.5), keep the
  accents on (`"accent"` not false), lower the open hats. A remix over 155 BPM is found at half its
  tempo whatever its beat: the Beat Saber mapper folds a tempo over 155 to half (and maps one under 80
  as a slow song). Build it at 155 BPM or under (`plan.py --bpm`).
- **A drop found off the grid** (under 80 % on the grid, the found beats over 25 ms away): hard failure,
  the offbeat is heard as the beat: lower the open hats and the offbeat hats in that section's
  `beat`, raise the kick, keep the sixteenths accented.
- **Every loud section found a third of a beat early** (a triplet feel, the median offset about a third
  of a beat, negative): open hats on the beats' last thirds, just before each beat. Take the `ohats`
  out of the `beat` (`plan.py` writes none in a triplet feel); the triplet hats and the shaker carry it.
- **Low shares in a quiet section** (an intro's first half, a breakdown with the heartbeat): usual,
  there is little beat to find there. Where an echo plays with no kick under it (a cold open, an
  outro's last bars), its repeats are what the beat finder hears: on a dotted 8th they pull it off the
  beat. Give that echo `"beats": 1` (its repeats on the beat).
- **A section without the kick found off the grid** (under 50 %, the found beats over 25 ms away; a
  note, not a failure): the beat finder follows the original's band there, and the band is off the
  remix's grid: the original played freely (a rubato opening) or drifts away from its mean tempo (a
  live take). A map's cubes there follow the band, not the grid. Usual in a rubato intro or a
  breakdown of the band alone; a soft beat under it (a shaker from its second bar) pulls the beat
  finder only partly onto the grid. Tell the user where it is when the remix is to be mapped.
- **A thin margin** (under 1.15x; a note, not a failure): the lock holds, but a small change can move
  it. The beat finder's onset envelope sums the rise of every frequency band, so a broadband sound on
  the off-beat (an open hat: hundreds of high bands) can match a kick heard in a few low ones; with the
  "and" as strong as the beat, it picks a phase or a tempo almost at random, and a remix that passed
  locks on the off-beat after a small change, or is found at 2/3 or half its tempo (3 dB on the open
  hats was enough). Lower the open hats (`levels.kit.ohats`, the section's `ohats` level), keep the
  sixteenths accented on the beat; where the original's own drums or band carry the "and" (their hats
  on the eighths), lower `levels.odrums_db` in that role or raise the kit. A louder beater click on the
  kick (`kit.beater`) changes little where the original's drums play under the kit: their hits already
  give the beat its top.

## 2. The voice (hard)

Each passage of the placed voice against the original's voice cut the same way (the same fades and
gain): the residual should be far under -60 dB (it is usually under -150 dB: the same samples). The
voice bus must be the placed voice high-passed and times its gain curve (the compressor and rides),
nothing else. A stretched passage (another tempo) is stretched by WSOLA and is listed, not compared.
A failure here is a fault of the plugin: report it to the user.

## 3. Harmony

Where the voice sings, the band under it should play the chord the voice was sung over (the same
root, or two notes in common, a beat either side for chords pushed ahead of the bar line). Usual:
95-100 %. Under 80 % it warns and lists the remix bars: the voice sits over other chords there.
Move that passage by whole bars to where the band plays its chords, or take the band under it from
the section the voice came from.

Then the added sounds: how many of the impacts' and tom fills' notes are tones of the chords under
them (all of them, unless an impact's `note` was given or its tail rings over chords that share no
tone), and how many echo repeats were turned down where their word clashes with the chord they land
on (`echo_gates` in `work/remix_meta.json`: each repeat's gain). Many turned down: the echo throws its
word into another chord; echo another line's last word, or a shorter echo (`taps`).

## 4. Balance

The voice, band, kit and bass on the reference section (K-weighted, against the voice), next to the
original's own, both measured where the voice sings (its 400 ms blocks within 15 dB of its loud
singing; a section with long gaps between its lines would read the band louder than it is). The kit and the bass are meant to be heavier than the original's (by `kit_over_original`
and `bass_over_original`, then held within -3..0 dB and -10..-5 dB of the voice); the band near its own.
"Against the band (an instrumental)": no voice in the song, so the kit and the bass are set against the
band (its lead) as in the original, heavier, and not held. "Where the original's balance puts the voice":
no voice sings in the reference; set `levels.reference` on a sung drop unless that was meant.

## 5. Loudness

By section (LUFS, ungated), the loud parts (the 90th percentile of 3-second windows) and the peak.
Usual: drops, the peak and the final near -5 to -6 LUFS, the loud parts within a dB or two of the
original's, the peak at -1.0 dBFS; verses and builds 1-3 LU under the drops; the breakdown at least
2 LU under the final (`render.py` rides it down to 4 LU under when the voice alone keeps it loud, and
says so in its master line; a verse within 1 LU of the drops it rides down to 1 LU under them); the peak section about as loud as the drops (a peak far under them has lost its
weight: lift its band with `band_rides`, or its kick).

## 6. Colour

The drops' spectrum by octave (31 Hz up to 16 kHz), against the original's loudest sung section,
each relative to its own loudest octave. Usual: the lowest octave (31-63 Hz) +2 to +4 dB (the heavier
kick), the middle within a dB or two. Over +6 dB in the lows is boomy (lower `kit_over_original` or
`bass_over_original`); +3 dB or more in the top octaves is bright or harsh (lower `levels.kit.hats`,
`shaker`, `ride`).

The second line is the drops' own balance. An older recording is often thin in the lows (its lowest
octave 12 dB or more under its loudest; the line says so) and dark on top: any kick then reads far over it
(+10 dB and more) though the remix is not boomy. Judge the lows there by the drops' own balance: the
lowest octave within about 3 dB of the two above it (over +4 dB is boomy), and the top octave 8 to 14 dB
under the loudest (within 6 dB is harsh).

## 7. The rules

| rule | what to do when it fails |
|---|---|
| sung lines end whole (hard) | a passage cuts through a line: move its `from` or `to` to a beat between lines (`work/lines.json`, `k_on` / `k_end`) |
| no voice passages overlap (hard) | move one passage's `at`, or shorten it |
| the voice cut where it is quiet | a passage starts or ends where the voice still sings (12 dB or less under its singing, `cut_db` in `work/remix_meta.json`): a word is clipped there. Move that end to another line's end, one whose cut is deep (`work/lines.json`: `quiet_db` -15 or lower), or check the line's times (a wrong shift of the lyrics) |
| a peak in the second half | move the peak section after the middle of the remix (after the second-to-last drop) |
| a low breakdown rising into the final | add a breakdown before the final, or take its drums and bass out |
| a shaker in 16ths (triplets) in the grooves | add `{"inst": "shaker", "step": 0.25}` (`"1/3"` in a triplet feel) to that section's `beat` |
| no lone fragments of the voice | a passage holds no whole line: widen it to whole lines, or take it out |
| echoes on words that follow a breath | an echo's word is sung on out of the one before it: the voice falls less than 20 dB under the line ahead of it (`echo_cuts` in `work/remix_meta.json`, `dip_db`), so every repeat starts with a cut-off bit of the line. Echo the last word of another line, one that follows a breath (`plan.py` picks only those), give `"word": [k_on, k_end]` where the voice is quiet before `k_on`, or take the echo out |
| added sounds on the chords under them | an impact or a tom note is no tone of a chord under it (listed): an impact's `note` given by hand, or an impact whose tail rings over chords that share no tone. Move the impact to the drop's first beat, or give it a `note` of those chords |
| each added transition sound at a few transitions only | an impact, a reverse crash or a riser at more than two transitions, a downlifter or a beat repeat at more than one (`common.SEAM_FX`): the same sound between every part is heard as a noise of its own, again and again. Keep them where the song turns most (into the final, into the first drop) and take the others out; the gap, the crash, the rolls and the original's fills carry those transitions |
| the parts without voice from different passages | one passage of the original's band plays in three or more sections where no voice sings (named): the remix repeats itself there. Give one of them another passage without voice, the original's unused one when the note names it (a solo, an interlude), or a voice passage |
| no short sound at the voice's edges | heard in the voice as it is heard (after its compressor): a sound under 0.25 s at a passage's start, before its first line, or a quiet one at its end, with a gap after (before) it: a breath after the last word, the end of the line before. Told apart where the trim tells them (the voice under -44 dB for 0.12 s between them: a flicker in a word's fading end is the word's) and counted when heard (its peak over -38 dB). `render.py` cuts these off (`trim`, on by default, `trimmed` in `work/remix_meta.json`); one left means a sound the trim could not tell from singing: move that end to another line's end |

## The overview picture

`work/overview.png`: the remix's sections coloured by role, the waveform (peak in grey, RMS in white)
and the loudness over time (yellow). Show it to the user with the summary: it shows the shape at a
glance (the builds rising, the drops level, the peak, the dip of the breakdown).
