# The method

What a remix made with this plugin is, and why each rule and number is what it is. The scripts follow
it; read it to explain a remix or to change an arrangement in its spirit.

## What makes a remix good

1. **It keeps the original's character.** The depth of the song, its weight, its own voice and band
   carry the remix. A remix that replaces the band with bright synths, speeds the song up and adds a
   party beat sounds like a toy and lowers the song's class, however busy it is. The creativity goes
   into the arrangement: the form, the moments (a cold open, a peak, a breakdown), the transitions, and
   the weight of the beat.
2. **It has heavy beats.** For Beat Saber (a map is built on the beat and on what the player hears) and
   for dancing: a steady kick on every beat in the drops, a back-beat, sixteenths that drive, and a beat
   that a beat finder finds on the beat, not half a beat off.
3. **The voice stays whole.** The original's own samples: lines end whole, no lone syllables or
   fragments, no stutter chops, no re-pitching. A line's last word may echo, when a breath comes
   before it: a word sung on out of the one before has no edge of its own, and its echo would start
   every repeat with the end of that word. Effects on the voice are moments, not its sound: an echo
   throw or a reverse swell where the song turns, a handful in a whole remix, and never one that
   changes its pitch (no pitch shift, harmonizer, vocoder, auto-tune, tape stop or chorus). A singer's
   voice is often what the song's listeners love and respect it for.
4. **It has a shape.** Builds into drops; a peak in the second half that the song itself never had; a
   low, peaceful breakdown before the final; the final the longest and fullest stretch. No tape stops.
   And variety from the song itself: the parts without voice from the original's own passages without
   voice (a solo, an interlude, the rest of a long intro), each a different one, and few added sounds
   between the parts. One passage of the band played again and again where no one sings, or the same
   whoosh at every transition, makes a remix repetitive, however heavy its beat.
5. **It plays well in Beat Saber.** Remixes play best at 110-155 BPM. A slow song remixed at its own
   tempo plays slow in the game, and can sound like the original with a beat added; but a song turned
   into a fast synth party loses its class (1). Which one the user wants differs from song to song, so
   for a slow song ask them before planning. Faster is `plan.py --bpm` (WSOLA: the voice keeps its
   pitch; keep the stretch within about 15 %, more sounds hurried), or double time for a song of
   55-77 BPM (its beat split in two, nothing stretched). A song in a triplet feel (6/8, 12/8) of
   85-103 BPM plays at a beat and a half for each of its beats (128-155), its triplet eighth the
   remix's eighth and its voice stretched a few percent at most: its swing becomes a straight groove,
   two of its bars three of the remix's. Over 155 BPM the Beat Saber mapper hears half
   the tempo, and it maps a song under 80 BPM as a slow one, with few elements.

## The original's parts

- **The voice**: MelBand-RoFormer (audio-separator) when installed, else Demucs. The separator scales
  each output it writes to its own peak, so the voice would come out at the wrong level against the
  rest. The song goes in at a 0.5 peak and the true scales are solved from song = a·voice +
  b·instrumental (least squares): the voice is restored to its level in the song, exactly.
- **The drums and the bass**: Demucs (htdemucs).
- **The band**: the song minus the voice, the drums and the bass: everything else (keys, guitars,
  strings, pads, backing vocals), nothing lost. The parts add up to the original sample for sample.
- **The kick**: the original's own, averaged over the hits where it plays alone (no snare with it, a
  strong low rise): on a click the hits line up within a few ms, and what plays under them (the band's
  bleed) averages out.

## The grid, the key, the chords, the sections

- **Beats**: onsets from a spectral flux in 24 log bands (lows weighted most), the tempo from their
  autocorrelation under a prior around 120 BPM (other tempi are listed: half, double, 3:2), then a comb
  fit of tempo and phase, refined by least squares on the onset peaks. The beat sits where the hits
  start to rise, where a beat finder (and the Beat Saber mapper's) hears it: a point up the rise (30 %
  of the way to its peak) is 10-25 ms late on hits that rise slowly, an old recording's, and then the
  remix's kick comes after the original's hits and the kick taken from them loses its start. One
  numbering of the original's beats (k) serves every later step; a recording that changes tempo gets
  one fit per stretch.
- **The feel**: whether the beats divide in two and four (8ths, 16ths) or in three (a song in 6/8 or
  12/8, its beat the dotted quarter; a shuffle counts as three). The onsets of the drums, the band and
  the bass are folded onto the beat and the profile's 3rd harmonic is set against its 2nd and 4th:
  onsets a third of a beat apart make the 3rd, a half or a quarter apart the 2nd and the 4th. Over
  1.5 times is a triplet feel; between 0.8 and 1.5 the report calls it unclear (`--feel` decides).
- **Tuning**: where the recording sits against A440, from where its spectral peaks (150-2000 Hz,
  0.37 s frames, interpolated between bins) fall between the equal-tempered semitones: their weighted
  circular mean, refined on the peaks within 30 cents of it. An old recording copied off tape is often
  off by up to half a semitone (a third of a semitone is common), and a chroma on A440's semitones would then
  share every note between two pitch classes. The chroma is read on the recording's own semitones, and
  the kick's tail, the toms and the impact are tuned to it. Near a quarter tone (40-50 cents off) a recording reads
  as either semitone: the key's name may be a semitone off, its tuning is right.
- **Chords**: a chroma per beat from the band and the bass, decoded over 60 chords (12 roots × major,
  minor, 7, m7, maj7) and "no chord" with Viterbi (a chord tends to last; changes at bar lines are
  likelier; the bass's note favours the chord's root; the key's own chords are favoured a little).
- **Meter and downbeat**: from where the chords change most often and where the kick is.
- **Key**: Krumhansl–Kessler profiles; a relative major or minor tie is broken by which tonic chord
  plays more.
- **Sections**: self-similarity novelty per group of features (the band's chords, the voice's
  melody, the parts' levels), so a change in one is not hidden by what the others hold steady, plus
  the bars where the voice, drums or bass come in or stop. Alike sections share a letter by their
  chords and melody first (a chorus without its drums is still the chorus); each gets a guessed role.
- **Phrases**: where the sections really start, from the sung lines (common.phrase_sections). Lines
  alike in 60 % of their words are one line sung again; a phrase starts after a pause of two bars, where
  a run of two different lines or more that is sung again elsewhere begins (the line before it not the
  one before its repeat: a chorus coming in), and where such a run's repeat goes on with other lines.
  A phrase sung twice or more over is one; the one sung most often is the chorus. Each starts on a
  downbeat: the first time, the bar line at or after its first line (a pickup, up to a bar minus half a
  beat before it) or the one before it (a line up to two beats late), whichever gives the phrase an even
  number of bars; each time again, where its chords repeat the first time's best within a bar of where
  its lines say. Another phase than the bars before it only when the chords say so clearly (0.8 or more
  agreeing, 0.15 over the best on the same phase): there the song has a bar of two beats, and its bars
  are half a bar off the analysis' one grid of bars from then on. Between the phrases, the analysis'
  sections there (an intro, an interlude, the outro); a stretch under four bars is the tail of the
  phrase before it (the band's answer to its lines). Lyrics whose lines come again and again in short
  runs (a quarter of the phrases under three bars: a refrain line sung over and over) give none. A
  section placed by bars starts on a downbeat that can be a pickup's length after its first line, or
  two beats off its phrase: its passage then starts in a word, its drop hits mid-phrase.
- **The voice's lines**: the song's synced lyrics (lrclib.net), each line found in the separated voice
  where it is really sung, with the quietest point after it: where a passage can be cut.
  - **One shift for the whole song**: lyrics are often timed a little early or late throughout. A
    constant shift (up to 3 s) is used when it puts more of the lines that open a block (the first
    after a gap of 4 s or more, 1.8 times the usual gap: an instrumental break) where the voice comes in
    after 0.8 s of quiet, or fits the lines clearly better without taking any of those off it. In legato
    singing, where each line runs into the next, a shift of about one line's length fits the voice as
    well as the true times (each line then sits on its neighbour's singing, and every passage of the
    remix would start in the middle of a line): only the entries after a pause tell them apart.
  - **Where a line starts**: where the voice rises near its time, 8 dB or more within 0.15 s (the
    tail of the line before, dying away around the threshold, crosses it too). Where the voice already
    sings there, either the lyrics time the line late (it starts where the voice rose out of a pause,
    up to 2 s before), or the line runs on from the one before (legato): it starts where the voice
    rises out of the breath between them, the lowest point of its 80 ms level, 3 dB or more under the
    singing before it (the last word's tail can hold it up) and 8 dB or more under the line after.
  - **Where it ends**: where its singing pauses for a second or more. What comes after such a pause is
    not the line's: a breath of the band left in the separated voice, or the next line coming in early.
    A line run on to it would stretch the passage that holds it whole over that stray sound (into a
    peak that has no voice) and throw its echo from the wrong word.
  - **The cut after it**: the lowest point of the 80 ms level between its end and the next line, 40 ms
    or more before the next line comes in (its first consonant whole); in legato singing, the breath
    within 0.35 s before the next line. Its depth under the singing is in `work/lines.json`
    (`quiet_db`): a cut 12 dB or less under the singing clips a word, and `render.py` warns.
  - **No short sound at a passage's edges**: between a cut and the singing there can be a breath, a
    click, the last syllable of the line before. Heard alone, before the first word or after the last,
    it is a fragment of voice, the fault a listener notices first. A passage is cut past it: a sound
    under 0.25 s with a gap of 0.12 s or more between it and the singing (over -44 dB against the
    singing, a 20 ms level: lower than a listener's -38 dB, because the remix's voice compressor brings
    quiet sounds up). At the start, any such sound before the first line's onset; at the end only a quiet
    one (its peak 20 dB or more under the singing): a short sung word ends its line and stays. `check.py`
    looks for them the same way in the voice as heard, and counts those over -38 dB: a word's fading end
    that flickers over -38 dB but never falls under -44 dB is the word's, not a sound of its own.

## The form

| role | the original's parts | the beat | the voice |
|---|---|---|---|
| intro | the band (low-passed under a cold open); drums and bass from its middle | the kick on each bar's one (a shaker joins), four on the floor and a 16th shaker from the middle, a back-beat and open hats in its last quarter | a cold open, if any |
| verse | band, drums (carried in where it has none), its own bass | a light kick, claps on the back-beat, a 16th shaker, hats in its second half | the verse |
| build | band, drums | kick, hats and 16th shaker stopping 4 beats before the end; a riser over its last 12 beats, a snare roll and a high-pass sweep on the music over its last 8 | the pre-chorus |
| drop | band, drums, bass | four on the floor, back-beat, 16th hats and shaker, open hats on the offbeats; a crash every 16 beats | the chorus |
| peak | band, drums, bass of the original's unused passage without voice (a solo, an interlude), else of a chorus; the band 2 dB up | the drop's beat, heavier, with a ride; a crash every 8 beats | none: the music is the peak |
| breakdown | the band only | none (the heartbeat in its second half, if used) | a verse or the bridge, with a longer reverb |
| final | band, drums, bass | the peak's weight; a ride from its middle | the last chorus |
| outro | band, drums, bass | the drop's beat thinning out | a last line, echoed |

In a triplet feel the table's sixteenths are triplets, and there are no open hats (The beat, below).

- **Carrying drums and bass** into a section that has none: from the section most alike (the same
  letter first; a loud one for loud roles), at the bar offset where its chords agree best; the bass
  only where they agree on 75 % of the bars or more (the bass plays the chord's root: a wrong root is a
  wrong chord).
- **The peak** is the climax the song never had: 8 bars without the voice and with the heaviest beat,
  placed after the second-to-last drop (in the second half), so the breakdown and the final come after
  it. Its band is the original's longest passage without voice that no other section plays (a solo, an
  interlude: a melody of the song the remix would otherwise leave out), else a chorus's first 8 bars
  (the band the drops play once more).
- **The breakdown** is low and peaceful, the band and the voice alone, at least 2 LU under the final,
  so that the final lands. In a song whose voice carries its loudness, dropping the beat hardly lowers
  it: where the breakdown is not 4 LU under the final (`levels.breakdown_under_final`), the whole mix
  rides down there by the difference and rises back through the build after it.
- **A cold open** sings a hook line over the low-passed intro before the beat comes in.
- **The heartbeat**: a soft kick a sixteenth (a third, in a triplet feel) before the kick ("da-DUM"): it opens the song, races
  through the build out of the breakdown and slows to a stop after the final. For a song where a
  pulse means something; not a default.

## The beat

- **The kick** is the original's own made heavy: its low band continued as a sine (its phase and
  pitch carried on with the Hilbert transform) and sunk to the key's root in the lowest octave
  (41-62 Hz; else the fifth), saturated (tanh) and given a 3 ms beater click. One kit with the
  original's drums, not a sample on top of them. With no kick in the song, one of its own, tuned the
  same way.
- **The kit**: a back-beat of snare and clap, closed and open hats, a shaker, a ride, toms on the tones
  of the chord under each hit (over the key's own chord: fifth, third, root, fifth below), crashes. Sixteenths and eighths are accented on the beat
  (sixteenths 0.62, 0.3, 0.42, 0.3; eighths 0.62, 0.42): with the offbeat strongest, a beat finder
  locks half a beat off and a map built on it is off.
  The open hats, on every "and", sit 21 dB under the original's drums: a beat finder sums the rise of
  every frequency band, and an open hat's broadband attack can match a kick heard in a few low bands;
  louder, the beat is only about 1.1x the "and" in its onset strength, a lock that moves with a small
  change (`check.py`'s margin).
- **In a triplet feel** (6/8, 12/8) the kit plays on the beat's own division, as the song does:
  straight sixteenths would run four against its three. The shaker and the hats play triplets
  (accented 0.62, 0.3, 0.42: the beat, then the third leading into the next), sixths where a fill
  doubles them; the tom fill is six thirds, the snare fill a beat of triplets, the roll speeds up in
  beats, thirds, sixths and twelfths, the drums' repeats out of a loud section are thirds and then
  sixths, the gap before a drop is a third of a beat.
  **No open hats**: in a straight feel they sit on the "and" between two beats, in triplets that is the
  beat's last third, and an open hat there, just before the next beat, pulls a beat finder a third of a
  beat early in every loud section (the triplet hats and the shaker carry the lift instead).
- **The original's drums** stay under the new kit, raised by role (+2 dB in the drops, the peak, the
  final, the intro and the outro; +1 dB in verses and builds), and the drum bus (the original's
  drums, kick, snare, toms) saturates together, so the two sound as one kit. At a beat and a half for
  each of the original's beats they are left out: their beat falls every beat and a half of the
  remix's, their back-beat between the remix's beats, and a beat finder follows it (two thirds of the
  remix's tempo found, every beat on the grid once they were out). The kit, its kick the original's
  own, carries the beat; the bass stays.
- **Whole bars**: the kit's patterns lie on the remix's own bars, so every section fills whole ones. At
  a beat and a half for each of the original's beats that is an even number of its bars: a section
  without voice is cut to that, a sung one plays its last bar once more (the band, under the next
  phrase's pickup, as in the original).
- **Sidechain**: the kick ducks the bass (half its level in the loud roles) and the band (8-20 %),
  releasing over about half a beat: the kick comes through without being louder.

## Balance and loudness

- **The reference** is the first sung drop: the balance and the loudness are set there and the rest
  follows the arrangement.
- **The voice is the anchor.** The kit and the bass are set against the voice as in the original
  (its loudest section where voice, drums and bass all play), heavier: the kit +3.5 dB, held between
  -3 and 0 dB against the voice, the bass +3 dB, held between -10 and -5 dB (K-weighted, as heard).
  The band keeps its own level against the voice. A dance mix leans on the beat, but the song's own
  proportions stay recognisable. Both balances are measured where the voice sings (the 400 ms blocks
  within 15 dB of its loud singing): a section with long stretches between its lines would otherwise
  read the band several dB louder against the voice than it is while the voice sings. Where no voice sings in the reference (`levels.reference` set on one
  without it), the voice's level there is the band's less the original's band against its voice. An
  instrumental (no voice in the original) has the band as its lead: the kit and the bass against the
  band as in the original, heavier by the same 3.5 and 3 dB, with no voice to hold them under.
- **Verses under the drops**: verses and builds sit 1-3 LU under the drops. Where a verse sits within
  1 LU of the drops and the final (a voice that carries the song's loudness keeps a verse as loud as a
  chorus, and the drop then does not lift), the whole mix rides down there by the difference, back up
  over half a beat into what follows (`levels.verse_under_drop`).
- **The voice**: a 90 Hz high-pass; a compressor (3:1 from 2 dB over its sung level, a limiter 9 dB
  over it) only when its loudest syllables jump out (13 dB or more over its sung level), its level on
  the reference kept; a hall reverb, more in the intro, breakdown and outro.
- **The master**: a slow 2:1 bus compressor from 1 dB over the reference's level; the reference set to
  -5 LUFS (K-weighted, ungated: loud and dense like a club mix); a soft clipper at 4x the sample rate
  (its knee from 1.5 dB under -0.9 dBFS), then a peak limiter at -1 dBFS. The loud parts end near
  -5 LUFS (the 90th percentile of 3-second windows), about as loud as mastered pop and dance music.
- **The file delivered** is in the original's own format: an MP3 (320 kbps) for an MP3, the 24-bit
  master as a WAV or FLAC for a WAV or FLAC, an Ogg Vorbis (quality 9) or Opus (about 256 kbps, 48 kHz)
  for an Ogg. A lossy one is encoded a little under the master (0.5 dB, more when needed) so that its
  decoded peak stays under -0.3 dBFS: decoding overshoots a mastered peak.

## Transitions

- **Into a drop**: the build's high-pass sweep on the music (20 Hz to about 380 Hz over its last 8
  beats), a riser, a snare roll speeding up, the kick out for the last beats, half a beat of silence
  (the voice and effects go on), then a crash, an impact and a reverse crash on the one.
- **Out of a loud section into a quiet one**: a downlifter, and the drums' last two beats repeated
  (eighths, then sixteenths; thirds, then sixths in a triplet feel).
- **A few of each added sound** (`common.SEAM_FX`): an impact, a reverse crash and a riser at two
  transitions in a remix, a downlifter and a beat repeat at one: those into the final and the first drop
  first, then into the peak and the breakdown. The same whoosh, boom or fall at every seam becomes a
  sound of its own that the listener hears between the parts again and again, and the remix sounds
  made of one trick. The other transitions are the song's own and the kit's: the gap, the crash, the
  build's snare roll and high-pass sweep, a tom fill, the original's own fills in its drums and band.
- **Into the peak from a drop**: a tom fill.
- **Echo throws**: the last word of the last line before the peak (where the voice leaves) and before
  the breakdown (where the beat leaves), of the remix's last sung line, and of the cold open's last
  line. Only a line that a passage holds whole: its last word must be there to echo. And only a last
  word that follows a breath, the voice 20 dB or more under the line just ahead of it: in a line sung
  legato into its last word there is no point to cut it out without a bit of the word before, and
  every repeat would start with that bit. `plan.py` leaves such an echo out and says so; `render.py`
  warns about one in the arrangement.
- **Reverse swells**: into the breakdown's first line and into the cold open.
- **In tune with the chords under them.** An added sound with a pitch rings on over the chords that
  follow it, and one out of tune with them is what makes a transition sound off. An impact's sub falls
  onto a note every chord under its tail has (1.6 s): the key's root, else its fifth, else a tone they
  share, else the first chord's root. (An impact that always falls to the same low note is out of key
  in most songs, and its saturation's overtones make that note clear.) A tom fill steps down the
  tones of the chord under each hit. An echo's repeat that lands on a chord its word clashes with (a
  semitone above one of its tones: the word sung over a chord it was not sung over) is turned down:
  from 15 % of the word's notes on such tones to 0.15 of its level at 43 %. The kick's tail stays on
  the key's root or fifth: short and low, it passes under every chord.
- **The cold open's chords**: its line is sung over the intro's band, so `plan.py` puts it on the bars
  of the intro's first half whose chords agree best with the ones the line was sung over (a later bar
  only when clearly better) and notes it when they agree 75 % or less: a hook line over other chords
  is the most audible clash of a remix, right at its start. Then take another line, or give the band
  under it the bars it was sung over.

## Naming and tags

A remix is named "<the original's main title> (Beat Saber Remix)": the title without the release's
additions (" - Radio Edit", "(feat. ...)", "[Live]") and, for a title in another language, without an
English subtitle. Its tags come from the original: artist, album artist, composer, lyricist; the album
is the remix's own title (a single); the year is the remix's; genre Electronic; its BPM and key; the
original's artist, album and year as "original" frames. Nothing private of the original's file is
copied (comments, store and purchase identifiers, private frames, ratings). The cover is the
original's with a "BEAT SABER REMIX" band and the tempo.
