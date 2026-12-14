# How the levels are built

What the generator does on its own (nothing to run or pass for any of it). Read this to
explain to the user why a level is built the way it is, or whether something they saw is by
design. The rules and numbers come from human-made maps (`difficulty-rules.md`,
`mapping-research.md`).

- **Prepares the audio** first, as official songs are: the silence at the start is cut down to
  2 s, a song whose music starts at once gets a short silent lead-in so the first block comes about
  2 s in (never a block in the face the moment the song starts), and the song ends 1.5 s after its
  music is last heard (30 dB under its body: a fade-out past hearing or a long ring is cut there and
  faded out; official songs end about 1 s after it, never more than 2.6 s). Once its levels are
  built, a song whose last block (bomb, wall to move for) would come 2 s or less before its end (one
  that stops on its last hit) gets silence after the music up to 3 s after it: the ranking criteria
  ask more than 2 s, the mapping wiki plans 3-4 s, official levels end about 3.2 s after their last
  block (until 1.9.0 such a song ended 1.4 s after it). Everything below, the
  lyrics and the game's audio use the prepared audio. A song that
  already has levels (`--into`) keeps its audio as it is (they are timed to it); when its music
  starts at once, its new levels put no block in its first 2 s or so (they leave out its opening
  beats), until `swap_audio.py --lead-in` gives it the same lead-in, moving every level by whole
  beats; the generated levels then get those beats from the level that would be made now, joined
  so the hands flow on, the rest of each kept as it is.

- Finds the tempo, every beat (follows tempo drift in live recordings, and a tempo change: where
  the beat model's beats keep another steady tempo for 16 beats or more (the beats it missed there put
  back), 8% or more off the song's, between 70 and 220 BPM and not twice or half it (the model counting
  another level of the same beat: a half-time feel), the beat is tracked at that tempo there when that
  lands at least 10% better on the song's hits; one in a 3:2 or 4:3 ratio to the song's tempo only where
  the song's own beat drifts across its beats (a dotted beat it holds is another level too); of 160
  library songs three change tempo so (a chorus a fifth slower, which had a quarter of its blocks on
  the beat until 1.9.0, a slower last minute, and a medley's waltz and its part at two thirds of its
  tempo), and the report's `beat_model` lists them; the level keeps one BPM in its file, its blocks
  sit on the music's beat all the same) and where the
  bars start (a riff a third slower than the beat can win the beat tracker, as a dotted line over
  a dance song's four-on-the-floor does: the tempo 3:2 from the one found is taken when its grid
  lands clearly better on the kick and as well on the whole mix; a tempo found over 180 BPM is kept,
  as a fast rock song and a dance song in double time sound alike, and the report's `tempo_note`
  says to build at half with `--bpm` when the song is felt there), then builds **each level on its own** from the audio (`placement.py`) with
  that difficulty's own targets, moves and random seed. Nothing is copied between levels.
  (`--derived` instead builds Expert+ and thins it; the blocks kept then move where a block the
  faster level could put close behind or across another would break a rule of the slower one,
  with the same passes as `fix_cubes.py`.) A song that has levels (`--into`) is built on the
  tracked beat too, the beat check.py judges timing by, and every block is judged on it whatever
  grid a level is built on. Its mapper's grid is used only where it lands on clearly more of the
  song's hits (a song whose tempo changes): of 39 human maps with their own audio, none does,
  11 trail the tracked beat clearly (a BPM typed a hair off, a whole beat adrift by the end, or a
  grid set for another edit), and the rest sit where the mapper's blocks sit, often 10-25 ms
  after the hits.

- **Where the beat sits** (with the beat model installed, `beat_model.on_beat`): the tracker follows
  the song's strongest onsets, and where those are its off-beats (hi-hats, an off-beat bass) its beat
  sits half a beat off the music's. It is pulled onto the beats the model hears: its beats when it
  counts the song's beat, its every other beat from its bars' first when it counts twice as fast, its
  bars' first beats and the beats a beat and a half after them when it counts a 6/8 song's dotted beat
  in two eighths (3:2 to the song's beat, in bars of three of its beats; one at 3:2 in bars of four
  hears another beat and is not used). A model whose beat wavers between two levels of the song's
  (no level holds) still says where the beat is with its downbeats: where most of them sit between
  the tracked beats (on the half beats or the thirds), the beat is tracked again with them and the
  song's beats filled in between them, and kept when clearly more of them land on it. Until 1.9.0
  neither was used: a 6/8 song tracked a third of a beat off had 60% of its Easy blocks on the
  weakest eighth of the groove (now 96% on the beat), and a song whose model wavered kept its
  generated blocks on the off-beats (Easy 24% on the beat, now 78%). The report's `beat_model` says
  which (`counts`, `by`, `note`). The model's beats are used where they run evenly: a stretch of them a
  share of a beat off the stretches on both sides, while those keep one beat across it at its tempo
  (the model followed another layer of the music there: a soundtrack's beats ran a sixteenth early for
  5-8 s twice), is left out and the song's beat carried across from both sides, where that beat lands on
  the music's hits over the three as well as the stretch's own carried over them does (a chorus where
  the model found the kick after verses on a quieter layer keeps its own); so is a gap of four beats or
  less, or a longer one where the model counts sixteenths unevenly (`beat_model.left_out`). Of a model
  counting twice as fast, each even stretch's every other beat is the half its downbeats sit on: counted
  from each downbeat over the song, its beat switched halves wherever it put in a beat of its own (the
  soundtrack's beat came out half a beat off for 20 s at a time, every block there with it).
- **A studio band's beat** (built in): a song whose sounds keep one place in the beat over the song
  (a sequencer's grid; a band recorded without a click drifts, and gets a tempo map) has its beats on
  that one grid, at the place most of the beats' sounds are (their densest place: a mean was pulled
  20 ms off the kicks by a stretch on another layer). The tracker follows the loudest layer near the
  beat: in a drop whose bass swells 60 ms after each kick its beats sat 65 ms late, in an outro it took
  the hits on the half beats for the beat, and in a quiet stretch it rushed or dragged a few beats and
  came back; there they go back on the grid (the report's `studio_grid`), and check.py judges the blocks
  on the same grid. A part keeps its tracked beats where they land on the music's hits much better than
  the grid's (beats and half beats alike): an intro recorded 45 ms off the rest's grid; and so does an
  intro or ending at a tempo of its own (played freely, slowing down: its beats gain or lose half a beat
  or more on the grid over it) where they land on the hits better than the grid's. The report names
  those parts ("as tracked in ...").

- **Rhythm**: hits are chosen bar by bar, strong places first (beat 1, then 3, then 2 and
  4, then half and quarter beats). Beat 1 is the song's moves file's bar line where it gives one
  (`song-moves.md`: read from the video and the music, the report's `bars_from`), else the beat
  where the bass drum and the song's changes (a new chord, a new part) fall most often. Easy keeps a steady pulse (mostly every two beats, like
  official Easy maps), harder levels add the music's own syncopation; loud sections get
  more hits, quiet ones fewer. A song in a triplet feel (a shuffle, a 6/8 or 12/8 song: its
  sounds between the beats fall on the thirds of the beat, at least 15% of them there and three
  times as many as on its halves and quarters) gets its blocks between the beats on those thirds,
  as human maps of such songs have them; the report's `feel` says which.

- **Moves**: with the song's own moves file (SKILL.md, section A; `song-moves.md`), every bar
  dances one of its **figures**: poses on the counts of the music, read count by count from the
  video, played as written (a block where the dancer's arm arrives, cut the way it travels). Each
  part of the song plays the figures its section lists, in turn (a one-bar figure twice in a row; a
  figure shorter than its bar, a two-beat move, danced again to the bar line, as dancers do a short move
  twice in the bar: until 1.9.0 the rest of the bar danced none of it; a long part with few figures
  mixes in the song's others); a section danced on its words (a
  signature move on the chorus's title words) dances its figures from the beat the first word is
  sung on (the word aligner's time, else the line's; a line's first word only within 0.5 s of where the
  line starts, as the lines start where the voice sings them and a first word further off is the aligner
  gone wrong: an unsure one a backing voice misled, or a sure one the line's start left as a slip, a word
  the aligner stretched back to the end of the line before (until 1.9.0 a dance on its words started 0.8 s
  early on one sure to 0.89); or where the line's next word, sure, follows it within 0.6 s: a first word sung over a beat,
  which the aligner is often unsure of, is where the line's dance starts; a later word of the line
  where the aligner put it when it is sure of a word after it, else the line's words spread over it only
  as far as the aligner's last word of it: a line before a long instrumental runs on to the next time
  tag, up to 10 s, unless the separated voice shows where it stops, "Lines that run on"), every time
  the lyrics sing them, the same way
  each time, on to the bar line after it ends (its counts are its own: none is given up to set the
  hands up for a hook, and on a hook word its two-hand pose stays: the dance is played the way up,
  or upside down, that brings the hooks and shouts sung on its counts down on a two-hand pose, a
  hook's powerful down double and the dance's pose at once; a held note's arc that would keep a hand
  off one of its two-hand poses lands on that pose, and is not made where that leaves it under
  0.5 s; a hit closer before a count than a hand can swing again, the level's quickest swing of one
  hand, leaves that count's hands alone: until 1.9.0 a title's held hook word took a hand off the
  dance's first count, and a set-up swing a sixteenth before it took both); the rhythm takes the counts a
  pose is on first, and every block still sits on a sound. A two-hand pose (both arms moving) is a two-hand
  hit, kept as two hands Easy 30%, Normal 60%, Hard 85%, on Expert and Expert+ always (else one
  hand plays it: the one that did not hit last, as the hands take turns in human maps; after a
  two-hand hit, the one set up for its cut), so a song danced
  with both arms has the two-hand hits its dance has: a human map that dances its song's video
  has half its Expert hits two-handed (58% on its easier level), other human maps 20-23%. A
  danced bar plays a pose on each of its counts, before anything but the song's most important
  hits, its two-hand poses taking the place of hits so the level keeps its number of swings.
  Between the counts come only the hits the singing needs (a hook, a line's sung ending, a word
  sung twice, an arced burst) and, on Expert two fifths as many as the bar has counts (a quarter
  left a song danced all through below the lighter human Expert maps' pace), on the music's
  strongest sounds there; Expert+ takes as many as its pace needs (up to two between two
  counts), so a song danced all through still plays faster than Expert (a human Expert+ of a
  danced song: 4.5 swings a second). A beat the dance leaves without a pose, or whose count has
  no sound under it (the music rests there), is played as in any bar, and a stretch left 2 s
  without a hit while the music plays on (danced or not) gets its strongest sound near the middle,
  where that sound is a strong one (a quiet stretch rests; looked for again once a part played
  again has taken its first rhythm and the hits next to a hook have given way to it, which can
  empty a stretch anew). Two hits
  in a row between the counts are one hand's swing there and back, so the next pose still comes
  as written; a single one turns that hand's next blocks over (the same spots, the other way) until
  a later swing between the counts (given to it first) or a pose it sits out sets it back. A hand
  whose next block is a dot is free to cut between the counts (a dot is cut from either swing:
  until 1.9.0 a hit before a pose of two dots was left out, emptying nearly 2 s of a chorus). The
  hands never cut a pose opposite ways where its arms move together (both cutting on the same
  swing: thrown up, dropped): a hand that comes into such a pose on the other swing (after such a
  hit, a rest or the figure before) sits it out, the hand set up plays it alone, and the rest
  brings the other back in step for the next pose. (Human maps cut opposite ways in the top row in
  under 1% of their two-hand hits; `fix_cubes.py` puts such poses right in songs generated before
  1.5.3, turning one hand's blocks over around them or having it sit the pose out.) No later step
  makes one either: the hard hits' windows and stacks (`multihits.py`) never reach the top row beside
  the other hand cutting the other way there, and where both hands set up in the top row between
  the counts would cut opposite ways, the hand that hit last sits it out. A stretch, one arm up while the other comes down, is played
  turned over as any other pose. Easy
  to Hard leave a single one out, unless that would leave 2 s with nothing to cut (before a pose
  of both hands cutting the same way, the hand set up for it then plays that pose alone). A pose
  of both hands cutting the same sideways way is stacked in the outer lane the swing goes to, that
  side's hand on top (49 human maps stack four in five of their same-way sideways pairs, 94% of
  those in that lane); when both hands come into it on the same swing, a sway (more such pairs
  after it) begins with the hand that is set up, playing alone, a single such pair becomes a
  diagonal pair, and on Normal both hands touch dots there, as a human Normal of a danced song
  dances its sway. The stack is for both hands swinging over together: a hand that plays such a
  pose alone, from the far side, cuts in its own inner lane, no higher than the middle row (left
  in the far lane, the other hand's blocks next to it would cross it or hide behind it). On an
  accent a count keeps its pose:
  only the song's biggest hits (the strongest drums, a hook, the ending's figure) make a one-hand
  pose two-handed or a weak pair stronger. Easier levels keep the figures' blocks to the spots and cuts they allow (of
  a pose's diagonals Easy keeps none, Normal 30%, Hard 85%, as custom maps that dance a song have
  9% and 26% of their cuts diagonal there; a pose always the same way, both hands alike; other
  blocks keep fewer, as official maps do), and no level puts one at eye height in the two middle
  lanes, where it hides what comes next (human maps keep 2-4% of their blocks there; arms in front
  of the body would put a seventh): a diagonal goes a lane outward, any other cut to the row human
  maps of the difficulty use for it there, nearly always the bottom one. A hand that
  would cut the same way twice in a row is turned over (the report's `move_notes` names the
  figure; it also says when a moves file's figures cut straight up or down more than a third of the
  time they are danced: human dance maps keep that to a tenth to a third, and how many joins of
  figures a part dances in turn have both hands come in on the swing the next one starts on). A
  play of a figure comes as written, or mirrored, when the hands arrive set up for it; else upside
  down (each hand at the same spots, coming from the other way: arms thrown up come down). Where a
  hit between the counts comes before the play's first count, the play is decided there, as written
  (or mirrored), and that hit swings a hand set up the other way once more, unless the count is too
  close for it to swing again: until 1.9.0 the play was turned to fit the hands as they were before
  that hit. On three dance songs this took the plays that come upside down from 28-45% to 14-32% on
  each level (Hard of one 15% -> 5%), with the levels as busy, as rated, and no more items in
  check.py or the audit (one sharp-turn note fewer). Without a moves file every bar plays a short move from the general moves of the song's
  kind of music (read from the audio: under 80 BPM felt, a ballad; a song whose louder moments fill
  the guitar band, 1-6 kHz, with a kick on not quite every beat, rock; a hip-hop backbeat or a
  dance song's kick on every beat by the drums; set by hand with `--music-type`), or an **idiom**, a 4-hit pattern that many human maps share (learned by
  `analyze_corpus.py`, stored in `corpus-stats.json`).
  `--style standard` uses idioms only. An older moves file of steps plays them hit by hit, its
  two-hand steps on the song's strong beats.

- **Two hands on the strong beats** (about 14% of hit moments on Easy up to 23% on Expert+: official
  maps 11-18%, popular custom maps 25-28%, mostly on sung syllables; a singer coming in strong on
  the beat, or just before it and landing on it, always gets one in place of a weaker beat, so a
  shouted hook is a powerful double hit; inside a sung line of the lyrics only a very strong
  entrance, below): on the very strongest both hands swing the same way; the
  rest use the other two-hand shapes human maps use, more of them on harder levels (same-way share:
  Easy 92%, Normal 85%, Hard 68%, Expert 57%, Expert+ 44%, as in official maps). A song move's own
  two-hand step is used on an accent when it fits. Two-hand hits sit on whole beats as in the
  official maps: at most 2% of a level's doubles off the beat on Easy, 5% Normal, 8% Hard, 12%
  Expert, 18% Expert+ (official: 1/4/9/12/17%); the weakest off-beat ones (a sung entrance or a hard
  hit on a groove's offbeat, then the ending figure's stabs) become single blocks. Hooks, the finale,
  the final hit and a word sung twice stay doubles wherever they are sung, and so does a sung line's
  end double from Hard on; a dance's two-hand poses stay as the dance has them.

- **Two hands where the singing lands** (built in, with timed lyrics). Measured on the sung lines
  of 26 songs with timed lyrics and human levels:
  - **The chorus gets the doubles**: each kind of part gets its own share of the level's two-hand
    hits, the strongest of its hits. Human maps (doubles among the hits, median per level): lines
    sung again (the chorus) Easy 0.26, Normal 0.32, Hard 0.27, Expert 0.25, Expert+ 0.28; lines
    sung once (verses) 0.06, 0.15, 0.17, 0.18, 0.20; no line (intro, solo, the dance break) 0.15,
    0.22, 0.15, 0.19, 0.25. So the chorus is marked, the verses stay lighter and an instrumental
    part keeps its accents.
  - **A line lands on a two-hand hit**: a sung line's last hit before a breath (no hit for 0.5 s
    after it) is a double about half the time in human maps (Normal 0.37-0.54, Hard 0.43-0.55,
    Expert 0.55-0.59, Expert+ 0.49-0.76; a line running straight on into more hits 0.14-0.32).
    Normal makes 70% of them doubles, Hard 50%, Expert and Expert+ every one a hand can play (both
    hands free); a chorus line first. For each, the weakest ordinary double inside a run of hits
    becomes a single block: inside a line the hands take turns, as in human maps.
  - **Not every line opens with one**: the voice is strongest where a line starts, but human maps
    double a line's first hit no more often than the rest of its part (chorus 0.14-0.39, verse
    0.04-0.23). So a line's first hit is a double at most as often as its part's share (a verse
    line half that, Easy less), and inside a line only a very strong entrance (a shout) is always
    one; the hook stays a powerful double wherever it is.
  - Following the melody up and down the rows: human maps show no such habit, so the levels do
    not either.

- **Sweeps** (built in, Hard and up): on an accent both hands may cut the same diagonal way side
  by side (on Expert and Expert+ also the same sideways way): one body move, as in a dance.
  Official Expert+ maps make about a sixth of their doubles sweeps, dance-like custom maps a
  quarter to two fifths. A sweep is one of the same-way doubles (both hands the same way): of
  those, human custom maps (49 songs) make a quarter sweeps on Hard, a third on Expert and two
  fifths on Expert+, the rest both down or both up. So Hard 30%, Expert 40% and Expert+ 45% of the
  same-way doubles that are not a hook, the finale or a word sung twice (more on a sung note,
  fewer elsewhere; a sweep the hands cannot reach stays both down or both up), in the spots those
  maps use (down-left: the left hand in the outer left lane, middle row, the right hand next to it
  in the bottom row; down-right, up-left, up-right and the sideways ones likewise), alternating
  sides within a few seconds and never where a hand would have to turn too fast.

- **Spots**: every block goes on a spot human mappers use for that hand and swing at that
  difficulty, the nearest one to what the move asks for: down cuts in the bottom row (as
  97-99% of them are in official maps up to Expert, 92% on Expert+), no top row on
  Easy/Normal, nothing at eye height in the two middle lanes below Expert, no far-lane
  reaches on Easy/Normal. A diagonal the level does not keep (all on Easy, most on Normal, half
  on Hard) is straightened to up or down, or 30% of the time to its sideways half (about 30% of
  all diagonals on Easy, 25% on Normal, 15% on Hard), as the official easy levels cut sideways
  a quarter of the time. A move is played a lane further out now and then (never on Easy, 15%
  of moves on Normal, 45% on Hard and Expert, 50% on Expert+) and Normal and Hard lean less on
  the most-used spots, so the hands travel about as far as in human maps.

- **Hit power** (built in): a hit's direction and place say how strong it feels. A down cut
  feels strongest, then an up cut, a sideways cut, a dot; two blocks cut down side by side in
  the middle on one row feel strongest of all, a sideways pair on mixed rows weak. So the song's
  strongest moments (the hook, the biggest drum hits, the final hit) get the strong shapes:
  before each powerful double the hands are set up so both come down on it (with no free sound for
  a hand's set-up swing before a hook's double, it joins a hit the other hand cuts alone, the two a
  tidy pair; on a hook's or a
  shout's, hands that rested the difficulty's reset time come down even when both came down last;
  only on Easy a hook word chanted again right after a double that came down, both hands, nothing
  cut between, under 2 s ("la-ra, la-ra, la-ra"), swings back up (a shout still comes down): down,
  up, down, as Easy levels
  flow, where no block between can set the hands up again (until 1.9.0 such a chant came down every
  time: the Easy level of a chanted hook broke its flow on a third of its swings, three times the
  human Easy maps' upper quartile); on any other strong hit that would break
  the flow, the same swing again, and on a drum loop it would at every big hit; powerful doubles
  closer than a hand resets in, 0.9 s, alternate down and up, the hook among them coming down), and the
  strongest single hits cut straight down or up, not sideways (the strongest 8% of hits on
  Easy, 10% Normal, 15% Hard, 20% Expert and Expert+). The passes that turn blocks over later to
  mend the flow (after a bar played again, and where a hand would swing the same way twice) never
  turn a hook's, a shout's or the final hit's down cut up: where a run of turns would reach one,
  the run's first swing goes instead (every block after it already swings the other way from the
  one before), or, where the hook starts the run, the hand's swing just before it; where neither
  may go (each starts an arc or a chain), a bar played again stays as it was (until 1.9.0 the run
  was turned and a shout came up for that hand), and so does the run the flow mend would turn (a
  flow break is left; until 1.9.1 it was turned all the same). The last flow
  pass (no turn under 90 degrees) never turns such a hit's cut either, sideways or into a dot: the
  hand's swing before it turns instead, or becomes a dot (until 1.9.0 a shout's down double could
  come out as a sideways cut and a dot).

- **The ending** (built in): the song's final hit (the hardest hit in its last seconds) is a
  powerful down double with a breath before it; when the music only rings out after it,
  nothing is mapped there. It is played on every level: a hit too soon before it for a hand to
  swing again gives way to it. The finale's hits are doubles, so on a slow level only those a
  hand can reach (counted back from the last) are played, and a hand that has rested can start
  on either swing. A hook or a shout right before the finale's first hit stays a powerful down
  double where both hands come down on it and can swing back on a sound in between, arriving set
  up for the finale; only where they cannot does one hand cut it alone, setting up. Where the
  finale's first hit comes down and there is no time for that swing back (the swing back on a
  sound in between is for Expert and Expert+ only), the finale's first hit gives way instead: the
  hook keeps its down double and the finale goes on from its second hit, going up (never the
  finale's only hit). Until 1.9.0 the hook gave way, and on Hard a shouted title word right before
  the ending had no block. A line the singer goes on with after the band's last hit (a word or a
  line sung or spoken alone, or over a held chord) is no ringing: the level goes on to its last
  syllable, a block on each syllable it picks and none on the other sounds after the hit, as human
  maps of such songs end. Its syllables are the voice's attacks inside the timed lyrics' lines, at
  least 40% of the voice's loud level, the first a quarter second or more after the hit (sooner is
  the hit's own word) and each within 2 s of the one before; a quiet sung outro (a fifth of that
  loudness or less, an echo) stays unmapped, and so does every song without lyrics (there a
  separated "voice" can be an instrument). Until 1.9.0 the levels ended on the hit and lost the
  singer's last 0.3 to 2.4 s, on some levels of a song and not others.

- **A fade-out ends the blocks where the ear stops hearing it** (built in): a song that fades out
  still has beats long after they can be heard. Past the point where its music, over a second, lies
  12 dB under the song's body (its 75th-percentile loudness), nothing is mapped: no block, no part
  played again there, no wall on its sounds (official maps' last blocks sit 5 dB under the body at
  the median, a quarter of them by 14 dB). A song that ends on a final hit ends there as before,
  unless that hit comes over a second after the song has faded out of hearing (its last loud beats
  inside the fade): then the fade ends it.

- **The most important hits come first** (built in): every hook, the finale and the ending's
  figure take their moment before anything else (a voice note starting just before a shout, a
  syllable of an arced burst); nothing crowds them.

- **No quick crossovers** (built in): right after one hand's block, the other hand's block is never in
  its lane or beyond (the arms would cross): closer than 0.6 s on Easy down to 0.15 s on Expert+ (two
  blocks just that far apart are fine, however the level file rounds their times; human maps: none on
  Easy/Normal, a few slower ones on harder levels). Both hands moving over together
  is no crossover (a sway: both left, then both right, each pair stacked on its own side). The
  check and preview mark any.

- **Arms are not held up for long** (built in): official maps keep the top row for up cuts and a
  few accents (1.7% of Hard blocks, 4.7% of Expert, 17% of Expert+); arms held up tire fast. A level
  keeps at most Hard 6%, Expert 10%, Expert+ 16% of its blocks in the top row and 2%, 4%, 6% in its
  outer corners, and no hand more than two top-row blocks in a row (three on Expert+). Blocks come
  down where the cap asks (a down cut to the bottom row, where official maps cut it, and a block in a
  middle lane, which one row down would put at eye height straight ahead, where human maps keep 2-4% of
  their blocks; others a row, a two-hand side stack together; a hand with another block of its own within
  0.3 s comes down one row only, unless that block is lower still), those that belong up least first:
  up cuts and both-arms-up
  poses danced on strong moments stay longest. A block only comes down to a spot that is free,
  hides nothing and leaves a two-hand hit clear of itself. A song's own dance (its moves file, from
  the video) holding a hand up keeps it up as long as the figure does (8 counts at most: an arm
  circling over the head), and its blocks up there come down last, only while the level keeps more than
  twice those shares up there (until 1.9.0 such an arm came down to the chest after two counts).

- **Crossed arms, now and then** (built in, Hard and up): official maps cross the arms on 1.5% of
  their Hard two-hand hits, 2.9% of Expert and 8.8% of Expert+, most often both hands cutting down
  side by side with red right of blue, then both up; mostly one at a time, with time to come into
  the cross and out of it. Generated levels cross a little under that share (Hard 1.2%, Expert
  2.5%, Expert+ 6%) on strong moments where a two-hand hit already cuts both down (or both up) side
  by side, each hand's own blocks at least 0.5 s (Hard), 0.4 s (Expert), 0.3 s (Expert+) away and
  no quick crossover, hidden block or blocked swing coming of it. A dance figure written with crossed
  wrists (`song-moves.md`: hands crossed in front of the body) keeps its cross and both hands
  wherever it is danced, two or more in a row too: a hit between two of its crossed counts, or just
  before the first or after the last (closer than the hands need to cross: 0.5 s on Hard, 0.4 s on
  Expert, 0.3 s on Expert+), is left out (a hook, a shout, a sung ending's or a held note's hit, a
  line's first word and the last hit
  stay; a hit that echoes the song's ending figure gives way), so the hands have room to cross on
  every count (until 1.9.0 a strong eighth there took the cross from the counts around it: a ride
  of eight crossed counts came out with three crossed). Its last count before a big hit (a hook,
  the ending, a part played again) stays crossed where its cut, made with the swing each hand comes
  in on, already sets the hands up for that hit (until 1.9.0 it gave way to an uncrossed pair that
  set them up). From Hard on, a hook sung on a pickup just before one of the crossed counts of a dance
  danced on its words (closer than the hands need to cross) moves onto that count: the crossed pose is
  the hook's powerful double, the pickup a plain hit left out (until 1.9.0 the hook's double on the
  pickup left the count no time to cross, and it came uncrossed). Such a dance takes no voice arc
  starting or landing on its crossed pose (the arc is left out, by design), and another figure's
  crossed count where an arc starts or lands is played uncrossed.
  Easy and Normal never cross. check.py accepts
  the shapes official maps play (`bsmap.arm_cross`) and warns of any other crossed pair; the
  preview marks the other crossed pairs in one row, and hands cutting into each other in any.

- **No sabers swinging into each other** (built in): a block side by side with the other hand's
  block and swinging toward it steps a lane outward when the spot is free, else turns away; this
  is checked again after the last pass that turns blocks. Both hands swinging inward at once (a
  handclap) never, except one high and one low, two rows apart: there the arms pass each other,
  an arm cross human dance maps use (4% of the Expert two-hand hits of 49 human custom maps,
  nearly all two rows apart).

- **No vision blocks** (built in): a block never comes right behind a block of the other colour on
  the same spot (it would hide its arrow until late), nor behind one of its own colour on the spots
  straight in front of the eyes (the middle row's two centre lanes: there the first block hides the
  second whichever way it is cut; a stack or a burst, cut in one swing, is fine); the check and the
  preview mark any. Human One Saber levels have none of the second kind in 7,690 blocks.

- **Echo words** (built in, with timed lyrics): a word or two the chorus sings twice in a row
  ("vok vok", "tesh tesh"), besides the hook, is found by its sound like the hook and gets a
  lighter double each time it comes.

- **No empty stretches while the music plays** (built in): each two beats where the music plays
  (each bar where a window takes only 2-3 hits, as on Easy) get at least their best hit, so a quieter
  verse never goes silent for two seconds. The steps
  after the rhythm keep to it too: a hit between a dance's counts, the rest before a powerful
  double and a bar played again never leave two seconds without blocks while the music plays on.
  What is left are the stretches in which the music sounds but nothing in it can carry a block (a
  held chord, a breath before the last hit). Human maps leave such stretches too: half of 116
  human levels (49 custom maps) have one or more on Easy and Normal, a third on Expert and
  Expert+. check.py notes a level only when it leaves more of them a minute than 9 in 10 human
  levels of its difficulty do (Easy 0.88, Normal 1.33, Hard 0.82, Expert 0.58, Expert+ 0.52).

- **Every block exactly on a sound, and in time** (built in): a block's moment is a hit in the mix or
  a syllable the voice attacks within 50 ms of a beat-grid place, and the block goes exactly on that
  sound, not on the grid (a band's hits drift from a strict grid by tens of milliseconds, which
  players feel as "beats feel off"), but on the grid's place when the sound is within 12 ms of it (the
  analysis times a sound to a frame, 11.6 ms: as near as it can tell, the sound is on the place, and an
  editor shows the block on its line); a grid place with nothing sounding near gets no block. The
  sounds are heard in the song's own audio (song.egg, encoded before the levels are built), the file
  check.py, the audit and the preview judge the blocks by: the encoding can drop a faint hit the
  source file has. A sound more than 30 ms off the beat grid (its quarters and thirds) gets a block
  only when it is clear (stronger than 85% of the sounds within 8 s) or a syllable the voice
  attacks: a faint sound off the beat is neither the beat nor anything heard clearly, and a block
  there feels out of time. A last pass checks every block as check.py does (`timing.py`): one that
  another rule left with no sound under it (more than 50 ms from every hit and syllable, and not
  inside a steady run of blocks) or off the beat on a faint sound moves onto the nearest sound in
  time within 0.2 s (one on the beat first, else a clear hit or a sung syllable), or goes; the block
  a hook word's arc lands on only snaps onto the beat. Then the safety passes run again.

- **The voice counts as a sound** (built in, with the voice separated and timed lyrics): a loud
  chorus buries the singer's syllables in the mix, so between the beats a syllable the separated
  voice attacks (its own onsets, within about 35 ms of the beat grid; not where a note's pitch
  settles, which comes 50-100 ms late and makes blocks feel out of sync) is a place for a block,
  inside the lyrics' lines only. Without
  it a chorus comes out sparser than its verses. The check counts these syllables as sounds
  too when the voice was separated for the song already (it never separates anything itself).

- **The parts' buried hits count as sounds** (built in, with the parts separated by Demucs): a
  hi-hat under a loud synth or a bass note under the chorus has no onset of its own in the mix, yet
  human mappers follow it: of 3,513 blocks in 161 human levels with no hit of the mix or the voice
  near, about half lie on a hit of the separated drums, bass or other instruments, and in Expert,
  between the beats, mappers put a block on 32% of the places where only a drum hit sounds (17% of
  the places the mix's onsets mark, 2% of the rest). A part's hit counts when it is strong and loud
  for its part (drums: onset strength 0.2 of the part's strongest and half its usual loudness; bass
  and other instruments: 0.45 and their usual loudness; `timing.part_onsets`), within 30 ms of a
  beat-grid place: the block goes exactly on it. These places rank as faint sounds, so the clear
  ones come first and the buried ones fill in where a level wants more hits; a buried hit is never
  a clear sound, so off the beat it gets no block. check.py, the audit and the preview count the
  same hits as sounds when the song's parts were separated already: on the beat, a block on one is
  on the music; off it, it is off the beat (no longer "no sound").

- **Lyrics with no times** (built in, `--lyrics` with a file of words and no time tags, as lrclib
  gives `plainLyrics` for songs it has no synced lyrics for; needs the voice separated and the word
  aligner): the lines are read as timed ones are (a section label or a note in square brackets is no
  line, translations go) and a line ending in a repeat mark ("x2", "(x3)") is sung that many times.
  The aligner then hears the whole separated voice, in pieces of 5 s with a second more on either
  side, and places every line in the order it is written, a token for any other sound taking up what
  the text leaves out (an intro, ad-libs, a chorus sung more often than written). A line it fits
  badly, one placed where the voice hardly sings, or one squeezed in faster than a syllable in 0.08 s
  is left out (a verse this recording does not have); each line ends where the next one starts (at
  most 10 s after its own start), or, where the voice then stays quiet for 2 s or more (and on the
  last line), 0.25 s after it stops. The lines it keeps are used as timed
  lyrics are (hook, shouts, sung entrances and endings, arcs) and saved with the song as its
  `.bsmapper/lyrics.lrc`; the report's `lyrics_timed` says how many were placed and why the others
  were left out. Without the voice or the aligner the song is built with no lyrics, and it says so.
  Measured on 12 songs with synced lyrics, timed again from their words alone: of 583 lines 492
  were kept, 93.5% of them where their time tags put them (some others where the tags are wrong),
  each line's first word a median 0.003-0.013 s from where the aligner puts it line by line. Pieces
  of 30 s failed (a loud chorus in the piece drowned a quiet verse: it landed in the intro). The
  rebuild's four songs with plain lyrics only kept 27-77 lines each (87-96%).

- **Lyric lines where they are sung** (built in, with the word aligner): time tags are often early
  or late, many by the same amount all through a song (of 125 library songs whose lyrics came with
  time tags, 33 had them 0.3-1.2 s off where the aligner was sure of the lines' first words; one
  second is two beats at 120 BPM). Every place a line's time is used (a hook word or a dance on its
  words the aligner was not sure of, a sung entrance, a shout, a sung ending) would be off with it. So
  once the words are aligned, a line whose first word the aligner placed surely (0.6) starts there,
  unless that is half a second or more further from its tag than the lines near it are (a slip);
  another line moves by the median of the lines within 30 s that have one (at least 3, agreeing to
  0.15 s), else by the song's (at least 4, as well agreed), else it stays. Such a line still keeps
  to its own words where the aligner placed two or more of them surely (not a chant's repeats, which
  it places loosely): it starts no later than the first of them and no earlier than 2 s before it,
  0.8 s more for each word between (a held first word), and between those at its first word where
  the aligner placed that fairly surely (0.3), else at the nearer of them. Its first word starts it
  outright where that is fairly sure (0.45) and at most 0.6 s a word before its first sure word, or less sure
  (0.15) right before its very next word, which is sure: a first word sung over a beat, which the
  aligner is often unsure of, or one taken for a slip because the lines near it moved the other way.
  On the library a chorus line whose question comes 1.4 s after its tag had been moved half a second
  earlier with the lines near it, lines whose first word was unsure stayed at tags up to 0.8 s after
  their sung words, and a line whose tag was 1.3 s before its first word, placed 0.04 s from where it
  is sung, had been put 2 s before its sure words. On 23 lines timed by hand in 7 songs, where they
  are sung was a mean 0.76 s from their tags and 0.44 s from the lines' starts before these rules,
  0.13 s after (70% within 0.15 s); over 145 songs the 1252 lines that moved start on the voice:
  their nearest voice onset from a median 0.056 s to 0.032 s. Moves under 0.05 s are left out, and
  so are moves over 3 s (lyrics timed to another version, which `align.py --find-shift` is for),
  except that a line whose own first word is further from its tag moves 3 s toward it (it had stayed
  in the silence before its singing), and all the way to that word where the lines near it agree
  (they have a median move) and the word still comes before the next line's tag: a line timed in the
  pause before it, sung 4 s after its tag, then starts on its voice (the line before it ends as the
  lyrics end it, with the pause, not where this line now starts). On the library this moved two
  lines, each from about a second before its singing to within 0.05 s of it, and no other. A line
  never moves before the one before it; its end moves with it. Where a line is followed by a pause
  (its end tag before the next line's) and two or more of its own words the aligner placed surely
  all come after that end, the first of them before the next line's tag, the build prints
  `lyrics timing:` and the report's `lyrics_timing` names it: the lyrics most likely have that line
  and the pause swapped (an empty time tag written before the line instead of after it). Look at
  the lyrics there and swap the two tags: the build only moves the line's start (by the rule above,
  where it applies) and keeps the file's pause. A line started in the middle of its singing (its
  first word 0.15-1.6 s before its start, wherever the rules above left it) starts at that word when
  the word, however unsure, lies where the voice comes in after a pause (the voice 15 dB under its
  sung level just before, then rising 12 dB or more: the first 10 ms 10 dB over the quiet) and the
  line before it is no longer sung there: a pickup word the aligner was unsure of, which had left the
  line starting on its second word. On the library this moved 79 lines in 50 songs, a median 0.25 s
  earlier; their nearest voice onset went from a median 0.040 s to 0.011 s, and the voice rises more at
  the new start in 96% of them (the report's way "where the voice comes in after a pause"). A line
  timed into a silence before its singing (its tag 1-15 s before its first word, however unsure,
  where the voice comes in after a pause, the voice singing under 5% of the time between: a line
  timed early into an intro or a solo, which no other way moves when the aligner is not sure of its
  first word) starts there too, the line before it ending where it did (the report's way "from a
  silence before them to where the voice comes in"; in ten trial songs two lines, each 6 s early,
  both moved to within 0.02 s of where they are heard). The
  report's `lyrics_on_voice` says how many lines moved, which way and how far; the build keeps the
  moves in the song's `.bsmapper/lyrics_on_voice.json` (the lyrics file stays as given, so the next
  build aligns the same words again), and check.py and the audit read the lines from it.
  `swap_audio.py` moves it with the lyrics.
- **Lines that run on** (built in, `align.voice_stops`): a timed line ends where the next one
  starts, as the lyrics give no end, so a line sung before an instrumental with no empty time tag
  after it lasts the instrumental (up to 10 s), and a hook word placed by the line's words, or the
  line's ending, comes seconds late. With the voice separated, such a line ends where the voice
  stops (and 0.25 s on), as plain lyrics' lines do: its last sung stretch (0.2 s, mostly sung),
  read back from the next line's tag so a breath inside the line never ends it, and never before
  the aligner's last word of the line, at least 2 s before the next line, with the voice quiet
  after it (its median 12 dB and its loud moments 6 dB under the line's sung level: a violin the
  separator left in the voice, or a held note sung softly, keeps the line as it is). The report's
  `lyrics_stops` says how many, and the ends are kept with the moves in `lyrics_on_voice.json`. In
  ten trial songs it ended 5 of 579 lines (two before an instrumental in each of two songs, one
  before a 2.2 s pause); in a song with a violin lead, the violin left in the voice kept its line.
- **The aligner's second look** (built in, `align.voice_words`): the aligner searches each line from
  a second before its time tag to a second past the next line's, as tags are often early or late.
  Where the tags are right, that window takes in a second of the next line's singing, and the
  aligner is less sure of the line's words; where they are a second early, the window happens to end
  just before the next line's words, so badly timed lyrics came out surer than well timed ones (the
  comparison of lrclib's results then chose a file a second early, with lines missing, over the
  right ones). So the lines moved where the first look found them sung are searched again, from
  0.5 s before each to just before the next line's first word (at least 0.5 s and 0.3 s a word),
  and each line keeps the look the aligner fits better (its mean score; never a line starting
  before the last word of the line before it starts; one that starts before that word ends cuts it
  short there, as the aligner stretches a line's last word over a held note or the pause after it:
  judged by those ends, 17 of one song's 78 lines had lost their words); the lines are then moved by
  those words. On 12 library songs the
  aligner was sure of more words in every one (61 -> 110, 105 -> 139, 113 -> 134) and placed more
  lines (23 -> 34, 47 -> 67); the second look alone, without the choice line by line, lost words
  where lines stay early (no agreeing neighbours to move them). `align.py --lyrics` compares
  candidates with both looks.

- **Saved lyrics in the recording's timing** (built in, `--into` with the song's saved lyrics and
  the voice separated): a song's saved lyrics are on its audio (the build moves them by the
  silence it adds before the music, or the start it cuts). Lyrics saved by other tools can be
  left in the recording's timing, a lead-in early, and every sung entrance, hook and arc with
  them. When moved by the audio's lead-in at least 80% of the lines start on a sung note, 12
  points more than where they are, the build uses them moved; the saved file is left as it is,
  and the report's `lyrics_moved` says so (tell the user: the song's `.bsmapper/lyrics.lrc` can
  be corrected).

- **Repeats keep their rhythm** (built in): a part played again takes as many hits as its first
  time and the same places, even a place whose sound is faint this time (on the beat: a faint
  sound off the beat, or a place where nothing sounds at all, still gets no block). Before a
  powerful double the hands may rest to arrive set up for it; when that rest would leave two
  seconds or more without blocks (Easy, a slow song), one hand cuts there anyway (a hand whose
  swing keeps it set up, or one that swings back on a heard sound in between), or, before a hook
  or the ending, touches a dot: a dot needs no swing back, so the hand still comes down on the
  big hit (the dot is taken on the way up, whatever the hand cut before; until 1.9.0 a dot after a
  rest could be counted as the hand's down swing, and a shout right after it came up). Expert and Expert+ play on into it where they can: one hand cuts the hit and swings
  back on a sound in between (human Expert and Expert+ maps play half their same-way doubles
  half a beat or less after the block before; Hard a quarter, as the generated Hard does).
  A dance danced again where the music now sounds on counts it rested on the first time (its
  words' first place in a quieter intro, the chorus with the drums on every count) keeps its own
  hits on the dance's counts, the first time's places added, and its bar is not given the first
  time's blocks: it dances every count (until 1.9.0 it took the first place's gaps, a crossed figure
  danced on 5 of its 8 counts).

- **No stretch busier than human maps** (built in): a double is two swings, so a run of doubles
  on every beat (an ending's figure, a chorus of stabs) can make the busiest 4 s busier than
  the busiest human maps of the difficulty (their 90th percentile; Easy 3.5 swings/s). There the
  lightest doubles become single blocks; the hook and the finale go last, the final hit never. The
  doubles that set the hands up for a run of powerful ones, and a bar played again, come after
  that: a last pass counts the finished level's busiest 4 s as check.py does, and where they are
  still too busy one hand leaves out two of its blocks in a row, each half of a double (its cuts
  still alternate, the other hand plays on), the lightest first and the hands in turn, the
  finale's and the ending's figure's last, the last hit, a hook and a word sung twice never.

- **Note speed** (built in): climbs a step a level from Easy to Hard, 10, 11 and 12 (the official
  maps keep 10 on all three and step up at Expert; a gentle climb reads as one ladder), then the
  median of human maps: 14 on Expert, 17 on Expert+. A level built busier (density catch-up, an
  even ladder, `--pace`) also gets faster notes, at most up to the next level's speed (it may
  match the level above, never pass it): Normal 12, Hard 14, Expert 17, Expert+ 20 (the 90th
  percentile of human maps); Easy stays at 10, like every official Easy map. Each level's
  reaction time starts as human maps of its difficulty have it, held as the mapping wiki wants:
  1200 ms at most (its table puts Easy and Normal at 750-1200 ms) and a jump distance (2 × note
  speed × reaction time) of 24-30 m on every level (its downmapping guide). At note speed 10 both
  hold only at 1200 ms and 24 m, so Easy to Hard get 1200 ms at most where the official maps use
  1.28-1.33 s; Expert+ about 0.6-0.7 s (`bsmap.reaction_in_range`).
- **Density catch-up** (built in): the rhythm is picked again, asking as much more, when its
  windows could not take their share of the hits (too few sounds in some, room kept around a
  hook, a part played again with fewer places), so the windows with room take them. Breaths
  before powerful doubles and a saber resting through an arced burst still thin a level out; a
  level left under 95% of the human maps' median density of its difficulty (below it a level
  plays like the difficulty under it, and check.py warns of it) is built up to three
  steps busier (each about 10% more hits), unless that would make it as busy as the next level
  up (or an Easy rate above Easy); each step busier follows a third fewer of a lead instrument's
  phrases (a hand following one rests meanwhile: the level's blocks come first). The report's
  `density_catch_up` says which.
- **Pace** (`--pace N`): N steps on top of the level the song would get without it (after its
  density catch-up). Where those steps land on the same hits (a level near what its rules allow
  on that song), up to two more are tried, and the first level busier (calmer) than without the
  pace is kept: more swings, or as many swings on more hits. Where none is, every sound the level
  may use is taken: it keeps the blocks it has without the pace, at the pace's note speed, and the
  report's `pace_no_room` lists it. (Near that limit a paced build can trade two-hand hits for
  single ones and end up with fewer swings; it is never kept.)

- **An even ladder** (built in): a song with few sounds between the beats can leave one level
  much nearer the level below than the one above (blocks between beats need a sound under them,
  so a sparse song thins some difficulties more). A middle level whose step up is under 0.65 of
  its step to the next is built busier (0.65, not half: a Hard a third nearer Normal than Expert
  still plays like Normal), a step at a time, toward the middle of its neighbours, never
  as busy as the next level; this runs twice, since a level made busier can leave the one below
  it low. The report's `ladder_evened` says which. When even the top level is short of blocks
  (Expert+ "feels like Expert" by density), the song has no more sounds for it; Expert+ still
  differs by speed (NJS). Tell the user rather than filling it with blocks on no sound.
  Then the finished levels (with their arcs, chains, stacks, bombs and walls, as the report rates
  them): two neighbours less than a step apart (`ladder.py`'s 0.35) play about the same, and
  check.py says so. From the easiest pair up, the harder one is built up to three steps busier
  (and faster) while it stays a step under the level above it and sparser than it (95% of its
  swings at most); where that does not part them (no more sounds for it, or a level already
  nearly as busy as the next), the easier one up to three steps calmer while it stays a step over
  the level below it and busier than it. `ladder_evened` gives the steps a level ended with;
  `ladder_uneven` lists a pair neither parts. Levels built `--into` a song are fitted between
  its own levels instead (a song with none of its own that stay gets a new song's ladder), and
  `ladder.py` evens a song's ladder after the fact.

- **The ending's figure, wherever it comes** (built in): the band often plays the figure the
  song ends on earlier too (the end of a chorus, the hits before a drop). The generator finds
  it by its sound and gives its strong hits the same powerful doubles as the finale; the strong
  hits of the bar after it, which the music plays lighter, get lighter doubles (split or
  diagonal shapes, not both coming down).

- **Repeats** (built in): human levels of pop and dance songs play 40-80% of their bars as a bar
  that came before (the same or mirrored; Easy most, Expert least): a level that never repeats
  plays as a stream of random patterns, however good each one is. The generator finds the bars
  that play an earlier bar again by their sound, harmony, groove and voice, with the bars around
  them (a part comes back as a whole). Such a part gets the rhythm it had and replays its blocks
  (Easy and Normal every time, Hard 95%, Expert 90%, Expert+ 85%): the same on Easy and Normal,
  mirrored (the other hand, the opposite side) from Hard on, or turned to other angles on Expert and
  Expert+,
  so it reads as the same part but plays fresh; the variant is the one the hands arrive set up
  for. A hand arriving on the other swing has its blocks before the part turned over (or, where
  those belong to another repeat, its first block in the part left out), so the part comes back
  exactly as it was; it may come in on the same swing again only after the rest it needs for that
  anywhere in the level (Easy 0.8 s, Normal 0.9 s, Hard 1.2 s, Expert 1.6 s, Expert+ 2 s; a hook
  or the final hit after 0.9 s, on Easy its 0.8 s). The blocks after the part turn to swing on from it until the hand
  rests. No turning there has one hand cut a two-hand pose the other way while the other hand's
  block stays (both arms coming down would become one up and one down): that hand's last block before
  the part goes instead of its blocks being turned, its first block that would turn after the part
  goes (it comes in on the swing it has; a hook's or the final hit's stays, and then it sits the
  pose out; where the pose's block is a hook's too, the hand's swing just before goes, so it
  arrives on the swing the pose needs and none of its blocks turns; where none of them may go, the
  part stays as it was, and the flow mend leaves the run as it is: until 1.9.1 both turned it), and
  a part that would turn one hand's poses stays as it was. The flow mend after the copies does the same. A bar whose
  copy, with the blocks it leaves out, would leave two seconds without blocks where the bar has
  them (the earlier bar rested where this one plays) stays as it was. A part with the song's
  figures dances its earlier figures again and replays their blocks the same way. A copy never
  takes a voice arc away: each variant is checked against the arcs that land, and a part whose
  copy (or the flow mend around it) would leave an arc with no block to start or land on, turn
  its first block so the arc starts and lands on the same swing, put a block in the way of an arc
  whose way is clear, or have it land later than the next syllable can come, stays as it was
  (until 1.9.0 a copy could turn a sung ending's first block, and its arc went; until 1.9.1 a
  block in its way and a late landing were not asked, and the arc went in the build).

- **A dot is a swing, and resets come as often as in human maps** (built in): a dot is cut with
  a swing too, the one the flow needs (the other way from the hand's cut before it), as the game
  is played and check.py counts the flow: the cut after a dot swings the other way from the dot,
  in the moves, the figures, the replayed parts and the flow mend alike. A hand that has rested
  (the times above) may come in on either swing, and human Easy and Normal maps do that now and
  then. A dot it comes in on after a rest of 2 s is a fresh swing, counted from nothing before it (until
  1.9.0 from the hand's cut before the rest, so the cut after the dot was turned over), and a dance
  figure's count it comes in on is cut as the figure writes it: an arm thrown up after a rest comes up
  (until 1.9.0 the swing due from the hand's last cut before the rest turned it down). Inside one play of
  a figure, a hand that waits between two of its cuts (up to 4.5 s, an arm cutting once a bar) dances on
  from its last one, as the figure goes. A level that comes in fresh so often that its flow breaks
  (check.py's count: the same swing
  again within 2 s) come to more than 90% of the human maps' upper quartile for its difficulty
  (per 100 swings: Easy 10.7, Normal 10.1, Hard 3.8, Expert 2.9, Expert+ 3.3) turns some of
  those resets back. Each time it turns the lone block that takes away the most breaks (a
  two-hand hit coming down together on a strong beat stays, as human Easy maps play it, and so
  do a hook's and the final hit's), with the blocks after it until the hand rests, never one
  hand's block of a two-hand pose without the other's.

- **Chains and arcs follow the voice and the melody** (built in): chains go where the voice or a
  melody runs on quickly from a hit, arcs where it holds a note started on the arc's first block.
  With the voice separated (SKILL.md, Setup: optional), they follow the singer exactly: an arc on
  each held note (the other saber keeps the beat), and an arced burst on each run of re-sung
  syllables: ONE saber cuts a block on each syllable as quickly as they are sung (Expert+ every
  sixteenth, Normal about every other one), the blocks linked by arcs (continuing the arc of a note
  held just before; a link only where the voice sings through 60% of it, as the audit asks of every
  arc, and never one left with no link beside it: until 1.9.1 every link was made, one over silence
  where a burst was copied onto a moment the voice does not sing), while the other saber rests. Runs sung right after a held note come first, and
  a run in a repeat of a part that has one gets one too (every chorus). Never over a powerful double
  (the hook and the finale come first): a note sung on into one at its very end (0.15 s or less
  before the note ends, a hook word on its last syllable) lands on it, followed as far as the level
  follows a note, where the hand comes into the double on its down swing; else the note gets no arc,
  and the audit lists it as by design (until 1.9.0 every such note had none). A line's sung ending and
  a held hook word go the same way: one whose arc would run over a hook's, a shout's, the finale's or
  the last hit's powerful double, land on one coming up, or land coming down so close before one that
  the hand cannot swing back up in time, is not followed (the hand keeps the double's down cut: until
  1.9.0 the arc took it), and the audit lists it as by design.

- **Held notes in a rough voice** (built in, with the voice separated): a raspy or shouted voice
  ("Go!", a rough "ka-lin-door") is only half pitched, and its wobble splits a held note into pieces.
  Held notes are found with the raspy stretches counted as sung (on the clear pitch next to them), a
  wobbling note and a short slide into it taken as one, and split where the voice attacks a new
  syllable (a line sung on one note, "over and over", is no held note; an attack that is also a hit
  in the mix is a drum bleeding into the voice, unless the voice dips 40% or more around it: a
  syllable rapped on the beat); the voice's notes, syllable starts and runs still come from its
  clearly sung parts. The rhythm takes the hit each held note starts on (up to 0.2 s before its
  pitch settles, since a word starts with its consonant), a held note with no hit to start from
  gives its place to the next one, and the other hand's blocks in an arc's way step a lane outward. A
  shouted hook held out gets an arc from its powerful double: both sabers cut it, one follows the
  shout. A hook word sung straight on into its held last syllable ("ka-lin-dooor") gets its arc from
  the hook's double too, and a shouted word's held note counts however short (a note held in a
  hook line needs as long a hold as any other and is followed first). An arc lands on a block
  as the held note ends: the hand following it cuts the hit there (or its next block comes within
  0.65 s of the note's end, and no later than the next syllable the voice attacks: never on over the
  next words); with no such block, no arc. It never lands sooner than 0.15 s before the note ends, as the audit
  takes it, and a bar played again that would bring the hand a block sooner is not played again (until
  1.9.0 one could, and the arc landed 0.22 s early). With the voice separated and timed lyrics, every arc
  follows the voice: the looser arcs on a sound ringing on in the mix are not made (they land
  between lines over silence). An arc ending in the air with no block reads as broken to players, and
  one running on over silence reads wrong; the check reports any arc with no block at its end. The
  level follows as many held notes as human maps have arcs (about 3.5 a minute on Easy up to 9.5 on
  Expert+), the hook words' and the sung endings' first, with no cap on those; a held note past that
  budget gets none, and a lead instrument's held notes are still followed after it (until 1.9.0 the
  voice's budget used up left the lead's out too). A held note, a sung ending or a hook word sung under
  the counts of a dance danced on its words gets no arc either: the dance keeps both hands on its
  two-hand poses (one of its two-hand counts inside the singing is enough: until 1.9.0 the audit listed
  those). The build writes what it left without an arc on purpose, what `voice_arcs.py` (below) found
  no arc for with each hand's reason, and the hooks it found, in
  the song's `.bsmapper/voice_record.json` (for each level it built; on the song's audio as it was
  then), and the audit reads it: those show as "by design", not as faults, and the audit looks for hook
  words where the build found them (until 1.9.0 it guessed from the lyrics, up to a second off, and
  took a dance's down double for a hook).

- **A line's sung ending gets ONE arc** (built in, with the voice and timed lyrics): a line ending
  in an exclamation ("sa varun, oh-ooh") is sung straight through at its end (0.6 s or more without a
  breath, never into the next line, nor more than a second past a pause the lyrics mark after it
  with an empty time tag: the "voice" heard in an instrumental part after the line is a lead
  instrument, not its ending). Its arc starts where the exclamation starts: the voice's first new
  attack after the held word, or where it steps to another note when that comes clearly sooner (the
  word before it is a plain hit; an arc from it starts a hit early). That holds when the note is
  sung again about a beat after it starts ("varun, oh-OOH"). When the voice holds on with no new
  attack within 1.15 beats (a slow "oh-ooooh" after a breath, as in a bridge), the arc starts with
  the held note itself; a start a beat or more into it reads as late. With no hit right there, a
  single block goes exactly on it. The arc lands on a hit near where the singing stops: first a plain
  one from 0.2 s before to 0.15 s after it (before the next line's first word), else as early as
  0.35 s before or as late as 0.4 s after; the start and landing hits are always taken. The
  block arcs start and land on keep to their hand's side. No burst over each syllable (users find
  those pointless here). Every repeat of the line is mapped the same way; it replaces the held notes
  and runs inside it. The audit checks each ending has its arc, from that start, to its end.

- **Every hook word and shout sung on gets its arc, every time** (built in, with the voice):
  a hook hit the voice sings on from ("Go!" shouted out, the held "ka-lin-dooor") gets an
  arc from its double to where the singing stops or the next clear syllable starts (0.5 to
  1.2 s), and the hit there is always taken so the arc lands on it. Each repeat of the hook
  gets the same, whether or not the voice tracker found a clean held note there. The word
  must start within 0.6 s of the hit: where the voice stays silent longer after it (the word
  sung later), no arc spans that silence. And the arc is sung, not waited for: the word from
  its start, with any syllables sung softer before it (the "ka-lin-" of "ka-lin-dooor"), makes at
  least 0.5 s and 60% of the arc, so a hit that waits over silence for a word sung briefly (a
  backing vocal's first syllable) gets none. A run the separator left in the voice stem that is
  pitched above the singer's range (a lead instrument's run right before the first word; the
  range is read from the sung lines: their top 1%, at least 9 semitones over their middle,
  plus one) and lies mostly outside the lines is no word either; a high note sung in a line
  still is. A short hook
  word (under 0.5 s sung) and one inside a run of powerful doubles (both hands busy) get none, and
  so does a hook word sung inside a line's sung ending or straight on into it ("ve-la mi-ra
  to-saaa"): the ending's one arc follows that singing, the hook keeps its powerful double
  (two arcs over one stretch of singing read as a stray). No two of these arcs ever overlap: a held
  note sung on into a word whose arc was taken first (a hook word's, a line's sung ending's) lands
  where that arc starts, the singing going on along it, when as much of the note is left before it
  as the level follows (until 1.9.0 it had none).

- **A held last word gets its arc too** (built in): any line whose last word is held out
  ("sena ko viiir", 1.4 s or more with at most 2.5 clear syllable breaks a second; a rapped
  ending has more) gets one arc from the word to where the singing stops. Hook words' arcs and
  these are not made on Easy (few arcs there; its hands stay free).

- **A held last word into a quiet stretch** (built in): a line's last word held 1.0 s or more
  (instead of 1.4) gets its arc when the band plays no hit for a second after it (the voice
  carrying the song into the next part). With no hit where the singing stops, the arc lands
  on a block made on the voice's own last attack there. A sung ending's first block is never
  given up to set up a big hit just after it (the big hit becomes a single for the other hand),
  and a block in the arc's way may move a row up as well as a lane or two out.

- **A hand following an arc is not resting** (built in): an arc can run 2 s or more, but the
  landing block still swings the other way (no reset because the hand made no cut meanwhile), and
  no block is added for that hand while the arc runs (not even to set it up for a big hit, nor
  where the arc lands on the big hit itself; until 1.9.0 that set-up block could sit inside the
  arc). An
  arced burst over syllables that runs into a line's sung ending is left out (the ending gets
  its one arc), and a burst given up releases only the hands it took.

- **Sung endings land on a block** (built in): when the singing stops right before the next line's
  first word (or a hook), the arc lands on that hit itself (a hit squeezed in just before it would
  be dropped for it, leaving the arc nowhere to land). Right before a hook (a shout, the finale) is
  closer than one of the level's hand gaps and a bit (at least 0.3 s): the hand that landed on a
  hit there, on the swing its flow brings, could not swing again in time to come down on the hook
  with the other (until 1.9.0 0.3 s on every level: on Normal a shout 0.35 s after the landing was
  cut up, by one hand). Along an arc the hand does not reset, so it lands on the other swing from
  the arc's first block: an arc that started on an up cut lands coming down, and where that landing
  is the hit right before a hook, a shout or the last hit (closer than the hand resets, 0.9 s at
  most), the arc lands on the hook itself, as late as 0.65 s after the singing stops, and the hit
  before it goes to the other hand (until 1.9.0 the hook came up for that hand). So does a sung
  ending's arc from the hook's double the ending gave way to, and a sung ending's planned first or
  last hit that no arc starts from is a plain hit, on the swing the hand comes in on (until 1.9.0 the
  first landed short of a shout right after the singing, the second kept the swing its flow
  brought: either way the shout came up, the other hand joining it). A sung ending's arc may run up to 5 s (other
  arcs 2.8 s); its first and last hits are always taken (also off the beat). It lands from 0.35 s
  before the singing stops to 0.65 s after it, as the audit takes it (a landing moved onto a hook just
  after the singing stays; until 1.9.0 the hand's block before the planned hit was taken, up to half a
  second early). A hook word's arc with
  no hit where the voice stops lands on a block made on the voice's last attack there; with no sound
  at all there (a quiet intro), it gets no arc, and the audit says so (by design: a block needs a
  sound under it). An exclamation's arc needs 0.6 s (a shorter one is a stray flick). An arced burst
  needs at least 3 blocks (4 on Normal; Easy has none), and a burst on a line the song sings three
  times or more but on fewer than half of its repeats is left out (a one-off reads as a stray).
  A sung ending's first hit is never left out: one between a dance figure's counts is played (by a
  hand whose next pose is a dot first, as a dot takes either swing; else the next pose comes turned
  over), and a dot there becomes an arrow cut the way the hand's flow brings it. Where the hook's
  doubles come in the ending, or so near its start that a hand cannot cut both, both hands cut them
  and the arc starts on the last of them (the ending then reaches back to the first: no hook word's
  own arc inside it). Where neither hand can cut the ending's first hit because both cut a double
  just before it, less than a hand's gap ago (a beat's powerful double), the arc starts on that
  double. The audit takes an ending's arc from either. An arc may land on a dot, coming in the
  other way from its first block: on a dot an arc follows the flow (the wiki's ranking rules); the
  flow pass keeps an arc's first block an arrow by turning the hand's cut before it instead, never
  a hook's or the final hit's; where that cannot be done, the first block becomes a dot instead.

- **No bomb where a hand reaches up** (built in): a bomb in the middle or top row is never
  placed a lane or less from a block coming in that row within 1.2 s (the hand rises to where the
  bomb just was; a generated bomb there has no purpose). Low bombs beside low blocks stay allowed:
  human maps have them in about half their bombs. The check reports any; `fix_cubes.py` takes
  them out of songs made before this rule.

- **No bomb where a saber swings** (built in): the straight line between a hand's blocks is not
  where its saber goes. Before a down cut the blade is raised above the block, after an up cut it
  is up there, between two cuts it waits where the last one left it, and over a long gap it
  hangs low and forward. `sabers.py` moves both sabers exactly as the preview draws them (each
  cut's strength from the music, its wind-up, follow-through and the turn to the next one, arcs,
  the body leaning out of a wall's way) and measures every bomb against both blades as it flies
  past: a generated bomb keeps 0.4 m from the blades' own paths (0.45 m when placed; its spikes
  reach 0.3 m), checked again once the walls are there. The check and the preview report any
  nearer; `fix_cubes.py` moves such a bomb to the nearest free cell at the same moment (or takes
  it out) in songs made before this rule.

- **A shout lands on the voice** (built in): a line that is one shouted word ("Go!") is
  found on the beat (or where the word aligner puts it), but singers often shout a little behind
  the drum, or an eighth ahead of it, and the aligner can put a raspy shout half a second early or
  late. When the voice starts it 0.06 s or more before or after that hit, the shout's down double
  (and the arc from it) goes on the voice's attack instead (or on its consonant, heard up to 0.1 s
  before the pitched note), also when the shout is the song's hook: the hook word the aligner
  placed goes where the voice starts it too, and `--hook-offset` moves it from there. A hit 0.1 s
  before the voice reads as early, an eighth after it as late. With no attack heard there it goes
  on the nearest hit within 0.05 s of where the voice starts, and with none where the voice starts
  it: a "w", a "y" or a vowel starts a word too softly for the onset picker, so where the voice
  starts a shouted word counts as a sound of the voice everywhere (`timing.py`: check.py, the
  audit, fix_timing.py, fix_arcs.py and the preview hear it too). Moved by `--hook-offset`, where
  no sound may be, it stays on its hit (a block needs a sound under it). A shout right after the line's own hook word ("...vela suni? | Suni!") is the
  one that comes down: the hook word's double before it gives way to an ordinary hit that sets the
  hands up (two powerful doubles that close would alternate down and up). Another word shouted
  right after the hook word (a hook line ending "...tolu dena", then "Hoka!") is a shout of its own,
  placed the same way (until 1.8.0 it was taken for the hook, already placed, and got nothing).
  Where no hit is near where the voice starts a shout, its double goes on the voice's own attack
  there, a hit made on it; with no attack heard (or one out of reach), where the voice starts it
  (until 1.9.0 no shout was placed: a soft "Yoma!" sung between two drum hits got nothing).
  A singer who goes straight on from the line before into the shout, with no breath, starts it
  as a new note only when it comes in at least 1.5 times as strong as the note before it:
  that jump is the shout (a note sung on at the same strength is still the line before).
  A hook word or a shout comes down with both arms, as `audit.py` looks for it (every cut down or
  down at a slant): in a danced bar the dance's own pose gives way there when an arm swings in
  sideways (a forehand too, but no hit coming down), and both hands that rested the difficulty's
  reset time come down on it even when both came down last. 1.7.1 cut 52 of the 14 study songs'
  shouts (70 levels) up or sideways, 1.8.0 cuts 8: one shout on all five levels where no voice attack
  is heard in reach, one in a danced pose, and one in two levels that comes among hooks less than a
  hand's reset apart right after a part played again (those doubles alternate from that part's last
  swing, and every one of them is a hook's or a shout's: none may give way).

- **An arc never links two blocks that swing the same way** (built in): an arc from a down block
  to a down block makes the saber come back up along it with nothing to cut. The flow may let a
  hand rest and come down again before a big hit, but not along an arc: the arc's first block
  turns (down to up), with the blocks that hand played since it last rested; where they lead
  back to a double, the single block just before the arc's first one is left out instead; where
  the first block is tied (half of a double, the end of the arc before it), the last block turns
  (or, with a long run after it, the single block right after it goes). Each way is tried in turn,
  and none is taken that would put a block in the arc's own way (a first block turned the other way
  swings the curve onto the other hand's blocks beside it): until 1.9.0 the first way the hand's
  blocks allowed was taken, and the arc then went as crowded. The check reports any
  left ("arcs whose two blocks swing the same way"); `fix_cubes.py` fixes older songs the same way.

- **Held-note arcs only inside sung lines** (built in, with timed lyrics): in an intro or an
  outro the separated voice is backing sounds or instruments; an arc there runs over silence.

- **No stray held-note arcs in a chorus line** (built in): a short held note in a line that
  sings the hook ("sena vo meli") needs as long a hold as any other held note, and a note held
  just before a line's sung ending ("varun" in "sa varun, oh-ooh") gets none: one arc per ending. A
  held-note arc on one chorus and not on its repeat reads as a stray arc.

- **No wall on a block's swing side** (built in): a wall right beside a block on the side its
  swing comes from (a "->" block with a wall on its left) is cut short around that block; the
  check reports any. `fix_walls.py --only-generated` does the same to songs made before this rule.

- **The other hand keeps clear of an arc** (built in): while one saber follows the voice on an
  arc, the other plays at least a lane beyond it on its own side, and its chains keep their slices
  off the arc's curve where it runs as they are cut (an arc runs over no chain of the other hand's
  either; until 1.9.1 nothing judged a chain against an arc). An arc still left with a block
  in its way when the level is finished (on its curve where the arc runs as the block comes, or
  crowding where it lands; until 1.9.1 anywhere on its curve while it ran) is taken out;
  its blocks stay. An arced burst's link left alone once the links beside it go is taken out with
  them (on its own it reads as a hook word's arc landing short).

- **Every held note, hook word and sung ending the level follows gets its arc** (built in, with
  the voice separated and timed lyrics; `voice_arcs.py`): where the arcs above leave one of these
  without an arc (as `audit.py` lists them: the level was too busy around it), one saber follows
  the voice and the other keeps the beat. The arc starts on that hand's block where the audit looks
  for it: within 0.12 s of a held note's start, or 0.15 s before to 0.26 s after a sung ending's
  start and early enough to cover three quarters of it (until 1.9.1 from 0.1 s before). A held note with no block there takes the
  hand's block up to 0.6 s before it, when the voice sings on from that block into the note (the
  audit counts such an arc too). That hand's blocks while the voice is followed make way (six at
  most, never an arc's end or a chain's first block), and a landing block goes on a sound near where
  the singing stops (on the beat where one is, before the next syllable is sung on). Its cut turns
  at least 135 degrees from the arc's first block and at least 90 from the hand's next block when
  that comes within 0.75 s, and swings the other way from both (from the next block when that
  comes before the hand has rested, the difficulty's reset time above): 135 degrees from a side
  cut can be the same swing (for the right hand, left and then down-right are both forehands),
  and an arc whose two blocks swing the same way is refused. So the flow goes on; a next block that
  leaves no such cut makes way too. A spot that would bring a new mark in the preview, an arc
  over another arc of the same hand, an arc whose two blocks swing the same way, or one that
  leaves a block out of time is not used, and an arc is kept only if the audit's items drop with
  it: one that does not is taken back and the next spot, cut or hand is tried.
  Where the hand's block there is a dot, it is turned into the cut the hand's flow brings it to
  (the other swing from its last cut; down after a rest) and the arc starts on it; never one of a
  pair of dots the hand cuts at once, nor a block of a stack turned alone (until 1.9.1 the other
  block kept the old cut). Where the hand
  has no block there at all (the rhythm left the moment out, or a later pass took the block away
  to keep the flow or replay a bar: in 1.7.1 that was most of the sung endings left with no arc),
  one is added where the voice attacks the stretch (else on a clear sound there), in the hand's
  home lanes on the bottom row and on its own side of the other hand's block, cut the way its
  flow brings it, and no sooner after the hand's block before it than the level's own quickest
  tenth of that hand's swings. Both are undone with an arc that is not kept. What it finds no arc
  for is written in the song's build record with each hand's reason, and the audit lists it by design
  with that reason (until 1.9.0 as a fault, though every hand, first block and landing had been tried).
  `fix_arcs.py --follow-voice` gives levels made earlier the same arcs: on 76 songs made before
  these rules (380 levels) it found arcs for a third of the items their audit listed (535 to
  359), taking out under two of that hand's blocks for each. Each item it leaves is printed with
  each hand's reason: its nearest block and how far it is from where the singing starts, no
  sound to land on, no landing cut that turns far enough and swings the other way, how many
  landings a preview mark or the audit refused. It reports the first blocks it added
  (`first_cubes_added`) and the dots it turned (`dots_turned`) with the blocks it took out.

- **Arced bursts only on a syllable sung again** (built in): a voice running on one note is
  a burst only where it holds a syllable out ("o-o-o", "oh-ooh", a last word sung on:
  "ve zo-o-o-orm"), not a line rapped or sung on one note ("sela vo ri, mena ka
  tu..."). Where the aligner hears two different words in it, or a word of several syllables,
  it is a line; where it heard none, the lyric line decides: a run must come where the line
  has an exclamation, a word sung twice, or its last word (placed by syllables).

- **Chains on bursts in the music** (built in): a chain is a sound that starts with a hit and
  runs on in a flutter: a drum roll (five or more even hits a thirty-second note apart), a hard
  bass hit, or a quick run of the other instruments (a guitar or violin flourish, from the
  separated parts), each starting on a block whose hand is free right after, its slices off the
  curve of the other hand's arc where it runs then (a shorter chain where that clears it). Cut in one swing as
  official chains are: the slices reach one or two cells on along the cut and arrive with the
  head (1/24 beat after it). Per minute: Normal 0.5, Hard 1.5, Expert 2.5, Expert+ 3.5, times the
  song's kind (rock and hip-hop 1, four-on-the-floor 0.8, pop 0.7, ballad 0.3); a drum roll is
  always worth one; none on Easy.

- **The song's groove**: the generator learns how hard each sixteenth of the bar is hit in the
  bars around each moment. Offbeats a syncopated song keeps hitting hard (a reggaeton or Middle
  Eastern beat, a funk riff) count like beats there: they get blocks and can carry double hits.

- **Game elements by the song's character** (`--no-elements` to turn off; the report's
  `elements`): official maps use arcs in the songs with singing or a held lead instrument (none in
  EDM instrumentals), chains and walls mostly in rock, hip-hop and dance songs, bombs mostly in
  electronic songs, hardly any of these in a ballad. The generator measures how much of the song
  is sung and how much a lead instrument holds its notes (from the separated parts), and scales
  each element by that and the kind of music.
  - **A lead instrument followed like the voice** (`lead.py`, with Demucs): in many songs a violin
    (a sax, a flute, a synth or guitar lead) is a second voice, as bold as the singer, taking over
    where the singing stops. No separator has a violin model, but Demucs puts a lead instrument in
    its "other" part and much of a solo violin in its voice part: where nobody sings (outside the
    timed lyrics' lines; with no lyrics, where the separated voice is silent or on another note) and
    one clear tone plays, their pitch is the lead's line, its notes found by the voice's own rules,
    as long as the part playing it carries 15% or more of the song's sound there (a quiet pad or a
    strummed guitar is no lead). In an instrumental (`--instrumental`) nobody sings, and the
    separated "voice" (a violin a separator takes for one) is part of the line too. Its held notes and
    its phrases (notes played on without a break: a bow stroke) get arcs as the voice's held notes
    do: one saber follows it from the block where it starts to the one where it ends (by the lead's
    next note), the other keeps the beat; Easy 4 up to Expert+ 12 a minute the lead plays, the
    longest first, after the voice's. Flow arcs follow it block to block too (Easy 3 up to Expert+ 12
    more a minute it plays), and as under the voice's held notes, the other hand's blocks in such an
    arc's way step a lane outward when that clears it (never a chain's first block, a stack's block,
    or onto a spot in another arc's way or on a chain: until 1.9.1 a chain's first block stepped
    away, and the chain was left behind); official violin maps run 18-35 arcs a minute
    along its phrases. The report's `lead` says how long the lead plays where nobody sings.
  - **Arcs**: on held notes of the voice (above), and flow arcs: from a block to that hand's next
    block, cut the other way, 0.75-2.25 beats apart (0.4-2.4 s), where the voice sings on through
    the gap (inside a sung line) or a lead instrument holds its note (outside the lines). A song
    sung all through gets about Easy 5, Normal 8, Hard 10, Expert 12, Expert+ 13 arcs a minute in
    all. On Hard the other hand may cut one block under an arc, on Expert three, on Expert+ four
    (the one-hand "violin" arc); up to four arcs follow one another on one hand (a bow going back
    and forth).
  - **Walls**: accents, as in official maps: short side-lane walls (Easy 1-2 beats down to Expert+
    a quarter to half a beat) starting on the song's hardest hits (top 10%), alternating sides, on
    both sides at the very hardest, while the blocks go on in the middle. Only in lanes with no block,
    bomb or arc path while the wall passes and for a second after. How much: around the human maps'
    wall time per minute, times rock 1.3, four-on-the-floor 1.2, hip-hop 1, pop 0.8, ballad 0.3.
  - **Lean and crouch with the blocks** (`music_walls.move_walls`): official maps make the player move a
    few times a minute (median 1.3 on Easy, 2.9 Normal, 4.1 Hard, 4.4 Expert, 5.9 Expert+): lean
    walls two lanes wide, full height or at head height, short (a quarter to half a beat), often
    alternating sides two to four beats apart, on Hard and up half of them with the blocks played on
    the free side, mostly in the bottom row (lean and hit); crouch walls over the whole width from the
    top row, with bottom-row blocks under them. Generated levels place them where the blocks already
    allow it: where every block plays on one side for a moment, a lean wall over the other two lanes
    (a zig-zag where the sides alternate); where every block plays in the bottom row (Hard and up),
    now and then a crouch wall over them (at most a fifth of these walls on Hard, three in ten on
    Expert and Expert+); on Easy and Normal, leans in the gaps between phrases only (the mapping
    wiki: no lean or crouch walls with blocks there). Never on a block, bomb, arc or chain, never on
    the side a cut swings in from, never hiding a block that comes after (a full-height wall's lanes
    stay clear for a second after it, a head-height wall's top row), never near another wall; up to
    Easy 1, Normal 2, Hard 3, Expert 3.5, Expert+ 4.5 a minute, times the song's wall factor (rock 1.2
    at most, ballad 0.3), the beatless stretches' dodges included.
    **Timed for the body** (the mapping wiki and the fitness guide it links): a wall comes a little
    after the sound it belongs to, as the body follows the hands: a lean wall 1/4 beat after it (1/3
    from 150 BPM, 1/2 above 250), a crouch wall 1/2 beat after (2/3 from 150 BPM). A lean prefers a
    sound cut with a forehand (a down swing) and never comes with a cut toward its wall (that sways
    the head into it); leans 1 s apart at least (0.6 s on Expert+). A crouch comes on a down cut in
    the bottom row (the hands come down into it), lasts 0.4 s at most and is 3 s from any other crouch
    wall; the beatless stretches' lean and crouch walls lag the same way.
  - **Lean and crouch with the dance** (`music_walls.body_walls`): where the song's moves file says
    the dancers lean to one side or go down on a count (`song-moves.md`, a pose's `|<`, `|>`, `|v`),
    the level makes the player do the same, before any lean the blocks alone allow: a lean to the
    left a full-height wall over the two right lanes, to the right one over the two left lanes (a
    head-height one, from the top row up, where blocks come in those lanes' lower rows soon after: a
    sway's other side a beat later stays in sight), a
    move down a crouch wall over the whole width (from Hard on), on the counts the level dances (a
    mirrored play leans the other way), timed for the body as above. The same rules as the leans
    with the blocks (nothing in the wall's way, no cut toward it, on Easy and Normal only between
    phrases, crouches 3 s apart and a fifth to three tenths of the walls), up to official maps'
    median of walls to move for (1.3 a minute on Easy, 2.9 Normal, 4.1 Hard, 4.4 Expert, 5.9
    Expert+, times the song's wall factor, every wall to move for counted); an accent wall in the
    way gives way to it. The report's `body_walls` says how many got their wall and why the others
    did not; the leans the blocks allow then fill up to the rate above.
  - **No beat, walls instead of blocks** (`music_walls.py`): a stretch of 4 s or more with no beat to
    play (a sound-effect or spoken intro, a quiet break: weak and uneven beats or hardly any sound,
    no drums, no singing and no line of the lyrics) gets no blocks but the song's most important hits
    (a quiet motif on the beats is a beat to play: a bar's beats are the clearest four in a row that
    share two or more with it, so a motif across the bar line counts wherever the bars start; until
    1.9.0 a bar's own four alone, and a piano intro on beats 3, 4 and 1 went blockless once the beat
    model's downbeats set the bars), as human maps leave such intros to their walls, and the rest of
    the level keeps its pace. Walls follow its sounds instead, in one of three looks that take turns
    from stretch to stretch: *pulse*, a thin wall on each clear sound, as tall as it is loud, on the
    outer lanes in turn, like the bars of a spectrum display (Easy at most one every 0.9 s, Expert+
    every 0.3 s), and from Normal a wall in a middle lane to lean away from on the strongest sounds
    (every 4 s at most, Expert+ every 2 s), on Expert every third and on Expert+ every second of them
    one to crouch under; *sway*, the bars outside the lanes and a lean wall two lanes wide on the
    strongest sounds, the sides in turn; *gate*, the bars on both outer lanes at once, with a crouch
    now and then on Expert and Expert+. Nothing in the song's first 2.5 s, and 1.5 s clear before and
    after every block.
  - **The beat beside the track** (`music_walls.py`, format v3 and v4; v2 walls are full height
    or crouch walls only, so a v2 level leaves them out): in the song's loudest four bars with
    blocks, a thin wall outside the grid on both sides on each beat, as tall as the beat is strong.
    Outside the four lanes they are never in the way; once a song, so they stay something to notice
    (official maps have 8-10 walls a minute outside the lanes; eight bars of them were three times that).
  - **A long stretch still empty** (`idle_walls.py`'s walls, built in): 8 s or more left with no
    blocks while the music sounds (a held chord, a riser: no beat for blocks and no clear sounds for
    the walls above) gets walls on its bars as that tool gives human maps (SKILL.md, section I):
    Easy a side wall every other bar up to Expert+ side, centre and crouch walls (the centre and
    crouch walls timed for the body, crouches short and apart, as under **Timed for the body**). A stretch the walls
    above already fill a quarter of is left alone; 1 s (2 beats at least) stays clear before the
    block that ends it.
  - **Bombs**: on free beats (half beats too from Hard), bottom row first, away from the blocks,
    the arcs and the blades' paths (below). Per minute Normal 0.3, Hard 1, Expert 2, Expert+ 2.5,
    times four-on-the-floor 1.5, hip-hop 0.8, pop 0.6, rock 0.5, ballad 0.2 (a song with no singing
    1.3 times that).
  - **Lights** (`lightshow.py`, by the BSMG wiki's lighting guides: `mapping-wiki.md`, "Lights"):
    made for the song's environment, with the lights the game gives it (`environment-lights.json`:
    its light events and, in the newer environments, its light groups, each with what it does: a
    side, the track, the scene, rings, lasers that turn; and each environment's `care`). Every
    light follows one part of the music all song, never the cuts: the centre or track lights the
    kick and the bass (a hit with more below 150 Hz than above), the rings and the other shapes
    the drums, the back lasers the snare (the strongest drum hits on the beat), the left lasers the
    voice (in the section's dominant colour) and the right lasers the instruments' melody (the
    other colour, the accent); where nobody sings the left lasers take the melody, and a side with
    no notes in a bar shows the hi-hats, or the drums in turn. With the song separated, the parts
    are its voice, drums, bass and other instruments (and a lead instrument's line); without, the
    bands and held tones of the mixed song. A hit comes on where its sound starts and fades out in
    its part's time (a kick in 3/4 of a beat, a snare 0.6, other drums 0.4; off the beat a sixteenth sooner),
    never exactly halfway to its light's next strike; a sung or played note comes on, holds while
    it sounds and fades half a beat after it ends, a note sung on from the one before glides; no
    light is struck again within a quarter beat. The laser speed follows the notes the lasers
    show: 1 for notes of two beats or more, 2 for a beat, 4 for half a beat, 6 for shorter ones
    (a step slower for the highest fifth of the notes), 0 for staccato ones and closed hi-hats; a
    speed is written only where it changes (each speed event turns the lasers to new places). The
    song is split into sections by loudness (calm, building, loud, peak; its bars counted from the
    music's bar line, as the blocks count them): each section has a
    dominant colour, the next one the other, and a long loud one swaps it every eight bars; a calm
    section lights only its strongest sounds, a building or loud one nearly every one, a peak its
    key sounds, brighter, with its strongest kick flashing white once a bar and the boost colours
    on. A loud section clearly louder than the one before (or the music coming in half as loud
    again) is a drop, the biggest first, 64 beats apart at least: the lasers wind up faster every
    beat for eight beats, every light goes dark for the beat before it (only dim while a bomb is in
    view: never dark when bombs come), and the drop strikes the lights from the back to the front a
    sixteenth of a beat apart (centre, back lasers, side lasers, rings), white where the
    environment has white, the rings spinning and zooming. The final hit (the last cut) flashes
    every light, which then fade out; nothing lights up again, and at last everything goes out,
    the turning lights back where they started. In the newer environments light groups run in
    waves across their elements on the loud hits (a wave lasts its events), the scene keeps the
    section's colour, every group starts dark at the song's start, the voice goes to the element
    made for it (the Weeknd's centre ring, the Monstercat head, the Hip Hop boombox...), and up to
    six groups turn, swaying from side to side with the bars (further the louder, faster into a
    drop) and always swinging back. The `care` keeps dark and still what the wiki's guide to the
    group lighting system warns of: elements aimed at the player or over the track (the Weave side
    squares' spotlights, the Pyro projectors, as basic lights too), elements that stay invisible
    until scaled up (the Cube's cubes, many Prism and Coldplay elements), fixed colours (fire) and
    elements that fill the view; Queen's and Rock Mixtape's own homes for the snare, the drums, the
    mood and the bass are used. Only light events are written (no rotation or other events that
    would move the track). A v2 level keeps to lights on, flashing and fading out (the format has
    no white, no change from one colour to another and no light groups; a drop's dark beat is an
    off), and a new v2 song is put in an older environment (`song-look.md`, "Lights"). A v4 song
    shows one lightshow, made from its hardest level and dim where any level has bombs, in all its
    levels; levels added to a song that has a lightshow with lights use that one as it is (its dark
    moments were made without their bombs: look at those in the preview). The bombs are
    placed against these lights (how hard a cut is swung follows their strikes, as the preview's
    sabers do; the bombs only turn a dark beat dim, which no saber reads). The report's `lights`
    says what was used, what the lights follow and how many drops (and how many went dark).

## Multi-note hits and sliders (`multihits.py`)

The mapping wiki's bigger hits for bigger sounds: a single < a two-block slider < a **stack** (two
adjacent blocks of one hand at once, along its swing) < a three-block slider < a **window** (two along
the swing with an empty cell between, which keeps the view open) < a **tower** (three, one per row).
On the song's hardest hits a hand's single block grows into one of them, where the hand has the room
(nothing of the other hand in the way, its swing clear) and the sound is strong enough: towers only
on the strongest hits of Expert+ and never two close together, windows from Expert, stacks from
Normal; none on Easy; Normal and Hard keep to stacks and two-block sliders (the downmapping page).
Every block of one hit points the same way along the swing (never side by side across it, never an
arrow next to a dot), the hands are kept even (one hand at most two hits ahead of the other) and the
same kind of sound gets the same kind of hit. Generated chains in v2 (which has none) become dot
sliders: the head arrow, then dots along the swing a hair later. Timing is judged on each swing's first
block. The report's `multi_hits` and `sliders` count them per level; check.py tests them.

## NJS events (format 4.1, `njs_events.py`)

The newest format can change the blocks' speed mid-level. The wiki allows it only with a purpose,
within 25% of the base NJS, eased smoothly where blocks are in view, rises spread out (a quick rise
makes far blocks stop or move back), and ScoreSaber ranks only levels with one NJS. So the generator
uses it for one thing: in at most two calm passages of a Hard, Expert or Expert+ level (8 s or more,
quieter and sparser than the song around them), the blocks float in about 12% slower, the drop eased
over two beats (at least a second) before the first block of the passage is in view, the rise over four
beats after it. Official levels that use NJS events lower it mostly mid-song for a few seconds to
twenty, by a median 8%, where blocks are sparser. The report's `njs_events` says so and each level's
`njs_dips` counts the dips; the preview plays the changed speed and check.py tests the rules. A One
Saber level's blocks are then kept in view at the speed its dips set too (a block hidden behind the one
before it in a dip moves, as at the base NJS).

## One Saber levels (`--one-saber`)

Built only when the user asks for them (`--one-saber`); without it a song gets Standard levels only.
Every block for one saber, the right hand's (blue), built from the audio as the two-hand levels
are (the same rhythm: the music's strong beats, the voice, the parts that come back; in a triplet
feel on the thirds of the beat), and placed as human One Saber levels place them (`one_saber.py`
has every number):

- **One saber cuts every block**: its pace is a share of the two-hand level's swings (Easy 85%,
  Normal 72%, Hard 68%, Expert 75%, Expert+ 70%), its shortest gap a little shorter than one hand's
  on the two-hand level (the player watches only the one saber).
- **It swings back and forth**: every cut the other way from the one before (down, up, down...),
  through rests too; only after 2.5 s or more does it start again with a downswing.
- **It flows**: from cut to cut it swings straight back or turns 135 degrees, rolling on
  round the way it last turned or back (a cut within 0.3 s turns at least 135 degrees, a slower
  one may turn 90), in the mix human levels use at that pace; human One Saber levels turn 135
  degrees about as often as straight back, which is what makes them flow.
- **Each block on the side its cut points to** (a left cut at the left, a down cut low in the
  middle, a diagonal in its corner), near where the last swing left the saber, rarely in the
  grid's middle (it hides what comes behind it).
- **It travels with the song**: its dance where it has one (the song's figures: on a pose's count
  it heads for one arm's side, then the other's, and cuts that arm's way more often than any other),
  else its melody (the voice going up takes the saber to the right, going down to the left), else a
  sweep across the grid, two bars each way. One saber cannot dance both arms: it ends within a lane
  of the arm's block nine times in ten and cuts its way or 45 degrees off it four times in five, so
  it stays low and near the middle and seldom jumps across the grid on a fast hit, as human One
  Saber levels do (the arms' own spots and cuts would keep it in the corners).
- **Every kind of cut**: down and up, sideways (about a fifth) and diagonal, whatever cuts the dance
  has; harder levels cut more diagonally (Easy 20% up to Expert+ 46%); Easy and Normal have a dot
  now and then on a slow hit; a strong hit is a big downswing (or upswing).
- **Repeats**: a part that comes back plays the blocks it had (human One Saber levels repeat about
  40% of their bars), turned over when the saber arrives on the other swing, or on Expert and
  Expert+ with the saber resetting (cutting the same way twice) after a rest of 0.75 s or more
  (human One Saber levels reset after as little as half a second; the preview marks a reset that
  quick as a flow break, so a generated level waits longer).
- A sung note held out: the saber follows it on an arc to its next block (the hits under it go), where
  that block lands the arc by the two-hand levels' rules; the arc's first and landing blocks stay
  through the repeats and the timing (until 1.9.1 the hits under the note went whatever came of the
  arc, and the level could keep a gap with neither blocks nor an arc).
- **Every block in sight** (`view.py`, the preview's own camera and grid): one saber keeps to a few
  lanes and the eye looks down them, so a middle-row block hides a bottom-row block coming 0.3-0.5 s
  after it in its lane, and a block on a spot hides the next one there for a while even past the
  vision window. A block hidden behind a nearer one for half its time on screen or more moves where
  it shows, else the block in front of it does: another lane of its row or a spot of another row
  (Easy and Normal keep to the two bottom rows), the move that adds least to the hand's travel from
  its block before to its block after first, then the shortest, its own row before another (its cut kept; no other block on that spot within the vision window, no swing blocked, no new
  vision block, no block near it hidden more than before). Human One Saber levels have 2 such blocks in
  7,690 (leaving out quick chops on one bottom-row spot, which mappers use: 7 more).
- **A cut back on a spot** (the timing pass moved a block onto the spot of the one just before it,
  too soon to see past it) moves a lane, towards the next block: a row lower or higher it would
  still be behind the first one on screen. A chop straight back on its spot stays, except on the
  spots in front of the eyes.
- **Density and the ladder**: a level the song's sounds leave sparse is built up to three steps busier,
  up to a share of the lighter human maps' density (the floor); `--pace` comes on top of those
  steps, so a calmer pace makes a level calmer than the floor. The levels are rated as One Saber
  levels (without the crossover share, `difficulty-rules.md`) and evened out: one closer than 0.35
  to the level below it, or to one of the song's own One Saber levels above it, is built up to two
  steps busier or calmer (the report's `ladder_evened`).
- Arcs, chains, walls and bombs come as on the two-hand levels; the report's `one_saber` lists
  each level (`moves` says what it travels with, `rated` each level's rating).

## How the hook is found (with timed lyrics)

(The hook here is the song's catchiest sung line; the mapping wiki's glossary uses the word for a
one-hand pattern, an up then a down cut one lane apart.)

Lyrics in any script work; when they never sing the title's words (a title in Latin letters, lyrics
in another script), the hook is the word that opens the most lines (a chorus that starts every line
with it). The lyrics say where the singing is: outside the sung lines a melody note (an intro's
flute, a synth lead) gets no double hit. Each line's first sung note is a vocal entrance. The hook
(the lines with the title's words) is found by its sound: timed lyrics are often half a second or
more off, so the generator takes the sung note near those lines that they all sound alike on, and
every beat or groove hit that sounds like it is the hook again, also in chants the lyrics leave out
(an outro). Where every hit sounds like it (a loop that repeats unchanged, or a song built with no
voice separated, where the drums drown the voice), the sound cannot tell the hook: each line that
sings it gets one, the hit near its time that sounds most sung (until 1.9.0 every strong hit within
a second of the line: one sung word came out as two to four powerful doubles in a row). Every one
becomes a powerful same-way double hit. The hook words are the title's words
without little ones ("the", "you") and without a title word the song sings in more than twice as
many lines as the others (an everyday word there, in nearly every line). A title phrase of three
such words or more is one hook carried by its last sung word (each of them a powerful double would
fill a whole line with them). A hook found by its sound needs the voice singing on it (a hit in a
breath or at a line's time tag before the first word is not the hook). A hit that sounds like the
hook but sits inside a line of two words or more that does not sing it (another word held on the
hook's note, a word rhyming with it) is not the hook (until 1.9.0 a line of two words was left out
of this: a rhyme at the end of one got a hook's arc). A line sung again (every chorus) gets its hook wherever any repeat of it has one: the repeats
are lined up by the separated voice around the hook, and a hook missing in one is added there (one
already found nearby is never moved: the hooks found are a little off from chorus to chorus). A line
that opens with the hook word gets its first word as the hook too (a powerful double, an arc where
it is held), also where the hook's sound was not found there (sung over other backing). Its hit goes
where the voice comes in after its breath near the line's time (a strong beat just before can be the
last syllable of the line before). Where the aligner places the hook words, a hook found by its
sound in that line further than 0.4 s from them goes (a syllable before it on the same note), and a
hook word it is sure of gets its hook. A hook word sung on two notes or more can be found by its sound on a
later one of them in every chorus alike: where the aligner is sure of the word in two lines or more and puts it
0.12 s or more before (or after) every hook found by its sound there, all alike within 0.06 s, every hook found
by its sound moves by that much, onto the hit there the voice starts a note on, so the word is hit where it
starts in every chorus (until 1.9.0 the lines the aligner was sure of had it there and the others half a beat
later). A line that sings the hook and still has none (a line of just
the title, sung over other backing: too short for the aligner, unlike any other chorus by its sound)
gets it on the strong hit near where the line's syllables put the word (never on the words after it)
that the voice sings on from; no such hit, no hook. A hook found by its sound outside the sung lines
needs the voice singing there (else an instrument sounded like it). A title of several hook words
sung one after the other is the title, not a word sung twice: no pair of arced doubles. A hook's arc
follows the voice over gaps of up to 0.1 s between syllables (two title words sung as one phrase). A
hook moved by `--hook-offset` stays the hook of its line, and a word the chorus line template places
between the beats keeps its spot even where the sound there is too faint for an ordinary block (the
first "zim zim" of a chorus gets its pair like the rest). A hook word in the middle of a line
("sena vo meli kalindor, kalindor") is looked for as far into the line as its syllables are, not
at the line's start, and a line that sings it twice (often to different notes) has each place found
by its own sound. A line that is one shouted word ("Go!") is a powerful double where the voice
starts it: the line's first strong attack (raspy ones too) from 0.4 s before its time tag to 0.9 s
after (tags are often half a second early), on the nearest hit. Every hook comes down: where only
one of a hook and a stab of the ending's figure (or the finale's first hit, on a stronger beat) fits,
on any level, the hook is taken, also in the breath kept free before the finale (the last line's
shouted title word an eighth before the ending starts; until 1.9.0 it was left out on every level);
in a run of stabs on every beat, the run starts (or is broken) so the hooks come down; and a hand
that cut just before and cannot swing again in time leaves that last ordinary block out. An ordinary line's big first hit
is not worth two empty seconds: there the hands play on and it may come up.

## In short

Steady bar-based rhythm (on the thirds of the beat in a triplet feel), the song's own dance from
its video as figures on the counts (else general moves and idioms), parts that come back played
as before, two-hand hits on strong beats (both the same way on the strongest, more often on easy
levels; the chorus marked, sung lines landing on them), strict forehand/backhand flow,
comfortable turns (a hand turns at least 90° between cuts less than a second apart, two-hand
hits included, except a hand that has rested 0.8 s on Easy or 0.9 s on Normal (joining a strong
two-hand hit, say), and rarely on a very busy Expert+ where no direction that turns far enough is
free; at least 135° between cuts under 0.3 s apart wherever a direction that far is free, as
human maps do: `placement.smooth_turns` checks the finished level), no handclaps or crossed
hands, never a block on the side another block's swing enters from, spots that human maps use,
nothing hidden behind walls.
