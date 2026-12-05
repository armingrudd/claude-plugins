# How the levels are built

What the generator does on its own (nothing to run or pass for any of it). Read this to
explain to the user why a level is built the way it is, or whether something they saw is by
design. The rules and numbers come from human-made maps (`difficulty-rules.md`,
`mapping-research.md`).

- **Prepares the audio** first, as official songs are: the silence at the start is cut down to
  2 s, a song whose music starts at once gets a short silent lead-in so the first cube comes about
  2 s in (never a cube in the face the moment the song starts), and the silence at the end is cut
  to 1.5 s. Everything below, the lyrics and the game's audio use the prepared audio. A song that
  already has levels (`--into`) keeps its audio as it is (they are timed to it); when its music
  starts at once, its new levels put no cube in its first 2 s or so (they leave out its opening
  beats), until `swap_audio.py --lead-in` gives it the same lead-in, moving every level by whole
  beats; the generated levels then get those beats from the level that would be made now, joined
  so the hands flow on, the rest of each kept as it is.

- Finds the tempo, every beat (follows tempo drift in live recordings) and where the
  bars start, then builds **each level on its own** from the audio (`placement.py`) with
  that difficulty's own targets, moves and random seed. Nothing is copied between levels.
  (`--derived` instead builds Expert+ and thins it.)

- **Rhythm**: hits are chosen bar by bar, strong places first (beat 1, then 3, then 2 and
  4, then half and quarter beats). Easy keeps a steady pulse (mostly every two beats, like
  official Easy maps), harder levels add the music's own syncopation; loud sections get
  more hits, quiet ones fewer.

- **Moves**: every bar plays a short move: one of the song's own (its moves file: SKILL.md, section
  A), or an
  **idiom**, a 4-hit pattern that many human maps share (learned by `analyze_corpus.py`,
  stored in `corpus-stats.json`). `--style standard` uses idioms only. Bars that sound
  like an earlier bar may replay its moves (at most half of the bars on Easy, down to 30% on
  Expert+).

- **Two hands on the strong beats** (about 14% of hit moments on Easy up to 23% on Expert+: official
  maps 11-18%, popular custom maps 25-28%, mostly on sung syllables; a singer coming in strong on
  the beat, or just before it and landing on it, always gets one in place of a weaker beat, so a
  shouted hook is a powerful double hit): on the very strongest both hands swing the same way; the
  rest use the other two-hand shapes human maps use, more of them on harder levels (same-way share:
  Easy 92%, Normal 85%, Hard 68%, Expert 57%, Expert+ 44%, as in official maps). A song move's own
  two-hand step is used on an accent when it fits. Two-hand hits sit on whole beats as in the
  official maps: at most 2% of a level's doubles off the beat on Easy, 5% Normal, 8% Hard, 12%
  Expert, 18% Expert+ (official: 1/4/9/12/17%); the weakest off-beat ones (a sung entrance or a hard
  hit on a groove's offbeat, then the ending figure's stabs) become single cubes. Hooks, the finale
  and a word sung twice stay doubles wherever they are sung.

- **Sweeps** (built in, Hard and up): on an accent both hands may cut the same diagonal way side
  by side (on Expert and Expert+ also the same sideways way): one body move, as in a dance.
  Official Expert+ maps make about a sixth of their doubles sweeps, dance-like custom maps a
  quarter to two fifths. Hard 30%, Expert and Expert+ 40% of the accents that are not a hook or
  the finale (more on a sung note, fewer elsewhere), in the spots those maps use (down-left: the
  left hand in the outer left lane, middle row, the right hand next to it in the bottom row;
  down-right, up-left, up-right and the sideways ones likewise), alternating sides within a few
  seconds and never where a hand would have to turn too fast.

- **Spots**: every cube goes on a spot human mappers use for that hand and swing at that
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
  feels strongest, then an up cut, a sideways cut, a dot; two cubes cut down side by side in
  the middle on one row feel strongest of all, a sideways pair on mixed rows weak. So the song's
  strongest moments (the hook, the biggest drum hits, the final hit) get the strong shapes:
  before each powerful double the hands are set up so both come down on it, and the
  strongest single hits cut straight down or up, not sideways (the strongest 8% of hits on
  Easy, 10% Normal, 15% Hard, 20% Expert and Expert+).

- **The ending** (built in): the song's final hit (the hardest hit in its last seconds) is a
  powerful down double with a breath before it; when the music only rings out after it,
  nothing is mapped there. It is played on every level: a hit too soon before it for a hand to
  swing again gives way to it. The finale's hits are doubles, so on a slow level only those a
  hand can reach (counted back from the last) are played, and a hand that has rested can start
  on either swing.

- **The most important hits come first** (built in): every hook, the finale and the ending's
  figure take their moment before anything else (a voice note starting just before a shout, a
  syllable of an arced burst); nothing crowds them.

- **No quick crossovers** (built in): right after one hand's cube, the other hand's cube is never in
  its lane or beyond (the arms would cross): within 0.6 s on Easy down to 0.15 s on Expert+ (human
  maps: none on Easy/Normal, a few slower ones on harder levels). The check and preview mark any.

- **No sabers swinging into each other** (built in): a cube side by side with the other hand's
  cube and swinging toward it steps a lane outward when the spot is free, else turns away; this
  is checked again after the last pass that turns cubes.

- **No vision blocks** (built in): a cube never comes right behind a cube of the other colour on
  the same spot (it would hide its arrow until late); the check and the preview mark any.

- **Echo words** (built in, with timed lyrics): a word or two the chorus sings twice in a row
  ("run run", "move move"), besides the hook, is found by its sound like the hook and gets a
  lighter double each time it comes.

- **No empty stretches while the music plays** (built in): each two beats where the music plays
  get at least their best hit, so a quieter verse never goes silent for two seconds.

- **Every cube exactly on a sound, and in time** (built in): a cube's moment is a hit in the mix or
  a syllable the voice attacks within 50 ms of a beat-grid place, and the cube goes exactly on that
  sound, not on the grid (a band's hits drift from a strict grid by tens of milliseconds, which
  players feel as "beats feel off"); a grid place with nothing sounding near gets no cube. The
  sounds are heard in the song's own audio (song.egg, encoded before the levels are built), the file
  check.py, the audit and the preview judge the cubes by: the encoding can drop a faint hit the
  source file has. A sound more than 30 ms off the beat grid (its quarters and thirds) gets a cube
  only when it is clear (stronger than 85% of the sounds within 8 s) or a syllable the voice
  attacks: a faint sound off the beat is neither the beat nor anything heard clearly, and a cube
  there feels out of time. A last pass checks every cube as check.py does (`timing.py`): one that
  another rule left with no sound under it (more than 50 ms from every hit and syllable, and not
  inside a steady run of cubes) or off the beat on a faint sound moves onto the nearest sound in
  time within 0.2 s (one on the beat first, else a clear hit or a sung syllable), or goes; the cube
  a hook word's arc lands on only snaps onto the beat. Then the safety passes run again.

- **The voice counts as a sound** (built in, with the voice separated and timed lyrics): a loud
  chorus buries the singer's syllables in the mix, so between the beats a syllable the separated
  voice attacks (its own onsets, within about 35 ms of the beat grid; not where a note's pitch
  settles, which comes 50-100 ms late and makes cubes feel out of sync) is a place for a cube,
  inside the lyrics' lines only. Without
  it a chorus comes out sparser than its verses. The check counts these syllables as sounds
  too when the voice was separated for the song already (it never separates anything itself).

- **Repeats keep their rhythm** (built in): a part played again takes as many hits as its first
  time and the same places, even a place whose sound is faint this time (on the beat: a faint
  sound off the beat, or a place where nothing sounds at all, still gets no cube). Before a
  powerful double the hands may rest to arrive set up for it; when that rest would leave two
  seconds or more without cubes (Easy, a slow song), one hand cuts there anyway (a hand whose
  swing keeps it set up, or one that swings back on a heard sound in between).

- **No stretch busier than human maps** (built in): a double is two swings, so a run of doubles
  on every beat (an ending's figure, a chorus of stabs) can make the busiest 4 s busier than
  the busiest human maps of the difficulty (their 90th percentile; Easy 3.5 swings/s). There the
  lightest doubles become single cubes; the hook, the finale and the last hit go last.

- **Note speed** (built in): climbs a step a level from Easy to Hard, 10, 11 and 12 (the official
  maps keep 10 on all three and step up at Expert; a gentle climb reads as one ladder), then the
  median of human maps: 14 on Expert, 17 on Expert+. A level built busier (density catch-up, an
  even ladder, `--pace`) also gets faster notes, at most up to the next level's speed (it may
  match the level above, never pass it): Normal 12, Hard 14, Expert 17, Expert+ 20 (the 90th
  percentile of human maps); Easy stays at 10, like every official Easy map. Each level's
  reaction time stays as human maps of its difficulty have it.
- **Density catch-up** (built in): breaths before powerful doubles and a saber resting through
  an arced burst thin a level out; a level left lighter than the lighter human maps of its
  difficulty is built a step or two busier, unless that would make it as busy as the next
  level up (or an Easy rate above Easy). The report's `density_catch_up` says which.
- **Pace** (`--pace N`): N steps on top of the level the song would get without it (after its
  density catch-up). Where those steps land on the same hits (a level near what its rules allow
  on that song), up to two more are tried, and the first level busier (calmer) than without the
  pace is kept. Where none is, every sound the level may use is taken: it keeps the pace's own
  steps, which differ by note speed only, and the report's `pace_no_room` lists it.

- **An even ladder** (built in): a song with few sounds between the beats can leave one level
  much nearer the level below than the one above (cubes between beats need a sound under them,
  so a sparse song thins some difficulties more). A middle level whose step up is under 0.65 of
  its step to the next is built busier (0.65, not half: a Hard a third nearer Normal than Expert
  still plays like Normal), a step at a time, toward the middle of its neighbours, never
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

- **Chains and arcs follow the voice and the melody** (built in): chains go where the voice or a
  melody runs on quickly from a hit, arcs where it holds a note started on the arc's first cube.
  With the voice separated (SKILL.md, Setup: optional), they follow the singer exactly: an arc on
  each held note (the other saber keeps the beat), and an arced burst on each run of re-sung
  syllables: ONE saber cuts a cube on each syllable as quickly as they are sung (Expert+ every
  sixteenth, Normal about every other one), the cubes linked by arcs (continuing the arc of a note
  held just before), while the other saber rests. Runs sung right after a held note come first, and
  a run in a repeat of a part that has one gets one too (every chorus). Never over a powerful double
  (the hook and the finale come first).

- **Held notes in a rough voice** (built in, with the voice separated): a raspy or shouted voice
  ("Go!", a rough "to-mor-row") is only half pitched, and its wobble splits a held note into pieces.
  Held notes are found with the raspy stretches counted as sung (on the clear pitch next to them), a
  wobbling note and a short slide into it taken as one, and split where the voice attacks a new
  syllable (a line sung on one note, "over and over", is no held note; an attack that is also a hit
  in the mix is a drum bleeding into the voice, unless the voice dips 40% or more around it: a
  syllable rapped on the beat); the voice's notes, syllable starts and runs still come from its
  clearly sung parts. The rhythm takes the hit each held note starts on (up to 0.2 s before its
  pitch settles, since a word starts with its consonant), a held note with no hit to start from
  gives its place to the next one, and the other hand's cubes in an arc's way step a lane outward. A
  shouted hook held out gets an arc from its powerful double: both sabers cut it, one follows the
  shout. A hook word sung straight on into its held last syllable ("to-mor-rooow") gets its arc from
  the hook's double too, and a note held in a hook line counts however short. An arc lands on a cube
  as the held note ends: the hand following it cuts the hit there (or its next cube comes within
  0.65 s of the note's end, and no later than the next syllable the voice attacks: never on over the
  next words); with no such cube, no arc. With the voice separated and timed lyrics, every arc
  follows the voice: the looser arcs on a sound ringing on in the mix are not made (they land
  between lines over silence). An arc ending in the air with no cube reads as broken to players, and
  one running on over silence reads wrong; the check reports any arc with no cube at its end. The
  level follows as many held notes as human maps have arcs (about 3.5 a minute on Easy up to 9.5 on
  Expert+).

- **A line's sung ending gets ONE arc** (built in, with the voice and timed lyrics): a line ending
  in an exclamation ("my way, oh-ooh") is sung straight through at its end (0.6 s or more without a
  breath, never into the next line, nor more than a second past a pause the lyrics mark after it
  with an empty time tag: the "voice" heard in an instrumental part after the line is a lead
  instrument, not its ending). Its arc starts where the exclamation starts: the voice's first new
  attack after the held word, or where it steps to another note when that comes clearly sooner (the
  word before it is a plain hit; an arc from it starts a hit early). That holds when the note is
  sung again about a beat after it starts ("way, oh-OOH"). When the voice holds on with no new
  attack within 1.15 beats (a slow "oh-ooooh" after a breath, as in a bridge), the arc starts with
  the held note itself; a start a beat or more into it reads as late. With no hit right there, a
  single cube goes exactly on it. The arc lands on a hit within 0.15 s of where the singing stops (a
  plain one before the next line's first word); the start and landing hits are always taken. The
  cube arcs start and land on keep to their hand's side. No burst over each syllable (users find
  those pointless here). Every repeat of the line is mapped the same way; it replaces the held notes
  and runs inside it. The audit checks each ending has its arc, from that start, to its end.

- **Every hook word and shout sung on gets its arc, every time** (built in, with the voice):
  a hook hit the voice sings on from ("Go!" shouted out, the held "to-mor-rooow") gets an
  arc from its double to where the singing stops or the next clear syllable starts (0.5 to
  1.2 s), and the hit there is always taken so the arc lands on it. Each repeat of the hook
  gets the same, whether or not the voice tracker found a clean held note there. A short hook
  word (under 0.5 s) and one inside a run of powerful doubles (both hands busy) get none, and
  so does a hook word sung inside a line's sung ending or straight on into it ("ve-la mi-ra
  to-saaa"): the ending's one arc follows that singing, the hook keeps its powerful double
  (two arcs over one stretch of singing read as a stray). No two of these arcs ever overlap.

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

- **Sung endings land on a cube** (built in): when the singing stops right before the next line's
  first word (or a hook), the arc lands on that hit itself (a hit squeezed in just before it would
  be dropped for it, leaving the arc nowhere to land). A sung ending's arc may run up to 5 s (other
  arcs 2.8 s); its first and last hits are always taken (also off the beat). A hook word's arc with
  no hit where the voice stops lands on a cube made on the voice's last attack there; with no sound
  at all there (a quiet intro), it gets no arc, and the audit says so (by design: a cube needs a
  sound under it). An exclamation's arc needs 0.6 s (a shorter one is a stray flick). An arced burst
  needs at least 3 cubes (4 on Normal; Easy has none), and a burst on a line the song sings three
  times or more but on fewer than half of its repeats is left out (a one-off reads as a stray).

- **No bomb where a hand reaches up** (built in): a bomb in the middle or top row is never
  placed a lane or less from a cube coming in that row within 1.2 s (the hand rises to where the
  bomb just was; a generated bomb there has no purpose). Low bombs beside low cubes stay allowed:
  human maps have them in about half their bombs. The check reports any; `fix_cubes.py` takes
  them out of songs made before this rule.

- **No bomb where a saber swings** (built in): the straight line between a hand's cubes is not
  where its saber goes. Before a down cut the blade is raised above the cube, after an up cut it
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
  on the nearest hit within 0.05 s of where the voice starts, and with none it stays (a cube needs
  a sound under it). A shout right after the line's own hook word ("...vela suni? | Suni!") is the
  one that comes down: the hook word's double before it gives way to an ordinary hit that sets the
  hands up (two powerful doubles that close would alternate down and up).
  A singer who goes straight on from the line before into the shout, with no breath, starts it
  as a new note only when it comes in at least 1.5 times as strong as the note before it:
  that jump is the shout (a note sung on at the same strength is still the line before).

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
  arc, the other plays at least a lane beyond it on its own side. An arc still left with a cube
  in its way when the level is finished (on its curve, or crowding where it lands) is taken out;
  its cubes stay.

- **Every held note, hook word and sung ending the level follows gets its arc** (built in, with
  the voice separated and timed lyrics; `voice_arcs.py`): where the arcs above leave one of these
  without an arc (as `audit.py` lists them: the level was too busy around it), one saber follows
  the voice and the other keeps the beat. The arc starts on that hand's cube where the audit looks
  for it: within 0.12 s of a held note's start, or 0.1 s before to 0.26 s after a sung ending's
  start and early enough to cover three quarters of it. A held note with no cube there takes the
  hand's cube up to 0.6 s before it, when the voice sings on from that cube into the note (the
  audit counts such an arc too). That hand's cubes while the voice is followed make way (six at
  most, never an arc's end or a chain's first cube), and a landing cube goes on a sound near where
  the singing stops (on the beat where one is, before the next syllable is sung on). Its cut turns
  at least 135 degrees from the arc's first cube and at least 90 from the hand's next cube when
  that comes within 0.75 s, so the flow goes on; a next cube that leaves no such cut makes way too.
  A spot that would bring a new mark in the preview, an arc over another arc of the same hand, an
  arc whose two cubes swing the same way, or one that leaves a cube out of time is not used, and
  an arc is kept only if the audit's items drop with it: one that does not is taken back and the
  next spot, cut or hand is tried. `fix_arcs.py --follow-voice` gives levels made earlier the same
  arcs: on 76 songs made before these rules (380 levels) it found arcs for a third of the items
  their audit listed (535 to 359), taking out under two of that hand's cubes for each.

- **Arced bursts only on a syllable sung again** (built in): a voice running on one note is
  a burst only where it holds a syllable out ("o-o-o", "oh-ooh", a last word sung on:
  "so lo-o-o-ong"), not a line rapped or sung on one note ("one step up, two steps
  back..."). Where the aligner hears two different words in it, or a word of several syllables,
  it is a line; where it heard none, the lyric line decides: a run must come where the line
  has an exclamation, a word sung twice, or its last word (placed by syllables).

- **Chains on bursts in the music** (built in): a chain is a sound that starts with a hit and
  runs on in a flutter: a drum roll (five or more even hits a thirty-second note apart), a hard
  bass hit, or a quick run of the other instruments (a guitar or violin flourish, from the
  separated parts), each starting on a cube whose hand is free right after. Cut in one swing as
  official chains are: the slices reach one or two cells on along the cut and arrive with the
  head (1/24 beat after it). Per minute: Normal 0.5, Hard 1.5, Expert 2.5, Expert+ 3.5, times the
  song's kind (rock and hip-hop 1, four-on-the-floor 0.8, pop 0.7, ballad 0.3); a drum roll is
  always worth one; none on Easy.

- **The song's groove**: the generator learns how hard each sixteenth of the bar is hit in the
  bars around each moment. Offbeats a syncopated song keeps hitting hard (a reggaeton or Middle
  Eastern beat, a funk riff) count like beats there: they get cubes and can carry double hits.

- **Game elements by the song's character** (`--no-elements` to turn off; the report's
  `elements`): official maps use arcs in the songs with singing or a held lead instrument (none in
  EDM instrumentals), chains and walls mostly in rock, hip-hop and dance songs, bombs mostly in
  electronic songs, hardly any of these in a ballad. The generator measures how much of the song
  is sung and how much a lead instrument holds its notes (from the separated parts), and scales
  each element by that and the kind of music.
  - **Arcs**: on held notes of the voice (above), and flow arcs: from a cube to that hand's next
    cube, cut the other way, 0.75-2.25 beats apart (0.4-2.4 s), where the voice sings on through
    the gap (inside a sung line) or a lead instrument holds its note (outside the lines). A song
    sung all through gets about Easy 5, Normal 8, Hard 10, Expert 12, Expert+ 13 arcs a minute in
    all. On Hard the other hand may cut one cube under an arc, on Expert three, on Expert+ four
    (the one-hand "violin" arc); up to four arcs follow one another on one hand (a bow going back
    and forth).
  - **Walls**: accents, as in official maps: short side-lane walls (Easy 1-2 beats down to Expert+
    a quarter to half a beat) starting on the song's hardest hits (top 10%), alternating sides, on
    both sides at the very hardest, while the cubes go on in the middle. Only in lanes with no cube,
    bomb or arc path while the wall passes and for a second after. How much: around the human maps'
    wall time per minute, times rock 1.3, four-on-the-floor 1.2, hip-hop 1, pop 0.8, ballad 0.3.
  - **Bombs**: on free beats (half beats too from Hard), bottom row first, away from the cubes,
    the arcs and the blades' paths (below). Per minute Normal 0.3, Hard 1, Expert 2, Expert+ 2.5,
    times four-on-the-floor 1.5, hip-hop 0.8, pop 0.6, rock 0.5, ballad 0.2 (a song with no singing
    1.3 times that).

## How the hook is found (with timed lyrics)

Lyrics in any script work; when they never sing the title's words (a title in Latin letters, lyrics
in another script), the hook is the word that opens the most lines (a chorus that starts every line
with it). The lyrics say where the singing is: outside the sung lines a melody note (an intro's
flute, a synth lead) gets no double hit. Each line's first sung note is a vocal entrance. The hook
(the lines with the title's words) is found by its sound: timed lyrics are often half a second or
more off, so the generator takes the sung note near those lines that they all sound alike on, and
every beat or groove hit that sounds like it is the hook again, also in chants the lyrics leave out
(an outro). Every one becomes a powerful same-way double hit. The hook words are the title's words
without little ones ("the", "you") and without a title word the song sings in more than twice as
many lines as the others (an everyday word there, in nearly every line). A title phrase of three
such words or more is one hook carried by its last sung word (each of them a powerful double would
fill a whole line with them). A hook found by its sound needs the voice singing on it (a hit in a
breath or at a line's time tag before the first word is not the hook). A hit that sounds like the
hook but sits inside a line that does not sing it (another word held on the hook's note) is not the
hook. A line sung again (every chorus) gets its hook wherever any repeat of it has one: the repeats
are lined up by the separated voice around the hook, and a hook missing in one is added there (one
already found nearby is never moved: the hooks found are a little off from chorus to chorus). A line
that opens with the hook word gets its first word as the hook too (a powerful double, an arc where
it is held), also where the hook's sound was not found there (sung over other backing). Its hit goes
where the voice comes in after its breath near the line's time (a strong beat just before can be the
last syllable of the line before). Where the aligner places the hook words, a hook found by its
sound in that line further than 0.4 s from them goes (a syllable before it on the same note), and a
hook word it is sure of gets its hook. A line that sings the hook and still has none (a line of just
the title, sung over other backing: too short for the aligner, unlike any other chorus by its sound)
gets it on the strong hit near where the line's syllables put the word (never on the words after it)
that the voice sings on from; no such hit, no hook. A hook found by its sound outside the sung lines
needs the voice singing there (else an instrument sounded like it). A title of several hook words
sung one after the other is the title, not a word sung twice: no pair of arced doubles. A hook's arc
follows the voice over gaps of up to 0.1 s between syllables (two title words sung as one phrase). A
hook moved by `--hook-offset` stays the hook of its line, and a word the chorus line template places
between the beats keeps its spot even where the sound there is too faint for an ordinary cube (the
first "dance dance" of a chorus gets its pair like the rest). A hook word in the middle of a line
("you took me up tomorrow, tomorrow") is looked for as far into the line as its syllables are, not
at the line's start, and a line that sings it twice (often to different notes) has each place found
by its own sound. A line that is one shouted word ("Go!") is a powerful double where the voice
starts it: the line's first strong attack (raspy ones too) from 0.4 s before its time tag to 0.9 s
after (tags are often half a second early), on the nearest hit. Every hook comes down: where only
one of a hook and a stab of the ending's figure fits (Easy), the hook is taken; in a run of stabs on
every beat, the run starts (or is broken) so the hooks come down; and a hand that cut just before
and cannot swing again in time leaves that last ordinary cube out. An ordinary line's big first hit
is not worth two empty seconds: there the hands play on and it may come up.

## In short

Steady bar-based rhythm, moves and idioms, two-hand hits on strong beats (both the same way on
the strongest, more often on easy levels), strict forehand/backhand flow, comfortable turns (a
hand turns at least 90° between cuts within a second, two-hand hits included, except a hand
that has rested 0.8 s on Easy or 0.9 s on Normal joining a strong two-hand hit, and rarely on a
very busy Expert+ where no direction that turns far enough is free: `placement.smooth_turns`
checks the finished level), no handclaps or crossed hands, never a cube
on the side another cube's swing enters from, spots that human maps use, nothing hidden behind
walls.
