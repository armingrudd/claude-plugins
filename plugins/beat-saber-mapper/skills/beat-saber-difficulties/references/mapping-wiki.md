# The mapping wiki's standards: the base of every level

The [BSMG wiki](https://bsmg.wiki/mapping/) (Beat Saber Modding Group) is where the community keeps
its mapping standards: the mapping, audio and lighting guides, the map format and the guides and
videos they link. **They are this plugin's baseline**: the generator, the checks and the fixers
follow them first, and everything else (official levels measured, human maps, the user's taste)
builds on them. Where the user's own taste disagrees with the wiki, ask the user (the differences
already settled are listed at the end, under **Where the plugin knowingly differs**: keep those);
where official levels break a wiki rule, the generated levels still follow the wiki, and a human
level that breaks it gets a note, not a fix (unless it is one of the faults the user wants fixed).

Read this file before explaining a level, judging one, or changing how levels are made. Each part
links the page it comes from; read the page itself when a point needs more than this.

**Licence and credit.** This file is an adaptation of the BSMG wiki's mapping, audio and lighting
pages and of the guides they link, written in our own words (no text or pictures copied). The wiki's
content is © the BSMG wiki contributors, licensed under
[Creative Commons BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution:
[github.com/bsmg/wiki](https://github.com/bsmg/wiki), its history names the authors); so this file,
and only this file, is under CC BY-NC-SA 4.0 too: share it with the same credit, not for money,
under the same licence. The rest of the plugin stays MIT. The ScoreSaber ranking criteria quoted by
number come from the [ScoreSaber wiki](https://wiki.scoresaber.com/ranking/criteria/mapping-criteria.html)
(also CC BY-NC-SA 4.0); the linked guides belong to their authors (named where used).

## Words

The plugin speaks the wiki's language ([glossary](https://bsmg.wiki/mapping/glossary.html)); the
user's own words go in replies to the user (they say "cubes" and "levels", and "chain" for a
burst; see SKILL.md).

- **Block** (note): an arrow block is cut in its arrow's direction, a **dot** block any way.
  **Bomb** (mine): hurts when a saber touches it, passes through the body harmlessly. **Wall**
  (obstacle; the glossary's "obstacles" are walls and bombs): hurts the head that touches it;
  a **dodge wall** covers a middle lane (the head leans or sways away), a **crouch wall** spans the
  middle lanes from the top down. **Arc**: a curve from one block to a later one, a guide for the
  swing. **Chain**: a head block with links after it, cut in one swing. **Level** = a difficulty;
  **map** = the song's set of levels (the *mapset*).
- **Swing**: one cut of one hand. **Forehand** (palm side, the down cuts of a hand in its normal
  pose) and **backhand** (back of the hand, the up cuts). **Parity**: the alternation of forehand
  and backhand that keeps a hand flowing; a **reset** (parity break) makes a hand swing the same way
  twice; a **bomb reset** asks for that with bombs.
- **Flow**: how naturally one swing leads to the next. **Rotation** (angle change) between a hand's
  swings; **curvature** (positive: the wrists trace ")("; negative "()"); **momentum**; **tension**
  (how far a swing turns from neutral) and the **apex** where it turns back.
- **Single**, **double** (both hands at once), **multi-note hit** of one hand: **slider** (blocks a
  hair apart in time, cut in one swing), **stack** (two in a line along the swing, at one moment),
  **tower** (three in a line along the swing), **window** (a stack or tower spread over three cells
  or more with a gap, so the view stays open). Intensity, low to high: single < 2-block slider or
  chain < stack < 3-block slider or chain < window < tower.
- **Spacing** (distance between a hand's blocks: 0 inline, 1, 2 "jumps", 3+), **stream** (a hand
  alternating on every 1/4 beat), **burst** (1/8 or faster), **flick**, **gallop** (one hand twice as
  fast as the other), **jump** (blocks moving across several lanes or rows in quick succession; a
  *one-handed jump* is one hand's). **eBPM** (effective BPM): how fast one hand swings, as the BPM of
  a 1/2-beat swing (swings per second per hand × 30).
- **Vision block**: a block hidden behind an earlier one in the middle of the view (the two centre
  cells, the *face* notes) until it is too late to read it. **Hitbox abuse**: blocks too close for
  their cuts. **Crossover**, **handclap**, **arm tangle**, **inverts** (arrows pointing in from
  outside), **arm circles**, **palm-up** and **palm-out** swings, **inlines**.
- **NJS** (note jump speed, m/s), **spawn offset** (`noteJumpStartBeatOffset`, usually between -1
  and 1: blocks appear earlier or later), **HJD** (half jump duration, beats before its cut a block
  appears), **JD** (jump distance, m: twice the distance in front of the player at which blocks
  appear, the whole length of their jump), **RT** (reaction time = the HJD in seconds). In an editor,
  **offset** means something else: the milliseconds the grid is shifted to meet the music (audio set
  up right, as the plugin's is, needs none). **Precision**: the grid a rhythm uses (1/2, 1/3, 1/4,
  ...). **Over-mapping**: blocks where no sound is, or several blocks at different moments for one
  sound (a slider's extra blocks aside); **under-mapping**: sounds left out (fine on the lower
  levels).
- **Hot start**: something to hit or dodge right at the start. **Intro/outro**: the time before the
  first and after the last of them.

## What makes a good level ([intermediate mapping](https://bsmg.wiki/mapping/intermediate-mapping.html))

A level is judged on **gameplay** (it plays well on its own: comfortable, fun, at its difficulty),
**representation** (it shows the song: its rhythm, mood and feel) and **identity** (something
memorable a player would not find elsewhere). Decide the audience first (a dance level, a speed
level, a tech level) and keep to that idea; this user wants dance levels (see the memories in SKILL.md).
Small objective improvements beat keeping an idea that plays badly: keep a pattern only when it earns
its place.

- **Gameplay**: flow (comfort over sequences, not single hits), speed (a slow song allows big arm
  swings, curved swings, repositioning, the whole body; a fast one wants straighter, more linear
  patterns), readability (a level is a message with a small vocabulary: avoid what reads two ways, like
  a triangle's implied reset, or a *scoop* that only works with a long hidden path; a suggested motion
  gets different reactions, some players flinch, so bombs, walls, momentum and what the level has taught
  must carry it), a fair difficulty (never harder without playing or representing better: *artificial
  difficulty*; too easy usually means the song is under-represented) and scoring (straight swings, cuts
  from the centre out). With proper flow a player can score every block in full; uncomfortable flow only
  ever as a conscious choice (for emphasis, representation or difficulty), never by accident.
  **Clutter** (many blocks in view at once, worse in fast levels) is eased by spreading the blocks over
  the view, clear emphasis, no vision blocks and the right jump settings.
- **Representation**: blocks ↔ sounds, transitions ↔ the song's progression, the level's structure ↔
  the song's. Map the most prominent sounds, usually one instrument (the voice is one) or a few
  together, falling back to another when it stops; change what you follow gradually, never with a
  jolt; now and then pick up an important sound of another instrument, or bring out a sound the
  listener would miss. Not every sound needs a block: bombs, walls and lights fill the gaps.
- **Emphasis**: a bigger sound gets a bigger hit (double, stack, window, tower), more spacing and so
  a bigger swing, a larger rotation, a faster rhythm, fewer small sounds around it, a wall (the body)
  or bombs (tension). A section's intensity matches its place in the song; when everything is
  emphasised nothing is. Find the song's baseline energy and map it as singles; a double or stack can
  also show two instruments on one beat; a double tower (six blocks) is for the very biggest sounds,
  which many songs never have. A one-handed jump raises the sense of speed (a repeated sound at the
  end of a drop) without over-mapping. Never a stack or window on a weaker sound than one that got a
  single, nor a wide jump on a weaker sound than one that got small spacing; a repeat with no rise in
  the song gets no harder pattern just for coming later (BeatLeader's quality guidelines).
- **Consistency and variety**: the same sound gets the same kind of hit, similar parts similar
  mapping, contrasting parts contrasting mapping; repeats vary a little (the same figure moved,
  mirrored, a lean added) instead of being copied. A repeated part should start on the same parity as
  before (a stack instead of a double can put a hand back on it).
- **Structure**: the intro sets the mood and the basic rules, verses are moderate, a build-up raises
  the intensity, the chorus or drop is the heart and the most intense, a bridge changes the tone and
  resets expectations (it may bring something new), the outro winds down.
- **Identity**: one idea done really well, a particular way of moving, a visual signature (a slow,
  emotional song can grow from simple to very large movement as it builds); rules may be broken on
  purpose when it clearly pays off (a clever break of a rule is often what makes a level memorable;
  the skill is knowing how far a rule bends before the level stops being playable).

The guides it links (GalaxyMaster's, linked from [that page](https://bsmg.wiki/mapping/intermediate-mapping.html),
on good maps, representation and identity, difficulty and rhythm choice; Kansas' flow glossary;
Sykes on swing) add: map what a listener *feels* as the rhythm, not a spectrogram; keep the
player's expectations (a pattern that has meant one thing keeps meaning it); harder levels get
harder through bigger and faster natural movement, not through awkward reading; spacing and swing
size carry energy (calm parts small and close, loud parts wide); a build-up grows the figure the drop
then uses; a pause in the music is a pause in the level (a breath, stillness, symmetry).

## The rules of a playable level ([basic mapping](https://bsmg.wiki/mapping/basic-mapping.html), [intermediate mapping](https://bsmg.wiki/mapping/intermediate-mapping.html))

**Timing.** Every block sits on a sound you can hear; none on silence (over-mapping), while leaving
sounds out is fine, more so on the lower levels. Rhythms use 1/1, 1/2, 1/4 (1/3 in triplets,
sometimes 1/6 or 1/8 for real figures); finer than 1/4 for ordinary songs, voices included, means the
audio is mistimed. Singing and live playing are snapped to the rhythm the performer *meant* at a
simple precision, not to each late or soft onset. A spectrogram misleads on deep bass and voices:
time to what you hear.

**Hands.** Left, right or both. Different instruments on different hands is a fair start; better,
the hands change as the music varies. Doubles are emphasis. A long one-hand passage feels faster
than a stream.

**Parity and angles.** Each hand alternates forehand and backhand. Between a hand's blocks the
arrow turns 180° or 135° (fine), 90° (maybe, with time), 45° or 0° (a reset: avoid). The faster the
rhythm, the more it keeps to 180° and 135°; bigger turns need time and a setup before and an escape
after. The comfortable directions for the right hand (mirror for the left): forehand down, down-left,
down-right, left; backhand up, up-right, right. Strained: a forehand up-right, a backhand down-left
(worst), straight up on a forehand or straight down on a backhand. Backhands sit better in the outer
lanes, forehands in the inner ones. Palm-up swings (an up forehand, a down backhand) exist but are
special. Palm-out backhands are much harder than palm-out forehands, while a palm-up backhand can be
easier than a palm-up forehand. Forehands take emphasis more comfortably and carry the initiative in
rotations and positioning, so the key swings of a motion go on them. No parity breaks to imitate
drums ("Beat Saber, not a drum kit"): a reset is made with bombs, a line of them (usually in the
bottom row) 2/3 or 3/4 of the way between the two blocks, never at the midpoint, sparingly and on a
sound; implicit resets only at low NJS in slow, dancy levels.

**Rotations and curvature.** A hand's angle changes stay reasonable and consistent in size and
direction; harsher ones only on emphasised swings with time. Positive curvature (the wrists tracing
")(": the left hand clockwise from backhand to forehand, the right one mirrored) is smooth and allows
big rotations (90-135°); negative "()" is taxing, so keep those rotations small (about 45°): a large
negative turn, or one into a backhand, is harsh without a proper setup (from a forehand, momentum can
carry even 135°). Curvature is a guide, not a hard rule: some set-up negative swings feel better.
Continuing a rotation's direction builds momentum (so do arm circles that follow it, inverted and
sideways-moving patterns), and momentum is a language of its own: it makes a big hit predictable
(more so in slow levels); a break in it is not unplayable (it can pass unnoticed, pay off, or be
meant). Tension grows with the angle from neutral and turns back at the apex (an endless rotation one
way is unplayable without a reset): match it to the music.

**Swing speed (eBPM)** per hand: a 1/4 stream at the song's BPM = the BPM; one-hand jumps, flicks,
gallops and 1/8 bursts double it; 1/3 jumps × 1.5; a half-speed stream halves it. A section's eBPM is
its faster hand. Keep the song's BPM as the base speed and save more for intense parts; sounds on
every half beat at normal intensity want doubles, not a half-speed stream (it feels slow); a whole
section of four sounds a beat on one hand over-emphasises it: a stream, with jumps or flicks on
chosen sounds, fits better. A bomb reset's movement counts as a swing (1-beat bomb resets = the BPM);
bursts are often a difficulty spike. Feel by eBPM: under 60 ambient, 60-100 slow and floaty,
100-150 dancy (most songs; the body moves most naturally), 150-200 fast and intense (most Expert+
players manage it, tiring over long stretches), 200-300 midspeed (complex patterns get hard),
300-400 speed mapping (many players cannot), 400+ extreme (even the best tire quickly).

**Spacing** between a hand's blocks: 0 (inline: little effort but harder to read, time and score),
1 (easy, little emphasis), 2 (medium), 3+ (the arm moves: big emphasis). Wider spacing over an
unexpected pause makes the pause readable. Cramped or scattered blocks read badly.

**Repositioning.** Arm circles (moving sideways while swinging up and down), inverts (harder to
time and score), crossovers (a handclap, an arm tangle: the hand on top swings first afterwards; a
crossover that barely crosses works less well in slow dance levels).

**Vision.** The two centre cells of the middle row (face blocks) hide what follows on their side:
after one, keep that half of the grid empty for the half jump duration. Inline blocks hide too, and
so can blocks outside the centre; while the player crouches, the bottom row's centre blocks become
vision blocks, and dodge walls hide their lane and move the head. Blocks close together in time, or
far apart, are seen; the jump settings matter (an editor's checker looks one or two beats ahead, by
tempo). Never trade vision for a setup, spacing or momentum; borderline cases are judged one by one,
as the game shows them (the preview is ArcViewer-accurate), since a mapper who knows the level no
longer sees them.

**Forbidden** (never in a generated level; check.py flags most of them): handclaps (blocks pointing at
each other close together) and crosses; hammer hits (an arrow pointing at a bomb beside it);
blocks hidden behind walls or inside each other or a wall; fast side-to-side wall dodges; the danger
dash (a wall three lanes wide, or a full-height wall over both middle lanes); bomb spam and bomb
walls (bombs filling the space or pinning the sabers); hitbox abuse (different-hand blocks side by
side whose cuts run through each other: each block has a large box for good cuts around a small one
for bad cuts, and overlapping boxes make bad cuts); bombs between the blocks of a wide double.

**Situational** (only with a reason, mostly on Expert and Expert+): triangles (an exception: Expert
and Expert+ stay away from them, while on Hard and below, with a couple of beats between the swings,
they play differently; not every triangle-shaped pattern is the uncomfortable kind, and a *right
triangle*, with a 90° hit, is worst at low precision); flicks (a 1/4 same-hand turn: a spike);
crossed horizontal doubles cut with the wrong saber on top (red on top cutting left, blue on top
cutting right is right: the crossing saber dips); quick back-and-forth crossovers (give time, offset
them in time and row); wide inward doubles (inward arrows on the outer lanes, down arrows or inward
diagonals in the top row); long towers of three or four; same-hand blocks at one moment pointing
different ways (an awkward curve) or a dot beside an arrow (clutter: sliders start with an arrow,
then dots); diagonal different-hand blocks touching (overlapping hitboxes); arm tangles (crossed
hands going opposite ways up and down: swap the colours); face punchers or *vibe checks* (one or two
up-diagonal blocks crossed over into the far lane of the other side: players overswing to reach them
and hit their headset); sky streams (streams in the top row strain the shoulders); long or corner
crouches; detached walls (merge touching wall pieces; never cover the whole grid).

**Hit types** (the wiki's pictures): a slider is an arrow, then dots in a line along the swing, each
a hair later (about 15-17 ms: 1/16 beat at 250 BPM, 1/24 at 150; slower than 1/8 it becomes a
*stagger*, too far apart to sweep, a mismap); a stack is two adjacent same-hand blocks at once, both
pointing along the swing; a window is the same with one empty cell between them (the gap keeps the
view open); a tower is three in a line along the swing, most often one per row in one lane. Sliders
suit long, reverberating or burst sounds, stacks percussion with
some weight, windows intense sounds (and avoid vision blocks), towers the strongest. The same
instrument keeps the same hit type. Big hits mean bigger, stricter, more tiring swings: don't overuse
them. In the plugin: `multihits.py` (stacks, windows, towers on hard hits, sliders), `MH.sliders`.

**Body.** Leaning comes from palm-out hits (the right hand palm-out leans the body left); a lean
starts or grows on a forehand and is left on a backhand; no long held leans, and the next lean goes
the other way. Both hands palm-out at once is a tense pose (the body cannot lean both ways): heavy
emphasis, hard on the shoulders. Swaying (shifting the weight) comes from vertical swings at the
sides, dodge walls and a regular side-to-side timing (at least about 0.5 s per move). Body moves need
more regularity than arm and wrist moves, and the feet are taken to stay put (footwork is another
kind of map). Walls must agree with the lean or sway the blocks already ask for (a wall against it
pushes the head into the wall).

**Walls** ([intermediate mapping](https://bsmg.wiki/mapping/intermediate-mapping.html), and Irahi's
fitness mapping guide it links): the body moves slower than the hands, so a wall comes *after* its
sound: a dodge wall 1/4 beat after (1/3 from 150 BPM, 1/2 above 250), a crouch wall at least 1/2 beat
after (2/3 from 150 BPM). The usual crouch: a down double in the bottom row, the wall 1/2 beat later.
Crouches need time to be seen, at least about 3 s apart (under 2 s is extremely hard), short (a long
crouch only in fitness maps), a down swing leading into them, no top-row backhand just before and no
top row just after (the head is a row lower and the reach is shorter); side walls stepping in can
announce them; establish them on regular sounds, never at random; the jump settings must show the
wall in time, and when crouches are not a core idea of the level, leave them out. Leans at least
about 0.6-1 s apart; after a wall that moves the body, give as much time and room to get back to a
centred, standing pose as before it. Easy and Normal: no lean or crouch walls with blocks (basic
mapping lets Normal add a few blocks to simple walls with plenty of time; downmapping advises
against it, and the plugin keeps them apart); dodge walls two lanes wide, crouch walls the whole
width. Cosmetic walls (outside the lanes) narrow the field, show sounds the blocks leave out and fill
quiet parts. Thousands of walls make weaker computers lag (the plugin's are few). In the plugin:
`music_walls.py` (`LEAN_LAG`, `DUCK_LAG`, `DUCK_GAP_S`, `DUCK_MAX_S`, `LEAN_GAP_S`), `idle_walls.py`.

**Bombs.** Each bomb clearly does one job: decoration (out of the way), a hold (keeps a hand from
moving) or a reset (makes it move); usually on a sound, and sparingly (some players dislike bombs
altogether). A bomb says little about the movement, so place it with the flow in mind as carefully as
a block: a swing takes more room than it looks (and differs per player), so bombs at the same moment
as blocks are risky. Between swings the sabers drift back to rest (down after a forehand, up after a
backhand): leave them room. A hold works when it starts right after the swing (before the saber
drifts back), keeps the spot after the swing safe and has enough bombs to say "stay"; a reset gives
time to read after the swing and leaves the rest of the space free. A bomb spiral sits behind the
sabers and pushes them (players dodge with the least movement): pause it around blocks that need a
swing, and make the parity clear where it ends. No bombs toward the face on the lower levels (face
bombs, in the centre two cells, are hit by the saber's hilt even with the arms out); keep about 1/4
beat around each block free of bombs. A reset bomb covers only where the saber is after its swing,
best in the bottom row after a forehand (top resets are risky and disliked), after its sound. Never
in the dark: bombs need light. (Before game 1.37.0 a bomb could still be hit after it had passed the
player.) In the plugin: `elements.make_bombs`, `sabers.py`, check.py.

**Arcs** show long, dragging sounds or linked swings and help reading a little, most in slow
transitions of a few seconds, but never as the only thing that makes a motion readable. An arc
magnetises to its saber and gives its head block a full follow-through score and its tail block a
full approach score (a chain, too, eases the swing its blocks need); the game accepts an arc with a
block at one end only, but the ranking criteria want both, and a chain with no links is a mistake.
They clutter, block the view and blur the representation when overused, so use them on chosen
swings and parts, and tune their head and tail strength. Most environments flatten large arcs (the
Skrillex and Weave ones do not): check the strengths in the game. In the plugin: `elements.py`,
`fix_arcs.py`.

**Jump settings**: first the audio and its BPM, then the NJS, then the reaction time (set it again
after any NJS change). The NJS: the lowest that keeps the level uncluttered (16 is the standard
Expert+): 0-8 never; 8-12 Easy and Normal, low density; 12-14 Normal, Hard or a sparse Expert; 14-16
most Hard and Expert, a floaty Expert+; 16-18 many Expert+; 18-20 fairly dense; 20-22 very fast or
complex; 22-25 extreme; 25+ never. A higher NJS reads more easily but narrows the timing window
(stiffer play, harder repositioning, more misses; small changes are felt) and spreads a dense level
out only a little, never curing real clutter; too low and the timing is hard to read, players swing
early and blocks bunch up. The reaction time: under 350 ms never; 350-425 very short (only extremely
fast, cluttered levels: players who want it use mods); 425-500 short (very fast levels); 500-600 the
Expert+ standard (500 fast, 600 slow with big moves); 600-750 long (large or hard-to-read moves, but
players may swing early or lose themselves in the clutter); 750-1200 very long (floaty levels, Easy
and Normal); over 1200 only for looks. A shorter time feels faster and helps the timing and the
clutter but is tenser: the default must suit players who never change it. Denser and faster →
shorter; bigger moves → longer. For example, 120 BPM at NJS 16 gives a base HJD of 2 beats; a spawn
offset of -0.5 makes it 1.5 beats = 750 ms, and the JD 24 m. A half jump duration on whole quarter
beats is a fair alternative (blocks spawn in time). Community ranges, NJS / JD (m): Easy and Normal
10-12 / 25-30, Hard 10-15 / 23-30, Expert 12-18 / 21-27, Expert+ 15-23 / 19-27. In the plugin: each
level's NJS starts at 10/11/12 on Easy to Hard (`generate.NJS_BASE`) and at the human medians from
Expert up, its reaction time from the human maps of its difficulty (`references/difficulty-rules.md`), then the reaction time is held to 1200 ms at most and the JD to
24-30 m (the downmapping guide's range, below; `bsmap.reaction_in_range`): at NJS 10 the two meet only
at 1200 ms and 24 m, so Easy to Hard get 1200 ms at most where the official maps use 1.28-1.33 s, and
Expert+ keeps about 0.6-0.7 s (the long band: at its NJS 24 m needs that); the spawn offset follows by
the game's own rule (`bsmap.offset_for_reaction`). Every level's NJS then stays in its difficulty's range (`bsmap.NJS_RANGE`: 10, 11-12,
12-14, 14-17, 16-19), a step above the level below it (`fix_speed.py` for an existing song).

**NJS events** (format 4.1): change the speed only with a purpose (calmer, floatier blocks in a calm
part), within ±25% of the base, eased smoothly where blocks are in view, rises spread out (a quick
rise makes far blocks stop or move back). ScoreSaber ranks only levels with one NJS. In the plugin:
`njs_events.py` (a dip in at most two calm passages of Hard and up), check.py, the preview.

## Pattern names worth knowing ([glossary](https://bsmg.wiki/mapping/glossary.html))

To read reviews and the user's words, and to explain a level: **stream** (steady 1/4, *lefty* or
*righty* by the hand that starts each pair; a *piano* stream walks across the lanes; a *croissant*
is swung in an X; a *vibro* is a very fast 1/8 inline stream); **jump**, **jump stream**,
**one-handed jump**; **gallop** (two singles then a double, quickly: unwanted emphasis at speed);
**inline** (blocks in one lane and row in a row); **hook** in the glossary = one hand's up then down
one lane apart (in this plugin "hook" means the song's catchiest line: the context tells which);
**scoop** (a side block then an up block on the bottom row: give it 1/2-1 beat); **scissor**
(*cucumber*: both hands at once going opposite ways; a crossed one is a *pickle*); **flower**
(blocks at once in different directions); **staircase** (each block pointing at the next one's
spot: a post-swing hitbox problem); **quad** (four same-hand blocks across: use a slider);
**window slider** (a three-long slider without its middle); **stagger** (a slider spread too far to
sweep: a mismap); **spiral** (a slider that turns back to its start or further); **paul** (inline
same-direction blocks at very high precision); **loloppe** blocks (two same-direction blocks side by
side across the swing: hitbox abuse, not a stack); **shrado angle** (a far outward down diagonal then
an up block three lanes in); **double directional** (a hand's next block within 45° of its last:
avoid within 1.5 beats, longer at high BPM); **dot spam** (long runs of dots over one or two rows);
**groove wall** (a dodge wall paired with a block for one arm-and-body move); **corner crouch** (a
dodge wall and a crouch wall leaving a small gap to squeeze into);
**bomb hold**, **bomb reset**, **bomb spiral**; **face note**, **face bomb**, **face wall** (= dodge
wall), **face puncher** (a *vibe check*). Three- and four-wide walls and the danger dash are never
fine; thin, fake, fast and hyper walls are hacks. Hitboxes: blocks are bigger than they look, bombs
smaller, walls exact (a resting saber inside a wall is safe). Measures: NPS, **swings per second**
(not inflated by sliders), the **neutral** pose (head centred, sabers pointing slightly in). And
**tech** (unusual patterns, hard to parse at a glance, that flow when read right), a **jump scare**
(an unexpected pattern nobody can be ready for), a **linear swing** (nearly straight from one block
to the next: easier at speed), a **sight-read** (a first play, where readability faults hurt most).

Mods and extras the plugin does not make (know the words): Mapping Extensions (more lanes, precise
placement and rotation, wall art), the Lightshow and Lawless characteristics (without SongCore a map
with one keeps loading on PC and none of its levels can be played, Quest drops them on import, and the
official editor cannot use such a map), 360 and 90 Degree levels (rotation events never belong in
Standard). Songs whose tempo jumps or drifts get BPM changes so the grid stays on the music ([advanced
mapping](https://bsmg.wiki/mapping/advanced-mapping.html); the plugin's tempo maps).

## Easier levels ([downmapping](https://bsmg.wiki/mapping/downmapping.html))

Every level of a map keeps its key moments: the same song, the same signature patterns, simpler for
each audience. A level harder than its name gets a higher name; a Hard player must never meet an
Expert+.

- **Density**: about 20% fewer blocks per step down as a baseline; pattern choice should set the
  difficulty more than rhythm choice; a clear progression matters more than fitting number ranges
  (the wiki's NPS spans over the base game's levels: Easy 0.82-2.29, Normal 1.05-3.41, Hard
  1.73-5.22, Expert 2.42-7.81, Expert+ 3.21-10.66; a fast speed level is denser than a 120 BPM dance
  level). Starting from the top saves timing work (Expert+ holds every rhythm); official maps can
  differ by a single block between Expert and Expert+ when the music says so.
  Expert simplifies Expert+'s long 1/8 and 1/6 runs, Hard simplifies Expert's 1/4, Normal Hard's 1/2,
  Easy more of the 1/2 and 1/1. Ways: halve a passage's precision, leave a short breath inside a busy
  bar, fold a fast run into fewer, stronger hits on the slower grid (two close blocks become one double
  on the stronger beat).
- **What each level maps**: Expert+ everything worth mapping; Expert the song's basic structure, often
  one instrument (drums or melody); Hard and below simplicity and the structural rhythm.
- **Hard** is where the game really starts and the entry to the map's style: real flow, every swing
  on parity, but resets are fine after enough space, after patterns that leave the hands on opposite
  parity (scissors, side doubles) or for representation. Expert grows Hard's style into simpler forms
  of Expert+'s patterns: compact streams with a clear line of sight to every block and breaks in long
  runs; jumps and inverts with less spacing and breaks for stamina. Crossovers on Hard and Expert are
  isolated, with lots of setup and recovery, unwinding the hands back to comfort. Expert players
  still learn to sight-read: complicated syncopation or a sudden jump in complexity overwhelms them,
  and over-simplifying a pattern is the safer mistake. Hard's cuts in spacing and complexity are
  clearly bigger than Expert's, yet Hard needs identity and must show the music (its players know
  how scoring works). On Hard the top row is fine though less common, inverted doubles are available,
  stacks and sliders are two long and not overused, crossovers simple with time, spacing never
  tiring, every swing on parity unless after a long break; on Expert crossovers are fair but crossover
  sections short, wider spacing needs reaction time and stamina care, every kind of wall is fair with
  an eye on vision; on Expert+ parity is expected (slow songs are a little more lenient).
- **Normal** players know a little more but still need time to react and recover: big, clear moves with
  lots of time around them; resets still expected; flow only in short, isolated quick runs (where blocks
  come close). **Easy** is for someone new to VR: as simple as possible, nearly every swing a reset (let
  them swing as feels natural). Players at these levels are still learning the timing, which colour is
  which hand, and moving at all; many are children or older players with a shorter reach (one reason the
  top row is rare). Their parity breaks keep the map's identity across the spread and give a neutral
  flow that forgives a misread. Both: most blocks in the bottom row; variety from side blocks, doubles
  and the middle row (as a flourish for emphasis), not endless up-down left-right; diagonals only as
  easy to read as straight cuts, and few (the plugin's Normal keeps more of the dance's diagonals, on
  purpose: see **Where the plugin knowingly differs**); the top row seldom or never, and then dots,
  mostly in the two centre lanes (dots and side blocks get played as forehands: allow any reading); no
  stacks or sliders on Easy, on Normal stacks and two-long sliders now and then with plenty of time (no
  towers, windows or three-long sliders); no scissors or inverted doubles on Easy, rare easy ones on
  Normal (three or four in a row at most); no crossovers on either: move the player's centre with
  far-lane blocks or walls instead (red never drifts to lane 4, blue never to lane 1); walls that move
  the body come with lots of time and never with blocks, dodge walls two lanes wide, crouch walls four
  wide.
- **Jump settings**: the lowest NJS that keeps the densest part readable with a fair timing window.
  Easy and Normal at 10 (12 at most); the official Hard is held at 10, but a community Hard may need
  more to read well; Expert+ up to about 23 officially; Hard and Expert between (a straight line
  between the ends of the spread works). Jump distance 24-30 m for any level (the higher end for calm
  songs), ideally a little smaller on each lower level where the spread allows; or count what is on
  screen inside one HJD: at most 2-3 moments on Easy, 4-5 on Normal. A larger JD gives more time to
  parse but clutters fast passages; a smaller one shows fewer blocks but needs quicker reactions.
  Players can move the spawn by ±0.25 themselves (a mapper who likes a JD under 24 should find the
  level comfortable with the Closer setting, over 30 with Farther), so stay inside the range.

In the plugin: `references/difficulty-rules.md` (numbers per level, from official and human levels),
`ladder.py` (each step clearly harder: at least 0.35 apart on the 1-5 rating), placement's per-level rules, check.py's lower-level checks, the
jump distance held to 24-30 m (`bsmap.reaction_in_range`: smaller on each level below Hard, while Expert
and Expert+ stay near 24-26 m with the human maps' reaction times).

## The audio ([basic audio](https://bsmg.wiki/mapping/basic-audio.html), [advanced audio](https://bsmg.wiki/mapping/advanced-audio.html))

- **Source**: lossless (FLAC, WAV) is best, a high-bitrate MP3 or AAC (200+ kbps) next, a video rip
  only as a last resort (low quality, odd volume). Quality cannot be added later: a lossy file saved
  at a higher quality only grows. Some FLACs are up-converted lossy files (a spectrum that stops hard
  near 16-20 kHz, looks jagged and has lost its faint parts gives them away). Never edit from your own
  exported OGG; keep lossless steps. MP3 or M4A in an editor adds a varying delay to the audio that
  the editor does not account for, so the wiki exports the song to OGG before mapping; the plugin
  times its levels on the very samples it writes into the song's file, so nothing can shift them.
- **Tempo and the first beat**: find the BPM (and check it at the start, middle and end with beat ticks;
  none fits → a variable tempo); put the first beat on a known place. A positive offset is added as
  silence at the start, a negative one cut. Songs recorded without a click drift: give them a tempo map
  (BPM changes at downbeats, few and far apart, jumps not ramps) rather than bending the audio; not
  every crash lands on the beat (some come 1/2 or 1/4 early), and a tempo map is good enough once the
  metronome sounds right, slowed down too. Keep a measured decimal BPM when it fits better than a round
  one. In the plugin: the beat tracker, the measured tempo (a whole BPM only when its grid keeps within
  5 ms of the measured one's), the silence before the music set so the sounds on the beats fall on the
  grid's whole beats (create_song), tempo maps for bands that drift (none in v2), `swap_audio.py
  --retempo`.
- **First block**: no intro → leave at least 2 s before the first block (otherwise a hot start); an
  intro under about 8 s can stay as it is; a long, uneventful intro over about 10 s is better trimmed
  so the first blocks come within about 8 s (move the song earlier, trim before 0, fade in over
  0.5-1 s). The plugin adds a lead-in where the music starts at once (`swap_audio.py --lead-in`) but
  never cuts music on its own: check.py and the build report (`long_intro`) say when the intro is long,
  and the user decides.
- **End**: the level lasts as long as the audio, and the results screen waits for it: end about 3-4 s
  after the last block, with a 2-3 s fade-out. The plugin cuts the silence after the music to 1.5 s
  (as the game's own songs end) and fades a recording that stops mid-sound; `upgrade_song.py --tail`
  does the same for older songs. The ranking criteria ask more than 2 s after the last thing to hit
  and less than 15 s after the last object or light.
- **Volume**: the wiki measures the chorus's RMS over 15-20 s (Audacity's Contrast) and aims at
  -8.5 to -9.5 dB (never quieter than -11, never louder than -8.5), so the cut sounds stay audible
  and going from song to song stays pleasant; a compressor only when loud and
  soft parts differ a lot; a limiter at -0.1 dB (equal gain on both channels, no make-up gain, never
  above 0 dB). **The plugin differs here on purpose** (the user's choice, made with the wiki's range
  in view): it sets songs to -6 LUFS, the level at which the game plays a custom song as loud as its
  own songs (it turns every custom song down 5 dB), which measures about -7 to -8 dB by the wiki's
  method, louder than its range, and lets peaks reach +3 dBTP (no clipping in the game, which decodes
  in floating point, but other players and editors may clip). Keep it unless the user asks for
  another level.
- **Cutting a song shorter**: cut between near-identical passages (instrumental ones are easiest), on
  the beat, with a short constant-gain cross-fade, the two parts lined up to the sample.
- **Export**: `song.ogg` (BeatSaver stores it as `.egg`), quality 6-9 for good sources, 3-5 for poor
  ones (more only makes a poor source's file bigger); under about 14 MB; the same BPM in every level,
  no per-level offset. Files from online OGG converters can be refused by the game; an export from a
  proper encoder is safe (the plugin writes Ogg Vorbis through libsndfile). The plugin encodes new
  songs at about quality 7 whatever the source (for a poor source that costs size, not sound) and
  re-encodes an existing `song.egg` at about 9 (a second lossy generation at high quality loses the
  least).

## Lights ([basic](https://bsmg.wiki/mapping/basic-lighting.html), [intermediate](https://bsmg.wiki/mapping/intermediate-lighting.html), [advanced](https://bsmg.wiki/mapping/advanced-lighting.html) lighting, [lighting defaults](https://bsmg.wiki/mapping/lighting-defaults.html))

Every map needs lights; plain hand-made lights are hard to get badly wrong, while lights that only copy
the blocks (a *lightmap*) are the one thing the wiki warns of besides no lights at all; the automatic
light programs it names (they work from the blocks, the pacing and the emphasis) never express a song as
well as simple hand-made lights. The plugin's lights are automatic too, so they are built the way a
person lights: each light follows one part of the music, never the blocks. Check lights in the game or
an accurate viewer: editor previews are not realistic. The player option "No Flicker" (on by default
below Expert+) cuts strobes and ring spins.

- **Follow the music, consistently**: tie each light type to an instrument and keep it (for example
  the centre/track lights to the kick or bass, the lasers to the melody and the voice, in different
  colours, the ring lights to the drums or cymbals, the ring zoom to a synth). Laser speed follows a
  real property (slow for long or high notes, fast for short ones, 0 for staccato hits), never at
  random; speeds run from 0 (still) to 20 and scale evenly (2 is twice as fast as 1; the back top
  lasers never move), and an event repeating the current speed jumps the lasers to new random
  positions (on every snare, say). Keep the two side lasers apart most of the time and in sync only
  for emphasis. Offs matter as much as ons: consistent per instrument (off-beat sounds about 1/16
  shorter; different instruments, above all different drums, can take different off timings to stay
  apart), never exactly halfway between regular ons (that looks like an accidental strobe).
- **Contrast** makes the impact: one dominant colour with the other as accents, swapped at big moments
  and between parts (verse ↔ chorus); a short blackout before a key moment (or total blackouts
  after a drop has hit, even while the music goes on); a different style per section (every sound lit
  in the verse, only the key hits at the drop). Constant strobing flattens.
- **Strobes** can trigger seizures: stay at 1/16 or slower, use on/off strobes sparingly, and put a
  warning in the map's description and the Info.dat warning field when lights flash hard; strobes
  look different by tempo and by headset frame rate. A flash starts about 37% brighter than On and
  settles to it, and an On during a flash cuts it short: alternating Flash and On pulses (about 1/4
  apart a glow, 1/16 a hum), while On/Off and Flash/Off are true strobes (Flash/Off the harder). Boost
  switches between the two colour pairs at once, with no fade or flash. Ring spins turn the inner and
  outer rings together, ring zoom moves the inner ones. Fast ring spins (spin events strobed 1/64 apart
  or finer, finer still below 100 BPM) look random and are heavy for the game: where the rings reach
  behind the player start them about half a beat before the moment, where they start in front on the
  moment itself; a single spin event usually stops one; leave about two quiet beats before and after.
- **Light groups** (format v3/v4, Weave and later environments): events reach groups of elements, all
  at once or one after another (chunks, filters, waves); rotations ease from the previous value; a later
  event box on a group cancels the earlier one from then on; give every group a starting value at beat
  0; keep brightness well under about 4 (the official advice keeps 1.0 as the normal top); no endless
  one-way spins (they bring on motion sickness: let sways swing back); rotation spreads under 360°; a
  lane's distribution leaves its first event alone unless set to affect the first. The official
  editor's older lighting (v2) has static and fade events at levels 0-120 (100 = a classic On).
- **Environments differ** ([The Guide to the Group Lighting
  System](https://bsmg.wiki/mapping/basic-lighting.html), linked there): grids of lights are numbered in
  a snake order; some elements start aimed at the player or over the track (the Weave side squares, the
  Fall Out Boy projectors: aim them away first or leave them dark); some start hidden or at zero size
  (the Cube's cubes, many Prism and Coldplay elements: they need their scale set before colour shows);
  some parts keep a fixed colour (fire, logos, Timbaland's text, Prodigy's float pillars) and some are
  mode switches (Queen silhouettes, Metallica pillars, Daft Punk text): leave them at their defaults;
  big elements can sit in the player's view (Linkin Park 2.0 arcs, the Rolling Stones heart). Each newer
  environment has a natural home for the voice (a chevron with a mask, the Weeknd centre ring, the
  Monstercat head, the Hip Hop boombox) and the guide suggests where instruments fit (strings on Rock
  Mixtape's strings, hard hits on Queen's distant circular lasers, mood on blurred top circles,
  percussion on platform lanes). Basic events that are not lights in an environment (rain, modes,
  characters, tower heights) must not be written. Older environments have quirks too: some show the
  other colour than the event asks (Dragons' side lights, FitBeat's ring lasers), Panic's ring
  lights are far brighter, Timbaland's name on the sides never goes dark, K/DA's right lasers light the
  arrows' centres; Fall Out Boy's fire is always orange whatever the event's colour, Lizzo's rainbow
  lights show only white or their own colour, Britney's lasers (made spotlights by FloatFX) are cut off
  where they meet objects and squish unless their FloatFX falls with their colour, Coldplay's 3D noise
  brings colours outside the palette; some logos and texts show only with a keyword in the game's code
  (Linkin Park 2.0's logos, Daft Punk's helmet text, an artist's logo in place of Hip Hop's boombox).
- **Colours**: set the environment by its Info.dat name, one that fits the level's mode: Glass Desert,
  the only 360° environment, is for 360° and 90° levels only, never Standard or One Saber (Origins
  shares nearly all its colours). A custom colour scheme keeps warm or aggressive
  colours on the left (red side) and cool or soft ones on the right, enough contrast between the hands'
  blocks, and walls distinct from both (some official schemes break this on purpose). Overrides go per
  difficulty (through SongCore they need the player's custom song colours option, and a colour block
  for the whole song may not work: set it per level); a scheme index of -1 keeps the environment's own
  colours. In the plugin: `look.py`, `references/environment-colors.json`, `song-look.md`.

**Where the plugin stands** (`lightshow.py`): per environment from its real layout
(`environment-lights.json`), every light tied to one part of the music and never to the blocks: the
centre or track lights to the kick and the bass, the rings and other shapes to the drums, the back
lasers to the snare (the strong hits on the beat), the left lasers to the voice and the right ones to
the instruments' melody (where nobody sings the left lasers take the melody; the parts come from the
separated voice, drums, bass and other instruments, else from the mixed song's bands). A light comes on
where its sound starts and fades in its part's time (off the beat a sixteenth sooner, never exactly
halfway to the next), a held note holds and fades, a note sung on glides; no light is struck again
within a quarter beat. Laser speed follows the notes (long or high slow, short fast, staccato and
closed hi-hats still) and is set only where it changes. Sections by loudness each have a dominant colour
with the other as the accent, swapped between parts and every eight bars of a long loud one; a calm part
lights only its strong sounds, a loud one nearly all, a peak its key sounds, brighter. Before a drop or a
big entrance the lasers wind up and every light goes dark for one beat (only dim while a bomb is in view),
then the lights strike from the back to the front a sixteenth apart, white where the environment has it,
with a ring spin and zoom; the final hit flashes every light, which then fade out. Each newer
environment's `care` (from the group-lighting guide) keeps the elements aimed at the player or over the
track, the zero-size ones and those with a fixed colour or filling the view dark and still, gives the
voice its home element (white where it suits), and every group a starting value at beat 0; sways swing
back. It never picks Glass Desert (360° and 90° levels only). Not done: ring spins started early where
the rings reach behind the player (about half a beat for fast spins), and the lighting guides' tricks:
laser spins (still lasers lit in turn, each going dark as the next comes on), lasers doing double
duty for two instruments (each in its own colour and style), drumrolls of short staggered strobes of
still lasers, inner rings that "sing" the melody with ring zooms strobed by its pitch, and laser
spins that wind up or down (their interval shrinking or growing with the sound).

## The files ([map format](https://bsmg.wiki/mapping/map-format.html): [Info](https://bsmg.wiki/mapping/map-format/info.html), [audio](https://bsmg.wiki/mapping/map-format/audio.html), [beatmap](https://bsmg.wiki/mapping/map-format/beatmap.html), [lightshow](https://bsmg.wiki/mapping/map-format/lightshow.html))

- **Schemas**: v2 (long `_` names), v3 (short keys, game 1.20), v4 (1.34.5: objects point into shared
  data arrays; lights in their own lightshow file; 4.1.0 in 1.40 adds NJS events and drops spawn
  rotations). The game reads the older ones through a compatibility layer; new features and fixes
  come only in the newest, but mods and tools lag behind (the plugin writes the newest format the installed game reads; `--format` for another).
  Any file name works except `Info.dat`. Keep blocks, bombs, walls and events sorted by beat
  (unsorted blocks spawn stacks wrongly, unsorted events break a level) and on common precisions (no
  floating-point leftovers). Write every field: omitted values fall back to defaults in the
  game, but Quest players with some mods load them wrongly and BeatLeader tags such maps. In v4, the
  colorNotes, bombNotes and obstacles arrays must all be there (even empty) for the song list's counts.
- **Info.dat**: title, subtitle, artist; files relative to it; a cover (png, jpg or jpeg) that is
  square, at least 256 px and best no more than 512 px; the song list's preview (start and length); BPM;
  v4 stores the song's duration (the unmodded game shows the length from it), the audio's loudness
  (`lufs`) and a preview file; the old song time offset and shuffle are deprecated (always 0); the
  environment by name, per level by index; colour schemes must define all seven colours (both sabers,
  walls, two lights, two boost lights) or the game shows empty colours; 4.0.1 overrides block and light
  colours separately; a scheme index of -1 keeps the environment's own. A v2 or v3 level carries its own
  lights (a lightshow file named for it is ignored). Levels are sorted by rank (Easy 1, Normal 3, Hard
  5, Expert 7, Expert+ 9) and each has its NJS and spawn offset. Characteristics: Standard, NoArrows,
  OneSaber, 360Degree, 90Degree, Legacy (Lightshow and Lawless need SongCore). A level listed whose file
  is missing, or a deleted level still listed, keeps the whole map from loading. Custom level names may
  not show on every headset. Metadata (and editor bookmarks) in non-Latin scripts, kaomoji or even
  accented letters is not fully supported everywhere (BeatSaver among them): keep a plain Latin title
  and artist (the user's library uses transliterated names).
- **Audio file** (BPMInfo.dat, AudioData.dat): the sample count and rate, BPM regions (the tempo map: in
  v4 they alone carry tempo changes) and loudness data.
- **Blocks**: beat, lane 0-3 (from the left), row 0-2 (from the bottom), colour 0 left / 1 right,
  direction 0 up, 1 down, 2 left, 3 right, 4 up-left, 5 up-right, 6 down-left, 7 down-right, 8 dot, and
  an angle offset (counter-clockwise degrees; the ranking criteria allow it only on dots, in steps of
  45). The game lines up stacks and slanted windows along the swing by itself (their angle offset is
  then ignored). Bombs: beat, lane, row. Walls: beat, duration, lane, row, width, height (1-5); the old
  full wall = row 0 height 5, crouch = row 2 height 3; never a negative duration, width or height
  (unstable).
- **Arcs**: head and tail (beat, spot, direction) with control strengths; the mid-anchor curls only when
  head and tail share a lane and their directions match or oppose; a direction of 8 means no curve at
  that end. An arc ending on a block changes that block's scoring. **Chains**: head and tail, slice
  count (the head counts) and squish (a squish of 0 crashes the game, over 1 runs the chain past its
  end; the plugin writes 1); a slice count of 1 leaves no links but still changes the head's look and
  scoring. A dot head still cuts down.
- **NJS events** (4.1.0): `njsEvents` [{b, i}] + `njsEventData` [{p, e, d}]: d relative to the base NJS,
  p keeps the previous value, e an easing from the shared table (-1 none, 0 linear, 1-3 quad, ... 30,
  100-102 the game's own). Lowering keeps the jump distance, raising keeps the reaction time.
- **Lights**: basic events (types 0-4, 6, 7, 10, 11 lights; 8, 9 ring triggers; 12, 13 laser speeds;
  16-19 values; 40-43 keyword lanes; 5, 14, 15, 100 deprecated; type 10 was a tempo change before game
  1.18, so older games read a newer map's type 10 as one, and 14/15 were the Custom Platforms mod's
  light lanes, so old maps using them can now turn the lanes) with values 0 off, 1-4 the secondary
  colour, 5-8 the primary, 9-12 white (static; flash: bright, then back; fade: bright, then dark;
  transition: from the current state) and a brightness float (0 is off); colour boost events;
  light-group event boxes (colour, rotation, translation, FloatFX) with index filters (chunks, sections
  or step and offset, reverse, random, limit) and beat and value distributions (wave or step, easings;
  group colours 0 primary, 1 secondary, 2 white; strobes since format 3.3 with a frequency, an off
  brightness and a fade; rotations automatic, clockwise or counter-clockwise, with extra full turns; a
  limit on the share of the filtered elements reached, which can apply to the durations and
  distributions too; random order by a seed). `useNormalEventsAsCompatibleEvents` false switches every
  light off when the player forces another environment (the official editor does that for group-light
  environments, as group lights do not carry over); the plugin writes true, so its basic events still
  light another environment.

## More from the guides the wiki links

- **Representation = differentiation + translation** (GalaxyMaster): map different things differently
  and alike things alike, at every scale (single sounds with multi-note hits, dots and doubles; then
  positions, angles, rotation, arm circles, momentum, curvature, consistently; then pattern and rhythm
  choice); and carry an aspect of the song into the movement, by logic (a rising melody climbs the grid)
  or by feel (a section as jumps, as bomb resets, as leans). Translate the song's focus, not everything
  at once (each tool weakens as more are used). When the song does something unexpected (a break in the
  repetition, a unique sound, a new section), the level must change with it: get those moments right.
  Emphasis is relative and grows out of good representation; identity goes beyond the song (a theme, a
  bold rhythm choice, a hidden element brought out) so players remember the level when they hear the song.
- **Difficulty** (GalaxyMaster): difficulty limits the audience and is never the goal, only an
  allowance; choose it from the whole song. Reading difficulty (hidden timings, unclear hit order or
  parity) is a flaw at every level. Precision difficulty (bomb squeezes, bad-cut layouts, very wide
  swings, very high NJS) is artificial and mostly negative; awkwardness (handclaps, face punches, arm
  tangles) is bad; unnatural movement (long leans, held palm-up, big rotations against the setup) only
  with a clear purpose. The best difficulty is **physical intensity**: faster and bigger natural
  movement (well set-up rotations, larger circles, more repositioning). Fast static patterns can lose
  the feel of the rhythm.
- **Timing modes** (GalaxyMaster): *intended rhythm* by default (the simplified rhythm the performer
  meant); *intervals* for free-time passages (match the gaps between sounds); *direct* only for isolated
  sounds. For singing, map syllables, not words, on the start of the vowel, snapped to the intended rhythm;
  vaguely sung syllables are optional; consonants only when rhythmic.
- **Spacing as a speed signal** (GalaxyMaster): small spacing for fast passages, large for slow ones; a
  speed-up gets large spacing before it and small at the change; a pause reads small → large → small. A
  sudden jump in spacing makes players hit late, a sudden drop early: keep it consistent.
- **Setup and context**: the physical setup (angle, lean, hand position, momentum) just before a hit,
  and what the level has taught so far (angles, walls, resets, bombs, speed). Context can excuse a
  missing setup (a 135° turn in a tech level, never in a linear speed level). Setup works backwards
  too: change the patterns before a planned one so they lead into it; its tools are predictable
  handedness (also to force a parity), rotations for an angle, spacing for a position, clear hand
  positions and bombs that make a motion natural. Establish the context early and keep it: how strong
  the rotations are against the music, the body moves, the sideways repositioning, what bombs do
  (look, hold, reset), how big the apex gets; bring in an unusual or risky pattern early and clearly
  (a gimmick level needs that most).
- **Momentum mapping**: arm circles and rotations keep turning one way until a natural limit, then swing
  back like a pendulum; they play best slow (about 150 eBPM at most; faster they turn linear).
  Increase a lean on a forehand and decrease it on a backhand. (Kansas' flow glossary defines the terms:
  wrist rotation from the neutral hold, the right palm turned about 45° from facing the floor; angle
  change from the end of one swing to the start of the next; curvature positive, negative or linear.)
- **One Saber** (GalaxyMaster): clutter matters less (a lower NJS works), use the whole grid, bigger
  rotations read fine, bombs need not think of another hand; show speed changes with controlled spacing
  and position.
- **Swing feel** (Sykes): in a swung song the off-beat sixteenths come late; mapped on a straight grid
  it feels off. The old `_shuffle` fields are deprecated: place the blocks on the swung times themselves.
  The plugin knows straight and triplet feels (`placement.beat_division`); a swing between the two lands
  on the nearer one.

## Judging, testing and publishing ([how to testplay](https://bsmg.wiki/mapping/how-to-testplay.html), [mapping index](https://bsmg.wiki/mapping/), [ranking guide](https://bsmg.wiki/ranking-guide.html))

- **Order of what matters** when reviewing a level (the wiki's testplay order; use it for your own
  review, for ranking check.py's findings and in reports to the user): 1 timing (on the sound, the audio
  set up, no hot start), 2 over-mapping, 3 dangerous patterns (handclaps, face punchers, too-fast walls,
  three-wide dodge walls), 4 vision blocks (blocks hidden behind walls too), 5 parity breaks,
  6 representation, emphasis and consistency (alike sounds alike; a single, a double and a stack told
  apart at a glance; parts not too far apart in style), 7 unfair patterns (too-fast dodges, too-long
  crouches, bombs too close, hitbox abuse and other bad-cut traps), 8 difficulty spikes, 9 awkward
  patterns (odd angles, badly set-up inward swings, triangles), 10 enjoyment. Judge the level, not its
  maker; respect its identity and the mapper's audience; explain why; with many objective problems
  (timing, handclaps) start there and leave the finer points; weigh the pros and cons of each change
  against the level's aims; a personal dislike (of sliders, say) is no fault; don't nitpick.
- **Play once**: first impressions matter; repeats build muscle memory and hide problems. Ask the user
  to play a new level once in practice mode (practice and party mode make no stray leaderboard for an
  unfinished map) and say what felt off; a part that feels dangerous is let pass, never forced.
  Low-skill players' feedback on Easy and Normal is worth the most. With the BeatLeader mod a practice
  play can be saved as a replay (`UserData/BeatLeader/Replays`) and watched in ArcViewer: slowed down,
  rewound, from any angle, with the missed blocks shown; a level above the player's skill can be
  tested with the song slowed down. The CustomWIPLevels folder and Ctrl+R (reload) need SongCore, and
  one map in both folders at once causes trouble.
- **Scoring**: up to 115 per block: 70 for a 100° approach, 30 for a 60° follow-through, 15 for cutting
  through the centre; a miss scores 0 and breaks the combo. The combo multiplier climbs 1x, 2x, 4x,
  8x and halves at every break: a miss, a wrong direction or saber, a bomb, the head in a wall.
  Hitboxes are much larger than the blocks (mostly sideways and toward the player). Leave room for
  full swings in and out. Modifiers must not break a level: No Arrows turns every block into a dot,
  the speed modifiers (85%, 120%, 150%) scale the NJS, Pro Mode makes the hitboxes match the blocks,
  Small Notes halves the blocks, Strict Angles narrows a good cut's angle, Disappearing Arrows takes
  the arrows away as blocks come near and Ghost Notes hides the blocks too; One Saber hides the left
  saber unless the player is set left-handed.
- **Publishing** (BeatSaver): only finished, play-tested maps; a map must be declared **AI-assisted**
  when a program made it (maps from this plugin are; if uploaded as human-made they are deleted), and
  auto-generated maps are hidden from default search and never curated. BeatSaver refuses objects before
  0 or after the audio ends, files over about 15 MB, unsupported characters in the metadata, extra files
  (editor files such as autosaves and bookmarks mean nothing to the game; a map has at least four:
  Info.dat, a level, the song, the cover), files in a subfolder of the zip, and an Info.dat naming a
  missing file. Its name and description are searched (song, artist; mod tags such as "(OneSaber)" go in
  the name; a playthrough video helps); an upload starts unpublished; a new version means recalling the
  map first (it keeps its key, the leaderboards start over). Never needed for the user's own library
  (songs go straight into CustomLevels; the wiki adds that auto-generated maps need no upload to be
  played). A game update can clear the custom songs folder: keep a copy of the songs outside the game.
- **Metadata** (the Beat Saber Metadata Guide the wiki links, for published maps): the title in
  songName, tags in brackets in songSubName ("(Short Ver.)", "(Extended Ver.)", "(X Remix)", "(ft. Y)"),
  feat./ft. always in songSubName, the artist's own separators kept, Latin letters only (an official
  translation or a transliteration). The user's own remix naming ("<title> (Beat Saber Remix)") is the
  user's choice: ask before changing how songs in the library are named.

## The ranking criteria ([ScoreSaber](https://wiki.scoresaber.com/ranking/criteria/mapping-criteria.html), and BeatLeader's quality guidelines)

Generated levels are never ranked (they are auto-generated), but the criteria are the community's
clearest hard limits, so the generator keeps to the safety ones and check.py tests them:
- **Blocks**: no mismaps; blocks of one hand in one swing never side by side across the swing, each
  leading into the next, at most 45° apart; nothing in the other hand's pre-cut path, nor in its
  follow-through unless at the same time or with time to clear; arrows with no angle offset, dots in
  steps of 45° (a dot counts as its most direct direction, multi-note hits aside); no swing through the
  bad-cut side of a same-hand block in the same swing; no blocks inside or fully hidden by walls; no
  swing-speed change inside one swing; nothing much faster than the rest of the level without a
  reason. Sliders: one precision, at most one change of direction, of 45° at most, moving at the
  level's swing speed or the sound's.
- **Walls**: never forcing damage or the outer lanes, inside the grid only full or crouch height and
  never sticking out of it, at least 15 ms when the player must move, positive sizes (no thin, fake or
  fast walls). **Bombs**: not in a swing's path, never forcing
  a saber out of the grid, lit, not inside or hidden by walls, 20 ms apart on one spot. **Arcs**: on a
  block at both ends, no other same-hand block under an active arc, at most five active per hand,
  following the arrow, on the first (incoming) or last (outgoing) block of a multi-note hit, never
  misleading (ending early, or curving through the other hand's block); on a dot an arc follows the
  parity (or has no curve); control strengths 0.1-1.5; the level must stay rankable with its arcs
  taken away.
- **Guidelines** (they may be broken with a reason): resets get enough time for the level; the two
  hands' wind-ups never cross, nor their follow-throughs; vision blocks only where the hidden block's
  spot (and its direction, unless a dot) can be worked out; a multi-note hit looks like one swing and
  its dots read consistently; walls, bombs and arcs stand for something in the music (bombs may also
  show a reset); and (BeatLeader) the patterns' intensity, one against another, follows the music.
- **Timing**: the right BPM, every block on a distinct sound, a slider's first block on its sound, no
  rhythmic over-mapping. **Edges**: at least 1.5 s before the first thing to hit or dodge, more than 2 s
  after the last, under 15 s after the last object or light. Lights that follow the music wherever there
  are objects (fitting automatic lights are allowed). Custom difficulty names progressive and at most
  30 characters. Real music with structure, over 20 s of audio, no long added silence. One NJS
  throughout (so no NJS events), no chains and no v4 files in ScoreSaber-ranked maps, which also stay
  under 350 BPM sustained and 10 minutes, with limits on bursts.
- **Difficulty spread** (in swings per second): every step down about 10-40% fewer; the lowest level
  under about 3.2 SPS for songs under two minutes, under about 4.2 up to four minutes; from four to six
  minutes a lower level is needed only when the top is 5.2 SPS or more, from six none; going down,
  complexity, peak length and spacing never grow; at most five levels per set.
- **How a map gets ranked**: ScoreSaber's team ranks in monthly batches and rates stars with a private
  formula; BeatLeader nominates from players' votes (its quality team), rates how hard a map is to
  pass, to score well on and in tech, qualifies it for at least a week and ranks on Fridays. Grades:
  SS from 90%, S 80, A 65, B 50, C 35, D 20, E below.

## The official documentation and the official levels

- **Beat Games' own editor documentation** ([beatsaber.com/documentation](https://beatsaber.com/documentation),
  linked from the wiki) uses the same words (block, dot block, lanes and rows, wall, arc, chain with
  links), chooses the environment *before* lighting (light work does not carry over), treats grid
  drift as the classic sync fault (re-align or split tempo regions), keeps brightness 1.0 as the normal
  top (the plugin's 1.2 only on short peaks), starts every light group with a value at beat 0 and fades
  strobes out rather than stopping them hard.
- **The official levels** (officialMECH's analysis of every OST and DLC level, linked from the wiki;
  the plugin's own measurements in `difficulty-rules.md` agree): blocks per second, median (p10-p90):
  Easy 1.35 (1.07-1.69), Normal 2.09 (1.70-2.59), Hard 3.11 (2.49-3.85), Expert 4.24 (3.41-5.36),
  Expert+ 4.90 (4.13-6.29). NJS: Easy, Normal and Hard 10, Expert about 12-15, Expert+ about 16-20;
  spawn offsets near 0. Walls in nearly every level (Easy too), arcs in about 60% of levels, chains in
  about half, bombs in under half; NJS events in a few levels of a few packs. Official levels sometimes
  break the wiki (leans with blocks on Easy, crouches under 3 s apart): the generator follows the wiki.
- **Tools** the wiki recommends: ArcViewer (an accurate 3D viewer: the plugin's preview is built to
  match it), GalaxyMaster's parity checker (follows parity through the level instead of trusting each
  arrow) and the Map Check tool (dozens of checks for ranking, curation and beginners): check.py
  covers their main checks.

## The tutorial videos the wiki recommends (their lessons beyond the pages)

Helen Carnate's MMA2 start, Cyrix's patterns to avoid, Fruhead's beginner series (setup, audio,
editor, patterns, parity and flow, lights, testing), Atlas Rhythm's ChroMapper series, the official
v3 lighting overview, the parity and NJS animations, the sync, variable-BPM, cross-fade and warping
videos, the Tempora timing tool and pishifat's videos on fun, variety, expectations and spacing
(linked from the [mapping index](https://bsmg.wiki/mapping/) and its pages). What they add:

- **Sync first**: the grid must sit on the music at the start, the middle and the end; keep the BPM's
  decimals (rounding drifts the grid); tiny errors add up, so re-align or split a tempo region where
  drift becomes audible; find the beat by ear (the eye catches anticipations as the beat). About 2 s of
  real silence before the first mapped sound.
- **Players**: arm players (most newer players) and wrist players; whatever a wrist player can hit an
  arm player can, not the other way round, so the higher levels must be comfortable for wrist players.
  Per direction: the right hand's down and left (inward) are forehands, up and right backhands; the
  left hand's down and right are forehands, up and left backhands; a diagonal whose two halves agree
  belongs to that side, the others go either way (what leads in decides).
- **Flow**: the safest next swing reverses the last; at least 135° between a hand's swings; a turn from
  vertical to horizontal makes a wrist player rotate (fine on Easy and Normal, give three beats or more
  higher up); enter and leave horizontals through diagonals; a triangle leaves the hand upside down, so
  give it a way out before a fast up-down part. Double directionals: under 2 beats awkward, 3 better,
  4-5 safe (more at high BPM). Flow comes first, before consistency and before following one instrument
  (after a big hit to one side, the next resolves back the other way).
- **Emphasis ladder**: a dot (a tap) < an arrow (a full swing) < a double < three or more blocks at once;
  a big hit on a small sound is over-emphasis; save the biggest for where the song grows.
- **Walls and bombs**: alternating dodge walls about 2 beats apart (1 beat is hard, 1.5 the minimum, more
  at high BPM); several short crouches beat one long one; walls are not see-through; never a 50/50
  choice between walls; bombs never about half of what is placed. A handclap is fixed by moving one block
  a row (the same move, safe, and it scores better). Dot streams play badly: map every other sound instead
  and give a block an arrow whenever it can have one. 90° changes at speed play like a double directional.
- **Stats to look at**: red/blue balance about 0.95-1.05; vision-block share ideally 0 and under 5%; rows
  of a normal level about top under 10%, middle under 35%, bottom 60-80%; and each section's density, not
  only the average (buff or nerf sections so a level stays even).
- **Lights**: one light group per instrument; the event fits the sound (quick soft hits a fade then off,
  heavy hits a flash then off, the final hit a flash then a fade); ring spins a touch early where the
  rings are behind the player; calm build-ups with fades and still lasers, speed rising with the music.
- **Variety and expectations** (pishifat): prominent sounds keep one treatment all song; variations go
  on weaker sounds, regularly (A A' A A'), never once at random; sections contrast clearly (density,
  doubles, figure size, arcs, walls); a break or pre-drop stop gets stillness or symmetry and the drop
  brings the movement back; a build-up grows the figure the drop then uses; movement size follows the
  sound's strength (most hits small and comfortable, the big ones kept for strong sounds; build-ups widen
  step by step).
- **Testing**: play new levels in practice mode (or from CustomWIPLevels); after changes, Ctrl+R in the
  main menu reloads the songs; let others test (mappers go blind to their own levels).

## How the plugin applies this

| The wiki says | In the plugin |
|---|---|
| Every block on a sound; snap to the intended rhythm; syllables on vowel starts | placement.py, align.py, fix_timing.py; check.py's timing checks |
| Parity, 135-180° turns, comfortable directions, no handclaps, no hitbox abuse, no vision blocks | flow and figure rules (how-levels-are-built.md); check.py, fix_cubes.py |
| Multi-note hits by intensity; none on Easy; stacks and 2-long sliders on Normal and Hard | multihits.py, check.py; fix_wiki.py mends older levels (also bombs on one spot, flash and fake walls, turned blocks) |
| Downmapping: ~20% fewer per step, lower levels bottom row and cardinal | ladder.py, difficulty-rules.md, placement's per-level rules |
| Walls after their sound, crouches spaced and short, Easy/Normal walls apart from blocks | music_walls.py, idle_walls.py, check.py |
| Bombs with one clear job, lit, room around blocks | elements.make_bombs, sabers.py, check.py (saber paths, 20 ms) |
| Jump settings by difficulty: reaction time 1200 ms at most, JD 24-30 m, HJD by the game's own rule | bsmap.reaction_in_range and offset_for_reaction, difficulty-rules.md |
| NJS events only with a purpose, within 25%, smooth | njs_events.py, check.py, the preview |
| 2 s lead-in, short ending, no music cut unasked | create_song's audio prep, swap_audio.py --lead-in, upgrade_song.py --tail, fix_walls.py (a wall in the first 1.5 s), check.py (hot start, outro, long intro) |
| Lights follow the music, per environment, contrast, a blackout before the drop | lightshow.py, environment-lights.json's care (the gaps above) |
| The environment fits the mode: Glass Desert only for 360° and 90° levels | look.py's environment choice; check.py (a problem in a song the plugin made, a note in a mapper's) |
| A square cover, 256-512 px | create_song.py's cover and upgrade_song.py --cover (with Pillow; without it the art stays as it is); check.py's note |
| Files complete and valid | the writers in bsmap.py and elements.py; check.py's format checks |
| Review order: timing, over-mapping, danger, vision, parity, representation... | your review and report (SKILL.md) |
| These standards for every level the user wants held to them, a mapper's too | `--strict` on check.py and the fixers (only when the user asks: a mapper's style otherwise stays) |

**Where the plugin knowingly differs** (each the user's choice or a measured reason; keep these, and
change one only when the user asks): the song's loudness (-6 LUFS, peaks to +3 dBTP: the user's
request to match the game's own songs, kept with the wiki's quieter chorus range in view); Normal
levels keep more of the dance's diagonals than the wiki's "few" (about 15% of their cuts, up to about
20%, where human Normal levels have about 3%, nine in ten under 17%, `corpus-stats.json`: the user's
taste for diagonal sets that dance the song); the user's remix naming; the generated levels' own
moves and looks from the song's video (identity: the wiki welcomes it); levels in the user's library
keep their mapper's style except the faults the user wants fixed (vision blocks, crossed hands in one
row, unreachable blocks).
