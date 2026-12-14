# What everything in a Beat Saber level is called

Use these names with the user, and say what you mean when a word could be read two ways
(players often call any rapid run of blocks a "chain").

## Things in a level

| Name | What it is |
|---|---|
| **Note** (block, block) | The basic box to cut, red (left saber) or blue (right saber). |
| **Arrow / directional note** | A note with an arrow: cut it in that direction (up, down, left, right or a diagonal). |
| **Dot note** | A note with a dot: cut it from any direction. |
| **Bomb** | A spiky ball: do not touch it with a saber. |
| **Wall** (obstacle) | A see-through red panel: keep your head (and body) out of it; walls make you lean (dodge) or crouch. |
| **Dodge wall** (lean wall) | A wall in a middle lane, or two lanes wide from a side: lean or step out of its way. |
| **Crouch wall** | A wall over the whole width at head height: crouch under it. |
| **Arc** (slider) | A glowing ribbon from one note to a later note of the same color: the saber follows it between the two (no cutting along the way). Fits a held sound. (v3 files call arcs `sliders` and chains `burstSliders`; v4 files call them `arcs` and `chains`; in older mapping talk a *slider* is a quick run of one colour's dot notes cut in one swing.) |
| **Chain** (burst slider) | One arrow note followed by a short trail of thin slices, all cut in ONE swing. Fits a sound that starts with a hit and runs on in a flutter: a drum roll, a flam, a hard bass hit, a guitar or violin flourish. |
| **Lightshow** (lighting events) | The environment's lights and lasers, timed to the music (a v4 song keeps it in one lightshow file for its levels). |
| **Light groups** (group lighting, event box groups) | The newer environments' lights, in groups that light up in waves across their lights and turn; only the v3 and v4 formats have them. |
| **Colour boost** | The second pair of light colours a lightshow switches to for big moments. |
| **Environment** | The scene around the track (`song-look.md`): the older ones are lit by basic light events, the newer ones by light groups too. |
| **Colour scheme** | The colours of each saber's notes, the two light colours and their boost pair, and the walls. |

## Patterns (what mappers call groups of notes)

| Name | What it is |
|---|---|
| **Single** | One note at a moment. |
| **Double** | Two notes at the same moment, one per saber. **Same-way double**: both cut in one direction (the strongest feeling when both come down side by side). |
| **Stack / tower / window** | Two or three notes of one color at one moment, cut in one swing (stack: next to each other; tower: three in a line; window: with a gap). |
| **Burst** | A few rapid separate notes one after another (often alternating hands). |
| **Flow arc** | An arc from a cut to that hand's next cut (cut the other way), over singing that goes on or a held instrument note: the saber is carried from one cut to the next instead of stopping. With the other hand still cutting under it, a one-hand arc (like bowing a violin). |
| **Sweep** | A double where both hands cut the same diagonal (or sideways) way side by side: one body movement, like a dance move. |
| **Arced burst** | A burst on ONE hand whose notes are linked by arcs: the saber is carried from cut to cut (the generator uses it for a syllable sung again and again, "ku-u-u-u"). |
| **Stream** | A longer run of rapid separate notes, the hands taking turns, often every sixteenth note. |
| **Jump** | A note far from the previous one of that hand: the arm moves across the grid. |
| **Crossover** | A hand reaching to the other side, across the other arm. |
| **Reset** | A hand cutting the same direction twice in a row: it has to come back without cutting in between (a bomb often makes it). |
| **Handclap** | Two notes side by side cut toward each other: the hands swing into each other. Avoided. |

## Words about play

| Name | What it is |
|---|---|
| **Swing / parity (flow)** | Each hand alternates forehand (down-ish) and backhand (up-ish) cuts; a level "flows" when it never breaks that. |
| **Lanes / rows (grid)** | Four columns and three rows where notes appear. |
| **NJS** (note jump speed) | How fast notes fly toward you. |
| **Reaction time** (RT), **jump distance** (JD), **offset** | How long a note is visible before you must cut it, and how far away it appears; the level's NJS and offset (start beat offset) set them. |
| **Vision block** | A note, bomb or wall right in front of the eyes that hides what comes after it. |
| **NPS / swings per second** | How busy a level is. |
| **Emphasis** | Matching how strong a hit feels to how strong the sound is (doubles, down cuts, bigger swings for big sounds). |
| **In sync / out of sync** | Blocks arriving exactly with the sounds they are cut to. "Out of sync" (or "offset", "the notes are late"): a whole level or a stretch of it comes early or late against the music; players feel about 30 ms. check.py measures it, `fix_timing.py` re-times it. |
| **Off the beat** | A block between the beats on a faint sound, on neither the beat nor anything heard clearly: it feels out of time (a clear hit or a sung syllable between the beats is fine). |

## A song's levels

| Name | What it is |
|---|---|
| **Level** (difficulty) | One playable chart of a song: Easy, Normal, Hard, Expert or Expert+. A *map* (beatmap) is the song with all its levels. |
| **Difficulty spread** (ladder) | How a song's levels step up from Easy to Expert+; the tools here call it the ladder (`ladder.py` evens it out). |
| **Difficulty label** | A level's own name in the song list, shown instead of the difficulty's. |
| **Characteristic** (mode) | Standard (two sabers), One Saber, No Arrows, 360° and 90° in the game; mods add more (Lawless, Lightshow). The generator makes Standard levels and, when asked, One Saber ones. |
| **Lead-in** | The quiet before the music and the first block, so nothing comes at once when the song starts. |
| **Outro** (tail) | The end of the song after its last block; a *quiet tail* is silence or an unheard fade after the last sound. |
