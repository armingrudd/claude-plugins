# What everything in a Beat Saber level is called

Use these names with the user, and say what you mean when a word could be read two ways
(players often call any rapid run of cubes a "chain").

## Things in a level

| Name | What it is |
|---|---|
| **Note** (block, cube) | The basic box to cut, red (left saber) or blue (right saber). |
| **Arrow / directional note** | A note with an arrow: cut it in that direction (up, down, left, right or a diagonal). |
| **Dot note** | A note with a dot: cut it from any direction. |
| **Bomb** | A spiky ball: do not touch it with a saber. |
| **Wall** (obstacle) | A see-through red panel: keep your head (and body) out of it; walls make you lean or duck. |
| **Arc** (slider) | A glowing ribbon from one note to a later note of the same color: the saber follows it between the two (no cutting along the way). Fits a held sound. |
| **Chain** (burst slider) | One arrow note followed by a short trail of thin slices, all cut in ONE swing. Fits a sound that starts with a hit and runs on in a flutter: a drum roll, a flam, a hard bass hit, a guitar or violin flourish. |
| **Light show** (lighting events) | The environment's lights and lasers, timed to the music. |

## Patterns (what mappers call groups of notes)

| Name | What it is |
|---|---|
| **Single** | One note at a moment. |
| **Double** | Two notes at the same moment, one per saber. **Same-way double**: both cut in one direction (the strongest feeling when both come down side by side). |
| **Stack / tower / window** | Two or three notes of one color at one moment, cut in one swing (stack: next to each other; tower: three in a line; window: with a gap). |
| **Burst** | A few rapid separate notes one after another (often alternating hands). |
| **Flow arc** | An arc from a cut to that hand's next cut (cut the other way), over singing that goes on or a held instrument note: the saber is carried from one cut to the next instead of stopping. With the other hand still cutting under it, a one-hand arc (like bowing a violin). |
| **Sweep** | A double where both hands cut the same diagonal (or sideways) way side by side: one body movement, like a dance move. |
| **Arced burst** | A burst on ONE hand whose notes are linked by arcs: the saber is carried from cut to cut (the generator uses it for a syllable sung again and again, "to-o-o-o"). |
| **Stream** | A longer run of rapid separate notes, the hands taking turns, often every sixteenth note. |
| **Jump** | A note far from the previous one of that hand: the arm moves across the grid. |
| **Crossover** | A hand reaching to the other side, across the other arm. |
| **Reset** | A hand cutting the same direction twice in a row: it has to come back without cutting in between (a bomb often makes it). |

## Words about play

| Name | What it is |
|---|---|
| **Swing / parity (flow)** | Each hand alternates forehand (down-ish) and backhand (up-ish) cuts; a level "flows" when it never breaks that. |
| **Lanes / rows (grid)** | Four columns and three rows where notes appear. |
| **NJS** (note jump speed) | How fast notes fly toward you. |
| **Reaction time** (offset) | How long a note is visible before you must cut it. |
| **NPS / swings per second** | How busy a level is. |
| **Emphasis** | Matching how strong a hit feels to how strong the sound is (doubles, down cuts, bigger swings for big sounds). |
| **In sync / out of sync** | Cubes arriving exactly with the sounds they are cut to. "Out of sync" (or "offset", "the notes are late"): a whole level or a stretch of it comes early or late against the music; players feel about 30 ms. check.py measures it, `fix_timing.py` re-times it. |
| **Off the beat** | A cube between the beats on a faint sound, on neither the beat nor anything heard clearly: it feels out of time (a clear hit or a sung syllable between the beats is fine). |
