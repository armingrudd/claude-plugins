# What makes Beat Saber levels fun: research + what the data shows

Three sources, used together by the generator:
1. **Mapping guides and ranking criteria** (summarised below, with links).
2. **The official Beat Games maps** (138 built-in and DLC songs, 689 levels), read on
   the player's own PC for study; only aggregate numbers are kept, no map content.
3. **Player ratings** of custom maps on BeatSaver (upvote share), compared with each
   map's measured features.

## 1. Guides and criteria

The full set of the BSMG wiki's standards, the base of the plugin, is in `mapping-wiki.md`; this part
is the short summary the generator was first built on.

Sources: BSMG mapping wiki ([basic](https://bsmg.wiki/mapping/basic-mapping.html),
[intermediate](https://bsmg.wiki/mapping/intermediate-mapping.html),
[downmapping](https://bsmg.wiki/mapping/downmapping.html),
[glossary](https://bsmg.wiki/mapping/glossary.html)), ScoreSaber ranking
([mapping criteria](https://wiki.scoresaber.com/ranking/criteria/mapping-criteria.html),
[difficulty spread](https://wiki.scoresaber.com/ranking/criteria/difficulty-spread-requirements.html),
[QAT guidelines](https://wiki.scoresaber.com/ranking/qat-guidelines.html)), a Beat Games
designer interview ([PlayStation Blog, 2019](https://blog.playstation.com/2019/06/27/how-the-beat-saber-devs-make-their-game-feel-so-fun/))
and [Road to VR on Beat Saber's motion design](https://roadtovr.com/beat-saber-instructed-motion-until-you-fall-inside-xr-design/).

- **It's a motion game.** Wide, flowing swings feel powerful; a cut scores most for a full
  swing before and after the hit, so patterns that allow full swings feel and score better.
- **Flow (parity):** each hand alternates forehand/backhand. Resets only with intent
  (a bottom bomb reset about 2/3-3/4 of the way to the next note), never ambiguous.
- **Turns:** a hand's next cut should turn about 135-180°; 90° needs time; 0-45° is a reset.
  (The official maps bend this more than the guides say, see below.)
- **Never:** handclaps (both hands swinging inward toward the middle at one height; one high and
  one low, two rows apart, the arms pass each other: human dance maps use that arm cross), a
  note in the other hand's swing path, notes hidden by walls, bomb spam.
- **Readability:** face-height notes in the middle lanes block the view; top-row notes
  are rare on Easy/Normal; walls must not hide notes. NJS about 10 (Easy/Normal) to
  16-18 (Expert+); reaction 750-1200 ms on lower levels, 500-600 ms on Expert+.
- **Emphasis follows the music:** stronger sounds get stronger patterns (single < stack <
  window < tower; wider spacing, bigger rotations, two-hand hits). Over-use tires.
  The same sound gets the same pattern; repeated sections get similar mapping.
- **Difficulty is more about patterns than rhythm.** Each step down cuts swings per
  second 10-40% and simplifies patterns; Easy keeps red left / blue right, bottom rows,
  straight directions, no crossovers.
- **Arcs** only for held sounds; **chains** for quick bursts.

## 2. Official maps vs custom maps (medians)

Official: 689 levels of 138 songs. Custom: 137 levels of 51 songs.

| | Easy | Normal | Hard | Expert | Expert+ |
|---|---|---|---|---|---|
| Swings/s official · custom | 1.34 · 1.42 | 2.13 · 2.13 | 3.17 · 3.00 | 4.31 · 3.73 | 4.98 · 4.29 |
| Note speed (NJS) official | 10 | 10 | 10 | 14 | 17 |
| Reaction time official | 1.33 s | 1.29 s | 1.28 s | 0.93 s | 0.71 s |
| Two-hand hits official · custom | 18% · 20% | 15% · 25% | 12% · 24% | 11% · 25% | 12% · 25% |
| …both hands the same way (official) | 92% | 85% | 68% | 57% | 44% |
| …both straight down (official) | 55% | 49% | 33% | 23% | 13% |
| …on whole beats (official) | 99% | 96% | 91% | 88% | 83% |
| …on beat 1 or 3 of the bar (official) | 84% | 67% | 56% | 50% | 43% |
| Top row official · custom | 0% · 1% | 0% · 11% | 1% · 16% | 4% · 18% | 17% · 23% |
| Diagonals official · custom | 1% · 2% | 3% · 10% | 11% · 25% | 21% · 32% | 39% · 39% |
| Sideways swings official · custom | 24% · 10% | 23% · 10% | 17% · 4% | 11% · 4% | 9% · 7% |
| Flow breaks /100 official · custom | 2.0 · 5.5 | 0.3 · 9.6 | 0 · 0.6 | 0 · 1.1 | 1.2 · 1.8 |
| Arcs per level (official) | 14 | 22 | 32 | 33 | 41 |
| Chains per level (official) | 0 | 2.5 | 3 | 5 | 6 |

What the official maps show, and what the generator takes from it where a level is not danced:
two-hand hits on strong beats only (mostly beats 1 and 3), both hands the same way on easy levels
and more varied shapes on harder ones; almost no top row below Expert; straight swings and
sideways cuts on easy levels; strict flow. A level danced from the song's moves keeps its figures'
two-hand poses on Easy to Hard and their top-row poses by the figure rules (`song-moves.md`,
`how-levels-are-built.md`).

## 3. What players rate higher (BeatSaver, 51 custom maps)

Rank correlation between a map's features and its rating (weak signals, small sample):
note density following the music's loudness +0.35, whole-beat share +0.25, two-hand
share +0.20; dots -0.33, top-row notes -0.27, crossovers -0.20, walls -0.19, bombs -0.15.
(Arcs came out -0.51, but that mostly says newer-format maps in that sample happen
to be rated lower; not used as a rule.)
