# What makes each difficulty: rules learned from human maps

Measured from 826 hand-made Standard levels of 189 songs (the official Beat Games maps a
player owns plus custom maps, with their audio), by `scripts/analyze_corpus.py`. Exact
numbers (10th/25th/50th/75th/90th percentiles for ~45 measures), the placement counts, the
common 4-hit idioms and the common two-hand shapes are in `corpus-stats.json`; this page is
the readable summary. Values are medians; ranges are the middle half of the levels.

A **swing** is one hit with one hand. Notes of the same hand that are less than 70 ms apart
(stacks, windows, sliders) count as one swing.

## The difficulty spread (ladder) at a glance

| | Easy | Normal | Hard | Expert | Expert+ |
|---|---|---|---|---|---|
| Swings per second | 1.35 (1.23-1.58) | 2.13 (1.87-2.42) | 3.14 (2.70-3.46) | 4.19 (3.60-4.66) | 4.88 (4.39-5.44) |
| Busiest 4 seconds (swings/s) | 2.5 | 3.5 | 4.75 | 6.5 | 7.75 |
| Share of the hardest level's swings | 28% | 42% | 64% | 86% | – |
| Note speed (NJS; generated levels: below) | 10 | 10 | 10 | 14 | 17 |
| Reaction time | 1.33 s | 1.29 s | 1.26 s | 0.91 s | 0.70 s |
| Fastest same-hand gap (5th pct.) | 0.57 s | 0.40 s | 0.26 s | 0.23 s | 0.19 s |
| Typical same-hand gap | 1.11 s | 0.78 s | 0.50 s | 0.42 s | 0.32 s |
| Two-hand hits (share of hit moments) | 18% | 16% | 13% | 12% | 14% |
| On whole beats | 93% | 84% | 64% | 53% | 48% |
| On half beats | 5% | 12% | 27% | 32% | 32% |
| Diagonal swings | 1% | 3% | 13% | 24% | 39% |
| Sideways swings | 24% | 21% | 15% | 10% | 8% |
| Dots (any direction) | 0.4% | 0.8% | 1.2% | 1.3% | 1.1% |
| Bottom / middle / top row | 76 / 23 / 0% | 76 / 22 / 0% | 75 / 23 / 1% | 66 / 27 / 5% | 54 / 29 / 18% |
| Hand on the other side | 6% | 9% | 14% | 20% | 30% |
| Same hand hits twice in a row | 36% | 36% | 33% | 27% | 26% |
| Flow breaks per 100 swings | 2.0 | 0.6 | 0 | 0 | 1.3 |
| Wall-seconds per minute | 5.8 | 5.5 | 4.9 | 4.7 | 4.1 |
| Notes inside walls | never | never | never | never | never |

Generated levels start from note speeds 10/11/12 on Easy to Hard (`generate.NJS_BASE`) and these
medians from Expert up, and from these reaction times, then hold the reaction
time to 1200 ms at most and the jump distance (2 × note speed × reaction time) to 24-30 m, as the
mapping wiki wants (`mapping-wiki.md`, jump settings): Easy to Hard get 1200 ms at most, Expert+ about
0.6-0.7 s. Each level's note speed stays in its difficulty's range (`bsmap.NJS_RANGE`: Easy 10, Normal 11-12,
Hard 12-14, Expert 14-17, Expert+ 16-19) and a step (1) above the level below it; a new level made under a
song's own level that is slower than that (an old map's Expert at 10) is never faster than it, and
`fix_speed.py --all-levels` then puts the whole song in the ranges (only when the user asks for it).

## Where blocks go (official maps)

- **Down cuts sit in the bottom row**: 99% on Easy, Normal and Hard, 97% Expert, 92% Expert+.
  Up cuts start in the bottom row 71% of the time on Easy, 73% Normal, 67% Hard, 55% Expert
  and 36% Expert+; the rest sit in the middle row (and the top row on
  the hardest levels). Sideways cuts live in the middle row of the outer lanes.
- **Eye height in the two middle lanes is almost never used** (2-3% of blocks at any
  difficulty): a block there hides what comes next.
- **The inner bottom spots are home**: the two inner lanes hold 64% of the blocks on Easy,
  falling to 53% on Expert+ (outer lanes: 36% to 47%).
- **A hand stays within reach**: no 3-lane jumps on Easy/Normal, 2% of swings on Expert,
  8% on Expert+. On Easy a hand stays on the same spot for 30% of swings, on Expert+ 10%.

## Rhythm (official maps)

- **Easy keeps a steady pulse**: 64% of the gaps between hit moments are two beats, 18%
  one beat. Normal: 58% one beat, 25% two beats. Hard: 43% one beat, 42% half a beat.
  Expert: 52% half a beat, 18% a quarter. Expert+: 50% half, 30% a quarter.
- **Density changes with the music**: the number of hits per 8 beats varies by about
  26-30% around its mean within a level.
- Hits land on a sound in the music 86-92% of the time (random moments: ~45%).

## Two-hand hits (official maps)

- 11-18% of hit moments; 83-99% of them on whole beats. On beat 1 or 3 of the bar: 84% on
  Easy, 67% Normal, 56% Hard, 50% Expert, 43% Expert+.
- **Both hands swing the same way** on 92% (Easy), 85% (Normal), 68% (Hard), 57% (Expert),
  44% (Expert+) of them. On Easy more than half are simply both hands straight down.
- The most common shapes at every difficulty: both down in the middle; both down on one
  side (lanes 0-1 or 2-3); both up; both out to the sides. From Normal on, both hands
  sweeping to the same side (one above the other); from Hard on, both cutting the same
  diagonal.

## Idioms

`corpus-stats.json` keeps, per difficulty, the 80 most common 4-hit patterns that appear in at least
four different songs (so they are shared vocabulary, not one song's map), and up to 60 two-hand
shapes under the same rule (27 on Easy, 43 on Normal, 60 from Hard up). The most common idiom at
every difficulty is left down, right down, left up, right up, in the two inner bottom spots; then
variations that start with an up cut, swap the order of the hands, repeat a hand, or go out
sideways.

## How human mappers make an easier level from a harder one

Compared within the same song (637 pairs of an easier level and the song's hardest level):

- **They reuse the timing, not the directions.** About 67% of an easier level's swings sit
  at a moment where the hardest level also has a swing, but only 22-38% keep the same
  direction. The swing flow is re-planned.
- **Whole beats survive, fast fills go.** For Easy, 34% of the hardest level's whole-beat
  swings are kept, 3% of the half-beat ones and none of the quarter-beat ones.
  Normal: 48% / 10% / 1%. Hard: 59% / 35% / 8%. Expert: 69% / 58% / 44%.
- **Busy sections stay busier.** Section density of the easier level grows with the hardest
  level's density to the power ~0.49 (Easy), 0.60 (Normal), 0.72 (Hard), 0.89 (Expert).

## Flow (forehand / backhand)

Each hand alternates: a down swing is a forehand, an up swing a backhand. Sideways: the
right hand (blue) swings left on a forehand, the left hand (red) swings right on a
forehand. Human maps break this 0-2 times per 100 swings. On Easy and Normal the breaks are
mostly both hands coming down together on a strong beat after a rest; the generator does
the same (only when the hand has rested 0.8 s on Easy or 0.9 s on Normal), and otherwise only
rarely on a very busy Expert+, where every direction that turns far enough would block another
block or clash with the other hand.

## Rating difficulty across mappers

Mappers disagree on labels: the same density can be "Normal" for one and "Hard" for another. A
linear model (`difficulty-model.json`, fitted on the labelled levels) rates any level on 1 = Easy
... 5 = Expert+ from nine factors: swings per second, swings in the busiest 4 seconds, the fastest
same-hand gap, reaction time, note speed, the share of blocks between the beats, diagonals,
crossovers and turn strain. Turn strain is how far a hand's next cut turns away from swinging
straight back (down then up 0°, down then right 90°, down then down 180°; cuts more than 1.5 s apart
left out): the wrist work of "tech" levels, hard at a modest density. Tested song by song on songs
it was not fitted on, it orders the levels of a song correctly 99.8% of the time; its rounded rating
equals the mapper's label 76% of the time (the rest is mapper disagreement, mostly ±1). Strongest
factors: density, note speed, crossovers. How far the sabers travel between blocks was tried too and
left out: in human maps harder levels do not move further per cut, they cut more often (already
counted).

One Saber levels are rated by the same model without the crossover share (taken as the model's
mean, so it adds nothing): it counts a blue block in the left two lanes as crossed arms, and with
one saber every block is blue, so a third to almost half of a One Saber level would count (human One
Saber levels have 33-45% of their blocks there at every difficulty), while one saber cannot cross.
With it, a generated One Saber Easy rated like the song's Normal. A song's One Saber levels form a
ladder of their own (`ladder.py`, check.py's ladder notes).

## Reading note for anyone re-measuring

Official level files leave out every field whose value is 0. A block without a direction
field is an **up** cut (direction 0), not a dot; a wall without a width has width 0.
`bsmap.py` reads them that way. (An earlier version read missing directions as dots, which
made official maps look as if they had no up cuts and 30% dots.)

## Caveats

- The official maps dominate Easy to Hard (few custom songs have those levels), so those
  rules describe Beat Games' house style. That is what players learn the game on.
- Older custom maps often sit on a beat grid shifted by a constant (e.g. every note at
  x.42 beats). The tools detect and correct for this before measuring beat positions.
