# Giving a song its own look

A song feels right when the place it is played in and its colours fit it: a horror song in a
graveyard at night, a summer hit in warm light, a club track under lasers. This page is the
method. The skill ships no look for any particular song; you work it out for the song in front
of you, and it is saved with that song, like its moves (`references/song-moves.md`).

A look is two things:

- **The environment**: one of the game's environments (the scene around the track): the 50 in
  the table below (the game's other three, Glass Desert, Multiplayer and Tutorial, are left out).
- **The colours**: each hand's blocks, the two light colours (and their brighter "boost"
  versions), and the walls. Optional: without them the environment's own palette is used.

Without a look file, `create_song.py` picks one from the audio alone (type of music, major or
minor key, energy, brightness). That is a fallback; do this step whenever you make a song for
the user, and tell them where the look came from.

## 1. Find what the song looks like

**First choice: the song's official music video**, when the user said yes to watching it (asked once
per task: SKILL.md, "First, once per task"). Watch it in the user's browser and never download it (a
cookie or sign-in wall in the way: `song-moves.md`, "Getting to the video"). Look at about 10
moments across the whole video and note:

- **The setting**: night or day, indoors or out; a city, a club, a stage, a desert, the sea,
  space, a forest, a graveyard...
- **The colours that dominate**: lighting, costumes, sets, the grade of the film (warm
  golden, cold blue, neon pink and cyan, black and red...).
- **The mood**: dark, playful, dreamy, aggressive, romantic, nostalgic.

Do this in the same pass as the moves (`song-moves.md`): one look through the video gives both.

**No video (none, the user said no to watching it, or nothing visual in it)?** Use what the song is:

- its genre and era (80s synth-pop, metal, lo-fi, orchestral...);
- the story or images of its lyrics and title (the sea, fire, a heartbreak, a party);
- the artist's visual identity (album cover colours, stage look);
- the mood the tool measures: run `create_song.py ... --dry-run` and read `mood` in the report
  (`key`, `mode` major/minor, `energy` 0-1, `valence` -1 dark to +1 bright). Minor and calm
  suggests deep, cool or dusky colours; major and energetic suggests warm, saturated ones.

## 2. Choose the environment

Pick the one whose scene matches what you found. They fall into groups by how they look (a *
marks the newer environments, lit by light groups: see "Lights" below):

| Look | Environments (map names) | Suits |
|---|---|---|
| Square frame tunnel | `DefaultEnvironment` (The First), `NiceEnvironment`, `CrabRaveEnvironment`, `MonstercatEnvironment`, `Monstercat2Environment`*, `KDAEnvironment`, `TimbalandEnvironment`, `DragonsEnvironment`, `Dragons2Environment`*, `ColliderEnvironment`* | electronic, pop, anything (The First is the neutral default) |
| Triangle tunnel | `TriangleEnvironment`, `PrismEnvironment`*, `KaleidoscopeEnvironment` | electronic, trance, dramatic pop |
| Lasers over open space | `BigMirrorEnvironment`, `OriginsEnvironment`, `TheSecondEnvironment`*, `LatticeEnvironment`*, `GridEnvironment`* (Cube), `TheRollingStonesEnvironment`*, `LinkinParkEnvironment`, `LinkinPark2Environment`*, `SkrillexEnvironment`, `InterscopeEnvironment`, `RocketEnvironment` | big pop, rock, dubstep, anthems |
| Spiral stairs, gothic windows | `PanicEnvironment`, `Panic2Environment`* | theatrical, dark pop, emo |
| Rays and sunbursts | `FitBeatEnvironment`, `EDMEnvironment`*, `LizzoEnvironment`*, `GreenDayEnvironment`, `GreenDayGrenadeEnvironment`, `ColdplayEnvironment`* | upbeat, euphoric, sunny, festival |
| Open sky and landscape | `BTSEnvironment` (clouds, towers), `BillieEnvironment` (calm water, moon), `TheWeekndEnvironment`* (night city) | dreamy, calm, cinematic, night drives |
| Spooky | `HalloweenEnvironment` (Spooky: graveyard, dead trees, church), `Halloween2Environment`, `Halloween2026Environment`* | horror, dark fun, Halloween |
| Concert stage | `GagaEnvironment`, `MetallicaEnvironment`*, `QueenEnvironment`*, `BritneyEnvironment`*, `HipHopEnvironment`*, `HipHopMixtape2Environment`*, `ProdigyEnvironment`*, `PyroEnvironment`* (Fall Out Boy), `RockMixtapeEnvironment`*, `RockMixtape2Environment`* (a skull and a pipe organ over the stage), `DaftPunkEnvironment`*, `WeaveEnvironment`* | live feel, rock, hip-hop, divas |

Never `GlassDesertEnvironment` (the desert): it is the game's 360° environment, and the mapping wiki
keeps it for 360° and 90° levels, so not for Standard or One Saber (check.py reports it);
`OriginsEnvironment` has nearly its colours, and a look file that names Glass Desert gets Origins.
The full list with each environment's own palette is `environment-colors.json`. The preview shows a
level in any of them: `preview.environment("NiceEnvironment")`.

**Lights.** The tool lights every environment with the lights it has (`environment-lights.json`,
read from the game: each environment's light events and light groups, what each one does). The
older environments are lit by light events alone (the back lasers, the rings, the side lasers,
the centre lights...); the newer ones (*) mostly by light groups, which only the v3 and v4 formats
have. So a song written as v2 is played in an older environment: when its look names a newer one,
the tool takes the older one for its type of music and mood instead, and the report's `look`
(`why`) says so (the song's look file keeps the newer one, for a later build in v3 or v4). With no look file the tool picks from both kinds (`look.py`, `_ENV_BY_MOOD`: a
bright and a dark, a calm and a lively one for each type of music). How the lights follow the
music: `how-levels-are-built.md`, "Lights".

## 3. Choose the colours

- **Left and right hand** (`left`, `right`): the most important pair. Take them from the
  video's or the song's two strongest colours, and keep them clearly different (opposite sides
  of the colour wheel are easiest to read: warm against cool). Not too dark, not grey: a
  player must see each block at a glance. Tradition is warm on the left and cool on the right;
  break it only when the song's colours ask for it.
- **Lights** (`lightsLeft`, `lightsRight`): the scene's two light colours; often the hands'
  colours or a step brighter. `boostLeft` / `boostRight` are the second pair the lightshow
  switches to (boost); left out, they are the lights' colours with the hue turned 25°, as bright.
- **Walls** (`walls`): something that reads as "danger" without looking like a block: a deep
  shade of a warm colour usually works. Never near black: the game draws a wall by its colour's glow
  (its edges burn in it, its faces are tinted by it), so a black wall is all but invisible.

The tool holds every scheme to the game's own schemes, so that each scheme the game ships passes as
it is: a hand lighter than the game's lightest block colour is darkened to it in proportion (a white
becomes a silver, a tint keeps its tint), one darker than its darkest is made brighter, and two hands
less unlike than the game's own closest pair (by how unlike they look, CIE76) have the right hand
changed the least that parts them (its hue turned, its lightness moved, a grey given colour); walls
darker than the game's darkest walls (Origins' deep teal, lightness 0.23) are made that bright, their
hue kept (walls the colour of a hand stay as they are: three of the game's own schemes have them). The
report's `color_notes` says what it changed. A look with
pure white or black hands, or two hands of one colour, changes: pick colours that read on their own.

## 4. The file

```json
{
  "song": "Example Artist - Example Song",
  "source": "Official music video on the artist's channel, looked through with the moves",
  "observed": [
    "night-time city streets, wet asphalt, neon signs",
    "the singer in a red jacket under cold blue street light"
  ],
  "environment": "TheWeekndEnvironment",
  "colors": {
    "left": "#e8293b",
    "right": "#2f7bff",
    "lightsLeft": "#ff3d5a",
    "lightsRight": "#3fa0ff",
    "walls": "#a0182a"
  },
  "why": "a night drive through a neon city: the night city scene, red jacket against blue street light"
}
```

Only `environment` is required. `colors` needs `left` and `right` if given; the rest are made
from those when left out. Colours are `#rrggbb`. A key the tool does not know (a misspelt one) is
left out, and the report's `look` names it (`look_notes`; `color_notes` for a colour). `source`, `observed` and `why` are for the
user: they show where the look came from. The colours go into the song's Info.dat as its colour
scheme (a v4 Info.dat marks it for the blocks and walls and for the lights, `overrideNotes` and
`overrideLights`: from Info.dat 4.0.1 on the game uses a scheme's colours only with those). The
game's white light stays pure white with any scheme.

## 5. Use it

```
python scripts/create_song.py "<audio file>" --out "<CustomLevels>" --moves "<moves file>" --look "<look file>"
python scripts/create_song.py --into "<song folder>" --look "<look file>"
```

The file is copied to `<song folder>/.bsmapper/look.json` as it is (one naming Glass Desert with
Origins), so later runs find it by themselves. A new song gets the look for all its levels. Levels
added to an existing song with `--into` get the look only when the song has a look file; otherwise
they keep the song's own (its human mapper chose it). The song's own levels keep theirs either way. The report's `look` says which look was used and why, and `mood` what the
audio suggests. Then open the preview: it plays the levels in that environment and those colours.
