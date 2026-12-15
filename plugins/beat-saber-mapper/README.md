# beat-saber-mapper

A Claude Code plugin (and plain Python scripts) for Beat Saber custom songs:

- **Song from audio only**: give it an `.ogg`/`.egg`/`.mp3`/`.wav`/`.flac` and get a
  complete custom song folder with Easy to Expert+ (or only the levels you ask for; One Saber
  levels only when you ask for them, with `--one-saber`), in the file format you choose (v2, v3 or v4). With the song's timed lyrics (or only its
  words: they are timed from the separated voice) and a free voice
  separator (optional: MelBand-RoFormer and Demucs), the levels follow the singing and the
  instruments: a powerful two-hand hit on every hook, arcs on held notes and flowing on through
  sung lines, bursts on syllables sung again and again, chains on bass hits and flourishes.
  The audio is prepared first: silence at the start trimmed, a short lead-in so the first
  block never comes the moment the song starts, and the end 1.5 s after the music is last heard
  (a fade-out past hearing cut and faded), as the game's own songs end. Lyrics timed badly (lines crammed together,
  squeezed, or all a few seconds off) are flagged, and search results can be compared on the
  song's own voice.
- **Fill in missing levels** of a song you already have, easier and harder ones: a song
  that only has Expert+ gets Easy to Expert, and one that stops at Hard gets Expert and
  Expert+. Each new level is built from the audio and tuned so it rates between the levels
  the song already has. (If you would rather have an easier level that stays close to the
  mapper's original, a second method thins the song's hardest human level instead.)
- **Merge** several maps of the same song into one song: the recordings are
  lined up (even different edits), every level is rated and relabelled in
  order, and your scores move with them.
- **Your own audio under a song**: swap a downloaded map's audio for your own copy of the
  track (bought or ripped). The recordings are lined up piece by piece (another edit, a shifted
  start, a slightly fast rip, a tempo map), every level moves onto your recording, and parts
  your version has that the old one lacked (the album version of a radio edit) are filled at
  each level's own density. A different remix gets new levels that borrow the old mapper's
  favourite phrases. The old audio waits until you have checked the result.
- **A lead-in for a song that starts at once**: a song you already have whose music starts the
  moment it begins (a block in your face) gets a short silence before the music, and every level
  moves later by exactly as much, in whole beats, so the mapper's grid stays as it was; the
  lyrics, the preview start and a Cinema video's offset move with it. Levels the plugin generated
  then get their opening beats from the audio, the rest of each kept as it is. Too long a silence
  at the start or end is cut. Give it the file the song's audio came from (your bought copy) and
  the new audio is made from that, so it is not encoded a second time. The old audio waits until
  you have checked the result.
- **Even out a difficulty spread** (the plugin calls it the ladder): when a song's levels are too alike (an Easy that plays like a Hard,
  Hard and Expert the same), human levels are moved to the label they play like or set aside,
  and the gaps are made from the audio, evenly between the levels that stay. One Saber levels
  have a ladder of their own: the plugin's own One Saber level that is too close to another is
  made again between them.
- **Walls for idle stretches**: a long spoken intro or quiet break gets walls on the beat.
- **Check / rate** any level, its timing against the music included: blocks with no sound under
  them or off the beat, and a level or a stretch of it that drifts early or late.
- **Fix** a level that drifts out of sync (re-timed, patterns untouched) and blocks off the music,
  walls in human-made levels that cover blocks or keep you from reaching them (e.g. mod-only wall
  art that the unmodded game draws across the lanes, a crouch wall over a block), blocks drawn twice
  (a copy in the file, in any level), crossovers, hidden blocks, clashing hands and bombs on an
  arc in older generated levels, arcs that end in the air, and the arcs over the singing a newer
  build gives older generated levels. Every fix can be undone.
- **Preview and review** any song's levels in 3D with the music, right inside Claude (or
  any browser), before you play: see below.

## Preview and review

![The preview playing a generated song: picking Expert+ from the level list (each level with its rating and an AI-generated mark), turning effects off in the View menu for the plain review look, and the sabers cutting through the drop](docs/preview.webp)

<sub>A made-up demo track mapped by the plugin; rebuilt with `tools/demo/record_demo.py`.</sub>

`preview.py` plays a song's levels (Standard, One Saber, No Arrows and Lawless; not 360°/90°) in 3D
with the music, in the map's own colours, environment and lights, with sabers cutting every block. It
is made for judging a level before you play it:

- **Problems marked:** flow breaks, blocks in or hidden behind walls, walls on a swing's side, blocks
  on one spot or drawn twice, bombs on a block or on a saber's path, crossed or colliding hands,
  blocked swings, arcs through a block and, in One Saber levels, blocks hidden on screen behind a
  nearer block are marked on the block and the timeline and listed in the review panel, and so
  is the timing against the song: blocks with no sound under them or off the beat, and a level or a
  stretch of it out of sync. In human-made levels, rules mappers break on purpose show as quiet
  style notes instead (being out of sync is never style).
- **Numbers for every level:** the 1-5 rating, problem count, blocks and swings per second,
  busiest stretches, note speed, reaction time, cut turns and saber travel.
- **The scene as the game lights it:** each environment's own lights by the game's names for them,
  its light groups played as the game plays them (waves, spreads, turns) and colour boost; walls
  with burning edges and bombs of dark glossy metal that show on any scene (a level whose walls are
  too dark to see in the game is told so).
- **Sabers and dodging:** the sabers swing through every cut like a player's, so resets and
  long reaches show; the view dodges walls and the sabers ease 0.4 m clear of every bomb they
  can. The same saber motion runs in Python (`sabers.py`), so the song builder keeps its bombs
  off the sabers' paths and the checks see what the page shows.
- **Two levels side by side** at the same moment.
- **Playback:** speed 0.25-1x, hit sounds, a timeline with density and marks.
- **Live, and for Claude:** with `--serve` the page reloads when the level files change, and
  Claude can drive it to review its own levels before you play.

```
python preview.py "<CustomLevels>/<song>" --serve --open # opens http://127.0.0.1:8765/ (this computer only)
python preview.py "<CustomLevels>/<song>" --out song.html # one file with the audio packed in
```

Or just ask Claude: *"show me the levels of &lt;song&gt;"*. It works for any song, generated or
human-made, and Claude offers it on its own after making levels. The preview opens in
Claude's browser pane in the desktop app, or in your default browser from a terminal, on Hard at
the start of the song, ready to play.

## How a level is built

The base is the community's mapping standard, the [BSMG wiki](https://bsmg.wiki/mapping/)'s mapping,
audio and lighting guides (retold in `references/mapping-wiki.md`): the generator, the checks and the
fixers follow it first; the numbers measured from official and human levels and the user's own taste
build on it (where the taste disagrees with the wiki, the agent asks).

1. **Rhythm.** Hits are chosen on the beat grid, bar by bar: beat 1 first, then 3, then 2
   and 4, then half and quarter beats, each only where something really sounds (with the parts
   separated, a drum, bass or instrument hit the mix buries counts too), the block exactly
   on that sound (a faint sound off the beat gets none: it feels out of time). Easy keeps a steady
   pulse, harder levels add the music's syncopation; loud sections get more hits.
2. **Moves.** The song's own dance: Claude watches the song's official video, reads the dance
   count by count on the song's beat and writes it as the song's *figures* (where each arm
   arrives on each count, and which parts of the song dance which figures), a small moves file
   that stays with your copy of the song. Every level dances them on the counts, easier ones
   simpler, and a part that comes back (the chorus again) plays what it had before.
   Without one, every bar plays general moves for the song's type of music or an *idiom*, a
   4-hit pattern that many human maps share. The plugin ships the method, not moves for
   particular songs: each song's moves come from its own video.
   Claude asks you before it opens YouTube, once for all the songs of a request; say no and
   it makes them as if they had no video.
   The same look at the video gives the song its **look**: the environment and colours that
   fit it (a graveyard at night for a horror song, warm light for a summer hit). With no
   video, Claude goes by the song's genre, lyrics and artist and the mood in the audio (major
   or minor, energy); without a look file the tool picks one from the audio's mood. The
   colours are checked so the two hands stay easy to tell apart. The lights are made for that
   environment with the lights the game gives it (the newer environments' light groups too, in
   the v3 and v4 formats; a v2 song is put in an older environment) and follow the music, by
   the BSMG wiki's lighting guides, never the cuts: the centre lights the kick and the bass, the
   rings the drums, the back lasers the snare, the side lasers the voice and the melody, their
   speed the notes' length; calm parts light only their strong sounds, loud ones nearly all;
   before a drop the lasers wind up and every light goes dark for a beat (dim while a bomb is in
   view), then everything strikes from the back to the front; the elements an environment aims
   at the player, keeps invisible or fixed in colour are left alone.
3. **Accents.** The strongest beats get both hands at once, swinging the same way on the
   very strongest; on Hard and up some become sweeps, both hands cutting the same diagonal way
   side by side, like a dance move. With timed lyrics they go where human maps put them: the
   chorus gets more than the verses, a sung line ending on a breath lands on one, and a line's
   first word gets one no more often than the rest of its part. Every hook word and every word
   shouted on its own comes down with both arms, the shout where the voice starts it; nothing
   that turns blocks over later turns one up. A song in a triplet feel (a
   shuffle, a 6/8 song) gets its blocks on the thirds of the beat. From Hard on, a few two-hand hits
   cross the arms the way official maps do (both hands cutting down or up side by side, red right
   of blue), and a dance that crosses its wrists keeps them crossed. A song that fades out ends its
   blocks where the fade can no longer be heard.
4. **Spots.** Every block goes on a spot human mappers use for that hand and swing at that
   difficulty: down cuts in the bottom row, nothing at eye height in the middle below
   Expert, no top row on Easy/Normal, and above that only a few (arms held up tire fast: at
   most 6% of the blocks on Hard, 10% on Expert, 16% on Expert+).
5. **Elements, by the song's character** (as the official maps use them). Arcs where a sound is
   held (with the voice separated, every held note, hook word and sung line ending the level
   follows: one saber follows the voice, the other keeps the beat; a dot where the singing starts
   is turned into a cut, and a block is added there where the hand has none) and flow arcs from cut to cut
   while the voice sings on or a lead instrument holds its note. A bold lead instrument (a violin,
   a sax) is followed like a second voice where nobody sings: its held notes and phrases get arcs
   too. Chains on drum rolls, hard bass hits and instrument flourishes, cut in one swing; short
   accent walls on the hardest hits, walls to lean or crouch under with the blocks a few times a
   minute, and walls in place of blocks where there is no beat; a few bombs away from the sabers.
   Rock and dance songs get more chains, walls and bombs, a ballad hardly any.
   The audio is brought to the loudness the game plays its own songs at, and the files are written
   in the newest format the installed game reads (with a v4 song the list shows its length).
6. **Safety.** Strict forehand/backhand flow (a hand turns at least 90° between cuts within a
   second; a dot counts as the swing the flow needs; on Easy and Normal a hand that has rested
   0.8-0.9 s may join a two-hand hit on a strong beat any way, as in the official maps, and a
   level comes in on the same swing after a rest no more often than human maps of its
   difficulty do), no crossed hands but the crosses official maps play, never hands swinging into
   each other, never a block on the side another block's swing enters from, nothing hidden
   behind a wall or, in front of the eyes, behind a block of either colour; in One Saber levels
   no block hidden on screen behind a nearer one (the preview's own camera).
7. **Note speed.** It climbs a step a level: 10 on Easy, 11 on Normal, 12 on Hard, 14 on Expert,
   17 on Expert+ (the official maps keep 10 up to Hard and step up at Expert). A level made busier
   may go up to the next level's speed but never past it, and a level added to a song never flies
   faster than the song's own level above it.
8. **Order.** When a level is added to a song that already has some, it is made denser and
   faster, or sparser and slower, until the rating model puts it above every easier level
   of that song and below every harder one, and, where that allows, no busier than the
   song's harder levels and busier than its easier ones. Mappers label difficulty very
   differently, so the song's own levels are the yardstick, not the label. It is built on the
   beat tracked from the recording, as a new song is (the mapper's grid only where it fits the
   recording clearly better). When the song's own levels are off their labels (a "Normal" that
   plays like a Hard), the report says so and points to evening out the ladder instead. A new
   song's levels are rated once finished (with their arcs, chains, stacks, bombs and walls), and
   two neighbours less than a step apart are parted: the harder one built busier, or the easier
   one calmer. A song built again keeps the folder name it had, and with it its play history.

What the human maps look like, in numbers:
[`difficulty-rules.md`](skills/beat-saber-difficulties/references/difficulty-rules.md); mapping
guides, official vs custom maps and player ratings:
[`mapping-research.md`](skills/beat-saber-difficulties/references/mapping-research.md). Raw
aggregates: [`corpus-stats.json`](skills/beat-saber-difficulties/references/corpus-stats.json) and
the rating model
[`difficulty-model.json`](skills/beat-saber-difficulties/references/difficulty-model.json) (no map
content, no song names).

## How good is it?

Scripts are in `tools/`; the generator never sees the level it is compared with. Measured
in December 2026.

**Does it play like a human map?** (`tools/audit.py`) 51 features of each generated level
(swing directions, rows and lanes, rhythm, two-hand shapes, hand travel, variety,
arcs/chains/bombs/walls) are compared with the 689 levels of the 138 official songs. All five
levels were built for each of 47 test songs (`--simulate`, nothing written; before 1.9.1 it built them
without the songs' saved lyrics, type of music and own grid, so these numbers have no hooks, shouts,
sung endings or voice arcs in them); the table counts
the features whose median over those levels falls inside the official 10th-90th percentile
range:

| Features inside the range (of 51) | Easy | Normal | Hard | Expert | Expert+ |
|---|---|---|---|---|---|
| With the voice separator | 49 | 49 | 48 | 49 | 44 |
| Without it | 48 | 47 | 46 | 48 | 43 |

Most of what is outside is on purpose:
- **Blocks exactly on their sound**, a few hundredths of a second off the grid, so fewer count as
  "on a whole beat" on Easy and Normal (official maps sit on the grid) and fewer as "on a half
  beat" on Expert and Expert+.
- **No block on a faint sound off the beat** (it feels out of time): where the official Expert+
  maps fill the spaces between the beats, the generated Expert+ keeps to the clear hits and the
  sung syllables, and comes out a little sparser (4.2 swings a second, against 5.0; the official
  10th percentile is 4.2).
- **Note speed climbs a step a level** (10, 11, 12 from Easy to Hard; official maps keep 10),
  and a level made busier may reach the next level's speed: Normal is typically 12, Hard 13.
- **Fewer crossovers and far reaches** on Expert+ (no quick crossovers is a safety rule), and
  **no stacked blocks**.

Still apart from the official maps: a few more straight up cuts on Hard and down cuts on
Expert+, easy levels that turn back straight a little more often, hands that move a little less
on Hard, a few more two-hand hits on Expert (21%, at the top of the official range), two-hand
hits on Expert+ that go the same way a little more often (63%, against at most 62%), and the
left hand's share of Expert+ a hair over the range (50.2%). Without the voice separator a few
more fall just outside: two-hand hits on Expert and Expert+ go the same way more often (72-80%,
against a median of 44-57%) and come a little more often, more straight up cuts on Normal and
Expert+, hands that move less on Normal and stay put a little more on Hard, the middle row a
little less on Hard and the bottom row a hair more on Easy.

**Whole songs from audio only** (`tools/eval_from_audio.py`, 123 human levels of 46 custom
songs; the generator gets nothing but the audio file, here with the voice separator):

| median | Generated | Naive (strongest sounds) | Human |
|---|---|---|---|
| Generated swings at a moment a human used | **68%** | 60% | – |
| Human swings the generated level also has | 65% | 71% | – |
| Swings per second | 3.22 | 3.21 | 3.36 |
| Levels with errors (`check.py`, timing against the music included) | **0** | 0 | – |
| Neighbouring levels of a song rated in the right order | **77/77** pairs | – | – |

Generated levels rate a little easier than custom maps with the same label (3.3 vs 3.5 on
the 1-5 scale): they follow the official maps' patterns, and custom mappers label harder.

**Timing and arcs over the singing** (built from the audio, the voice separated, nothing
written): on 12 test songs (60 levels) no block lands on a faint sound off the beat; without
that rule 184 did, in 33 of the levels, and the number of blocks is the same within half a
percent. On 10 songs with timed lyrics, the arcs that complete the voice's held notes halve the
audit's items (`audit.py`: held notes, hook words and sung endings with no arc, arcs that do
not fit the voice; 28 instead of 58) with the same number of blocks, and songs take about 5%
longer to build. Version 1.8.0, on 14 songs with timed lyrics (70 levels), took the audit's items from
314 to 138: shouts with no down double 52 to 8, sung line endings with no arc 169 to 60, held notes
with no arc 33 to 8, hook words sung on with no arc 13 to 8 (arcs that do not fit the voice 47 to
54), with each difficulty's mean rating within 0.05 of before.

**The second method, easier levels thinned from the hardest one** (`tools/evaluate.py`,
53 human Easy/Normal/Hard levels; measured before 1.9.1, which builds them as generate.py does):

| median | Generated | Naive (every n-th note) | Human |
|---|---|---|---|
| Swings at a moment the human also used | **81%** | 61% | – |
| Flow breaks per 100 swings | **0** | 31 | 4.0 |
| Swings that land on a sound in the music | **90%** | 86% | 89% |
| Swings on whole beats | **86%** | 53% | 87% |

**Beat finding** (`tools/eval_beats.py`): tempo right (or exactly double/half) on 46/46
songs; a median 84% of human notes sit within 35 ms of the tracked half-beat grid (14% on a
shifted grid).

**Difficulty rating** (`difficulty.py`, held out song by song): levels of a song put in
the right order 99.8% of the time, exact label 76%.

**Self-test** (`tools/selftest.py`): builds a whole song from a synthetic drum track and
checks every level against the rules above, writes it in all three file formats and reads each
back, and fills a two-level song with the three missing levels and checks their order. It also
puts blocks where nothing sounds and moves a stretch of a level 50 ms late, and checks that both
are found and put right (and undone byte for byte), cuts a wall across a lane twice (the second
run finds nothing), makes an arc over a held note, evens a ladder, swaps in a longer recording
and gives a song a lead-in (each undone too), runs fixers in turns and checks that `--undo` and
`restore.py` keep their order and the song's own records (and that an evened ladder's or an
upgrade's `--undo` leaves another tool's later change alone), moves made-up scores through a merge
and back, and checks the preview server (ranges, other host names refused, the page's security
policy) and the footprint check (it refuses a folder with no songs, finds a title, a remixer and a
quoted piece of a lyric line, two words or one sung word too, and passes the game's own name, a docstring's prose and everyday
speech), and runs `mapper_moves.py` on a made-up human level. Not covered: merging itself (it needs
two recordings of one song). Uses no real music; run it after any change.

Caveats: numbers cannot say whether a level is *fun*; play one before trusting it for many
songs. The Easy to Hard rules mostly describe Beat Games' house style, because few custom
songs have those levels.

## Install

### As a Claude Code plugin

It is part of the [armingrudd marketplace](../../README.md):

```
claude plugin marketplace add armingrudd/claude-plugins
claude plugin install beat-saber-mapper@armingrudd
```

or, inside a session: `/plugin marketplace add armingrudd/claude-plugins`, then
`/plugin install beat-saber-mapper@armingrudd`.

**Updates.** At the start of each task Claude checks whether a newer version is in the
marketplace. If there is one, it asks you first: say yes and it updates the plugin and does the
task with the new version; say no and it goes on with the one you have. A request for many songs
gets this question once.

Then ask Claude things like *"make a Beat Saber song from this mp3"*, *"this custom
song has no Expert, add the missing levels"* or *"I have three versions of the same
song, merge them"*. It needs Python 3.10+ with `numpy` and `soundfile` on the computer
that holds the songs, so use it in Claude Code or the Claude desktop app, not in a
browser-only chat.

### Just the scripts

```
git clone https://github.com/armingrudd/claude-plugins
cd claude-plugins/plugins/beat-saber-mapper
pip install -r requirements.txt
# optional, to follow the singer's voice and the instruments (arcs, arced bursts, chains):
# pip install demucs     (with an NVIDIA GPU, first: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128)
# pip install "audio-separator[gpu]"   (a much cleaner voice: MelBand-RoFormer, ~0.9 GB model; [cpu] without an NVIDIA GPU)
cd skills/beat-saber-difficulties/scripts

python create_song.py "song.mp3" --out "<CustomLevels>"                 # whole song from audio
python create_song.py "song.mp3" --out "<CustomLevels>" --difficulties Hard --format v4   # one level, newest file format
python create_song.py --into "<CustomLevels>/<song>" --dry-run           # plan every missing level, easier and harder
python create_song.py --into "<CustomLevels>/<song>"                     # add them, built from the audio (undo: restore.py)
python create_song.py --into "<CustomLevels>/<song>" --moves moves.json  # with this song's own moves
python create_song.py "song.mp3" --out "<CustomLevels>" --moves moves.json --look look.json   # its own moves and look
python generate.py    "<CustomLevels>/<song>" --dry-run                  # the second method: plan easier levels thinned from the hardest map
python generate.py    "<CustomLevels>/<song>"                            # add them (undo: restore.py)
python merge.py --find "<CustomLevels>"                                  # find duplicates
python merge.py "<CustomLevels>/<song A>" "<CustomLevels>/<song B>" --dry-run
python merge.py "<CustomLevels>/<song A>" "<CustomLevels>/<song B>"      # merge (undo: unmerge.py)
python check.py       "<CustomLevels>/<song>"                            # check (timing against the music too)
python difficulty.py rate "<CustomLevels>/<song>"                        # rate 1-5
python fix_timing.py  "<CustomLevels>/<song>" --dry-run                  # out of sync, blocks off the music: re-time / move (undo: --undo)
python fix_walls.py   "<CustomLevels>/<song>" --dry-run                  # walls that cover blocks (undo: --undo)
python fix_speed.py   "<CustomLevels>/<song>" --dry-run                  # note speeds in range, each level faster (undo: --undo)
python fix_cubes.py   "<CustomLevels>/<song>" --dry-run                  # older generated levels: crossovers, hidden blocks, torn poses (undo: --undo)
python fix_arcs.py    "<CustomLevels>/<song>" --dry-run                  # arcs that end in the air: end on a block or go (undo: --undo)
python fix_arcs.py    "<CustomLevels>/<song>" --follow-voice --dry-run   # older generated levels: arcs over the singing
python fix_wiki.py    "<CustomLevels>/<song>" --dry-run                  # older generated levels: the mapping wiki's limits (undo: --undo)
python check.py       "<CustomLevels>/<song>" --strict                   # any level held to the generated levels' rules (the fixers take --strict too)
python preview.py     "<CustomLevels>/<song>" --serve --open             # watch and review the levels in the browser
```

Close Beat Saber first. Adding levels never overwrites a human-made one. The tools that change
levels in place (`fix_*.py`, `idle_walls.py`, `ladder.py`, `swap_audio.py`) keep a copy of each
file first and put it back with `--undo`; `restore.py` takes out the added levels and puts back
every original; `unmerge.py` undoes a merge. The fixers', `ladder.py`'s and `upgrade_song.py`'s
`--undo` never go over a change made later, by another tool or by hand in an editor: they say what
to undo first (`ladder.py` and `upgrade_song.py` then change nothing), and take `--force` to put
their change back anyway, losing that later change.

## What it runs and touches

So you know exactly what installing it means:

- **It is one skill and a set of Python scripts.** No hooks, no background processes, no
  MCP servers, nothing that runs by itself. The scripts run only when Claude (or you) run
  them.
- **Internet, only for these:** the scripts upload nothing. With the optional voice separators
  installed, they download their models once (Demucs about 80 MB, MelBand-RoFormer about 0.9 GB;
  Claude asks before installing either), and the optional word aligner its own (Meta's MMS, about
  1.2 GB; Claude asks first). The skill has Claude look up the song's timed lyrics on
  [lrclib.net](https://lrclib.net) (a free public lyrics database, searched by artist, title and
  length) and, if you say yes when Claude asks, *watch* the official music video in your browser for
  the song's own moves and look; it never downloads a video. At the start of a task,
  `plugin_version.py` reads the plugin's newest version number from its marketplace on GitHub (two
  small files; nothing about you or your songs is sent), and only when you say yes to an update does
  it run Claude Code's own `claude plugin marketplace update` and `claude plugin update`. The one
  thing that opens a port is `preview.py --serve`, and only on 127.0.0.1 (this computer), while you
  or Claude run it. It answers only requests addressed to this computer by name (a web page that
  points its own domain at it is refused), serves only that song's files and the bundled three.js,
  and the page is served with a content security policy that lets it load nothing from the internet.
- **Files it reads and writes:** the song folders you point it at, inside Beat Saber's
  `CustomLevels`. It adds level files, edits `Info.dat`, and keeps a backup of everything it changes
  in a `.bsmapper` folder inside the song (`restore.py` puts it back). `merge.py` also moves scores
  between songs in the game's `PlayerData.dat`, after backing it up, and moves the merged originals
  to a folder next to `CustomLevels`; `unmerge.py` moves them back, after backing it up again. With
  `game.py` reads the game's version from `BeatSaberVersion.txt` in its folder (which file format it
  reads; nothing else). `upgrade_song.py` (loudness, song length in the list, a quiet tail cut, a "[Custom]" mark, a cover fitted)
  keeps what it changes in the song's `.bsmapper` folder too (`--undo`). With
  the voice separators, separated voices, parts and word times are cached in
  `%LOCALAPPDATA%\beat-saber-mapper` (Windows) or `~/.cache/beat-saber-mapper`, the RoFormer model
  in its `models` folder there, and the other models in PyTorch's own cache. A voice an older model
  separated is separated again once RoFormer is installed, and word times are kept per voice.
- **No personal data, no telemetry, no credentials.**
- **One third-party library:** the preview's 3D view uses [three.js](https://threejs.org) (MIT),
  shipped inside the plugin (`skills/beat-saber-difficulties/scripts/vendor/three`, with its
  license). It is packed into the page or served by `preview.py`; nothing is downloaded when
  you use it. Browsers without WebGL get the 2D drawing instead.
- **Not included:** any music, any map, or any content from the game. Only aggregate
  numbers measured from maps (`corpus-stats.json`), and the default colour palette of each
  game environment (`environment-colors.json`: a few RGB numbers per environment, the same
  palettes community map editors use), so the preview shows a map in its environment's colours.

Not affiliated with or endorsed by Beat Games or Meta. "Beat Saber" is their trademark and
is used here only to say what the tool is for.

## Tests

```
python tools/selftest.py                               # builds a song from a synthetic drum track and checks it
python tools/footprint_check.py "<CustomLevels>"       # before pushing: no title, artist, mapper, lyric line or quoted lyric (three words, two, or one sung word) of your library in the files git would push or their names
claude plugin validate --strict .                      # manifest and layout
claude plugin eval . --scaffold --allow-tools Bash     # behaviour: three cases in evals/ (uses your Claude account)
```

The eval cases: adding easier levels to a hard-only song, finding a block inside a wall,
and staying out of an unrelated request. Their fixture is a tiny synthetic song written
by each case's `fixture.sh` (no real music). The first two run the scripts, so they need
a shell that Claude Code can sandbox: run them on macOS, Linux or WSL (on plain Windows
the run is refused), with `claude` signed in and a working `python` on the PATH.

## Developing the plugin

The skill never changes the plugin: when a song comes out wrong, Claude fixes that song
and says what the plugin got wrong. Improving the plugin is separate work, done in a
checkout of this repository:

- **A lesson from a song:** fix the cause in the scripts (not only that song), write the rule
  into `SKILL.md`, add a case to `tools/selftest.py`, then build the song again to check it.
- **After a change to the generator, measure it** (nothing is written with `--simulate`):
  `python tools/audit.py --ref "<folder of human-made songs>" --gen "<CustomLevels>" --simulate 14`.
  It builds each song's five levels as create_song.py does, from its audio and what is saved with it
  (lyrics, type of music, instrumental mark, the audio prep's move, its own grid); a song with no saved
  lyrics is built without them, and the run names those songs.
  The bar to keep: no feature outside the human range but the known, deliberate ones (above).
- **Re-learning the rules** (the skill's folder is `skills/beat-saber-difficulties`):
  `python <skill>/scripts/analyze_corpus.py "<CustomLevels>" --out <folder>`, copy
  `corpus-stats.json` over `<skill>/references/corpus-stats.json`, and refit the rating model:
  `python <skill>/scripts/difficulty.py fit <folder>/levels.csv`. Generated levels
  (`*.generated.dat`) are ignored. Keep `levels.csv` private: it names songs.
- **The moves library** (`references/moves/library.json`) takes general moves only, never a
  particular song's.
- **Before a release:** the tests above and `footprint_check.py`, then raise `version` in
  `.claude-plugin/plugin.json` and in `SKILL.md`.

## Supported

- PC Beat Saber custom songs with `Info.dat` v2 (beatmaps v2 or v3) or `Info.dat` v4
  (beatmaps v4, tempo in `AudioData.dat`, shared lightshow file), including songs with
  tempo changes; audio in anything libsndfile reads. Merging takes v2/v3 songs only.
- New songs can be written in any of the three formats (`--format v2|v3|v4`, default v3);
  v2 has no arcs or chains because the format has none. Levels added to an existing song
  follow that song's format.
- Making levels: Standard, and One Saber when asked for (`--one-saber`: a new song, or added
  to one you have). Checking, rating and fixing levels: Standard and One Saber (walls, arcs, the
  generated One Saber levels' blocks and their ladder); re-timing, idle walls and new beats after
  an audio swap: Standard. The preview also plays No Arrows and Lawless levels. Not supported:
  official/DLC songs, Quest standalone installs.

## Plugin layout

```
.claude-plugin/          plugin manifest and icon
skills/beat-saber-difficulties/
  SKILL.md               instructions Claude follows
  references/            how-levels-are-built.md (every rule the generator follows),
                         difficulty-rules.md + corpus-stats.json (numbers from human maps),
                         difficulty-model.json (the rating model), mapping-research.md,
                         song-moves.md / song-look.md (a song's own moves and look),
                         moves/ (moves by type of music), environment-colors.json and
                         environment-lights.json (each environment's palette and lights),
                         elements.md (names of everything in a level), preview.md
  scripts/               bsmap.py (read/write maps), audio.py (onsets, beats, alignment),
                         metrics.py, analyze_corpus.py, difficulty.py,
                         placement.py (rhythm, moves, spots), figures.py (a song's dance
                         as figures), choreo.py (the parts that come back), one_saber.py
                         (One Saber levels), elements.py (arcs, chains,
                         bombs, walls), voice_arcs.py (arcs over the singing),
                         sabers.py (the preview's saber motion: bombs against the blades),
                         timing.py (blocks against the music, drift), create_song.py,
                         generate.py, merge.py, unmerge.py, check.py, audit.py (sync with the
                         music and the voice), fix_timing.py, fix_walls.py, fix_speed.py, fix_cubes.py,
                         fix_arcs.py, fix_wiki.py (the mapping wiki's limits), cover_art.py, restore.py (undo added levels and fixes),
                         swap_audio.py (your own recording under a song, a lead-in),
                         ladder.py (even out a difficulty spread), idle_walls.py, mapper_moves.py
                         (a mapper's favourite phrases), vocals.py (the separated voice),
                         align.py (lyric word times), look.py (environment and colours),
                         lightshow.py (the lights, made for each environment),
                         lead.py (a lead instrument's line), music_walls.py (walls on the
                         music, lean and crouch walls), loudness.py (the game's loudness),
                         game.py (the installed game's version: the file format),
                         upgrade_song.py (loudness, song length, quiet tails, [Custom], covers for older songs),
                         userpkgs.py, plugin_version.py (is this the newest version;
                         the update on your yes),
                         preview.py + preview_page.html + preview_gl.js (3D preview and review),
                         vendor/three (three.js, MIT, for the 3D view)
tools/                   audit.py (compare with human maps), show.py (read a level as text),
                         vendor_three.py (refresh the bundled three.js from its npm package),
                         selftest.py, footprint_check.py, evaluations against human maps,
                         demo/record_demo.py (rebuilds docs/preview.webp from a made-up track)
evals/                   three behaviour cases for `claude plugin eval`
docs/                    preview.webp (the moving picture above)
```

## Thanks

The 3D view is built on [three.js](https://threejs.org) by the three.js authors (MIT).

To the [BSMG wiki](https://bsmg.wiki/mapping/) and its contributors: their mapping guides are this
plugin's baseline, retold in its own words in `references/mapping-wiki.md`.

To the mappers whose levels taught it: nothing of their maps is included here,
only aggregate numbers. Get custom songs from [BeatSaver](https://beatsaver.com).
Only map music you have the right to use.

## License

MIT, except `skills/beat-saber-difficulties/references/mapping-wiki.md`: an adaptation of the BSMG
wiki's mapping documentation (© the BSMG wiki contributors), under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) like the wiki itself.
