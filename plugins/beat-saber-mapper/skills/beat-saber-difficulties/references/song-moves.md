# Giving a song its own moves

A level feels like *that song* when its blocks make the player do what people do to it: the dance
in its video, the way the singer moves, or the story the video tells. Human mappers who know a
song's dance write it into their levels count by count: the arms go where the dancers' arms go,
on the counts the dancers hit. This page is the method. The skill ships no moves for any
particular song; you work them out for the song in front of you, and they are saved with that
song.

Without a moves file the generator still works: it uses general moves for the song's type of
music (`moves/library.json`) mixed with patterns common to human maps. Do this step for every
new song once the user said yes to the video (below), and always tell them which of the two was
used.

The moves of one song never shape another: each song's figures come from its own video and are
kept in its own folder.

## 1. Look at the song's video

Only with the user's yes, asked once per task for all its songs, before you open YouTube or any
other video page (SKILL.md, "First, once per task"). With a no, skip this page and open no video,
a live performance included: build without a moves file (general moves for the song's type of
music), and say so.

1. Find the song's **official music video** (the artist's own channel; not fan edits,
   lyric videos or dance covers). Never download the video; just watch it. **Which
   browser** (see "Getting to the video" below): the user's own browser when you can drive
   it (Claude in Chrome), since it is already past the video site's cookie wall and signed
   in; otherwise a built-in browser pane. You read the picture: the sound can stay muted.
2. First an overview: where in the video is there dancing, and what kind (a group routine in the
   chorus, the singer walking and gesturing in the verses, a story with no dance)? The player's
   storyboard thumbnails laid out in one grid show it quickly; or seek through the video.
3. No official video, or only a still image? Use an official live performance. No dancing at
   all (a story video, a car chase)? Take the figures from what the video shows (the gestures of
   the story, how the instruments are played), and set `"no_dance": true`. Nothing usable? Skip
   this page and say so.

### Getting to the video

A fresh browser (a built-in pane, a new profile) often stops at the video site's cookie
page ("Before you continue"). Choose the most private option there yourself ("Reject all"):
it declines extra tracking, agrees to nothing, and the video plays the same. Never press
"Accept all" for the user.

If the page still will not play the video (a sign-in wall, an "are you a robot" check, an age
gate, a page that keeps coming back), do not try to get around it and do not stop silently.
Ask the user with a multiple-choice question (your question tool, with buttons), and say in it
exactly what you want the browser for: "to watch the official video of <song> on <site>,
about 10 to 30 moments, for the dance moves and colours; nothing is downloaded, nothing is
signed in to or changed in your account". Offer:

- **Use my own browser**: you continue in the user's real browser (Claude in Chrome), which is
  already past the wall. If its tools are not connected, say how to connect it.
- **I'll get past it here**: the user clicks through (or signs in) in the built-in pane
  themselves, then tells you to go on. Never type a password for them.
- **Skip the video**: work out the moves and colours from the song itself (step 1.3, and
  `song-look.md`'s "No video" path), and say so in the report.

The answer holds for the task's other songs too: do not ask again for each.

## 2. Read the dance count by count

A dance is made of counts: the dancers hit a position on a beat (or half a beat) and move on to
the one after. Read it the same way.

1. **The counts in the video.** You need the song's tempo (the build's report or `--dry-run`
   gives `bpm`; a song in the library has it in its Info.dat) and one moment in the video where a
   bar starts: a big drum hit, the first word of the chorus, a jump that lands on the beat. From
   that time T the counts are at T + k x 60 / bpm. A video whose song starts later than the video
   (a spoken intro, a film before the song) or is another edit: find where the song's parts are
   in it first, by the words sung or the picture.
   **Write that bar line in the file** (`"bar_line"`, section 6), checked in three places far
   apart (the intro, a chorus, the last part): beat 1 is where the song's parts start, a drop comes
   in, the music stops for a break or the kick comes back after one, where the chorus's first
   strong word lands (not its pickup), and where the video's cuts and the dancers' counts start.
   The levels count their bars from it, so every figure's first count lands on the music's beat 1
   as the dancers dance it (without it the build guesses beat 1 from the bass drum and the song's
   changes, and a guess a beat off puts every figure a beat late). Start from the beat the build
   counts its bars from when the beat model is installed (the report's `bars_from` "the beat model's
   downbeats" and `bar_starts_on_beat`, on its beats): of 39 songs' bar lines read from the
   music and the video, 6 were half a beat off (read on a beat tracked on the off-beats), each on
   the beat before or after the model's; where the model put beat 1 on another beat of the bar (4
   songs), one reading was two beats off (the sung lines started on the model's beat 1 and the
   bass changed its chord there), the other 3 were right (the phrases' loudest words on it, the
   lines' pickups into it, the clap). Write another beat 1 only where the music shows it clearly
   (where the lines start and their strong words land, where the bass changes chord), and put it
   on a beat the song was tracked on, not between two. Where
   the music puts in a shorter or longer bar, so that its bars count from another beat after it, add
   that beat 1 to `"bar_changes"`.
2. **Step through them.** Pause, set the time to each count (`video.currentTime` in the page),
   and look where the arms are. A bar or two of frames side by side (a contact sheet) shows a
   whole figure in one picture. Look at half counts where the dance moves on them.
3. **Write each count as a pose** (below): where each hand *arrives* on that count and which way
   it travelled to get there. In a dance both arms move on most counts (one thrown up while the
   other drops, both swung out to one side, both dropped): each arm that moves gets a block, so
   most of a dance's poses are two-hand ones. A hand that stays put (on the hip, holding the
   microphone) gets none; a hand that holds a shape on the count (a claw, a fist up, a point) is
   a dot where it is held.
4. **The picture as a mirror.** The dancers face the camera: write what you see as it is, a hand
   on the left of the picture is the player's left hand (red), as a class follows a teacher who
   faces it.
5. **Group the counts into figures**: one or two bars of the dance that come back (a step, a
   signature move), each with a name and where you saw it. A routine danced straight through
   (the chorus dance, two to four bars) is one figure, its counts in the order danced (8 to 16
   poses), not a string of one-bar steps: the level dances it through as the dancers do, and again
   where that part of the song comes back. A dance video gives 8 to 15 figures; a video with
   little dance 3 to 6, from the singer's gestures or the story.
6. **Note where each is danced**: the song's parts (intro, verses, chorus, bridge, the dance
   break) and the figures danced in each, in the song's own time (below). A signature move danced
   on a line of the lyrics (the chorus's title words, a shout) is noted by those words, and on
   which word it starts: the levels start it on the beat that word is sung on, every time it is
   sung (section 4). A file with figures and no sections dances them in turn all through the song,
   whatever the video does where (the report's `move_notes` says so): always add sections.
7. **Watch the body too**: where the dancers lean to one side, sway from side to side or go down
   (a squat, a crouch, a bounce down low) on a count, mark it on that count's pose (below): walls
   make the player lean and crouch there with them.

## 3. Poses and figures

A pose is the grid seen from the player, top row first, four lanes each, rows split by `|`:

```
"...E|....|z..."    left hand low on the left cutting down-left, right hand high on the
                    right cutting up-right: a diagonal stretch
".uU.|....|...."    both hands thrown up over the head
"....|....|.dD."    both hands dropped low in front
"-"                 a count with no block
"....|....|.dD.|v"  both hands dropped low in front as the body goes down
```

- One letter per block: `u` up, `d` down, `l` left, `r` right, `q` up-left, `e` up-right,
  `z` down-left, `c` down-right, `o` a dot (any way). Lower case is the left hand (red), upper
  case the right hand (blue); `.` is an empty cell. (`tools/show.py` prints levels with the same
  letters.)
- The cut is the way the hand travels **into** the count: an arm thrown up is `u` in the top
  row; an arm dropped is `d` in the bottom row; an arm swung out to the side is `l` or `r` at
  that side. Arms in a dance seldom travel straight up or down: thrown up and out is `q` or `e`,
  dropped down to one side `z` or `c`, swung across `l` or `r`; `u` and `d` are for an arm that
  really goes straight up or down (a fist punched up, hands dropped onto the knees).
- A move toward or away from the camera shows no way to cut in the grid: the arms swinging
  forward and back as the dancer walks or struts, a punch or push forward, a kick. Write what the
  body does with it: on each step of a walk the arms swing down and across with the body's sway,
  one way and then the other (`z` and `c`, the hands taking turns or both together); a hand
  punching or pushing forward, or holding a shape (a claw, a fist), is a dot; a snap or flick that
  closes a gesture goes the way the hand flicks (out to the side: `l` or `r`).
- Count the `u` and `d` letters when the figures are written: the human maps that dance the most
  (dance-pop songs mapped as dances) cut straight up or down on a tenth to a third of their blocks.
  The build's `move_notes` says so when a moves file's figures cut straight up or down more than
  a third of the time they are danced.
- The row is the hand's height: over the head the top row, out at shoulder height the middle row
  of an outer lane, down low the bottom row. The two arms are seldom at one height (one up while
  the other is down, one out to the side while the other is in front): a figure that stays in
  the bottom row is not how anyone dances.
- **The body's move**, after the three rows: `|<` the body leans to the left on this count, `|>` to
  the right, `|v` it goes down (a squat, a crouch, a dip low). The picture is a mirror here too: a
  lean to the left of the picture is the player's lean to the left. A lean gets a wall over the
  two lanes on the other side (the player leans away from it, the way the dancers lean), a move
  down a wall over the whole width at head height (from Hard on); on Easy and Normal a lean only
  where no block comes then (the mapping wiki). Mark the counts where the body really moves, a
  few in a figure (the lean of a sway, the drop of a bounce), not every count: walls come a few
  times a minute at most. Keep a leaning count's blocks on the side the body leans to, there and
  for a second after it (the wall stands on the other side, and a block coming soon behind a wall
  is hidden by it), and a count that goes down in the bottom row: `move_notes` names a mark whose
  own blocks stand where its wall would go ("gets no wall").
- A pose with no block can still have a move of the body: `"....|....|....|v"`.

A figure is a few poses, one per count:

```json
"wave_arms": {
  "about": "both arms rolling like waves, one after the other (video 0:48)",
  "poses": ["....|...E|....", "....|....|z...", "....|q...|....", "....|....|...C"]
}
```

- `"count"`: beats between one pose and the one after it. 1 (the default) is a pose on every beat; 0.5 on
  every half beat; 2 on every other beat (a slow figure).
- Poses at their own beats, for a figure off the even counts: `"poses": [[0, "...."],
  [1.5, "...."], [2, "...."]]` (beats from the figure's start).
- A figure lasts whole bars (4 beats each) covering its poses, or `"length"` beats. Its first
  pose is on the first beat of a bar, except in a section danced on its words (below): there it
  is on the beat its first word is sung on.

**Make them play well:**

- **Each hand swings back and forth** through a figure (forehand, backhand, forehand), and from
  its last pose into its first, since a figure is played several times in a row. A dot (`o`) is
  a swing too, the one the flow needs (the other way from the hand's cut before it), so the cut
  after a dot swings the other way from the dot: `d o d` flows, `d o u` does not. A hand cutting
  the same way twice in a row is turned over by the generator (the same spot, cut the other way);
  the report's `move_notes` lists them (naming the dot in between): redesign those where the
  dance allows it. A figure danced again right after itself (a one-bar figure always is, and
  one a part danced on its words names alone, which dances on to the bar line after its words) is
  danced the second time as written or mirrored, whichever the hands arrive set up for. When
  neither fits (a hand ends on the swing it starts on: down, up, down), it is danced upside down
  (arms thrown up come down) where that fits both hands, else as written with that hand's first cut
  turned over; `move_notes` says which: end that hand on the other swing.
- **Two hands on a count** where the dance moves both arms (thrown up, dropped, a wide sweep, a
  clap, one arm up while the other drops): they become two-hand hits, and a danced part of a
  human map has as many of them as single blocks. Both hands cutting the same way are laid out side by side
  like one wide blade (both down: next to each other in a row; both down-left: along the other
  diagonal), as human maps have them. Whole-body moves, both arms swinging the same way down to
  one side, are what players feel as the dance; one arm up and out while the other drops down and
  across (a stretch corner to corner) is the other shape dances are full of.
- **Figures join in any order** when each starts both hands on the forehand and ends them on the
  backhand: a part dances its figures in turn, and a figure the hands come into on the swing it
  starts on, as written and mirrored, is played upside down there (arms thrown up come down) or
  with a hand's first cut turned over. Start a figure on the pose where its arms come down (a
  figure danced over and over starts anywhere in its cycle); where the video's move starts with
  the arms going up, end the figure before it on the forehand instead. The build's `move_notes`
  counts the joins that flip.
- **Both hands in step.** Where the arms move together, keep them on the same swing (both
  forehand, then both backhand), so each two-hand pose arrives with both hands set up for it: a
  pose whose hands arrive on different swings is played with one hand (the hand set up for it;
  the other one's rest brings it back in step), never with the hands cutting it opposite ways.
- **Sideways cuts.** Both arms swung to the same side (a lean, a sway, a kick to the side) are a
  pair of side cuts stacked in the outer lane the swing goes to, the hand of that side on top, as
  human maps stack them (write them anywhere on that side: the generator stacks them). The two
  hands are on different swings there (the left hand cutting left is a backhand, the right
  hand's a forehand), and a sway from side to side (both left, both right, both left) keeps them
  so by itself. Where both hands come in on the same swing, a sway starts with the hand set up
  for it alone and goes on as written; a single such pair becomes a diagonal blade down or up to
  that side (write it as one where the dance dips or rises), and on Normal a pair of dots (the
  hands go any way: a human Normal dances its sway so). Both arms thrown open (left hand left,
  right hand right) are in step: side cuts at shoulder height in the outer lanes.
- **Never make the hands swing into each other** (left hand cutting right while the right hand
  cuts left on one row or neighbouring rows): the generator straightens such poses anyway. One
  arm high and the other low, crossing in front of the body, is an arm cross: write it two rows
  apart (top and bottom row) and it stays.
- **Crossed wrists** (the hands crossed in front of the body: crossed wrists, arms folded, a
  cross-armed pose): write the pose crossed, the left hand's block right of the
  right hand's, side by side in the bottom or middle row, both cutting down (or both up):
  `....|....|.Dd.`. From Hard on it is played crossed wherever the figure is danced (official maps
  cross the arms that way), always with both hands (other two-hand poses sometimes become one-hand
  hits), several in a row too; on Easy and Normal, and where the hands have no time to come into
  the cross, uncrossed.
- **Specific to this song.** The figures are what this video's dancers do, not a generic dance:
  a player notices when two songs share their moves.
- Use the top row and the diagonals freely: easier levels tone them down by themselves.
- The middle row of the two middle lanes is right in front of the player's eyes: a block there
  hides what comes next, so every level moves it (a diagonal a lane outward, any other cut to the
  bottom row, now and then the top one). Write arms held in front of the body low, or out to the
  sides, to have the pose played as written.

## 4. Sections: where each figure is danced

```json
"sections": [
  {"from": "0:00", "to": "0:42", "figures": ["wave_arms"], "about": "intro"},
  {"from": "0:42", "to": "1:10", "figures": ["off_step", "wave_arms"], "about": "verse 1"},
  {"from": "1:10", "to": "1:35", "figures": ["jump_clap", "off_step"], "about": "chorus"},
  {"words": "dolo vani", "figures": ["side_sway"], "bars": 2, "about": "the chorus's signature move"}
]
```

A section is placed by its time (`from`, `to`) or by the words it is danced on (`words`):

- **By its words**: the figures listed are danced from the beat the first of the words is sung on
  (the nearest beat; `"offset": -1` starts them a beat earlier, `0.5` half a beat later), one after
  the other, for `"bars"` bars (or the figures' own length), every place the lyrics sing those
  words. Write the words as the lyrics file has them (any case or punctuation; inside one line).
  Every place dances them the same way (the same variant: mirrored or not): each later place plays
  the first place's blocks again, bar by bar, where its music has a sound for each of them (a hit
  the singer comes in a sixteenth earlier or later takes the sound there); the beats before the
  words, which set the hands up, are each place's own where the first place's do not fit. The time
  sections and the rest of the song never use these figures. Its counts are the dance's: no count of it is
  given up to set the hands up for a hook, and on a hook word its two-hand pose stays (anywhere
  else a hook is a powerful down double): write the count the hook word falls on as the dancers do
  it, a down double where they come down hard. The beats of the first bar before the word are
  played at the level's pace, setting the hands up for the first pose, and the dance goes on to the
  bar line after its last bar (its figures again). This is how a signature move lands where the
  video dances it: the chorus's dance starting on the title words, a pose struck on a shouted word.
  The build's word aligner times the word; where it is not sure, the line's own time tags do (the
  report's `moves_on_words` lists where each was danced, `~` for those; `^` where the first word is
  sung about half a beat from a beat, a pickup: the nearer beat then depends on a few hundredths of a
  second, so one place can start a beat earlier than the next. Place such a section by a later word
  of the line that is sung on a beat, with an offset back to where the video dances it: "tolu vani"
  with `-2` rather than "Kesu mira tolu vani" whose "Ke-" comes on the half beat before the bar),
  also where a line's first
  word the aligner placed lies half a second or more from where the line starts (a backing voice
  over it can mislead it, or it stretched the word back to the line before) and no sure word follows
  it closely. A later word of a line
  the aligner is not sure of stays where it put it when it is sure of a word after it; else the line's
  words are spread over it only as far as the aligner's last word of it (a line with no time tag after
  it before a long instrumental runs on to the next one). A place where the words
  are sung but the video does not dance the move (the title sung over the intro, a last line the
  dancers do something else on) is left out with `"except": ["0:06.00"]`: the song times (as
  `from` and `to`) of those places, each within 1.5 s of where its first word is sung. A song with
  no lyrics, or words they never sing, dances them nowhere (the report says so): place that section
  by its time instead.

- `from` and `to` are the song's time (m:ss), as the audio file you build from plays it, like
  the lyrics' time tags: the build moves them by the silence it adds before the music, as it
  does the lyrics. For a song already in the library, as its audio plays.
- A section plays its figures in turn, in the order listed, each for its length (a one-bar
  figure twice in a row; `"repeat": 1` dances each one-bar figure once, in turn, where the video
  does one move a bar: a hair whip, then a kick, then the whip again; up to 4), also where its
  music repeats inside the part (a bar there replays an earlier bar's blocks only where it dances
  the same figure at the same place: no need to split a part to get its later figures danced). A long section
  with few figures (the dancers walk for a minute, or little of it was seen) mixes the song's other
  figures in between.
- The parts with no section play the figures no section names (or all of them), in turn, a one-bar
  figure twice in a row, never the ones only danced on their words. `move_notes` judges the joins
  these parts and the long sections' mixing dance as it does a section's.
- A part of the song that comes back (the chorus again) plays its earlier figures again,
  on the same counts, and replays their blocks (the same on Easy and Normal; the same, mirrored or
  turned on harder levels), as human mappers repeat their patterns. Where the video dances it
  otherwise, give that part its own section naming its figures: it dances those instead.

## 5. How the levels play them

- Every level of the song plays the same figures. The rhythm takes the counts the figures put a
  pose on first, but stays on the music: a count with no sound under it gets no block.
- Easier levels play fewer of the counts, keep the blocks to the spots and cuts they allow, and
  play a two-hand pose with one hand more often (two hands kept: Easy 30%, Normal 60%, Hard 85%,
  Expert and Expert+ all).
- Between the counts a danced bar has only what the singing needs (a hook, a sung line's last
  word, a word sung twice) and, on Expert, a few hits on the music's strongest sounds there;
  Expert+ takes as many as its pace needs. Two hits between two counts are one hand's swing
  there and back, so the next pose comes as written; after a single one that hand cuts its next
  blocks turned over (the same spots, the other way) until a later swing sets it back, and it sits
  out a two-hand pose whose arms move together (the other hand plays it alone), which sets it
  back too.
- One Saber levels (`--one-saber`) dance the same figures with one saber: on a pose's count it
  heads for one arm's side, then the other's, mostly cutting that arm's way; it keeps to the
  sideways and diagonal cuts one saber flows with, whatever cuts the figures have.
- The song's strong moments still come first: the hook, the finale and the ending's figure, the
  line ends sung on a breath (how-levels-are-built.md).
- **The body's moves** (`|<`, `|>`, `|v`) become walls where the level dances them, as the play
  dances them (a mirrored play leans the other way), each a little after its count (the body is
  slower than the hands), before any other wall to lean or crouch: a lean wall over the two lanes
  on the other side (head height where the blocks come back to those lanes' lower rows soon after),
  a crouch wall over the whole width. Only where nothing is in the wall's way
  and no cut swings toward it; crouches from Hard on, at least 3 s apart; on Easy and Normal leans
  only between phrases; a few times a minute at most (official maps' median of walls to move
  for). The report's `body_walls` says for each level how many got their wall, and why the others
  did not.

## 6. The file

```json
{
  "version": 3,
  "song": "Example Artist - Example Song",
  "source": "Official music video on the artist's channel, read count by count on its beat (124 BPM)",
  "bar_line": "0:12.41",
  "figures": {
    "wave_arms": {
      "about": "both arms rolling like waves, one after the other (video 0:48)",
      "poses": ["....|...E|....", "....|....|z...", "....|q...|....", "....|....|...C"]
    },
    "off_step": {
      "about": "one step each beat, a shoulder drop just before beat 3 (video 1:02)",
      "poses": [[0, "....|....|.d.."], [1.5, "....|....|..D."], [2, "....|.u..|...."], [3, "....|..U.|...."]]
    },
    "jump_clap": {
      "about": "a clap low in front from a crouch, then a jump with both arms thrown up and out (video 1:12)",
      "count": 2,
      "poses": ["....|....|.dD.|v", "q..E|....|...."]
    },
    "side_sway": {
      "about": "both arms swung down and up on one side as the body leans that way, then on the other (video 1:20)",
      "poses": ["....|....|zZ..|<", "....|qQ..|....", "....|....|zZ..", "q..E|....|....",
                "....|....|..cC|>", "....|..eE|....", "....|....|..cC", "q..E|....|...."]
    }
  },
  "sections": [
    {"from": "0:00", "to": "0:42", "figures": ["wave_arms"], "about": "intro"},
    {"from": "0:42", "to": "1:10", "figures": ["off_step", "wave_arms"], "about": "verse 1"},
    {"from": "1:10", "to": "1:35", "figures": ["jump_clap", "off_step"], "about": "chorus"},
    {"words": "dolo vani", "figures": ["side_sway"], "bars": 2, "about": "the chorus's signature move, on its words"}
  ]
}
```

Only `figures` is required (but without `sections` the figures are danced in turn everywhere). `source`, `about` and the sections' `about` are for the user: they
show where the moves came from. `bar_line` (song time, m:ss.xx, like `from` and `to`) is a beat 1
of the music's bars (section 2): the levels count their bars from it, and the report's `bars_from`
says so (`bar_notes`: a bar line that falls between the beats the song was tracked on, read half a
beat off the music's beat: the levels take the one of the two beats the beat model's downbeats fall
on, else the nearest; and one the model's downbeats clearly put on another beat of the bar, kept,
to be checked). `bar_changes` (a list of song times) are the beat 1s
just after the music puts in a shorter or longer bar: the levels keep the bars of the part that
lasts longest, and a part that counts its bars from another beat dances its figures across its bar
lines (the report's `bar_notes` names those parts). Add `"no_dance": true` when the video had no dancing (a note for
whoever reads the file; the tool does not use it).

Version 2 files (no body marks, sections by time only) read as before.

**Older moves files** (`move_defs`: moves of steps, `{"L": [x, y, dir], "R": [x, y, dir]}` one
per hit, with no counts) still work: their steps are played hit by hit, and their two-hand steps
go on the song's strong beats. Write new ones as figures. A figure can hold such steps too
(`{"steps": [...]}` in place of `poses`), danced hit by hit: `mapper_moves.py --add` puts the
phrases a human mapper used most into a file with figures so (`mapper_1`, ...), named by no
section, so they are danced where no section is and in between a long section's few figures.

## 7. Use it

```
python scripts/create_song.py "<audio file>" --out "<CustomLevels>" --moves "<moves file>"
python scripts/create_song.py --into "<song folder>" --moves "<moves file>"
```

The file is copied to `<song folder>/.bsmapper/moves.json` (its sections moved onto the song's
audio), so it stays with the song. Later runs on that song find it by themselves, for example to
rebuild its levels after you improve the moves:

```
python scripts/create_song.py --into "<song folder>" --replace
```

The report's `moves` line says "this song's own moves" when the file was used, or
"general <type> moves" when it was not; `move_notes` lists what to redesign; `moves_on_words`
where each section danced on its words was danced; each level's `body_walls` how many of the
dance's leans and crouches got their wall. A file that cannot be read stops the build and says what
is wrong (a pose that is not three rows of four, a section naming a figure the file does not have,
a section with both a time and words). A key the file does not know (misspelt, or one of the other
kind of section's, such as `bars` in a section placed by its time) is left out, and `move_notes`
names it. `restore.py` removes generated levels but keeps the
song's own files (moves, look, lyrics).

## 8. Check the result

Read a busy part of a level as text and see whether the figures show up:

```
python <plugin>/tools/show.py "<song folder>" Hard --from 64 --bars 8
```

Then ask the user to play one level before you build the rest.
