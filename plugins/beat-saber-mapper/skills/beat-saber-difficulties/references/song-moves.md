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
   break) and the figures danced in each, in the song's own time (below).

## 3. Poses and figures

A pose is the grid seen from the player, top row first, four lanes each, rows split by `|`:

```
"...E|....|z..."    left hand low on the left cutting down-left, right hand high on the
                    right cutting up-right: a diagonal stretch
".uU.|....|...."    both hands thrown up over the head
"....|....|.dD."    both hands dropped low in front
"-"                 a count with no block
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
  pose is on the first beat of a bar.

**Make them play well:**

- **Each hand swings back and forth** through a figure (forehand, backhand, forehand), and from
  its last pose into its first, since a figure is played several times in a row. A dot (`o`) is
  a swing too, the one the flow needs (the other way from the hand's cut before it), so the cut
  after a dot swings the other way from the dot: `d o d` flows, `d o u` does not. A hand cutting
  the same way twice in a row is turned over by the generator (the same spot, cut the other way);
  the report's `move_notes` lists them (naming the dot in between): redesign those where the
  dance allows it.
- **Two hands on a count** where the dance moves both arms (thrown up, dropped, a wide sweep, a
  clap, one arm up while the other drops): they become two-hand hits, and a danced part of a
  human map has as many of them as single blocks. Both hands cutting the same way are laid out side by side
  like one wide blade (both down: next to each other in a row; both down-left: along the other
  diagonal), as human maps have them. Whole-body moves, both arms swinging the same way down to
  one side, are what players feel as the dance; one arm up and out while the other drops down and
  across (a stretch corner to corner) is the other shape dances are full of.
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
  {"from": "1:10", "to": "1:35", "figures": ["jump_clap", "off_step"], "about": "chorus"}
]
```

- `from` and `to` are the song's time (m:ss), as the audio file you build from plays it, like
  the lyrics' time tags: the build moves them by the silence it adds before the music, as it
  does the lyrics. For a song already in the library, as its audio plays.
- A section plays its figures in turn, in the order listed, each for its length (a one-bar
  figure twice in a row). A long section with few figures (the dancers walk for a minute, or
  little of it was seen) mixes the song's other figures in between.
- The parts with no section play the figures no section names (or all of them).
- A part of the song that comes back (the chorus again) plays its earlier figures again,
  on the same counts, and replays their blocks (the same on Easy and Normal; the same, mirrored or
  turned on harder levels), as human mappers repeat their patterns.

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

## 6. The file

```json
{
  "version": 2,
  "song": "Example Artist - Example Song",
  "source": "Official music video on the artist's channel, read count by count on its beat (124 BPM)",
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
      "about": "a jump with both hands thrown up, then a clap low in front (video 1:12)",
      "count": 2,
      "poses": [".uU.|....|....", "....|....|.dD."]
    }
  },
  "sections": [
    {"from": "0:00", "to": "0:42", "figures": ["wave_arms"], "about": "intro"},
    {"from": "0:42", "to": "1:10", "figures": ["off_step", "wave_arms"], "about": "verse 1"},
    {"from": "1:10", "to": "1:35", "figures": ["jump_clap", "off_step"], "about": "chorus"}
  ]
}
```

Only `figures` is required. `source`, `about` and the sections' `about` are for the user: they
show where the moves came from. Add `"no_dance": true` when the video had no dancing (a note for
whoever reads the file; the tool does not use it).

**Older moves files** (`move_defs`: moves of steps, `{"L": [x, y, dir], "R": [x, y, dir]}` one
per hit, with no counts) still work: their steps are played hit by hit, and their two-hand steps
go on the song's strong beats. Write new ones as figures.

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
"general <type> moves" when it was not; `move_notes` lists what to redesign. A file that cannot
be read stops the build and says what is wrong (a pose that is not three rows of four, a section
naming a figure the file does not have). `restore.py` removes generated levels but keeps the
song's own files (moves, look, lyrics).

## 8. Check the result

Read a busy part of a level as text and see whether the figures show up:

```
python <plugin>/tools/show.py "<song folder>" Hard --from 64 --bars 8
```

Then ask the user to play one level before you build the rest.
