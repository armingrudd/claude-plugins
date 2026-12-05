# Giving a song its own moves

A level feels like *that song* when its hits follow what people do to it: the dance in its
video, the way the singer moves, or the story the video tells. This page is the method. The
skill ships no moves for any particular song; you work them out for the song in front of
you, and they are saved with that song.

Without a moves file the generator still works: it uses general moves for the song's type of
music (`moves/library.json`) mixed with patterns common to human maps. Do this step for every
new song once the user said yes to the video (below), and always tell them which of the two was
used.

## 1. Look at the song's video

Only with the user's yes, asked once per task for all its songs, before you open YouTube or any
other video page (SKILL.md, "First, once per task"). With a no, skip this page and open no video,
a live performance included: build without a moves file (general moves for the song's type of
music), and say so.

1. Find the song's **official music video** (the artist's own channel; not fan edits,
   lyric videos or dance covers). Never download the video; just watch it. **Which
   browser** (see "Getting to the video" below): the user's own browser when you can drive
   it (Claude in Chrome), since it is already past the video site's cookie wall and signed
   in; otherwise a built-in browser pane.
2. Look at about 10 to 30 moments spread over the whole video. A fast way: read the
   player's storyboard thumbnails and lay many of them out in one grid, then zoom into the
   parts with movement. Or pause and seek (`video.currentTime`) and look frame by frame.
3. Write down what the body does and when, in plain words: "0:52 both arms thrown up",
   "1:20 side steps with the hands low", "2:10 points at the camera with the right hand".
4. No official video, or only a still image? Use an official live performance. No dancing at
   all (a story video, a car chase)? Act out what the video shows, or how the instruments
   are played, and set `"no_dance": true`. Nothing usable? Skip this step and say so.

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
- **Skip the video**: work out the moves and colours from the song itself (step 4, and
  `song-look.md`'s "No video" path), and say so in the report.

The answer holds for the task's other songs too: do not ask again for each.

## 2. Turn what you saw into moves

Aim for **4 to 8 moves**, each **2 to 6 steps**. One step is one hit moment.

A step puts one hand, or both, on the 4 x 3 grid:

```
{"L": [x, y, dir]}                    left hand (red)
{"R": [x, y, dir]}                    right hand (blue)
{"L": [x, y, dir], "R": [x, y, dir]}  both hands at once
```

- `x`: lane 0 to 3, left to right. `y`: row 0 to 2, bottom to top.
- `dir`: 0 up, 1 down, 2 left, 3 right, 4 up-left, 5 up-right, 6 down-left, 7 down-right.

How to design them:

- **Make them flow.** The moves that feel best are big, continuous motions from the video
  (reaching up to the light, swimming strokes, rolling like waves, drifting through smoke): each
  hand swings back and forth (forehand, backhand), mostly travelling to a new spot along a
  diagonal or side to side so one hit leads into the next (a steady down-up on one spot, like
  hooves or a strum, is fine too). The report's `move_notes` lists moves where a hand swings
  the same way twice in a row: redesign those.
- **Follow the singing** where the song is carried by a voice or a solo instrument: take moves
  from what the singer does on the long notes, and keep two-hand steps for the big words.
  (The generator already leans its hits a little towards sung notes, puts arcs on notes
  held over a gap and arced bursts (one saber, rapid cubes linked by arcs) on syllables the
  singer repeats quickly.)
- **Strong steps come down.** A move's two-hand step lands on the song's strong moments, so
  design it as a down cut side by side in the middle (or both hands down on one row): it feels
  powerful. A step that is too weak for a strong moment (sideways, mixed rows) is replaced by a
  stronger shape there.
- **Show the shape, not every cube.** The generator bends each step to the hand's
  forehand/backhand flow and moves it to a spot human mappers use (down cuts end up in the
  bottom row, nothing at eye height in the middle on easier levels). You set where the arms
  go and which way they travel.
- **Give a move one two-hand step where the dance has one** (arms thrown up, a clap of the
  hips, a wide sweep). It becomes the hit on the song's strong beats.
- **Whole-body gestures make the best two-hand steps.** Where the dancers swing both arms the
  same way (down to one side, up to the other: a dance's signature move), write a sweep: both
  hands cutting the same diagonal way side by side, as in `{"L": [0, 1, 6], "R": [1, 0, 6]}`
  (both down-left) or `{"L": [2, 2, 5], "R": [3, 1, 5]}` (both up-right). Players feel the dance
  in them; maps that feel like their song's dance make a quarter or more of their doubles sweeps.
  The generator adds a few sweeps of its own from Hard up; the moves' own make them this song's.
- **Let each hand alternate** down/up or out/in inside a move, so it flows.
- **Never make the hands swing into each other** (left hand cutting right while the right
  hand cuts left). The generator straightens such steps anyway.
- **Make the moves different from each other** and specific to this song. A player notices
  when two songs share their moves.
- Use the top row and diagonals freely; easier levels tone them down by themselves.

## 3. The file

```json
{
  "song": "Example Artist - Example Song",
  "source": "Official music video on the artist's channel (YouTube), looked through frame by frame",
  "observed": [
    "0:40 the singer points at the sky with one arm",
    "1:10 dancers step side to side, arms swinging low",
    "2:05 everyone throws both arms out wide, then drops them"
  ],
  "move_defs": {
    "sky_point": {
      "about": "one arm up to the sky, the other low, then swap",
      "steps": [{"R": [3, 2, 0]}, {"L": [1, 0, 1]}, {"R": [3, 0, 1]}, {"L": [0, 2, 0]}]
    },
    "side_step": {
      "about": "stepping side to side with the arms swinging low",
      "steps": [{"L": [0, 0, 2]}, {"R": [2, 0, 2]}, {"L": [1, 0, 3]}, {"R": [3, 0, 3]}]
    },
    "arms_out": {
      "about": "both arms thrown out wide, then down one after the other",
      "steps": [{"L": [0, 1, 2], "R": [3, 1, 3]}, {"L": [1, 0, 1]}, {"R": [2, 0, 1]}]
    }
  }
}
```

Only `move_defs` is required. `source` and `observed` are for the user: they show where
the moves came from. Add `"no_dance": true` when the video had no dancing (a note for
whoever reads the file; the tool does not use it).

## 4. Use it

```
python scripts/create_song.py "<audio file>" --out "<CustomLevels>" --moves "<moves file>"
python scripts/create_song.py --into "<song folder>" --moves "<moves file>"
```

The file is copied to `<song folder>/.bsmapper/moves.json`, so it stays with the song.
Later runs on that song find it by themselves, for example to rebuild its levels after you
improve the moves:

```
python scripts/create_song.py --into "<song folder>" --replace
```

The report's `moves` line says "this song's own moves" when the file was used, or
"general <type> moves" when it was not. `restore.py` removes generated levels but keeps
the song's own files (moves, look, lyrics).

## 5. Check the result

Read a busy part of a level as text and see whether the shapes you designed show up:

```
python <plugin>/tools/show.py "<song folder>" Hard --from 64 --bars 8
```

Then ask the user to play one level before you build the rest.
