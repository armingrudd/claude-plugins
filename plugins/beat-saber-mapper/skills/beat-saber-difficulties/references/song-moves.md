# Giving a song its own moves

A level feels like *that song* when its hits follow what people do to it: the dance in its
video, the way the singer moves, or the story the video tells. This page is the method. The
skill ships no moves for any particular song; you work them out for the song in front of
you, and they are saved with that song.

Without a moves file the generator still works: it uses general moves for the song's type of
music (`moves/library.json`) mixed with patterns common to human maps. Do this extra step when
the user cares about the result, and always tell them which of the two was used.

## 1. Look at the song's video

1. Find the song's **official music video** (the artist's own channel; not fan edits,
   lyric videos or dance covers). Use the user's browser. Never download the video; just
   watch it.
2. Look at about 10 to 30 moments spread over the whole video. A fast way: read the
   player's storyboard thumbnails and lay many of them out in one grid, then zoom into the
   parts with movement. Or pause and seek (`video.currentTime`) and look frame by frame.
3. Write down what the body does and when, in plain words: "0:52 both arms thrown up",
   "1:20 side steps with the hands low", "2:10 points at the camera with the right hand".
4. No official video, or only a still image? Use an official live performance. No dancing at
   all (a story video, a car chase)? Act out what the video shows, or how the instruments
   are played, and set `"no_dance": true`. Nothing usable? Skip this step and say so.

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

- **Show the shape, not every cube.** The generator bends each step to the hand's
  forehand/backhand flow and moves it to a spot human mappers use (down cuts end up in the
  bottom row, nothing at eye height in the middle on easier levels). You set where the arms
  go and which way they travel.
- **Give a move one two-hand step where the dance has one** (arms thrown up, a clap of the
  hips, a wide sweep). It becomes the hit on the song's strong beats.
- **Let each hand alternate** down/up or out/in inside a move, so it flows.
- **Never make the hands swing into each other** (left hand cutting right while the right
  hand cuts left). The generator straightens such steps anyway.
- **Make the moves different from each other** and specific to this song. A player notices
  when two songs share their moves.
- Use the top row and diagonals freely; easier levels tone them down by themselves.

## 3. The file

```json
{
  "song": "Example Song - Example Artist",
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
the moves came from. Add `"no_dance": true` when the video had no dancing.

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
the moves file.

## 5. Check the result

Read a busy part of a level as text and see whether the shapes you designed show up:

```
python <plugin>/tools/show.py "<song folder>" Hard --from 64 --bars 8
```

Then ask the user to play one level before you build the rest.
