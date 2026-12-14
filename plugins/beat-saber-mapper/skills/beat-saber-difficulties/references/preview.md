# The preview page

What `preview.py` shows (SKILL.md section F has the commands and the review loop).

- The page: the levels flying at you in real 3D (WebGL, with the three.js library that ships with
  the plugin; without WebGL it falls back to a 2D drawing) with the song, in the colours the game
  would use (the environment's palette from `references/environment-colors.json`, then the map's own
  colours, the boost colours while colour boost is on) and lit by its own lightshow, with the game's
  glow (bloom). The scene has five lights: the back lights, the structure's own lights, the left and
  right lasers and the centre lights. Each environment's basic lights and light groups light them by
  the game's own names for them (`references/environment-lights.json`: a newer environment's
  "Runway" and "Chevron" the centre, a laser on the left the left lasers, "Background" or "Towers" the
  back; a classic environment's types 0-4 as they are), and its other events by what they do there
  (ring spin and zoom, laser speeds, boost; switches such as a tower's height are left out). Light
  groups (v3 event box groups, a v4 lightshow file) are played as the game plays them: index filters,
  waves of light running through a group, spreads of brightness and turn (which leave a box's first
  event alone unless set to reach it), a later event box cancelling what an earlier one still had to
  come, transitions and their easing; each light shows half its elements' mean brightness and half the
  brightest, so one lit laser of sixteen still shows. Turning light groups swing the lasers and turn
  the structure. A level with no lightshow gets lights that pulse with the hits; in a level lit by
  light groups, a light its show leaves dark takes the brightest of the others, dimmer (the scene's
  shapes are not the environment's own). A show of more than 30,000 basic events plays coarser in time
  all through (each light's last event in each short step), and the report says so. Walls are clear
  boxes with white-hot edges glowing in the
  wall colour and crackling lines of light across their faces, as in the game (a very dark wall colour
  is lifted to a readable one, its hue kept, and the review panel says "walls too dark" when it is
  darker than any of the game's own schemes: the game all but hides such walls); bombs are dark glossy
  metal with a rim of the scene's light, so they show against a dark stretch too. The scene follows
  the map's environment: environments that look alike share one of eight scene families (square or
  triangle frame tunnels, crossing lasers over open space, spiral stairs, ray fans, open sky, a
  spooky graveyard, a concert stage). These are the plugin's own shapes after the game's look, not
  copies of its art; the review panel names the environment and family, and
  `preview.environment("NiceEnvironment")` shows the level in another one (null: back). Blocks are
  glossy and glowing, rise and turn into place as they come and split with sparks when cut; arcs,
  chains, bombs and walls glow; sabers are neon tubes with a trail, as in the game. E switches to
  the plain look (contact sheets always use it). Also: a level dropdown (Standard levels first, then
  One Saber, No Arrows and Lawless ones in their own sections, played with one saber where the mode
  has one; 360°/90° levels are not shown) with each level's 1-5 rating, a ⚠ count of problems and a
  · count of style notes; a review panel with stats (blocks per second, busiest 16/8/4 beats, swings
  per second, speed, reaction time, cut turns: degrees a cut turns from swinging straight back, part
  of the rating; saber travel: lanes and rows the hands move a second, for comparison) and the
  **problems list** (click one to jump there): every problem check.py reports for the level, by its
  own rules (flow breaks too), and the page's own bombs on an arc's path (SKILL.md section F lists
  them, and check.py's notes it leaves out); problem blocks pulse yellow and are marked on the
  timeline (a wall's, a bomb's or an NJS event's problem has no block: its moment is marked). Besides
  the playing rules the review measures each level's timing against the song
  (`timing.py`, as check.py does): blocks with no sound under them and blocks off the beat on a faint
  sound (in levels made from the audio), and a level or a stretch of it that comes early or late (in
  any level: both an error); the first page of a song takes a few seconds longer while its audio is
  measured. **Sabers** (H): both blades swing through every cut (as real players move: the hands
  close to the body and the blade turning about the hand, from raised against the cut, through the
  block, to along it; between cuts it stays where the last cut left it, and relaxes low and forward
  in pauses; on an arc the blade follows the arc from its head to its tail. Hard on strong beats:
  raised past upright, a late whip, a lunge, a rebound and a dip of the body; lighter, shorter
  swings on soft ones; the strength comes from the song's audio and the map's accents,
  `preview.cutStrengths()`), so resets, long reaches and hands crossing are easy to see.
  Side-by-side compare of two levels (⇆ in the level list or Shift with the level's key), speed
  0.25-1, **hit sounds** (on by default, T or the switch turns them off: a drum-like kick and snare
  with a short sword cut on every cut, as hard as the cut, panned to the hand; made in the page, not
  the game's own sounds). The view options (effects, sabers, dodge, style notes, review panel) are
  switches in the View dropdown at the top right. **Defaults:** every view option on, hit sounds on,
  and the page opens paused on Hard (or the level nearest to it) at the start of the song; change
  these only when the user asks (`--difficulty`, or address settings such as `&sabers=0`).
  `--difficulty` takes a level's name as the address's `level=` does (`Expert+`, `expertplus`,
  `OneSaber-Expert`, `One Saber Expert`); a name the song has no level for opens the default, and the
  report says so and lists the levels. A page
  that another song's server takes over starts afresh like that too. Every control shows its key
  beside it (Space, ←/→, 1-9 and 0 for the first ten levels, N/B next/previous problem, −/+ speed,
  E, H, D, Y, S, T, F); the bottom bar uses icons for speed, hit sounds and volume. The 3D view
  fills the window: a song card (cover, artist, mapper, BPM) and the level picker float on top, the
  player dock (scrubber with time on hover) at the bottom, and both fade while the song plays
  untouched.
  Dodge: the view leans and crouches out of the walls' way, and the sabers ease aside around bombs:
  where a blade's own path would come nearer than 0.4 m to a bomb's centre as it passes (its spikes
  reach 0.3 m), the hand moves the blade aside in the cutting plane the smallest way that keeps all
  of it 0.4 m off (16 ways round, the way away from the bomb first), easing in and out over a
  quarter second (the body stays; a cluster of bombs is one thing to keep clear of, and a blade
  cutting a block close by stays on its block: that bomb is marked). `sabers.py` moves the sabers the
  same way in Python, so check.py, fix_cubes.py and the song builder see what the page shows.
