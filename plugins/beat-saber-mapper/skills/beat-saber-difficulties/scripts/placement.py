"""Audio -> blocks: which moments get a hit, which hand, which way, where.

How a level is built (each difficulty on its own, with its own random seed):

1. Rhythm. Hit moments are chosen on the beat grid, bar by bar. Strong places in the bar
   come first (beat 1, then 3, then 2 and 4, then half and quarter beats), so easy levels
   keep a steady pulse and harder ones add the music's syncopation. Loud sections get more
   hits, quiet ones fewer, silent ones none.
2. Moves. Every bar plays a short move: one of the song's own moves (a moves file kept with the song,
   or general moves for its type of music), or an idiom: a 4-hit pattern that many human-made
   maps share (learned by analyze_corpus.py). Idioms are picked so that they continue each
   hand's forehand/backhand flow as they are.
3. Accents. The strongest beats (loud, bass drum, or a singer coming in strong on the beat) get
   both hands at once: on the very strongest both swing
   the same way; the rest use other two-hand shapes human maps use (more of those on harder
   levels). A song move's own two-hand step is used when it fits.
4. Spots. Every block is put on a spot human mappers use for that hand and swing at that
   difficulty, the one closest to what the move asks for (e.g. down cuts sit in the bottom
   row, like 96-100% of them do in official maps), within the hand's reach.
5. Safety. Never crossed hands, never hands swinging into each other, never a block on the
   side another block's swing enters from; no top row on Easy/Normal, no blocks at eye height
   in the two middle lanes below Expert (they hide what comes next).
"""
from __future__ import annotations

import json
import re
import bisect
import math
import zlib
from pathlib import Path

import userpkgs  # noqa: F401  (python -I: the user's own packages folder)
import numpy as np

import audio as A
import choreo
import figures as FG
import music_walls as MW
import timing as TM
from bsmap import (DIR_VEC, FLIP, Level, Note, arm_cross, blocked_entry, clear_entry_sides, entry_cells, entry_window,
                   offset_for_reaction, opposite_cuts, swing_parity)
from metrics import SWING_MERGE_S, swings

MIRROR_DIR = {0: 0, 1: 1, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 8}
FORE = {0: {1, 3, 6, 7}, 1: {1, 2, 6, 7}}   # forehand directions per hand (red 0, blue 1)
DOWN_CUTS = (1, 6, 7)     # cuts coming down (straight or diagonally): a hook's and a shout's double, as audit.py looks for it
BACK = {0: {0, 2, 4, 5}, 1: {0, 3, 4, 5}}
STRAIGHT = {4: 0, 5: 0, 6: 1, 7: 1}
SIDEWAYS = {4: 2, 5: 3, 6: 2, 7: 3}     # a diagonal's sideways half
DIAG_TO_SIDE = {"Easy": 0.3, "Normal": 0.3, "Hard": 0.3, "Expert": 0.05, "ExpertPlus": 0.0}
# swings that move sideways towards the other hand (red: right-ish, blue: left-ish) -> straight
# version with the same forehand/backhand, used when the two hands are side by side
TOWARD_OTHER = {0: {3: 1, 5: 0, 7: 1}, 1: {2: 1, 4: 0, 6: 1}}
# Both hands swinging inward at one moment (a handclap) collide; one high and one low, two rows
# apart, the arms pass each other: human dance maps use that arm cross (4% of Expert two-hand hits
# of 49 human custom maps, nearly all two rows apart)
CROSS_ROWS = 2


def _inward(red_y: int, red_d: int, blue_y: int, blue_d: int) -> bool:
    """Both hands of a two-hand hit swinging toward each other at heights where they meet."""
    return red_d in TOWARD_OTHER[0] and blue_d in TOWARD_OTHER[1] and abs(red_y - blue_y) < CROSS_ROWS
LIBRARY_PATH = Path(__file__).resolve().parent.parent / "references" / "moves" / "library.json"

# --- rhythm -----------------------------------------------------------------
BAR_WEIGHT = {0: 1.0, 2: 0.85, 1: 0.6, 3: 0.6}      # beat of the bar (0 = beat 1) -> how strong
HALF_WEIGHT, QUARTER_WEIGHT = 0.35, 0.15
# how much the sound itself counts against the place in the bar: easy levels keep the pulse,
# hard levels follow the music's own rhythm
ONSET_WEIGHT = {"Easy": 0.45, "Normal": 0.6, "Hard": 0.8, "Expert": 1.0, "ExpertPlus": 1.1}
# a sung or played note starting there (audio.sing): levels follow the singer a little, not
# only the drums. Small next to the beat's place in the bar (1.0 / 0.85 / 0.6).
SING_WEIGHT = 0.35
# how strongly the number of hits follows the loudness of a section (official maps vary
# their density by about 26-30% from section to section)
DYNAMICS = {"Easy": 1.5, "Normal": 1.4, "Hard": 1.2, "Expert": 1.1, "ExpertPlus": 1.0}

# --- two-hand hits ------------------------------------------------------------
# Official Beat Games maps: two-hand hits are 11-18% of hit moments, ~90% on whole beats;
# both hands go the SAME way on 92% (Easy), 85% (Normal), 68% (Hard), 57% (Expert),
# 44% (Expert+) of them. Players liked two-hand accents, so a little more than official.
ACCENT_SHARE = {"Easy": 0.2, "Normal": 0.2, "Hard": 0.21, "Expert": 0.22, "ExpertPlus": 0.22}
# (official maps 0.12-0.15 of the moments, popular custom maps 0.25-0.28, mostly on sung syllables)
SAME_WAY_SHARE = {"Easy": 0.92, "Normal": 0.85, "Hard": 0.68, "Expert": 0.57, "ExpertPlus": 0.44}
# at most this share of a level's two-hand hits off a whole beat (official maps: 1% Easy, 4%
# Normal, 9% Hard, 12% Expert, 17% Expert+ off the beat; a little more here, for the singing)
OFFBEAT_DOUBLE_MAX = {"Easy": 0.02, "Normal": 0.05, "Hard": 0.08, "Expert": 0.12, "ExpertPlus": 0.18}
ACCENT_SING = 0.7        # how much a sung note starting on the beat counts towards a two-hand accent
# A sung line's last hit before a breath (no hit for LINE_END_GAP_S after it). Human custom maps
# (the sung lines of 26 pop and dance songs with timed lyrics and human levels) make it a two-hand
# hit about half the time: Normal 0.37-0.54, Hard 0.43-0.55, Expert 0.55-0.59, Expert+ 0.49-0.76
# (Easy about 0.2, as the accents already give); a line running straight on into more hits far
# less often (0.14-0.32). A line sung again (a chorus line) more often than a verse line. The
# doubles inside a sung run give way to them: there human maps keep single blocks, the hands
# taking turns (alternating singles at 8th-note steps: 56% Hard, 54% Expert, 44% Expert+).
LINE_END_GAP_S = 0.5
# (of the line ends that can be played as one: a hand still on its way from the hit before can not)
LINE_END_DOUBLE = {"Normal": 0.7, "Hard": 0.5, "Expert": 1.0, "ExpertPlus": 1.0}
LINE_END_REPEAT = 0.25   # how much more a line sung again counts towards it
LINE_MAX_S = 8.0         # a sung line lasts this long after its time tag at most
# Human custom maps put their two-hand hits where the chorus is sung. Doubles among the hits (the
# sung lines of 26 pop and dance songs with timed lyrics and human levels, median per level):
#              lines sung again (chorus)   lines sung once (verse)   no line (instrumental)
#   Easy              0.26                         0.06                      0.15
#   Normal            0.32                         0.15                      0.22
#   Hard              0.27                         0.17                      0.15
#   Expert            0.25                         0.18                      0.19
#   Expert+           0.28                         0.20                      0.25
# (chorus more than verse in 56 of 69 levels). Each kind of part gets its share of the level's
# doubles by these weights (the strongest of its hits; the weights allow for the line ends added
# later, which fall in the sung lines), so the chorus is marked, the verses stay lighter and an
# instrumental part keeps its accents.
REGION_ACCENT = {"Easy": {"chorus": 1.45, "verse": 0.17, None: 1.0},
                 "Normal": {"chorus": 1.5, "verse": 0.5, None: 1.2},
                 "Hard": {"chorus": 1.33, "verse": 0.7, None: 0.71},
                 "Expert": {"chorus": 1.14, "verse": 0.7, None: 0.89},
                 "ExpertPlus": {"chorus": 1.34, "verse": 0.75, None: 1.07}}
# A sung line's first hit (from LINE_START_EARLY_S before its time tag, in a line of 3 hits or
# more) is a double about as often as the rest of its part (human: chorus 0.14-0.39, verse
# 0.04-0.23), a verse line's less, and less on Easy: mappers mark where a line lands, not where the
# singer comes in, though the voice is strongest there. At most this many times the part's share
# of them are doubles.
LINE_START_EARLY_S = 0.3
LINE_START_RATE = {"chorus": 1.0, "verse": 0.5}
LINE_START_RATE_EASY = {"chorus": 0.5, "verse": 0.3}
LINE_ALIKE = 0.6         # two lines with this share of words in common are the same line sung again
UNWRITTEN_LINE = chr(0x2026)  # (create_song.UNWRITTEN: singing the lyrics leave out, a line with no words)
# A sweep: both hands cutting the same diagonal (or sideways) way at once, one body move. Official
# Expert+ maps make ~17% of their doubles sweeps, dance-like human maps 27-43%, always in these spots
# (L = left hand, R = right hand), usually alternating left and right like a dance step.
SWEEPS = {6: ((0, 1), (1, 0)), 7: ((2, 0), (3, 1)),     # down-left, down-right: along the cut, low
          4: ((0, 1), (1, 2)), 5: ((2, 2), (3, 1)),     # up-left, up-right
          2: ((0, 1), (0, 0)), 3: ((3, 0), (3, 1))}     # left, right: both hands in the outer lane
# Sweeps are same-way doubles: of those, human custom maps (49 songs) make a quarter sweeps on Hard,
# a third on Expert and two fifths on Expert+ (the rest both down or both up); some cannot be reached.
SWEEP_SHARE = {"Hard": 0.3, "Expert": 0.4, "ExpertPlus": 0.45}   # of the same-way doubles that are not a hook's or the finale's
SIDEWAYS_SWEEP = {"Expert", "ExpertPlus"}               # (sideways sweeps only there)
SWEEP_ALTERNATE_S = 6.0   # a sweep this soon after another goes the other way
SUNG_ENTRY = 0.7         # audio.sing at least this (1 = the song's clearest sung notes): a strong vocal entrance
SUNG_ENTRY_VERY = 0.85   # ... and this strong: a same-way double hit
ANCHOR_CLEAR_S = 0.17    # no other hit this close to a strong vocal entrance (both hands free for it; more on slower levels)
# a move's two-hand step away from an accent is usually played with one hand
SINGLE_FROM_DOUBLE = {"Easy": 1.0, "Normal": 0.95, "Hard": 0.9, "Expert": 0.85, "ExpertPlus": 0.8}
# official maps: diagonals Easy 1%, Normal 3%, Hard 11%, then free
DIAG_KEEP = {"Easy": 0.0, "Normal": 0.15, "Hard": 0.5, "Expert": 1.0, "ExpertPlus": 1.0}
# a figure's poses keep more of theirs (the arms' angles are the dance), as the custom maps that
# dance a song do: diagonals Normal 9%, Hard 26% of their cuts (medians of 49 custom maps)
POSE_DIAG_KEEP = {"Easy": 0.0, "Normal": 0.3, "Hard": 0.85, "Expert": 1.0, "ExpertPlus": 1.0}
# share of bars that play an idiom from human maps (the rest: the song's own / its music type's moves)
IDIOM_SHARE = {"Easy": 0.45, "Normal": 0.4, "Hard": 0.4, "Expert": 0.45, "ExpertPlus": 0.45}
# how strongly a block is pulled to the most-used spots for its swing (easy levels: strongly, so
# they look familiar; hard levels: weakly, so the moves keep their own shape and variety)
POPULAR_PULL = {"Easy": 0.35, "Normal": 0.3, "Hard": 0.22, "Expert": 0.3, "ExpertPlus": 0.3}
# A hand that has rested this long can start a swing either way (human Easy maps do this all
# the time: both hands come down together on the strong beat whatever they did before).
RESET_S = {"Easy": 0.8, "Normal": 0.9, "Hard": 1.2, "Expert": 1.6, "ExpertPlus": 2.0}
# ... but not so often that the level's flow breaks (check.py's count: the same swing again within
# 2 s) go past this share of what check.py lets the difficulty have (the human maps' upper quartile):
# a level built past it turns back its lone blocks' resets (choreo.limit_resets)
RESET_CAP_SHARE = 0.9
# when a move's swing does not fit the hand's flow: how often it is simply reversed (keeps the
# move's line); otherwise the swing human maps most often make after the hand's last one
FLIP_SHARE = {"Easy": 0.1, "Normal": 0.1, "Hard": 0.4, "Expert": 0.5, "ExpertPlus": 0.5}
# Expert and Expert+ spread their blocks over the whole grid (a hand stays on its spot for only
# 10% of swings on Expert+, against 30% on Easy): there the spot is drawn from where human maps
# put that swing, near what the move asks for (this wide, in cells), instead of the nearest one.
SPREAD = {"Expert": 1.0, "ExpertPlus": 2.0}
# official maps: a hand never jumps 3 lanes at once on Easy/Normal (2% of swings on Expert, 8% on Expert+)
MAX_JUMP = {"Easy": 2.3, "Normal": 2.3, "Hard": 2.9, "Expert": 3.2, "ExpertPlus": 3.7}
# harder levels play a move one lane over (or one row up) now and then, like human maps do:
# (chance of a sideways shift, chance of a shift up)
SHIFT = {"Easy": (0.0, 0.0), "Normal": (0.15, 0.0), "Hard": (0.45, 0.0), "Expert": (0.45, 0.0), "ExpertPlus": (0.5, 0.0)}
# official maps: after a one-hand hit, the next one-hand hit is the SAME hand this often (a hand
# doing down-up on its own while the other rests)
SAME_HAND_SHARE = {"Easy": 0.36, "Normal": 0.36, "Hard": 0.33, "Expert": 0.27, "ExpertPlus": 0.26}
# The song's figures (figures.py) are played as written: each pose's blocks where the figure puts
# them. A two-hand pose (both arms moving in the video's dance) stays two hands this share of the
# time (the rest: one hand, the hands taking turns). A human map that dances its song (two
# levels measured against the video's dance) keeps both arms on most counts: half of its
# Expert's hits and 58% of its easier level's are two-hand poses, against 20-23% in other maps.
POSE_DOUBLE_KEEP = {"Easy": 0.3, "Normal": 0.6, "Hard": 0.85, "Expert": 1.0, "ExpertPlus": 1.0}
# A danced bar is played on the figure's counts: a pose on each count (that human map: one pose a
# beat, 2.2 hits a second on Expert, with nothing between the counts of its chorus), its
# two-hand poses taking the place of moments, so the level keeps its number of swings. Hits
# between the counts are left to what the singing needs (a hook, a sung line's ending, the words
# of a pair, an arced burst) and, on the hardest levels, this share of the bar's counts on the
# music's strongest sounds between them (fills: the same map's Expert verses add a quick hit
# or two on the voice between its counts; a quarter left a song danced all through below the
# lighter human Expert maps' pace even after its density catch-up). Expert+ takes as many as its
# pace needs (up to two between each two counts): a song danced all through would otherwise stay
# at Expert's pace (a human Expert+ of the same song: 4.5 swings a second, a fifth of its hits
# two-handed). A count with no sound under it (the music rests on that beat) gives its place to
# the sound after it.
DANCE_FILL = {"Easy": 0.0, "Normal": 0.0, "Hard": 0.0, "Expert": 0.4, "ExpertPlus": 2.0}
DANCE_HOLE_S = 1.9        # ... and a stretch this long with no hit while the music plays on gets one (fill_holes)
# The hardest levels keep their pace between the figure's counts: where both hands are wanted by the
# next pose, a hand whose next block is not one of a same-way pair still swings in between, and its
# next blocks come turned over (the same spots and lines, cut the other way); a pose whose arms move
# together it sits out (torn_hand), the other hand playing it alone. Easier levels leave the hit out
# and play the pose as written.
BETWEEN_TURNS = {"Easy": False, "Normal": False, "Hard": False, "Expert": True, "ExpertPlus": True}
ROT180 = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 7: 4, 5: 6, 6: 5, 8: 8}     # a cut turned half round
POSE_TOL = 0.3           # a hit this close to a pose's count (beats) plays that pose

# A part of the song that comes back (the chorus again, a repeated riff: choreo.song_twins) gets the
# pattern it had before, as human mappers repeat theirs (their levels play 40-80% of their
# bars as an earlier bar, the same or mirrored): on Easy and Normal the same blocks, on harder levels
# the same or mirrored (the other hand, the opposite side) or turned to other angles, so it reads as the
# same part. The variant is the one the hands arrive set up for; a hand arriving on the other swing
# plays its blocks turned over (down for up). The chance a repeated part replays its bar (harder
# levels play a few repeats fresh, as human ones vary more):
REPEAT_HONOR = {"Easy": 1.0, "Normal": 1.0, "Hard": 0.95, "Expert": 0.9, "ExpertPlus": 0.85}
REPEAT_VARIANTS = {"Easy": ("same",), "Normal": ("same",), "Hard": ("same", "mirror"),
                   "Expert": ("same", "mirror", "angle"), "ExpertPlus": ("same", "mirror", "angle")}
# a straight swing turned 45 degrees outwards (left hand to the left, right hand to the right),
# a diagonal one straightened: the same forehand/backhand, another angle
ANGLE_TURN = {0: {0: 4, 1: 6, 4: 0, 5: 0, 6: 1, 7: 1}, 1: {0: 5, 1: 7, 4: 0, 5: 0, 6: 1, 7: 1}}

# How strong a hit feels. Players feel a downswing (the hand comes from above, the body dips
# into it) as the strongest cut, an upswing as weaker, a sideways cut as weak and a dot as the
# weakest (mapping guides: forehands are the comfortable swings to put emphasis on, dots lower
# the intensity). Two blocks hit together feel strongest side by side in the middle, on one row,
# cut the same way; a sideways pair on different rows and columns feels weak.
SWING_POWER = {1: 1.0, 6: 0.85, 7: 0.85, 0: 0.7, 4: 0.6, 5: 0.6, 2: 0.45, 3: 0.45, 8: 0.3}
POWER_PULL = 4.0          # how strongly a strong moment's two-hand shape is drawn to a powerful one
# a single hit this strong (rank among the level's hits) cuts straight down or up, not sideways;
# fewer hits on the easy levels, where the official maps cut sideways a quarter of the time
STRONG_HIT = {"Easy": 0.92, "Normal": 0.9, "Hard": 0.85, "Expert": 0.8, "ExpertPlus": 0.8}
VERY_STRONG_HIT = 0.93    # ... this strong: not on a diagonal either (up to Hard; a diagonal is a strong cut on Expert)
FINAL_LOOK_S = 8.0        # the song's final hit is searched this far from its last sound
PREP_S = 0.5              # the hits this close before a powerful double set the hands up for it
# ... and where both hands are set up already, the hardest levels play on: one hand cuts the hit and
# swings back on a sound in between, arriving set up as before (human Expert and Expert+ maps play
# half their same-way doubles half a beat or less after the block before, Hard a quarter: as ours)
PREP_SWING_BACK = {"Easy": False, "Normal": False, "Hard": False, "Expert": True, "ExpertPlus": True}
FLIP_PAR = {"fore": "back", "back": "fore"}
MUST_RESET_S = 0.9        # a hook or the last hit: a hand that rested this long resets and comes down
POWER_RUN_S = MUST_RESET_S  # powerful doubles this close one after another are a run (they alternate down and up,
                            # a hook among them coming down): closer than a hand resets in, so the second of two
                            # (a shout 0.8 s after a hook) came up when they counted as a run only within 0.75 s
REPLAY_REST_MAX_S = 0.9   # the hands rest to replay a bar's blocks only when they cut this recently
EMPTY_REST_S = 2.0        # a rest before a big hit that would leave this long without blocks is filled (nor may a bar played again leave it)
PREP_MAX_S = 1.0          # ... never longer (a longer breath before it is an empty stretch on Easy)
FINAL_CLEAR_S = 0.45      # a breath before the finale: no other block this close before it
END_LOUD = 0.5            # the music has stopped where it is quieter than this share of its usual loudness
FINAL_TAIL_S = 1.5        # weaker sounds this close after the final hit are its ringing: no blocks there
FINALE_S = 1.6            # the strong beats this close before the final hit are its finale (powerful doubles)
FINALE_SHARE = 0.45       # ... at least this hard (share of the hardest hit of the last seconds)
# A song that fades out: past the point where its music, over a second, lies this far under its body
# (the loudness most of the song has: the 75th percentile), nothing is mapped, whatever beat is still
# there (the ear no longer hears it). Official maps end at -5 dB (median), a quarter by -14 dB.
FADE_CUT_DB = 12.0
FADE_FINAL_S = 1.0        # faded out of hearing this long before its music stops being loud: it fades (no final hit)


def swing_power(d: int, x: int, y: int) -> float:
    """How strong one cut feels (0..1): mostly its direction; a cut in the middle two lanes a little stronger."""
    return SWING_POWER.get(d, 0.5) + (0.05 if x in (1, 2) else 0.0)


def pair_power(l: tuple, r: tuple) -> float:
    """How strong a two-hand hit feels. l, r = (x, y, d) of the left and right hand's blocks."""
    (xl, yl, dl), (xr, yr, dr) = l, r
    p = 0.5 * (swing_power(dl, xl, yl) + swing_power(dr, xr, yr))
    p += 0.1 if dl == dr else 0.0                          # one motion, both arms
    p += 0.1 if yl == yr else -0.15 * abs(yl - yr)         # one row; mixed rows feel scattered
    p += 0.05 if (xl, xr) == (1, 2) or xl + xr == 3 else -0.1   # centred (or symmetric) vs both on one side
    return p
CELL_MIN_P = 0.04         # a spot must hold at least this share of that hand+swing's blocks in human maps


def load_library() -> dict:
    return json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))["families"]


def pose_diag_kept(salt: int, key: str, diff: str) -> bool:
    """Whether a figure's pose keeps its diagonals on this difficulty: POSE_DIAG_KEEP of the poses,
    the same pose always the same way (salt: per song), and one kept on a level kept on every harder one."""
    return zlib.crc32(f"{salt}:{key}".encode()) % 1000 < 1000 * POSE_DIAG_KEEP[diff]


def lone_spot(pose: dict, c: int, x: int, y: int) -> tuple[int, int]:
    """Where hand c plays alone its block of a two-hand pose. A sideways pair stacked in one lane
    (figures.lined_up: both hands cutting left, or right, one above the other in the outer lane the
    swing goes to) is for both hands swinging over together: the hand from the far side, playing
    it alone, cuts in its own inner lane (no higher than the middle row), so the other hand's blocks
    around it neither cross it nor hide behind it. Anything else stays where it is."""
    if len(pose) != 2:
        return x, y
    (xa, _, da), (xb, _, db) = pose[0], pose[1]
    if da == db and da in (2, 3) and xa == xb and (x >= 2 if c == 0 else x <= 1):
        return (1 if c == 0 else 2), min(y, 1)
    return x, y


def flow_parity(c: int, cubes) -> str | None:
    """The swing hand c's blocks (in time order) leave it on: its last cut's, a dot being the swing the
    flow needs (the other way from the swing before it), as check.py counts the flow; None before
    its first cut. A stack's blocks are one swing."""
    p, t0 = None, None
    for n in cubes:
        if t0 is not None and n.t - t0 < 0.02:
            continue
        q = swing_parity(c, n.d)
        p, t0 = (q if q is not None else (None if p is None else FLIP_PAR[p])), n.t
    return p


def in_step_pose(pose: dict) -> bool:
    """A two-hand pose (hand -> (x, y, cut)) whose hands move together: both cut on the same swing
    (both arms coming down, or both going up) or the same way (a sideways pair). With one hand
    turned over it would have the hands cut opposite ways."""
    if len(pose) != 2:
        return False
    (c0, (_, _, d0)), (c1, (_, _, d1)) = sorted(pose.items())
    return 8 not in (d0, d1) and (d0 == d1 or swing_parity(c0, d0) == swing_parity(c1, d1))


def torn_hand(written: list, played: list) -> int | None:
    """The hand that would cut a figure's two-hand pose turned over (it arrives on the other swing:
    its cut flipped, down for up) while the other hand cuts it as written, in a pose whose hands
    move together (in_step_pose); None when the pose is played whole (as written, both hands
    turned over, or a same-way pair laid out as one blade). written: [(c, x, y, cut)] as the figure
    has them, played: [(c, cut, xy)] in the same order. A torn pose would have the hands cut
    opposite ways (both arms thrown up becoming one up and one down), which the dance never does:
    the hand set up plays it alone, and the other one's rest brings it back to the figure's own
    cuts for its next pose. (A stretch, one arm up while the other comes down, is the hands on
    different swings: turned over it is still a pose the arms can make.)"""
    if len(written) != 2 or len(played) != 2 or not in_step_pose({w[0]: (w[1], w[2], w[3]) for w in written}):
        return None
    ws, ps = [w[3] for w in written], [p[1] for p in played]
    if 8 in ps or (ws[0] == ws[1] and ps[0] == ps[1]):
        return None
    over = [p[0] for p, w in zip(played, ws) if swing_parity(p[0], p[1]) != swing_parity(p[0], w)]
    return over[0] if len(over) == 1 else None


def turn_angle(d0: int, d1: int) -> float:
    """Degrees one hand turns between two cuts (180 = straight back, the most comfortable)."""
    if d0 == 8 or d1 == 8:
        return 180.0
    (x0, y0), (x1, y1) = DIR_VEC[d0], DIR_VEC[d1]
    cos = (x0 * x1 + y0 * y1) / (math.hypot(x0, y0) * math.hypot(x1, y1))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


TURN_WINDOW_S = 1.0       # cuts of one hand further apart than this may turn any way (time to reset)
QUICK_S = 0.3             # cuts of one hand closer than this turn at least 135 degrees where they can (human
                          # custom maps almost never turn less: median 0 per 100 notes on every level)


def quick_turn_s(diff: str) -> float:
    """Below this gap a hand's next cut has to turn at least 135 degrees, not just 90."""
    return 0.5 if diff in SPREAD else 0.3


def turn_needed(dt: float, quick_s: float = 0.0, window: float = TURN_WINDOW_S) -> float:
    """Degrees a hand must turn between two cuts dt seconds apart (0 = any). With quick_s 0
    only the hard rule (90 degrees: anything less is a flow break) applies; single blocks also
    get the softer 135 degrees when quick. Past `window` the hand has had time to reset."""
    if dt > window:
        return 0.0
    return 135.0 if dt < quick_s else 90.0


def reset_window(diff: str) -> float:
    """How long a hand must rest before its next cut may go any way: a second, or less on the
    easy levels, where a hand rested this long joins the other on a strong beat whatever it did
    before (RESET_S, as in human Easy maps)."""
    return min(TURN_WINDOW_S, RESET_S[diff])


def comfortable_dir(c: int, prev: int | None, d: int, dt: float, quick_s: float = 0.3,
                    window: float = TURN_WINDOW_S) -> int:
    """Consecutive cuts of one hand should turn at least 90 degrees (135 when quick), like in
    human maps. Keeps the forehand/backhand side and picks the closest allowed direction."""
    if prev is None or d == 8:
        return d
    need = turn_needed(dt, quick_s, window)
    if turn_angle(prev, d) >= need:
        return d
    side = FORE[c] if d in FORE[c] else BACK[c]
    options = [o for o in side if turn_angle(prev, o) >= need]
    if not options:
        return d
    return min(options, key=lambda o: turn_angle(d, o))


def _clashes(red_xy, red_d: int, blue_xy, blue_d: int) -> bool:
    """Two blocks hit together whose swings run into each other (side by side and one swings
    toward the other, or both swing toward each other at heights where they meet)."""
    return ((red_xy[1] == blue_xy[1] and blue_xy[0] - red_xy[0] == 1 and (red_d in TOWARD_OTHER[0] or blue_d in TOWARD_OTHER[1]))
            or _inward(red_xy[1], red_d, blue_xy[1], blue_d))


def smooth_turns(notes: list[Note], diff: str, njs: float) -> int:
    """Last pass over a finished level: no hand turns less than 90 degrees between cuts less than
    1 s apart (a flow break: the hand has to wind back), nor less than 135 degrees between cuts
    less than QUICK_S apart where it can. The passes that keep two-hand hits apart and swings
    unblocked, the two-hand shapes and the dance's poses can leave such a turn; this turns the
    block to the closest direction on the same forehand/backhand side that turns far enough, does
    not swing into the other hand, does not enter through another block and, if it can, also suits
    the hand's next cut. A two-hand hit that went the same way keeps doing so when the other hand
    can turn too. Returns how many swings were turned. Where no direction turns 90 degrees without
    blocking or clashing (a block sits on the side the turn would enter from), the swing becomes a
    dot, which the hand hits whichever way it is already moving; never on Easy, which has no dots:
    there the hand's previous cut is turned instead (with its two-hand hit's other block when that
    went the same way), so the hit stays as it is (a song's final down hit). A quick turn of 90
    degrees or more with no better way stays."""
    quick_s, win = QUICK_S, reset_window(diff)
    window = entry_window(njs)
    srt = sorted(notes, key=lambda n: n.t)
    allowed = (lambda o: o in (0, 1, 2, 3)) if diff == "Easy" else (lambda o: o != 8)

    def swings_of(c):
        out: list[list[Note]] = []
        for n in srt:
            if n.c != c:
                continue
            if out and n.t - out[-1][-1].t <= 0.07:        # a stack or window: one swing
                out[-1].append(n)
            else:
                out.append([n])
        return out

    def prev_dir(n):
        """Direction and time of this hand's previous swing (None if there is none)."""
        p = None
        for m in srt:
            if m.c == n.c and m.t < n.t - 0.07:
                p = m
            elif m.t >= n.t:
                break
        return (p.d, p.t) if p is not None else (None, None)

    def fits(sw, o, others):
        """Can the blocks of swing `sw` be cut in direction o without blocking or clashing?
        others: blocks that change together with sw (left out of the checks against sw)."""
        group = set(map(id, sw)) | set(map(id, others))
        for n in sw:
            near = {(m.x, m.y) for m in srt if id(m) not in group and -0.02 <= m.t - n.t <= window}
            if entry_cells(n.x, n.y, o) & near:
                return False
            for m in srt:
                if m.c != n.c and abs(m.t - n.t) < 0.02:
                    md = o if id(m) in group else m.d
                    r, rd, b, bd = (n, o, m, md) if n.c == 0 else (m, md, n, o)
                    if _clashes((r.x, r.y), rd, (b.x, b.y), bd):
                        return False
        return True

    def next_dir(n):
        """Direction and time of this hand's next swing (None if there is none)."""
        m = next((m for m in srt if m.c == n.c and m.t > n.t + 0.07), None)
        return (m.d, m.t) if m is not None else (None, None)

    def cut_of(sw, last: bool = False) -> int:
        """A swing's direction: its arrows' (a stack's dot is cut whichever way); 8 when all are dots."""
        return next((n.d for n in (reversed(sw) if last else sw) if n.d != 8), 8)

    def along(sw, o) -> bool:
        """A swing of several blocks (a stack, a window, a tower) is cut along their line, or not at all."""
        dx, dy = sw[-1].x - sw[0].x, sw[-1].y - sw[0].y
        vx, vy = DIR_VEC[o] if o != 8 else (dx, dy)
        return len(sw) < 2 or (dx, dy) == (0, 0) or dx * vy - dy * vx == 0

    def flows_around(n, o, prev, nxt) -> bool:
        """Cutting n in direction o turns far enough from the hand's cut before (prev) and into
        its cut after (nxt), each (direction, time) or (None, None)."""
        for (dd, tt), dt in ((prev, n.t - (prev[1] or 0.0)), (nxt, (nxt[1] or 0.0) - n.t)):
            if dd is not None and dd != 8 and turn_angle(dd, o) < turn_needed(dt, 0.0, win):
                return False
        return True

    def turn_before(sws, i) -> bool:
        """(Easy, no dots) swing i can turn no way: the hand's previous swing is turned instead, to the
        closest direction that flows from the cut before it and into swing i, blocking and clashing
        with nothing; its two-hand hit's other block turns with it when it went the same way (and its
        own hand still flows). False when no direction does."""
        pv = sws[i - 1]
        pd = cut_of(pv, last=True)
        partner = [m for m in srt if m.c != pv[0].c and abs(m.t - pv[0].t) < 0.02 and m.d == pd]
        before = (cut_of(sws[i - 2], last=True), sws[i - 2][-1].t) if i >= 2 else (None, None)
        after = (cut_of(sws[i]), sws[i][0].t)
        options = [o for o in range(8) if allowed(o) and o != pd and flows_around(pv[0], o, before, after)
                   and fits(pv, o, partner) and along(pv, o)]
        if partner:
            options = [o for o in options if fits(partner, o, pv)
                       and flows_around(partner[0], o, prev_dir(partner[0]), next_dir(partner[-1]))]
        if not options:
            return False
        best = min(options, key=lambda o: turn_angle(pd, o))
        for n in pv + partner:
            if n.d != 8:                                    # (a stack's dot stays a dot)
                n.d = best
        return True

    fixed = 0
    for c in (0, 1):
        sws = swings_of(c)
        for i in range(1, len(sws)):
            sw, pv = sws[i], sws[i - 1]
            d, pd = cut_of(sw), cut_of(pv, last=True)          # (a stack of an arrow and a dot: the arrow's way)
            if d == 8 or pd == 8:
                continue
            need = turn_needed(sw[0].t - pv[-1].t, quick_s, win)
            if turn_angle(pd, d) >= need:
                continue
            soft = turn_angle(pd, d) >= turn_needed(sw[0].t - pv[-1].t, 0.0, win)   # (only too quick)
            nxt = sws[i + 1] if i + 1 < len(sws) else None

            def spoils_next(o):
                if nxt is None or nxt[0].d == 8:
                    return False
                return turn_angle(o, nxt[0].d) < turn_needed(nxt[0].t - sw[-1].t, quick_s, win)
            # the other hand's cube(s) hit together with this swing the same way: keep them together
            partner = [m for m in srt if m.c != c and abs(m.t - sw[0].t) < 0.02 and m.d == d]
            side = FORE[c] if d in FORE[c] else BACK[c]
            options = [o for o in side if allowed(o) and turn_angle(pd, o) >= need and along(sw, o)]
            best = None
            if partner:
                pdir, pt = prev_dir(partner[0])
                pside = FORE[1 - c] if d in FORE[1 - c] else BACK[1 - c]
                both = [o for o in options if o in pside and fits(sw, o, partner) and fits(partner, o, sw)
                        and (pdir is None or pdir == 8 or turn_angle(pdir, o) >= turn_needed(partner[0].t - pt, quick_s, win))]
                if both:
                    best = min(both, key=lambda o: (spoils_next(o), turn_angle(d, o)))
                    for m in partner:
                        m.d = best
                elif soft:
                    continue                               # (a two-hand hit stays whole for a quick turn)
            if best is None:
                alone = [o for o in options if fits(sw, o, [])]
                if alone:
                    best = min(alone, key=lambda o: (spoils_next(o), turn_angle(d, o)))
                elif soft:
                    continue                               # (a quick 90-degree turn with no better way)
                elif diff != "Easy":
                    best = 8                               # no way turns far enough: a dot
                else:
                    fixed += turn_before(sws, i)           # (Easy has no dots)
                    continue
            for n in sw:
                if n.d != 8:                                    # (a stack's dot stays a dot)
                    n.d = best
            fixed += 1
    return fixed


# ---------------------------------------------------------------------------
# rhythm
# ---------------------------------------------------------------------------
def bar_phase(a: A.Audio, beats, mapper_grid: bool = False) -> int:
    """Which beat of the grid is a bar's beat 1 (0-3): where the bass drum and the song's
    changes (new chord, new section) fall most often. mapper_grid: the grid was set by a
    human mapper, who usually puts beat 0 on a bar line, so beat 0 gets a head start."""
    idx = [i for i in range(1, len(beats) - 1) if 1.0 < beats[i] < a.duration - 1.0]
    if len(idx) < 16:
        return 0
    low, nov = {}, {}
    prev_v = None
    for i in idx:
        f0, f1 = a.frame(beats[i]), a.frame(beats[i + 1])
        low[i] = float(a.flux_low[max(f0 - 2, 0):f0 + 3].max())
        v = a.bands[f0:max(f1, f0 + 1)].mean(axis=0)
        v = v - v.mean()
        if prev_v is not None:
            den = float(np.linalg.norm(v) * np.linalg.norm(prev_v)) + 1e-9
            nov[i] = 1.0 - float(v @ prev_v) / den
        prev_v = v

    def z(d):
        vals = np.array(list(d.values()))
        return {k: (x - vals.mean()) / (vals.std() + 1e-9) for k, x in d.items()}
    zl, zn = z(low), z(nov)
    score = [float(np.mean([zl[i] for i in zl if i % 4 == p])) + float(np.mean([zn[i] for i in zn if i % 4 == p]))
             for p in range(4)]
    if mapper_grid:
        score[0] += 0.5
    return int(np.argmax(score))


SYNC_S = 0.05             # a block's moment is at most this far from a sound in the mix or the voice
OFFBEAT_ONSET_S = 0.04    # a block between the beats needs a hit this close ...
OFFBEAT_SUNG = 0.4        # ... or a syllable starting this clearly (audio.sing)
OFFBEAT_HALF_PCT = 0.85   # ... (an eighth: or the onset strength clearly raised there, in the song's top 15%)
PART_ON_S = 0.03          # a hit of a separated part the mix buries this close: heard (timing.part_onsets)
GROOVE_STRONG = 0.7     # a sixteenth the song keeps hitting this hard (1 = its hardest) counts like a beat


GROOVE_BARS = 4         # the groove at a moment: the same sixteenth in this many bars before and after
TRIPLET_SHARE = 0.15    # the song's sounds between the beats fall on the thirds of the beat: at least this
TRIPLET_OVER = 3.0      # share of them all there, and this many times as many as on its quarters and half


def beat_division(a: A.Audio, beats) -> int:
    """How the song splits its beat: 4 (sixteenths, most songs) or 3 (a triplet feel: a shuffle, a
    6/8 or 12/8 song, whose sounds between the beats fall on its thirds). The grid of places a block
    can go follows it, as human maps of such songs put their blocks on the thirds."""
    bts = np.asarray(beats, dtype=float)
    key = (len(bts), round(float(bts[0]), 3) if len(bts) else 0.0)
    got = getattr(a, "_division", None)
    if got is not None and got[0] == key:
        return got[1]
    div = 4
    ons = np.asarray(getattr(a, "onsets", []), dtype=float)
    if len(bts) > 16 and len(ons):
        i = np.searchsorted(bts, ons) - 1
        ok = (i >= 0) & (i < len(bts) - 1)
        i = i[ok]
        f = (ons[ok] - bts[i]) / np.maximum(bts[i + 1] - bts[i], 1e-6)
        bins = np.bincount(np.round(f * 12).astype(int) % 12, minlength=12)
        thirds, quarters = bins[4] + bins[8], bins[3] + bins[6] + bins[9]
        if thirds >= TRIPLET_SHARE * bins.sum() and thirds >= TRIPLET_OVER * quarters:
            div = 3
    try:
        a._division = (key, div)
    except AttributeError:
        pass
    return div


def grid_off(x: float) -> float:
    """A place in the bar (in beats) as a key: to the twelfth of a beat, which holds both the
    sixteenths and the thirds of a triplet feel."""
    return round(x * 12) / 12


def groove_profile(a: A.Audio, beats, bar: int = 0) -> np.ndarray:
    """How hard each sixteenth of each bar is hit (rows: bars, columns: the 16 sixteenths; in a
    triplet feel the 12 thirds), against the same places in the bars around it (GROOVE_BARS before
    and after), 1 = the hardest there. Shows the song's groove where it is played: in a straight
    four-on-the-floor song the beats; in a syncopated one (a reggaeton or Middle Eastern beat, a
    funk riff) also the offbeat sixteenths the drums and the singer keep landing on, in the
    sections that have them."""
    div = beat_division(a, beats)
    n_bars = int(len(beats) // 4) + 2
    hit = np.zeros((n_bars, 4 * div))
    seen = np.zeros((n_bars, 4 * div))
    for k in range(int((len(beats) - 1) * div)):
        t = A.beat_time(beats, k / float(div))
        if t < 1.0 or t > a.duration - 1.0 or a.loudness(t - 0.1, t + 0.1) < 0.05:
            continue
        f0, f1 = a.frame(t - 0.03), a.frame(t + 0.03) + 1
        b, c = divmod(k - div * bar, 4 * div)
        if 0 <= b < n_bars:
            hit[b, c] = 0.5 * float(a.flux[f0:f1].max()) + 0.5 * float(a.flux_low[f0:f1].max())
            seen[b, c] = 1
    out = np.zeros_like(hit)
    for b in range(n_bars):
        lo, hi = max(0, b - GROOVE_BARS), min(n_bars, b + GROOVE_BARS + 1)
        prof = hit[lo:hi].sum(axis=0) / np.maximum(seen[lo:hi].sum(axis=0), 1)
        out[b] = prof / prof.max() if prof.max() > 0 else prof
    return out


# No block sooner than this (official maps: the first block 1.9-4 s in). A new song's audio gets a
# lead-in so its music starts at 2 s (its first beat, a hair sooner by the analysis frames, still
# counts); a song that already has levels keeps its audio as it is (they are timed to it), so this
# keeps its new levels from opening with a block in the player's face, leaving out its opening beats
# until swap_audio.py --lead-in gives it a lead-in too (create_song's report says so: lead_in).
FIRST_CUBE_S = 1.9


def candidate_moments(a: A.Audio, beats, bar: int = 0) -> list[dict]:
    """Quarter-beat grid positions where something can be heard (in a triplet feel, beat_division,
    the thirds of the beat: the last third, where a swung eighth lands, counts as the half beat):
    a hit of the mix, a syllable the voice attacks, or a hit of a separated part the mix buries
    (timing.part_onsets, within PART_ON_S: ranked as faint, so the clear sounds come first).
    A place the song's groove keeps hitting hard (groove_profile) counts like a beat: it gets the
    weight of one and can carry a two-hand accent."""
    div = beat_division(a, beats)
    groove = groove_profile(a, beats, bar)
    out, spares = [], []
    # the hits of the separated drums, bass and other instruments the mix buries (timing.part_onsets:
    # a hi-hat under a loud synth): mappers put blocks on them, between the beats more often than on
    # the places the mix's own onsets mark
    po = TM.for_build(a, beats)[0].part_onsets if len(beats) > 1 else np.zeros(0)

    def part_hit(t: float) -> tuple[float, float]:
        """The nearest buried hit of a part to t, and how far it is (inf: none)."""
        if not len(po):
            return float("inf"), t
        i = int(np.clip(np.searchsorted(po, t), 1, len(po) - 1)) if len(po) > 1 else 0
        u = float(po[i - 1]) if len(po) > 1 and abs(po[i - 1] - t) <= abs(po[i] - t) else float(po[i])
        return abs(u - t), u
    start = FIRST_CUBE_S
    loud = np.where(a.rms > 0.08)[0]                       # skip a silent intro / outro
    if len(loud):
        start = max(start, loud[0] * a.hop_s)
        end = min(a.duration - 0.8, loud[-1] * a.hop_s)
    else:
        end = a.duration - 0.8
    for k in range(int((len(beats) + 2) * div)):
        pos = k / float(div)
        t = A.beat_time(beats, pos)
        if t < start or t > end:
            continue
        whole, half = k % div == 0, (k % 2 == 0 if div == 4 else k % 3 == 2)
        gb, gc = divmod(k - div * bar, 4 * div)
        gw = float(groove[min(max(gb, 0), len(groove) - 1), gc])
        in_groove = not whole and gw >= GROOVE_STRONG
        pct = a.percentile(t, 0.035)
        need = 0.3 if whole or in_groove else 0.6 if half else 0.8
        # something must really sound here: a detected onset, or (in dense music, where a hit
        # can hide next to a louder one) clearly raised onset strength
        heard = a.nearest_onset(t) <= 0.05 or (pct >= need and a.strength(t, 0.035) >= 0.12)
        syll_ = getattr(a, "syll", None)
        if not heard and syll_ is not None and syll_[a.frame(t - 0.035):a.frame(t + 0.035) + 1].any() \
                and a.loudness(t - 0.1, t + 0.1) >= 0.05:
            heard, pct = True, max(pct, 0.3)                # the separated voice starts a syllable here
                                                            # (a loud chorus hides it in the mix)
        part_d, part_t = part_hit(t)
        if not heard and part_d <= PART_ON_S and a.loudness(t - 0.1, t + 0.1) >= 0.05:
            heard, pct = True, max(pct, 0.3)                # a part's hit the mix buries
        if not heard or pct < min(need, 0.3) or a.loudness(t - 0.1, t + 0.1) < 0.05:
            continue
        # every block on something heard: a hit in the mix, a syllable the voice attacks or a part's
        # buried hit, this close (a beat of the grid with nothing sounding on it feels out of sync)
        va = getattr(a, "voice_attacks", None)
        if a.nearest_onset(t) > SYNC_S and (va is None or not len(va) or float(np.min(np.abs(va - t))) > SYNC_S) \
                and part_d > PART_ON_S:
            continue
        spare = False
        if not whole and not in_groove and a.nearest_onset(t) > OFFBEAT_ONSET_S and not (half and pct >= OFFBEAT_HALF_PCT) \
                and part_d > PART_ON_S:
            # between the beats, a block needs a real hit there or the voice starting a syllable
            # (a held guitar or pad keeps the loudness up without anything to cut to). Set aside:
            # a word the chorus line places there (its template) still gets it
            sing0, syll = getattr(a, "sing", None), getattr(a, "syll", None)
            spare = (sing0 is None or float(sing0[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max()) < OFFBEAT_SUNG) \
                    and (syll is None or not syll[a.frame(t - 0.035):a.frame(t + 0.035) + 1].any())
        metric = BAR_WEIGHT[(k // div - bar) % 4] if whole else HALF_WEIGHT if half else QUARTER_WEIGHT
        if in_groove:
            metric = max(metric, 0.85 * gw)              # the groove's own strong offbeat
        sing = getattr(a, "sing", None)
        sung = float(sing[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max()) if sing is not None else 0.0
        mix = getattr(a, "sing_mix", None)                 # the guess from the mixed song (when the voice was separated)
        sung_mix = float(mix[a.frame(t - 0.035):a.frame(t + 0.035) + 1].max()) if mix is not None else sung
        # a singer often leans into the beat: the word starts a little before it and lands on it
        ibi = A.beat_time(beats, pos + 1) - t
        lead = float(sing[a.frame(t - (0.035 if in_groove else 0.3 * ibi)):a.frame(t + 0.035) + 1].max()) if sing is not None else 0.0
        # the block goes exactly on that sound, not on the beat grid near it (a band's hits drift
        # from a strict grid by a few tens of milliseconds, which players feel)
        t_on = t
        if a.nearest_onset(t) <= SYNC_S and len(a.onsets):
            t_on = float(a.onsets[int(np.argmin(np.abs(a.onsets - t)))])
        elif va is not None and len(va) and float(np.min(np.abs(va - t))) <= SYNC_S:
            t_on = float(va[int(np.argmin(np.abs(va - t)))])
        elif part_d <= PART_ON_S:
            t_on = part_t
        # ... but a faint sound off the beat, neither a clear hit nor a syllable, gets no block: one
        # there is on neither the beat nor anything the player hears clearly, and feels out of time
        # (a part's hit the mix buries, on the beat, takes it instead)
        if abs(t_on - t) > TM.ODD_S and len(beats) > 1 and not TM.clear_sound(t_on, *TM.for_build(a, beats)):
            if part_d > TM.ODD_S:
                continue
            t_on = part_t
        (spares if spare else out).append(
            {"t": t_on, "grid_t": t, "pos": pos, "sub": 1.0 if whole else 0.55 if half else 0.25, "metric": metric, "pct": pct,
             "low": float(a.flux_low[a.frame(t)]), "high": float(a.flux_high[a.frame(t)]), "sing": sung,
             "sing_lead": lead, "groove": gw, "in_groove": in_groove, "sing_mix": sung_mix})
    a.spare_moments = spares
    # (two grid places that found the same sound: one moment)
    seen, uniq = set(), []
    for m in out:
        key = round(m["t"], 3)
        if key not in seen:
            seen.add(key)
            uniq.append(m)
    return uniq


LYRIC_SNAP_S = 0.35     # a lyric line's start is moved to the strongest sung note this close
LYRIC_SLACK_S = 1.0     # timed lyrics can be this far off the singing (the hook is searched this far)
WORD_SLACK_S = 0.2      # a word placed by the aligner (align.py) is searched only this far
WORD_SURE = 0.45        # ... when the aligner is at least this sure of it
WORD_SNAP_S = 0.12      # a line's first word placed by the aligner goes on the hit this close to it
HOOK_MATCH = 0.72       # sounding this much like the hook's first word (audio.sound_similarity): the hook again


def _strong(m: dict) -> bool:
    return m["sub"] == 1.0 or bool(m.get("in_groove"))


def _vocal(m: dict) -> float:
    """A sung note starting there, on a bass hit: where a singer comes in. Read from the mixed
    song: a shouted hook is often a sample or a backing shout on the drum hit, which the mix
    shows where it hits hardest (the separated voice has the singer's own note starts)."""
    return m.get("sing_mix", m.get("sing", 0.0)) + 0.5 * m["low"]


def _is_hook(text: str, hooks: set) -> bool:
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())     # any script
    return any(w.startswith(h) or h.startswith(w) for w in words for h in hooks if len(w) >= 3)


def _syllables(word: str) -> int:
    """About how many syllables a word is sung on (vowel groups; for a script without written
    vowels, about one per two or three letters)."""
    if re.search(r"[a-z]", word):
        return max(1, len(re.findall(r"[aeiouy]+", word)))
    return max(1, round(len(word) / 2.5))


def hook_word_times(lyr: list, hooks: set, by_place: bool = False):
    """Roughly when each hook word is sung: a line's time tag is when it starts, and a hook word
    later in the line ("you took me up tomorrow") comes as far into the line as its syllables
    are (the line taken as lasting until the next one, at most 6 s). by_place: {k: times} for
    the first, second, ... hook word of a line (sung to different notes: "to-MOR-row, to-mor-ROW")."""
    out, places = [], {}
    for i, (t0, text, t1) in enumerate(lyr):
        toks = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())
        hits = [k for k, w in enumerate(toks) if _is_hook(w, hooks)]
        if not hits:
            continue
        syl = [_syllables(w) for w in toks]
        end = t1 if t1 and t1 > t0 else (lyr[i + 1][0] if i + 1 < len(lyr) else t0 + 4.0)
        dur = min(max(end - t0, 0.5), 6.0)
        for j, k in enumerate(hits):
            out.append(t0 + dur * sum(syl[:k]) / sum(syl))
            places.setdefault(j, []).append(out[-1])
    return places if by_place else out


SHOUT_ACCENT = 1.5   # a note sung on from the one before with no breath starts a shout when it is this much stronger


def _voice_start(a: A.Audio, t0: float) -> float | None:
    """Where the voice clearly starts a note near a line's time tag (timed lyrics are often a
    few tenths of a second off, more often early than late): the first strong attack from 0.4 s
    before it to 0.9 s after. A fresh note (after a breath) is one; so is a note sung straight on
    from the one before when it is clearly stronger: a shout that follows singing with no breath
    between starts there, not at the next fresh note."""
    v = getattr(a, "voice", None)
    if v is None:
        return None
    notes = getattr(v, "rough", None) or v.notes               # (a shout is raspy: its start is barely pitched)
    near, prev = [], None
    for n in notes:
        if -0.4 <= n["t"] - t0 <= 0.9 and n["strength"] >= 0.6 and \
                (not n["joined"] or (prev is not None and n["strength"] >= SHOUT_ACCENT * prev["strength"])):
            near.append(n)
        prev = n
    if not near:
        return None
    return min(n["t"] for n in near)                           # the line's first strong attack


def _shout_starts(a: A.Audio, lyr: list) -> dict[int, float]:
    """The lines that are one shouted word ("Go!"), each with where the voice starts it (line
    index -> _voice_start); a line the voice shows no start for is left out."""
    out = {}
    for i, (t0, text, _) in enumerate(lyr):
        if len(re.findall(r"[^\W_]+", text)) == 1:
            vs = _voice_start(a, t0)
            if vs is not None:
                out[i] = vs
    return out


def _in_other_line(t: float, lyr: list, hooks: set) -> bool:
    """Is t inside a sung line (3 words or more) that has no hook word, from just before it starts
    (the singer coming in) to near its end, and in no line that sings the hook? A hit there that
    sounds like the hook is another word sung to the hook's note (another word held on it), not
    the hook: the lyrics place the hook where it is sung, the sound only where they leave it out."""
    other = hook_line = False
    for i, (t0, text, t1) in enumerate(lyr):
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0)
        if _is_hook(text, hooks):
            hook_line |= t0 - 0.5 <= t <= nxt
            continue
        words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())
        other |= len(words) >= 3 and t0 - 0.3 <= t <= nxt - 0.15
    return other and not hook_line


def _unsung(a: A.Audio, t: float) -> bool:
    """Is the separated voice quiet from t to 0.15 s after it? A hook is a sung word: a hit with
    no voice on it (a line's time tag between two words, a breath) is not the hook."""
    v = getattr(a, "voice", None)
    if v is None:
        return False
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    seg = v.a.rms[v.a.frame(t - 0.03):v.a.frame(t + 0.15) + 1] / loud
    return len(seg) > 0 and float(np.max(seg)) < PHRASE_LOUD


def sung_lines(a: A.Audio) -> list[tuple[float, float, bool]]:
    """(start s, end s, sung again) of each lyric line with words. A line is sung again when its
    words come back in another line (all of them, or LINE_ALIKE of the words of both): the chorus,
    a refrain; a line sung once is a verse line. Its end: the next line's time tag, at most
    LINE_MAX_S on."""
    lyr = [(t0, text, t1) for t0, text, t1 in (getattr(a, "lyrics", None) or []) if text.strip() and text != UNWRITTEN_LINE]
    words = [set(re.findall(r"[^\W_]+", text.lower())) for _, text, _ in lyr]
    keys = [re.sub(r"[\W_]+", "", text.lower()) for _, text, _ in lyr]
    out = []
    for i, (t0, _, t1) in enumerate(lyr):
        again = any(j != i and (keys[j] == keys[i] or (len(words[i]) >= 3 and len(words[j]) >= 3 and
                                len(words[i] & words[j]) >= LINE_ALIKE * len(words[i] | words[j])))
                    for j in range(len(lyr)))
        out.append((t0, min(t1, t0 + LINE_MAX_S), again))
    return out


def line_kind_at(ts: list[float], a: A.Audio) -> list[str | None]:
    """For each time: "chorus" in a line sung again, "verse" in a line sung once, None elsewhere
    (no lyrics, or between the lines)."""
    out: list[str | None] = [None] * len(ts)
    for t0, t1, again in sung_lines(a):
        for k in range(bisect.bisect_left(ts, t0 - 0.1), bisect.bisect_left(ts, t1 - 0.05)):
            out[k] = "chorus" if again else "verse"
    return out


def line_start_moments(chosen: list[dict], a: A.Audio) -> dict[int, str]:
    """{index: "chorus" or "verse"} of each sung line's first hit (from LINE_START_EARLY_S before
    its time tag; lines of 3 hits or more)."""
    ts = [m["t"] for m in chosen]
    out: dict[int, str] = {}
    for t0, t1, again in sung_lines(a):
        k0, k1 = bisect.bisect_left(ts, t0 - LINE_START_EARLY_S), bisect.bisect_left(ts, t1 - 0.05)
        if k1 - k0 >= 3 and k0 not in out:
            out[k0] = "chorus" if again else "verse"
    return out


def line_end_moments(chosen: list[dict], a: A.Audio, min_gap: float = 0.0) -> list[tuple[float, int]]:
    """(strength, index) of each sung line's last hit (before the next line starts) when no hit follows it
    for LINE_END_GAP_S (the line ends on a breath) and the hit before it is at least min_gap
    before (both hands free for a double). Strength: loud, on a strong beat, sung, and a line sung
    again (a chorus line) more."""
    lines = sung_lines(a)
    if not lines or not chosen:
        return []
    ts = [m["t"] for m in chosen]
    out, seen = [], set()
    for t0, t1, again in lines:
        k = bisect.bisect_left(ts, t1 - 0.05) - 1
        if k < 0 or ts[k] < t0 - 0.1 or k in seen:
            continue
        if k + 1 < len(ts) and ts[k + 1] - ts[k] < LINE_END_GAP_S:
            continue                                    # (the line runs straight on into more hits)
        if k > 0 and ts[k] - ts[k - 1] < min_gap:
            continue                                    # (a hand still on its way from the hit before)
        m = chosen[k]
        seen.add(k)
        out.append((0.5 * m["pct"] + 0.3 * m["metric"] + 0.3 * min(1.0, m.get("sing", 0.0))
                    + (LINE_END_REPEAT if again else 0.0), k))
    return out


def _voice_silent(a: A.Audio, t: float, lyr: list) -> bool:
    """Outside the sung lines, is the separated voice quiet at t? (A hook found there by its
    sound is then an instrument sounding like it, not a chant the lyrics leave out.)"""
    v = getattr(a, "voice", None)
    if v is None or not lyr:
        return False
    for i, (t0, text, t1) in enumerate(lyr):
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0)
        if text.strip() and t0 - 0.5 <= t <= nxt:
            return False
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    seg = v.a.rms[v.a.frame(t - 0.05):v.a.frame(t + 0.35) + 1] / loud
    return not len(seg) or float(np.max(seg)) < PHRASE_LOUD


HOOK_WORD_SEEN = 0.2      # an aligned hook word at least this sure says where the line sings its hook ...
HOOK_WORD_OFF_S = 0.4     # ... a hook found by its sound further than this from it in that line is a wrong one


def hooks_from_words(moms: list[dict], a: A.Audio, hits: list[dict], lyr: list, hooks: set) -> list[dict]:
    """Where the aligner (align.py) places the line's hook words, the hook is there: a hook found
    by its sound in that line but HOOK_WORD_OFF_S or more away from all of them is another sound
    that resembles it (a syllable sung just before, on the same note), and goes; a hook word the
    aligner is sure of (WORD_SURE) with no hook near it gets one, on the hit nearest to it. A hook
    word that is a line of its own, shouted ("Go!"), is where the voice starts it: the aligner can
    put a raspy word a few tenths of a second off. Every time moves by --hook-offset, like the hooks."""
    words = [w for w in (getattr(a, "words", None) or []) if _is_hook(w["word"], hooks)]
    if not words or not lyr:
        return hits
    off = float(getattr(a, "hook_offset", 0.0) or 0.0)
    shouts = _shout_starts(a, lyr)
    words = [{**w, "t": shouts.get(w["line"], w["t"]) + off} for w in words]
    seen: dict[int, list[float]] = {}
    for w in words:
        if w["score"] >= HOOK_WORD_SEEN:
            seen.setdefault(w["line"], []).append(w["t"])
    out = []
    for m in hits:
        # (every line it may belong to: a hit just before a line's time tag is often its first word)
        lis = [i for i, (t0, _, t1) in enumerate(lyr)
               if t0 - 0.6 <= m["t"] < (lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0))]
        known = [x for i in lis for x in seen.get(i, [])]
        if known and min(abs(m["t"] - x) for x in known) > HOOK_WORD_OFF_S:
            continue
        out.append(m)
    for w in words:
        if w["score"] < WORD_SURE or any(abs(m["t"] - w["t"]) <= 0.3 for m in out):
            continue
        near = [m for m in moms if abs(m["t"] - w["t"]) <= WORD_SNAP_S]
        if near:
            out.append(min(near, key=lambda m: abs(m["t"] - w["t"])))
    return sorted(out, key=lambda m: m["t"])


REPEAT_LINE_MATCH = 0.6   # a repeat of a lyric line sung this much like the line (its voice's loudness): sung the same
REPEAT_LINE_SNAP_S = 0.09 # ... its hook goes on the hit this close to where the line has it


def stamp_hooks_on_repeats(moms: list[dict], a: A.Audio, hits: list[dict], lyr: list, hooks: set) -> list[dict]:
    """A lyric line sung again (the same words, every chorus) gets its hook hits wherever the
    line has them: the hook found by its sound in one chorus is often missed in another (other
    backing, other mixing). Each repeat with hook hits is lined up with every other repeat by the
    voice (the loudness of the separated voice, around its hooks: the rest of a long line differs
    with the ad-libs), and where they match (REPEAT_LINE_MATCH) its hook hits are stamped on the
    other, on the hit within REPEAT_LINE_SNAP_S. Returns the hits, with the stamped ones."""
    v = getattr(a, "voice", None)
    if v is None or not lyr or not hits:
        return hits
    env = v.a.rms / (float(np.percentile(v.a.rms, 95)) or 1.0)
    hop = v.a.hop_s
    groups: dict[str, list] = {}
    for i, (t0, text, t1) in enumerate(lyr):
        if not _is_hook(text, hooks):
            continue
        key = " ".join(re.findall(r"[^\W_]+", text.lower()))
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0)
        groups.setdefault(key, []).append((t0, min(nxt, t0 + 8.0)))
    out = list(hits)
    for spans in groups.values():
        if len(spans) < 2:
            continue
        votes: dict = {}                                    # target repeat -> where its matching repeats have hooks
        for ref in spans:                                   # (each repeat lends its hooks to the others that match it)
            ref_hits = [m for m in hits if ref[0] - 0.3 <= m["t"] < ref[1]]
            if not ref_hits:
                continue
            # (lined up around its hook: the rest of a long line differs with the ad-libs)
            w0 = max(ref[0] - 0.3, min(m["t"] for m in ref_hits) - 1.5)
            w1 = min(ref[1], max(m["t"] for m in ref_hits) + 1.0)
            f0, f1 = v.a.frame(w0), v.a.frame(w1)
            x = env[f0:f1] - env[f0:f1].mean()
            nx = float(np.linalg.norm(x)) or 1.0
            for s in spans:
                if s is ref:
                    continue
                base = s[0] - ref[0]
                best = (-1.0, 0.0)
                for d in np.arange(base - 0.6, base + 0.6, hop):
                    g0 = v.a.frame(w0 + d)
                    y = env[g0:g0 + len(x)] if g0 >= 0 else np.array([])
                    if len(y) < len(x):
                        continue
                    y = y - y.mean()
                    c = float(np.dot(x, y)) / (nx * (float(np.linalg.norm(y)) or 1.0))
                    if c > best[0]:
                        best = (c, float(d))
                if best[0] >= REPEAT_LINE_MATCH:
                    votes.setdefault(s, []).extend(h["t"] + best[1] for h in ref_hits)
        for s, ts in votes.items():
            for T in sorted(ts):
                # (only where the repeat has no hook near it: a hook its sound found stays, the
                # hooks found are a little off from chorus to chorus, so no "agreement" moves one)
                if any(abs(m["t"] - T) <= 0.3 for m in out):
                    continue
                near = [m for m in moms if abs(m["t"] - T) <= REPEAT_LINE_SNAP_S]
                if near:
                    out.append(min(near, key=lambda m: (abs(m["t"] - T) - (0.03 if _strong(m) else 0.0))))
    return sorted(out, key=lambda m: m["t"])


LINE_HOOK_WIN_S = (-0.7, 0.9)   # a hook line with no hook found: its hook word is sung this near where the line puts it ...
LINE_HOOK_PAST_S = 0.3          # ... and no further past where the line's syllables put the word's end (not on the words after it)


def hooks_from_lines(moms: list[dict], a: A.Audio, hits: list[dict], lyr: list, hooks: set) -> list[dict]:
    """A line that sings the hook but got no hook hit from its sound, the aligner or its repeats
    (a line of just the title, "Mr. Moonbeam", sung over other backing: the aligner skips a line
    that short, and the sound matches no other chorus). Its hook word is sung about where the
    line's syllables put it (as hook_word_times; LINE_HOOK_WIN_S around its start, never
    LINE_HOOK_PAST_S past its end, where the line's other words are sung): the strong hit there
    that the voice sings on from (hook_word_spans: an arc's worth of singing), the most sung-on
    one nearest the estimate. No such hit: no hook (a wrong powerful double is worse than none).
    Returns the hits, with the added ones."""
    if getattr(a, "voice", None) is None or not lyr or not hooks:
        return hits
    off = float(getattr(a, "hook_offset", 0.0) or 0.0)    # (every hook moves by --hook-offset)
    out = list(hits)
    for i, (t0, text, t1) in enumerate(lyr):
        if not _is_hook(text, hooks):
            continue
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0)
        if any(t0 - 0.5 + off <= m["t"] < nxt + off for m in out):
            continue                                        # (the line has its hook)
        toks = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())
        syl = [_syllables(w) for w in toks]
        end = t1 if t1 and t1 > t0 else nxt
        dur = min(max(end - t0, 0.5), 6.0)
        for k in (k for k, w in enumerate(toks) if _is_hook(w, hooks)):
            e = t0 + off + dur * sum(syl[:k]) / sum(syl)
            e_end = t0 + off + dur * sum(syl[:k + 1]) / sum(syl)
            hi = min(e + LINE_HOOK_WIN_S[1], e_end + LINE_HOOK_PAST_S)
            cand = [m for m in moms if _strong(m) and e + LINE_HOOK_WIN_S[0] <= m["t"] <= hi
                    and not _unsung(a, m["t"]) and all(abs(m["t"] - o["t"]) >= 0.3 for o in out)]
            cand = [m for m in cand if hook_word_spans(a, [m["t"]])]
            if cand:
                out.append(max(cand, key=lambda m: _vocal(m) - 0.3 * abs(m["t"] - e)))
    return sorted(out, key=lambda m: m["t"])


MOMENT_FIELDS = ("t", "grid_t", "pos", "sub", "metric", "pct", "low", "high", "sing", "sing_lead", "groove",
                 "in_groove", "sing_mix")   # a candidate moment's own measures (candidate_moments), no marks
SHOUT_OFF_S = 0.06        # a shout the voice starts this long before or after its hit ...
SHOUT_SNAP_S = 0.05       # ... goes on the hit this close to where the voice starts
SHOUT_ATTACK_S = 0.1      # ... or on the voice's attack up to this much before it (a shout's consonant, before its pitched vowel)


def shouts_on_voice(moms: list[dict], a: A.Audio, hits: list[dict], lyr: list) -> list[dict]:
    """A hook sung as a line of its own ("Go!") is found on the beat by its sound or where the word
    aligner puts it, but a singer often shouts it off the drum: a little behind it, or an eighth
    ahead of it. With the voice starting the line SHOUT_OFF_S or more before or after the hit, the
    hook's hit (its double, and the arc from it) goes where the voice starts it, as audit.py looks for
    it, moved by --hook-offset. A hit 0.1 s before the voice reads as early, an eighth after it as
    late. Returns the hits, moved where needed, a shout's marked "shout"."""
    if getattr(a, "voice", None) is None or not lyr:
        return hits
    off = float(getattr(a, "hook_offset", 0.0) or 0.0)
    # (a hook found near a line that is one shouted word: that shout)
    shouts = [(lyr[i][0], v) for i, v in _shout_starts(a, lyr).items()]
    out = []
    for m in hits:
        vs = [v for t0, v in shouts if -0.6 <= m["t"] - off - t0 <= 1.0]
        if vs:
            m = shout_on_voice(moms, a, m, min(vs, key=lambda v: abs(v + off - m["t"])), off)
            m["shout"] = True                               # (comes down in a run of powerful doubles)
        out.append(m)
    return out


def line_entry(moms: list[dict], a: A.Audio, t0: float, m: dict) -> dict:
    """Where a line opening with the hook word really starts: the voice's first attack near the
    line's time tag that comes after a breath (0.15 s quiet), the hit on it. A strong beat near the
    tag can fall on the last syllable before the breath ("...la, la | Go home"): an arc from it
    reads as early. Returns m when the voice shows no such entry, or no hit is on it."""
    v = getattr(a, "voice", None)
    va = getattr(a, "voice_attacks", None)
    if v is None or va is None or not len(va):
        return m
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    env = v.a.rms / loud
    q = max(1, int(0.15 / v.a.hop_s))
    for x in sorted(float(y) for y in va if t0 - 0.5 <= y <= t0 + 0.6):
        f = v.a.frame(x)
        if f - q >= 0 and float(np.max(env[f - q:f - 1])) < PHRASE_LOUD and float(np.max(env[f:f + q])) >= PHRASE_LOUD:
            if abs(x - m["t"]) <= SYNC_S:
                return m
            near = [y for y in moms if abs(y["t"] - x) <= SHOUT_SNAP_S]
            return min(near, key=lambda y: abs(y["t"] - x)) if near else m
    return m


def shout_on_voice(moms: list[dict], a: A.Audio, m: dict, vs: float, off: float = 0.0) -> dict:
    """The moment a shout chosen at m is really hit on: where the voice starts it (vs, the line's
    _voice_start), moved by off (--hook-offset), when that is SHOUT_OFF_S or more before or after m:
    the voice's attack there (or up to SHOUT_ATTACK_S before it: a word's consonant comes before the
    pitched note), a moment made there if none is that close (a copy of m: as strong; m stays a plain
    hit); with no attack heard there, the moment nearest it within SHOUT_SNAP_S; else m (a block needs
    a sound under it)."""
    target = vs + off
    if abs(target - m["t"]) < SHOUT_OFF_S:
        return m
    va = getattr(a, "voice_attacks", None)
    att = [float(x) for x in (va if va is not None else []) if -SHOUT_ATTACK_S <= x - target <= SHOUT_SNAP_S + 0.01]
    if not att:
        near = [x for x in moms if abs(x["t"] - target) <= SHOUT_SNAP_S]
        return min(near, key=lambda x: abs(x["t"] - target)) if near else m
    T = float(min(att, key=lambda x: abs(x - target)))
    near = [x for x in moms if abs(x["t"] - T) <= 0.025]
    if near:
        return min(near, key=lambda x: abs(x["t"] - T))
    nb = sorted(moms, key=lambda x: abs(x["t"] - m["t"]))[:2]
    ibi = abs(nb[1]["t"] - nb[0]["t"]) / abs(nb[1]["pos"] - nb[0]["pos"]) if len(nb) > 1 and nb[1]["pos"] != nb[0]["pos"] else 0.5
    m2 = {**m, "t": T, "pos": m["pos"] + (T - m["t"]) / max(ibi, 1e-6)}
    moms.append(m2)
    moms.sort(key=lambda x: x["t"])
    return m2


def hook_moments(moms: list[dict], a: A.Audio, hook_times: list[float], slack: float = LYRIC_SLACK_S) -> list[dict]:
    """Every moment the song's hook word is sung: the lines with the title's words say roughly
    where (timed lyrics are often half a second or more off), the sound says exactly. The hook's
    sound is the strong sung note near one of those lines that the others sound most like; every
    beat or groove hit that sounds like it (HOOK_MATCH) is the hook again, also where the lyrics
    leave it out (a chant in the intro or the outro, the hook sung twice in one line)."""
    strong = [m for m in moms if _strong(m)]
    cands = [sorted((m for m in strong if abs(m["t"] - t0) <= slack),
                    key=lambda m: -(_vocal(m) - 0.3 * abs(m["t"] - t0)))[:4] for t0 in hook_times]
    cands = [c for c in cands if c]
    if not cands:
        return []
    ref = cands[0][0]
    if len(cands) > 1:
        flat = [m for c in cands for m in c]
        best = -1e9
        for m in flat:
            sims = dict(zip(map(id, flat), A.sound_similarity(a, m["t"], [x["t"] for x in flat])))
            score = sum(max(sims[id(x)] for x in c) for c in cands if not any(x is m for x in c))
            if score > best:
                best, ref = score, m
    sims = A.sound_similarity(a, ref["t"], [m["t"] for m in strong])
    out: list[dict] = []
    for sim, m in sorted(zip(sims, strong), key=lambda p: -p[0]):
        if sim < HOOK_MATCH:
            break
        if all(abs(m["t"] - o["t"]) >= 0.3 for o in out):
            out.append(m)
    # matching the beat itself, not a word (a loop that repeats unchanged): keep only the hook lines' own
    beat_s = float(np.median(np.diff([m["t"] for m in moms if m["sub"] == 1.0]))) if len(moms) > 8 else 0.5
    bars = max(1.0, (moms[-1]["t"] - moms[0]["t"]) / (4 * max(0.2, beat_s)))
    if len(out) > 0.3 * bars:
        out = [m for m in out if any(abs(m["t"] - t0) <= slack for t0 in hook_times)]
    return sorted(out, key=lambda m: m["t"])


TEMPLATE_SNAP_S = 0.09   # a word stamped from the line template goes on the hit this close to it
TEMPLATE_TOL_S = 0.08    # sure word times this close (after their hook) are one place in the line
TEMPLATE_MIN = 3         # an echo word's place needs this many sure times (a hook word sung again: 2)
PAIR_S = 0.7             # a word sung again this soon is a pair: two doubles linked by arcs
PAIRED_LINE_S = 2.0      # a chorus line with placed pairs: no voice-run arced burst this soon after a pair
TEMPLATE_HOOK_S = 1.0    # the hook word sung again within this long after the first ("dance dance")


def line_template(words: list[dict], hook_times: list[float], hooks: set, echo_words: set) -> list[tuple]:
    """Where a chorus line sings its words after its first hook word: [(word, offset s, is_hook)]
    for the hook word sung again right after it and the echo words, each a place the aligner
    was sure of several times (sure word times, measured from the hook before them, that agree
    within TEMPLATE_TOL_S; TEMPLATE_MIN of them for an echo word). A word the aligner is not
    sure enough of gets no place: no double rather than a wrong one."""
    gap = float(np.median(np.diff(hook_times))) if len(hook_times) > 1 else 5.0
    offs: dict[str, list[float]] = {}
    for w in words:
        word = w["word"].lower()
        hook = _is_hook(word, hooks)
        if not hook and word not in echo_words:
            continue
        before = [h for h in hook_times if h <= w["t"] + 0.05]
        if not before:
            continue
        off = w["t"] - before[-1]
        if 0.1 < off < (TEMPLATE_HOOK_S if hook else min(gap, 6.0)):
            offs.setdefault(word, []).append(off)
    out = []
    for word, vals in offs.items():
        vals.sort()
        cluster = [vals[0]]
        for v in vals[1:] + [None]:
            if v is not None and v - cluster[-1] <= TEMPLATE_TOL_S:
                cluster.append(v)
                continue
            if len(cluster) >= (2 if _is_hook(word, hooks) else TEMPLATE_MIN):
                out.append((word, float(np.median(cluster)), _is_hook(word, hooks)))
            cluster = [v] if v is not None else []
    return out


def mark_lyric_lines(moms: list[dict], a: A.Audio) -> None:
    """Timed lyrics (a.lyrics): where the singing is, and where the hook is.
    - Outside the sung lines a melody note starting is an instrument (an intro's flute, a
      synth lead): it is no vocal entrance, so it gets no double hit there.
    - The hook (the title's words), wherever it is sung, is a strong vocal entrance: the powerful
      same-way double hit (hook_moments finds them by their sound).
    - Each other line's first sung note is a vocal entrance."""
    lyr = getattr(a, "lyrics", None) or []
    if not lyr:
        return
    hooks = getattr(a, "hook_words", set())
    spans = [(t0 - LYRIC_SLACK_S, t1 + 0.5) for t0, _, t1 in lyr]
    for m in moms:
        if not any(s0 <= m["t"] <= s1 for s0, s1 in spans):
            m["sing"] = min(m.get("sing", 0.0), SUNG_ENTRY - 0.05)
            m["sing_lead"] = min(m.get("sing_lead", 0.0), SUNG_ENTRY - 0.05)
    words = [w for w in (getattr(a, "words", None) or []) if w["score"] >= WORD_SURE]
    # each place a line sings the hook word is found by its own sound (a line singing it twice
    # sings it to different notes); a place sung only once in the song goes with the first
    places = hook_word_times(lyr, hooks, by_place=True)
    # where the aligner already knows the line sings the hook again at once ("dance dance": the line
    # template has it), that is the second hook word: a pair placed after the first, not a place
    # of its own
    if len(places) > 1 and words:
        first = hook_moments(moms, a, places.get(0, []))
        if len(first) >= 2 and any(h_ for _, _, h_ in line_template(words, [m["t"] for m in first], hooks, set())):
            places = {0: places[0]}
    hits = []
    for k, times in sorted(places.items()):
        if k and len(times) < 2:
            continue
        for m in hook_moments(moms, a, times):
            if all(abs(m["t"] - o["t"]) >= 0.3 for o in hits):
                hits.append(m)
    hits.sort(key=lambda m: m["t"])
    # the user heard the hook land early or late (--hook-offset): every hook, and the words placed
    # after it, move by that much
    off = float(getattr(a, "hook_offset", 0.0) or 0.0)
    if off:
        moved = []
        for m in hits:
            near = [x for x in moms if abs(x["t"] - (m["t"] + off)) <= 0.06]
            if near:
                moved.append(min(near, key=lambda x: abs(x["t"] - (m["t"] + off))))
        hits = moved
        words = [{**w, "t": w["t"] + off} for w in words]
    hits = [m for m in hits if not _in_other_line(m["t"], lyr, hooks) and not _voice_silent(a, m["t"], lyr)
            and not _unsung(a, m["t"])]
    hits = hooks_from_words(moms, a, hits, lyr, hooks)
    hits = stamp_hooks_on_repeats(moms, a, hits, lyr, hooks)
    hits = hooks_from_words(moms, a, hits, lyr, hooks)      # (a stamped hook the aligner places elsewhere goes too)
    hits = hooks_from_lines(moms, a, hits, lyr, hooks)      # (a hook line still without its hook)
    hits = shouts_on_voice(moms, a, hits, lyr)              # (then each one a line of its own: where the voice starts it)
    for m in hits:
        m["sing"] = m["sing_lead"] = 1.0
        m["lyric"] = "hook"
    # echo words: a word or a pair of words the line sings twice in a row ("run run", "move
    # move"), besides the hook: found by their sound like the hook, a lighter double each time
    groups: dict[str, list[float]] = {}
    sure_groups: dict[str, list[float]] = {}
    by_line: dict[int, dict[int, float]] = {}
    for w in words:
        by_line.setdefault(w["line"], {})[w["k"]] = w["t"]
    for li, (t0, text, t1) in enumerate(lyr):
        toks = [w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) >= 2]
        dur = min(t1 - t0, 4.0)
        for size in (1, 2):
            for k in range(len(toks) - 2 * size + 1):
                word = " ".join(toks[k:k + size])
                if toks[k:k + size] == toks[k + size:k + 2 * size] and not _is_hook(word, hooks):
                    groups.setdefault(word, []).append(t0 + dur * k / max(1, len(toks)))
                    for kk in (k, k + size):                # both times it is sung, where the aligner is sure
                        if kk in by_line.get(li, {}):
                            sure_groups.setdefault(word, []).append(by_line[li][kk])
                    break
    taken = [m["t"] for m in hits]
    if words and len(hits) >= 2:
        # every chorus line sings its words at the same places after its first hook word: where
        # the aligner is sure of a word, that place (an offset from the hook) is stamped on every
        # hook; the hook word again is a powerful double, an echo word a lighter one
        echo_words = {t for g in groups for t in g.split()}
        stamps = line_template(words, sorted(m["t"] for m in hits), hooks, echo_words)
        hook_word = next(iter(sorted(hooks)), "")
        pair_id = 0
        for h in sorted(m["t"] for m in hits):
            placed = [(hook_word if len(hooks) == 1 else None, next(m for m in hits if m["t"] == h))]
            for word, after, is_hook in stamps:     # (after the hook; `off` stays --hook-offset, used below)
                t = h + after          # every hook found by its sound (timed lyrics often leave out repeated lines)
                near = [m for m in moms if abs(m["t"] - t) <= TEMPLATE_SNAP_S]
                if not near:
                    spare = [m for m in (getattr(a, "spare_moments", None) or []) if abs(m["t"] - t) <= TEMPLATE_SNAP_S]
                    if not spare:
                        continue
                    near = [min(spare, key=lambda m: abs(m["t"] - t))]
                    moms.append(near[0])
                    moms.sort(key=lambda m: m["t"])
                m = min(near, key=lambda m: abs(m["t"] - t))
                if any(abs(m["t"] - x) < 0.12 for x in taken):
                    continue
                if is_hook:
                    m["sing"] = m["sing_lead"] = 1.0
                    m["lyric"] = "hook"
                else:
                    m["soft_double"] = True
                    m["echo"] = word
                    m["sing"] = max(m.get("sing", 0.0), SUNG_ENTRY + 0.05)     # both hands kept free for it
                    m["sing_lead"] = max(m.get("sing_lead", 0.0), SUNG_ENTRY + 0.05)
                taken.append(m["t"])
                # (the word itself: with a title of one hook word every hook is that word; with
                # several, "the hook" is no word of its own)
                placed.append((word if not is_hook or len(hooks) > 1 else hook_word, m))
            # the same word twice in a row: an arced burst of doubles (both sabers cut both words,
            # each carried by an arc from the first to the second), strong but not the strongest
            placed.sort(key=lambda wm: wm[1]["t"])
            for (w0, m0), (w1, m1) in zip(placed, placed[1:]):
                # (the same word sung twice; "man" then "down" of a two-word title is no pair)
                same = w0 is not None and w1 is not None and (w0 == w1 or (len(hooks) == 1 and _is_hook(w0, hooks) and _is_hook(w1, hooks)))
                if same and 0.2 < m1["t"] - m0["t"] <= PAIR_S \
                        and not m0.get("pair") and not m1.get("pair"):
                    pair_id += 1
                    m0["pair"], m1["pair"] = (pair_id, 0), (pair_id, 1)
        groups = {}                                         # (placed from the template instead)
    free = [m for m in moms if all(abs(m["t"] - x) > 0.3 for x in taken)]
    for word, times in groups.items():
        if len(times) < 2:
            continue                                        # sung once: not a repeated pattern
        sure = sure_groups.get(word, [])
        found = hook_moments(free, a, sure, WORD_SLACK_S) if len(sure) >= 2 else hook_moments(free, a, times)
        for m in found:
            if all(abs(m["t"] - x) > 0.3 for x in taken):
                m["soft_double"] = True
                m["echo"] = word
                taken.append(m["t"])
    # each line's first word: where the aligner is sure of it, there; else near the line's time tag
    first_word = {w["line"]: w["t"] for w in words if w["k"] == 0}
    for li, (t0, text, _) in enumerate(lyr):
        toks = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower())
        hook = bool(toks) and _is_hook(toks[0], hooks)      # (the line opens with the hook word)
        if hook and any(abs(m["t"] - (t0 + off)) <= LYRIC_SLACK_S for m in hits):
            continue                                        # (its hook is placed: the hook moved by --hook-offset too)
        # a line that is one shouted word ("Go!") is as big as the hook: a powerful double,
        # where the voice starts it
        shout = len(re.findall(r"[^\W_]+", text)) == 1
        ref, snap = (first_word[li], WORD_SNAP_S) if li in first_word else (t0, LYRIC_SNAP_S)
        # (where the voice starts it, also where the aligner is sure of the word: a shout is raspy,
        # and the aligner can put it a few tenths of a second late)
        voiced = shout and _voice_start(a, t0) is not None
        if voiced:
            ref, snap = _voice_start(a, t0), WORD_SNAP_S
        if shout and hook and any(m.get("lyric") == "hook" and abs(m["t"] - ref) <= 0.6 for m in moms):
            continue                                        # (the shout is the hook, already placed; another
            # word shouted right after the hook word, "...tolu dena | Hoka!", is a shout of its own: the
            # hook word's double before it gives way, as in a run of powerful doubles)
        near = [m for m in moms if abs(m["t"] - ref) <= snap and _strong(m)] or \
               [m for m in moms if abs(m["t"] - ref) <= snap]
        if shout and voiced:
            # where the voice shouts it: the hit nearest the shout's own start, a beat or not. A
            # singer often shouts a little behind the drum; a hit on the beat 0.1 s before the voice
            # (and the arc from it) reads as early
            near = [m for m in moms if abs(m["t"] - ref) <= snap]
            if not near:
                # (no hit there: the voice's own attack where it starts the shout, as shout_on_voice
                # finds it, a moment made on it as strong as the nearest one, none of that one's
                # marks taken along; none heard: no shout placed)
                nb = min(moms, key=lambda m: abs(m["t"] - ref), default=None)
                tmpl = {k: v for k, v in nb.items() if k in MOMENT_FIELDS} if nb is not None else None
                n0 = len(moms)
                got = shout_on_voice(moms, a, tmpl, ref, off if hook else 0.0) if tmpl is not None else None
                target = ref + (off if hook else 0.0)
                if got is not None and got is tmpl:         # (it kept the hit it was given: that hit itself where it
                    got = nb if abs(nb["t"] - target) < SHOUT_OFF_S else None   # is that close (--hook-offset), else none)
                if got is not None and -SHOUT_ATTACK_S - 0.005 <= got["t"] - target <= SHOUT_SNAP_S + 0.005:
                    near = [got]
                elif len(moms) > n0:                        # (a moment it made on an attack out of reach: taken out)
                    moms[:] = [m for m in moms if m is not got]
        if not near:
            continue
        if shout and voiced:
            best = min(near, key=lambda m: abs(m["t"] - ref))
        else:
            best = max(near, key=lambda m: _vocal(m) + 0.2 * m["metric"] - 0.8 * abs(m["t"] - ref))
        if voiced:
            best = shout_on_voice(moms, a, best, ref, off if hook else 0.0)   # (shouted off the beat: on the voice)
        elif hook and not shout and li not in first_word:
            best = line_entry(moms, a, t0, best)            # (the hook word opening the line: where the voice comes in)
        level = 1.0 if hook or shout else SUNG_ENTRY + 0.05
        if shout:
            best["shout"] = True
        best["sing"] = max(best.get("sing", 0.0), level)
        best["sing_lead"] = max(best.get("sing_lead", 0.0), level)
        if best.get("lyric") != "hook":                     # (a hook stays the hook)
            # (a line opening with the hook word, where the hook's sound was not found: its first
            # word is the hook all the same, a powerful double like every other time it is sung)
            best["lyric"] = "hook" if shout or hook else text


ECHO_MATCH = 0.8          # a stretch sounding this much like the song's ending figure is that figure again
ECHO_EXTRA_BEATS = 4      # ... its strong hits are powerful doubles up to this many beats past the figure


# A block right behind a block of the other colour on the same spot is hidden by it until late: the
# player cannot read its arrow (a vision block). Human maps almost never do it within this long
# (per 100 blocks within 0.45 s: Hard 0.5, Expert+ 2; within 0.2 s none).
VISION_S = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.45, "Expert": 0.3, "ExpertPlus": 0.25}
# On the spot straight in front of the eyes (the middle row's two centre lanes) a block hides the
# next one there of its own colour too, until it is cut (unless one swing cuts both: a stack, a
# burst, metrics.swings). Human One Saber levels have none in 7,690 blocks.
EYE_SPOTS = {(1, 1), (2, 1)}


def vision_blocks(notes, window: float) -> list:
    """(front, hidden) pairs: a block on the same spot within `window` s after another, of the other
    colour, or of the same colour on a spot straight in front of the eyes (EYE_SPOTS) and not cut
    by the same swing."""
    ns = sorted(notes, key=lambda n: n.t)
    swing_of = None
    out = []
    for i, n in enumerate(ns):
        for m in ns[i + 1:]:
            if m.t - n.t > window:
                break
            if m.t - n.t <= 0.02 or (m.x, m.y) != (n.x, n.y):
                continue
            if m.c != n.c:
                out.append((n, m))
            elif (n.x, n.y) in EYE_SPOTS:
                if swing_of is None:
                    swing_of = {id(o): k for k, sw in enumerate(swings(ns)) for o in sw}
                if swing_of[id(m)] != swing_of[id(n)]:
                    out.append((n, m))
    return out


# A quick crossover: right after one hand's block, the other hand's block in its lane or beyond (the
# left hand on or right of the right hand's lane, or the other way round), so the arms must cross. Human maps
# have none on Easy and Normal and few fast ones on harder levels; within these windows the
# generator has none. Both hands moving over together is no crossover (a sway: both left, then
# both right, each pair stacked on its side): the first hand has a block of its own at the second's
# time, on its own side of it.
CROSS_S = {"Easy": 0.6, "Normal": 0.5, "Hard": 0.35, "Expert": 0.2, "ExpertPlus": 0.15}


def crossovers(notes, window: float) -> list:
    """(first, second) pairs of blocks of the two hands within `window` s whose lanes cross."""
    ns = sorted(notes, key=lambda n: n.t)
    out = []
    for i, n in enumerate(ns):
        for m in ns[i + 1:]:
            if m.t - n.t > window:
                break
            if m.c != n.c and m.t - n.t > 0.02:
                l, r = (n, m) if n.c == 0 else (m, n)
                if l.x >= r.x:                              # (one lane for both hands in quick turn: as bad)
                    along = [o for o in ns if o.c == n.c and abs(o.t - m.t) < 0.02]
                    if along and all(o.x <= m.x if o.c == 0 else o.x >= m.x for o in along):
                        continue                            # (both hands moved over together)
                    out.append((n, m))
    return out


def _crosses(notes, n, x, window: float) -> bool:
    """Would block n on lane x cross a block of the other hand within `window` s?"""
    for o in notes:
        if o is n or o.c == n.c or abs(o.t - n.t) > window:
            continue
        if (n.c == 0 and x >= o.x) or (n.c == 1 and x <= o.x):
            return True
    return False


def clear_crossings(notes, diff: str) -> int:
    """Move the later block of each quick crossover back to its own hand's side (same row, else a
    row up or down), to a spot free and uncrossed around that time; with none, leave it out.
    Returns how many moved or left out."""
    w, vw = CROSS_S[diff], VISION_S[diff]
    top = diff not in ("Easy", "Normal")
    done = 0
    for _, m in crossovers(notes, w):
        if m not in notes:
            continue
        lanes = range(m.x, -1, -1) if m.c == 0 else range(m.x, 4)
        spot = None
        for dy in (0, 1, -1):
            for x in lanes:
                y = m.y + dy
                if not (0 <= y <= (2 if top else 1)) or (m.c == 0 and x == 3) or (m.c == 1 and x == 0):
                    continue
                if _crosses(notes, m, x, w):
                    continue
                if any(o is not m and abs(o.t - m.t) <= vw and (o.x, o.y) == (x, y) for o in notes):
                    continue
                spot = (x, y)
                break
            if spot:
                break
        if spot:
            m.x, m.y = spot
        else:
            notes.remove(m)
        done += 1
    return done


def clear_vision(notes, diff: str) -> int:
    """Move each hidden block one lane towards its own hand's side (else the other way, a row up
    or down, or two lanes over) to a spot free around that time; one with no free spot is left
    out (a block fewer beats one the player cannot read). Returns how many moved or left out."""
    w = VISION_S[diff]
    top = diff not in ("Easy", "Normal")
    moved = 0
    for _, n in vision_blocks(notes, w):
        side = -1 if n.c == 0 else 1
        placed = False
        for x, y in ((n.x + side, n.y), (n.x - side, n.y), (n.x, n.y + 1), (n.x, n.y - 1),
                     (n.x + side, n.y + 1), (n.x - side, n.y + 1), (n.x + 2 * side, n.y), (n.x - 2 * side, n.y)):
            if not (0 <= x <= 3 and 0 <= y <= (2 if top else 1)) or (n.c == 0 and x == 3) or (n.c == 1 and x == 0):
                continue
            if any(o is not n and abs(o.t - n.t) <= w and (o.x, o.y) == (x, y) for o in notes):
                continue
            if _crosses(notes, n, x, CROSS_S[diff]):
                continue                                    # never into a spot that crosses the other hand
            n.x, n.y = x, y
            moved += 1
            placed = True
            break
        if not placed and n in notes:
            notes.remove(n)
            moved += 1
    return moved


# Arms held up tire fast (the blood drains from them). Official maps keep the top row for up cuts and
# a few accents: Hard 1.7% of blocks, Expert 4.7%, Expert+ 17% (human custom maps 16-24%; generated
# levels before 1.6 20-25%, a hand up for up to 28 blocks in a row). A level keeps at most this share
# of its blocks in the top row, and in its two outer corners (arms up and out), and a hand no more
# than TOP_RUN top-row blocks in a row; up cuts, and arms-up poses danced on strong moments, stay up
# first. Easy and Normal have no top row at all.
TOP_CAP = {"Hard": 0.06, "Expert": 0.10, "ExpertPlus": 0.16}
CORNER_CAP = {"Hard": 0.02, "Expert": 0.04, "ExpertPlus": 0.06}
TOP_RUN = {"Hard": 2, "Expert": 2, "ExpertPlus": 3}
TOP_KEEP = {0: 3.0, 4: 2.0, 5: 2.0, 8: 1.0, 2: 0.8, 3: 0.8, 6: 0.3, 7: 0.3, 1: 0.0}   # (by cut: how natural up there)
TOP_QUICK_S = 0.3         # a hand with a block this close before or after it comes down one row only


def top_row_counts(notes) -> tuple[int, int]:
    """(blocks in the top row, of them in its outer corners)."""
    top = [n for n in notes if n.y == 2]
    return len(top), sum(1 for n in top if n.x in (0, 3))


def top_runs(notes, longest: int) -> list[list[Note]]:
    """Each hand's runs of more than `longest` top-row blocks in a row (its blocks in time order; a stack
    or a burst, blocks of one swing, counts once)."""
    out = []
    for c in (0, 1):
        run: list = []
        last_t = None
        for n in sorted((n for n in notes if n.c == c), key=lambda n: n.t):
            if last_t is not None and n.t - last_t <= SWING_MERGE_S and run and n.y == 2:
                run.append(n)                                   # (the same swing)
                last_t = n.t
                continue
            if n.y == 2:
                run.append(n)
            else:
                if len({round(o.t, 2) for o in run}) > longest:
                    out.append(run)
                run = []
            last_t = n.t
        if len({round(o.t, 2) for o in run}) > longest:
            out.append(run)
    return out


def limit_top_row(notes: list[Note], diff: str, strong: set) -> int:
    """Bring top-row blocks down (a down cut to the bottom row, where official maps cut it; others a row)
    until the level keeps no more than TOP_CAP of its blocks in the top row, CORNER_CAP in its outer
    corners, and no hand more than TOP_RUN in a row. `strong`: the rounded times of the level's strong
    moments (a pose of both hands up there stays up the longest). A block comes down only to a spot that
    is free, hides nothing, crosses no hand and leaves a two-hand hit's hands clear of each other; a
    pose of both hands up comes down together. Returns how many blocks came down."""
    if diff not in TOP_CAP or len(notes) < 20:
        return 0
    vw = VISION_S[diff]
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    hand = {c: sorted((n for n in notes if n.c == c), key=lambda n: n.t) for c in (0, 1)}
    idx = {id(n): i for c in (0, 1) for i, n in enumerate(hand[c])}

    def quick(n) -> bool:
        h, i = hand[n.c], idx[id(n)]
        near = [h[j] for j in (i - 1, i + 1) if 0 <= j < len(h)]
        return any(SWING_MERGE_S < abs(o.t - n.t) < TOP_QUICK_S for o in near)

    def group(n) -> list:
        """n with what comes down with it: the other hand's top-row block at that moment (a pose of
        both arms up), or the other hand's block right under it (a side stack keeps its order)"""
        at = by_t[round(n.t, 3)]
        g = [o for o in at if o.y == 2]
        if len(g) == 2 and {o.c for o in g} == {0, 1}:
            return g
        under = [o for o in at if o.c != n.c and o.x == n.x and o.y == n.y - 1]
        return [n] + under

    def keep(g) -> float:
        v = sum(TOP_KEEP.get(o.d, 0.5) for o in g) / len(g)
        if len(g) == 2 and round(g[0].t, 2) in strong:
            v += 2.0
        return v - 0.5 * sum(1 for o in g if o.x in (0, 3)) / len(g)

    def fits(o, y, moving) -> bool:
        """o can sit in row y of its lane (a block keeps its lane here: no crossing changes)"""
        if y < 0 or (o.x in (1, 2) and y == 1 and diff == "Hard"):
            return False                                        # (eye height straight ahead, below Expert)
        for p_ in notes:
            if p_ is o or any(p_ is q for q in moving) or abs(p_.t - o.t) > vw or (p_.x, p_.y) != (o.x, y):
                continue
            if abs(p_.t - o.t) <= 0.02 or p_.c != o.c or (o.x, y) in EYE_SPOTS:
                return False                                    # (taken, or it would hide or be hidden by that block)
        return True

    def pair_ok(g, rows) -> bool:
        """the hands of the two-hand hit at that moment stay clear of each other"""
        at = [o for o in by_t[round(g[0].t, 3)] if o.c in (0, 1)]
        if len({o.c for o in at}) < 2 or len(at) != 2:
            return True
        r, b = (at[0], at[1]) if at[0].c == 0 else (at[1], at[0])
        ry, by_ = rows.get(id(r), r.y), rows.get(id(b), b.y)
        if _inward(ry, r.d, by_, b.d):
            return False
        return not (ry == by_ and b.x - r.x == 1 and (r.d in TOWARD_OTHER[0] or b.d in TOWARD_OTHER[1]))

    def bring_down(g) -> int:
        """move the group down (two rows for a down cut where it can, else one); how many of its
        blocks left the top row (0: it stays)"""
        drops = (2, 1) if all(o.d in (1, 6, 7) for o in g) else (1, 2)
        for dy in drops:
            if dy == 2 and any(quick(o) for o in g):
                continue                                        # (a quick hand comes down one row only)
            rows = {id(o): o.y - dy for o in g}
            if all(fits(o, o.y - dy, g) for o in g) and pair_ok(g, rows):
                up = sum(1 for o in g if o.y == 2)
                for o in g:
                    o.y -= dy
                return up
        return 0

    lowered = 0
    # 1. no hand up too long: in each long run, the blocks that belong up the least come down first
    for _ in range(3):
        runs = top_runs(notes, TOP_RUN[diff])
        if not runs:
            break
        for run in runs:
            for n in sorted(run, key=lambda o: keep(group(o))):
                if n.y != 2:
                    continue
                lowered += bring_down(group(n))
                if not any(len({round(o.t, 2) for o in r}) > TOP_RUN[diff] for r in top_runs(run, TOP_RUN[diff])):
                    break
    # 2. the level's shares
    total = len(notes)
    cap, corner_cap = int(TOP_CAP[diff] * total), int(CORNER_CAP[diff] * total)
    top, corners = top_row_counts(notes)
    if top > cap or corners > corner_cap:
        seen: set = set()
        groups = []
        for n in notes:
            if n.y == 2 and id(n) not in seen:
                g = group(n)
                seen.update(id(o) for o in g)
                groups.append((g, [o.y for o in g]))
        for g, ys in sorted(groups, key=lambda gy: (keep(gy[0]), gy[0][0].t)):
            top, corners = top_row_counts(notes)
            if top <= cap and corners <= corner_cap:
                break
            if top <= cap and not any(o.x in (0, 3) for o in g):
                continue                                        # (only corners are over: the others stay)
            if [o.y for o in g] != ys:
                continue                                        # (moved since, with another group)
            lowered += bring_down(g)
    return lowered


# Crossed arms (bsmap.arm_cross): official maps cross them on 1.5% of their Hard two-hand hits, 2.9%
# of Expert, 8.8% of Expert+ (next to none on Easy and Normal), most often both hands cutting down
# side by side with the lanes swapped (red right of blue), then both up; mostly one at a time, now
# and then two in a row, and the hands come into the cross and leave it with time to spare (their
# own blocks 0.3-0.5 s away at the median). Generated levels cross a little under that share, on
# strong moments where a two-hand hit already cuts both down (or both up) side by side; a dance
# figure written with crossed wrists (a moves file's crossed pose) keeps its cross, a run of them too.
ARM_CROSS_SHARE = {"Hard": 0.012, "Expert": 0.025, "ExpertPlus": 0.06}
ARM_CROSS_GAP_S = {"Hard": 0.5, "Expert": 0.4, "ExpertPlus": 0.3}    # each hand's own blocks this far away
ARM_CROSS_APART_BEATS = 4.0     # crossed hits (not a figure's) this far apart at least


def _pairs_at(notes) -> list:
    """(red, blue) of each two-hand hit of one block a hand."""
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    out = []
    for g in by_t.values():
        rs, bs = [n for n in g if n.c == 0], [n for n in g if n.c == 1]
        if len(rs) == 1 and len(bs) == 1:
            out.append((rs[0], bs[0]))
    return out


def cross_arms(notes: list[Note], diff: str, rank: dict, designed, njs: float, beat_s: float) -> int:
    """Cross the arms of two-hand hits (see ARM_CROSS_SHARE): those a dance figure plays from a
    crossed pose (`designed`: their times), then, with `rank` (rounded time -> strength of the strong
    moments), the strongest up to the share. A pair cutting both down (or both up) side by side in
    the bottom or middle row swaps its lanes, where both hands have ARM_CROSS_GAP_S around it and the
    cross leaves no quick crossover, hidden block or blocked swing. Returns how many it crossed."""
    if diff not in ARM_CROSS_SHARE or not notes:
        return 0
    by_t: dict = {}
    for n in notes:
        by_t.setdefault(round(n.t, 3), []).append(n)
    pairs = []
    for t, g in by_t.items():
        rs, bs = [n for n in g if n.c == 0], [n for n in g if n.c == 1]
        if len(rs) == 1 and len(bs) == 1:
            pairs.append((t, rs[0], bs[0]))
    if not pairs:
        return 0
    hand = {c: sorted((n for n in notes if n.c == c), key=lambda n: n.t) for c in (0, 1)}
    idx = {id(n): i for c in (0, 1) for i, n in enumerate(hand[c])}
    window = entry_window(njs)

    def own_gap(n) -> float:
        h, i = hand[n.c], idx[id(n)]
        return min([abs(h[j].t - n.t) for j in (i - 1, i + 1) if 0 <= j < len(h)] or [9.0])

    def shape_ok(r, b) -> bool:
        return b.x - r.x == 1 and r.y == b.y <= 1 and r.d == b.d and r.d in (0, 1)

    def try_cross(t, r, b) -> bool:
        r.x, b.x = b.x, r.x
        near = [n for n in notes if abs(n.t - t) <= 1.0]
        if any(o is r or o is b for prs in (crossovers(near, CROSS_S[diff]), vision_blocks(near, VISION_S[diff]),
                                            blocked_entry(near, window)) for pr in prs for o in pr):
            r.x, b.x = b.x, r.x
            return False
        return True

    done: list[float] = []
    for t, r, b in sorted(pairs, key=lambda p: p[0]):
        if any(abs(t - u) < 0.03 for u in designed) and shape_ok(r, b) \
                and min(own_gap(r), own_gap(b)) >= 0.6 * ARM_CROSS_GAP_S[diff] and try_cross(t, r, b):
            done.append(t)
    if not rank:
        return len(done)
    want = int(ARM_CROSS_SHARE[diff] * len(pairs) + 0.5) - sum(1 for _, r, b in pairs if r.x > b.x)
    have = [t for t, r, b in pairs if r.x > b.x]
    cands = sorted(((rank[round(t, 2)], t, r, b) for t, r, b in pairs
                    if round(t, 2) in rank and shape_ok(r, b) and min(own_gap(r), own_gap(b)) >= ARM_CROSS_GAP_S[diff]),
                   key=lambda c: (-c[0], c[1]))
    for _, t, r, b in cands:
        if want <= 0:
            break
        if any(abs(t - u) < ARM_CROSS_APART_BEATS * beat_s for u in have + done):
            continue
        if try_cross(t, r, b):
            done.append(t)
            want -= 1
    return len(done)


def mark_finale_echoes(moms: list[dict], a: A.Audio, beat_s: float) -> list[float]:
    """The figure the song ends on (its finale) often comes earlier too, as a chorus ends
    or before a drop: the band hitting hard together. Wherever the song plays it again
    (audio.sound_similarity over the finale's length), its strong hits are strong moments like
    the finale's (powerful same-way doubles); the strong hits of the following bar, which the
    music plays lighter, are lighter doubles (other shapes, not both coming down). Returns where
    it was found."""
    fin = sorted(m["t"] for m in moms if m.get("finale"))
    if len(fin) < 2:
        return []
    t0, span = fin[0], fin[-1] - fin[0]
    strong = [m for m in moms if _strong(m) and m["t"] < t0 - span - 1.0]
    if not strong:
        return []
    sims = A.sound_similarity(a, t0, [m["t"] for m in strong], length=span + 0.3)
    found: list[float] = []
    for sim, m in sorted(zip(sims, strong), key=lambda p: -p[0]):
        if sim < ECHO_MATCH:
            break
        if all(abs(m["t"] - f) > span + 0.5 for f in found):
            found.append(m["t"])
    for T in found:
        region = [m for m in moms if _strong(m) and T - 0.05 <= m["t"] <= T + span + ECHO_EXTRA_BEATS * beat_s]
        if not region:
            continue
        top = max(a.strength(m["t"]) for m in region)
        for m in region:
            if a.strength(m["t"]) >= FINALE_SHARE * top and m["pct"] >= 0.9:
                if m["t"] <= T + span + 0.05:              # the figure itself: as strong as the ending
                    m["sing"] = m["sing_lead"] = 1.0
                    m["stab"] = True
                else:                                       # the bar after it: lighter doubles
                    m["soft_double"] = True
    return sorted(found)


def audible_end(a: A.Audio) -> float | None:
    """Where a song that fades out has faded FADE_CUT_DB under its body (power over 1 s windows); None
    when its music stays above that to its end (it stops rather than fades)."""
    win = max(1, int(round(1.0 / a.hop_s)))
    pw = np.convolve(np.asarray(a.rms, dtype=float) ** 2, np.ones(win) / win, mode="same")
    db = 10.0 * np.log10(np.maximum(pw, 1e-12))
    sounding = db[db > db.max() - 60.0]
    if not len(sounding):
        return None
    above = np.where(db > float(np.percentile(sounding, 75)) - FADE_CUT_DB)[0]
    if not len(above):
        return None
    t = float(above[-1] * a.hop_s)
    return t if t < a.duration - 1.0 else None


def music_stop(moms: list[dict], ring_out: float | None, faded: float | None) -> float | None:
    """The moment after which a level maps nothing: the song's final hit (mark_final_hit), else the
    earlier of where its music stops (ring_out) and where a fade-out has faded out of hearing
    (faded: audible_end)."""
    if ring_out is not None and any(m.get("final") for m in moms):
        return ring_out
    if faded is None:
        return ring_out
    return faded if ring_out is None else min(ring_out, faded)


def mark_final_hit(moms: list[dict], a: A.Audio, faded: float | None = None) -> float | None:
    """The song's ending. Where its music stops (the last moment still loud), the song's last
    hit there is its final hit, and the strong beats just before it (FINALE_S) its finale: they
    all count as strong vocal-entrance-like moments, so they get both hands and the powerful
    double hits (an odd number of them, so the alternating doubles end coming down). Returns the
    time the music stops: nothing is mapped in the quiet after it. A song that fades out has no
    final hit: its strong beats fall off (or it has faded out of hearing, `faded`, before its last
    loud moment: those are in the fade)."""
    strong = [m for m in moms if _strong(m)]
    if len(strong) < 8:
        return None
    loud = END_LOUD * float(np.median(a.rms))
    sounding = [m["t"] for m in moms if a.loudness(m["t"], m["t"] + 0.1) >= loud]
    if not sounding:
        return None
    end = sounding[-1]                                      # where the music stops
    if faded is not None and faded < end - FADE_FINAL_S:
        return end                                          # it fades out (its last loud beats too): no final hit
    last = [m for m in strong if end - FINAL_LOOK_S <= m["t"] <= end]
    if not last:
        return None
    top = max(a.strength(m["t"]) for m in last)
    if max(m["pct"] for m in last) < 0.95:
        return end                                          # it fades out: no final hit, but nothing in the silence
    big = [m for m in last if a.strength(m["t"]) >= FINALE_SHARE * top]
    hit = big[-1]                                           # the last strong hit before the music stops
    if end - hit["t"] > FINAL_TAIL_S:
        return end                                          # it ends softly after it: no finale
    finale = [m for m in big if hit["t"] - m["t"] <= FINALE_S]
    if len(finale) % 2 == 0:
        finale = finale[1:]                                 # end coming down
    for m in finale:
        m["sing"] = m["sing_lead"] = 1.0
        m["finale"] = True
    hit["final"] = True
    for m in moms:                                          # a breath before the finale: no vocal entrance there
        if finale[0]["t"] - FINAL_CLEAR_S < m["t"] < finale[0]["t"]:
            m["sing"] = min(m.get("sing", 0.0), SUNG_ENTRY - 0.05)
            m["sing_lead"] = min(m.get("sing_lead", 0.0), SUNG_ENTRY - 0.05)
    # the song ends on its final hit: the weaker sounds left after it (a last ringing second) get no block
    return hit["t"]


# The voice (when it was separated): a note it holds gets an arc (one saber follows the voice
# while the other keeps the beat); a run of re-sung syllables ("to-o-o-o") an arced burst: ONE
# saber cuts a block on each syllable, as quickly as they are sung (a burst), the blocks linked by
# arcs (continuing the arc of a note held just before), while the other saber rests on them.
# Harder levels take shorter holds and runs, and faster syllables (VOICE_RUN_GAP_S).
VOICE_ARC_MIN_S = {"Easy": 0.9, "Normal": 0.7, "Hard": 0.55, "Expert": 0.5, "ExpertPlus": 0.5}
VOICE_BURST_MIN = {"Easy": None, "Normal": 4, "Hard": 3, "Expert": 3, "ExpertPlus": 3}
# an arced burst's blocks at least this far apart (one hand, faster than its usual pace: it is
# carried along the arcs from one syllable to the next)
VOICE_RUN_GAP_S = {"Normal": 0.3, "Hard": 0.2, "Expert": 0.125, "ExpertPlus": 0.11}
VOICE_BURST_PICK = 3.0    # how strongly the rhythm takes an arc run's syllables (before other sounds in the bar)
VOICE_CHAIN_MAX_S = 0.32  # (generated chains are quick: their links never trail out longer than this)
CHAIN_LEVELS = ("Normal", "Hard", "Expert", "ExpertPlus")   # levels with chains (on drum rolls)
RUN_WORD_SURE = 0.2       # an aligned word this sure counts when telling a run from a line of words
INTERJECTIONS = {"o", "oh", "ooh", "oo", "ah", "aah", "na", "la", "yeah", "hey", "whoa", "woah", "uh", "mm", "ha"}
ARC_TAIL_SLACK_S = 0.65   # an arc on a held note lands at most this long after the note ends (not over silence)
VOICE_WORD_LEAD_S = 0.6   # a hook word sung on into a held last syllable: its arc starts on the hook's hit this early
PHRASE_LOUD = 0.25         # a line's sung ending: the voice this loud (share of its loud level) ...
HOOK_ARC_MIN_S = 0.5       # a hook hit the voice sings on from this long gets an arc (the short first "tomorrow": none)
HOOK_ARC_MAX_S = 1.2       # ... at most this long
HOOK_ARC_GAP_S = 0.1       # ... over gaps between syllables this short
HOOK_ARC_SUNG = 0.6        # ... sung (not waited for) this share of it at least: no arc waits over silence for a short word
OH_STEP = 0.8              # (semitones: the voice stepping to the exclamation's note)
OH_REATTACK_BEATS = 1.15   # an exclamation's note sung again later than this many beats after it starts: its arc starts with it
HELD_END_MIN_S = 1.4       # ... a line's last word held out this long (any line) ...
HELD_END_BREAKS_PER_S = 2.5   # ... with at most this many clear syllable breaks a second
HELD_END_QUIET_MIN_S = 1.0     # ... or this long when the band plays no hit for HELD_END_QUIET_S after it
HELD_END_QUIET_S = 1.0
LINE_PAUSE_GRACE_S = 1.0  # a line followed by a pause (an empty time tag) is sung to at most this past the pause
PHRASE_BEFORE_S = 1.2      # a held note ending this soon before a line's sung ending gets no arc of its own
PHRASE_MIN_S = 0.6         # ... for at least this long without a breath
VOICE_SNAP_S = 0.08       # a held note or run starts on the hit this close to it
VOICE_SHOUT_LEAD_S = 0.35 # ... a shouted hook's held note on the hook's hit this much before it
VOICE_HOLD_LEAD_S = 0.2   # ... a held note also on a hit this much before it (its word starts with a
                          # consonant, or a rough voice takes a moment to settle on the pitch)
# at most this many per minute (the longest holds and runs first): the voice is followed where
# it truly stands out, not everywhere
# A lead instrument's held notes and phrases where nobody sings (lead.py: a violin's bow stroke, a sax)
# are followed like the voice's held notes: an arc from the block where it starts to the one where it
# ends, the other hand keeping the beat; at most this many a minute the lead plays (official violin
# maps: 18-35 arcs a minute in all, flow arcs included), the longest first
LEAD_ARCS_PER_MIN = {"Easy": 4.0, "Normal": 6.0, "Hard": 9.0, "Expert": 11.0, "ExpertPlus": 12.0}
LEAD_ARC_MIN_S = {"Easy": 1.0, "Normal": 0.8, "Hard": 0.6, "Expert": 0.55, "ExpertPlus": 0.5}
# (a hand following the lead rests meanwhile: a level built busier because it came out short of
# blocks, the density catch-up, follows this share fewer of them for each step; its blocks come first)
LEAD_PUSH_CUT = 0.35
VOICE_ARCS_PER_MIN = {"Easy": 3.5, "Normal": 4.5, "Hard": 7.5, "Expert": 8.0, "ExpertPlus": 9.5}   # (human maps: the median arcs a minute)
VOICE_BURSTS_PER_MIN = {"Easy": 0.0, "Normal": 1.5, "Hard": 3.0, "Expert": 3.5, "ExpertPlus": 4.0}


def mark_rolls(moms: list[dict], a: A.Audio) -> None:
    """The first hit of each drum roll or quick flutter (elements.find_rolls): the rhythm takes
    it, so a chain can start there."""
    import elements as E
    for t0, t1, n in E.find_rolls(a):
        near = [m for m in moms if abs(m["t"] - t0) <= VOICE_SNAP_S]
        if near:
            m = min(near, key=lambda m: abs(m["t"] - t0))
            m["roll"] = (t0, t1, n)
            m["burst"] = True


def voice_spans(a: A.Audio, diff: str, every: bool = False) -> list[dict]:
    """The voice's held notes this level follows with an arc: {kind: arc, t0, t1, n}. every:
    all it may follow, best first (the level takes as many as it can start on a block)."""
    v = getattr(a, "voice", None)
    if v is None:
        return []
    minutes = max(0.5, a.duration / 60.0)
    # a word shouted on its own ("Go!") and held out comes first, held as long as any held note
    shouts = [t0 for t0, text, _ in (getattr(a, "lyrics", None) or []) if len(re.findall(r"[^\W_]+", text)) == 1]

    def shout(h):
        return any(-LYRIC_SLACK_S / 2 <= h["t"] - t0 <= LYRIC_SLACK_S for t0 in shouts)
    # ... and so does a note held in a line that sings the hook (ranked first; as long as any held
    # note: the hook word held out has its own arc, hook_word_spans, and a shorter note held
    # elsewhere in the line ("you took me up") reads as a stray arc, held in one chorus and not the next)
    lyr = getattr(a, "lyrics", None) or []
    hooks = getattr(a, "hook_words", set())
    hook_lines = [(t0, t1 or t0 + 4.0) for t0, text, t1 in lyr if hooks and _is_hook(text, hooks)]

    def in_hook_line(h):
        return any(t0 - 0.3 <= h["t"] <= t1 + 0.5 for t0, t1 in hook_lines)
    arcs = sorted(({"kind": "arc", "t0": h["t"], "t1": h["end"], "n": 1, "shout": shout(h), "hookline": in_hook_line(h)}
                   for h in v.holds if h["end"] - h["t"] >= VOICE_ARC_MIN_S[diff] or shout(h)),
                  key=lambda x: (not x["shout"], not x["hookline"], x["t0"] - x["t1"]))
    # (a line's sung ending is an arced burst over its syllables: no held-note arc inside it)
    arcs = [x for x in arcs if not any(s0 - 0.1 <= x["t0"] <= s1 for s0, s1 in getattr(a, "phrase_stretches", []))]
    # with timed lyrics, only inside the sung lines: outside them (an intro, an outro) the
    # separated voice is backing sounds or other instruments, and an arc there runs over silence
    if lyr:
        wins_ = [(t0 - 0.5, (lyr[i + 1][0] if i + 1 < len(lyr) else t0 + 6.0)) for i, (t0, text, _) in enumerate(lyr) if text.strip()]
        arcs = [x for x in arcs if any(w0 <= x["t0"] <= w1 for w0, w1 in wins_)]
    # (nor on the word held just before it, "way" in "all of my way, oh-ooh": one arc a line ending)
    arcs = [x for x in arcs if not any(0 <= s0 - x["t1"] <= PHRASE_BEFORE_S for s0, _ in getattr(a, "phrase_stretches", []))]
    if every:
        return arcs
    out = sorted(arcs[:int(round(VOICE_ARCS_PER_MIN[diff] * minutes))], key=lambda x: x["t0"])
    keep = []
    for sp in out:                                          # never two at once
        if not keep or sp["t0"] >= keep[-1]["t1"]:
            keep.append(sp)
    return keep


BAR_SHARE_MAX = 0.4       # two beats of a two-bar window take at most this share of its hits (when the music plays on)
ECHO_PICK = 2.5           # how strongly the rhythm takes an echo word (it gets a lighter double)
HOOK_OVER_STAB = 0.5      # where only one fits (Easy), the hook is taken before a stab of the ending's figure
PRIORITY_PICK = 4.0       # how strongly the rhythm takes the hook, the finale and the ending's figure (first of all)


def is_priority(m: dict) -> bool:
    """The song's most important hits: the hook (every time it is sung), the finale and the
    ending's figure where it comes again. Nothing else may take their place."""
    return m.get("lyric") == "hook" or bool(m.get("finale")) or bool(m.get("stab"))


def _sung_through(a: A.Audio, t0: float, t1: float) -> bool:
    """The voice sings on from t0 to t1 without a breath (the hook word's first syllable held
    into its last: "to-mor-rooow")."""
    v = getattr(a, "voice", None)
    if v is None or t1 <= t0:
        return False
    sung = sum(max(0.0, min(t1, n["end"]) - max(t0, n["t"])) for n in (getattr(v, "rough", None) or v.notes))
    return sung >= 0.6 * (t1 - t0)


def lead_spans(a: A.Audio, diff: str) -> list[dict]:
    """The lead instrument's held notes and phrases (a bow stroke) this level may follow with an arc
    (lead.py), longest first: {kind: arc, t0, t1, n, lead: True}."""
    ld = getattr(a, "lead", None)
    if ld is None:
        return []
    return [{"kind": "arc", "t0": t0, "t1": t1, "n": 1, "lead": True} for t0, t1 in ld.spans(LEAD_ARC_MIN_S[diff])]


def lead_cap(a: A.Audio, diff: str, push: float = 0.0) -> int:
    """How many of the lead's held notes and phrases a level follows (push: steps built busier)."""
    ld = getattr(a, "lead", None)
    keep = max(0.0, 1.0 - LEAD_PUSH_CUT * max(0.0, push))
    return int(round(LEAD_ARCS_PER_MIN[diff] * ld.minutes * keep)) if ld is not None else 0


def mark_voice_holds(moms: list[dict], a: A.Audio, diff: str, push: float = 0.0) -> int:
    """The moments the voice's held notes start on (those this level follows with an arc), and a
    lead instrument's (lead_spans): the rhythm takes them like an arced burst's syllables, so each
    arc has its block to start from. Marks m["hold"]; returns how many."""
    k = 0
    cap = int(round(1.5 * VOICE_ARCS_PER_MIN[diff] * max(0.5, a.duration / 60.0)))
    for sp in voice_spans(a, diff, every=True)[:cap] + lead_spans(a, diff)[:int(1.5 * lead_cap(a, diff, push) + 0.5)]:
        near = [m for m in moms if -VOICE_HOLD_LEAD_S <= m["t"] - sp["t0"] <= VOICE_SNAP_S]
        if near:
            m0 = min(near, key=lambda m: abs(m["t"] - sp["t0"]))
            m0["hold"] = True
            if sp.get("hookline") and not sp.get("shout") and not is_priority(m0):
                m0["phrase"] = True                         # (the hook word held out: its hit is always taken)
            k += 1
            # ... and where it ends, so the arc has a block to land on: the hit nearest the note's
            # end that is a real sound (the next syllable's attack, a drum)
            end = [m for m in moms if -0.12 <= m["t"] - sp["t1"] <= ARC_TAIL_SLACK_S]
            if end:
                min(end, key=lambda m: abs(m["t"] - sp["t1"]) + (0.0 if a.nearest_onset(m["t"]) <= 0.04 else 0.25))["hold"] = True
    return k


def _strong_attacks(v) -> np.ndarray:
    """The voice's clear syllable breaks: its attacks where it dips 45% or more around them."""
    k = max(1, int(0.04 / v.a.hop_s))
    env = np.convolve(v.a.rms, np.ones(k) / k, mode="same")
    return np.array([x for x in v.a.onsets
                     if float(env[v.a.frame(x - 0.1):v.a.frame(x + 0.1) + 1].min())
                     <= 0.55 * float(env[v.a.frame(x - 0.25):v.a.frame(x + 0.25) + 1].max())])


def hook_in_ending(t0: float, t1: float, endings) -> bool:
    """Does a hook word's arc (t0-t1) start inside a line's sung ending, or run on into one? Then
    the ending's one arc follows that singing instead (endings: [(start, end)])."""
    return any(p0 - 0.15 <= t0 <= p1 or (t0 < p0 < t1 - 0.05) for p0, p1 in endings)


def singer_top(a: A.Audio) -> float | None:
    """The singer's highest pitch (vocals.Voice.top_pitch, from the sung lines; kept on `a`): the
    voice stem above it is an instrument the separator left in. None without lyrics."""
    v, lyr = getattr(a, "voice", None), getattr(a, "lyrics", None) or []
    key = (id(v), len(lyr), lyr[0][0] if lyr else None)
    got = getattr(a, "_singer_top", None)
    if got is None or got[0] != key:
        top_of = getattr(v, "top_pitch", None)
        got = (key, top_of([(t0, t1) for t0, _, t1 in lyr]) if top_of is not None and lyr else None)
        a._singer_top = got
    return got[1]


def _voice_env(v) -> np.ndarray:
    """The voice's loudness, smoothed over 40 ms, as a share of its loud level (95th percentile)."""
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    k = max(1, int(0.04 / v.a.hop_s))
    return np.convolve(v.a.rms, np.ones(k) / k, mode="same") / loud


def _instrument_runs(a: A.Audio, t0: float, t1: float) -> list[tuple[float, float]]:
    """The voice stem's notes between t0 and t1 pitched above the singer's range (singer_top) that
    lie mostly outside the sung lines, as (start, end): an instrument's run the separator left in
    the voice stem (a high note sung in a line is singing). None ([]) without the singer's range."""
    v, top = getattr(a, "voice", None), singer_top(a)
    if v is None or top is None:
        return []
    lyr = getattr(a, "lyrics", None) or []

    def outside(n):
        return sum(max(0.0, min(n["end"], l1) - max(n["t"], l0)) for l0, _, l1 in lyr) < 0.5 * (n["end"] - n["t"])
    return [(n["t"], n["end"]) for n in (getattr(v, "notes", None) or [])
            if n["pitch"] > top and n["end"] >= t0 and n["t"] <= t1 and outside(n)]


def _sung_time(a: A.Audio, t0: float, t1: float) -> float:
    """How long the voice sings between t0 and t1: its notes, rasp included (vocals.Voice.rough,
    so a syllable sung softer counts), less an instrument's run in the voice stem (_instrument_runs)."""
    v = getattr(a, "voice", None)
    if v is None or t1 <= t0:
        return 0.0
    runs = _instrument_runs(a, t0, t1)
    out = 0.0
    for n in (getattr(v, "rough", None) or getattr(v, "notes", None) or []):
        s, e = max(t0, n["t"]), min(t1, n["end"])
        if e > s:
            out += (e - s) - sum(max(0.0, min(e, r1) - max(s, r0)) for r0, r1 in runs)
    return max(0.0, out)


def word_attack(a: A.Audio, t: float, env: np.ndarray | None = None) -> float | None:
    """Where the voice next starts singing at or after t (within HOOK_ARC_MAX_S): its first frame
    PHRASE_LOUD loud, leaving out an instrument's run in the voice stem (_instrument_runs: notes
    pitched above the singer's range, mostly outside the sung lines): a lead instrument's run right
    before the first word is no word (a high note sung in a line still is). None where it does
    not."""
    v = getattr(a, "voice", None)
    if v is None:
        return None
    env = _voice_env(v) if env is None else env
    high = _instrument_runs(a, t, t + HOOK_ARC_MAX_S)
    f, f1 = v.a.frame(t), min(v.a.frame(t + HOOK_ARC_MAX_S), len(env) - 1)
    while f < f1:
        tf = f * v.a.hop_s
        if env[f] >= PHRASE_LOUD and not any(h0 - 0.02 <= tf < h1 for h0, h1 in high):
            return tf
        f += 1
    return None


def hook_word_spans(a: A.Audio, hits: list[float]) -> list[dict]:
    """Every hook hit the voice sings on from ("Go!" shouted out, "to-mor-rooow" held): an arc
    from the hit to where the singing stops or the next clear syllable starts (HOOK_ARC_MAX_S at
    most). The same on each repeat of the hook. The word starts (word_attack, its "attack") at
    most VOICE_WORD_LEAD_S after the hit: a hit with the voice silent longer after it (the word
    sung later) has no arc over that silence. And the arc is sung, not waited for: the word from
    its attack and the syllables before it sung softer ("to-mor-" before "rooow"; _sung_time) make
    HOOK_ARC_MIN_S of it at least, and HOOK_ARC_SUNG of it. A hit that waits over silence for a
    word sung briefly (a backing vocal's first syllable) has no arc."""
    v = getattr(a, "voice", None)
    if v is None:
        return []
    env = _voice_env(v)
    strong = _strong_attacks(v)
    out = []
    for t in sorted(hits):
        att = word_attack(a, t, env)
        if att is None or att - t > VOICE_WORD_LEAD_S:
            continue
        f, f1 = v.a.frame(att), min(v.a.frame(t + HOOK_ARC_MAX_S), len(env) - 1)
        # (sung on through a short gap between syllables: a title of two words sung as one, "go
        # hooome", is one phrase from the hook's hit)
        gap_f = max(2, int(HOOK_ARC_GAP_S / v.a.hop_s))
        while f < f1 and any(env[min(f + j, f1)] >= PHRASE_LOUD for j in range(gap_f + 1)):
            f += 1
        end = f * v.a.hop_s
        nxt = [x for x in strong if max(t + 0.6, att + 0.1) <= x < end]     # (a syllable after the word's own attack)
        end = min(nxt) if nxt else end
        sung = (end - att) + _sung_time(a, t, att)         # (the word from its attack; softer syllables before it)
        if sung >= HOOK_ARC_MIN_S and sung >= HOOK_ARC_SUNG * (end - t):
            out.append({"kind": "arc", "t0": t, "t1": end, "n": 1, "tail": True, "hookword": True, "attack": att})
    return out


def line_end_phrases(a: A.Audio) -> list[list[dict]]:
    """Where each lyric line's singing ends: its final stretch of continuous singing, as a run of
    its syllables (the voice's attacks in it). A line ending in an exclamation ("my way, oh-ooh"):
    PHRASE_MIN_S of it; any other line: its last word held out ("hold on tiiight"), HELD_END_MIN_S
    of it with few clear syllable breaks (a rapped ending, "on and on and on", has many)."""
    v = getattr(a, "voice", None)
    lyr = getattr(a, "lyrics", None) or []
    if v is None or not lyr:
        return []
    va = np.asarray(getattr(v.a, "onsets", []), dtype=float)
    mix = np.asarray(getattr(a, "onsets", []), dtype=float)
    loud = float(np.percentile(v.a.rms, 95)) or 1.0
    k = max(1, int(0.04 / v.a.hop_s))
    env = np.convolve(v.a.rms, np.ones(k) / k, mode="same")
    sung = env >= PHRASE_LOUD * loud
    out = []
    for i, (t0, text, t1) in enumerate(lyr):
        toks = re.findall(r"[^\W_]+", text.lower())
        if not toks:
            continue
        exclaim = toks[-1] in INTERJECTIONS
        hooks_ = getattr(a, "hook_words", set())
        if not exclaim and (len(toks) == 1 or (hooks_ and _is_hook(toks[-1], hooks_))):
            continue                                        # (a shout, a hook word: hook_word_spans, every time)
        nxt = lyr[i + 1][0] if i + 1 < len(lyr) else (t1 or t0 + 4.0) + 1.0
        if t1 and t1 + LINE_PAUSE_GRACE_S < nxt:
            # (a pause in the lyrics after the line, an empty time tag: the singing stops there;
            # the voice heard in the instrumental part after it is no ending of this line)
            nxt = t1 + LINE_PAUSE_GRACE_S
        w0, w1 = t0 + 0.4 * (nxt - t0), nxt - 0.05            # (never into the next line)
        f0, f1 = v.a.frame(w0), v.a.frame(w1)
        best, f = None, f0
        while f < f1:
            if not sung[f]:
                f += 1
                continue
            g = f
            while g < f1 and (sung[g] or sung[min(g + 1, f1)] or sung[min(g + 2, f1)]):
                g += 1
            # (a last word held into a stretch where the band plays no hits, the voice carrying
            # the song into the next part, is the moment's only thing to follow: a shorter hold will do)
            quiet = not any(g * v.a.hop_s - 0.05 < x < g * v.a.hop_s + HELD_END_QUIET_S for x in mix)
            if (g - f) * v.a.hop_s >= (PHRASE_MIN_S if exclaim else HELD_END_QUIET_MIN_S if quiet else HELD_END_MIN_S):
                best = (f * v.a.hop_s, g * v.a.hop_s)        # (the last long one: the line's sung ending)
            f = g + 1
        if best is None:
            continue
        s0, s1 = best
        if best[1] < t0 + 0.4 * (nxt - t0) + 0.3 and not exclaim:
            continue
        att = [x for x in va if s0 - 0.1 <= x <= s1 - 0.05]
        if len(att) < 2:
            continue
        if not exclaim:
            # a held word, not a rapped ending: few clear syllable breaks (the voice dips between syllables)
            breaks = [x for x in att if s0 + 0.05 < x and
                      float(env[v.a.frame(x - 0.1):v.a.frame(x + 0.1) + 1].min()) <= (1 - 0.45) * float(env[v.a.frame(x - 0.25):v.a.frame(x + 0.25) + 1].max())]
            if len(breaks) > HELD_END_BREAKS_PER_S * (s1 - s0):
                continue
        r = [{"t": float(x), "end": float(y)} for x, y in zip(att, att[1:] + [s1])]
        r[0]["exclaim"] = exclaim
        out.append(r)
    return out


def _beat_s(a: A.Audio) -> float:
    """The song's beat (s), estimated once from its sound."""
    if getattr(a, "_beat_cache", None) is None:
        try:
            a._beat_cache = 60.0 / float(A.estimate_tempo(a))
        except Exception:
            a._beat_cache = 0.5
    return a._beat_cache


def line_end_arcs(a: A.Audio, earliest: bool = False) -> list:
    """The arc each sung line ending gets: (start, end). A line ending in an exclamation ("my way,
    oh-ooh"): from the exclamation's first syllable (the word before it is a plain hit) to where
    the singing stops; a held last word ("hold on tiiight"): from the word."""
    out = []
    v = getattr(a, "voice", None)
    raw = getattr(v, "held_raw", None) or [] if v is not None else []
    for r in line_end_phrases(a):
        ex = r[0].get("exclaim") and len(r) > 1
        t0 = r[0]["t"]
        if ex:
            # the exclamation starts at the first new syllable attack after the word it follows,
            # or where the voice steps to another note, whichever comes first
            w = r[0]["t"]
            att = [n["t"] for n in r[1:] if n["t"] >= w + 0.3]
            seg = next((h for h in raw if h["t"] - 0.05 <= w < h["end"]), None)
            step = []
            if seg is not None:
                for h in raw:
                    if h["t"] >= w + 0.2 and h["t"] < r[-1]["end"] and h["end"] - h["t"] >= 0.1:
                        p_ = h["pitch"] - 12 * round((h["pitch"] - seg["pitch"]) / 12)
                        if abs(p_ - seg["pitch"]) >= OH_STEP:
                            step.append(h["t"])
                            break
            # (the attack, unless the step comes clearly sooner: no attack was heard for the "oh")
            t0 = step[0] if step and (not att or step[0] < att[0] - 0.3) else (att[0] if att else r[1]["t"])
            # The note sung again a beat after the first ("way, oh-OOH"): the arc goes from there,
            # the first is a plain hit. A note held on with no new attack within about a beat (a
            # slow "oh-ooooh" after a breath) is the exclamation itself: the arc starts with it.
            if t0 - w > OH_REATTACK_BEATS * _beat_s(a):
                t0 = w
        if r[-1]["end"] - t0 >= (PHRASE_MIN_S if ex else 0.4):     # (a shorter exclamation's arc is a stray flick)
            # (earliest: the soonest its first hit may be: after the word before an exclamation)
            out.append((t0, r[-1]["end"], r[0]["t"] + 0.12 if ex else r[0]["t"] - 0.15) if earliest else (t0, r[-1]["end"]))
    return out


def mark_voice_runs(moms: list[dict], a: A.Audio, diff: str, hand_gap: float, bar: int = 0) -> int:
    """A run of re-sung syllables ("to-o-o-o", "na-na-na"): the moments its syllables are sung on
    (as many as one hand can play: hand_gap apart) are an arc run's blocks, which the rhythm takes
    first. Marks them m["burst"] and m["run"] (the run's number). Returns how many runs."""
    v = getattr(a, "voice", None)
    need = VOICE_BURST_MIN[diff]
    if v is None or not need:
        return 0
    # first the runs sung right after a held note (the "to-o-o-o" of a chorus: every chorus gets
    # it), then those inside the sung lines, then the longest
    lines = [(t0 - 1.0, t1 + 0.5) for t0, _, t1 in (getattr(a, "lyrics", None) or [])]

    def rank(r):
        after_hold = any(0 <= r[0]["t"] - h["end"] <= 1.5 for h in v.holds)
        sung = not lines or any(l0 <= r[0]["t"] <= l1 for l0, l1 in lines)
        return (-after_hold, -sung, -len(r), r[0]["t"])
    ranked = sorted((r for r in v.runs if len(r) >= need), key=rank)
    # a chorus line whose words are placed from the aligned lyrics (pairs of doubles) keeps its
    # other quick syllables light ("run run"): no arced burst there
    paired = [m["t"] for m in moms if m.get("pair")]
    if paired:
        ranked = [r for r in ranked if not any(0 < r[0]["t"] - x < PAIRED_LINE_S for x in paired)]
    # a run is one syllable sung again ("o-o-o", "oh-ooh"), not a line rapped or sung on one note
    # ("one step up, two steps back..."): where the aligner hears two different words in it,
    # it is a line of words, no arced burst
    ws = [w for w in (getattr(a, "words", None) or []) if w["score"] >= RUN_WORD_SURE]
    if ws:
        def wordy(r):
            said = {re.sub(r"[^\w]", "", w["word"].lower()) for w in ws if r[0]["t"] - 0.06 <= w["t"] <= r[-1]["t"] + 0.06}
            said -= INTERJECTIONS | {""}
            # two different words, or one word of several syllables ("in-hi-bi-ted"): words sung
            # on one note, not one syllable sung again
            return len(said) >= 2 or any(_syllables(w) >= 2 for w in said)
        ranked = [r for r in ranked if not wordy(r)]
    # where the aligner placed no word, the lyric line says it: a line with no exclamation ("oh",
    # "ooh") and no word sung twice in a row has no syllable to repeat
    lyr = getattr(a, "lyrics", None) or []
    if lyr:
        def plain_line(r):
            t = r[0]["t"]
            if any(r[0]["t"] - 0.06 <= w["t"] <= r[-1]["t"] + 0.06 for w in ws):
                return False                                # (the aligner decided this one)
            i = max((k for k, (t0, _, _) in enumerate(lyr) if t0 - 0.3 <= t), default=None)
            if i is None:
                return False
            t0, text, t1 = lyr[i]
            end = t1 if t1 and t1 > t0 else (lyr[i + 1][0] if i + 1 < len(lyr) else t0 + 4.0)
            if t > end + 0.5:
                return False                                # (after the line: an ad-lib, an outro chant)
            toks = re.findall(r"[^\W_]+", text.lower())
            if not toks:
                return False
            # where the line can hold a syllable out: an exclamation, a word sung twice, or its
            # last word sung on ("baraye to-o-o-o"), each as far into the line as its syllables
            syl = [_syllables(w) for w in toks]
            dur = min(max(end - t0, 0.5), 6.0)
            # (a last word sung on only right after the voice held it: "to-o-o-o")
            held_before = v is not None and any(0 <= t - h["end"] <= 0.4 for h in v.holds)
            spots = [t0 + dur * sum(syl[:k]) / sum(syl) for k, w in enumerate(toks)
                     if w in INTERJECTIONS or (k and w == toks[k - 1]) or (k == len(toks) - 1 and held_before)]
            return not any(x - 1.0 <= t <= x + 1.5 for x in spots)
        ranked = [r for r in ranked if not plain_line(r)]
    # a "run" that starts inside a held note is that note's wobble (a long "oh" the voice shakes
    # on), not a syllable sung again: the held note gets its arc instead
    holds_ = v.holds
    va_ = getattr(getattr(v, "a", None), "onsets", None)
    ranked = [r for r in ranked if not any(h["t"] + 0.08 <= r[0]["t"] <= h["end"] - 0.05 for h in holds_)]
    cap = int(round(VOICE_BURSTS_PER_MIN[diff] * max(0.5, a.duration / 60.0)))
    # a line ending in an exclamation ("...my way, oh-ooh") is sung straight through at its end:
    # that stretch is one hand's arced burst over its syllables, every time (it takes the place
    # of the runs and held notes inside it)
    ends = line_end_phrases(a)
    a.phrase_stretches = [(r[0]["t"], r[-1]["end"]) for r in ends]
    a.phrase_tails = []
    ranked = [r for r in ranked if not any(r[0]["t"] <= s1 and r[-1]["t"] >= s0 - 0.1 for s0, s1 in a.phrase_stretches)]   # (nor one running into it)
    runs = ranked[:cap]
    # each sung line ending: ONE arc, from where it starts (the exclamation's first syllable) to
    # where the singing stops, its two hits always taken
    for t0_, t1_, lo_ in line_end_arcs(a, earliest=True):
        if any(is_priority(m) and abs(m["t"] - t0_) <= 0.15 for m in moms):
            continue
        st = [m for m in moms if abs(m["t"] - t0_) <= 0.06]
        if st:
            m0 = min(st, key=lambda m: abs(m["t"] - t0_))
        else:
            # no hit right there: a block exactly where the exclamation starts (the voice's attack)
            ref = min(moms, key=lambda m: abs(m["t"] - t0_))
            nb = sorted(moms, key=lambda m: abs(m["t"] - t0_))[:2]
            ibi = abs(nb[1]["t"] - nb[0]["t"]) / max(1e-6, abs(nb[1]["pos"] - nb[0]["pos"])) if len(nb) > 1 and nb[1]["pos"] != nb[0]["pos"] else 0.5
            m0 = {**{k_: v_ for k_, v_ in ref.items() if k_ not in ("lyric", "stab", "finale", "final", "run", "burst", "pair", "hold", "echo", "soft_double")},
                  "t": t0_, "pos": ref["pos"] + (t0_ - ref["t"]) / ibi,
                  "sub": 0.25, "metric": QUARTER_WEIGHT, "in_groove": False, "sing": 0.0, "sing_lead": 0.0}   # (a plain single: the arc's start)
            moms.append(m0)
            moms.sort(key=lambda m: m["t"])
        m0["phrase"] = True
        near_end = [m for m in moms if t1_ - 0.2 <= m["t"] <= t1_ + 0.4 and m["t"] - m0["t"] >= 0.4 and not is_priority(m)]
        # (a plain hit near the end first; the next line's first word only when it is the end itself)
        # (an end right before the next line's first word, the hook or the ending's figure would
        # be dropped for it: then the arc lands on that hit itself)
        crowded = lambda m: any((x.get("lyric") or is_priority(x)) and 0.02 < x["t"] - m["t"] < 0.3 for x in moms)
        entry = [m for m in moms if (m.get("lyric") or is_priority(m)) and t1_ - 0.1 <= m["t"] <= t1_ + 0.4 and m["t"] - m0["t"] >= 0.4]
        end_m = [m for m in near_end if not m.get("lyric") and m["t"] <= t1_ + 0.15 and not crowded(m)] or \
                [m for m in near_end if abs(m["t"] - t1_) <= 0.15 and not crowded(m)] or entry or near_end
        if not end_m:
            # no hit where the singing stops (the band holds off): a block on the voice's own last
            # attack there, so the arc lands on a block and not in the air
            va_ = getattr(a, "voice_attacks", None)
            land = [float(x) for x in (va_ if va_ is not None else []) if t1_ - 0.25 <= x <= t1_ + 0.1 and x - m0["t"] >= 0.4]
            if land:
                tl = max(land)
                ref = min(moms, key=lambda m: abs(m["t"] - tl))
                nb = sorted(moms, key=lambda m: abs(m["t"] - tl))[:2]
                ibi = abs(nb[1]["t"] - nb[0]["t"]) / max(1e-6, abs(nb[1]["pos"] - nb[0]["pos"])) if len(nb) > 1 and nb[1]["pos"] != nb[0]["pos"] else 0.5
                em0 = {**{k_: v_ for k_, v_ in ref.items() if k_ not in ("lyric", "stab", "finale", "final", "run", "burst", "pair", "hold", "echo", "soft_double", "phrase")},
                       "t": tl, "pos": ref["pos"] + (tl - ref["t"]) / ibi,
                       "sub": 0.25, "metric": QUARTER_WEIGHT, "in_groove": False, "sing": 0.0, "sing_lead": 0.0}
                moms.append(em0)
                moms.sort(key=lambda m: m["t"])
                end_m = [em0]
        if end_m:
            em = min(end_m, key=lambda m: abs(m["t"] - t1_))
            em["phrase"] = em["hold"] = True
            a.phrase_tails.append((m0["t"], em["t"]))
    # a part that comes back gets the same pattern: a run in a repeat of a part that has an arced
    # burst gets one too (the chorus's "o-o-o" in every chorus)
    wins: dict[int, list] = {}
    for m in moms:
        wins.setdefault(int((m["pos"] - bar) // 8), []).append(m)
    twin = repeat_twins(wins, a, bar)
    pos_at = lambda t: min(moms, key=lambda m: abs(m["t"] - t))["pos"]
    win_of = lambda r: int((pos_at(r[0]["t"]) - bar) // 8)

    def family(k):
        out, todo = set(), [k]
        while todo:
            x = todo.pop()
            if x in out:
                continue
            out.add(x)
            todo += [twin[x]] if x in twin else []
            todo += [y for y, z in twin.items() if z == x]
        return out
    fam = set()
    for r in runs:
        fam |= family(win_of(r))
    runs += [r for r in ranked[cap:] if win_of(r) in fam][:cap // 2]
    gap = VOICE_RUN_GAP_S[diff]
    marked: list[list[dict]] = []
    prio = [m["t"] for m in moms if is_priority(m)]
    clear_of_prio = lambda m: all(abs(m["t"] - x) > 0.25 for x in prio)
    for k, r in enumerate(runs):
        last, got = -9.0, []
        for n in r:
            near = [m for m in moms if abs(m["t"] - n["t"]) <= VOICE_SNAP_S and not m.get("run") and clear_of_prio(m)
                    and (va_ is None or not len(va_) or float(np.min(np.abs(va_ - m["t"]))) <= SYNC_S)]
            if not near:
                continue                                    # (a burst's block goes on the syllable's attack)
            m = min(near, key=lambda m: abs(m["t"] - n["t"]))
            if m["t"] - last >= gap:
                got.append(m)
                last = m["t"]
        if len(got) >= 2:
            for m in got:
                m["burst"] = True
                m["run"] = k + 1
            if any(0 <= r[0]["t"] - h["end"] <= 1.5 for h in v.holds):
                marked.append(got)                          # a held note, then the run: the part's signature
    # a repeat of a part with an arced burst gets it at the same places in the bar, also where
    # the voice cannot be read there (backing vocals over it, a doubled voice)
    by_pos = {round(m["pos"] * 12): m for m in moms}
    next_id = len(runs) + 1
    copies = 0
    for got in marked:
        k0 = int((got[0]["pos"] - bar) // 8)
        offs = [m["pos"] - (bar + 8 * k0) for m in got]
        for k in family(k0) - {k0}:
            copy = [by_pos.get(round((bar + 8 * k + o) * 12)) for o in offs]
            copy = [m for m in copy if m is not None and not m.get("run") and clear_of_prio(m)]
            taken = [m["t"] for v in (wins.get(k - 1, []), wins.get(k, []), wins.get(k + 1, [])) for m in v if m.get("run")]
            # ... only where this time the voice really sings syllables there: each on an attack of
            # the voice, none inside a note it holds (a part that sounds alike can be sung otherwise)
            va = getattr(getattr(v, "a", None), "onsets", None)
            sung_alike = va is not None and len(va) and all(float(np.min(np.abs(va - m["t"]))) <= SYNC_S for m in copy) \
                    and not any(h["t"] + 0.08 <= m["t"] <= h["end"] - 0.05 for m in copy for h in holds_)
            if copies < cap // 2 and len(copy) >= 2 and sung_alike and not any(copy[0]["t"] - 0.3 <= x <= copy[-1]["t"] + 0.3 for x in taken):
                copies += 1
                for m in copy:
                    m["burst"] = True
                    m["run"] = next_id
                next_id += 1
    # a burst on a lyric line the song sings again and again (a chorus line) but on fewer than
    # half of its repeats is a one-off: it reads as a stray, the repeats get the same pattern
    lyr = getattr(a, "lyrics", None) or []
    if lyr:
        key = lambda text: " ".join(re.findall(r"[^\W_]+", text.lower()))
        spans_ = [(t0, lyr[i + 1][0] if i + 1 < len(lyr) else t0 + 4.0, key(text)) for i, (t0, text, _) in enumerate(lyr)]
        rid_times: dict = {}
        for m in moms:
            if m.get("run"):
                rid_times.setdefault(m["run"], []).append(m["t"])
        line_of = lambda t: next((s_ for s_ in spans_ if s_[0] - 0.3 <= t < s_[1]), None)
        for rid, ts in rid_times.items():
            ln = line_of(min(ts))
            if ln is None or not ln[2]:
                continue
            reps = [s_ for s_ in spans_ if s_[2] == ln[2]]
            if len(reps) < 3:
                continue
            with_burst = sum(1 for s_ in reps if any(s_[0] - 0.3 <= min(t2) < s_[1] for t2 in rid_times.values()))
            if with_burst < len(reps) / 2:
                for m in moms:
                    if m.get("run") == rid:
                        m.pop("run", None)
                        m.pop("burst", None)
    return len(runs)


COUNT_PICK = 1.5         # how strongly the rhythm takes the counts the song's figures put a pose on
DANCE_COUNT_PICK = 3.5   # ... in a danced bar (dance_bars): before anything but the song's most important hits
COUNTS_TAKEN = 0.9       # the share of a danced bar's counts the rhythm takes (a count with no sound under it has none)
REPEAT_RHYTHM = 3.0      # how strongly a window that sounds like an earlier one takes that one's hit places
RHYTHM_REFILL = 3        # a rhythm that came out short of its hits is picked again, up to this many times ...
RHYTHM_FULL = 0.97       # ... while under this share of the hits asked ...
RHYTHM_SCALE_MAX = 1.6   # ... asking at most this much more (the windows with room take what the others could not)


def repeat_twins(wins: dict, a: A.Audio, bar: int = 0) -> dict[int, int]:
    """For each two-bar window, the earlier window it sounds most like, when the song plays the
    same part again: a band-energy fingerprint over the window (on the beat grid, in eight
    steps). A run of windows follows the run it repeats (chorus bar 3 takes chorus bar 3)."""
    allp = np.array([m["pos"] for v in wins.values() for m in v])
    allt = np.array([m["t"] for v in wins.values() for m in v])
    fps = {}
    for k, v in wins.items():
        near = np.abs(allp - (bar + 8 * k + 4)) <= 8              # the beat grid around this window
        if len(set(allp[near])) < 2:
            continue
        slope, icpt = np.polyfit(allp[near], allt[near], 1)
        t0 = icpt + slope * (bar + 8 * k)
        i0, i1 = a.frame(t0), a.frame(t0 + 8 * slope)
        if i1 - i0 < 16:
            continue
        f = np.concatenate([q.mean(axis=0) for q in np.array_split(a.bands[i0:i1], 8)])
        f = f - f.mean()
        fps[k] = f / (np.linalg.norm(f) + 1e-9)
    ks = sorted(fps)
    best_prev = [max(float(fps[k] @ fps[j]) for j in ks if j < k) for k in ks if any(j < k for j in ks)]
    if not best_prev:
        return {}
    alike = max(0.88, min(0.97, float(np.percentile(best_prev, 60))))
    twin: dict[int, int] = {}
    for k in ks:
        nxt = twin.get(k - 1, -9) + 1
        if nxt in fps and nxt < k and float(fps[k] @ fps[nxt]) >= alike:
            twin[k] = nxt
            continue
        sims = [(float(fps[k] @ fps[j]), j) for j in ks if j < k - 1]
        if sims and max(sims)[0] >= alike:
            twin[k] = max(sims)[1]
    return twin


def rhythm_marks(moms: list[dict]):
    """What the rhythm keeps room around: the song's most important hits (is_priority), the pairs'
    spans (an arced burst of doubles needs both hands free from its first word to its second), the
    singer's strong entrances on a beat (or a strong offbeat of the groove: both hands free for the
    double hit there) and the finale's first hit (None without one)."""
    priority = [m["t"] for m in moms if is_priority(m)]
    pair_ends: dict = {}
    for m in moms:
        if m.get("pair"):
            pair_ends.setdefault(m["pair"][0], []).append(m["t"])
    pair_spans = [(min(v), max(v)) for v in pair_ends.values() if len(v) == 2]
    anchors = [m["t"] for m in moms if (m["sub"] == 1.0 or m.get("in_groove")) and m.get("sing_lead", 0.0) >= SUNG_ENTRY
               and m.get("sing", 0.0) >= SUNG_ENTRY]
    final_t = next((m["t"] for m in moms if m.get("finale")), None)
    return priority, pair_spans, anchors, final_t


PEAK_S = 4.0     # the stretch whose swings check.py's "busiest 4 s" counts


def ease_peaks(notes: list, cap, keep, spans, weight=None) -> list:
    """Two-hand hits one after another (an ending's figure, the doubles that set the hands up for a
    run of powerful ones, a bar played again) can make PEAK_S busier than the busiest human maps of
    the difficulty (cap: swings a second, their 90th percentile; check.py's "busiest 4 s"). Where
    they do, one hand leaves out two of its blocks in a row, each half of a two-hand hit, so its cuts
    still alternate and the other hand plays on: the lightest such pair first (weight: time ->
    sortable, lighter first; of pairs as light, the hand that gave up fewer, so both hands rest in
    turn), never on the song's most important hits (keep: times) or inside a followed span (an arc,
    a burst). Removes them from notes; returns the blocks taken out."""
    gone: list = []
    if not cap:
        return gone
    given = {0: 0, 1: 0}
    for _ in range(len(notes)):
        ns = sorted(notes, key=lambda n: (n.t, n.c))
        ts = [s[0].t for s in swings(ns)]
        best, a, win = 0, 0, None
        for b in range(len(ts)):
            while ts[b] - ts[a] > PEAK_S:
                a += 1
            if b - a + 1 > best:
                best, win = b - a + 1, (ts[a], ts[b])
        if win is None or best <= cap * PEAK_S + 1e-6:
            break
        at: dict = {}
        for n in ns:
            at.setdefault(round(n.t, 3), []).append(n)

        def half(n):
            grp = at[round(n.t, 3)]
            return (n.d != 8 and len(grp) == 2 and grp[0].c != grp[1].c
                    and not any(x is not n and x.c == n.c and abs(x.t - n.t) <= SWING_MERGE_S for x in ns)
                    and not any(abs(n.t - k) < 0.02 for k in keep)
                    and not any(f["t0"] - 0.02 <= n.t <= f["t1"] + 0.02 for f in spans))
        cands = []
        for c in (0, 1):
            hand = [n for n in ns if n.c == c]
            for p, q in zip(hand, hand[1:]):
                if win[0] - 1e-6 <= p.t and q.t <= win[1] + 1e-6 and half(p) and half(q):
                    w = (weight(p.t), weight(q.t)) if weight else (0, 0)
                    cands.append((max(w), min(w), given[c], p.t, c, p, q))
        if not cands:
            break
        *_, c, p, q = min(cands, key=lambda x: x[:5])
        given[c] += 1
        for n in (p, q):
            notes.remove(n)
            gone.append(n)
    return gone


def fill_holes(chosen: list[dict], moms: list[dict], min_gap: float, bar: int, bars, marks,
               prio_clear: float = 0.0) -> list[dict]:
    """A stretch of DANCE_HOLE_S left with no hit while the music plays on (room kept around a
    singer's entrance or a hook, a window's few hits all in one part of it, on the easier levels
    the bars' other sounds waiting for the dance): the strongest sound near the gap's middle is
    played, clear of what made the gap (marks: rhythm_marks; at least prio_clear from the song's
    most important hits). bars: the bars (of 4 beats) whose stretches are filled, None for every
    bar; a stretch with no strong sound in it (a quiet part) stays as it is. Returns the moments
    in time order."""
    chosen = sorted(chosen, key=lambda m: m["t"])
    if bars is not None and not bars:
        return chosen
    priority, pair_spans, anchors, final_t = marks
    clear = max(ANCHOR_CLEAR_S, 1.5 * min_gap)
    p_clear = max(clear, prio_clear)
    for _ in range(3):
        ids = {id(m) for m in chosen}
        add = []
        for g0, g1 in zip(chosen, chosen[1:]):
            if g1["t"] - g0["t"] < DANCE_HOLE_S or (bars is not None and not any(int((g["pos"] - bar) // 4) in bars
                                                                                    for g in (g0, g1))):
                continue
            mid = (g0["t"] + g1["t"]) / 2.0
            cand = [m for m in moms if id(m) not in ids and g0["t"] + min_gap <= m["t"] <= g1["t"] - min_gap
                    and m["pct"] >= 0.8 and not any(t0 < m["t"] < t1 for t0, t1 in pair_spans)
                    and not (anchors and m["t"] not in anchors and min(abs(m["t"] - x) for x in anchors) < clear)
                    and not (priority and min(abs(m["t"] - x) for x in priority) < p_clear)
                    and not (final_t is not None and final_t - FINAL_CLEAR_S < m["t"] < final_t)]
            if cand:
                add.append(min(cand, key=lambda m: abs(m["t"] - mid) - 0.3 * (m["metric"] + m["pct"])))
        if not add:
            break
        chosen = sorted(chosen + add, key=lambda m: m["t"])
    return chosen


def pick_rhythm(moms: list[dict], a: A.Audio, diff: str, sps: float, min_gap: float, whole_share: float,
                bar: int = 0, twins: dict | None = None, counts: dict | None = None,
                count_pick: float = 0.0, dance_bars: set | None = None, dance_fill: float = 0.0) -> list[dict]:
    """Choose the hit moments, 8 beats (two bars) at a time.

    Within a window the strongest places in the bar are taken first, then the strongest
    sounds; at least `whole_share` of the hits sit on whole beats (human maps: Easy ~93%,
    Normal ~84%, Hard ~64%, Expert ~53%). Windows get hits in proportion to how loud they are.
    In a danced bar (dance_bars: bars whose `counts` are a figure's poses) the counts come first
    (after the song's most important hits), and a hit between them only where the singing needs
    one or, up to `dance_fill` of the window's counts, on the strongest sounds between them; a
    beat the dance leaves without a pose, or whose count has no sound under it, is taken as in
    any bar."""
    if not moms:
        return []
    dur = moms[-1]["t"] - moms[0]["t"]
    total = max(4, int(round(sps * dur)))
    wins: dict[int, list] = {}
    for m in moms:
        wins.setdefault(int((m["pos"] - bar) // 8), []).append(m)
    energy = {k: a.loudness(v[0]["t"], v[-1]["t"] + 0.3) for k, v in wins.items()}
    med = float(np.median(list(energy.values()))) or 1.0
    # louder sections get more hits; a section with only a few sounds cannot take many
    weights = {k: max(energy[k] / med, 0.25) ** DYNAMICS[diff] * min(1.0, len(v) / 6.0) for k, v in wins.items()}
    ws = sum(weights.values())
    w_on = ONSET_WEIGHT[diff]
    # a window that sounds like an earlier one (the chorus again) prefers the places in the bar
    # that one was hit on, so the part comes back with its rhythm (bar by bar: choreo.song_twins)
    twin = repeat_twins(wins, a, bar) if twins is None else {}
    taken_bar: dict[int, set] = {}

    def was_for(k):
        if twins is None:
            return taken_offs.get(twin.get(k), set())
        out = set()
        for h in (0, 1):
            src = twins.get(2 * k + h)
            if src is not None:
                out |= {4 * h + o for o in taken_bar.get(src[0], set())}
        return out
    marks = rhythm_marks(moms)
    priority, pair_spans, anchors, final_t = marks

    def gap_to(m, g):
        """Two hits at least this far apart; an arced burst's syllables come faster (one hand,
        carried along its arcs)."""
        if m.get("run") and m.get("run") == g.get("run"):
            return VOICE_RUN_GAP_S.get(diff, min_gap) - 0.02
        return min_gap
    taken_offs: dict[int, set] = {}

    def off_in(k, m):
        return grid_off(m["pos"] - bar - 8 * k)

    def danced(m):
        return dance_bars is not None and int((m["pos"] - bar) // 4) in dance_bars

    def on_count(k, m):
        return off_in(k, m) in (counts or {}).get(k, ())

    def rest_beat(k, m):
        """A whole beat of a danced bar the dance puts no pose on (a slow figure's other beats, a
        rest in it): played at the level's pace, like any beat."""
        o = off_in(k, m)
        return o == round(o) and all(abs(o - c) >= 0.5 for c in (counts or {}).get(k, ()))

    def silent_count(k, m):
        """A sound after a count of the dance that has none under it (the music rests on that
        beat): the pose has nowhere to go, and this sound takes its place at the level's pace."""
        o = off_in(k, m)
        prev = [c for c in (counts or {}).get(k, ()) if c <= o]
        return bool(prev) and o - max(prev) < 1.0 and max(prev) not in sounded.get(k, set())
    sounded = {k: {off_in(k, m) for m in v if on_count(k, m)} for k, v in wins.items()}

    def sung_need(m):
        """A hit the singing needs, wherever it is (a hook, a pair's word, a sung line's ending,
        an arced burst's syllable, a held note's start)."""
        return is_priority(m) or bool(m.get("pair")) or bool(m.get("phrase")) or bool(m.get("burst")) or bool(m.get("hold"))
    chosen: list[dict] = []
    carry = 0.0
    for k in sorted(wins):
        exact = total * weights[k] / ws + carry
        quota = int(round(exact))
        carry = exact - quota
        if quota <= 0:
            continue
        if quota <= 3:
            # a sparse level (Easy): the hook and echo words it must take do not use up the few
            # hits the rest of the window needs (no long empty stretch around them)
            quota += sum(1 for m in wins[k] if is_priority(m) or m.get("echo")) // 2
        max_off = int((1.0 - whole_share) * quota + 0.5)
        got, off = [], 0
        # each two beats of the window get their share: the best moments must not all pile into
        # one part of it while the music plays on in the rest (a stretch with no blocks)
        per_bar = [0, 0, 0, 0]
        bar_cap = max(1, math.ceil(BAR_SHARE_MAX * quota))
        loud_bars = [any(x["pct"] >= 0.8 and int((x["pos"] - bar - 8 * k) // 2) == h for x in wins[k]) for h in range(4)]
        was = was_for(k)
        if was:
            # a part played again takes the hit places it had: as many hits, and a place its
            # first time had keeps its block even where this time the sound there is set aside
            quota = max(int(0.8 * quota), min(len(was), int(1.25 * quota) + 1))
            have = {off_in(k, m) for m in wins[k]}
            wins[k] = wins[k] + [m for m in (getattr(a, "spare_moments", None) or [])
                                 if int((m["pos"] - bar) // 8) == k and off_in(k, m) in was and off_in(k, m) not in have]
        ordered = sorted(wins[k], key=lambda m: -(m["metric"] + w_on * m["pct"] + SING_WEIGHT * m.get("sing", 0.0)
                                                  + (0.5 if (m["sub"] == 1.0 or m.get("in_groove"))
                                                     and m.get("sing_lead", 0.0) >= SUNG_ENTRY else 0.0)
                                                  + (REPEAT_RHYTHM if off_in(k, m) in was else 0.0)
                                                  + ((DANCE_COUNT_PICK if danced(m) else count_pick) if on_count(k, m) else 0.0)
                                                  + (VOICE_BURST_PICK if m.get("burst") or m.get("hold") else 0.0)
                                                  + (PRIORITY_PICK if m.get("phrase") else 0.0)
                                                  + (PRIORITY_PICK if is_priority(m) else 0.0)
                                                  + (HOOK_OVER_STAB if m.get("lyric") == "hook" else 0.0)
                                                  + (ECHO_PICK if m.get("echo") else 0.0)
                                                  + (ECHO_PICK if m.get("pair") else 0.0)))
        # first the best moment of each two beats where the music plays (no stretch left empty
        # while it plays on), then the rest by strength
        # (each two beats when the window takes 4+ hits; each bar when it takes 2-3, as on Easy)
        slot_beats = 2 if quota >= 4 else 4
        if quota >= 2 and sum(loud_bars) >= 3:
            firsts, seen = [], set()
            for m in ordered:
                h = min(8 // slot_beats - 1, max(0, int((m["pos"] - bar - 8 * k) // slot_beats)))
                if h not in seen and any(loud_bars[h * slot_beats // 2:(h + 1) * slot_beats // 2]) and m["pct"] >= 0.8:
                    seen.add(h)
                    firsts.append(m)
            ordered = [m for m in ordered if is_priority(m)] + \
                [m for m in firsts if not is_priority(m)] + [m for m in ordered if not is_priority(m) and all(m is not f for f in firsts)]
        # a danced bar: its counts right after the song's most important hits, then the rest
        n_cnt = len((counts or {}).get(k, ())) if dance_bars else 0
        if n_cnt and any(danced(m) for m in wins[k]):
            cnt_ids = {id(m) for m in ordered if not is_priority(m) and danced(m) and on_count(k, m)}
            ordered = [m for m in ordered if is_priority(m)] + [m for m in ordered if id(m) in cnt_ids] + \
                [m for m in ordered if not is_priority(m) and id(m) not in cnt_ids]
        max_fill, fills = int(dance_fill * n_cnt + 0.5), 0
        for m in ordered:
            if len(got) >= quota:
                break
            # a hook, a pair's word, a sung ending's arc start or landing: taken wherever it is sung
            key = is_priority(m) or bool(m.get("pair")) or bool(m.get("phrase"))
            step = danced(m) and on_count(k, m)            # (a figure's count: wherever the dance puts it)
            fill = danced(m) and not step and not sung_need(m) and not rest_beat(k, m) and not silent_count(k, m)
            if fill and fills >= max_fill:
                continue                                    # (between the counts of a dance: only so many)
            if m["sub"] < 1.0 and not m.get("in_groove") and not m.get("burst") and not key and not step and off >= max_off:
                continue
            if final_t is not None and final_t - FINAL_CLEAR_S < m["t"] < final_t:
                continue
            if anchors and m["t"] not in anchors and not m.get("run") and not key \
                    and min(abs(m["t"] - x) for x in anchors) < max(ANCHOR_CLEAR_S, 1.5 * min_gap):
                continue
            if not key and any(t0 < m["t"] < t1 for t0, t1 in pair_spans):
                continue                                    # inside a pair: the sabers are on their arcs
            if not key and priority and min(abs(m["t"] - x) for x in priority) < max(ANCHOR_CLEAR_S, 1.5 * min_gap):
                continue                                    # a hook, the finale or the ending's figure comes first
            half = min(3, max(0, int((m["pos"] - bar - 8 * k) // 2)))
            if sum(loud_bars) >= 3 and per_bar[half] >= bar_cap and not key:
                continue
            if all(abs(m["t"] - g["t"]) >= gap_to(m, g) for g in got) and all(abs(m["t"] - g["t"]) >= gap_to(m, g) for g in chosen[-6:]):
                got.append(m)
                per_bar[half] += 1
                off += m["sub"] < 1.0 and not m.get("in_groove") and not m.get("burst")
                fills += fill
        carry += quota - len(got)                           # what this window could not take goes to the next
        carry = min(carry, 2.0)
        chosen += sorted(got, key=lambda m: m["t"])
        taken_offs[k] = {off_in(k, m) for m in got}
        for m in got:
            o = off_in(k, m)
            taken_bar.setdefault(2 * k + (1 if o >= 4 else 0), set()).add(o - 4 if o >= 4 else o)
    return fill_holes(chosen, moms, min_gap, bar, None, marks)


def repeat_rhythm(chosen: list[dict], moms: list[dict], a: A.Audio, bar: int, twins: dict, min_gap: float) -> list[dict]:
    """A bar that plays an earlier bar again (choreo.song_twins) takes that bar's hit places, where
    it has a sound there: the part comes back with its rhythm, so its blocks can come back too. The
    bar's own hook words, sung endings, pairs and bursts stay (the singing decides those)."""
    if not twins:
        return chosen

    def k_of(m):
        return int((m["pos"] - bar) // 4)

    def off(m):
        return grid_off(m["pos"] - bar - 4 * k_of(m))
    by_bar: dict[int, list] = {}
    for m in chosen:
        by_bar.setdefault(k_of(m), []).append(m)
    at: dict[int, dict] = {}
    for m in list(moms) + list(getattr(a, "spare_moments", None) or []):
        at.setdefault(k_of(m), {}).setdefault(off(m), m)
    for k in sorted(twins):
        src = twins[k][0]
        if src not in by_bar and k not in by_bar:
            continue
        keep = [m for m in by_bar.get(k, []) if is_priority(m) or m.get("final") or m.get("pair")
                or m.get("phrase") or m.get("run")]
        new = list(keep)
        for o in sorted({off(m) for m in by_bar.get(src, [])}):
            m = at.get(k, {}).get(o)
            if m is not None and all(m is not x for x in new) and all(abs(m["t"] - x["t"]) >= min_gap for x in keep):
                new.append(m)
        by_bar[k] = sorted(new, key=lambda m: m["t"])
    out = sorted((m for v in by_bar.values() for m in v), key=lambda m: m["t"])
    # where a bar meets its neighbour: two hits too close, the one that matters less goes
    res: list[dict] = []
    for m in out:
        if res and m["t"] - res[-1]["t"] < min_gap:
            key_m = is_priority(m) or m.get("final") or m.get("phrase")
            key_p = is_priority(res[-1]) or res[-1].get("final") or res[-1].get("phrase")
            if key_m and not key_p:
                res[-1] = m
            continue
        res.append(m)
    return res


# ---------------------------------------------------------------------------
# vocabulary learned from human maps
# ---------------------------------------------------------------------------
def _hands(step: dict) -> list[list[int]]:
    return [[c, *step[key]] for c, key in ((0, "L"), (1, "R")) if key in step]


def _mirror_steps(steps: list[dict]) -> list[dict]:
    out = []
    for s in steps:
        m = {}
        for c, x, y, d in _hands(s):
            m["R" if c == 0 else "L"] = [3 - x, y, MIRROR_DIR[d]]
        out.append(m)
    return out


def _first_parities(steps: list[dict]) -> dict:
    """Forehand/backhand each hand needs for its first block of the pattern, {hand: parity};
    {"bad": True} when a hand's blocks do not alternate (such a pattern is not used)."""
    first, last = {}, {}
    for s in steps:
        for c, x, y, d in _hands(s):
            p = swing_parity(c, d)
            if c in last and last[c] == p:
                return {"bad": True}
            first.setdefault(c, p)
            last[c] = p
    return first


class Vocabulary:
    """What human mappers do at one difficulty: where each hand's swings sit, common 4-hit
    idioms, common two-hand shapes."""

    def __init__(self, stats: dict, diff: str):
        self.diff = diff
        pos = stats["patterns"][diff]["pos"]                 # [c][d][x][y] counts
        self.cell_p: dict = {}
        for c in (0, 1):
            for d in range(8):
                tot = sum(sum(col) for col in pos[c][d]) or 1
                self.cell_p[(c, d)] = {(x, y): pos[c][d][x][y] / tot for x in range(4) for y in range(3)}
        self.trans = stats["patterns"][diff]["trans"]        # [prev d][d] counts, for the left hand (mirror for the right)
        idi = stats.get("idioms", {})
        order = sorted(idi, key=lambda k: abs(list(idi).index(k) - list(idi).index(diff))) if diff in idi else []
        self.idioms: list[dict] = []
        for k in order:                                     # this difficulty first, neighbours if it has few
            for it in idi[k]["idioms"]:
                for steps in (it["steps"], _mirror_steps(it["steps"])):
                    fp = _first_parities(steps)
                    if "bad" in fp or not all(self.cell_ok(x, y, c) for s in steps for c, x, y, _ in _hands(s)):
                        continue
                    self.idioms.append({"steps": steps, "w": it["n"] ** 0.5, "first": fp})
            if len(self.idioms) >= 40:
                break
        self.shapes: list[dict] = []
        for k in order:
            for it in idi[k]["shapes"]:
                base = {"L": it["L"], "R": it["R"]}
                for s in (base, _mirror_steps([base])[0]):
                    (_, x0, y0, d0), (_, x1, y1, d1) = _hands(s)
                    if d0 == 8 or d1 == 8 or x0 > x1 or (x0, y0) == (x1, y1) or not (self.cell_ok(x0, y0, 0) and self.cell_ok(x1, y1, 1)):
                        continue
                    if _inward(y0, d0, y1, d1):
                        continue                            # hands swinging into each other: never
                    if y0 == y1 and x1 - x0 == 1 and (d0 in TOWARD_OTHER[0] or d1 in TOWARD_OTHER[1]):
                        continue
                    self.shapes.append({"L": (x0, y0, d0), "R": (x1, y1, d1), "w": it["n"] ** 0.7})
            if len(self.shapes) >= 24:
                break

    def usual_next(self, rng, c: int, prev: int | None, parity: str) -> int:
        """A swing with this forehand/backhand, drawn from what human maps do after `prev`."""
        allowed = [d for d in (FORE if parity == "fore" else BACK)[c] if d not in STRAIGHT or DIAG_KEEP[self.diff] > 0]
        if prev is None or prev == 8:
            return 1 if parity == "fore" else 0
        row = self.trans[prev if c == 0 else MIRROR_DIR[prev]]
        w = [row[d if c == 0 else MIRROR_DIR[d]] + 1 for d in allowed]
        return rng.choices(allowed, weights=w)[0]

    def cell_ok(self, x: int, y: int, c: int | None = None) -> bool:
        if y == 2 and self.diff in ("Easy", "Normal"):
            return False                                    # high blocks hide the next ones
        if c is not None and self.diff in ("Easy", "Normal") and x == (3 if c == 0 else 0):
            return False                                    # a hand never goes to the far lane on easy levels
        if x in (1, 2) and y == 1 and self.diff in ("Easy", "Normal", "Hard"):
            return False                                    # eye height, straight ahead
        return True

    def snap(self, c: int, d: int, want: tuple[int, int], prev: tuple[int, int] | None, dt: float, rng=None) -> tuple[int, int]:
        """The spot human maps use for this hand and swing that is closest to `want`,
        within reach of where the hand was."""
        quick = 2 if self.diff in SPREAD else 1             # the hardest levels move further in a short time
        reach = 9 if prev is None else quick if dt < 0.35 else quick + 1 if dt < 0.6 else 3
        best, best_v = None, -1e9
        probs = self.cell_p[(c, d)]
        spread = SPREAD.get(self.diff)
        if spread and rng is not None:
            cells, w = [], []
            for (x, y), p in probs.items():
                if p < CELL_MIN_P / 2 or not self.cell_ok(x, y, c):
                    continue
                if prev is not None and (abs(x - prev[0]) > reach or abs(y - prev[1]) > reach
                                         or math.hypot(x - prev[0], y - prev[1]) > MAX_JUMP[self.diff]):
                    continue
                v = p * math.exp(-((x - want[0]) ** 2 + (y - want[1]) ** 2) / (2 * spread ** 2))
                cells.append((x, y))
                w.append(v * (0.35 if (x, y) == prev else 1.0))
            if cells:
                return rng.choices(cells, weights=w)[0]
        for (x, y), p in probs.items():
            if not self.cell_ok(x, y, c):
                continue
            if prev is not None and (abs(x - prev[0]) > reach or abs(y - prev[1]) > reach
                                     or math.hypot(x - prev[0], y - prev[1]) > MAX_JUMP[self.diff]):
                continue
            if p < CELL_MIN_P and (x, y) != want:
                continue
            v = POPULAR_PULL[self.diff] * math.log(max(p, 1e-3)) - ((x - want[0]) ** 2 + (y - want[1]) ** 2) / (2 * 0.8 ** 2)
            if p < CELL_MIN_P:
                v -= 2.5                                    # asked for, but mappers hardly ever put this swing here
            if v > best_v:
                best, best_v = (x, y), v
        if best is None:                                    # nothing in reach: stay as close as allowed
            x = want[0] if prev is None else min(max(want[0], prev[0] - reach), prev[0] + reach)
            y = want[1] if prev is None else min(max(want[1], prev[1] - reach), prev[1] + reach)
            if not self.cell_ok(x, y, c):
                x, y = (min(x, 2) if c == 0 else max(x, 1)), 0
            best = (x, y)
        return best


# ---------------------------------------------------------------------------
# the level
# ---------------------------------------------------------------------------
def on_the_music(notes: list[Note], a: A.Audio, beats, bpm: float) -> bool:
    """Every block moment on the music (timing.plan_fixes): an off-time one moves onto a sound in
    time (one on the beat first, else a clear hit or a sung syllable), else it goes; where a hook
    word stops (its arc lands there) a block only snaps onto the beat. Returns whether anything
    changed."""
    if len(beats) < 2 or not notes:
        return False
    music, grid = TM.for_build(a, beats)
    tails = list((getattr(a, "hook_ends", None) or {}).values())
    moves, drops, _ = TM.plan_fixes([n.t for n in notes], music, grid, 60.0 / bpm, tails)
    if not moves and not drops:
        return False
    for n in list(notes):
        k = round(n.t, 4)
        if k in drops:
            notes.remove(n)
        elif k in moves:
            n.t = moves[k]
            n.b = n.t * bpm / 60.0
    notes.sort(key=lambda n: (n.b, n.c))
    return True


def build_level(a: A.Audio, beats, stats: dict, diff: str, rng, bpm: float, tg: dict, own_moves: dict | None = None,
                bar: int | None = None, whole_share: float = 0.6, figset: dict | None = None):
    """One level from the audio. own_moves: {name: {"steps": [...]}} (the song's choreography or
    its music type's moves); None = idioms only. Returns (Level, {id(note): beat position})."""
    if bar is None:
        bar = bar_phase(a, beats)
    voc = Vocabulary(stats, diff)
    own = {k: v["steps"] for k, v in (own_moves or {}).items() if v.get("steps")}
    moms = candidate_moments(a, beats, bar)
    mark_lyric_lines(moms, a)
    # a pair whose words come faster than a hand can cut twice (Easy): only the first word is a
    # double; the second is an ordinary moment again
    ends: dict = {}
    for m in moms:
        if m.get("pair"):
            ends.setdefault(m["pair"][0], {})[m["pair"][1]] = m
    for e in ends.values():
        if 0 in e and 1 in e and e[1]["t"] - e[0]["t"] < tg["min_hand_gap"] + 0.02:
            for k_ in ("pair", "lyric", "echo", "soft_double"):
                e[1].pop(k_, None)
            e[1]["sing"] = min(e[1].get("sing", 0.0), SUNG_ENTRY - 0.05)
            e[1]["sing_lead"] = min(e[1].get("sing_lead", 0.0), SUNG_ENTRY - 0.05)
            e[0].pop("pair", None)
    mark_voice_runs(moms, a, diff, tg["min_hand_gap"], bar)
    mark_voice_holds(moms, a, diff, tg.get("push", 0.0))
    # a hook word sung on from its hit ("Go!", "to-mor-rooow"): the hit where it stops is
    # always taken, so its arc has a block to land on
    a.hook_ends = {}
    for sp in (hook_word_spans(a, [m["t"] for m in moms if m.get("lyric") == "hook"]) if diff != "Easy" else []):
        end = [m for m in moms if -0.3 <= m["t"] - sp["t1"] <= 0.2 and m["t"] - sp["t0"] >= 0.4 and not is_priority(m)]
        if not end:
            # no hit where the voice stops (a quiet part, the band holding off): a block on the
            # voice's own last attack there, so the arc lands on a block and not in the air
            va_ = getattr(a, "voice_attacks", None)
            land = [float(x) for x in (va_ if va_ is not None else []) if -0.3 <= x - sp["t1"] <= 0.1 and x - sp["t0"] >= 0.4]
            if land:
                tl = max(land)
                ref = min(moms, key=lambda m: abs(m["t"] - tl))
                nb = sorted(moms, key=lambda m: abs(m["t"] - tl))[:2]
                ibi = abs(nb[1]["t"] - nb[0]["t"]) / max(1e-6, abs(nb[1]["pos"] - nb[0]["pos"])) if len(nb) > 1 and nb[1]["pos"] != nb[0]["pos"] else 0.5
                em0 = {**{k_: v_ for k_, v_ in ref.items() if k_ not in ("lyric", "stab", "finale", "final", "run", "burst", "pair", "hold", "echo", "soft_double", "phrase")},
                       "t": tl, "pos": ref["pos"] + (tl - ref["t"]) / ibi,
                       "sub": 0.25, "metric": QUARTER_WEIGHT, "in_groove": False, "sing": 0.0, "sing_lead": 0.0}
                moms.append(em0)
                moms.sort(key=lambda m: m["t"])
                end = [em0]
        if end:
            em = min(end, key=lambda m: abs(m["t"] - sp["t1"]) + (0.1 if m["t"] < sp["t1"] - 0.12 else 0.0))
            em["phrase"] = True
            a.hook_ends[round(sp["t0"], 3)] = em["t"]          # (the arc lands there)
    if diff in CHAIN_LEVELS:
        mark_rolls(moms, a)
    faded = audible_end(a)
    ring_out = mark_final_hit(moms, a, faded)
    stop = music_stop(moms, ring_out, faded)
    mark_finale_echoes(moms, a, 60.0 / bpm)
    if stop is not None:
        moms = [m for m in moms if m["t"] <= stop + 0.05]         # nothing in the quiet after the music
        a.spare_moments = [m for m in (getattr(a, "spare_moments", None) or []) if m["t"] <= stop + 0.05]
    # a stretch with no beat to play (no drums, no singing, weak and uneven beats): no blocks there
    # but the song's most important hits; walls follow its sounds instead (music_walls.py), and
    # the rest of the level keeps its pace
    quiet_spans = MW.beatless_spans(a, beats, bar)
    if stop is not None:                                    # (nor walls on the sounds of a fade-out, past it)
        quiet_spans = [(t0, min(t1, stop)) for t0, t1 in quiet_spans if t0 < stop - MW.CLEAR_S]
    span_keep = 1.0
    if quiet_spans and moms:
        dur_ = moms[-1]["t"] - moms[0]["t"]
        moms = [m for m in moms if is_priority(m) or m.get("final") or not MW.in_spans(m["t"], quiet_spans)]
        a.spare_moments = [m for m in (getattr(a, "spare_moments", None) or []) if not MW.in_spans(m["t"], quiet_spans)]
        if moms and dur_ > 0:
            gone = sum(max(0.0, min(t1, moms[-1]["t"]) - max(t0, moms[0]["t"])) for t0, t1 in quiet_spans)
            span_keep = max(0.5, ((moms[-1]["t"] - moms[0]["t"]) - gone) / max(1e-6, moms[-1]["t"] - moms[0]["t"]))
    # the density target counts swings; a two-hand hit is two swings in one moment
    doubles = ACCENT_SHARE[diff]
    twins = choreo.song_twins(a, beats, bar)               # the parts the song plays again, bar by bar
    # the song's figures, bar by bar (where its moves are danced; a part that comes back takes the
    # figures it had), and the counts they put a pose on, which the rhythm takes first
    figs = (figset or {}).get("figs") or {}
    secs_ = (figset or {}).get("sections") or []
    fig_salt = zlib.crc32(",".join(sorted(figs)).encode())    # (which poses' diagonals an easier level keeps: per song)
    bar_t0 = {k: v[0] for k, v in choreo.bar_times(beats, bar).items()}
    if figs and secs_:
        # a part that sounds like an earlier one is played like it only where the video dances the
        # same moves there (music like the chorus's under a verse is still danced as the verse)
        twins = {k: v for k, v in twins.items()
                 if FG.section_key(bar_t0.get(k, -1.0), secs_) == FG.section_key(bar_t0.get(v[0], -1.0), secs_)}
    fig_bars = FG.plan_bars(bar_t0, twins, figs, secs_, rng) if figs else {}
    counts: dict[int, set] = {}
    for k_, fb in fig_bars.items():
        f_ = figs[fb["fig"]]
        if f_.by_hit:
            continue
        for at, p_ in f_.poses:
            if p_ and fb["phase"] <= at < fb["phase"] + 4:
                counts.setdefault(k_ // 2, set()).add(grid_off((k_ % 2) * 4 + at - fb["phase"]))
    # a song danced with two arms at once (its own figures' two-hand poses) has as many two-hand
    # hits as they make, and as many fewer moments: the blocks stay as many as the level wants
    fig_dbl = 0.0
    dance_bars = {k_ for k_, fb in fig_bars.items() if not figs[fb["fig"]].by_hit}
    if dance_bars:
        per = []
        for k_ in dance_bars:
            fb = fig_bars[k_]
            ps = [p_ for at, p_ in figs[fb["fig"]].poses if p_ and fb["phase"] <= at < fb["phase"] + 4]
            per.extend(len(p_) == 2 for p_ in ps)
        fig_dbl = POSE_DOUBLE_KEEP[diff] * (sum(per) / len(per)) if per else 0.0
    dbl_share = max(doubles, fig_dbl)
    if fig_dbl > doubles and moms:
        # (only the danced counts are two-handed that often: the hits between them, and the bars
        # no figure dances, have the usual share; as many moments as the swings need, counted so)
        span = max(1.0, moms[-1]["t"] - moms[0]["t"])
        for _ in range(4):
            on = min(1.0, COUNTS_TAKEN * len(per) / max(1.0, tg["sps"] * span / (1.0 + dbl_share)))
            dbl_share = doubles + (fig_dbl - doubles) * on
    target = tg["sps"] / (1.0 + dbl_share) * span_keep
    dance = {"dance_bars": dance_bars or None, "dance_fill": DANCE_FILL[diff]}
    picked = pick_rhythm(moms, a, diff, target, tg["min_any_gap"], whole_share, bar, twins, counts, COUNT_PICK, **dance)
    # (windows that cannot take their share of the hits, for want of sounds, around a hook or where
    # a part comes back with fewer places, leave the level short of its pace: the rhythm is picked
    # again asking as much more, so the windows with room take those hits, up to the pace asked)
    asked = max(4, int(round(target * (moms[-1]["t"] - moms[0]["t"])))) if moms else 0
    scale = 1.0
    for _ in range(RHYTHM_REFILL):
        if not picked or len(picked) >= RHYTHM_FULL * asked:
            break
        s2 = min(RHYTHM_SCALE_MAX, scale * asked / len(picked))
        again = pick_rhythm(moms, a, diff, target * s2, tg["min_any_gap"], whole_share, bar, twins, counts, COUNT_PICK, **dance)
        if abs(len(again) - asked) >= abs(len(picked) - asked):
            break
        picked, scale = again, s2
    chosen = repeat_rhythm(picked, moms, a, bar, twins, tg["min_any_gap"])
    if len(chosen) < 0.97 * len(picked):
        # (the parts played again with their first rhythm came out with fewer hits: the rhythm is
        # picked again busier by as much, so the level keeps its pace)
        picked = pick_rhythm(moms, a, diff, target * scale * len(picked) / max(1, len(chosen)), tg["min_any_gap"], whole_share,
                             bar, twins, counts, COUNT_PICK, **dance)
        chosen = repeat_rhythm(picked, moms, a, bar, twins, tg["min_any_gap"])
    # a line's sung ending is played whole: its syllables' hits are all taken, a hit too close to
    # one gives way to it
    ph = [m for m in moms if m.get("phrase")]
    if ph:
        prio_ = [m for m in chosen if is_priority(m) or m.get("final")]
        ph = [x for x in ph if not any(0.0 < abs(x["t"] - p_["t"]) < max(tg["min_any_gap"], 0.15) for p_ in prio_)]
        chosen = [m for m in chosen if m.get("phrase") or is_priority(m) or m.get("final")
                  or not any(0.0 < abs(m["t"] - x["t"]) < max(tg["min_any_gap"], 0.15) for x in ph)]
        chosen = sorted(chosen + [m for m in ph if m not in chosen], key=lambda m: m["t"])
    # the song's last hit is always played, by both hands: a hit too soon before it for a hand
    # to swing again gives way to it
    # a hook comes on a stab of the ending's figure, one beat from the next (a level too slow for
    # every beat): the hits too close to the hook for the hands to cut it give way to it
    hooks_ = [m["t"] for m in chosen if m.get("lyric") == "hook"]
    if hooks_:
        chosen = [m for m in chosen if m.get("lyric") == "hook" or m.get("final")
                  or not any(0.0 < abs(m["t"] - h) < tg["min_hand_gap"] + 0.01 for h in hooks_)]
    fin = next((m for m in moms if m.get("final")), None)
    if fin is not None:
        chosen = [m for m in chosen if m is fin or not (0.0 < fin["t"] - m["t"] < tg["min_hand_gap"] + 0.01)]
        if fin not in chosen:
            chosen = sorted(chosen + [fin], key=lambda m: m["t"])
        # the finale's hits are doubles: counted back from the last, each one a hand can reach
        # after the one before stays (a slow level plays every other one)
        keep_t = fin["t"]
        drop = set()
        for m in sorted((m for m in chosen if m.get("finale") and m is not fin), key=lambda m: -m["t"]):
            if keep_t - m["t"] < tg["min_hand_gap"] + 0.01:
                drop.add(id(m))
            else:
                keep_t = m["t"]
        chosen = [m for m in chosen if id(m) not in drop]
    # (a part played again with its first rhythm, and the hits that give way to a sung ending, a
    # hook or the last hit, can leave a stretch empty again: filled as pick_rhythm fills one, as
    # far from a hook or the last hit as a hand needs)
    pri_, *rest_ = rhythm_marks(moms)
    chosen = fill_holes(chosen, moms, tg["min_any_gap"], bar, None,
                        (pri_ + ([fin["t"]] if fin is not None else []), *rest_), tg["min_hand_gap"] + 0.01)

    last_t = {0: -9.0, 1: -9.0}
    last_d: dict = {0: None, 1: None}
    last_xy: dict = {0: None, 1: None}
    last_par: dict = {0: None, 1: None}
    notes: list[Note] = []
    pos_of: dict = {}

    def landing_arc(c, t):
        """Is hand c coming off an arc it followed from its last block, landing at t? (Following an
        arc is no rest: the landing block swings the other way, never a reset.)"""
        return any(f["kind"] == "arc" and f.get("c") == c and abs(f["t0"] - last_t[c]) < 0.02 and t <= f["t1"] + 0.45
                   for f in followed)

    def parity_for(c, t):
        if last_par[c] is None or (t - last_t[c] > 2.0 and not landing_arc(c, t)):
            return "fore"
        return "back" if last_par[c] == "fore" else "fore"

    # the voice's holds and runs: the first hand that hits where one starts follows it (an arc
    # or a chain) and rests until it ends; the other hand keeps the beat meanwhile
    # the voice's held notes, best first, as many as this level follows (each starting on a
    # block; one that has none gives its place to the next)
    span_at = {}
    arc_taken: list = []
    arc_cap = int(round(VOICE_ARCS_PER_MIN[diff] * max(0.5, a.duration / 60.0)))
    tails = [{"kind": "arc", "t0": t0_, "t1": t1_, "n": 1, "tail": True} for t0_, t1_ in getattr(a, "phrase_tails", [])
             if t1_ - t0_ >= 0.3]
    hook_hits = [m["t"] for m in chosen if m.get("lyric") == "hook"
                 and not any(x is not m and x.get("lyric") == "hook" or x.get("stab") or x.get("finale")
                             for x in chosen if 0.05 < x["t"] - m["t"] < 0.6)]     # (not in a run of powerful doubles)
    hws = hook_word_spans(a, hook_hits) if diff != "Easy" else []     # (Easy: few arcs, its hands stay free)
    for sp in hws:
        sp["t1"] = getattr(a, "hook_ends", {}).get(round(sp["t0"], 3), sp["t1"])
    # a hook word sung inside a line's sung ending, or on into it ("ve-la mi-ra to-saaa"): the
    # ending's ONE arc follows the singing there (the hook keeps its powerful double); a second arc
    # over the same singing reads as a stray
    hws = [sp for sp in hws if not hook_in_ending(sp["t0"], sp["t1"], getattr(a, "phrase_tails", []))]
    tails = hws + tails
    lead_left = lead_cap(a, diff, tg.get("push", 0.0))
    for sp in tails + voice_spans(a, diff, every=True) + lead_spans(a, diff):
        if sp.get("lead"):
            # (a lead instrument's held note where nobody sings: its own budget, after the voice's)
            if lead_left <= 0 or any(sp["t0"] < t1 and t0 < sp["t1"] for t0, t1 in arc_taken):
                continue
            near = [m for m in chosen if -VOICE_HOLD_LEAD_S <= m["t"] - sp["t0"] <= VOICE_SNAP_S + 0.01
                    and not is_priority(m)]
            if not near:
                continue
            mh = min(near, key=lambda x: abs(x["t"] - sp["t0"]))
            if id(mh) in span_at:
                continue
            span_at[id(mh)] = sp
            arc_taken.append((min(mh["t"], sp["t0"]), sp["t1"]))
            lead_left -= 1
            continue
        if sp.get("tail"):
            mh = next((m for m in chosen if abs(m["t"] - sp["t0"]) < 0.01), None)
            if any(sp["t0"] < t1 - 0.01 and t0 < sp["t1"] - 0.01 for t0, t1 in arc_taken):
                continue                                    # (never two arcs over the same singing)
            if mh is not None and id(mh) not in span_at:
                span_at[id(mh)] = sp
                arc_taken.append((sp["t0"], sp["t1"]))
            continue
        if len(arc_taken) >= arc_cap:
            break
        if any(sp["t0"] < t1 and t0 < sp["t1"] for t0, t1 in arc_taken):
            continue                                        # never two at once
        near = [m for m in chosen if -VOICE_HOLD_LEAD_S <= m["t"] - sp["t0"] <= VOICE_SNAP_S + 0.01]
        if not near and (sp.get("hookline") or sp.get("shout")):
            # a hook word held out: else a hit a little before, where its word starts
            near = [m for m in chosen if -0.32 <= m["t"] - sp["t0"] <= 0.12]
        prio = [m for m in chosen if is_priority(m) and -VOICE_WORD_LEAD_S <= m["t"] - sp["t0"] <= 0.35]
        if prio:
            # a hook held out ("Pai-ain!"): both sabers cut it, then one follows the held note on
            # an arc. Any other held note this near the song's most important hits gives way
            own_hit = [m for m in prio if m.get("lyric") == "hook" and not m.get("finale") and not m.get("stab")
                       and (-VOICE_SHOUT_LEAD_S <= m["t"] - sp["t0"] <= VOICE_SNAP_S + 0.01
                            or (-VOICE_WORD_LEAD_S <= m["t"] - sp["t0"] < 0 and _sung_through(a, m["t"], sp["t0"])))]
            if not own_hit:
                continue
            near = own_hit
        if not near:
            continue
        mh = min(near, key=lambda x: abs(x["t"] - sp["t0"]))
        if id(mh) in span_at:
            continue
        span_at[id(mh)] = sp
        arc_taken.append((min(mh["t"], sp["t0"]), sp["t1"]))
    busy_until = {0: -9.0, 1: -9.0}
    followed: list[dict] = []
    run_hand: dict = {}                                     # arc run -> the hand that plays it
    run_span: dict = {}
    run_prev: dict = {}                                     # arc run -> the hands' busy times before it took them
    very_times: list[float] = []                            # the powerful doubles: a hold or run never covers one

    def place(c, m, d, xy):
        # a hand starting to follow the voice on an arc takes its own side of the track (the other
        # hand keeps the beat beside it, clear of the arc)
        landing = any(f["kind"] == "arc" and f.get("c") == c and f["t0"] < m["t"] <= f["t1"] + 0.45
                      and last_t[c] <= f["t0"] + 0.01 for f in followed)     # (... and lands on its own side)
        if (id(m) in span_at and span_at[id(m)].get("kind") == "arc") or landing:
            xy = (min(xy[0], 1), xy[1]) if c == 0 else (max(xy[0], 2), xy[1])
        # while the other saber follows the voice on an arc, this one keeps to its own side of the
        # track (its blocks would be in the arc's way)
        if any(f["kind"] == "arc" and f.get("c") == 1 - c and f["t0"] < m["t"] < f["t1"] for f in followed):
            lane = (last_xy[1 - c] or ((1, 0) if c == 1 else (2, 0)))[0]     # (the arc's hand's lane)
            xy = (max(0, min(xy[0], 1, lane - 1)), xy[1]) if c == 0 else (min(3, max(xy[0], 2, lane + 1)), xy[1])
        n = Note(m["t"] * bpm / 60.0, xy[0], xy[1], c, d, 0, m["t"])
        par = swing_parity(c, d)
        if par is None and last_par[c] is not None:
            par = FLIP_PAR[last_par[c]]                     # (a dot: the swing the flow needs, as check.py counts it)
        last_t[c], last_d[c], last_xy[c], last_par[c] = m["t"], d, xy, par
        notes.append(n)
        pos_of[id(n)] = m["pos"]
        sp = span_at.pop(id(m), None)
        if sp is not None and d != 8 and (sp.get("tail") or not any(m["t"] + 0.05 < vt < sp["t1"] - 0.05 for vt in very_times)):
            followed.append({**sp, "c": c, "t0": m["t"]})
            busy_until[c] = sp["t1"] + (0.05 if sp["kind"] == "chain" else -0.12)   # (free for the hit it lands on, as the note ends)
        return n

    def realize(c, x, y, d, t, par=None, punch=0.0):
        """A move's block for this hand, bent to the hand's flow and put on a spot mappers use.
        A strong hit (punch: its rank among the level's hits) cuts straight down or up."""
        if d in STRAIGHT and rng.random() >= DIAG_KEEP[diff]:
            # (a diagonal straightened: to its sideways half now and then, as the official easy
            # levels cut sideways a quarter of the time; the flow check below keeps the parity)
            d = SIDEWAYS[d] if rng.random() < DIAG_TO_SIDE[diff] else STRAIGHT[d]
        dt = t - last_t[c]
        if swing_parity(c, d) != (par or parity_for(c, t)):
            if par or d in STRAIGHT or rng.random() < FLIP_SHARE[diff]:
                d = FLIP[d]
            else:
                d = voc.usual_next(rng, c, last_d[c] if dt <= 2.0 else None, parity_for(c, t))
        if d != 8 and ((punch >= VERY_STRONG_HIT and diff not in SPREAD) or (punch >= STRONG_HIT[diff] and d in (2, 3))):
            d = 1 if swing_parity(c, d) == "fore" else 0
        # turn far enough from the hand's last cut (keeps the forehand/backhand side, so it also
        # holds for an accent's given side; accents only need the hard 90-degree rule, so that
        # two-hand shapes keep their variety)
        if par:
            d = comfortable_dir(c, last_d[c] if dt <= 2.0 else None, d, dt, 0.0, reset_window(diff))
        else:
            d = comfortable_dir(c, last_d[c] if dt <= 2.0 else None, d, dt, quick_turn_s(diff))
        return d, voc.snap(c, d, (x, y), last_xy[c] if dt <= 2.0 else None, dt, rng)

    def accent_parities(t, very: bool, power: bool = False):
        """The swing each hand makes on an accent. On a very strong beat a rested hand joins
        the other one's swing, so both can go the same way; both rested (each may come in on either
        swing, RESET_S), both come down. A hook's or a shout's powerful double (power) comes down so
        even where both hands' last cuts were down too; any other accent would break the flow there
        (the same swing again, as check.py counts it), and on a drum loop it does at every big hit."""
        pl, pr = parity_for(0, t), parity_for(1, t)
        if very:
            free = [t - last_t[c] >= RESET_S[diff] for c in (0, 1)]
            if free[0] and free[1] and (power or pl != pr):
                pl = pr = "fore"
            elif pl != pr and free[0]:
                pl = pr
            elif pl != pr and free[1]:
                pr = pl
        return pl, pr

    def tidy_pair(p0, p1):
        """Two blocks at one moment (left hand first): never crossed, on one spot, or swinging into each other."""
        (c0, d0, (x0, y0)), (c1, d1, (x1, y1)) = p0, p1
        if x0 > x1 or (x0, y0) == (x1, y1):
            x0, x1 = min(x0, x1, 1), max(x0, x1, 2)
        if _inward(y0, d0, y1, d1) or (y0 == y1 and x1 - x0 == 1):
            d0, d1 = TOWARD_OTHER[0].get(d0, d0), TOWARD_OTHER[1].get(d1, d1)
        return [c0, d0, (x0, y0)], [c1, d1, (x1, y1)]

    # accents: the strongest whole-beat moments (loud hit + bass drum + a sung note starting on
    # it), preferring beats 1 and 3. A singer coming in strong on the beat (a shouted hook, the
    # first word of a line) is where the song's energy is: it ranks with the loudest drums, and
    # the strongest accents are the powerful same-way double hits.
    accent_ids: set[int] = set()
    very_ids: set[int] = set()
    line_ends: set[int] = set()                          # sung lines' last hits before a breath, as doubles
    if chosen:
        low_sorted = np.sort([m["low"] for m in chosen])
        acc = sorted(((0.6 * m["pct"] + 0.4 * np.searchsorted(low_sorted, m["low"]) / len(low_sorted)
                       + 0.25 * (m["metric"] - 0.6) + ACCENT_SING * m.get("sing_lead", 0.0), i)
                      for i, m in enumerate(chosen) if m["sub"] == 1.0 or m.get("in_groove")), reverse=True)
        # each kind of part (chorus lines, verse lines, the rest) its share of the doubles, the
        # strongest of its hits; a part with too few strong hits leaves its share to the others
        kinds = line_kind_at([m["t"] for m in chosen], a)      # chorus / verse line / neither
        n_acc = int(doubles * len(chosen))
        size: dict = {}
        for r in kinds:
            size[r] = size.get(r, 0) + 1
        weight = {r: REGION_ACCENT[diff][r] * n for r, n in size.items()}
        quota = {r: round(n_acc * w / max(sum(weight.values()), 1e-9)) for r, w in weight.items()}
        # (a sung line's first hit: no more of them than the part's own share)
        starts = line_start_moments(chosen, a)
        n_st: dict = {}
        for r in starts.values():
            n_st[r] = n_st.get(r, 0) + 1
        st_quota = {r: round((LINE_START_RATE_EASY if diff == "Easy" else LINE_START_RATE)[r] * quota.get(r, 0) * n / max(size.get(r, 0), 1))
                    for r, n in n_st.items()}
        top_acc, got, got_st = [], {}, {}
        for sc, i in acc:
            if got.get(kinds[i], 0) >= quota.get(kinds[i], 0):
                continue
            if i in starts:
                if got_st.get(starts[i], 0) >= st_quota[starts[i]]:
                    continue
                got_st[starts[i]] = got_st.get(starts[i], 0) + 1
            top_acc.append((sc, i))
            got[kinds[i]] = got.get(kinds[i], 0) + 1
        taken_ = {i for _, i in top_acc}
        top_acc += [(sc, i) for sc, i in acc if i not in taken_ and i not in starts][:max(0, n_acc - len(top_acc))]
        top_acc.sort(reverse=True)
        accent_ids = {i for _, i in top_acc}
        very_ids = {i for _, i in top_acc[:int(round(SAME_WAY_SHARE[diff] * len(top_acc)))]}
        # a singer coming in strong on the beat is always a double hit (in a sung line of the lyrics
        # only a very strong entrance, a shout, and not the line's first hit: that has had its
        # share): it takes the place of the weakest ordinary accent (the share of doubles stays as
        # in human maps), and the strongest of those are the powerful same-way kind
        loud_in = sorted(((m.get("sing_lead", 0.0), i) for i, m in enumerate(chosen)
                          if (m["sub"] == 1.0 or m.get("in_groove"))
                          and m.get("sing_lead", 0.0) >= (SUNG_ENTRY if kinds[i] is None else SUNG_ENTRY_VERY)
                          and i not in accent_ids and i not in starts), reverse=True)
        weakest = [i for _, i in reversed(top_acc) if chosen[i].get("sing_lead", 0.0) < SUNG_ENTRY]
        for (sg, i), out in zip(loud_in, weakest):
            accent_ids.discard(out)
            very_ids.discard(out)
            accent_ids.add(i)
        for i in accent_ids:
            if chosen[i].get("sing_lead", 0.0) >= SUNG_ENTRY_VERY:
                very_ids.add(i)
        # every hook and every hit of the finale is a powerful double, whatever the share; an
        # ordinary double just before one gives way to it (its hands are set up for the big hit)
        first = [i for i, m in enumerate(chosen) if m.get("finale") or m.get("stab") or m.get("lyric") == "hook"]
        for i, m in enumerate(chosen):                      # an arced burst's syllables are one hand's blocks
            if m.get("run") and i not in first:
                accent_ids.discard(i)
                very_ids.discard(i)
        for i in first:
            accent_ids.add(i)
            very_ids.add(i)
        for i, m in enumerate(chosen):                      # after the ending's figure: lighter doubles
            if m.get("soft_double") and i not in first:
                accent_ids.add(i)
                very_ids.discard(i)
        for i, m in enumerate(chosen):                      # a pair (an arced burst of doubles): strong, not the strongest
            if m.get("pair"):
                accent_ids.add(i)
                very_ids.discard(i)
        # a sung line ending on a breath: its last hit is a double (LINE_END_DOUBLE of them, the
        # strongest first; the strongest of those the same-way kind). For each new one the weakest
        # ordinary double inside a run of hits (another hit within LINE_END_GAP_S on both sides)
        # becomes a single block: the inside of a line keeps the hands taking turns
        ends = sorted(line_end_moments(chosen, a, tg["min_hand_gap"]), reverse=True)
        ends = [i for _, i in ends[:int(round(LINE_END_DOUBLE.get(diff, 0.0) * len(ends)))]
                if not chosen[i].get("run")]
        line_ends = set(ends)
        added = [i for i in ends if i not in accent_ids]
        special = set(first) | {i for i, m in enumerate(chosen) if m.get("pair") or m.get("soft_double")
                                or m.get("final") or m.get("sing_lead", 0.0) >= SUNG_ENTRY}

        def inside(i):
            return (0 < i < len(chosen) - 1 and chosen[i]["t"] - chosen[i - 1]["t"] < LINE_END_GAP_S
                    and chosen[i + 1]["t"] - chosen[i]["t"] < LINE_END_GAP_S)
        give = sorted((i for i in accent_ids if i not in special and i not in line_ends and inside(i)),
                      key=lambda i: (i in very_ids, chosen[i]["pct"]))
        for i in give[:len(added)]:
            accent_ids.discard(i)
            very_ids.discard(i)
        for r, i in enumerate(ends):
            if i in added:
                accent_ids.add(i)
                if r < SAME_WAY_SHARE[diff] * len(ends):
                    very_ids.add(i)
        for j in first:
            for i in range(j - 1, -1, -1):
                if chosen[j]["t"] - chosen[i]["t"] > min(PREP_MAX_S, max(PREP_S, tg["min_hand_gap"] + 0.25)) + 0.1:
                    break
                if i not in first:
                    accent_ids.discard(i)
                    very_ids.discard(i)
        # a double is two swings: a run of doubles on every beat (an ending's figure, a chorus of
        # stabs) can make a 4 s stretch busier than the busiest human maps of this difficulty. Where
        # it does, the lightest doubles there become single blocks, the song's last hit never
        cap = (stats.get("difficulty", {}).get(diff, {}).get("peak_sps_4s") or {}).get("p90")
        if cap and accent_ids:
            ts_ = [m["t"] for m in chosen]

            def keep_rank(i):
                m = chosen[i]
                return (3 if m.get("final") else 2 if i in first else 1 if m.get("pair") or i in very_ids or i in line_ends else 0,
                        -0.5 if m.get("soft_double") else 0.0)
            for _ in range(len(accent_ids)):
                worst = None
                for j in range(len(chosen)):
                    k = bisect.bisect_left(ts_, ts_[j] + 4.0)
                    swings = (k - j) + sum(1 for i in range(j, k) if i in accent_ids)
                    if swings > cap * 4.0:
                        cands = [i for i in range(j, k) if i in accent_ids and not chosen[i].get("final")]
                        if cands:
                            worst = min(cands, key=lambda i: (keep_rank(i), chosen[i]["pct"]))
                            break
                if worst is None:
                    break
                accent_ids.discard(worst)
                very_ids.discard(worst)
                chosen[worst].pop("pair", None)
        # the official maps put nearly every two-hand hit on a whole beat on the easy levels (99%
        # on Easy down to 83% on Expert+): off-beat doubles (a sung entrance or a hard hit on a
        # groove's offbeat, a stab between the beats) beyond OFFBEAT_DOUBLE_MAX of the level's
        # doubles become single blocks, the weakest first and the ending's figure's stabs last.
        # Hooks, the finale and a word sung twice stay doubles wherever they are sung; from Hard on a
        # sung line's end too (human maps double a line ending on a breath off the beat as often)
        keep_off = {i for i in accent_ids if chosen[i].get("final") or chosen[i].get("finale") or chosen[i].get("pair")
                    or chosen[i].get("lyric") == "hook" or (i in line_ends and diff not in ("Easy", "Normal"))}
        off = [i for i in accent_ids if chosen[i]["sub"] != 1.0 and i not in keep_off]
        extra = len(off) - int(OFFBEAT_DOUBLE_MAX[diff] * len(accent_ids))
        for i in sorted(off, key=lambda i: (bool(chosen[i].get("stab")), chosen[i]["pct"]))[:max(0, extra)]:
            accent_ids.discard(i)
            very_ids.discard(i)
            chosen[i].pop("stab", None)                     # (an ordinary single now: nothing gives way to it)
    very_times.extend(chosen[i]["t"] for i in very_ids)
    last_shape = [None]
    # the finale counted from its end: its last hit comes down, the one before goes up, ...
    finale_left = {}
    left = 0
    for i in range(len(chosen) - 1, -1, -1):
        if chosen[i].get("finale"):
            left += 1
            finale_left[i] = left

    def finale_want(i):
        return "fore" if finale_left[i] % 2 == 1 else "back"

    def learned_shape(t, very: bool, pl, pr, strength: float = 0.5):
        fits = [s for s in voc.shapes if swing_parity(0, s["L"][2]) == pl and swing_parity(1, s["R"][2]) == pr]

        def reachable(s):
            """Each hand can get to its block in time, and turns far enough from its last cut."""
            for c, key in ((0, "L"), (1, "R")):
                dt = t - last_t[c]
                if last_xy[c] is not None and dt < 0.6:
                    r = 1 if dt < 0.35 else 2
                    if abs(s[key][0] - last_xy[c][0]) > r or abs(s[key][1] - last_xy[c][1]) > r:
                        return False
                if last_d[c] is not None and turn_angle(last_d[c], s[key][2]) < turn_needed(dt, 0.0, reset_window(diff)):
                    return False
            return True
        # a very strong moment is the same-way kind when both hands swing the same way; when they
        # arrive on opposite swings, the same way is only possible sideways (a weak hit): then
        # hit power picks (one down, one up, side by side in the middle beats a sideways pair)
        same_way = very and pl == pr
        pool = [s for s in fits if (s["L"][2] == s["R"][2]) == same_way and reachable(s)]
        if not pool and very:
            return None                                     # the plain same-way shape below
        pool = pool or [s for s in fits if reachable(s)] or fits
        if not pool:
            return None
        fresh = [s for s in pool if s is not last_shape[0]] or pool
        # the stronger the moment, the more it is drawn to a powerful shape (down, centred, one row)
        s = rng.choices(fresh, weights=[x["w"] * math.exp(POWER_PULL * strength * pair_power(tuple(x["L"]), tuple(x["R"])))
                                        for x in fresh])[0]
        last_shape[0] = s
        return [0, s["L"][2], (s["L"][0], s["L"][1])], [1, s["R"][2], (s["R"][0], s["R"][1])]

    def fallback_shape(pl, pr):
        if pl == pr:
            d = 1 if pl == "fore" else 0
            return [0, d, (1, 0)], [1, d, (2, 0)]
        d = 3 if pl == "fore" else 2                        # left forehand + right backhand: both to the right
        return ([0, d, (0, 1)], [1, d, (2, 0)]) if d == 3 else ([0, d, (1, 0)], [1, d, (3, 1)])

    last_sweep = [None, -99.0]                              # the last sweep's sideways way (-1 left, +1 right), its time

    def sweep_shape(t, pl, pr):
        """A sweep: both hands cutting the same diagonal (or sideways) way at once, one body move,
        in the spots official and human maps use for it (SWEEPS). The way the hands arrive decides
        down or up (sideways when they arrive on opposite swings); left or right alternates with the
        sweep before, like a dance step from side to side. None when the hands cannot get there."""
        if pl == pr:
            ways = (6, 7) if pl == "fore" else (4, 5)
        elif diff in SIDEWAYS_SWEEP:
            ways = (3,) if pl == "fore" else (2,)
        else:
            return None
        side = {2: -1, 4: -1, 6: -1, 3: 1, 5: 1, 7: 1}
        if t - last_sweep[1] <= SWEEP_ALTERNATE_S and last_sweep[0] is not None:
            ways = sorted(ways, key=lambda d: side[d] == last_sweep[0])          # (the other way first)
        else:
            here = np.mean([xy[0] for xy in last_xy.values() if xy is not None] or [1.5])
            ways = sorted(ways, key=lambda d: -side[d] * (here - 1.5) + 0.01 * rng.random())
        for d in ways:
            (x0, y0), (x1, y1) = SWEEPS[d]
            if not (voc.cell_ok(x0, y0, 0) and voc.cell_ok(x1, y1, 1)):
                continue
            fine = True
            for c, (x, y) in ((0, (x0, y0)), (1, (x1, y1))):
                dt = t - last_t[c]
                if last_xy[c] is not None and dt < 0.6:
                    r = 1 if dt < 0.35 else 2
                    if abs(x - last_xy[c][0]) > r or abs(y - last_xy[c][1]) > r:
                        fine = False
                if last_d[c] is not None and turn_angle(last_d[c], d) < turn_needed(dt, 0.0, reset_window(diff)):
                    fine = False
            if fine:
                last_sweep[0], last_sweep[1] = side[d], t
                return [0, d, (x0, y0)], [1, d, (x1, y1)]
        return None

    # moves, bar by bar
    plans: dict[int, dict] = {}
    memory: dict[int, dict] = {}                            # bar -> {beat offset: what was placed}
    repeated = replayed = 0
    last_idiom = [None]

    def next_idiom(t):
        need = {c: parity_for(c, t) for c in (0, 1)}
        fit = [it for it in voc.idioms if all(it["first"].get(c, need[c]) == need[c] for c in (0, 1))]
        pool = [it for it in fit if it is not last_idiom[0]] or fit or voc.idioms
        if not pool:
            return None
        it = rng.choices(pool, weights=[x["w"] for x in pool])[0]
        last_idiom[0] = it
        return it["steps"]

    def set_up_for(tpl_bar, variant, t):
        """How many hands arrive set up for an earlier bar's blocks played as `variant` (each hand's
        first block there on the swing the hand is due)."""
        firsts = {}
        for off in sorted(tpl_bar):
            for c, d, _ in varied(tpl_bar[off], variant):
                if c not in firsts and swing_parity(c, d):
                    firsts[c] = swing_parity(c, d)
        return sum(1 for c, p in firsts.items() if parity_for(c, t) == p)

    def plan_for(k: int, t: float) -> dict:
        nonlocal repeated
        if k in plans:
            return plans[k]
        plan = None
        tw = twins.get(k)
        if tw is not None and tw[0] in plans and memory.get(tw[0]) and k not in fig_bars:
            # (a bar dancing a figure plays it again through the figure itself: fig_bars)
            # the part comes back: the bar it plays again, bar by bar along the part (the same, or a
            # variant the hands arrive set up for; a hand arriving the other way turns its blocks over)
            src = tw[0]
            prev = plans.get(k - 1)
            go_on = prev is not None and prev.get("copy_of") == src - 1 and prev.get("variant") is not None
            if go_on or rng.random() < REPEAT_HONOR[diff]:
                keep = prev["variant"] if go_on else "same"
                v = max(REPEAT_VARIANTS[diff], key=lambda v_: (set_up_for(memory[src], v_, t), v_ == keep))
                plan = {**plans[src], "copy_of": src, "i": 0, "variant": v, "flip": set(), "seen": set()}
                repeated += 1
        if plan is not None and plan.get("kind") == "figure":
            # (a copied figure starts afresh, carried on bar by bar along the copied part)
            prev = plans.get(k - 1)
            same_run = prev is not None and prev.get("kind") == "figure" and prev.get("copy_of") == plan["copy_of"] - 1 \
                and prev["fig"] == plan["fig"] and prev["phase"] + 4 == plan["phase"]
            plan["inst"] = prev["inst"] if same_run else ("copy", k)
        if plan is None and fig_bars.get(k) is not None:
            fb = fig_bars[k]
            plan = {"kind": "figure", "fig": fb["fig"], "phase": fb["phase"], "inst": fb["inst"], "name": fb["fig"],
                    "steps": [], "i": 0, "left": 0, "copy_of": None, "src_bar": fb.get("copy_of")}
        if plan is None:
            prev = plans.get(k - 1)
            if prev is not None and prev.get("left", 0) > 0 and prev["kind"] == "own":
                plan = {**prev, "left": prev["left"] - 1, "copy_of": None}      # a song move lasts 1-2 bars
            elif own and (rng.random() >= IDIOM_SHARE[diff] or not voc.idioms):
                names = [n for n in own if not prev or n != prev.get("name")] or list(own)
                name = rng.choice(names)
                steps = own[name]
                if rng.random() < 0.5:
                    steps = _mirror_steps(steps)
                if rng.random() < 0.3:
                    steps = steps[::-1]
                plan = {"kind": "own", "name": name, "steps": steps, "i": 0, "left": rng.choice([0, 1, 1]), "copy_of": None}
            else:
                plan = {"kind": "idiom", "name": None, "steps": next_idiom(t) or [], "i": 0, "left": 0, "copy_of": None}
            px, py = SHIFT[diff]
            plan["dx"] = rng.choice((-1, 1)) if rng.random() < px else 0
            plan["dy"] = 1 if rng.random() < py else 0
        plans[k] = plan
        return plan

    fig_state: dict = {}

    def fig_offset(mm):
        """Beats into its figure of a hit (None: the hit's bar plays no figure)."""
        k2 = int((mm["pos"] - bar) // 4)
        p2 = plan_for(k2, mm["t"])
        if p2.get("kind") != "figure":
            return None, None
        return mm["pos"] - bar - 4 * k2 + p2["phase"], p2["inst"]

    def start_variant(plan, t):
        """How a figure's play starts: a part played again as its first time did, else as fits; a
        move danced twice in a row is mirrored the second time (as dancers do a move
        right, then left) when that fits as well."""
        src = fig_bars.get(plan.get("src_bar")) if plan.get("src_bar") is not None else None
        st0 = fig_state.get(src["inst"]) if src is not None else None
        if st0 is not None and st0.get("f") is not None:
            return st0["f"]
        prefer = None
        if isinstance(plan["inst"], int):
            st1 = fig_state.get(plan["inst"] - 1)
            if st1 is not None and st1.get("f") is not None and st1["f"].name == plan["fig"]:
                prefer = (not st1["f"].flags[0], st1["f"].flags[1])
        return fig_variant(figs[plan["fig"]], t, prefer)

    def fig_variant(fig, t, prefer=None):
        """The figure as written, mirrored or upside down: the one the hands arrive set up for
        (as written, or as preferred, when it fits as well)."""
        due = {c: parity_for(c, t) for c in (0, 1)}
        best = None
        for mi, up in ((False, False), (True, False), (False, True), (True, True)):
            f = fig.variant(mi, up)
            fp = f.first_parities()
            score = (sum(1 for c, p in fp.items() if p == due[c]),
                     (mi, up) == prefer if prefer is not None else (not mi and not up), not up)
            if best is None or score > best[0]:
                best = (score, f)
        return best[1]

    def fig_pose(plan, m, i):
        """The pose this hit plays (its index, the pose, the figure's state), or (None, None, state)
        for a hit between the figure's counts."""
        st = fig_state.setdefault(plan["inst"], {"f": None, "flip": {0: False, 1: False}, "used": set(), "hits": 0})
        if st["f"] is None:
            st["f"] = start_variant(plan, m["t"])
        f = st["f"]
        if f.by_hit:
            j = st["hits"] % len(f.poses)
            st["hits"] += 1
            return j, f.poses[j][1], st
        o, _ = fig_offset(m)
        j = min(range(len(f.poses)), key=lambda j_: abs(f.poses[j_][0] - o))
        if abs(f.poses[j][0] - o) > POSE_TOL or j in st["used"] or not f.poses[j][1]:
            return None, None, st
        if i + 1 < len(chosen):                             # (the next hit is closer to this count: it plays it)
            o2, inst2 = fig_offset(chosen[i + 1])
            if inst2 == plan["inst"] and o2 is not None and abs(f.poses[j][0] - o2) < abs(f.poses[j][0] - o):
                return None, None, st
        st["used"].add(j)
        return j, f.poses[j][1], st

    def diag_kept(key: str) -> bool:
        """Whether a pose's diagonals stay diagonals at this difficulty (pose_diag_kept)."""
        return pose_diag_kept(fig_salt, key, diff)

    def fig_cube(c, x, y, d, t, st, keep=None):
        """A pose's block for hand c as written; a hand arriving on the other swing cuts it (and the
        figure's next ones) the other way. Easier levels keep to the spots and cuts they allow
        (keep: whether its diagonal stays one, decided for the whole pose; None: for this block)."""
        if keep is None:
            keep = diag_kept(f"{c}:{x}:{y}:{d}")
        if d != 8:
            if st["flip"][c]:
                d = FLIP[d]
            if swing_parity(c, d) != parity_for(c, t):
                st["flip"][c] = not st["flip"][c]
                d = FLIP[d]
        return fig_spot(c, x, y, d, keep)

    def fig_spot(c, x, y, d, keep=None):
        """A figure's block on a spot and cut the level allows (Spots.cell_ok: no top row on Easy
        and Normal, no far lane for a hand there; a diagonal straightened unless kept, see
        diag_kept) and, on every level, out of the view's middle: human maps keep 2-4% of their
        blocks at eye height in the two middle lanes, where a dance's poses (arms in front of the
        body) would put a seventh of them."""
        easy = diff in ("Easy", "Normal")
        if d in STRAIGHT and not (diag_kept(f"{c}:{x}:{y}:{d}") if keep is None else keep):
            d = STRAIGHT[d]                                 # (up or down: the same forehand or backhand)
        if easy and y == 2:
            y = 1
        if easy and x == (3 if c == 0 else 0):
            x = 2 if c == 0 else 1
        if x in (1, 2) and y == 1:
            # (a diagonal a lane outward, keeping a two-hand blade's shape, unless that is the
            # hand's far lane on an easy level; any other block down or up a row, to the one human
            # maps of this difficulty put that cut in more often in that lane: the bottom row for
            # nearly every cut, an up cut in its own hand's inner lane on Expert+ the top row)
            out = 0 if x == 1 else 3
            if d in (4, 5, 6, 7) and not (easy and out == (3 if c == 0 else 0)):
                x = out
            elif d == 8 or easy:
                y = 0
            else:
                p = voc.cell_p.get((c, d), {})
                y = 2 if p.get((x, 2), 0.0) > p.get((x, 0), 0.0) else 0
        return d, (x, y)

    def sways_on(st, j):
        """Whether the figure's pose after pose j is a sideways pair too (both hands swinging
        left, or right: a sway from side to side)."""
        if j is None or st["f"].by_hit:
            return False
        nxt = [p for _, p in st["f"].poses[j + 1:] if p]
        return bool(nxt) and len(nxt[0]) == 2 and nxt[0][0][2] == nxt[0][1][2] in (2, 3)

    def fig_pair(cubes, t, st, j=None):
        """A two-hand pose's blocks [[c, d, (x, y)], ...] as played (j: the pose's index in its
        figure). A sideways pair (both hands swinging left, or right: one a forehand, the other a
        backhand) is played as written when the hands come in on those swings, stacked in the
        outer lane the swing goes to (FG.lined_up), and on the opposite side when both come in
        turned over. When both come in on the same swing: on Normal a pair of dots stacked on
        that side (the hands go any way: a human Normal dances its sway so); on harder levels,
        where the figure sways on (its next pose a sideways pair too), as written, so the hand set
        up for it plays it alone and the sway after it comes as written; else that way diagonally,
        down or up as they come in (laid out as one blade): the swing to that side stays whole.
        Any other pose: each hand's block by fig_cube. Both hands' diagonals stay or go together."""
        (c0, x0, y0, d0), (c1, x1, y1, d1) = cubes
        keep = diag_kept(f"{c0}:{x0}:{y0}:{d0}|{c1}:{x1}:{y1}:{d1}")
        side_pair = d0 == d1 and d0 in (2, 3) and diff != "Easy"
        if side_pair and parity_for(c0, t) == parity_for(c1, t):
            p0 = parity_for(c0, t)
            if diff == "Normal" and not st["f"].by_hit:
                lay = FG.lined_up({c0: (x0, y0, d0), c1: (x1, y1, d0)})
                return [[c, *fig_spot(c, lay[c][0], lay[c][1], 8, keep)] for c in (c0, c1)]
            if not sways_on(st, j):
                nd = (6 if d0 == 2 else 7) if p0 == "fore" else (4 if d0 == 2 else 5)
                lay = FG.lined_up({c0: (x0, y0, nd), c1: (x1, y1, nd)})
                return [[c, *fig_spot(c, lay[c][0], lay[c][1], nd, keep)] for c in (c0, c1)]
        out = [[c, *fig_cube(c, x, y, d, t, st, keep)] for c, x, y, d in cubes]
        if side_pair and out[0][1] == out[1][1] != d0:
            # (both hands turned over: the pair swings the opposite way, stacked on that side)
            lay = FG.lined_up({c0: (x0, y0, out[0][1]), c1: (x1, y1, out[1][1])})
            out = [[c, *fig_spot(c, lay[c][0], lay[c][1], out[i][1], keep)] for i, c in enumerate((c0, c1))]
        return out

    def fig_next_need(plan, m):
        """The figure's next pose after this hit: hand -> the swing its block needs, as the figure
        plays it now (None for a dot)."""
        pose, st = fig_next_pose(plan, m)
        return {c: swing_parity(c, FLIP[d] if st["flip"][c] else d) if d != 8 else None
                for c, (x, y, d) in pose.items()}

    def fig_between(plan, m2):
        """Whether hit m2 falls between the counts of this play of the figure (no pose of its own)."""
        st = fig_state.get(plan["inst"])
        f = st["f"] if st else None
        o2, inst2 = fig_offset(m2)
        if f is None or f.by_hit or inst2 != plan["inst"] or o2 is None:
            return False
        j = min(range(len(f.poses)), key=lambda j_: abs(f.poses[j_][0] - o2))
        return abs(f.poses[j][0] - o2) > POSE_TOL or not f.poses[j][1] or j in st["used"]

    def fig_next_pose(plan, m):
        """The figure's next pose after this hit (hand -> (x, y, cut) as written) and the state of
        the play it belongs to; ({}, None) when there is none."""
        st = fig_state.get(plan["inst"])
        f = st["f"] if st else None
        if f is None or f.by_hit:
            return {}, None
        o, _ = fig_offset(m)
        if o is None:
            return {}, None
        later = [p for at, p in f.poses if at > o + POSE_TOL and p]
        if not later:
            # the figure ends: the next bar's figure, its way of playing decided now (so the hands
            # can be set up for its first pose)
            k2 = int((m["pos"] - bar) // 4) + 1
            if fig_bars.get(k2) is None or k2 not in bar_t0:
                return {}, None
            p2 = plan_for(k2, bar_t0[k2])
            if p2.get("kind") != "figure" or p2["inst"] == plan["inst"]:
                return {}, None
            st = fig_state.setdefault(p2["inst"], {"f": None, "flip": {0: False, 1: False}, "used": set(), "hits": 0})
            if st["f"] is None:
                st["f"] = start_variant(p2, m["t"])
            if st["f"].by_hit:
                return {}, None
            later = [p for at, p in st["f"].poses if at >= p2["phase"] - 1e-6 and p]
            if not later:
                return {}, None
        return later[0], st

    def set_between(c, d1, t):
        """The cut between the hand's last cut and its next one (d1): on the swing between them,
        turning the most it can from both (against the next cut when that turns as much)."""
        par = parity_for(c, t)
        d_last = last_d[c] if last_d[c] is not None and last_d[c] != 8 and t - last_t[c] <= 1.0 else None

        def ang(a, b):
            (ax, ay), (bx, by) = DIR_VEC[a], DIR_VEC[b]
            return math.degrees(math.acos(max(-1.0, min(1.0, (ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by))))))
        best = None
        for d_ in DIR_VEC:
            if swing_parity(c, d_) != par:
                continue
            score = (min(ang(d_, d1), ang(d_, d_last) if d_last is not None else 180.0), ang(d_, d1))
            if best is None or score > best[0]:
                best = (score, d_)
        return best[1] if best is not None else FLIP[d1]

    def keep_double(plan, j):
        """Whether a two-hand pose stays two hands at this difficulty (the same pose always the
        same way: a part that comes back looks the same)."""
        return zlib.crc32(f"{plan['fig']}:{j}:{diff}".encode()) % 1000 < 1000 * POSE_DOUBLE_KEEP[diff]

    def shifted(hands, plan):
        dx, dy = plan.get("dx", 0), plan.get("dy", 0)
        if not (dx or dy):
            return hands
        return [[c, min(max(x + dx, 0), 3), min(y + dy, 2), d] for c, x, y, d in hands]

    single = {"last": None, "pairs": 0, "same": 0}          # runs of one-hand hits

    def note_moment(placed):
        if len(placed) == 1:
            c = placed[0][0]
            if single["last"] is not None:
                single["pairs"] += 1
                single["same"] += c == single["last"]
            single["last"] = c
        else:
            single["last"] = None

    def varied(tpl, variant):
        """An earlier bar's blocks at one moment, played again: the same, mirrored (other hand,
        other side) or turned to other angles (same forehand/backhand); (variant, hands) turns the
        given hands' blocks over as well (down for up: a hand that arrives on the other swing)."""
        flip = frozenset()
        if isinstance(variant, tuple):
            variant, flip = variant
        if variant == "mirror":
            tpl = tuple(sorted((1 - c, MIRROR_DIR[d], (3 - xy[0], xy[1])) for c, d, xy in tpl))
        elif variant == "angle":
            tpl = tuple((c, ANGLE_TURN[c].get(d, d) if diff != "Easy" else d, xy) for c, d, xy in tpl)
        if flip:
            tpl = tuple((c, FLIP[d] if c in flip else d, xy) for c, d, xy in tpl)
        return tpl

    def remember(k, m, placed):
        memory.setdefault(k, {})[grid_off(m["pos"] - bar - k * 4)] = tuple((c, d, tuple(xy)) for c, d, xy in placed)

    # how strong each hit is among the level's hits (0..1): strong ones cut straight
    punch_sorted = np.sort([m["pct"] + m["low"] for m in chosen]) if chosen else np.zeros(1)

    def punch_of(m):
        if not (m["sub"] == 1.0 or m.get("in_groove")):
            return 0.0
        return float(np.searchsorted(punch_sorted, m["pct"] + m["low"]) / len(punch_sorted))

    # the hits just before a powerful same-way double (PREP_S, at least the one right before it):
    # only the hand(s) that must swing up once more play them, so that both come down on it; the
    # other hand rests (a short breath before the big hit)
    # in a run of powerful doubles one beat apart (they alternate down and up), a second hook an
    # odd number of hits after the first would come up: the hit before it becomes an ordinary
    # one that sets the hands up again, so every hook comes down. A shout right after a hook
    # word ("...vela suni? | Suni!") is the one shouted down: the hook word before it gives way
    vs = sorted(very_ids)
    start = None
    for a_, b_ in zip([None] + vs, vs):
        if a_ is None or b_ != a_ + 1 or chosen[b_]["t"] - chosen[a_]["t"] > POWER_RUN_S:
            start, key = b_, None
        if chosen[b_].get("lyric") == "hook" and not chosen[b_].get("finale"):
            if key is not None and (b_ - key) % 2 == 1 and not chosen[b_ - 1].get("finale") and (
                    (b_ - 1 > start and not chosen[b_ - 1].get("lyric"))
                    or (chosen[b_].get("shout") and not chosen[b_ - 1].get("shout") and b_ - 1 == a_)):
                very_ids.discard(b_ - 1)
                start = b_
            key = b_
    before_very: dict[int, int] = {}
    prep_s = min(PREP_MAX_S, max(PREP_S, tg["min_hand_gap"] + 0.25))   # slower levels: a hand needs longer (at most PREP_MAX_S)
    for j in sorted(very_ids):
        i = j - 1
        # (the hit right before it always, except where it is far back on a sparse level: there it
        # stays a block, so the level does not go quiet for long before the big hit)
        while i >= 0 and i not in very_ids and ((i == j - 1 and chosen[j]["t"] - chosen[i]["t"] <= PREP_MAX_S + 0.5)
                                                or chosen[j]["t"] - chosen[i]["t"] <= prep_s):
            before_very.setdefault(i, j)
            i -= 1
    first_finale = next((j for j, m in enumerate(chosen) if m.get("finale")), None)
    if first_finale and first_finale - 1 in very_ids and not chosen[first_finale - 1].get("finale"):
        before_very[first_finale - 1] = first_finale        # a hook right before the finale gives way to it
    # powerful doubles one after another (an ending's figure of stabs on every beat) alternate
    # down and up: where a hook comes among them, the run starts so that the hook comes down
    run_want: dict[int, str] = {}
    vs = sorted(very_ids)
    k0 = 0
    while k0 < len(vs):
        k1 = k0
        while k1 + 1 < len(vs) and vs[k1 + 1] == vs[k1] + 1 and chosen[vs[k1 + 1]]["t"] - chosen[vs[k1]]["t"] <= POWER_RUN_S:
            k1 += 1
        run = vs[k0:k1 + 1]
        key = next((j for j in run if chosen[j].get("lyric") == "hook"), None)
        if len(run) > 1 and key is not None and not any(chosen[j].get("finale") for j in run):
            run_want[run[0]] = "fore" if (key - run[0]) % 2 == 0 else "back"
        k0 = k1 + 1
    prepped = 0

    def prepare(m, t, T, ok, want=None):
        """The hands that would arrive at T on the wrong swing (want: hand -> 'fore'/'back';
        default both 'fore', coming down on a strong double) swing once more now, where there is
        time for it; the others rest. Returns True when this moment is done."""
        nonlocal prepped
        want = want or {0: "fore", 1: "fore"}
        # a hand that cut too recently to swing once more here: its last block, an ordinary single
        # one just before, gives way, so the hand arrives set up for the big hit
        Tm = next((x for x in chosen if abs(x["t"] - T) < 1e-6), None)
        must = Tm is None or is_priority(Tm) or bool(Tm.get("final"))   # the hook, the finale, the ending's figure
        for c, w in want.items():
            if parity_for(c, T) == w or ok[c]:
                continue
            mine = [n for n in notes if n.c == c]
            if not mine:
                continue
            n = mine[-1]
            others = [o.t for o in notes if o is not n]
            if not must and T - max(others, default=-9.0) >= EMPTY_REST_S:
                continue                                    # (an ordinary big hit is not worth a long silence)
            single = not any(o.c != c and abs(o.t - n.t) < 0.02 for o in notes)
            if not single or t - n.t > PREP_MAX_S or any(f["t0"] - 0.02 <= n.t <= f["t1"] + 0.02 for f in followed) \
                    or any(abs(n.t - vt) < 0.02 for vt in very_times) \
                    or any(x.get("phrase") and abs(x["t"] - n.t) < 0.02 for x in chosen):
                continue                                    # (nor a sung ending's arc's first or last block)
            notes.remove(n)
            pos_of.pop(id(n), None)
            prev = mine[-2] if len(mine) > 1 else None
            last_t[c] = prev.t if prev else -9.0
            last_d[c] = prev.d if prev else None
            last_xy[c] = (prev.x, prev.y) if prev else None
            last_par[c] = flow_parity(c, mine[:-1]) if prev else None
            ok[c] = t - last_t[c] >= tg["min_hand_gap"] and t >= busy_until[c]
        need = [c for c, w in want.items() if parity_for(c, T) != w and ok[c] and T - t >= tg["min_hand_gap"]]
        placed = []
        # both hands already set up: resting here would leave the music without blocks for long
        # (a sparse level, a slow song), and the hardest levels play on anyway (PREP_SWING_BACK).
        # Then one hand cuts here and swings back on a heard sound in between, arriving as set up
        # as before
        g = tg["min_hand_gap"]
        rest = T - max(last_t.values()) >= EMPTY_REST_S
        if not need and (rest or PREP_SWING_BACK[diff]):
            # a hand whose swing here still leaves it set up (it was due a backhand anyway, or the
            # big hit is far enough away for a fresh start) just cuts here
            free = [c for c in (0, 1) if rest and ok[c] and want.get(c) is not None and T - t >= g
                    and (T - t > 2.0 or FLIP_PAR[parity_for(c, t)] == want[c])]
            if free:
                c = min(free, key=lambda h: last_t[h])
                x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
                d, xy = realize(c, x0, y0, 1 if parity_for(c, t) == "fore" else 0, t, parity_for(c, t))
                place(c, m, d, xy)
                note_moment([[c, d, xy]])
                prepped += 1
                return True
            back = [x for x in moms if t + g <= x["t"] <= T - g and x["pct"] >= 0.5     # (not a sung ending's arc's start)
                    and not any(y.get("phrase") and abs(y["t"] - x["t"]) < 0.02 for y in chosen)]
            hands = [c for c in (0, 1) if ok[c] and want.get(c) == parity_for(c, t)]
            if back and hands:
                c = min(hands, key=lambda h: last_t[h])
                x2 = max(back, key=lambda x: (x["sub"], x["pct"]))
                x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
                d, xy = realize(c, x0, y0, 1 if parity_for(c, t) == "fore" else 0, t, parity_for(c, t))
                place(c, m, d, xy)
                note_moment([[c, d, xy]])
                d2, xy2 = realize(c, xy[0], xy[1], 1 if parity_for(c, x2["t"]) == "fore" else 0, x2["t"], parity_for(c, x2["t"]))
                place(c, x2, d2, xy2)
                note_moment([[c, d2, xy2]])
                prepped += 1
                return True
            # neither, before a hit both hands come down on (a hook, the ending): a hand set up for
            # it touches a dot here. A dot needs no swing back, so the hand still comes down on
            # the big hit and the music does not go on without blocks
            dots = [c for c in (0, 1) if rest and must and ok[c] and want.get(c) == "fore" and T - t >= g]
            if dots:
                c = min(dots, key=lambda h: last_t[h])
                x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
                _, xy = fig_spot(c, x0, y0, 8, True)
                place(c, m, 8, xy)
                note_moment([[c, 8, xy]])
                prepped += 1
                return True
        if not need and not must and rest:
            return False                                    # an ordinary big hit (a line's first word) is not
                                                            # worth a long silence: play on, it may come up
        for c in need:
            x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
            d, xy = realize(c, x0, y0, 0 if parity_for(c, t) == "back" else 1, t, parity_for(c, t))
            placed.append([c, d, xy])
        if len(placed) == 2:
            placed = list(tidy_pair(*placed))
            if placed[0][2] == placed[1][2]:
                return False
        for c, d, xy in placed:
            place(c, m, d, xy)
        note_moment(placed) if placed else None
        if len(placed) == 2:
            dbl_from["prepare"] = dbl_from.get("prepare", 0) + 1
        prepped += 1
        return True

    fig_cubes = 0                                           # blocks placed as a figure's pose
    designed: list[float] = []                              # hits a figure plays from a crossed pose (cross_arms)

    def note_cross(cubes, t, pose=None):
        hs = {c: (x, y) for c, x, y, _ in cubes}
        if 0 in hs and 1 in hs and (getattr(pose, "crossed", False) or hs[0][0] > hs[1][0] and hs[0][1] == hs[1][1]):
            designed.append(t)
    dbl_from: dict = {}                                     # where the two-hand hits come from
    for i, m in enumerate(chosen):
        t = m["t"]
        ok = {c: t - last_t[c] >= tg["min_hand_gap"] and t >= busy_until[c] for c in (0, 1)}
        # a hand following a held note on an arc cuts the hit where the note ends: the arc lands
        # on that block (a hit by the other hand alone there would leave the arc with no end)
        due = [f["c"] for f in followed if f["kind"] == "arc" and f.get("c") in (0, 1)
               and f["t1"] - 0.1 <= t <= f["t1"] + ARC_TAIL_SLACK_S and last_t[f["c"]] <= f["t0"] + 0.01]
        must_ = i in before_very and (is_priority(chosen[before_very[i]]) or bool(chosen[before_very[i]].get("final")))
        if due and ok[due[0]] and i not in accent_ids and not m.get("run") and i not in finale_left \
                and (not must_ or parity_for(due[0], t) == "back"):    # (a hook's or the last hit's hands stay set up)
            # the arc's hand takes this hit itself, a single block on its own swing
            c = due[0]
            x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
            d, xy = realize(c, x0, y0, 1 if parity_for(c, t) == "fore" else 0, t, parity_for(c, t))
            place(c, m, d, xy)
            note_moment([[c, d, xy]])
            continue
        if m.get("run") and run_hand.get(m["run"]) is not None and run_hand[m["run"]] >= 0:
            ok[1 - run_hand[m["run"]]] = False              # the other hand rests on the run's syllables
        k = int((m["pos"] - bar) // 4)
        plan = plan_for(k, t)
        if m.get("run") and i not in very_ids:
            # an arc run: the hand that took its first syllable plays them all (the other hand
            # rests at these moments and keeps the beat in between)
            rid = m["run"]
            c = run_hand.get(rid)
            if c == -1:
                c = None                                    # given up: played like any other moment
            elif c is None:
                held = [h for h in (0, 1) if busy_until[h] > -9 and abs(busy_until[h] - t) <= 0.2]
                free = [h for h in (0, 1) if t - last_t[h] >= VOICE_RUN_GAP_S[diff] - 0.02 and t >= busy_until[h] - 0.25]
                c = held[0] if held and held[0] in free else (min(free, key=lambda h: last_t[h]) if free else None)
                if c is not None:
                    run_hand[rid] = c
                    run_prev[rid] = dict(busy_until)            # (what giving the run up puts back)
                    run_end = max(x["t"] for x in chosen if x.get("run") == rid)
                    busy_until[c] = run_end + 0.05
                    busy_until[1 - c] = max(busy_until[1 - c], run_end + 0.05)   # the other saber rests: one hand plays the burst
                    followed.append({"kind": "arcrun", "c": c, "t0": t, "t1": run_end, "n": 0, "times": []})
                    run_span[rid] = followed[-1]
            if c is not None and c >= 0 and t - last_t[c] < VOICE_RUN_GAP_S[diff] - 0.02:
                run_hand[rid] = -1                          # out of reach: no arced burst here
                # (the hands are free again as before the run took them: a hand following an
                # arc stays on it)
                prev_ = run_prev.get(rid, {0: -9.0, 1: -9.0})
                busy_until[0] = min(busy_until[0], max(t, prev_[0]))
                busy_until[1] = min(busy_until[1], max(t, prev_[1]))
                run_span[rid]["times"] = run_span[rid]["times"] if len(run_span[rid]["times"]) >= 2 else []
                ok = {h: t - last_t[h] >= tg["min_hand_gap"] and t >= busy_until[h] for h in (0, 1)}
                c = None
            if c is not None and c >= 0 and t - last_t[c] >= VOICE_RUN_GAP_S[diff] - 0.02:
                x0, y0 = last_xy[c] if last_xy[c] is not None and t - last_t[c] < 1.0 else ((1, 0) if c == 0 else (2, 0))
                par = parity_for(c, t)
                y1 = 1 if y0 == 0 else 0                    # the hand moves up and down the syllables
                d, xy = realize(c, x0, y1, 1 if par == "fore" else 0, t, par)
                place(c, m, d, xy)
                run_span[rid]["times"].append(t)
                run_span[rid]["n"] += 1
                note_moment([[c, d, xy]])
                continue
        if i in before_very and not m.get("phrase"):          # (a sung ending's arc starts here: it is not given up to set up the big hit)
            j_ = before_very[i]
            want_ = {c: finale_want(j_) for c in (0, 1)} if j_ in finale_left else \
                {c: run_want[j_] for c in (0, 1)} if j_ in run_want else None
            if prepare(m, t, chosen[j_]["t"], ok, want_):
                continue
        if i in finale_left:
            # a hand on the wrong swing for the finale sits this hit out (it comes in on the next)
            w = finale_want(i)
            go = [c for c in (0, 1) if ok[c] and (parity_for(c, t) == w or t - last_t[c] > 2.0)]   # (a rested hand starts either way)
            if m.get("final") and len(go) < 2:
                # the song's last hit is always played, down, by both hands (a hand on the wrong
                # swing resets: there is time, it is the end)
                pair = list(tidy_pair([0, 1, (1, 0)], [1, 1, (2, 0)]))
                for c, d, xy in pair:
                    place(c, m, d, xy)
                remember(k, m, pair)
                note_moment(pair)
                continue
            if len(go) < 2:
                placed = []
                for c in go:
                    x0, y0 = (1, 0) if c == 0 else (2, 0)
                    d, xy = realize(c, x0, y0, 1 if w == "fore" else 0, t, w, punch=1.0)
                    placed.append([c, d, xy])
                    place(c, m, d, xy)
                if placed:
                    remember(k, m, placed)
                    note_moment(placed)
                continue
        # the next hit replays an earlier bar: arrive with the hands that bar started with
        if i + 1 < len(chosen) and i not in accent_ids and i + 1 not in before_very:
            n_ = chosen[i + 1]
            k_ = int((n_["pos"] - bar) // 4)
            if k_ != k:
                plan_ = plan_for(k_, n_["t"])
                if plan_.get("copy_of") is not None:
                    tp = memory.get(plan_["copy_of"], {}).get(grid_off(n_["pos"] - bar - k_ * 4))
                    if tp is not None:
                        tp = varied(tp, (plan_.get("variant", "same"), frozenset(plan_.get("flip", ()))))
                        want = {c: swing_parity(c, d) for c, d, _ in tp if swing_parity(c, d)}
                        # (not when the hands have rested a while already: a bar played fresh
                        # beats a long silence)
                        if t - max(last_t.values()) < REPLAY_REST_MAX_S \
                                and any(parity_for(c, n_["t"]) != w for c, w in want.items()) and prepare(m, t, n_["t"], ok, want):
                            continue
        off = grid_off(m["pos"] - bar - k * 4)
        tpl = memory.get(plan["copy_of"], {}).get(off) if plan["copy_of"] is not None else None
        flip = set()
        if tpl is not None:
            # a hand that arrives on the other swing than in the earlier bar plays its blocks there
            # turned over (decided where the hand first plays in the bar)
            seen = plan.get("seen", set())
            flip = {c for c in plan.get("flip", ()) if c in seen}
            for c, d, _ in varied(tpl, plan.get("variant", "same")):
                p = swing_parity(c, d)
                if c not in seen and p and parity_for(c, t) != p:
                    flip.add(c)
            tpl = varied(tpl, (plan.get("variant", "same"), frozenset(flip)))
        if tpl is not None and all(ok[c] and parity_for(c, t) == swing_parity(c, d) for c, d, _ in tpl) \
                and not (due and all(c != due[0] for c, _, _ in tpl)):
            for c, d, xy in tpl:
                place(c, m, d, xy)
            plan["flip"] = flip
            plan["seen"] = set(plan.get("seen", ())) | {c for c, _, _ in tpl}
            memory.setdefault(k, {})[off] = tpl
            replayed += len(tpl)
            note_moment(tpl)
            continue
        if i in very_ids and (is_priority(m) or m.get("final")) and not m.get("run") and diff != "Easy":
            g_ = tg["min_hand_gap"]
            for c in (0, 1):
                if t < busy_until[c]:
                    continue                                # (a hand following an arc gets no prep block in its way)
                if parity_for(c, t) == "back" and t - last_t[c] >= 2 * g_ + 0.05:
                    gap_ = [x for x in moms if last_t[c] + g_ <= x["t"] <= t - g_ and a.nearest_onset(x["t"]) <= 0.02
                            and not any(abs(x["t"] - y["t"]) < 0.05 for y in chosen)]
                    if gap_:
                        x2 = max(gap_, key=lambda x: (x["sub"], x["pct"]))
                        x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
                        d2, xy2 = realize(c, x0, y0, 0, x2["t"], "back")
                        place(c, x2, d2, xy2)
                        note_moment([[c, d2, xy2]])
                    elif t - last_t[c] >= MUST_RESET_S and not landing_arc(c, t):
                        last_par[c] = None                  # (rested this long, the hand resets: it comes down)
            ok = {c: t - last_t[c] >= tg["min_hand_gap"] and t >= busy_until[c] for c in (0, 1)}
        if i in accent_ids and ok[0] and ok[1]:
            very = i in very_ids
            pl, pr = accent_parities(t, very, m.get("lyric") == "hook")   # (a hook's or a shout's double)
            pair = None
            if plan["kind"] == "figure" and not (m.get("final") or m.get("finale")):
                # (a hook word too: the figure's two hands when they hit as hard as a hook wants)
                j, pose, st = fig_pose(plan, m, i)
                if pose:
                    cubes = [(c, *pose[c]) for c in sorted(pose)]
                    # the dance's own pose wins on an ordinary accent: only the song's biggest
                    # hits (the strongest drums, a hook, the ending's figure) make it two-handed
                    # or stronger
                    big = very or is_priority(m) or st["f"].by_hit
                    alone = None
                    if len(cubes) == 1 and not big:
                        c, x, y, d = cubes[0]
                        alone = [[c, *fig_cube(c, x, y, d, t, st)]]
                    elif len(cubes) == 1:
                        # a one-hand pose on a two-hand accent: the other hand answers it across
                        # the grid (one up while the other comes down, a stretch corner to corner,
                        # arms out to both sides) when it arrives on that swing; else it joins
                        # it, mirrored (both down, both up)
                        c, x, y, d = cubes[0]
                        flips0 = dict(st["flip"])
                        own_ = [c, *fig_cube(c, x, y, d, t, st)]
                        d1 = own_[1]
                        rot = ROT180[d1]
                        # (its cut the kind the posed hand's is: a diagonal answers a diagonal)
                        if d1 != 8 and swing_parity(1 - c, rot) == parity_for(1 - c, t):
                            other_ = [1 - c, *fig_spot(1 - c, 3 - x, 2 - y, rot, True)]
                        else:
                            md = MIRROR_DIR[d1]
                            md = md if md == 8 or swing_parity(1 - c, md) == parity_for(1 - c, t) else FLIP[md]
                            other_ = [1 - c, *fig_spot(1 - c, 3 - x, y, md, True)]
                        cand = sorted([own_, other_])
                        cubes = [(cc, xy[0], xy[1], dd) for cc, dd, xy in cand]
                    else:
                        flips0 = dict(st["flip"])
                        note_cross(cubes, t, pose)
                        cand = fig_pair(cubes, t, st, j)
                    if alone is None:
                        torn = torn_hand(cubes, cand)
                        if torn is not None and not big:
                            # (one hand arrives on the other swing: the hand set up plays it alone,
                            # as on any other count; the other one's rest sets it back to the
                            # figure's own cuts)
                            alone = [p for p in cand if p[0] != torn]
                            st["flip"][torn] = False
                        elif torn is not None:
                            st["flip"].update(flips0)
                        elif not big or (cand[0][2][0] <= cand[1][2][0] and cand[0][2] != cand[1][2]):
                            pair = tidy_pair(*cand)
                    if alone is not None:
                        for c, d, xy in alone:
                            place(c, m, d, xy)
                        remember(k, m, alone)
                        note_moment(alone)
                        fig_cubes += len(alone)
                        dbl_from["accent_pose_as_danced"] = dbl_from.get("accent_pose_as_danced", 0) + 1
                        continue
            if pair is None and plan["kind"] == "own":
                # the song move's own two-hand step, when it fits this accent
                two = [s for s in plan["steps"] if len(s) == 2]
                if two:
                    (c0, x0, y0, d0), (c1, x1, y1, d1) = shifted(_hands(two[plan["i"] % len(two)]), plan)
                    r0, r1 = realize(c0, x0, y0, d0, t, pl), realize(c1, x1, y1, d1, t, pr)
                    cand = tidy_pair([0, r0[0], r0[1]], [1, r1[0], r1[1]])
                    if (cand[0][1] == cand[1][1]) == (very and pl == pr) and cand[0][2] != cand[1][2]:
                        pair = cand
            if pair is not None and very and pair_power(tuple(pair[0][2]) + (pair[0][1],), tuple(pair[1][2]) + (pair[1][1],)) < 1.0 \
                    and not (plan["kind"] == "figure" and (all(swing_parity(c, d) == "fore" for c, d, _ in pair)
                                                           or not (is_priority(m) or m.get("final")))):
                pair = None                                 # the move's step is too weak for this moment
                # (a dance pose stays, unless a hook or the ending's figure needs a stronger
                # double; one with both arms coming down is strong enough even there)
            if pair is not None and m.get("lyric") == "hook" and pl == pr == "fore" \
                    and not all(d in DOWN_CUTS for _, d, _ in pair):
                pair = None                                 # (a hook or a shout comes down with both arms: a
                # pose with an arm swinging in sideways, a forehand too, gives way to the powerful double)
            if pair is not None and plan["kind"] == "figure":
                fig_cubes += 2
            # a sweep (both hands the same diagonal way): official and human maps' dance move, one
            # of the same-way kind, most where the voice sings; never on a hook, the finale or the
            # last hit (those come down hard), nor a word sung twice
            if pair is None and very and not (m.get("final") or m.get("finale") or m.get("stab") or m.get("pair")
                                               or m.get("lyric") == "hook") \
                    and rng.random() < SWEEP_SHARE.get(diff, 0.0) * (1.15 if m.get("sing", 0.0) >= 0.5 else 0.85):
                pair = sweep_shape(t, pl, pr)
                swept = pair is not None
            else:
                swept = False
            strength = 2.0 if m.get("final") else 1.0 if very else -0.6 if m.get("soft_double") else 0.5
            src_ = "sweep" if swept else ("accent_figure" if plan["kind"] == "figure" else "accent_own") if pair is not None else \
                ("accent_very" if very else "accent_learned")
            dbl_from[src_] = dbl_from.get(src_, 0) + 1
            pair = pair or learned_shape(t, very, pl, pr, strength) or fallback_shape(pl, pr)
            pair = tidy_pair(*pair)
            for c, d, xy in pair:
                place(c, m, d, xy)
            remember(k, m, pair)
            note_moment(pair)
            continue
        if plan["kind"] == "figure":
            j, pose, st = fig_pose(plan, m, i)
            if pose:
                hands = [[c, *pose[c]] for c in sorted(pose)]
                # (an old moves file's two-hand step is for the song's accents, as it always was;
                # crossed wrists stay two hands from Hard on: crossing takes both, cross_arms)
                crossed_ = diff in ARM_CROSS_SHARE and getattr(pose, "crossed", False)
                if len(hands) == 2 and (st["f"].by_hit or not (keep_double(plan, j) or crossed_)):
                    # one hand: the one that did not hit last (the hands take turns; a hand that
                    # arrives on the other swing cuts its lone block turned over). After a two-hand
                    # hit, or at the start, the one set up for its cut (it plays it as written),
                    # else the one that rested longer. Giving every pose to the hand set up for it
                    # would have one hand play pose after pose on the easier levels: human Easy
                    # and Normal maps give one hand two single hits in a row about a third of the
                    # time. (An old moves file's steps keep the hands in turn.)
                    ls = single["last"]
                    set_ = [h for h in hands if h[3] == 8 or swing_parity(h[0], h[3]) == parity_for(h[0], t)] \
                        if not st["f"].by_hit and ls is None else []
                    hands = [h for h in hands if h[0] != ls] if ls is not None else set_ if len(set_) == 1 else \
                        [min(hands, key=lambda h: last_t[h[0]])]
                usable = [h for h in hands if ok[h[0]]]
                if not usable and len(hands) == 1 and ok[1 - hands[0][0]]:
                    c, x, y, d = hands[0]                   # this hand is busy: the other one, mirrored
                    usable = [[1 - c, 3 - x, y, MIRROR_DIR[d]]]
                if len(usable) == 1:                        # (alone: on its own side, lone_spot)
                    c, x, y, d = usable[0]
                    usable = [[c, *lone_spot(pose, c, x, y), d]]
                if usable:
                    if len(usable) == 2:
                        note_cross(usable, t, pose)
                    placed = fig_pair(usable, t, st, j) if len(usable) == 2 else \
                        [[c, *fig_cube(c, x, y, d, t, st)] for c, x, y, d in usable]
                    torn = torn_hand(usable, placed)
                    if torn is not None:
                        # one hand arrives on the other swing (the pair would cut opposite ways, or
                        # swing into itself): the hand set up plays it alone, on its own side; the
                        # other one's rest brings it back to the figure's own cuts for its next pose
                        c, d, (x, y) = next(p for p in placed if p[0] != torn)
                        placed = [[c, d, lone_spot(pose, c, x, y)]]
                        st["flip"][torn] = False
                    if len(placed) == 2:
                        placed = list(tidy_pair(*placed))
                        if placed[0][2] == placed[1][2]:
                            placed = placed[:1]
                    for c, d, xy in placed:
                        place(c, m, d, xy)
                    remember(k, m, placed)
                    note_moment(placed)
                    fig_cubes += len(placed)
                    if len(placed) == 2:
                        dbl_from["figure_step"] = dbl_from.get("figure_step", 0) + 1
                    continue
            # a hit between the figure's counts: a hand that would arrive at the next pose on the
            # other swing swings once more here, so the pose comes as written (both: a two-hand
            # swing); else a hand the next pose leaves free (the one that did not hit last) swings
            # back toward where its next block is (first a hand the figure plays turned over: the
            # swing sets it back to the figure's own cuts). Two hits in a row between the counts
            # are one hand's swing there and back, so the next pose still comes as written (the
            # second is that hand's: it arrives on the other swing). Otherwise the hit is left out:
            # a swing in between would turn the next pose over
            need = fig_next_need(plan, m)
            nxt, nst = fig_next_pose(plan, m)
            fix = [c for c, p in need.items() if p and ok[c] and parity_for(c, t) != p]
            free = [c for c in (0, 1) if ok[c] and c not in need]
            there_back = []
            if not fix and not free and i + 1 < len(chosen) and fig_between(plan, chosen[i + 1]) \
                    and chosen[i + 1]["t"] - t >= tg["min_hand_gap"]:
                there_back = sorted((c for c, p in need.items() if p and ok[c]), key=lambda c: (c == single["last"], last_t[c]))[:1]
            # (a hit whose leaving out would leave a long stretch empty is played too: the next pose
            # comes turned over rather than the music playing on with nothing to cut; before a
            # same-way pair, whose hands would come in on different swings, the hand set up plays
            # that pose alone)
            hole = i + 1 < len(chosen) and chosen[i + 1]["t"] - max(last_t.values()) >= DANCE_HOLE_S
            if not fix and not free and not there_back and (BETWEEN_TURNS[diff] or hole) \
                    and (hole or not (len(nxt) == 2 and nxt[0][2] == nxt[1][2])):
                free = [c for c in (0, 1) if ok[c]]
            if fix or free or there_back:
                ls = single["last"]
                cur = fig_state.get(plan["inst"])
                back = [c for c in free if cur is not None and cur["f"] is not None and not cur["f"].by_hit and cur["flip"][c]]
                placed = []
                for c in (fix or there_back or back[:1] or [next((h for h in free if h != ls), free[0])]):
                    x0, y0 = last_xy[c] if last_xy[c] is not None else ((1, 0) if c == 0 else (2, 0))
                    d0 = FLIP[last_d[c]] if last_d[c] is not None and last_d[c] != 8 else 1
                    if c in nxt and nxt[c][2] != 8:
                        # (on its way to its next pose, halfway there: cut against the way it will cut
                        # there, so the hand is set up for it)
                        x1, y1, d1 = nxt[c]
                        d1 = FLIP[d1] if nst["flip"][c] else d1
                        d1 = FLIP[d1] if swing_parity(c, d1) == parity_for(c, t) else d1
                        d0, x0, y0 = set_between(c, d1, t), x0 + int((x1 - x0) / 2), y0 + int((y1 - y0) / 2)
                    d, xy = realize(c, x0, y0, d0, t)
                    placed.append([c, d, xy])
                if len(placed) == 2:
                    placed = list(tidy_pair(*placed))
                    if placed[0][2] == placed[1][2]:
                        placed = placed[:1]
                    elif placed[0][2][1] == placed[1][2][1] == 2 and opposite_cuts(placed[0][1], placed[1][1]):
                        # (both hands setting up in the top row cut opposite ways, as before a same-way
                        # pair whose hands come in on different swings: a torn pose. The hand that did
                        # not hit last swings here alone; the other comes in on the other swing, and the
                        # pose's own rule (torn_hand) has the hand set up play it alone)
                        placed = [p for p in placed if p[0] != ls] or placed[:1]
                for c, d, xy in placed:
                    place(c, m, d, xy)
                remember(k, m, placed)
                note_moment(placed)
                if len(placed) == 2:
                    dbl_from["figure_between"] = dbl_from.get("figure_between", 0) + 1
            else:
                dbl_from["skipped_between"] = dbl_from.get("skipped_between", 0) + 1
            continue
        steps = plan["steps"]
        if plan["kind"] == "idiom" and plan["i"] >= len(steps):
            steps = plan["steps"] = next_idiom(t) or steps   # an idiom is played once, then the next one
            plan["i"] = 0
        if not steps:
            continue
        step = steps[plan["i"] % len(steps)]
        plan["i"] += 1
        hands = shifted(_hands(step), plan)
        if len(hands) == 2 and rng.random() < SINGLE_FROM_DOUBLE[diff]:
            hands = [rng.choice(hands)]                     # two hands are kept for the accents
        ls = single["last"]
        if (len(hands) == 1 and ls is not None and hands[0][0] != ls and ok[ls] and t - last_t[ls] >= 0.4
                and single["same"] < SAME_HAND_SHARE[diff] * (single["pairs"] + 1)):
            c, x, y, d = hands[0]                           # the hand that just hit goes again (mirrored step)
            hands = [[ls, 3 - x, y, MIRROR_DIR[d]]]
        if due and len(hands) == 1 and hands[0][0] != due[0] and ok[due[0]]:
            c, x, y, d = hands[0]
            hands = [[due[0], 3 - x, y, MIRROR_DIR[d]]]
        usable = [h for h in hands if ok[h[0]]]
        if not usable and len(hands) == 1:
            c, x, y, d = hands[0]
            if ok[1 - c]:                                   # this hand is busy: the other hand, mirrored
                usable = [[1 - c, 3 - x, y, MIRROR_DIR[d]]]
        if not usable:
            continue
        placed = []
        for c, x, y, d in sorted(usable):
            d, xy = realize(c, x, y, d, t, punch=punch_of(m))
            placed.append([c, d, xy])
        if len(placed) == 2:
            placed = list(tidy_pair(*placed))
            if placed[0][2] == placed[1][2]:
                placed = placed[:1]
        else:
            c, d, (x, y) = placed[0]
            o = 1 - c
            # the other hand hit right next to this one a moment ago: don't swing into it
            if last_xy[o] is not None and t - last_t[o] < 0.2 and last_xy[o][1] == y and abs(last_xy[o][0] - x) == 1:
                placed[0][1] = TOWARD_OTHER[c].get(d, d)
        for c, d, xy in placed:
            place(c, m, d, xy)
        remember(k, m, placed)
        note_moment(placed)

    notes.sort(key=lambda n: (n.b, n.c))
    hits_placed = len({round(n.t, 3) for n in notes})
    # final safety passes over two-hand hits: never crossed, never swinging into each other,
    # never a block on the side another block's swing enters from
    def no_clash():
        by_t: dict = {}                                     # (afresh: the passes move and remove blocks)
        for n in notes:
            by_t.setdefault(round(n.t, 3), []).append(n)
        for grp in by_t.values():
            rs = [n for n in grp if n.c == 0]
            bs = [n for n in grp if n.c == 1]
            if len(rs) == 1 and len(bs) == 1:
                r, b = rs[0], bs[0]
                if (r.x > b.x and not (diff in ARM_CROSS_SHARE and arm_cross(r, b))) or (r.x, r.y) == (b.x, b.y):
                    r.x, b.x = min(r.x, b.x, 1), max(r.x, b.x, 2)   # (a cross official maps play stays: cross_arms)
                if r.y == b.y and b.x - r.x == 1 and not (r.d in TOWARD_OTHER[0] and b.d in TOWARD_OTHER[1]):
                    # side by side, one swinging toward the other: that block steps a lane outward
                    # when the spot is free (its direction, which the flow chose, stays)
                    n, x = (r, r.x - 1) if r.d in TOWARD_OTHER[0] else (b, b.x + 1) if b.d in TOWARD_OTHER[1] else (None, None)
                    if n is not None and 0 <= x <= 3 and not any(
                            o is not n and abs(o.t - n.t) <= VISION_S[diff] and (o.x, o.y) == (x, n.y) for o in notes):
                        n.x = x
                        continue
                if (r.y == b.y and b.x - r.x == 1) or _inward(r.y, r.d, b.y, b.d):
                    r.d = TOWARD_OTHER[0].get(r.d, r.d)
                    b.d = TOWARD_OTHER[1].get(b.d, b.d)
    def safety():
        for _ in range(6):                                  # until all four rules hold at once
            clear_vision(notes, diff)
            clear_crossings(notes, diff)
            no_clash()
            if not clear_entry_sides(notes, entry_window(tg["njs"])) and not vision_blocks(notes, VISION_S[diff]) \
                    and not crossovers(notes, CROSS_S[diff]):
                break
        if diff == "Easy":
            for n in notes:
                n.d = STRAIGHT.get(n.d, n.d)
        smooth_turns(notes, diff, tg["njs"])               # the passes above may have turned blocks
        for _ in range(3):                                  # a turned block never swings into the other
            no_clash()                                      # hand nor enters through another block
            if not clear_entry_sides(notes, entry_window(tg["njs"])):
                break
    safety()
    # a dance figure's crossed wrists crossed again (the passes above lay every pair out uncrossed);
    # bars played again below copy them
    arm_crossed = cross_arms(notes, diff, {}, designed, tg["njs"], 60.0 / bpm)
    # every block on the music: one a later step left with no sound under it, or off the beat on a
    # faint sound (timing.py, as check.py judges it), moves onto a sound in time or goes; a hook
    # word's landing block only snaps onto the beat. Then the safety passes again.
    if on_the_music(notes, a, beats, bpm):
        safety()
    # a part that comes back plays its finished blocks again; then the flow is mended where the
    # copies meet the bars around them, and the safety passes run once more
    music_, grid_ = TM.for_build(a, beats)
    cand_at: dict = {}
    for m_ in list(moms) + list(getattr(a, "spare_moments", None) or []):
        if not TM.clear_sound(m_["t"], music_, grid_):
            continue                                        # (a faint sound off the beat: sound_at decides there)
        k_ = int((m_["pos"] - bar) // 4)
        cand_at.setdefault(k_, {}).setdefault(grid_off(m_["pos"] - bar - 4 * k_), m_["t"])
    beat_idx = np.arange(len(beats), dtype=float)

    def sound_at(pos):
        # a place in a bar played again where the rhythm took no hit: a block there is still on the
        # music when a sound lies this close to its beat (timing.off_time's rule, as check.py judges
        # it): on that sound when it is in time, else on the beat, as check.py's grid has it (the
        # build's beat can sit a little off it); neither: the bar stays as it was
        tg_ = float(np.interp(pos, beat_idx, beats))
        s_ = float(music_.nearest(tg_)[0])
        if not abs(s_ - tg_) <= TM.SILENT_S:
            return None
        if TM.clear_sound(s_, music_, grid_):
            return s_
        return tg_ if TM.clear_sound(tg_, music_, grid_) else None
    # (a bar dancing a figure comes back through its figure, and then plays the finished blocks
    # too, where its plan copies the earlier bar's: the dance's moves repeat as human mappers repeat them;
    # a hand may come into a copy on either swing after the rest it needs for that anywhere in the
    # level, RESET_S, on a hook or the final hit MUST_RESET_S; a copy that would leave the music
    # without blocks for EMPTY_REST_S where the bar has them stays as it was)
    must_times = [m["t"] for m in chosen if is_priority(m) or m.get("final")]
    replayed_bars = choreo.replay_bars(notes, beats, bar, {k: v for k, v in twins.items()
                                                           if k not in fig_bars or fig_bars[k].get("copy_of") == v[0]},
                                       REPEAT_VARIANTS[diff], tg["min_hand_gap"], rng, bpm,
                                       cand_at, REPEAT_HONOR[diff], pos_of, ANGLE_TURN if diff != "Easy" else None,
                                       followed, must_times, RESET_S[diff], tg["min_any_gap"], sound_at,
                                       min(RESET_S[diff], MUST_RESET_S), EMPTY_REST_S)
    # the flow is mended (where the copies meet the bars around them, and where a dot, the swing
    # the flow needs as check.py counts it, left the cut after it the same way); a level that still
    # comes in on the same swing after a rest more often than human maps of its difficulty do turns
    # some of its lone blocks back; then the safety passes once more
    if stop is not None:                                    # (a fade-out often repeats the chorus: none of its
        for n in [n for n in notes if n.t > stop + 0.05]:   # bars played again past the music's end)
            notes.remove(n)
            pos_of.pop(id(n), None)
    mended = choreo.mend_flow(notes, RESET_S[diff], must_times, min(RESET_S[diff], MUST_RESET_S))
    usual = (stats.get("difficulty", {}).get(diff, {}).get("parity_breaks_per100") or {}).get("p75")
    eased = choreo.limit_resets(notes, RESET_S[diff], RESET_CAP_SHARE * max(usual, 2.0), must_times) if usual is not None else 0
    if replayed_bars or mended or eased:
        safety()
    # the top row kept for up cuts and the poses danced on strong moments (TOP_CAP): arms held up tire
    # fast; then the safety passes again (they may move a block, never up for this)
    strong_t = {round(m["t"], 2) for m in chosen if m.get("stab") or m.get("finale") or m.get("final")
                or is_priority(m) or m["pct"] >= 0.9}
    top_lowered = 0
    for _ in range(2):
        k_ = limit_top_row(notes, diff, strong_t)
        if not k_:
            break
        top_lowered += k_
        safety()
    # the busiest 4 s no busier than the busiest human maps of this difficulty (the doubles that set
    # the hands up and the bars played again come after the rhythm's own check of it): as there, the
    # finale's and the ending's figure's doubles give way last, the last hit, a hook and a word sung
    # twice never
    rank_at = {round(m["t"], 3): (2 if m.get("finale") or m.get("stab") else 0, m["pct"]) for m in chosen}
    for n in ease_peaks(notes, (stats.get("difficulty", {}).get(diff, {}).get("peak_sps_4s") or {}).get("p90"),
                        [m["t"] for m in chosen if m.get("final") or m.get("lyric") == "hook" or m.get("pair")], followed,
                        lambda t_: rank_at.get(round(t_, 3), (0, 0.5))):
        pos_of.pop(id(n), None)
    # crossed arms on strong moments, up to official maps' share (cross_arms), the figure's counted in
    arm_crossed += cross_arms(notes, diff, {round(m["t"], 2): m["pct"] + (1.0 if m.get("stab") or m.get("finale") else 0.0)
                                            for m in chosen if round(m["t"], 2) in strong_t and not m.get("final")},
                              [], tg["njs"], 60.0 / bpm)
    lvl = Level(diff, "Standard", f"{diff}Standard.generated.dat", "2.6.0", tg["njs"],
                offset_for_reaction(bpm, tg["njs"], tg["reaction_ms"]), notes, [], [])
    by_pair: dict = {}
    for m in chosen:
        if m.get("pair"):
            by_pair.setdefault(m["pair"][0], {})[m["pair"][1]] = m["t"]
    for pid, ends in sorted(by_pair.items()):
        if 0 in ends and 1 in ends:
            followed.append({"kind": "pairarc", "c": -1, "t0": ends[0], "t1": ends[1], "n": 2, "times": [ends[0], ends[1]]})
    lvl.vocal_spans = followed
    lvl.beatless_spans = quiet_spans
    lvl.stats_note = {"replayed_share": round(replayed / max(len(notes), 1), 2), "repeated_bars": repeated, "replayed_bars": replayed_bars, "twin_bars": len(twins),
                      "figure_cubes": fig_cubes, "doubles_from": dbl_from, "hits_chosen": len(chosen),
                      "hits_placed": hits_placed, "hits_played": len({round(n.t, 3) for n in notes}),
                      "voice_arcs": sum(1 for x in followed if x["kind"] == "arc" and not x.get("lead")),
                      "lead_arcs": sum(1 for x in followed if x.get("lead")),
                      "voice_arc_runs": sum(1 for x in followed if x["kind"] == "arcrun"),
                      "prepared_doubles": prepped, "ends_on_final_hit": any(m.get("final") for m in chosen),
                      "music_stop_s": None if stop is None else round(stop, 2), "top_row_lowered": top_lowered,
                      "arm_crosses": arm_crossed, "crossed_doubles": sum(1 for g in _pairs_at(notes) if g[0].x > g[1].x),
                      "bars": len(plans), "bar_phase": bar}
    return lvl, pos_of
