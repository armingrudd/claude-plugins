"""Check the levels of a Beat Saber song (Standard and One Saber) against what human mappers do.

Usage:
    python check.py <song folder> [--levels Easy,Normal] [--no-audio] [--json]

(--levels names the difficulties as the files do, ExpertPlus, or as the game does, Expert+.)
Problems (exit code 1): notes outside the grid, two notes on one spot, a block drawn twice (a copy
in the file), notes inside walls, crossed hands on two-hand hits, missing files, levels out of time
with the music (a stretch or the whole level early or late; in levels made from the audio also blocks
with no sound under them or off the beat on a faint sound), and in generated levels every rule they
promise (flow: no hand cutting the same way again within 0.75 s, as the preview marks it; vision,
walls, arcs, bombs; in One Saber levels also no block hidden on screen behind a nearer one, view.py).
Warnings: numbers outside the usual range for that difficulty (density, spacing, flow breaks,
reaction time, notes not following the music), in generated levels two hands cutting opposite ways
in the top row (a figure's pose with one hand turned over; fix_cubes.py turns it back), and in
human-made levels the rules mappers break on purpose.
Notes (without --levels): each ladder, Standard and One Saber, where two levels are out of order or
about the same level as rated (ladder.py evens it).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import elements as E  # noqa: E402
import placement as PL  # noqa: E402
import timing as TM  # noqa: E402
from bsmap import (DIFF_RANK, DIFFS, arc_ends, bad_crosses, blocked_entry, default_njs, hands_clash, level_names, load_song,  # noqa: E402
                   mode_entry_window, opposite_cuts, two_hand_pairs, wall_hides, wall_index, wall_keeps_out)
from metrics import FLOW_RESET_S, flow_break_info, level_metrics, sharp_turns  # noqa: E402

STATS_PATH = Path(__file__).resolve().parent.parent / "references" / "corpus-stats.json"
VEC = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0), 4: (-1, 1), 5: (1, 1), 6: (-1, -1), 7: (1, -1)}
# stretches of 2 s or more with no blocks while the music plays on, a minute: human maps leave some
# (half of 116 levels of 49 human custom maps leave one or more on Easy and Normal, a third on
# Expert); a level leaving more than 9 in 10 of them is noted (their 90th percentile)
EMPTY_PER_MIN = {"Easy": 0.88, "Normal": 1.33, "Hard": 0.82, "Expert": 0.58, "ExpertPlus": 0.52}


def timing_findings(song, lvl, music, grid, audio_timed: bool) -> dict:
    """Off-time blocks (levels made from the audio only) and drift (any level): see timing.py."""
    times = TM.cut_times(lvl.notes)
    off = TM.off_time(times, music, grid, TM.spb_of(song), TM.arc_tail_times(lvl)) if audio_timed else []
    return {"off_time": off, "drift": TM.drift(times, music, grid), "grid_trusted": grid.trusted}


def timing_messages(tf: dict) -> list[str]:
    out = []
    silent = [o for o in tf["off_time"] if o["kind"] == "silent"]
    offbeat = [o for o in tf["off_time"] if o["kind"] == "offbeat"]
    if silent:
        out.append(f"{len(silent)} blocks with no sound under them (e.g. at {silent[0]['t']:.1f} s); fix_timing.py moves "
                   "each onto a sound in time, or takes it out, where that adds no other problem")
    if offbeat:
        out.append(f"{len(offbeat)} blocks off the beat on a faint sound (e.g. at {offbeat[0]['t']:.1f} s); fix_timing.py "
                   "moves each onto a sound in time, or takes it out, where that adds no other problem")
    dr = tf["drift"]
    if dr["whole"] is not None:
        out.append(f"the whole level is {TM.describe_lag(dr['whole'])} against the music (both timing measures agree); "
                   "fix_timing.py re-times it")
    for s in dr["stretches"]:
        out.append(f"blocks {TM.describe_lag(s['lag'])} from {TM.mmss(s['t0'])} to {TM.mmss(s['t1'])} against the rest "
                   "of the level (both timing measures agree); fix_timing.py re-times them")
    return out


def check_level(song, lvl, stats, audio, music=None, grid=None, audio_timed: bool | None = None, blades=None,
                duration: float | None = None) -> dict:
    """One level's problems and warnings. With `audio` (or `music` and `grid`), its timing against
    the music too: `audio_timed` says whether its blocks were placed from the audio (a level made by
    create_song.py, not thinned from a human level); by default every generated level is. With
    `blades` (sabers.level_blades), its bombs against the sabers' paths as the preview moves them. With
    `duration` (the song's length in seconds), how long it goes on after the level's last object."""
    m = level_metrics(song, lvl, audio)
    d = lvl.difficulty
    st = stats["difficulty"].get(d, {})
    problems, warnings = [], []
    strict = problems if lvl.strict else warnings          # (the rules generated levels promise; --strict: every level)
    also = "" if lvl.generated else " --strict"             # (the fixer's flag for a level the plugin did not make)

    for n in lvl.notes:
        if not (0 <= n.x <= 3 and 0 <= n.y <= 2):
            problems.append(f"note outside the grid at beat {n.b:.2f}")
            break
    copies: dict = {}
    for n in lvl.notes:
        k5 = (round(n.b, 3), n.c, n.x, n.y, n.d)
        copies[k5] = copies.get(k5, 0) + 1
    twice = sum(v - 1 for v in copies.values())
    if twice:
        problems.append(f"{twice} blocks drawn twice (the same moment, spot, colour and direction; "
                        f"fix_cubes.py takes the copies out)")
    seen = {}
    for n in lvl.notes:
        k = (n.x, n.y)
        if k in seen and abs(seen[k][0] - n.t) < 0.02 and seen[k][1] != (round(n.b, 3), n.c, n.d):  # (a copy: above)
            problems.append(f"two notes on the same spot at beat {n.b:.2f}")
            break
        seen[k] = (n.t, (round(n.b, 3), n.c, n.d))
    hit_bombs = sum(1 for b in lvl.bombs if any(abs(n.t - b.t) < 0.15 and n.x == b.x and n.y == b.y for n in lvl.notes))
    if hit_bombs:
        problems.append(f"{hit_bombs} bombs on the same spot as a note")
    near = sum(1 for b in lvl.bombs if any(abs(n.t - b.t) < 0.1 and max(abs(n.x - b.x), abs(n.y - b.y)) <= 1 for n in lvl.notes))
    if near and lvl.strict:
        warnings.append(f"{near} bombs right next to a note (hard to avoid)")
    # a wall right beside a block on the side its swing comes from (the saber would go through it). Each
    # block against the walls near it only, here and below (bsmap.WallIndex: the same blocks found; until
    # 1.9.1 every wall was tested against every block, tens of seconds for a level's wall art)
    walls_at = wall_index(lvl.walls)
    wb = [p for n in lvl.notes for p in E.wall_entry_blocks([n], walls_at.near(n.t))]
    if wb:
        strict.append(f"{len(wb)} blocks with a wall on the side their swing comes from (e.g. at {wb[0][0].t:.1f} s)")
    # two hands side by side swinging into each other (the sabers collide), or both swinging inward
    # at heights where they meet (a handclap; one high and one low, two rows apart, pass each other);
    # crossed hands cutting apart are left to the crossed-arms rule below (bsmap.hands_clash, as the
    # preview marks them; until 1.9.1 counted here too, an official cross among them)
    pairs = two_hand_pairs(lvl.notes)
    clash = sum(1 for r, b in pairs if hands_clash(r, b))
    if clash:
        strict.append(f"{clash} two-hand hits side by side swinging into each other")
    # two hands cutting opposite ways in the top row (one up, the other down): a dance's pose with
    # both arms thrown up, one of them turned over. Human maps do it in about 1 of 200 two-hand hits;
    # levels generated before 1.5.3 have it where a hand came into a figure on the other swing, or
    # where the flow was mended after a part played again by turning one hand's blocks over;
    # fix_cubes.py (pass 11) turns them back
    if lvl.strict:
        opp_top = sum(1 for r, b in pairs if r.y == 2 and b.y == 2 and opposite_cuts(r.d, b.d))
        if opp_top:
            warnings.append(f"{opp_top} two-hand hits cutting opposite ways in the top row (one hand up, the other down: "
                            f"human maps do that in about 1 of 200 two-hand hits; in a level generated before 1.5.3, "
                            f"mostly a pose with one hand turned over: a figure come into out of step, or a part "
                            f"played again; fix_cubes.py{also} turns them back)")
    # multi-note hits (one hand's blocks at one moment, cut by one swing: multihits.py): the
    # mapping wiki's stacks, windows and towers run along the cut and point one way; side by side
    # across the cut is hitbox abuse, arrows pointing different ways an awkward curve, a dot beside
    # an arrow visual clutter; none on Easy, stacks of two at most on Normal and Hard, no tower right
    # after another. Sliders (blocks a hair apart, cut in one swing) keep the ranking criteria's
    # rules: an arrow first, then dots; one spacing; at most one bend, of at most 45 degrees
    import multihits as MH
    hits = [(g, MH.shape(g)) for g in MH.groups(lvl.notes)]
    for kind, what in (("across", "with blocks side by side across their cut (hitbox abuse)"),
                       ("awkward", "whose arrows point different ways (an awkward curve)")):
        bad = [g for g, k in hits if k == kind]
        if bad:
            strict.append(f"{len(bad)} hits of one hand {what}, e.g. at {bad[0][0].t:.1f} s")
    odd = [g for g, k in hits if k in ("scattered", "along")]
    if odd:
        warnings.append(f"{len(odd)} hits of one hand whose blocks are not a stack, window or tower "
                        f"(not in one line along the cut, or longer), e.g. at {odd[0][0].t:.1f} s")
    clut = [g for g, _ in hits if MH.clutter(g)]
    if clut:
        warnings.append(f"{len(clut)} hits with a dot beside an arrow (visual clutter: make both arrows), e.g. at {clut[0][0].t:.1f} s")
    runs = MH.sliders(lvl.notes, song.bpm)
    big = [g for g, k in hits if len(g) >= 3 or k == "window"] + [r for r in runs if sum(len(m) for m in r) >= 3]
    if d == "Easy" and (hits or runs):
        strict.append(f"{len(hits) + len(runs)} multi-note hits or sliders on Easy (the mapping wiki: none on Easy)")
    elif d in ("Normal", "Hard") and big:
        strict.append(f"{len(big)} windows, towers or hits of three blocks or more on {d} (the mapping wiki: stacks and "
                      f"sliders two blocks long at most), e.g. at {min(n.t for x in big[0] for n in (x if isinstance(x, list) else [x])):.1f} s")
    towers = sorted(g[0].t for g, k in hits if len(g) >= 3 and k in ("tower", "along"))
    close = sum(1 for x, y in zip(towers, towers[1:]) if y - x < MH.TOWER_GAP_S / 2)
    if close:
        warnings.append(f"{close} towers right after another (excessive towers: big, tiring swings)")
    faulty = [(r, f) for r in runs for f in [MH.slider_faults(r, song.bpm)] if f]
    if faulty:
        strict.append(f"{len(faulty)} sliders breaking the ranking criteria's rules ({', '.join(sorted({x for _, f in faulty for x in f}))}), "
                      f"e.g. at {faulty[0][0][0][0].t:.1f} s")
    # NJS events (v4.1): within 25% of the base NJS, a smooth easing where blocks are in view, rises
    # spread out (the mapping wiki); ScoreSaber ranks a level only with one NJS throughout
    import njs_events as NE
    from bsmap import default_njs, half_jump_beats
    nev = NE.read(lvl.raw) if lvl.raw and str(lvl.version).startswith("4") else []
    if nev:
        base = lvl.njs if lvl.njs > 0.01 else default_njs(d)
        hj_s = half_jump_beats(song.bpm, base, lvl.offset) * 60.0 / song.bpm
        ev_s = [(song.beat_to_sec(b, lvl.bpm_changes), p_, e_, d_) for b, p_, e_, d_ in nev]
        for f in NE.faults(ev_s, base, hj_s, TM.cut_times(lvl.notes)):
            strict.append(f"NJS events: {f}")
        # (a level the plugin made eases its note speed on purpose, and its build report says so once)
        if not lvl.generated and any(abs(d_) > 1e-6 for _, p_, _, d_ in nev if not p_):
            warnings.append("NJS events change the note speed (ScoreSaber ranks only levels with one NJS throughout)")
    # arcs: a block in the way of the arc (on its curve, or crowding where it lands)
    ends = arc_ends(lvl.raw) if lvl.raw else []
    if ends:
        bad_arcs = len(E.blocked_arcs(lvl.notes, lvl.raw))
        if bad_arcs:
            strict.append(f"{bad_arcs} arcs with a block in their way (on the curve, or crowding where they land; "
                          f"fix_arcs.py{also} takes each out, its blocks staying)")
        # an arc that ends in the air (no block of its colour where it ends) reads as broken
        # (one that runs on into another arc of its colour, a ribbon of arcs, is fine)
        loose = [tb for hb, c, tb in ends if not any(abs(n.b - tb) < 2e-3 and n.c == c for n in lvl.notes)
                 and not any(c2 == c and abs(hb2 - tb) < 2e-3 for hb2, c2, _ in ends)]
        if loose:
            strict.append(f"{len(loose)} arcs that end with no block (e.g. at {song.beat_to_sec(loose[0], lvl.bpm_changes):.1f} s)"
                          + ("" if lvl.generated else "; fix_arcs.py ends each on a block or takes it out"))
    # a stretch with no blocks while the music plays on at about its usual loudness (quiet intros
    # and breaks may rest), more often than human maps leave one
    if audio is not None and len(lvl.notes) > 10:
        import numpy as np
        ts = sorted({n.t for n in lvl.notes})
        loud = 0.8 * float(np.median(audio.rms))
        empty = [(x, y) for x, y in zip(ts, ts[1:]) if y - x >= 2.0 and audio.loudness(x + 0.3, y - 0.3) >= loud]
        per_min = len(empty) / max(0.5, (ts[-1] - ts[0]) / 60.0)
        if empty and per_min > EMPTY_PER_MIN.get(d, 0.5):
            warnings.append(f"{len(empty)} stretches of 2 s or more with no blocks while the music plays on "
                            f"({per_min:.1f} a minute, more than human {d} maps leave; e.g. {empty[0][0]:.1f}-{empty[0][1]:.1f} s)")
    # a quick crossover: the other hand's block on this hand's side right after it
    cx = PL.crossovers(lvl.notes, PL.CROSS_S.get(d, 0.2))
    if cx:
        strict.append(f"{len(cx)} quick crossovers (arms crossing within {PL.CROSS_S.get(d, 0.2):.2f} s, e.g. at {cx[0][1].t:.1f} s)")
    # an arc from a block to one that swings the same way (down, then down): the saber must come
    # back along the arc with nothing to cut
    sw = E.same_way_arcs(lvl.notes, [{"b": hb, "c": c, "tb": tb} for hb, c, tb in ends])
    if sw:
        strict.append(f"{len(sw)} arcs whose two blocks swing the same way (e.g. at {song.beat_to_sec(sw[0]['b'], lvl.bpm_changes):.1f} s)")
    # a bomb in the middle or top row where a hand reaches up for a block in that row a lane from
    # it, up to 1.2 s later
    reach = E.bombs_in_reach(lvl.notes, lvl.bombs)
    if reach:
        strict.append(f"{len(reach)} bombs where a hand reaches for its next block (e.g. at {reach[0][0].t:.1f} s)")
    # a bomb on a saber's path, as the preview moves the sabers (sabers.py): a generated bomb keeps
    # 0.4 m from where the blades swing (wind-up, cut, follow-through, waiting between); in a
    # human-made level, a bomb the sabers cannot get around even dodging (a block cut right there)
    if blades is not None and lvl.bombs:
        import sabers as SB
        bp = SB.bomb_findings(blades, lvl.bombs, lvl.strict)
        if bp:
            strict.append(f"{len(bp)} bombs on a saber's path (e.g. at {bp[0][0].t:.1f} s, {bp[0][1]:.2f} m from the "
                          f"{'left' if bp[0][2] == 0 else 'right'} blade)" + (f"; fix_cubes.py{also} moves each off it or takes it out"
                                                                              if lvl.strict else " that the sabers cannot get around"))
    # a block right behind another on the same spot (hidden until late): one of the other colour, or
    # of its own colour straight in front of the eyes
    vb = PL.vision_blocks(lvl.notes, PL.VISION_S.get(d, 0.3))
    if vb:
        own = sum(1 for f, h in vb if f.c == h.c)
        strict.append(f"{len(vb)} blocks right behind another block on the same spot (hidden until late, e.g. at "
                      f"{vb[0][1].t:.1f} s" + (f"; {own} behind one of their own colour in front of the eyes)" if own else ")"))
    # One Saber: a block behind a nearer one for half its time on screen or more (the eye looks down
    # the lanes the one saber keeps to: view.py, the preview's own camera)
    red = sum(1 for n in lvl.notes if n.c == 0) if lvl.characteristic == "OneSaber" else 0
    if red:                                         # (One Saber turns the left saber off)
        problems.append(f"{red} red blocks in a One Saber level: the left saber is off, they cannot be cut")
    if lvl.characteristic == "OneSaber" and lvl.notes:
        import preview as PV
        import view as VW
        # (a v4.1 level's NJS events timed on the song's tempo map, exactly, as the page plays them; view.py's
        # own reading times them on the level's blocks, early or late between two blocks a tempo change apart)
        hv = VW.level_hidden(lvl, song.bpm, njs_ev=PV.njs_events_s(song, lvl))
        if hv:
            strict.append(f"{len(hv)} blocks hidden behind a nearer block for half their time on screen or more (e.g. at "
                          f"{hv[0][0].t:.1f} s)" + (f"; fix_cubes.py{also} moves them" if lvl.strict else ""))
    # a block on the side another block's swing enters from (blocks the swing); with one saber only a
    # block arriving with it (its next block is cut after it, as human One Saber levels play it)
    # (at the level's note speed as the game plays it: NJS 0 is the difficulty's default; until 1.9.1 the
    # window of note speed 0, the widest)
    njs = lvl.njs if lvl.njs > 0.01 else default_njs(d)
    blocked = len(blocked_entry(lvl.notes, mode_entry_window(lvl.characteristic, njs)))
    if blocked:
        strict.append(f"{blocked} blocks with another block on the side their swing enters from")
    # flow: a hand cutting (nearly) the same way again with no time to bring the saber back (a turn of
    # 90 degrees or more flows; a dot is the swing the flow needs, back the other way from the hand's cut before
    # it, straight or angled 45 degrees, either way 2 s after it, and near an arrow maybe cut in its swing), as the
    # preview marks it (metrics.flow_break_info).
    # Until 1.9.1 only the rates below judged the flow, though generated levels promise this rule
    # In a level the plugin did not make, a break around a mapper's dot is the mapper's style (warnings): human
    # maps use a dot as "cut it either way", and the rule's readings of a dot are the plugin's (1.9.2; until
    # 1.9.0 dots were not judged at all, in 1.9.1 such breaks were problems with --strict)
    fbi = flow_break_info(lvl.notes)
    fb = [(b["before"], b["swing"]) for b in fbi if lvl.generated or not b["dot"]]
    mapper_dot = [b for b in fbi if not lvl.generated and b["dot"]]
    if mapper_dot:
        warnings.append(f"{len(mapper_dot)} flow breaks around a mapper's dot (cut the same way again within "
                        f"{FLOW_RESET_S:g} s if the dot is cut back the other way; e.g. at {mapper_dot[0]['swing'][0].t:.1f} s): "
                        f"the mapper's style, a dot cut either way")
    if fb:
        strict.append(f"{len(fb)} flow breaks (a hand cutting the same way again, less than 90 degrees from its cut "
                      f"before, within {FLOW_RESET_S:g} s: no time to reset; e.g. at {fb[0][1][0].t:.1f} s); "
                      f"fix_cubes.py{also} turns them")
    # sharp turns: one hand's next cut turning less than 135 degrees within 0.3 s (or < 90 within 1 s;
    # on Easy and Normal a hand that rested 0.8 or 0.9 s may cut any way: as human Easy maps play
    # 85% of their same-way cuts, placement.reset_window)
    # (a dot the swing the flow needs and an angle not judged, as in the flow rule: metrics.sharp_turns)
    reset_s = PL.reset_window(d) if d in PL.RESET_S else 1.0
    sharp = sharp_turns(lvl.notes, reset_s)
    if sharp:
        rate = 100 * sharp / max(len(lvl.notes), 1)
        if rate > 2:
            warnings.append(f"{sharp} sharp turns ({rate:.1f} per 100 notes; one hand turning less than 90 degrees between cuts within {reset_s:g} s)")
    # notes hidden right behind a wall (in its lanes up to ~1 s after it passes)
    hidden = sum(1 for n in lvl.notes if any(wall_hides(w, n) for w in walls_at.near(n.t)))
    if hidden:
        strict.append(f"{hidden} notes coming right after a wall in its lane (hidden behind it)")
    # blocks at eye height in the middle / top row on easy levels hide what comes next
    if d in ("Easy", "Normal") and lvl.notes:
        high = sum(n.y == 2 for n in lvl.notes) / len(lvl.notes)
        if high > (0.0 if d == "Easy" else 0.1):
            warnings.append(f"{high:.0%} of notes in the top row (hard to see past on {d})")
    # notes the player can't reach because of a wall: beyond a middle-lane wall, or above a crouch wall
    unreachable = sum(1 for n in lvl.notes if any(wall_keeps_out(w, n) for w in walls_at.near(n.t)))
    if unreachable:
        strict.append(f"{unreachable} notes behind a middle wall or above a crouch wall (hard or impossible to reach)")
    if m.get("notes_in_walls", 0):
        problems.append(f"{m['notes_in_walls']} notes inside walls")
    # walls the map format and the ranking criteria rule out: a negative length, width or height (fake
    # and fast walls), a wall the player must dodge that is gone in under 15 ms, and a wall over both
    # middle lanes too low to crouch under (it forces the player out to an outer lane: "never OK")
    import music_walls as MW
    from bsmap import wall_covers
    odd = [w for w in lvl.walls if w.d < 0 or w.w < 0 or w.h < 0]
    if odd:
        strict.append(f"{len(odd)} walls with a negative length, width or height (e.g. at {odd[0].t:.1f} s)")
    thin = [w for w in lvl.walls if w.w > 0 and w.h > 0 and 0 <= w.t_end - w.t < 0.015 and MW._moving(w)]
    if thin:
        strict.append(f"{len(thin)} walls to dodge that last under 15 ms (e.g. at {thin[0].t:.1f} s)")
    dash = [w for w in lvl.walls if w.d > 0 and w.w > 0 and w.h > 0 and wall_covers(w, 1, 1) and wall_covers(w, 2, 1)]
    if dash:
        strict.append(f"{len(dash)} walls over both middle lanes, too low to crouch under (e.g. at {dash[0].t:.1f} s)")
    # the ranking criteria's other hard limits: an arrow at one of its eight directions (an angle offset
    # only on a dot, in steps of 45 degrees), bombs on one spot 20 ms apart at least, five arcs at most
    # going at once for one hand, at least 1.5 s before the first thing to hit or dodge (the mapping
    # wiki plans about 2 s: no hot start) and more than 2 s after the last one before the song ends (the
    # wiki plans 3-4 s; official levels: 3.2 s typically, 18% of them under 2 s, so a note)
    turned = [n for n in lvl.notes if (n.a % 45 if n.d == 8 else n.a)]
    if turned:
        strict.append(f"{len(turned)} blocks turned off their direction (an arrow's angle offset must be 0, a dot's a "
                      f"multiple of 45), e.g. at {turned[0].t:.1f} s")
    last_at: dict = {}
    stacked = 0
    for b in sorted(lvl.bombs, key=lambda b: b.t):
        stacked += (b.x, b.y) in last_at and b.t - last_at[(b.x, b.y)] < E.BOMB_STACK_S
        last_at[(b.x, b.y)] = b.t
    if stacked:
        strict.append(f"{stacked} bombs less than 20 ms after another on the same spot")
    for c, hand in ((0, "left"), (1, "right")):
        going = most = 0
        for _, step in sorted([(hb, 1) for hb, c_, tb in ends if c_ == c] + [(tb, -1) for hb, c_, tb in ends if c_ == c]):
            going += step
            most = max(most, going)
        if most > 5:
            strict.append(f"{most} arcs going at once for the {hand} hand (the ranking criteria: five at most)")
    acts = ([(n.t, n.t) for n in lvl.notes] + [(b.t, b.t) for b in lvl.bombs]
            + [(w.t, w.t_end) for w in lvl.walls if MW._moving(w)])
    if acts:
        first, last = min(a_ for a_, _ in acts), max(e_ for _, e_ in acts)
        if first < 1.5:
            strict.append(f"the first thing to hit or dodge comes {first:.2f} s in (a hot start: the ranking criteria "
                          f"ask 1.5 s at least, the mapping wiki plans about 2 s)")
        outside = sum(1 for a_, _ in acts if a_ < 0 or (duration and a_ > duration))
        if outside:
            strict.append(f"{outside} objects before the song starts or after its audio ends (BeatSaver rejects such a map)")
        if duration and duration - last <= 2.0:
            warnings.append(f"the song ends {duration - last:.1f} s after the last thing to hit or dodge (the ranking "
                            f"criteria ask more than 2 s; the mapping wiki plans about 3-4 s)")
    # crossed arms: official maps cross them on Hard and up in a few shapes (bsmap.arm_cross), next to
    # never on Easy and Normal
    odd_cross = m.get("crossed_doubles", 0) if d in ("Easy", "Normal") else m.get("odd_crossed_doubles", 0)
    if odd_cross:
        strict.append(f"{odd_cross} two-hand hits with crossed hands (red right of blue)"
                      + ("" if d in ("Easy", "Normal") else " in a shape official maps never cross (swinging into each other or twisted)"))
    # a cross official maps play, but too quick for the lanes the hands travel (or, in a generated level, which
    # crosses neighbouring lanes only, wider): bsmap.cross_fault (until 1.9.3 not looked at)
    if d not in ("Easy", "Normal"):
        bx = bad_crosses(lvl.notes, wide=lvl.generated)
        if bx:
            rushed = sum(1 for _, _, why in bx if why == "rushed")
            strict.append(f"{len(bx)} crossed two-hand hits: " + " and ".join(
                p for p in ((f"{rushed} too quick for the lanes the hands cross" if rushed else ""),
                            (f"{len(bx) - rushed} wider than neighbouring lanes" if len(bx) > rushed else "")) if p)
                          + f" (e.g. at {bx[0][0].t:.1f} s)")

    # timing against the music: off-time blocks (levels made from the audio) and drift (any level)
    tf = None
    if music is None and audio is not None:
        music = TM.music_for(audio)
    if music is not None and lvl.notes:
        grid = grid if grid is not None else TM.grid_of(music, song.bpm)
        tf = timing_findings(song, lvl, music, grid, lvl.generated if audio_timed is None else audio_timed)
        problems.extend(timing_messages(tf))

    feel = []                                       # (one measure off the usual range for the level's name)

    def rng(key, label, lo="p10", hi="p90", fmt="{:.2f}", higher_is_harder=True):
        v = m.get(key)
        r = st.get(key)
        if v is None or not r:
            return
        if v > r[hi]:
            feel.append(f"{label} {fmt.format(v)} is above the usual {d} range ({fmt.format(r[lo])}-{fmt.format(r[hi])})"
                        + (" -> feels harder" if higher_is_harder else ""))
        elif v < r[lo]:
            feel.append(f"{label} {fmt.format(v)} is below the usual {d} range ({fmt.format(r[lo])}-{fmt.format(r[hi])})"
                        + (" -> feels easier" if higher_is_harder else ""))

    one = lvl.characteristic == "OneSaber"          # (one saber: the two-hand maps' density is no measure)
    if not one:
        rng("sps", "swings per second")
        rng("peak_sps_4s", "busiest 4 s (swings/s)")
    rng("reaction_ms", "reaction time (ms)", fmt="{:.0f}", higher_is_harder=False)
    v, r = m.get("hand_gap_p5_s"), st.get("hand_gap_p5_s")
    if v is not None and r and v < r["p10"]:
        warnings.append(f"fastest same-hand gaps {v:.2f}s are tighter than usual for {d} (>= {r['p10']:.2f}s)")
    v, r = m.get("parity_breaks_per100"), st.get("parity_breaks_per100")
    if v is not None and r and v > max(r["p75"], 2.0):
        warnings.append(f"{v:.1f} flow breaks per 100 swings (same hand swinging the same way twice; usual {d} <= {r['p75']:.1f})")
    v, r = m.get("onset_hit_frac"), st.get("onset_hit_frac")
    if v is not None and r and v < r["p10"]:
        warnings.append(f"only {v:.0%} of swings land on a sound in the music (usual {d} >= {r['p10']:.0%})")

    # which difficulty does it feel like?
    sps = m.get("sps")
    feels = None
    if sps and not one:
        feels = min((dd for dd in DIFFS if dd in stats["difficulty"]),
                    key=lambda dd: abs(stats["difficulty"][dd]["sps"]["median"] - sps))
        if feels != d:
            feel.append(f"by density it feels like {feels}")
    # the rating weighs every measure at once (difficulty.py): a measure off the usual range for the
    # level's name (a slow song's Expert+ has fewer swings, and is faster) is no note while the
    # rating reads the level as its name; where it reads it as another difficulty, those measures
    # say why, in one note with the rating (`feel`: each of them, as check.py listed them before 1.7.1)
    import difficulty
    rated = difficulty.score(m) if lvl.notes else None
    plays = difficulty.label_for(rated) if rated is not None else None
    feel_note = None
    if feel and plays is None:
        warnings.extend(feel)
    elif feel and plays != d:
        feel_note = f"rated {rated:.2f}: it plays like {plays}, as " + "; ".join(feel)
        warnings.append(feel_note)
    out = {"difficulty": d, "characteristic": lvl.characteristic, "file": lvl.filename, "notes": len(lvl.notes), "metrics": m,
           "feels_like": feels, "rated": None if rated is None else round(rated, 2), "plays_like": plays,
           "problems": problems, "warnings": warnings, "feel": feel, "feel_note": feel_note}
    if tf is not None:
        out["timing"] = tf
    return out


QUIET_TAIL_NOTE_S = 3.0  # a song that ends this long after its music is last heard and its last object: a note


def tail_notes(song) -> list[str]:
    """A note when the song's audio goes on long after its music is last heard (create_song.heard_end)
    and its last object ends: a quiet tail the player waits through (upgrade_song.py --tail cuts it)."""
    import soundfile as sf
    from bsmap import object_end
    from create_song import heard_end
    try:
        y, sr = sf.read(str(song.folder / song.song_file), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001  (an audio file soundfile cannot read: the other checks say so)
        return []
    heard = heard_end(y, sr)
    if heard is None or song.song_offset:           # (a song with a time offset: upgrade_song.py leaves its tail too)
        return []
    last = object_end(song)
    after = len(y) / sr - max(heard, last or 0.0)
    if after <= QUIET_TAIL_NOTE_S:
        return []
    return [f"the song ends {after:.1f} s after its music is last heard" + ("" if last is None else " and its last object ends")
            + ": a quiet tail to wait through (upgrade_song.py --tail cuts it, as the game's own songs end)"]


ROTATING_MODES = ("360Degree", "90Degree")
ROTATING_ONLY_ENVS = {"GlassDesertEnvironment": "Glass Desert"}   # the mapping wiki: the 360° environment, for these modes only


def level_environments(info: dict) -> list[tuple[str, str, str | None]]:
    """(characteristic, difficulty, environment name) of every level an Info.dat (v2 or v4) lists: a
    level's own environment index, else the song's environment (for 360° and 90° levels the song's
    all-directions one)."""
    out = []
    if str(info.get("version", "")).startswith("4"):
        names = info.get("environmentNames") or []
        for e in info.get("difficultyBeatmaps", []):
            i = e.get("environmentNameIdx", 0)
            out.append((e.get("characteristic", ""), e.get("difficulty", ""),
                        names[i] if isinstance(i, int) and 0 <= i < len(names) else None))
        return out
    names = info.get("_environmentNames") or []
    for s in info.get("_difficultyBeatmapSets", []):
        ch = s.get("_beatmapCharacteristicName", "")
        song_env = info.get("_allDirectionsEnvironmentName") if ch in ROTATING_MODES else info.get("_environmentName")
        for b in s.get("_difficultyBeatmaps", []):
            i = b.get("_environmentNameIdx")
            out.append((ch, b.get("_difficulty", ""), names[i] if isinstance(i, int) and 0 <= i < len(names) else song_env))
    return out


def look_findings(song) -> tuple[list[str], list[str]]:
    """(problems, notes) about the song's look by the mapping wiki: Glass Desert, the one 360°
    environment, is for 360° and 90° levels only (on any other level a problem where every level
    that has it is generated, the plugin's own choice; in a mapper's song a note); the cover is a
    PNG or JPEG, square, at least 256 px and best no more than 512 px (a note)."""
    import cover_art
    problems, notes = [], []
    generated = {(lv.characteristic, lv.difficulty): lv.generated for lv in song.levels}
    wrong: dict[str, list[tuple[str, str]]] = {}
    for ch, diff, env in level_environments(song.info):
        if env in ROTATING_ONLY_ENVS and ch not in ROTATING_MODES:
            wrong.setdefault(env, []).append((ch, diff))
    for env, levels in wrong.items():
        shown = ", ".join(d if c == "Standard" else f"{c} {d}" for c, d in levels)
        (problems if all(generated.get(k, False) for k in levels) else notes).append(
            f"{ROTATING_ONLY_ENVS[env]} ({env}) is set for {shown}: it is the 360° environment, for 360° and 90° "
            "levels only (mapping wiki); these levels want another environment and lights made for it")
    name = song.info.get("_coverImageFilename") or song.info.get("coverImageFilename")
    path = song.folder / name if name else None
    if path is None or not path.is_file():
        notes.append(f"the cover image {name or '(none named in Info.dat)'} is missing: a map has a cover (mapping wiki)")
    else:
        size = cover_art.image_size(path.read_bytes())
        lacks = cover_art.cover_notes(size) if size else ["not a PNG or JPEG"]
        if lacks:
            notes.append(f"the cover is {' and '.join(lacks)}: the mapping wiki wants a square cover of "
                         f"{cover_art.COVER_MIN}-{cover_art.COVER_MAX} px (upgrade_song.py --cover fits it, with Pillow)")
    return problems, notes


LONG_INTRO_S = 10.0   # an intro this long with nothing to do: the mapping wiki recommends trimming it


def info_texts(song) -> list[tuple[str, str]]:
    """(what, text) for the names the game shows: the title, subtitle, artist and the mappers and lighters."""
    i = song.info
    if song.info_version.startswith("4"):
        s_ = i.get("song") or {}
        out = [("title", s_.get("title")), ("subtitle", s_.get("subTitle")), ("artist", s_.get("author"))]
        for e in i.get("difficultyBeatmaps") or []:
            au = e.get("beatmapAuthors") or {}
            out += [("mapper", m) for m in au.get("mappers") or []] + [("lighter", m) for m in au.get("lighters") or []]
    else:
        out = [("title", i.get("_songName")), ("subtitle", i.get("_songSubName")), ("artist", i.get("_songAuthorName")),
               ("mapper", i.get("_levelAuthorName"))]
    return list(dict.fromkeys((w, t) for w, t in out if isinstance(t, str) and t.strip()))


def intro_note(levels) -> str | None:
    """A note when even the levels' first thing to hit or dodge comes after a long intro (LONG_INTRO_S):
    the mapping wiki recommends trimming a long, uneventful intro so the first blocks come within about
    8 s. The plugin never cuts a song's music on its own: the user decides."""
    import music_walls as MW
    firsts = [min([n.t for n in lv.notes] + [b.t for b in lv.bombs] + [w.t for w in lv.walls if MW._moving(w)])
              for lv in levels if lv.notes]
    if not firsts or min(firsts) <= LONG_INTRO_S:
        return None
    return (f"the first thing to hit or dodge comes {min(firsts):.1f} s in: a long intro to wait through (the mapping "
            "wiki recommends trimming an uneventful intro so the first blocks come within about 8 s; no script here "
            "cuts the music: tell the user, it is their call)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--levels")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="hold mappers' and official levels to the rules the plugin keeps for its own levels (problems, not warnings)")
    args = ap.parse_args(argv)
    try:                                                # ("Expert+" as the game names it, or ExpertPlus)
        wanted = set(level_names(args.levels)) if args.levels else None
    except ValueError as e:
        ap.error(str(e))
    import bsmap
    bsmap.STRICT_ALL = bool(args.strict)                # (each run its own: never left on for a later one)
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    song = load_song(args.song)
    audio = music = None
    if not args.no_audio and song.song_file and (song.folder / song.song_file).exists():
        import audio as audio_mod
        audio = audio_mod.analyze(song.folder / song.song_file)
        music = TM.music_of(song.folder / song.song_file, mix=audio)
        if music is not None:
            TM.grid_of(music, song.bpm)          # (the beat first, on the mix's own sounds as the build tracked it:
            # with the voice's and the parts' among them a studio band's song was taken for none, and the beat
            # of its drops stayed where the tracker had it, 65 ms late, every block there judged off the beat)
            audio.onsets = music.onsets          # (a block on a sung syllable the mix buries lands on a sound)

    results, info_problems = [], []
    if song.song_file and not (song.folder / song.song_file).exists():
        info_problems.append(f"audio file {song.song_file} is missing")
    v4_entries = song.info.get("difficultyBeatmaps", []) if song.info_version.startswith("4") else []
    for mode in dict.fromkeys(e.get("characteristic") for e in v4_entries):
        ranks = [DIFF_RANK.get(e.get("difficulty"), 0) for e in v4_entries if e.get("characteristic") == mode]
        if ranks != sorted(ranks):
            info_problems.append(f"{mode} difficulties are not in order in Info.dat")
    for e in v4_entries:
        for key in ("beatmapDataFilename", "lightshowDataFilename"):
            if not isinstance(e.get(key), str) or not e[key].strip() or not (song.folder / e[key]).is_file():
                info_problems.append(f"{e.get('difficulty')}: missing {key} {e.get(key) or ''}".rstrip())
    for s in song.info.get("_difficultyBeatmapSets", []):
        ranks = [b.get("_difficultyRank", 0) for b in s.get("_difficultyBeatmaps", [])]
        if ranks != sorted(ranks):
            info_problems.append(f"{s.get('_beatmapCharacteristicName')} difficulties are not in order in Info.dat")
        for b in s.get("_difficultyBeatmaps", []):
            # (an entry naming no file too, as for v4 entries; until 1.9.1 its name, empty, named the song folder)
            fn = b.get("_beatmapFilename")
            if not isinstance(fn, str) or not fn.strip() or not (song.folder / fn).is_file():
                info_problems.append(f"{b.get('_difficulty')}: missing level file {fn or ''}".rstrip())
    look_problems, song_notes = look_findings(song)
    info_problems += look_problems
    if wanted:
        song_notes = []                                     # (all levels only, as the audio notes)
    audio_notes = tail_notes(song) if audio is not None and not wanted else []
    long_intro = intro_note([lv for lv in song.levels if lv.characteristic == "Standard"]) if not wanted else None
    if long_intro:
        audio_notes.append(long_intro)
    grid = TM.grid_of(music, song.bpm) if music is not None else None
    ht = TM.human_timed(song.levels) if music is not None else set()
    import sabers as SB
    onset = SB.song_onset(song) if audio is not None else None      # (the swings' strength, as the preview hears it)
    duration = SB.song_duration(song)
    audio_len = None                                # (the audio's own length: the outro after the last object)
    if song.song_file and not song.song_offset:
        try:
            import soundfile as sf
            audio_len = sf.info(str(song.folder / song.song_file)).duration
        except Exception:  # noqa: BLE001  (a missing or unreadable file: the other checks say so)
            audio_len = None
    placed = False                                  # (the easiest level built from the audio: where its blocks sit)
    for lvl in sorted(song.levels, key=lambda lv: (lv.characteristic != "Standard", DIFF_RANK.get(lv.difficulty, 0))):
        if lvl.characteristic not in ("Standard", "OneSaber") or (wanted and lvl.difficulty not in wanted):
            continue
        blades = SB.level_blades(song, lvl, onset, duration) if lvl.bombs and lvl.notes else None
        results.append(check_level(song, lvl, stats, audio, music, grid,
                                   audio_timed=lvl.generated and id(lvl) not in ht, blades=blades, duration=audio_len))
        if grid is not None and not placed and lvl.characteristic == "Standard" and lvl.generated \
                and id(lvl) not in ht and lvl.notes:
            placed = True
            off = TM.off_place(TM.cut_times(lvl.notes), grid)
            if off:
                results[-1]["problems"].append(off)

    # each mode's ladder: every level a step (ladder.MIN_STEP) above the one below it, as rated
    # (One Saber levels without the crossover share: one saber cannot cross)
    import difficulty
    from ladder import MIN_STEP
    ladder_notes = []
    for mode, shown in (("Standard", ""), ("OneSaber", "One Saber ")) if not wanted else ():   # (all levels only)
        rated = sorted((DIFF_RANK.get(r["difficulty"], 0), r["difficulty"], difficulty.score(r["metrics"]) or 0.0)
                       for r in results if r.get("characteristic", "Standard") == mode and r["notes"] >= 2)
        for (_, lo, rlo), (_, hi, rhi) in zip(rated, rated[1:]):
            if rhi - rlo < MIN_STEP:
                ladder_notes.append(f"{shown}{lo} ({rlo:.2f}) and {hi} ({rhi:.2f}) are "
                                    f"{'out of order' if rhi < rlo else 'about the same level'}: ladder.py evens the ladder")
    # each mode's note speeds: in the difficulty's range and a step faster than the level below
    # (bsmap.NJS_RANGE): a level the plugin made out of them is a problem, a mapper's or an official one a note
    for mode in (dict.fromkeys(lv.characteristic for lv in song.levels) if not wanted else ()):
        lvs = sorted((lv for lv in song.levels if lv.characteristic == mode), key=lambda lv: DIFF_RANK.get(lv.difficulty, 0))
        for i, why in bsmap.speed_faults([(lv.difficulty, lv.njs) for lv in lvs]):
            lv = lvs[i]
            r = next((r for r in results if r["difficulty"] == lv.difficulty
                      and r.get("characteristic", "Standard") == mode), None)
            if lv.generated and r is not None:
                r["problems"].append(f"{why} (fix_speed.py)")
            else:
                ladder_notes.append(f"{'' if mode == 'Standard' else mode + ' '}{lv.difficulty}: {why} "
                                    "(fix_speed.py --all-levels)")
    # the song's names as the song list shows them: a letter the game's font has not is a "?" there
    if not wanted:
        for what, text in info_texts(song):
            gone = bsmap.undrawn(text)
            if gone:
                song_notes.append(f"the song list shows \"?\" for {gone} in the {what} ({text}): write it in Latin letters "
                                  f"in Info.dat (bsmap.game_text: {bsmap.game_text(text)})")
    bad = bool(info_problems) or any(r["problems"] for r in results)
    if args.json:
        print(json.dumps({"song": song.folder.name, "shift_s": bsmap.audio_shift(song.folder),
                          "info_problems": info_problems, "ladder_notes": ladder_notes,
                          "audio_notes": audio_notes, "song_notes": song_notes, "levels": results}, indent=1, default=str))
    else:
        print(f"{song.folder.name}  (audio {'used' if audio else 'not used'}"
              + (", voice separated" if music is not None and music.voice is not None else "") + ")")
        if bsmap.shift_note(song.folder):
            print(f"  ({bsmap.shift_note(song.folder)})")
        for p in info_problems:
            print(f"  PROBLEM: {p}")
        for p in ladder_notes + audio_notes + song_notes:
            print(f"  note: {p}")
        for r in results:
            m = r["metrics"]
            name = r["difficulty"] if r.get("characteristic", "Standard") == "Standard" else f"{r['difficulty']} (One Saber)"
            print(f"\n  {name:10} {r['notes']:4} notes  " + (f"rated {r['rated']:.2f}  " if r.get("rated") is not None else "")
                  + f"{m.get('sps', 0):.2f} swings/s  reaction {m.get('reaction_ms', 0):.0f} ms  NJS {m.get('njs', 0)}  "
                  + (f"on-beat-with-music {m['onset_hit_frac']:.0%}" if 'onset_hit_frac' in m else ""))
            for p in r["problems"]:
                print(f"    PROBLEM: {p}")
            for w in r["warnings"]:
                print(f"    note: {w}")
            if not r["problems"] and not r["warnings"]:
                print("    ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
