"""Put another recording of the same song under a custom song: the player's own copy of the
track (a different rip, master or edit), and move every level onto it.

Usage:
    python swap_audio.py "<song folder>" "<audio file>" [--dry-run] [--no-fill]
    python swap_audio.py "<song folder>" --undo      # put the old audio and levels back
    python swap_audio.py "<song folder>" --finish    # delete the old audio for good
    python swap_audio.py "<song folder>" --refill 96.6-194.2   # make the filled parts again
    python swap_audio.py "<song folder>" "<audio file>" --remake   # not the same recording: new levels
    python swap_audio.py "<song folder>" --retempo [BPM]  # exact BPM, nothing moves (measured if not given)
    python swap_audio.py "<song folder>" --retempo --undo [--force]   # put back what --retempo changed (--refill too)
    python swap_audio.py "<song folder>" --lead-in [--dry-run] [--no-fill]   # silence before the music; every level moves
    python swap_audio.py "<song folder>" "<audio file>" --lead-in    # the same, the new audio made from that copy

What it does:
  1. Lines up the old recording with the new one part by part (audio.align_pieces), so a
     different edit works: a radio edit against the album version, a longer intro, a cut
     verse, a shifted start. Refuses a recording that is not the same song.
  2. Moves every object of every level (all modes, lights included) to the moment it belongs
     to in the new recording. What the new recording does not contain is dropped.
  3. Parts of the new recording the old one never had (e.g. the full version of a short edit)
     are filled from the audio-only generator at each Standard level's difficulty, with the
     song's own moves and beat grid, a second of rest at each join so the hands can reset,
     and lights in the song's style (--no-fill to leave them empty). Other modes (One Saber,
     360, Lightshow) get only the lights there.
  4. Writes the new audio as song.egg (Ogg Vorbis) and points Info.dat (and, for v4,
     AudioData.dat) at it.

--lead-in gives a song that already has levels the start a new song gets (create_song.py): when
its music starts at once, silence is added before it so it starts about 2 s in (in whole beats);
a much longer silence at the start, or at the end, is cut (never into a level's objects). Every
object of every level, the lights, the song's lyrics and moves files and a Cinema video's offset
move by exactly as much, and the voice separated from the old audio moves with it. The levels this plugin
generated (made while the song had no lead-in, so they leave out the music's first seconds) then get
their opening from the audio, joined so the hands flow on; the rest of each stays as it was
(--no-fill leaves them). The mapper's levels only move. Given an audio file as well, the new audio
is made from it instead of from the song's own audio: another copy of the same recording and edit
(the file the song's audio was converted from, or a better rip), lined up to the sample and refused
when it is not one. So it is encoded once, from that file, not a second time from the song's audio.

The old audio and the old files wait in .bsmapper/audio-swap-pending/ until --finish deletes
them (or --undo puts them back), so the result can be checked first. The song's earlier
restore point (restore.py) belongs to the old timing, so it waits there too and goes with
--finish; the song's own records stay (its moves, look, music type and instrumental mark; moves
written on the new timeline wait in their old form, for --undo). --dry-run works with every action.
Prints a JSON report.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
import audio as A  # noqa: E402
from bsmap import DIFF_RANK, _Rows, _version_of, load_song, read_json, v3_to_v4, v4_to_v3  # noqa: E402
from merge import convert_raw, covered_intervals  # noqa: E402

AUDIO_EXT = {".egg", ".ogg", ".mp3", ".wav", ".flac", ".m4a"}
PENDING = "audio-swap-pending"
# the song's own files, not a restore point: its moves and look, the type of music its levels are built as and its
# instrumental mark (create_song's MOVES_FILE, MUSIC_TYPE_FILE, INSTRUMENTAL_FILE; until 1.9.1 those two went with
# the restore point, and --finish deleted them). A run that rewrites one (the moves on a new timeline) keeps the old
# one in the restore point, for --undo.
KEEP_IN_BSMAPPER = {"moves.json", "look.json", "music_type.txt", "instrumental", PENDING}
RETEMPO = "swap_audio --retempo"     # (the tools' names in the song's records of files changed in place: restore.py)
REFILL = "swap_audio --refill"
JOIN_REST_S = 1.0     # rest at each join between the old levels and filled parts
COPY_WINDOW_S = 20.0  # a lead-in from another copy: stretches this long compared with the song's audio, sample by sample
COPY_MATCH = 0.8      # their correlation, at least: the same recording (another rip, master or conversion of it)
COPY_LAG_S = 0.001    # and their offsets agree this closely: the same edit, nothing drifting


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------
def find_runs(pieces: list[dict]) -> list[list[dict]]:
    """The chunk matches that form one stretch of the song each: chunks in a row whose shift
    stays the same (or drifts slowly), allowing a few seconds of unclear chunks in between.
    A re-recording or a re-encode matches weakly but steadily; a chorus that happens to match
    another chorus matches only for a moment. Stretches too short or too weak are dropped."""
    runs: list[list[dict]] = []
    for p in sorted(pieces, key=lambda p: p["other_t"]):
        if p["corr"] < 0.3:
            continue
        best = None
        for r in runs:
            q = r[-1]
            if p["other_t"] - q["other_t"] <= 6.0 and abs(p["shift_s"] - q["shift_s"]) <= 0.05 + 0.01 * (p["other_t"] - q["other_t"]):
                if best is None or r[-1]["other_t"] > best[-1]["other_t"]:
                    best = r
        if best is not None:
            best.append(p)
        else:
            runs.append([p])
    keep = []
    for r in runs:
        mc = sum(q["corr"] for q in r) / len(r)
        if (len(r) >= 4 and mc >= 0.45) or (len(r) >= 8 and mc >= 0.35):
            keep.append(r)
    # a stretch lying inside a longer one (the same old moments matched elsewhere too, as a
    # chorus does) is that other chorus, not this part of the song
    keep.sort(key=lambda r: -len(r))
    inner = []
    for r in keep:
        if any(o[0]["other_t"] - 2 <= r[0]["other_t"] and r[-1]["other_t"] <= o[-1]["other_t"] + 2 for o in inner):
            continue
        inner.append(r)
    keep = sorted(inner, key=lambda r: r[0]["other_t"])
    # a short stretch whose shift differs from the stretches on both sides, while those two
    # agree, is a repeated part of the song (a chorus matching another chorus), not an edit
    changed = True
    while changed:
        changed = False
        for k in range(1, len(keep) - 1):
            a, m, b = keep[k - 1], keep[k], keep[k + 1]
            if (abs(a[-1]["shift_s"] - b[0]["shift_s"]) <= 0.1 and abs(m[0]["shift_s"] - a[-1]["shift_s"]) > 0.1
                    and m[-1]["other_t"] - m[0]["other_t"] <= 20):
                del keep[k]
                changed = True
                break
    return keep


JUMP_COST = 1.5      # a change of shift (an edit point) costs this much matching quality
NO_MATCH = 0.35      # a piece that matches nothing scores this


def steady_path(pieces: list[dict]) -> list[dict]:
    """Of each piece's candidate places in the new recording, those making one steady
    path (Viterbi): staying on the same shift is free, slow drift costs a little, a jump (an
    edit) costs JUMP_COST. So a chorus that also matches another chorus stays where the song
    around it is, and only a real edit makes the path jump. Pieces on no candidate are left
    out. Returns the pieces with their chosen shift."""
    if not pieces:
        return []
    states = [[(c[0], c[1]) for c in (p.get("cands") or [(p["shift_s"], p["corr"])])] + [(None, NO_MATCH)] for p in pieces]
    score = [c for _, c in states[0]]
    back = []
    for i in range(1, len(states)):
        dt = pieces[i]["other_t"] - pieces[i - 1]["other_t"]
        new_score, ptr = [], []
        for sh, c in states[i]:
            best, arg = -1e9, 0
            for j, (psh, _) in enumerate(states[i - 1]):
                if sh is None or psh is None:
                    cost = 0.2
                else:
                    d = abs(sh - psh)
                    cost = 0.0 if d <= 0.04 + 0.01 * dt else (0.3 if d <= 0.15 else JUMP_COST)
                v = score[j] - cost
                if v > best:
                    best, arg = v, j
            new_score.append(best + c)
            ptr.append(arg)
        score = new_score
        back.append(ptr)
    k = int(max(range(len(score)), key=lambda x: score[x]))
    path = [k]
    for ptr in reversed(back):
        k = ptr[k]
        path.append(k)
    path.reverse()
    out = []
    for p, k, st in zip(pieces, path, states):
        sh, c = st[k]
        if sh is not None:
            out.append({**p, "shift_s": sh, "corr": c})
    return out


def line_up(new: A.Audio, old: A.Audio) -> tuple:
    """(old->new time map, share of the old recording that lines up, summary, gaps in the new
    recording the old one never had)."""
    pieces = A.align_pieces(new, old)
    runs = find_runs(steady_path(pieces))
    used = sum(len(r) for r in runs)
    share = used / max(len(pieces), 1)
    # per stretch: chunk times and their shifts, smoothed (median of 5)
    segs = []
    for r in runs:
        ts = [q["other_t"] for q in r]
        sh = [q["shift_s"] for q in r]
        sm = [sorted(sh[max(0, k - 2):k + 3])[len(sh[max(0, k - 2):k + 3]) // 2] for k in range(len(sh))]
        segs.append((ts, sm))
    EDGE = 1.8           # a chunk is 4 s long: its middle part is sure to belong to the stretch

    def shift_in(seg, t):
        ts, sm = seg
        if t <= ts[0]:
            return sm[0]
        if t >= ts[-1]:
            return sm[-1]
        k = max(i for i in range(len(ts)) if ts[i] <= t)
        u = (t - ts[k]) / max(ts[k + 1] - ts[k], 1e-9)
        return sm[k] + u * (sm[k + 1] - sm[k])

    def f(t: float):
        """old -> new time, or None where the new recording does not have this moment."""
        for n_, seg in enumerate(segs):
            ts, sm = seg
            lo = ts[0] - (6.0 if n_ == 0 else EDGE)          # the very start and end follow the first/last stretch
            hi = ts[-1] + (6.0 if n_ == len(segs) - 1 else EDGE)
            if lo <= t <= hi:
                tn = t + shift_in(seg, t)
                return tn if 0 <= tn <= new.duration else None
        # between two stretches with the same shift (an unclear passage, not an edit): carry on
        for a, b in zip(segs, segs[1:]):
            if a[0][-1] < t < b[0][0] and b[0][0] - a[0][-1] <= 25 and abs(a[1][-1] - b[1][0]) <= 0.1:
                u = (t - a[0][-1]) / (b[0][0] - a[0][-1])
                return t + a[1][-1] + u * (b[1][0] - a[1][-1])
        return None
    cov = covered_intervals(f, old.duration)
    gaps, last = [], 0.0
    for a0, a1 in sorted(cov):
        if a0 - last > 2.0:
            gaps.append((last, a0))
        last = max(last, a1)
    if new.duration - last > 2.0:
        gaps.append((last, new.duration))
    gaps = [(float(g0), float(g1)) for g0, g1 in gaps if new.loudness(g0, g1) > 0.05]
    summary = [{"old_s": [round(max(ts[0] - 2, 0), 1), round(ts[-1] + 2, 1)],
                "new_s": [round(max(ts[0] - 2 + sm[0], 0), 1), round(ts[-1] + 2 + sm[-1], 1)],
                "shift_ms": round(sm[len(sm) // 2] * 1000)} for ts, sm in segs]
    return f, share, summary, gaps


def convert_v4(raw: dict, to_new, kind: str) -> tuple[dict, int, int]:
    """v4 level or lightshow file moved onto the new recording (one tempo, as before)."""
    raw = copy.deepcopy(raw)
    kept = dropped = 0
    keys = (["colorNotes", "bombNotes", "obstacles", "njsEvents", "arcs", "chains", "spawnRotations"] if kind == "level"
            else ["basicEvents", "colorBoostEvents", "waypoints", "eventBoxGroups"])
    for key in keys:
        out = []
        for o in raw.get(key, []):
            hk = "hb" if "hb" in o else "b"
            nb = to_new(o.get(hk, 0))
            if nb is None or nb < 0:
                dropped += key == "colorNotes"
                continue
            if "tb" in o:
                o["tb"] = round(nb + (o["tb"] - o.get(hk, 0)), 4)
            o[hk] = nb
            kept += key == "colorNotes"
            out.append(o)
        if key in raw:
            raw[key] = out
    cd = raw.get("customData")
    for key, items in (cd.items() if isinstance(cd, dict) else ()):
        # (timed lists in its customData: an editor's bookmarks, a mod's events; until 1.9.1 left at their old times)
        if isinstance(items, list) and items and all(isinstance(o, dict) and "b" in o for o in items):
            out = []
            for o in items:
                nb = to_new(o["b"])
                if nb is None or nb < 0:
                    continue
                if "tb" in o:
                    o["tb"] = round(nb + (o["tb"] - o["b"]), 4)
                o["b"] = nb
                out.append(o)
            cd[key] = out
    return raw, kept, dropped


def scale_v4(raw: dict, ratio: float, kind: str) -> dict:
    """A v4 level or lightshow file at a new tempo (one tempo, before and after): every beat number,
    and a wall's length in beats, times `ratio` (the new BPM over the old), so each object keeps its
    moment. In a lightshow, an event box group moves as a whole (the beat spans inside it stay)."""
    raw = copy.deepcopy(raw)
    keys = (["colorNotes", "bombNotes", "obstacles", "njsEvents", "arcs", "chains", "spawnRotations"] if kind == "level"
            else ["basicEvents", "colorBoostEvents", "waypoints", "eventBoxGroups"])
    for key in keys:
        for o in raw.get(key, []):
            for k in ("b", "hb", "tb"):
                if k in o:
                    o[k] = round(o[k] * ratio, 4)
    if kind == "level":
        for row in raw.get("obstaclesData", []):
            if "d" in row:
                row["d"] = round(row["d"] * ratio, 4)
    cd = raw.get("customData")
    for items in (cd.values() if isinstance(cd, dict) else ()):
        # (timed lists in its customData, as convert_v4: until 1.9.1 left at their old beats)
        if isinstance(items, list) and items and all(isinstance(o, dict) and "b" in o for o in items):
            for o in items:
                for k in ("b", "tb"):
                    if k in o:
                        o[k] = round(o[k] * ratio, 4)
    return raw


# ---------------------------------------------------------------------------
# filling parts the old recording never had
# ---------------------------------------------------------------------------
def _span(o: dict, bpm: float) -> tuple[float, float]:
    """Start and end of an object in seconds (v2 or v3 keys)."""
    k = 60.0 / bpm
    if "_time" in o:
        return o["_time"] * k, (o["_time"] + max(o.get("_duration", 0), 0)) * k
    if "_headTime" in o:
        return o["_headTime"] * k, o.get("_tailTime", o["_headTime"]) * k
    b = o.get("b", 0)
    end = o.get("tb", b + (max(o.get("d", 0), 0) if "w" in o else 0))   # (a wall's d is its length, a block's its cut)
    return b * k, end * k


LIGHT_KEYS = {"_events", "basicBeatmapEvents", "colorBoostBeatmapEvents", "lightColorEventBoxGroups",
              "lightRotationEventBoxGroups"}
LIGHTSHOW_KEYS = ("basicEvents", "colorBoostEvents")       # (a v4 lightshow file's simple lights)


def strip_lightshow(ls: dict, gaps, bpm: float) -> dict:
    """A v4 lightshow file without its simple lights inside the gaps (seconds)."""
    out = copy.deepcopy(ls)
    for key in LIGHTSHOW_KEYS:
        out[key] = [e for e in out.get(key, []) if not any(g0 - 0.05 <= e.get("b", 0) * 60.0 / bpm <= g1 + 0.05 for g0, g1 in gaps)]
    return out


def fill_lightshow(ls: dict, gen: dict, gaps, bpm: float) -> int:
    """A generated v3 level's lights inside the gaps (seconds) added to a v4 lightshow file, in place
    (its event box groups are left as they are). Returns how many. A light with no "f" has 0 there (the
    game's own files leave out what is 0; until 1.9.1 it became 1, a light at full brightness)."""
    inside = lambda b: any(g0 <= b * 60.0 / bpm <= g1 for g0, g1 in gaps)  # noqa: E731
    basic, boost = _Rows(ls.get("basicEventsData")), _Rows(ls.get("colorBoostEventsData"))
    new = [{"b": e.get("b", 0), "i": basic.add(t=e.get("et", 0), i=e.get("i", 0), f=e.get("f", 0))}
           for e in gen.get("basicBeatmapEvents", []) if inside(e.get("b", 0))]
    new_boost = [{"b": e.get("b", 0), "i": boost.add(b=1 if e.get("o") else 0)}
                 for e in gen.get("colorBoostBeatmapEvents", []) if inside(e.get("b", 0))]
    ls["basicEvents"] = sorted(list(ls.get("basicEvents", [])) + new, key=lambda e: e.get("b", 0))
    ls["colorBoostEvents"] = sorted(list(ls.get("colorBoostEvents", [])) + new_boost, key=lambda e: e.get("b", 0))
    ls["basicEventsData"], ls["colorBoostEventsData"] = basic.rows, boost.rows
    return len(new) + len(new_boost)


def fill_gaps(raw: dict, gen: dict, gaps: list[tuple[float, float]], bpm: float, with_notes: bool, arcs_ok: bool) -> int:
    """Copy the generated level's objects that lie inside the gaps into raw (lights only when
    with_notes is False). Objects keep JOIN_REST_S clear of each join. Returns notes added."""
    added = 0
    for key, objs in gen.items():
        if not isinstance(objs, list) or not objs or not isinstance(objs[0], dict):
            continue
        light = key in LIGHT_KEYS
        if not light and not with_notes:
            continue
        if key == "_sliders" and not arcs_ok:
            continue
        take = []
        for o in objs:
            t0, t1 = _span(o, bpm)
            m = 0.0 if light else JOIN_REST_S
            if any(g0 + m <= t0 and t1 <= g1 - m for g0, g1 in gaps):
                take.append(o)
        if not take:
            continue
        added += sum(1 for o in take if key == "colorNotes" or (key == "_notes" and o.get("_type") in (0, 1)))
        raw[key] = sorted(list(raw.get(key, [])) + take, key=lambda o: _span(o, bpm)[0])
    return added


def fill_parts(song, folder: Path, files: dict, gaps, src: Path, new_a, f, timing_of: dict, report: dict) -> dict:
    """Fill the gaps (seconds on the new recording) of every level in `files` (raw level JSON by
    file name) from the audio-only generator; returns {file: notes added}. `f` maps the song's
    own times onto the new recording (identity when the levels are on it already), its moves too
    (map_moves; until 1.9.1 the fills were built with them on the old recording's times)."""
    import preview
    from create_song import build_levels, human_grid, level_data, song_instrumental, song_moves, song_music_type
    filled = {}
    # the beat grid and moves the song already has, moved onto the new recording
    view = copy.copy(song)
    view.levels = []
    for lv in song.levels:
        if lv.notes and not lv.generated:
            l2 = copy.copy(lv)
            l2.notes = [copy.copy(n) for n in lv.notes]
            tm = timing_of.get(lv.filename, song)
            for n in l2.notes:
                tn = f(tm.beat_to_sec(n.b) + song.song_offset)
                n.t = tn if tn is not None else -1
                n.b = n.t * song.bpm / 60.0          # (the grid is read from the beat numbers)
            l2.notes = [n for n in l2.notes if n.t >= 0]
            l2.bpm_changes = None
            view.levels.append(l2)
    view.song_offset = 0.0
    view.regions = []
    view.bpm_changes = []
    grid = human_grid(view, new_a)
    # every difficulty is generated; each level is filled from the one whose density in the
    # new parts is closest to the level's own (mappers' "Expert" differ a lot), never a harder one
    # than its own name (a harder level's patterns break an easier one's rules: check.py judges the
    # filled level by its name)
    from bsmap import DIFFS
    _, gbpm, beats, _, gen = build_levels(src, list(DIFFS), bpm=song.bpm, a=new_a, choreo=map_moves(song_moves(folder), f)[0],
                                          beats_override=grid, title=song.title, artist=song.artist,
                                          music_type=song_music_type(folder), instrumental=song_instrumental(folder))
    gap_len = sum(g1 - g0 - 2 * JOIN_REST_S for g0, g1 in gaps if g1 - g0 > 2 * JOIN_REST_S) or 1.0
    gen_nps = {d: sum(any(g0 + JOIN_REST_S <= n.t <= g1 - JOIN_REST_S for g0, g1 in gaps) for n in g.notes) / gap_len
               for d, g in gen.items()}

    def own_nps(lv):
        tm = timing_of.get(lv.filename, song)
        ts = sorted(x for x in (f(tm.beat_to_sec(n.b, lv.bpm_changes) + song.song_offset) for n in lv.notes) if x is not None)
        if len(ts) < 10:
            return None
        span = ts[-1] - ts[0] - sum(max(0.0, min(g1, ts[-1]) - max(g0, ts[0])) for g0, g1 in gaps)
        return len(ts) / max(span, 1.0)
    import math
    off = lambda d, dens: abs(math.log(max(gen_nps[d], 0.05) / dens))   # noqa: E731
    # up the ladder, each level takes a harder fill than the one below when one is close
    # enough (within 25%), so two levels don't get the same blocks there
    picks, last = {}, -1
    for lv in sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes),
                     key=lambda lv: DIFF_RANK[lv.difficulty]):
        dens = own_nps(lv)
        if not dens:
            continue
        ok = [d for d in gen if DIFF_RANK[d] <= DIFF_RANK.get(lv.difficulty, 0)] or [min(gen, key=DIFF_RANK.get)]
        best = min(ok, key=lambda d: off(d, dens))
        up = [d for d in ok if DIFF_RANK[d] > last]
        if up and DIFF_RANK[best] <= last:
            cand = min(up, key=lambda d: off(d, dens))
            if off(cand, dens) <= math.log(1.25):
                best = cand
        picks[lv.filename] = (best, dens)
        last = max(last, DIFF_RANK[best])
    lights = None                                           # (rank, the generated level) whose lights fill a v4 lightshow
    for lv in song.levels:
        raw = files[lv.filename]
        v4_file = raw if _version_of(raw).startswith("4") else None
        if v4_file is not None:                             # (a v4 level: filled as v3 data, written back as v4)
            raw = v4_to_v3(v4_file)
        major = "3" if lv.version.startswith("4") else lv.version.split(".")[0]
        fmt = "v2" if major == "2" else "v3"
        pick, dens = picks.get(lv.filename, (None, None))
        if not pick:
            pick = lv.difficulty if lv.characteristic == "Standard" and lv.difficulty in gen else "Normal"
        src_lv = gen[pick]
        if lv.characteristic == "Standard" and lv.notes:
            report.setdefault("fill_from", {})[lv.filename] = {"generated": pick, "own_nps": round(dens or 0, 2),
                                                               "fill_nps": round(gen_nps[pick], 2)}
        gdata = level_data(src_lv, fmt, beats, new_a, gbpm, env=preview.environment_of(song, lv))
        n = fill_gaps(raw, gdata, gaps, song.bpm, with_notes=lv.characteristic == "Standard" and bool(lv.notes),
                      arcs_ok=major != "2" or lv.version >= "2.6")
        if v4_file is not None:
            files[lv.filename] = v3_to_v4(raw, v4_file)
        if lv.version.startswith("4") and lv.characteristic == "Standard" and (lights is None or DIFF_RANK[pick] > lights[0]):
            lights = (DIFF_RANK[pick], gdata)
        filled[lv.filename] = n
    # a v4 song's lightshow files (its v4 levels' lights): the hardest fill's lights in the gaps
    if lights is not None and song.info_version.startswith("4"):
        v4_levels = {lv.filename for lv in song.levels if lv.version.startswith("4")}
        for ls in dict.fromkeys(e.get("lightshowDataFilename") for e in song.info.get("difficultyBeatmaps", [])
                                if e.get("beatmapDataFilename") in v4_levels):
            if ls in files:
                report.setdefault("lights_filled", {})[ls] = fill_lightshow(files[ls], lights[1], gaps, song.bpm)
    return filled


def _song_files(folder: Path) -> list[str]:
    """The files at a song's top level that a run in place may write: all but its audio, pictures and video
    (Info.dat, the levels, the lightshows, BPMInfo.dat...)."""
    media = AUDIO_EXT | {".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".webm", ".mkv", ".mov", ".avi"}
    return sorted(p.name for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() not in media)


def _in_place(run):
    """A run that changes a song in place, all or nothing (restore.all_or_nothing): when it stops half way (an
    error, an exit), the song's files and records go back as they were (until 1.9.1 the files written so far
    stayed: --retempo's at the new tempo under an Info.dat at the old one)."""
    import functools

    @functools.wraps(run)
    def all_or_nothing(folder, *a, **k):
        import restore
        with restore.all_or_nothing(folder, _song_files(folder)):
            return run(folder, *a, **k)
    return all_or_nothing


@_in_place
def refill(folder: Path, gaps: list[tuple[float, float]], dry_run: bool = False) -> dict:
    """Make the filled parts of a swapped song again: everything generated inside the gaps
    (blocks, bombs, walls, arcs, chains, lights) is taken out and generated anew on the
    song's beat grid. While the swap waits, the files it wrote are changed (its --undo puts back the
    song as it was before it, these fills too); after --finish each file is first copied to .bsmapper
    and recorded (restore.record_edit), so --refill --undo, restore.py and the fix tools' --undo know
    it (until 1.9.1 a copy was kept with no record: the first one, for good, even one left by a refill
    of a swap that was then undone)."""
    import audio as A_
    pending = pending_dir(folder).exists()
    if pending and not (pending_dir(folder) / "swap.json").is_file():
        sys.exit(f"{folder.name}: a swap stopped half way (it has no record): --undo it first.")
    song = load_song(folder)
    files, taken, v4_of = {}, {}, {}
    for lv in song.levels:
        if lv.version.startswith("4"):                     # (a v4 level: worked on as v3 data, written back as v4)
            v4_of[lv.filename] = lv.raw
            raw = v4_to_v3(lv.raw)
        else:
            raw = copy.deepcopy(lv.raw)
        n_out = 0
        for key, objs in list(raw.items()):
            if not isinstance(objs, list) or not objs or not isinstance(objs[0], dict):
                continue
            light = key in LIGHT_KEYS
            keep = []
            for o in objs:
                t0, t1 = _span(o, song.bpm)
                m = 0.0 if light else JOIN_REST_S
                if any(g0 + m - 0.05 <= t0 and t1 <= g1 - m + 0.05 for g0, g1 in gaps):
                    n_out += key == "colorNotes" or (key == "_notes" and o.get("_type") in (0, 1))
                    continue
                keep.append(o)
            raw[key] = keep
        files[lv.filename] = raw
        taken[lv.filename] = n_out
    for e in song.info.get("difficultyBeatmaps", []) if v4_of else []:   # (the v4 levels' lightshow files: their lights there too)
        ls = e.get("lightshowDataFilename")
        if e.get("beatmapDataFilename") in v4_of and ls and ls not in files and (folder / ls).is_file():
            files[ls] = strip_lightshow(read_json(folder / ls), gaps, song.bpm)
    report = {"song": folder.name, "refilled_s": [[round(a, 1), round(b, 1)] for a, b in gaps], "levels": {}}
    # the levels without their filled parts tell the grid and the density
    stripped = copy.copy(song)
    stripped.levels = []
    from bsmap import parse_beatmap
    for lv in song.levels:
        l2 = copy.copy(lv)
        _, l2.notes, l2.bombs, l2.walls, *_ = parse_beatmap(files[lv.filename])
        stripped.timeline(l2)
        stripped.levels.append(l2)
    new_a = A_.analyze(folder / song.song_file)
    filled = fill_parts(stripped, folder, files, gaps, folder / song.song_file, new_a, lambda t: t, {}, report)
    for lv in song.levels:
        report["levels"][lv.filename] = {"taken_out": taken[lv.filename], "filled": filled.get(lv.filename, 0)}
    if dry_run:
        return report
    import restore
    written = set(_read_record(folder)["written"]) if pending else set()
    if pending and any(name not in written for name in files):
        sys.exit(f"{folder.name}: a swap is waiting that did not write "
                 f"{', '.join(n for n in files if n not in written)}: --finish or --undo it first.")
    for name, raw in files.items():
        out = v3_to_v4(raw, v4_of[name]) if name in v4_of else raw
        if not pending:
            restore.record_edit(folder, name, REFILL, ".before-refill", {"refilled_s": report["refilled_s"]},
                                song.info_path.name)
        (folder / name).write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
        if not pending:
            restore.record_left(folder, name, REFILL)
    report["undo"] = ("the waiting swap's --undo puts back the song as it was before it, these fills too" if pending
                      else "swap_audio.py --refill --undo (or restore.py) puts back the files as they were before")
    report["timing"] = timing_check(folder, gaps, new_a)
    import preview
    for lv in load_song(folder).levels:
        report["levels"][lv.filename]["problems"] = sum(p["sev"] == "error" for p in preview.find_problems(lv)) if lv.notes else 0
    return report


def fitted_bpm(a) -> float:
    """The recording's tempo: a straight line through its tracked beats (outliers dropped)."""
    import numpy as np
    bpm, bt = A.find_beats(a)
    bt = np.asarray(bt, dtype=float)
    if len(bt) < 16:
        return float(bpm)
    k = np.round((bt - bt[0]) / (60.0 / bpm))
    keep = np.ones(len(bt), bool)
    for _ in range(3):
        slope, icpt = np.polyfit(k[keep], bt[keep], 1)
        keep = np.abs(bt - (icpt + slope * k)) < 0.05
    fit = 60.0 / slope
    return round(fit if abs(fit - bpm) / bpm < 0.02 else float(bpm), 3)


def untimed_moves(c: dict) -> dict:
    """A moves file without its times (the sections by time, the places a words section leaves out, the
    bar line and bar changes): for a recording they were not set on (--remake). Its figures stay, danced
    in turn or on their words."""
    out = {k: v for k, v in c.items() if k not in ("bar_line", "bar_changes")}
    if isinstance(c.get("sections"), list):
        out["sections"] = [({k: v for k, v in sec.items() if k != "except"} if isinstance(sec, dict) else sec)
                           for sec in c["sections"] if not (isinstance(sec, dict) and ("from" in sec or "to" in sec))]
        if not out["sections"]:
            out.pop("sections")
    return out


def remake(folder: Path, src: Path, keep_style: bool = True, dry_run: bool = False) -> dict:
    """A new recording that is not the same as the old one (another remix or edit, sped up,
    re-cut): the levels cannot be moved over, so the Standard levels are made again from the new
    audio. The old audio and level files wait in the pending folder like a swap (--undo / --finish),
    the levels of the other modes too (they were mapped to the old recording; until 1.9.1 they stayed,
    out of time with the new one), and so does the song's restore point; --undo puts back every file
    the build changed in .bsmapper as well (until 1.9.1 its records stayed, and restore.py then put back
    a half-made Info.dat). The song's moves lose their times (untimed_moves: they were the old
    recording's). With keep_style the phrases the old human mapper used most become moves of the song
    (mapper_moves.py), so the new levels keep some of their style."""
    import tempfile
    from mapper_moves import mapper_moves
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap is still waiting; --finish or --undo it first.")
    song = load_song(folder)
    std = [lv for lv in song.levels if lv.characteristic == "Standard"]
    others = [lv for lv in song.levels if lv.characteristic != "Standard"]
    style = mapper_moves(song) if keep_style else {}
    report = {"song": folder.name, "new_audio": src.name, "kind": "not the same recording: levels made again from the new audio",
              "replaced_levels": {lv.difficulty: ("AI" if lv.generated else "human") for lv in std},
              "style_from_old_levels": sorted(style)}
    if others:
        report["other_modes_set_aside"] = {f"{lv.characteristic}/{lv.difficulty}": ("AI" if lv.generated else "human")
                                           for lv in others}
        report["other_modes"] = ("mapped to the old recording: they wait with it in the pending folder (--undo puts them "
                                 "back, --finish deletes them); create_song.py --into --one-saber makes One Saber levels "
                                 "for the new one (ask the user)")
    mp = folder / ".bsmapper" / "moves.json"
    try:
        moves = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else None
    except (OSError, ValueError):
        moves = None
    timed = isinstance(moves, dict) and untimed_moves(moves) != moves
    if timed:
        report["moves"] = ("the song's moves without their times (sections by time, the bar line: the old recording's): "
                           "figures danced in turn or on their words; set the times again for the new recording "
                           "(song-moves.md)")
    if dry_run:
        return report
    pend = pending_dir(folder)
    man = {"when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "moved": [], "written": [], "restore_point": [],
           "complete": False, **({"no_folder": True} if not pend.parent.exists() else {})}
    with tempfile.TemporaryDirectory() as td:
        if src.resolve().parent == folder.resolve():   # (read from a copy: the old audio files go to the pending folder)
            src = Path(shutil.copy2(src, Path(td) / src.name))
        (pend / "files").mkdir(parents=True)
        (pend / "restore_point").mkdir()
        try:
            new = _remake(folder, song, src, style, untimed_moves(moves) if timed else None, man, report)
            # (the report's ratings and problems too: one that stops puts the song back as well; until 1.9.1 the
            # remake then waited with no report)
            import difficulty
            import preview
            from metrics import level_metrics
            report["levels"] = {lv.difficulty: {"notes": len(lv.notes),
                                                "rated": round(difficulty.score(level_metrics(new, lv)) or 0, 2),
                                                "problems": sum(p["sev"] == "error" for p in preview.find_problems(lv))}
                                for lv in new.levels if lv.characteristic == "Standard"}
        except BaseException:
            # (a failed build, the game holding a file...): the song goes back as it was, what the build made goes
            if man.get("before") is not None:
                man["written"] = sorted(set(man["written"]) | {n for n in _listing(folder) if n not in set(man["before"])})
            put_back(folder, man)
            raise
    return report


def _remake(folder: Path, song, src: Path, style: dict, moves: dict | None, man: dict, report: dict):
    """remake's writing: the old files into the pending folder, the new audio, Info.dat and levels in,
    each step in the swap's record (_save_record). Returns the song as made."""
    from create_song import add_into, preview_start, write_audio
    from mapper_moves import add_to_song
    v4 = song.info_version.startswith("4")
    pend = pending_dir(folder)
    names = {song.song_file, song.info_path.name} | {lv.filename for lv in song.levels}     # (every mode's levels)
    names |= {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT}
    names |= {p.name for p in folder.iterdir() if p.name.lower() == "bpminfo.dat"}
    if v4:
        if song.info.get("audio", {}).get("audioDataFilename"):
            names.add(song.info["audio"]["audioDataFilename"])
        # (the old levels' lights: the new levels get their own, made for the new recording)
        names |= {e.get("lightshowDataFilename") for e in song.info.get("difficultyBeatmaps", []) if e.get("lightshowDataFilename")}
    info = copy.deepcopy(song.info)
    for n in sorted(names):
        if (folder / n).is_file():
            shutil.move(_long(folder / n), _long(pend / "files" / n))
            man["moved"].append(n)
    bs = folder / ".bsmapper"
    for p in sorted(bs.iterdir()) if bs.exists() else []:
        if p.name == PENDING:
            continue
        if p.name in KEEP_IN_BSMAPPER:      # (the song's own: the build reads them; --undo puts back this copy)
            (shutil.copytree if p.is_dir() else shutil.copy2)(_long(p), _long(pend / "restore_point" / p.name))
        else:
            shutil.move(_long(p), _long(pend / "restore_point" / p.name))
        man["restore_point"].append(p.name)
    man["before"] = _listing(folder)
    _save_record(folder, man)
    man["written"].append("song.egg")
    report["audio"] = write_audio(src, folder / "song.egg")
    a = A.analyze(folder / "song.egg")
    bpm = fitted_bpm(a)
    report["bpm"] = bpm
    if v4:
        import soundfile as sf
        si = sf.info(str(folder / "song.egg"))
        au = info.setdefault("audio", {})
        au.update({"songFilename": "song.egg", "songDuration": round(a.duration, 3), "bpm": bpm,
                   "previewStartTime": preview_start(a)})
        info["songPreviewFilename"] = "song.egg"
        name = au.get("audioDataFilename") or "AudioData.dat"
        au["audioDataFilename"] = name
        man["written"].append(name)
        (folder / name).write_text(json.dumps({
            "version": "4.0.0", "songChecksum": "", "songSampleCount": int(si.frames), "songFrequency": int(si.samplerate),
            "bpmData": [{"si": 0, "ei": int(si.frames), "sb": 0, "eb": round(si.frames / si.samplerate * bpm / 60.0, 6)}],
            "lufsData": []}, indent=2), encoding="utf-8")
        info["difficultyBeatmaps"] = []
    else:
        info.update({"_songFilename": "song.egg", "_beatsPerMinute": bpm, "_previewStartTime": preview_start(a),
                     "_songTimeOffset": 0, "_songSubName": "", "_levelAuthorName": "beat-saber-mapper"})
        (info.get("_customData") or {}).pop("_contributors", None)       # they made the levels that are gone
        info["_difficultyBeatmapSets"] = [{**st, "_difficultyBeatmaps": []} for st in info.get("_difficultyBeatmapSets", [])
                                          if st.get("_beatmapCharacteristicName") == "Standard"]
    info_name = "Info.dat"
    man["written"].append(info_name)
    (folder / info_name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    if moves is not None:
        man["written"].append(".bsmapper/moves.json")
        (folder / ".bsmapper" / "moves.json").write_text(json.dumps(moves, indent=1, ensure_ascii=False), encoding="utf-8")
    _save_record(folder, man)
    if style:
        add_to_song(folder, style, "mapper_* moves: the phrases the human mapper of the earlier version of this "
                                   "song used most, next to the song's own moves")
    from types import SimpleNamespace
    args = SimpleNamespace(replace=False, format=None, seed=1, derived=False, no_elements=False,
                           style="dance", moves=None, look=None, dry_run=False)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        add_into(folder, args, None)
    # (every file the build made, in the song or its .bsmapper: --undo takes them away)
    man.update({"written": sorted(set(man["written"]) | {n for n in _listing(folder) if n not in set(man["before"])}),
                "complete": True, "report": report})
    _save_record(folder, man)
    return load_song(folder)


def timing_check(folder: Path, gaps, a=None) -> dict:
    """How far each level's blocks are from the music, in the moved part and in the filled part
    (signed median, ms; + = the sound comes after the block). The two should match: a filled
    part off the beat while the moved part is on it means the fill's grid was wrong."""
    import numpy as np
    song = load_song(folder)
    a = a or A.analyze(folder / song.song_file)
    on = a.onsets
    if len(on) == 0:
        return {}

    def signed(ts):
        d = []
        for t in ts:
            i = int(np.searchsorted(on, t))
            c = [on[j] - t for j in (i - 1, i) if 0 <= j < len(on)]
            d.append(min(c, key=abs))
        return round(float(np.median(d)) * 1000, 1) if d else None
    out = {}
    for lv in song.levels:
        if lv.characteristic != "Standard" or not lv.notes:
            continue
        inside = [n.t for n in lv.notes if any(g0 + JOIN_REST_S <= n.t <= g1 - JOIN_REST_S for g0, g1 in gaps)]
        outside = [n.t for n in lv.notes if not any(g0 <= n.t <= g1 for g0, g1 in gaps)]
        moved_ms, filled_ms = signed(outside), signed(inside)
        r = {"moved_ms": moved_ms, "filled_ms": filled_ms}
        if moved_ms is not None and filled_ms is not None and len(inside) >= 8 and abs(filled_ms - moved_ms) > 25:
            r["warning"] = "the filled part is off the beat compared with the moved part"
        out[lv.difficulty] = r
    return out


@_in_place
def retempo(folder: Path, bpm: float | None = None, dry_run: bool = False) -> dict:
    """Give a song its exact tempo (BPM) without moving anything: every object keeps its moment
    in the song, only its beat number changes (beat = seconds x BPM / 60). For songs written with
    a rounded tempo. Without `bpm` the tempo is measured from the audio. Each file it changes (the
    level files, Info.dat, a v2 song's BPMInfo.dat, a v4 song's AudioData.dat and lightshow files) is
    first copied to .bsmapper and recorded (restore.record_edit), and Info.dat.original made when the
    song has none: --retempo --undo puts them back, restore.py puts back the song as it was before every
    tool, and a fix tool's --undo never puts a level from before the new tempo back under it (until 1.9.1
    the copies went to .bsmapper/retempo-<time>/, which nothing read). Songs without tempo changes."""
    import generate
    import restore
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap or lead-in is still waiting; --finish or --undo it first.")
    song = load_song(folder)
    if song.regions or any(lv.bpm_changes for lv in song.levels):
        sys.exit(f"{folder.name}: songs with tempo changes are not supported here.")
    v4 = song.info_version.startswith("4")
    if bpm is None:
        bpm, _ = A.find_beats(A.analyze(folder / song.song_file))
    bpm = round(float(bpm), 3)
    report = {"song": folder.name, "bpm_was": song.bpm, "bpm": bpm}
    if abs(bpm - song.bpm) < 1e-3:
        report["note"] = "already exact"
        return report
    new: dict = {}                                      # file -> its text at the new tempo
    moved = {}
    ratio = bpm / song.bpm
    for lv in song.levels:
        if lv.version.startswith("4"):
            raw, kept = scale_v4(lv.raw, ratio, "level"), len(lv.notes)
        else:
            raw, kept, dropped = convert_raw(lv, song, lambda t: t, bpm, song.song_offset)
        new[lv.filename] = json.dumps(raw, separators=(",", ":"))
        moved[lv.filename] = kept
    info = json.loads(song.info_path.read_text(encoding="utf-8-sig"))
    if v4:
        info.setdefault("audio", {})["bpm"] = bpm
        for ls in dict.fromkeys(e.get("lightshowDataFilename") for e in info.get("difficultyBeatmaps", [])):
            if ls and (folder / ls).is_file() and ls not in new:
                new[ls] = json.dumps(scale_v4(read_json(folder / ls), ratio, "lightshow"), separators=(",", ":"))
        ad_name = info.get("audio", {}).get("audioDataFilename")
        if ad_name and (folder / ad_name).is_file():
            d = read_json(folder / ad_name)
            n, sr = d.get("songSampleCount", 0), d.get("songFrequency", 44100) or 44100
            d["bpmData"] = [{"si": 0, "ei": n, "sb": 0, "eb": round(n / sr * bpm / 60.0, 6)}]
            new[ad_name] = json.dumps(d)
    else:
        info["_beatsPerMinute"] = bpm
    bpminfo = next((q for q in folder.iterdir() if q.name.lower() == "bpminfo.dat"), None)
    if bpminfo:
        d = json.loads(bpminfo.read_text(encoding="utf-8-sig"))
        n, sr = d.get("_songSampleCount", 0), d.get("_songFrequency", 44100) or 44100
        d["_regions"] = [{"_startSampleIndex": 0, "_endSampleIndex": n, "_startBeat": 0.0, "_endBeat": round(n / sr * bpm / 60.0, 6)}]
        new[bpminfo.name] = json.dumps(d, indent=2)
    new[song.info_path.name] = json.dumps(info, indent=2)
    if dry_run:
        report.update({"levels": moved, "would_change": list(new)})
        return report
    made = not (folder / ".bsmapper" / "Info.dat.original").exists()
    generate.backup(song)                               # (Info.dat as it was before any tool: restore.py)
    for name, text in new.items():
        restore.record_edit(folder, name, RETEMPO, ".before-retempo", {"bpm": [song.bpm, bpm]}, song.info_path.name)
        (folder / name).write_text(text, encoding="utf-8")
        restore.record_left(folder, name, RETEMPO)
    if made:                                            # (its --undo takes it away again when nothing else uses it)
        man = restore.load_manifest(folder)
        man["info_original_by"] = RETEMPO
        restore.save_manifest(folder, man)
    after = load_song(folder)
    shift = max((abs(a.t - b.t) for l0 in song.levels for l1 in after.levels if l1.filename == l0.filename
                 for a, b in zip(l0.notes, l1.notes)), default=0.0)
    report.update({"levels": moved, "largest_move_ms": round(shift * 1000, 2),
                   "undo": "swap_audio.py --retempo --undo (or restore.py) puts back the files as they were before"})
    return report


# ---------------------------------------------------------------------------
# pending / undo / finish
# ---------------------------------------------------------------------------
def pending_dir(folder: Path) -> Path:
    return folder / ".bsmapper" / PENDING


LONG_PREFIX = "\\\\?\\"   # (Windows: a path in this form may pass the old 260-character limit)


def _long(p) -> str:
    """The path in Windows' long form: a backup's long name in the pending folder of a song deep
    in the game's folder can pass the old 260-character limit."""
    q = str(Path(p).resolve())
    if sys.platform != "win32" or q.startswith(LONG_PREFIX):
        return q
    return LONG_PREFIX + "UNC\\" + q[2:] if q.startswith("\\\\") else LONG_PREFIX + q


def _listing(folder: Path) -> list[str]:
    """The song folder's files and the entries of its .bsmapper folder ('.bsmapper/<name>'; not the
    pending folder): what a swap that stopped half way left can be told from it."""
    bs = folder / ".bsmapper"
    names = [p.name for p in folder.iterdir() if p.is_file()]
    if bs.is_dir():
        names += [".bsmapper/" + p.name for p in bs.iterdir() if p.name != PENDING]
    return sorted(names)


def _save_record(folder: Path, man: dict) -> None:
    """The swap's record (pending/swap.json), written as the swap goes: what was moved into the pending
    folder, what was written, the song's listing when the moves were done ("before") and whether it got to
    the end ("complete"). --undo works from it after a swap that stopped half way too (until 1.9.1 it was
    written only at the end: a remake that failed left the song without its Info.dat and audio, and an
    --undo that crashed)."""
    (pending_dir(folder) / "swap.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def _read_record(folder: Path) -> dict:
    """The waiting swap's record. One that did not get to the end also counts what appeared in the song
    since its listing as written; with none (a run stopped before it wrote one) it is read from the
    pending folder: what waits there goes back."""
    pend = pending_dir(folder)
    try:
        man = json.loads((pend / "swap.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        man = None
    if not isinstance(man, dict):
        return {"moved": sorted(p.name for p in (pend / "files").iterdir()) if (pend / "files").is_dir() else [],
                "restore_point": (sorted(p.name for p in (pend / "restore_point").iterdir())
                                  if (pend / "restore_point").is_dir() else []),
                "written": [], "complete": False, "no_record": True}
    from bsmap import check_record_names
    # (a crafted record is refused, bsmap.OutsideFolder: until 1.9.1 --undo deleted and moved where it said)
    check_record_names(folder, [(k, n) for k in ("written", "moved") for n in man.get(k) or []]
                       + [("restore_point", n) for n in man.get("restore_point") or []],
                       ".bsmapper/audio-swap-pending/swap.json")
    if man.get("complete") is False and man.get("before") is not None:
        man["written"] = sorted(set(man.get("written") or []) | {n for n in _listing(folder) if n not in set(man["before"])})
    return man


def undo(folder: Path, dry_run: bool = False) -> dict:
    pend = pending_dir(folder)
    if not pend.exists():
        return {"song": folder.name, "undo": "nothing waiting"}
    from bsmap import OutsideFolder
    try:
        man = _read_record(folder)
    except OutsideFolder as e:
        return {"song": folder.name, "undo": f"left as it is: {e}"}
    if dry_run:
        return {"song": folder.name, "undo": "would put back the old audio and levels (--dry-run: nothing changed)",
                "would_delete": man.get("written", []), "would_put_back": man.get("moved", []) + [
                    ".bsmapper/" + n for n in man.get("restore_point", [])]}
    put_back(folder, man)
    out = {"song": folder.name, "undo": "old audio and levels are back"}
    if man.get("complete") is False:
        out["note"] = ("the swap had stopped half way: " + ("put back what waited in the pending folder"
                                                             if man.get("no_record") else "what it wrote went"))
    return out


def put_back(folder: Path, man: dict) -> None:
    """The song as it was before the swap: what was written goes, what waits comes back."""
    pend = pending_dir(folder)
    # (a name the swap moved aside is left to the step that moves it back: an --undo run again after a move
    # that failed keeps the old files already back; until 1.9.1 it took them as written and deleted them)
    man = {**man, "written": [n for n in man["written"] if n not in set(man["moved"])]}
    for name in man["written"]:
        p = folder / name
        if p.is_dir():
            shutil.rmtree(_long(p))
        elif p.exists():
            p.unlink()
    for name in man["moved"]:                     # old audio, Info.dat, level files back in place
        if not (pend / "files" / name).exists():  # (a swap that stopped before it moved this one)
            continue
        if (folder / name).exists():              # (a file half written when a swap failed)
            Path(_long(folder / name)).unlink()
        shutil.move(_long(pend / "files" / name), _long(folder / name))
    for name in man["restore_point"]:
        if not (pend / "restore_point" / name).exists():
            continue
        dst = folder / ".bsmapper" / name
        if dst.is_dir():                          # (made after the swap: the restore point replaces it)
            shutil.rmtree(_long(dst))
        elif dst.exists():
            Path(_long(dst)).unlink()
        shutil.move(_long(pend / "restore_point" / name), _long(dst))
    shutil.rmtree(_long(pend))
    bs = folder / ".bsmapper"
    if man.get("no_folder") and bs.is_dir() and not any(bs.iterdir()):
        bs.rmdir()                                # (the swap made it: until 1.9.1 it stayed, empty)


def finish(folder: Path, dry_run: bool = False) -> dict:
    pend = pending_dir(folder)
    if not pend.exists():
        return {"song": folder.name, "finish": "nothing waiting"}
    from bsmap import OutsideFolder
    try:
        man = _read_record(folder)
    except OutsideFolder as e:
        return {"song": folder.name, "finish": f"left as it is: {e}"}
    if man.get("complete") is False:
        sys.exit(f"{folder.name}: the waiting swap stopped half way: --undo it (it puts back the song as it was).")
    gone = [n for n in man["moved"] if Path(n).suffix.lower() in AUDIO_EXT]
    if dry_run:
        return {"song": folder.name, "finish": "would delete the old audio and the waiting files (--dry-run: nothing "
                                               "changed)", "would_delete": gone,
                "waiting": man.get("moved", []) + [".bsmapper/" + n for n in man.get("restore_point", [])]}
    shutil.rmtree(_long(pend))
    return {"song": folder.name, "finish": "old audio deleted", "deleted": gone}


# ---------------------------------------------------------------------------
# every level onto the new timeline (a swap, a lead-in)
# ---------------------------------------------------------------------------
def level_timing(song, old_a, report: dict) -> dict:
    """{level file: the song timing its objects follow}. A v2 song's BPMInfo.dat tempo map times
    its levels in the game. Levels added later on a plain grid (this tool's, or merged in from
    another version) may not follow it: each level is read the way that fits the old recording
    best (old_a: its analysis, or a function that makes it when needed)."""
    timing_of = {}
    if song.info_version.startswith("4") or not song.regions:
        return timing_of
    import numpy as np
    if callable(old_a):
        old_a = old_a()
    plain = copy.copy(song)
    plain.regions = []
    for lv in song.levels:
        if not lv.notes or lv.bpm_changes:
            timing_of[lv.filename] = song
            continue
        fit = {k: float(np.median([old_a.nearest_onset(v.beat_to_sec(n.b) + song.song_offset) for n in lv.notes]))
               for k, v in (("tempo map", song), ("plain", plain))}
        timing_of[lv.filename] = plain if lv.generated or fit["plain"] + 0.005 < fit["tempo map"] else song
        report.setdefault("timing", {})[lv.filename] = ("plain grid" if timing_of[lv.filename] is plain else "BPMInfo tempo map") \
            + f" (median {1000 * min(fit.values()):.0f} ms from the music)"
    return timing_of


def object_span(song, timing_of: dict) -> tuple[float, float] | None:
    """(the first object, where the last one ends) in seconds of the song's audio, over every level:
    blocks, bombs, walls and the tails of arcs and chains, as bsmap.object_end counts them (lights do not
    count; until 1.9.1 the tails did not either, so a cut end could go into an arc). None when no level
    has any."""
    lo = hi = None
    for lv in song.levels:
        tm, ch = timing_of.get(lv.filename, song), lv.bpm_changes
        starts = [tm.beat_to_sec(o.b, ch) + song.song_offset for o in (*lv.notes, *lv.bombs, *lv.walls)]
        if not starts:
            continue
        raw = lv.raw or {}
        tails = [o.get("tb", 0) for k in ("sliders", "burstSliders", "arcs", "chains") for o in raw.get(k, [])
                 if isinstance(o, dict)] + [o.get("_tailTime", 0) for o in raw.get("_sliders", []) if isinstance(o, dict)]
        ends = starts + [tm.beat_to_sec(w.b + max(w.d, 0), ch) + song.song_offset for w in lv.walls] \
            + [tm.beat_to_sec(float(tb), ch) + song.song_offset for tb in tails]
        lo = min(starts) if lo is None else min(lo, min(starts))
        hi = max(ends) if hi is None else max(hi, max(ends))
    return None if lo is None else (lo, hi)


def move_levels(song, folder: Path, f, timing_of: dict) -> tuple[dict, dict]:
    """Every level (all modes, lights included) and v4 lightshow file with each object moved to
    f(its time): seconds on the old recording to seconds on the new one, None where the new one
    does not have it (the object is dropped); one tempo from here on, and no audio offset (the new
    Info.dat has _songTimeOffset 0: until 1.9.1 the old offset was taken off each object again, so a
    song that had one came out that much early).
    Returns ({file: level JSON}, {level file: (blocks kept, blocks dropped)})."""
    v4 = song.info_version.startswith("4")

    def to_new(beat):
        tn = f(song.beat_to_sec(beat))
        return None if tn is None else round(tn * song.bpm / 60.0, 4)
    files, conv_note = {}, {}
    for lv in song.levels:
        if lv.version.startswith("4"):                  # (a v4 Info.dat can sit over older level files)
            raw, kept, dropped = convert_v4(lv.raw, to_new, "level")
        else:
            raw, kept, dropped = convert_raw(lv, timing_of.get(lv.filename, song), f, song.bpm, 0.0)
        files[lv.filename] = raw
        conv_note[lv.filename] = (kept, dropped)
    if v4:                                           # the shared lightshow files
        for e in song.info.get("difficultyBeatmaps", []):
            ls = e.get("lightshowDataFilename")
            if ls and ls not in files and (folder / ls).exists():
                raw = json.loads((folder / ls).read_text(encoding="utf-8-sig"))
                files[ls] = convert_v4(raw, to_new, "lightshow")[0]
    return files, conv_note


def moved_lyrics(folder: Path, f) -> str | None:
    """The song's timed lyrics (.bsmapper/lyrics.lrc) with every time moved by f; a line whose
    moment the new recording does not have is left out. None when the song has none."""
    from create_song import move_lrc
    p = folder / ".bsmapper" / "lyrics.lrc"
    return move_lrc(p.read_text(encoding="utf-8-sig"), f) if p.exists() else None


def moved_lyric_moves(folder: Path, f) -> str | None:
    """Where the song's last build found its lyric lines sung (create_song.LYRIC_MOVES_FILE) with every
    time moved by f, as moved_lyrics moves the lyrics (a line f drops goes). None when there is none."""
    from create_song import LYRIC_MOVES_FILE
    p = folder / ".bsmapper" / LYRIC_MOVES_FILE
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    out = []
    for x in data.get("lines") or []:
        t, to = f(float(x["t"])), f(float(x["to"]))
        end = f(float(x["end"])) if "end" in x else None   # (a line ended where the voice stops)
        if t is not None and to is not None:
            y = {**x, "t": round(max(0.0, t), 2), "to": round(max(0.0, to), 3)}
            if "end" in x:
                y.pop("end")
                if end is not None:
                    y["end"] = round(max(0.0, end), 3)
            out.append(y)
    return json.dumps({**data, "lines": out}, indent=1, ensure_ascii=False)


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def map_moves(c: dict | None, f) -> tuple[dict | None, list[str]]:
    """A moves file (song-moves.md) with its times moved by f onto the new recording, as the lyrics move:
    each section's from/to, the places a words section leaves out, the bar line and the bar changes (song
    times). A section the new recording has only part of keeps that part; one it does not have, a place
    left out or a bar line it does not have, goes. Returns (the moves, what went)."""
    import figures as FG
    if not c:
        return c, []
    out, gone = dict(c), []

    def at(v):
        t = f(FG.parse_time(v))
        return None if t is None else _mmss(max(0.0, t))

    def span(v0, v1):
        t0, t1 = FG.parse_time(v0), FG.parse_time(v1)
        n = max(1, int((t1 - t0) / 0.1))
        got = [g for g in (f(t0 + (t1 - t0) * k / n) for k in range(n + 1)) if g is not None]
        return (_mmss(max(0.0, got[0])), _mmss(got[-1])) if got and got[-1] > got[0] else None
    if isinstance(c.get("sections"), list):
        secs = []
        for sec in c["sections"]:
            try:
                if isinstance(sec, dict) and "from" in sec and "to" in sec:
                    sp = span(sec["from"], sec["to"])
                    if sp is None:
                        gone.append(f"the section {sec['from']}-{sec['to']}")
                        continue
                    sec = {**sec, "from": sp[0], "to": sp[1]}
                elif isinstance(sec, dict) and isinstance(sec.get("except"), list):
                    sec = {**sec, "except": [m for m in (at(v) for v in sec["except"]) if m is not None]}
            except (TypeError, ValueError):
                pass                                        # (check_moves says what is wrong with it)
            secs.append(sec)
        out["sections"] = secs
    try:
        if c.get("bar_line") is not None:
            b = at(c["bar_line"])
            if b is None:
                out.pop("bar_line")
                gone.append(f"the bar line {c['bar_line']} (set it again: song-moves.md)")
            else:
                out["bar_line"] = b
        if isinstance(c.get("bar_changes"), list):
            ch = [(v, at(v)) for v in c["bar_changes"]]
            out["bar_changes"] = [m for _, m in ch if m is not None]
            gone += [f"the bar change {v}" for v, m in ch if m is None]
    except (TypeError, ValueError):
        pass
    return out, gone


def moves_extra(folder: Path, f, report: dict) -> dict:
    """The song's saved moves (.bsmapper/moves.json) on the new timeline, when they have times (until
    1.9.1 they stayed on the old one: every section and the bar line a lead-in's length early); the
    report's "moves" says so, and what the new recording does not have."""
    p = folder / ".bsmapper" / "moves.json"
    if not p.is_file():
        return {}
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report["moves"] = "not moved: not a moves file that can be read (song-moves.md)"
        return {}
    new, gone = map_moves(c, f) if isinstance(c, dict) else (c, [])
    if new == c:
        return {}
    report["moves"] = "moved with the recording" + (f" (not in the new recording, left out: {'; '.join(gone)})" if gone else "")
    return {".bsmapper/moves.json": json.dumps(new, indent=1, ensure_ascii=False)}


def lyrics_extra(folder: Path, f) -> dict:
    """The song's saved lyrics, and where its build found their lines sung, on the new timeline."""
    from create_song import LYRIC_MOVES_FILE
    extra = {}
    lyr = moved_lyrics(folder, f)
    if lyr:
        extra[".bsmapper/lyrics.lrc"] = lyr
        mv = moved_lyric_moves(folder, f)
        if mv:
            extra[".bsmapper/" + LYRIC_MOVES_FILE] = mv
    return extra


def write_moved(folder: Path, song, files: dict, audio_src: Path, f, duration: float, report: dict,
                extra: dict | None = None) -> None:
    """Write the song on its new timeline: the old audio and the old files wait in the pending folder
    (with the song's restore point, which belongs to the old timing), audio_src becomes song.egg,
    Info.dat (and BPMInfo.dat, or v4 AudioData.dat) follow it. extra: {path in the song folder: text,
    or a function that makes it once song.egg is written}, written as well (the lyrics and moves on the
    new timeline, notes). All or nothing: when a step fails, the song is put back as it was."""
    extra = extra or {}
    pend = pending_dir(folder)
    man = {"when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "moved": [], "written": [], "restore_point": [],
           "complete": False, **({"no_folder": True} if not pend.parent.exists() else {})}
    (pend / "files").mkdir(parents=True)
    (pend / "restore_point").mkdir()
    try:
        _write_moved(folder, song, files, audio_src, f, duration, report, extra, man)
    except BaseException:
        # (a file the game holds open, a full disk...): the song goes back as it was
        put_back(folder, man)
        raise


def _write_moved(folder, song, files, audio_src, f, duration, report, extra, man) -> None:
    from create_song import write_audio
    v4 = song.info_version.startswith("4")
    pend = pending_dir(folder)
    moved, written, restore_point = man["moved"], man["written"], man["restore_point"]
    olds = {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT}
    olds |= {song.info_path.name} | set(files) | {n for n in extra if "/" not in n}
    if v4:
        ad = song.info.get("audio", {}).get("audioDataFilename")
        if ad and (folder / ad).exists():
            olds.add(ad)
    bpminfo = next((p.name for p in folder.iterdir() if p.name.lower() == "bpminfo.dat"), None)
    if bpminfo:
        olds.add(bpminfo)
    for name in sorted(olds):
        if (folder / name).exists():
            shutil.move(_long(folder / name), _long(pend / "files" / name))
            moved.append(name)
    # (one of the song's own files written anew here, its moves on the new timeline: the old one waits too,
    # for --undo; until 1.9.1 --undo deleted it)
    rewritten = {n.split("/", 1)[1] for n in extra if n.startswith(".bsmapper/")}
    bs = folder / ".bsmapper"
    for p in sorted(bs.iterdir()) if bs.exists() else []:
        if p.name not in KEEP_IN_BSMAPPER or p.name in rewritten:
            shutil.move(_long(p), _long(pend / "restore_point" / p.name))
            restore_point.append(p.name)
    man["before"] = _listing(folder)
    _save_record(folder, man)
    # (each file counted as written before it is: one half written when a step fails goes too; until 1.9.1 a
    # half-written song.egg stayed when the old audio had another name)
    written.append("song.egg")
    report["audio"] = write_audio(audio_src, folder / "song.egg")
    for name, raw in files.items():
        written.append(name)
        (folder / name).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
    for name, text in extra.items():
        written.append(name)
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text() if callable(text) else text, encoding="utf-8")
    info = copy.deepcopy(song.info)
    if v4:
        au = info.setdefault("audio", {})
        prev_new = f(float(au.get("previewStartTime", 0)))
        au["songFilename"] = "song.egg"
        au["songDuration"] = round(duration, 3)
        if prev_new is not None:
            au["previewStartTime"] = round(prev_new, 2)
        info["songPreviewFilename"] = "song.egg"
        import soundfile as sf
        si = sf.info(str(folder / "song.egg"))
        name = au.get("audioDataFilename") or "AudioData.dat"
        au["audioDataFilename"] = name
        written.append(name)
        (folder / name).write_text(json.dumps({
            "version": "4.0.0", "songChecksum": "", "songSampleCount": int(si.frames), "songFrequency": int(si.samplerate),
            "bpmData": [{"si": 0, "ei": int(si.frames), "sb": 0, "eb": round(si.frames / si.samplerate * song.bpm / 60.0, 6)}],
            "lufsData": []}, indent=2), encoding="utf-8")
    else:
        if bpminfo:                                  # one tempo now, over the new recording
            import soundfile as sf
            si = sf.info(str(folder / "song.egg"))
            written.append(bpminfo)
            (folder / bpminfo).write_text(json.dumps({
                "_version": "2.0.0", "_songSampleCount": int(si.frames), "_songFrequency": int(si.samplerate),
                "_regions": [{"_startSampleIndex": 0, "_endSampleIndex": int(si.frames), "_startBeat": 0.0,
                              "_endBeat": round(si.frames / si.samplerate * song.bpm / 60.0, 6)}]}, indent=2), encoding="utf-8")
        prev_new = f(float(info.get("_previewStartTime", 0) or 0))
        info["_songFilename"] = "song.egg"
        if prev_new is not None:
            info["_previewStartTime"] = round(prev_new, 2)
        info["_songTimeOffset"] = 0
    written.append(song.info_path.name)
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    man.update({"written": sorted(set(written)), "complete": True, "report": report})
    _save_record(folder, man)


def level_problems(folder: Path, report: dict) -> None:
    """Each level's blocks now and the preview's problems in it, into report["levels"]."""
    import preview
    for lv in load_song(folder).levels:
        name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.characteristic}-{lv.difficulty}"
        probs = preview.find_problems(lv) if lv.notes else []
        entry = report["levels"].setdefault(name, {"file": lv.filename})
        entry["notes_now"] = len(lv.notes)
        entry["problems"] = sum(p["sev"] == "error" for p in probs)


# ---------------------------------------------------------------------------
# after a lead-in: the openings of the generated levels
# ---------------------------------------------------------------------------
OPENING_GAP_BEATS = 1.0    # a filled opening ends at least this long before the level's own first object
JOIN_CHECK_S = 2.0         # (the preview's problems are compared up to this far past that object)
OPENING_KEYS = ("_notes", "colorNotes", "sliders", "burstSliders")   # blocks, arcs and chains


def _with_raw(song, lv, raw: dict):
    """A copy of the level with its objects read from raw (for the preview's checks)."""
    from bsmap import parse_beatmap
    l2 = copy.copy(lv)
    l2.raw = raw
    _, l2.notes, l2.bombs, l2.walls, l2.arcs, l2.chains, _ = parse_beatmap(raw)
    return song.timeline(l2)


def generated_levels(song) -> list:
    """The song's Standard levels this plugin made (generated), with blocks."""
    return [lv for lv in song.levels if lv.characteristic == "Standard" and lv.generated and lv.notes]


def _join_flows(lv, first: float, diff: str) -> bool:
    """Does each hand flow from its last swing before `first` (the added opening) into its first
    one from there (the level's own), by the generator's rule: a hand that rested less than
    placement.RESET_S cuts the other way (forehand after backhand), turning 90 degrees or more
    when quicker than a second? (A dot goes either way.)"""
    import placement as P
    from metrics import swing_dir, swings
    rest = P.RESET_S.get(diff, max(P.RESET_S.values()))
    for c in (0, 1):
        sws = [s for s in swings(lv.notes) if s[0].c == c]
        added = [s for s in sws if s[-1].t < first - 1e-3]
        own = [s for s in sws if s[0].t >= first - 1e-3]
        if not added or not own:
            continue
        da, db, dt = swing_dir(added[-1]), swing_dir(own[0]), own[0][0].t - added[-1][-1].t
        if 8 in (da, db) or dt >= rest:
            continue
        if (da in P.FORE[c]) == (db in P.FORE[c]) or (dt < min(P.TURN_WINDOW_S, rest) and P.turn_angle(da, db) < 90.0):
            return False
    return True


def _v4_add(raw: dict, data: dict, pick: dict) -> dict:
    """A copy of the v4 level raw with the picked blocks, arcs and chains of the v4 level data added
    (their rows copied into raw's tables)."""
    out = copy.deepcopy(raw)

    def row(table: str, r: dict) -> int:
        rows = out.setdefault(table, [])
        if r in rows:
            return rows.index(r)
        rows.append(copy.deepcopy(r))
        return len(rows) - 1
    nd = data.get("colorNotesData", [])
    for o in pick.get("colorNotes", []):
        out.setdefault("colorNotes", []).append({**o, "i": row("colorNotesData", nd[o["i"]])})
    for o in pick.get("arcs", []):
        out.setdefault("arcs", []).append({**o, "hi": row("colorNotesData", nd[o["hi"]]), "ti": row("colorNotesData", nd[o["ti"]]),
                                           "ai": row("arcsData", data["arcsData"][o["ai"]])})
    for o in pick.get("chains", []):
        out.setdefault("chains", []).append({**o, "i": row("colorNotesData", nd[o["i"]]),
                                             "ci": row("chainsData", data["chainsData"][o["ci"]])})
    for k, t in (("colorNotes", "b"), ("arcs", "hb"), ("chains", "hb")):
        if k in out:
            out[k].sort(key=lambda o: o.get(t, 0))
    return out


def fill_openings(folder: Path) -> dict:
    """After a lead-in, the generated levels (this plugin's, made while the song had none) leave out
    the music's first seconds. Each gets its opening from the audio, the rest of the level staying as
    it is: from the level create_song.py --into --replace would make now (the same beat grid, moves,
    lyrics and tuning), its blocks, arcs and chains up to OPENING_GAP_BEATS before the level's own
    first object; the last of them are left out until each hand flows into the level's own first cut
    as in a generated level (_join_flows) and the join has no problem the level did not have
    (crossovers, hidden blocks...). Human-made levels are not touched. Returns {difficulty: what was
    added}."""
    import create_song as CS
    import elements as E
    import preview
    song = load_song(folder)
    gens = generated_levels(song)
    if not gens:
        return {}
    args = CS.make_parser().parse_args(["--into", str(folder), "--replace"])
    a, bpm, beats, _, fresh, _, _ = CS.build_into(folder, song, args, [lv.difficulty for lv in gens])
    if abs(bpm - song.bpm) > 1e-6:
        return {lv.difficulty: f"not filled: the levels were made at {bpm} BPM, not the song's {song.bpm}" for lv in gens}
    beat_s = 60.0 / bpm
    out = {}
    for lv in gens:
        new = fresh.get(lv.difficulty)
        if new is None:
            continue
        first = min(o.t for o in (*lv.notes, *lv.bombs, *lv.walls))
        cut = first - OPENING_GAP_BEATS * beat_s
        v4 = lv.version.startswith("4")          # (the level's own file: a v4 Info.dat can sit over older ones)
        if v4:                                   # (one tempo since the lead-in: a beat is beat_s everywhere)
            CS.remap_beats(new, song, bpm)
            data = E.beatmap_v4(new.notes, new.walls, new.bombs, new.raw.get("sliders", []), new.raw.get("burstSliders", []),
                                str(lv.raw.get("version", "4.0.0")))
            span = lambda o: (o.get("b", o.get("hb", 0)) * beat_s, o.get("tb", o.get("b", o.get("hb", 0))) * beat_s)  # noqa: E731
            keys = ("colorNotes", "arcs", "chains")
        else:
            data = CS.level_data(new, "v2" if lv.version.startswith("2") else "v3", beats, a, bpm,
                                 env=preview.environment_of(song, lv))
            span = lambda o: _span(o, bpm)  # noqa: E731
            keys = OPENING_KEYS
        take = {k: [o for o in data.get(k, []) if isinstance(o, dict) and (k != "_notes" or o.get("_type") in (0, 1))
                    and span(o)[1] <= cut + 1e-3] for k in keys}
        cubes = [o for k in ("_notes", "colorNotes") for o in take.get(k, [])]
        moments = sorted({round(span(o)[0], 4) for o in cubes})

        def merged(end: float) -> dict:
            pick = {k: [o for o in objs if span(o)[1] <= end + 1e-3] for k, objs in take.items()}
            if v4:
                return _v4_add(lv.raw, data, pick)
            raw = copy.deepcopy(lv.raw)
            for k, objs in pick.items():
                if objs:
                    raw[k] = sorted(list(raw.get(k, [])) + copy.deepcopy(objs), key=lambda o: span(o)[0])
            return raw
        base = sum(p["t"] <= first + JOIN_CHECK_S for p in preview.find_problems(lv))
        left_out, raw = 0, None
        while moments:
            raw = merged(moments[-1])
            l2 = _with_raw(song, lv, raw)
            if (_join_flows(l2, first, lv.difficulty)
                    and sum(p["t"] <= first + JOIN_CHECK_S for p in preview.find_problems(l2)) <= base):
                break
            moments.pop()
            left_out += 1
        entry = {"own_first_s": round(first, 2), "cubes": 0}
        if moments:
            (folder / lv.filename).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
            entry.update({"cubes": sum(span(o)[0] <= moments[-1] + 1e-3 for o in cubes),
                          "from_s": round(moments[0], 2), "to_s": round(moments[-1], 2)})
        if left_out:
            entry["left_out_at_join"] = left_out
        out[lv.difficulty] = entry
    return out


# ---------------------------------------------------------------------------
def offset_fix(folder, audio: str) -> str:
    """The command that works a v2 song's time offset (_songTimeOffset) into its levels, for the tools that
    leave such a song (create_song.py --into, ladder.py, upgrade_song.py): the song swapped onto a copy of its
    own audio. It lines up with itself, so every object moves by the offset and sounds when it did, and the
    new Info.dat has _songTimeOffset 0 (the self-test's editors_r1_offset_checks; until 1.9.1 the tools asked
    the user for audio)."""
    folder = Path(folder)
    return (f'swap_audio.py "{folder}" "{folder / audio}" works it into every level and sets it to 0: the song onto '
            "its own audio, each object sounding when it did, the audio at the game's loudness as in every swap "
            "(ask the user; check the song, then --finish)")


def swap(folder: Path, src: Path, dry_run: bool = False, no_fill: bool = False) -> dict:
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap or lead-in is still waiting; --finish or --undo it first.")
    song = load_song(folder)
    v4 = song.info_version.startswith("4")
    if v4 and len(song.regions) > 1:
        sys.exit(f"{folder.name}: v4 song with tempo changes; not supported yet.")
    old_audio = folder / song.song_file
    new_a, old_a = A.analyze(src), A.analyze(old_audio)
    f, share, summary, gaps = line_up(new_a, old_a)
    report = {"song": folder.name, "new_audio": src.name, "old_s": round(old_a.duration, 1), "new_s": round(new_a.duration, 1),
              "lines_up": round(share, 2), "pieces": summary,
              "filled_s": [[round(a, 1), round(b, 1)] for a, b in gaps] if not no_fill else [],
              "not_in_new_recording": [], "levels": {}}
    if share < 0.5:
        report["refused"] = (f"only {share:.0%} of the old recording lines up with the new one: not the same recording. "
                             "Use --remake to make the levels again from the new audio (keeping the old mapper's style)")
        return report
    shifts = [p["shift_ms"] for p in summary]
    report["kind"] = ("same edit, shifted by %d ms" % shifts[0] if max(shifts) - min(shifts) <= 100 and not gaps
                      else "different edit: lined up part by part" + (", new parts filled" if gaps and not no_fill else ""))
    # parts of the old recording that the new one does not have
    runs, t = [], 0.0
    while t <= old_a.duration:
        if f(t) is None and old_a.loudness(t, t + 0.25) > 0.05:
            if runs and t - runs[-1][1] <= 0.5:
                runs[-1][1] = t
            else:
                runs.append([t, t])
        t += 0.25
    report["not_in_new_recording"] = [[round(a, 1), round(b + 0.25, 1)] for a, b in runs if b - a >= 1.0]

    # 1. every level onto the new timing (same BPM; one tempo from here on)
    timing_of = level_timing(song, old_a, report)
    files, conv_note = move_levels(song, folder, f, timing_of)
    extra = {**lyrics_extra(folder, f), **moves_extra(folder, f, report)}   # (the song's lyrics and moves too)

    # 2. fill the new parts
    filled = {}
    if gaps and not no_fill:
        filled = fill_parts(song, folder, files, gaps, src, new_a, f, timing_of, report)

    for lv in song.levels:
        kept, dropped = conv_note[lv.filename]
        name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.characteristic}-{lv.difficulty}"
        report["levels"][name] = {"file": lv.filename, "notes_moved": kept, "notes_dropped": dropped,
                                  "notes_filled": filled.get(lv.filename, 0)}
    if dry_run:
        return report

    # 3. write: old files wait in the pending folder; the new audio is song.egg (read from a copy when it is
    # in the song's folder: the old audio files go to the pending folder)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        if src.resolve().parent == folder.resolve():
            src = Path(shutil.copy2(src, Path(td) / src.name))
        write_moved(folder, song, files, src, f, new_a.duration, report, extra or None)
    # problems in the result, and whether the filled parts are on the beat like the rest (a check that stops
    # puts the song back as it was before the swap too: until 1.9.1 the swap then waited, with no report)
    try:
        if filled and any(filled.values()):
            report["timing"] = timing_check(folder, gaps, new_a)
        level_problems(folder, report)
    except BaseException:
        put_back(folder, _read_record(folder))
        raise
    return report


def _ms_bins(y, sr: int, rate: float = 1000.0):
    """y (mono samples) averaged over bins of 1/rate s, at any sample rate: a low-passed copy to line up."""
    import numpy as np
    cs = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    step = sr / rate
    pos = np.arange(int(len(y) / step) + 1) * step
    i = np.minimum(pos.astype(np.int64), len(cs) - 2)
    c = cs[i] + (cs[i + 1] - cs[i]) * (pos - i)
    return np.diff(c) / step


def copy_offset(src: Path, old: Path) -> dict:
    """How much later src sounds than old (the song's audio) when src is another copy of the same
    recording and edit (the file the song's audio was converted from, another rip or master): the
    whole recordings lined up to the millisecond, then three stretches of COPY_WINDOW_S sample by
    sample, whose offsets must agree within COPY_LAG_S at a correlation of COPY_MATCH or more, and the
    music must start and end at the same moments. Returns {"offset_s", "match" (the lowest
    correlation), "stretches"}; exits with the reason when src is not such a copy (another edit, a rip
    that drifts: a swap lines those up part by part)."""
    import numpy as np
    import soundfile as sf
    from create_song import silence_edges
    ys, srs = sf.read(str(src), dtype="float32", always_2d=True)
    yo, sro = sf.read(str(old), dtype="float32", always_2d=True)
    es, eo = silence_edges(ys, srs), silence_edges(yo, sro)
    ys, yo = ys.mean(axis=1), yo.mean(axis=1)
    why = f"{src.name} is not a copy of the same recording and edit as the song's audio"
    instead = "Swap it in instead (the same command without --lead-in), then give the song its lead-in."
    if es is None or eo is None:
        sys.exit(f"{why}: one of them is silent or too short. {instead}")
    bs, bo = _ms_bins(ys, srs), _ms_bins(yo, sro)
    m = 1 << (len(bs) + len(bo)).bit_length()
    c = np.fft.irfft(np.fft.rfft(bs, m) * np.conj(np.fft.rfft(bo, m)), m)
    k = int(np.argmax(c))
    lag = (k if k < m // 2 else k - m) / 1000.0                    # (src time = old time + lag)
    dur_o, dur_s = len(yo) / sro, len(ys) / srs
    w = min(COPY_WINDOW_S, dur_o / 4)
    n, reach = int(w * srs), int(0.005 * srs)
    lo, hi = max(0.0, 0.01 - lag), min(dur_o - w, dur_s - lag - w - 0.01) - 0.01
    lags, matches = [], []
    for at in (0.15, 0.5, 0.85) if hi > lo else ():
        i0 = int((lo + at * (hi - lo)) * sro)
        t0 = i0 / sro                                                # (on the song's own samples)
        seg_o = yo[i0:i0 + int(w * sro) + 2]
        if sro != srs:
            seg_o = np.interp(t0 + np.arange(n) / srs, t0 + np.arange(len(seg_o)) / sro, seg_o)
        seg_o = seg_o[:n]
        s0 = int(round((t0 + lag) * srs)) - reach
        if len(seg_o) < n or float(np.sqrt(np.mean(seg_o ** 2))) < 1e-4 or s0 < 0 or s0 + n + 2 * reach > len(ys):
            continue                                                 # (a silent stretch tells nothing)
        seg_s = ys[s0:s0 + n + 2 * reach]
        mm = 1 << (len(seg_s) + n).bit_length()
        cc = np.fft.irfft(np.fft.rfft(seg_s, mm) * np.conj(np.fft.rfft(seg_o, mm)), mm)[:2 * reach + 1]
        j = int(np.argmax(cc))
        norm = float(np.linalg.norm(seg_o) * np.linalg.norm(seg_s[j:j + n]))
        lags.append((s0 + j) / srs - t0)
        matches.append(float(cc[j]) / norm if norm else 0.0)
    if len(lags) < 2 or min(matches) < COPY_MATCH or max(lags) - min(lags) > COPY_LAG_S:
        sys.exit(f"{why} (stretches of it match {[round(x, 2) for x in matches]} at "
                 f"{[round(x * 1000, 1) for x in lags]} ms). {instead}")
    offset = float(np.median(lags))
    start = es[0] - offset - eo[0]
    end = (dur_s - es[1] - offset) - (dur_o - eo[1])
    if abs(start) > 0.25 or abs(end) > 1.0:
        sys.exit(f"{why}: its music starts {start:+.2f} s and ends {end:+.2f} s from the song's. {instead}")
    return {"offset_s": offset, "match": min(matches), "stretches": len(lags)}


def _lined_up_copy(src: Path, offset_s: float, workdir: Path) -> Path:
    """src moved offset_s earlier (cut from its start, or silence added before it when negative), so
    its music sounds when the song's audio has it: src itself when that is under half a sample."""
    import numpy as np
    import soundfile as sf
    k = int(round(offset_s * sf.info(str(src)).samplerate))
    if k == 0:
        return src
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    y = y[k:] if k > 0 else np.concatenate([np.zeros((-k, y.shape[1]), np.float32), y])
    dst = Path(workdir) / "copy.lined-up.wav"
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=y.shape[1], format="WAV", subtype="FLOAT") as fh:
        for i in range(0, len(y), 65536):
            fh.write(y[i:i + 65536])
    return dst


def louder_db(old: Path, new: Path) -> float:
    """How much louder (dB, integrated loudness) the audio file `new` is than `old`; 0 when either is silent."""
    import loudness as LD
    import soundfile as sf
    lo = [LD.integrated(*sf.read(str(p), dtype="float32", always_2d=True)) for p in (old, new)]
    return round(lo[1] - lo[0], 2) if min(lo) > -70.0 else 0.0


def lead_in(folder: Path, dry_run: bool = False, fill: bool = True, src: Path | None = None) -> dict:
    """Give a song that already has levels the lead-in a new song gets (create_song.prepare_audio):
    silence added at its start so the music begins about LEAD_IN_S in, a too long silence at its
    start cut and its end cut to TAIL_KEEP_S after the music is last heard (a quiet tail, a fade past
    hearing, faded out over it; never into the levels), and every object of every level (lights, the lyrics,
    a Cinema video's offset) moved by exactly as much: a whole number of beats, so each level keeps
    its beat grid. The generated levels then get their opening from the audio (fill_openings; not
    with fill=False). The old audio and files wait in the pending folder, as after a swap.
    With src, another copy of the song's recording and edit (copy_offset: the file its audio was
    converted from, a better rip), the new audio is made from src lined up with the song's audio, not
    from the song's audio: encoded once, from src, and written even when no lead-in is needed."""
    import tempfile
    import soundfile as sf
    import vocals
    from create_song import LEAD_IN_S, prepare_audio
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap or lead-in is still waiting; --finish or --undo it first.")
    song = load_song(folder)
    v4 = song.info_version.startswith("4")
    if v4 and len(song.regions) > 1:
        sys.exit(f"{folder.name}: v4 song with tempo changes; not supported yet.")
    old_audio = folder / song.song_file
    report = {"song": folder.name}
    copy_ = None
    if src is not None:                         # (exits when it is not a copy of the same recording and edit)
        copy_ = copy_offset(src, old_audio)
        report["source"] = {"file": src.name, "offset_ms": round(copy_["offset_s"] * 1000, 2),
                            "match": round(copy_["match"], 3)}
    timing_of = level_timing(song, lambda: A.analyze(old_audio), report)
    span = object_span(song, timing_of)
    beat_s = 60.0 / song.bpm
    with tempfile.TemporaryDirectory() as td:
        base = _lined_up_copy(src, copy_["offset_s"], Path(td)) if copy_ else old_audio
        new_src, prep = prepare_audio(base, Path(td), keep=span, beat_s=beat_s)
        report.update({"music_started_s": prep.get("head_silence_s"), "silence_at_end_s": prep.get("tail_silence_s"),
                       "first_object_s": round(span[0], 2) if span else None})
        if copy_ is None and Path(new_src) == old_audio:
            report["lead_in"] = (f"nothing to change: the music starts {prep.get('head_silence_s', 0):.1f} s in "
                                 f"(a lead-in is {LEAD_IN_S:.0f} s)" if prep else "nothing to change (the audio is too short or silent to tell)")
            return report
        shift = prep.get("shift_s", 0.0)
        if copy_ and not shift:
            report["lead_in"] = (f"none needed (the music starts {prep.get('head_silence_s', 0):.1f} s in): "
                                 f"only the audio is made again, from {src.name}")
        if Path(new_src).resolve().parent == folder.resolve():   # (a copy kept in the song's folder: the old
            new_src = Path(shutil.copy2(new_src, Path(td) / Path(new_src).name))   # audio files go to the pending folder)
        si = sf.info(str(new_src))
        dur = si.frames / si.samplerate

        def f(t):
            # (what a cut start or end leaves out goes: lights, lyric lines; until 1.9.1 a cut start piled them up at 0)
            tn = t + shift
            return None if tn > dur + 1e-3 or tn < -1e-3 else max(0.0, tn)
        report.update({"lead_in_s": round(shift, 3), "lead_in_beats": prep.get("shift_beats", 0),
                       "music_starts_s": round(prep.get("head_silence_s", 0.0) + shift, 2), "cut_end_s": prep.get("cut_end_s", 0.0),
                       "first_object_now_s": round(span[0] + shift, 2) if span else None, "levels": {}})
        files, conv_note = move_levels(song, folder, f, timing_of)
        for lv in song.levels:
            kept, dropped = conv_note[lv.filename]
            name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.characteristic}-{lv.difficulty}"
            report["levels"][name] = {"file": lv.filename, "notes_moved": kept, "notes_dropped": dropped}
        if dry_run:
            gens = generated_levels(song) if fill and shift > 0 else []
            if gens:
                report["opening"] = ("the generated levels get their opening from the audio once the lead-in is written: "
                                     + ", ".join(lv.difficulty for lv in gens))
            return report
        extra = lyrics_extra(folder, f)
        report["lyrics"] = "moved" if extra else "none"
        extra.update(moves_extra(folder, f, report))       # (the song's moves: their sections and bar line)
        # the sounds the checks heard in the old recording move with it (timing.carried_sounds): the
        # same music, shifted by whole beats, not whole analysis frames, and encoded again, puts some
        # faint hits just under the onset picker's bar, and blocks on them would read as on no sound
        import timing as TM
        old_music = TM.music_of(old_audio)
        if old_music is not None:
            def sounds() -> str:
                egg = folder / "song.egg"

                def moved(ons):
                    return [round(float(t) + shift, 4) for t in ons if 0.0 <= float(t) + shift <= dur]
                return json.dumps({"audio": egg.name, "size": egg.stat().st_size, "crc": TM.file_crc(egg),
                                   "from": old_audio.name, "lead_in_s": round(shift, 6), "mix": moved(old_music.mix_onsets),
                                   "voice": moved(old_music.voice_onsets) if old_music.voice is not None else None})
            extra[".bsmapper/" + TM.SOUNDS_FILE] = sounds
        ap = folder / ".bsmapper" / "audio_prep.json"
        before = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
        # (shift_s: how much later everything sounds than in the source, for lyrics timed to it)
        source, src_shift = ((src.name, shift - copy_["offset_s"]) if copy_
                             else (before.get("source", song.song_file), before.get("shift_s", 0.0) + shift))
        extra[".bsmapper/audio_prep.json"] = json.dumps({**prep, "source": source, "shift_s": round(src_shift, 6),
                                                         "lead_in_s": round(shift, 6)}, indent=1)
        cin = folder / "cinema-video.json"
        if cin.exists():
            try:
                cv = json.loads(cin.read_text(encoding="utf-8-sig"))
                old_off = cv.get("offset", 0)
                cv["offset"] = int(round(old_off - shift * 1000))   # (Cinema: video time = song time + offset)
                extra["cinema-video.json"] = json.dumps(cv, indent=2, ensure_ascii=False)
                report["cinema_offset_ms"] = [old_off, cv["offset"]]
            except Exception as e:  # noqa: BLE001
                report["cinema_offset_ms"] = f"not moved ({e.__class__.__name__}): fix the video's offset by hand"
        write_moved(folder, song, files, new_src, f, dur, report, extra)
    # (a step after the write that stops, an exit or a check that fails, puts the song back as it was before the
    # lead-in: until 1.9.1 the lead-in then waited, with no report; an error in the voice's move or the openings
    # is said in the report, the lead-in kept)
    try:
        _after_lead_in(folder, report, old_audio, copy_, shift, dur, fill)
    except BaseException:
        put_back(folder, _read_record(folder))
        raise
    return report


def _after_lead_in(folder: Path, report: dict, old_audio: Path, copy_, shift: float, dur: float, fill: bool) -> None:
    """lead_in's steps after its write: the separated voice moved, the openings filled, the problems now."""
    import vocals
    # the voice separated from the old audio moves with it (it is not separated again), as much louder as the
    # new audio is than the old: made from the song's audio, what write_audio did; from a copy, the two files'
    # loudness (until 1.9.1 write_audio's gain there too, which is the copy's)
    old_now = pending_dir(folder) / "files" / old_audio.name
    try:
        gain = (louder_db(Path(_long(old_now)), folder / "song.egg") if copy_ else
                float(((report.get("audio") or {}).get("loudness") or {}).get("gain_db", 0.0) or 0.0))
        report["voice"] = ("moved with the audio" if vocals.carry_over(Path(_long(old_now)), folder / "song.egg", shift, dur, gain)
                           else "none separated yet")
    except Exception as e:  # noqa: BLE001  (the cache only: the lead-in itself is written)
        report["voice"] = f"not moved ({e.__class__.__name__}): it is separated again when a level is built"
    if fill and shift > 0:
        try:
            # (all filled or none: one that fails leaves those before it as they were too; until 1.9.1 they
            # stayed filled under a report that said none was)
            import restore
            with restore.all_or_nothing(folder, _song_files(folder)):
                report["opening"] = fill_openings(folder)
        except Exception as e:  # noqa: BLE001  (the lead-in is written, the openings as they were: --undo still puts everything back)
            report["opening"] = (f"not filled ({e.__class__.__name__}: {e}); the generated levels leave out the music's "
                                 "first seconds: --undo, or build them again with create_song.py --into --replace after --finish")
    level_problems(folder, report)


def undo_tool(folder: Path, what: str, force: bool = False, dry_run: bool = False) -> dict:
    """--retempo --undo, --refill --undo: put back the files `what` changed, as they were before it
    (restore.undo_edits: never over a later change, unless force), and the Info.dat.original --retempo
    made goes when nothing else uses it any more."""
    import restore
    if dry_run:
        files = [e.get("file") for e in restore.load_manifest(folder).get("edited", []) if e.get("what") == what]
        return {"song": folder.name, "undo": "--dry-run: nothing changed", "would_put_back": sorted(set(files))}
    lines = restore.undo_edits(folder, what, force=force)
    man = restore.load_manifest(folder)
    if man and not man.get("generated") and not man.get("edited"):
        # (the song's record now holds nothing: it goes, with the restore point --retempo made for it)
        bs = folder / ".bsmapper"
        if man.get("info_original_by") == what:
            (bs / "Info.dat.original").unlink(missing_ok=True)
        if not (bs / "Info.dat.original").exists():
            (bs / "manifest.json").unlink(missing_ok=True)
    return {"song": folder.name, "undo": lines}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--dry-run", action="store_true", help="say what would be done, change nothing (with every action)")
    ap.add_argument("--no-fill", action="store_true", help="a swap: leave the parts the old recording never had empty; "
                    "a lead-in: leave the generated levels' openings empty")
    ap.add_argument("--undo", action="store_true", help="put back the song as it was before the waiting swap, lead-in or "
                    "remake; with --retempo or --refill: the files that one changed")
    ap.add_argument("--force", action="store_true", help="with --retempo --undo or --refill --undo: put the files back also "
                    "over a change made after it (that change is lost)")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--refill", nargs="?", const="", help="make the filled parts again, e.g. 96.6-194.2,250-260 (seconds)")
    ap.add_argument("--retempo", nargs="?", const="measure", help="give the song its exact BPM without moving anything "
                    "(a number, or nothing to measure it from the audio)")
    ap.add_argument("--remake", action="store_true", help="not the same recording: make the Standard levels again from the new audio")
    ap.add_argument("--no-style", action="store_true", help="with --remake: do not borrow the old human levels' phrases")
    ap.add_argument("--lead-in", action="store_true", help="give a song that starts at once a lead-in of silence (and cut a "
                    "too long silence at its start or end); every level moves with it. With an audio file: the new "
                    "audio is made from that copy of the same recording and edit, not from the song's audio")
    args = ap.parse_args(argv)
    folder = Path(args.folder)
    if args.retempo and args.undo:
        out = undo_tool(folder, RETEMPO, args.force, args.dry_run)
    elif args.retempo:
        out = retempo(folder, None if args.retempo == "measure" else float(args.retempo), args.dry_run)
    elif args.refill is not None and args.undo:
        out = undo_tool(folder, REFILL, args.force, args.dry_run)
    elif args.refill is not None:
        if not args.refill:
            sys.exit("Give the parts to fill again, e.g. --refill 96.6-194.2,250-260 (seconds).")
        gaps = [tuple(float(x) for x in part.split("-")) for part in args.refill.split(",")]
        out = refill(folder, gaps, args.dry_run)
    elif args.lead_in:
        if args.audio and not Path(args.audio).is_file():
            sys.exit(f"{args.audio}: no such audio file")
        out = lead_in(folder, args.dry_run, fill=not args.no_fill, src=Path(args.audio) if args.audio else None)
    elif args.undo:
        out = undo(folder, args.dry_run)
    elif args.finish:
        out = finish(folder, args.dry_run)
    else:
        if not args.audio:
            sys.exit("Give the new audio file.")
        out = (remake(folder, Path(args.audio), not args.no_style, args.dry_run) if args.remake
               else swap(folder, Path(args.audio), args.dry_run, args.no_fill))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
