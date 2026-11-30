"""Put another recording of the same song under a custom song: the player's own copy of the
track (a different rip, master or edit), and move every level onto it.

Usage:
    python swap_audio.py "<song folder>" "<audio file>" [--dry-run] [--no-fill]
    python swap_audio.py "<song folder>" --undo      # put the old audio and levels back
    python swap_audio.py "<song folder>" --finish    # delete the old audio for good
    python swap_audio.py "<song folder>" --refill 96.6-194.2   # make the filled parts again
    python swap_audio.py "<song folder>" "<audio file>" --remake   # not the same recording: new levels
    python swap_audio.py "<song folder>" --retempo [BPM]  # exact BPM, nothing moves (measured if not given)

What it does:
  1. Lines up the old recording with the new one piece by piece (audio.align_pieces), so a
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

The old audio and the old files wait in .bsmapper/audio-swap-pending/ until --finish deletes
them (or --undo puts them back), so the result can be checked first. The song's earlier
restore point (restore.py) belongs to the old timing, so it waits there too and goes with
--finish. Prints a JSON report.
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
from bsmap import DIFF_RANK, load_song  # noqa: E402
from merge import convert_raw, covered_intervals  # noqa: E402

AUDIO_EXT = {".egg", ".ogg", ".mp3", ".wav", ".flac", ".m4a"}
PENDING = "audio-swap-pending"
KEEP_IN_BSMAPPER = {"moves.json", "look.json", PENDING}   # the song's own files, not a restore point
JOIN_REST_S = 1.0     # rest at each join between the old levels and filled parts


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
    """Of each piece's candidate places in the new recording, the ones that make one steady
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
    return raw, kept, dropped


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
    end = o.get("tb", b + max(o.get("d", 0), 0))
    return b * k, end * k


LIGHT_KEYS = {"_events", "basicBeatmapEvents", "colorBoostBeatmapEvents"}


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
    own times onto the new recording (identity when the levels are on it already)."""
    from create_song import build_levels, human_grid, level_data, song_moves
    import elements as E  # noqa: F401  (level_data needs it)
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
    # new parts is closest to the level's own (mappers' "Expert" differ a lot)
    from bsmap import DIFFS
    _, gbpm, beats, _, gen = build_levels(src, list(DIFFS), bpm=song.bpm, a=new_a, choreo=song_moves(folder),
                                          beats_override=grid, title=song.title, artist=song.artist)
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
    # enough (within 25%), so two levels don't get the same cubes there
    picks, last = {}, -1
    for lv in sorted((lv for lv in song.levels if lv.characteristic == "Standard" and lv.notes),
                     key=lambda lv: DIFF_RANK[lv.difficulty]):
        dens = own_nps(lv)
        if not dens:
            continue
        best = min(gen, key=lambda d: off(d, dens))
        up = [d for d in gen if DIFF_RANK[d] > last]
        if up and DIFF_RANK[best] <= last:
            cand = min(up, key=lambda d: off(d, dens))
            if off(cand, dens) <= math.log(1.25):
                best = cand
        picks[lv.filename] = (best, dens)
        last = max(last, DIFF_RANK[best])
    for lv in song.levels:
        raw = files[lv.filename]
        major = lv.version.split(".")[0]
        fmt = "v2" if major == "2" else "v3"
        pick, dens = picks.get(lv.filename, (None, None))
        if not pick:
            pick = lv.difficulty if lv.characteristic == "Standard" and lv.difficulty in gen else "Normal"
        src_lv = gen[pick]
        if lv.characteristic == "Standard" and lv.notes:
            report.setdefault("fill_from", {})[lv.filename] = {"generated": pick, "own_nps": round(dens or 0, 2),
                                                               "fill_nps": round(gen_nps[pick], 2)}
        gdata = level_data(src_lv, fmt, beats, new_a, gbpm)
        n = fill_gaps(raw, gdata, gaps, song.bpm, with_notes=lv.characteristic == "Standard" and bool(lv.notes),
                      arcs_ok=major != "2" or lv.version >= "2.6")
        filled[lv.filename] = n
    return filled


def refill(folder: Path, gaps: list[tuple[float, float]], dry_run: bool = False) -> dict:
    """Make the filled parts of a swapped song again: everything generated inside the gaps
    (cubes, bombs, walls, arcs, chains, lights) is taken out and generated anew on the
    song's beat grid. For a song whose audio was already swapped (and its old audio deleted)."""
    import audio as A_
    song = load_song(folder)
    if song.info_version.startswith("4"):
        sys.exit("v4 songs are not filled yet.")
    files, taken = {}, {}
    for lv in song.levels:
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
    bdir = folder / ".bsmapper"
    bdir.mkdir(exist_ok=True)
    for name, raw in files.items():
        bk = bdir / (name + ".before-refill")
        if not bk.exists():
            shutil.copy2(folder / name, bk)
        (folder / name).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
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


def remake(folder: Path, src: Path, keep_style: bool = True, dry_run: bool = False) -> dict:
    """A new recording that is not the same as the old one (another remix or edit, sped up,
    re-cut): the levels cannot be moved over, so they are made again from the new audio. The old
    audio and level files wait in the pending folder like a swap (--undo / --finish). With
    keep_style the phrases the old human mapper used most become moves of the song
    (mapper_moves.py), so the new levels keep some of their style."""
    from create_song import add_into, preview_start, write_audio
    from mapper_moves import add_to_song, mapper_moves
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap is still waiting; --finish or --undo it first.")
    song = load_song(folder)
    v4 = song.info_version.startswith("4")
    std = [lv for lv in song.levels if lv.characteristic == "Standard"]
    style = mapper_moves(song) if keep_style else {}
    report = {"song": folder.name, "new_audio": src.name, "kind": "not the same recording: levels made again from the new audio",
              "replaced_levels": {lv.difficulty: ("AI" if lv.generated else "human") for lv in std},
              "style_from_old_levels": sorted(style)}
    if dry_run:
        return report
    pend = pending_dir(folder)
    (pend / "files").mkdir(parents=True)
    (pend / "restore_point").mkdir()
    moved, restore = [], []
    names = {song.song_file, song.info_path.name} | {lv.filename for lv in std}
    names |= {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT}
    names |= {p.name for p in folder.iterdir() if p.name.lower() == "bpminfo.dat"}
    if v4 and song.info.get("audio", {}).get("audioDataFilename"):
        names.add(song.info["audio"]["audioDataFilename"])
    info = copy.deepcopy(song.info)
    for n in sorted(names):
        if (folder / n).exists():
            shutil.move(str(folder / n), str(pend / "files" / n))
            moved.append(n)
    bs = folder / ".bsmapper"
    for p in sorted(bs.iterdir()) if bs.exists() else []:
        if p.name not in KEEP_IN_BSMAPPER:
            shutil.move(str(p), str(pend / "restore_point" / p.name))
            restore.append(p.name)
    report["audio"] = write_audio(src, folder / "song.egg")
    a = A.analyze(folder / "song.egg")
    bpm = fitted_bpm(a)
    if v4:
        import soundfile as sf
        si = sf.info(str(folder / "song.egg"))
        au = info.setdefault("audio", {})
        au.update({"songFilename": "song.egg", "songDuration": round(a.duration, 3), "bpm": bpm,
                   "previewStartTime": preview_start(a)})
        info["songPreviewFilename"] = "song.egg"
        name = au.get("audioDataFilename") or "AudioData.dat"
        au["audioDataFilename"] = name
        (folder / name).write_text(json.dumps({
            "version": "4.0.0", "songChecksum": "", "songSampleCount": int(si.frames), "songFrequency": int(si.samplerate),
            "bpmData": [{"si": 0, "ei": int(si.frames), "sb": 0, "eb": round(si.frames / si.samplerate * bpm / 60.0, 6)}],
            "lufsData": []}, indent=2), encoding="utf-8")
        info["difficultyBeatmaps"] = [e for e in info.get("difficultyBeatmaps", []) if e.get("characteristic") != "Standard"]
    else:
        info.update({"_songFilename": "song.egg", "_beatsPerMinute": bpm, "_previewStartTime": preview_start(a),
                     "_songTimeOffset": 0, "_songSubName": "", "_levelAuthorName": "beat-saber-mapper"})
        (info.get("_customData") or {}).pop("_contributors", None)       # they made the levels that are gone
        for st in info.get("_difficultyBeatmapSets", []):
            if st.get("_beatmapCharacteristicName") == "Standard":
                st["_difficultyBeatmaps"] = []
    info_name = "Info.dat"
    (folder / info_name).write_text(json.dumps(info, indent=2), encoding="utf-8")
    if style:
        add_to_song(folder, style, "mapper_* moves: the phrases the human mapper of the earlier version of this "
                                   "song used most, next to the song's own moves")
    from types import SimpleNamespace
    args = SimpleNamespace(replace=False, format="v4" if v4 else None, seed=1, derived=False, no_elements=False,
                           style="dance", moves=None, look=None, dry_run=False)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        add_into(folder, args, None)
    new = load_song(folder)
    written = ["song.egg", info_name] + [lv.filename for lv in new.levels if lv.characteristic == "Standard"]
    if v4:
        written.append(new.info.get("audio", {}).get("audioDataFilename") or "AudioData.dat")
    (pend / "swap.json").write_text(json.dumps({"when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "moved": moved,
                                                "written": written, "restore_point": restore, "report": report},
                                               indent=1), encoding="utf-8")
    import difficulty
    import preview
    from metrics import level_metrics
    report["bpm"] = bpm
    report["levels"] = {lv.difficulty: {"notes": len(lv.notes), "rated": round(difficulty.score(level_metrics(new, lv)) or 0, 2),
                                        "problems": sum(p["sev"] == "error" for p in preview.find_problems(lv))}
                        for lv in new.levels if lv.characteristic == "Standard"}
    return report


def timing_check(folder: Path, gaps, a=None) -> dict:
    """How far each level's cubes are from the music, in the moved part and in the filled part
    (signed median, ms; + = the sound comes after the cube). The two should match: a filled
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


def retempo(folder: Path, bpm: float | None = None) -> dict:
    """Give a song its exact tempo (BPM) without moving anything: every object keeps its moment
    in the song, only its beat number changes (beat = seconds x BPM / 60). For songs written with
    a rounded tempo. Without `bpm` the tempo is measured from the audio. The old Info.dat and
    level files are kept in .bsmapper/retempo-<time>/. v2/v3 songs without tempo changes."""
    song = load_song(folder)
    if song.info_version.startswith("4") or song.regions or any(lv.bpm_changes for lv in song.levels):
        sys.exit(f"{folder.name}: v4 songs and songs with tempo changes are not supported here.")
    if bpm is None:
        bpm, _ = A.find_beats(A.analyze(folder / song.song_file))
    bpm = round(float(bpm), 3)
    report = {"song": folder.name, "bpm_was": song.bpm, "bpm": bpm}
    if abs(bpm - song.bpm) < 1e-3:
        report["note"] = "already exact"
        return report
    bdir = folder / ".bsmapper" / f"retempo-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    bdir.mkdir(parents=True)
    shutil.copy2(song.info_path, bdir / song.info_path.name)
    moved = {}
    for lv in song.levels:
        shutil.copy2(folder / lv.filename, bdir / lv.filename)
        raw, kept, dropped = convert_raw(lv, song, lambda t: t, bpm, song.song_offset)
        (folder / lv.filename).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
        moved[lv.filename] = kept
    info = json.loads(song.info_path.read_text(encoding="utf-8-sig"))
    info["_beatsPerMinute"] = bpm
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    bpminfo = next((q for q in folder.iterdir() if q.name.lower() == "bpminfo.dat"), None)
    if bpminfo:
        d = json.loads(bpminfo.read_text(encoding="utf-8-sig"))
        shutil.copy2(bpminfo, bdir / bpminfo.name)
        n, sr = d.get("_songSampleCount", 0), d.get("_songFrequency", 44100) or 44100
        d["_regions"] = [{"_startSampleIndex": 0, "_endSampleIndex": n, "_startBeat": 0.0, "_endBeat": round(n / sr * bpm / 60.0, 6)}]
        bpminfo.write_text(json.dumps(d, indent=2), encoding="utf-8")
    after = load_song(folder)
    shift = max((abs(a.t - b.t) for l0 in song.levels for l1 in after.levels if l1.filename == l0.filename
                 for a, b in zip(l0.notes, l1.notes)), default=0.0)
    report.update({"levels": moved, "largest_move_ms": round(shift * 1000, 2), "backup": bdir.name})
    return report


# ---------------------------------------------------------------------------
# pending / undo / finish
# ---------------------------------------------------------------------------
def pending_dir(folder: Path) -> Path:
    return folder / ".bsmapper" / PENDING


def undo(folder: Path) -> dict:
    pend = pending_dir(folder)
    if not pend.exists():
        return {"song": folder.name, "undo": "nothing waiting"}
    man = json.loads((pend / "swap.json").read_text(encoding="utf-8"))
    for name in man["written"]:
        p = folder / name
        if p.exists():
            p.unlink()
    for name in man["moved"]:                     # old audio, Info.dat, level files back in place
        shutil.move(str(pend / "files" / name), str(folder / name))
    for name in man["restore_point"]:
        shutil.move(str(pend / "restore_point" / name), str(folder / ".bsmapper" / name))
    shutil.rmtree(pend)
    return {"song": folder.name, "undo": "old audio and levels are back"}


def finish(folder: Path) -> dict:
    pend = pending_dir(folder)
    if not pend.exists():
        return {"song": folder.name, "finish": "nothing waiting"}
    man = json.loads((pend / "swap.json").read_text(encoding="utf-8"))
    gone = [n for n in man["moved"] if Path(n).suffix.lower() in AUDIO_EXT]
    shutil.rmtree(pend)
    return {"song": folder.name, "finish": "old audio deleted", "deleted": gone}


# ---------------------------------------------------------------------------
def swap(folder: Path, src: Path, dry_run: bool = False, no_fill: bool = False) -> dict:
    from create_song import build_levels, human_grid, level_data, song_moves, write_audio
    import elements as E  # noqa: F401  (level_data needs it)
    if pending_dir(folder).exists():
        sys.exit(f"{folder.name}: an earlier swap is still waiting; --finish or --undo it first.")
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
                      else "different edit: lined up piece by piece" + (", new parts filled" if gaps and not no_fill else ""))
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
    files: dict[str, dict] = {}
    conv_note = {}
    # A v2 song's BPMInfo.dat tempo map times its levels in the game. Levels added later on a
    # plain grid (this tool's, or merged in from another version) may not follow it: each level
    # is read the way that fits the old recording best.
    timing_of = {}
    if not v4 and song.regions:
        import numpy as np
        plain = copy.copy(song)
        plain.regions = []
        for lv in song.levels:
            if not lv.notes or lv.bpm_changes:
                timing_of[lv.filename] = song
                continue
            fit = {k: float(np.median([old_a.nearest_onset(v.beat_to_sec(n.b) + song.song_offset) for n in lv.notes]))
                   for k, v in (("tempo map", song), ("plain", plain))}
            timing_of[lv.filename] = plain if lv.generated or fit["plain"] + 0.005 < fit["tempo map"] else song
            report.setdefault("timing", {})[lv.filename] = ("plain grid" if timing_of[lv.filename] is plain else "BPMInfo tempo map")                 + f" (median {1000 * min(fit.values()):.0f} ms from the music)"
    for lv in song.levels:
        if v4:
            def to_new(beat):
                tn = f(song.beat_to_sec(beat))
                return None if tn is None else round(tn * song.bpm / 60.0, 4)
            raw, kept, dropped = convert_v4(lv.raw, to_new, "level")
        else:
            raw, kept, dropped = convert_raw(lv, timing_of.get(lv.filename, song), f, song.bpm, song.song_offset)
        files[lv.filename] = raw
        conv_note[lv.filename] = (kept, dropped)
    if v4:                                           # the shared lightshow files
        for e in song.info.get("difficultyBeatmaps", []):
            ls = e.get("lightshowDataFilename")
            if ls and ls not in files and (folder / ls).exists():
                raw = json.loads((folder / ls).read_text(encoding="utf-8-sig"))
                files[ls] = convert_v4(raw, lambda b: (None if f(song.beat_to_sec(b)) is None
                                                       else round(f(song.beat_to_sec(b)) * song.bpm / 60.0, 4)), "lightshow")[0]

    # 2. fill the new parts
    filled = {}
    if gaps and not no_fill and not v4:
        filled = fill_parts(song, folder, files, gaps, src, new_a, f, timing_of, report)
    elif gaps and v4 and not no_fill:
        report["fill"] = "not filled: v4 songs are not filled yet"

    for lv in song.levels:
        kept, dropped = conv_note[lv.filename]
        name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.characteristic}-{lv.difficulty}"
        report["levels"][name] = {"file": lv.filename, "notes_moved": kept, "notes_dropped": dropped,
                                  "notes_filled": filled.get(lv.filename, 0)}
    if dry_run:
        return report

    # 3. write: old files wait in the pending folder; the new audio is song.egg
    pend = pending_dir(folder)
    (pend / "files").mkdir(parents=True)
    (pend / "restore_point").mkdir()
    moved, written, restore_point = [], [], []
    olds = {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT}
    olds |= {song.info_path.name} | set(files)
    if v4:
        ad = song.info.get("audio", {}).get("audioDataFilename")
        if ad and (folder / ad).exists():
            olds.add(ad)
    bpminfo = next((p.name for p in folder.iterdir() if p.name.lower() == "bpminfo.dat"), None)
    if bpminfo:
        olds.add(bpminfo)
    for name in sorted(olds):
        if (folder / name).exists():
            shutil.move(str(folder / name), str(pend / "files" / name))
            moved.append(name)
    bs = folder / ".bsmapper"
    for p in sorted(bs.iterdir()) if bs.exists() else []:
        if p.name not in KEEP_IN_BSMAPPER:
            shutil.move(str(p), str(pend / "restore_point" / p.name))
            restore_point.append(p.name)
    report["audio"] = write_audio(src, folder / "song.egg")
    written.append("song.egg")
    for name, raw in files.items():
        (folder / name).write_text(json.dumps(raw, separators=(",", ":")), encoding="utf-8")
        written.append(name)
    info = copy.deepcopy(song.info)
    prev_new = None
    if v4:
        au = info.setdefault("audio", {})
        prev_new = f(float(au.get("previewStartTime", 0)))
        au["songFilename"] = "song.egg"
        au["songDuration"] = round(new_a.duration, 3)
        if prev_new is not None:
            au["previewStartTime"] = round(prev_new, 2)
        info["songPreviewFilename"] = "song.egg"
        import soundfile as sf
        si = sf.info(str(folder / "song.egg"))
        name = au.get("audioDataFilename") or "AudioData.dat"
        au["audioDataFilename"] = name
        (folder / name).write_text(json.dumps({
            "version": "4.0.0", "songChecksum": "", "songSampleCount": int(si.frames), "songFrequency": int(si.samplerate),
            "bpmData": [{"si": 0, "ei": int(si.frames), "sb": 0, "eb": round(si.frames / si.samplerate * song.bpm / 60.0, 6)}],
            "lufsData": []}, indent=2), encoding="utf-8")
        written.append(name)
    else:
        if bpminfo:                                  # one tempo now, over the new recording
            import soundfile as sf
            si = sf.info(str(folder / "song.egg"))
            (folder / bpminfo).write_text(json.dumps({
                "_version": "2.0.0", "_songSampleCount": int(si.frames), "_songFrequency": int(si.samplerate),
                "_regions": [{"_startSampleIndex": 0, "_endSampleIndex": int(si.frames), "_startBeat": 0.0,
                              "_endBeat": round(si.frames / si.samplerate * song.bpm / 60.0, 6)}]}, indent=2), encoding="utf-8")
            written.append(bpminfo)
        prev_new = f(float(info.get("_previewStartTime", 0) or 0))
        info["_songFilename"] = "song.egg"
        if prev_new is not None:
            info["_previewStartTime"] = round(prev_new, 2)
        info["_songTimeOffset"] = 0
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    written.append(song.info_path.name)
    (pend / "swap.json").write_text(json.dumps({"when": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "moved": moved,
                                                "written": sorted(set(written)), "restore_point": restore_point,
                                                "report": report}, indent=1), encoding="utf-8")
    # problems in the result, and whether the filled parts are on the beat like the rest
    import preview
    if filled and any(filled.values()):
        report["timing"] = timing_check(folder, gaps, new_a)
    new_song = load_song(folder)
    for lv in new_song.levels:
        name = lv.difficulty if lv.characteristic == "Standard" else f"{lv.characteristic}-{lv.difficulty}"
        probs = preview.find_problems(lv) if lv.notes else []
        report["levels"][name]["notes_now"] = len(lv.notes)
        report["levels"][name]["problems"] = sum(p["sev"] == "error" for p in probs)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("audio", nargs="?")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--finish", action="store_true")
    ap.add_argument("--refill", help="make the filled parts again, e.g. 96.6-194.2,250-260 (seconds)")
    ap.add_argument("--retempo", nargs="?", const="measure", help="give the song its exact BPM without moving anything "
                    "(a number, or nothing to measure it from the audio)")
    ap.add_argument("--remake", action="store_true", help="not the same recording: make the Standard levels again from the new audio")
    ap.add_argument("--no-style", action="store_true", help="with --remake: do not borrow the old human levels' phrases")
    args = ap.parse_args(argv)
    folder = Path(args.folder)
    if args.retempo:
        out = retempo(folder, None if args.retempo == "measure" else float(args.retempo))
    elif args.refill:
        gaps = [tuple(float(x) for x in part.split("-")) for part in args.refill.split(",")]
        out = refill(folder, gaps, args.dry_run)
    elif args.undo:
        out = undo(folder)
    elif args.finish:
        out = finish(folder)
    else:
        if not args.audio:
            sys.exit("Give the new audio file.")
        out = (remake(folder, Path(args.audio), not args.no_style, args.dry_run) if args.remake
               else swap(folder, Path(args.audio), args.dry_run, args.no_fill))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
