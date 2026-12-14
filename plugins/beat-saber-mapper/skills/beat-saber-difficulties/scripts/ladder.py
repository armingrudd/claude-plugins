"""Even out a song's ladder: Easy to Expert+ should each be a step harder than the one before.

Usage:
    python ladder.py "<song folder>"                 # the plan, changes nothing
    python ladder.py "<song folder>" --apply [--keep Hard,Expert] [--rebuild Easy]
    python ladder.py "<song folder>" --undo [--force]

Songs from BeatSaver often have a squeezed or flat ladder: an "Easy" that plays like a Hard,
Hard and Expert the same level, a top level labelled Expert. Every Standard level is rated
(difficulty.py, 1 = Easy ... 5 = Expert+) and then:

  1. A human level far from what its label usually rates (more than 0.6 off) moves to the
     label that fits it clearly better (by 0.5 or more), when that slot is free or holds an AI level
     ("Normal" rating 3.1 becomes the Hard, an "Expert" rating 5.1 the Expert+).
  2. Of two human levels closer than MIN_STEP, the one further from its label's usual rating
     is set aside; so is a human level still more than 1.0 off its label, and an Easy above
     1.6. The hardest human level always stays. (--keep / --rebuild override.)
  3. AI levels (this tool's own) are made again when they are out of order, too close to a
     neighbour, or far off their label; and an AI level beside levels made again when they would have
     less than ROOM_STEP a step between the levels that stay (made again with them, over more room).
  4. The free slots are made from the song's audio (create_song.py --into), tuned to fall
     evenly between the levels that stay, with the song's own moves when it has them.
  5. When the level just above the hardest human level, made again, still rates less than MIN_STEP
     above it (the song has no more sounds for a harder one: the generator makes it the same each
     time), the human level moves up into that slot instead (an Expert becomes the Expert+, its label
     "Expert (mapper)" becoming "Expert+ (mapper)"), the level made there goes, and the human level's
     old slot is made between the levels below and it. Not with --keep for that human level.
  6. A level made again that still rates less than MIN_STEP from an AI level that stayed beside it
     (a human level above it plays less busy than its label, so it could not be made busier): that AI
     level is made again too, once, between its own neighbours. A pair still that close is named in
     the result's "uneven".

One Saber levels have a ladder of their own, rated the same way (without the crossover share:
one saber cannot cross). Of two One Saber levels closer than MIN_STEP or out of order, the one this
plugin made (the higher one when both are) is made again from the audio (create_song.py --into
--one-saber --replace), built between the One Saber levels that stay, a step or two busier or
calmer; a mapper's or an official One Saber level is never changed. The old file of a level made
again is set aside with the rest (the new one can have another name). A level made again that still
rates less than REMADE_LITTLE further its way (the song has no more sounds for a busier one) is named
in the result's "one_saber_notes", a pair still closer than MIN_STEP in "one_saber_uneven".

Set-aside files go to .bsmapper/ladder-<time>/ with the old Info.dat and copies of the song's records
in .bsmapper (a build writes its restore point, manifest and build records there) and of the build's
files it writes over (BUILT: Lightshow.generated.dat); --undo puts them back, only while the
files the ladder left (Info.dat, the levels it made) are still as it left them: when another tool
changed one since, the song is left as it is and the files are named (undo that change first, or
--undo --force, which loses it). --apply is all or nothing: a build that fails puts the song back.
Neither --apply nor --undo runs while an audio swap or lead-in waits (swap_audio.py).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import userpkgs  # noqa: E402,F401  (python -I: the user's own packages folder)
from bsmap import DIFF_RANK, DIFF_SHOWN, DIFFS, GENERATED_LABEL, load_song  # noqa: E402

TYPICAL = {"Easy": 1.0, "Normal": 1.9, "Hard": 2.8, "Expert": 3.7, "ExpertPlus": 4.6}   # a level's usual rating
MIN_STEP = 0.35          # neighbours closer than this are "the same level"
ROOM_STEP = 0.45         # the room planned for each step between levels made again (MIN_STEP and what a build misses by)
FAR_OFF = 0.6            # a label this far from the level's rating (and another one clearly closer) is wrong
EASY_MAX = 1.6


def _a(label: str) -> str:
    return "an" if label[0] in "AEIOU" else "a"


def ratings(song, mode: str = "Standard") -> dict:
    import difficulty
    from metrics import level_metrics
    return {lv.difficulty: (difficulty.score(level_metrics(song, lv)) or 0.0, lv)
            for lv in song.levels if lv.characteristic == mode and lv.notes}


def one_saber_plan(song) -> dict:
    """{ratings, made_by, remake, notes} for the song's One Saber levels ({} without any)."""
    rated = ratings(song, "OneSaber")
    if not rated:
        return {}
    order = sorted(rated, key=lambda x: DIFF_RANK[x])
    remake, notes = [], []
    for lo, hi in zip(order, order[1:]):
        (rlo, llo), (rhi, lhi) = rated[lo], rated[hi]
        if rhi - rlo >= MIN_STEP:
            continue
        mine = [x for x, lv in ((hi, lhi), (lo, llo)) if lv.generated and x not in remake]
        if mine:
            remake.append(mine[0])
            notes.append(f"the One Saber {lo} ({rlo:.2f}) and {hi} ({rhi:.2f}) are "
                         f"{'out of order' if rhi < rlo else 'the same level'}: the {mine[0]} is made again")
        elif not (llo.generated or lhi.generated):
            notes.append(f"the One Saber {lo} ({rlo:.2f}) and {hi} ({rhi:.2f}) are "
                         f"{'out of order' if rhi < rlo else 'the same level'}; neither is this plugin's own: left as they are")
    return {"ratings": {d: round(rated[d][0], 2) for d in order},
            "made_by": {d: ("AI" if rated[d][1].generated else "human") for d in order},
            "remake": sorted(set(remake), key=lambda x: DIFF_RANK[x]), "notes": notes}


def plan(song, keep: set[str] = frozenset(), rebuild: set[str] = frozenset()) -> dict:
    """{relabel: {from: to}, set_aside: [...], remake: [...], keep: [...], notes: [...]}"""
    rated = ratings(song)
    human = {d: r for d, (r, lv) in rated.items() if not lv.generated}
    ai = {d: r for d, (r, lv) in rated.items() if lv.generated}
    notes = []
    slot = {}                                    # human level -> label it ends up with
    taken = set()
    for d in sorted(human, key=lambda d: -DIFF_RANK[d]):            # hardest first
        r = human[d]
        best = d
        if abs(r - TYPICAL[d]) > FAR_OFF and d not in keep:
            for cand in sorted(DIFFS, key=lambda x: abs(r - TYPICAL[x])):
                if cand == d:
                    break                                           # its own label fits best of what is left
                if cand in taken or (cand in human and cand not in rebuild):
                    continue                                        # another human level sits there
                if abs(r - TYPICAL[cand]) < abs(r - TYPICAL[d]) - 0.5:
                    best = cand
                break
        if best != d:
            notes.append(f"the human {d} rates {r:.2f}, like {_a(best)} {best}: it becomes the {best}")
        slot[d] = best
        taken.add(best)
    displaced = sorted((d for d in ai if d in taken), key=lambda x: DIFF_RANK[x])   # AI levels a human level moves into
    # set aside human levels that make the ladder flat or are far off their label
    kept = {slot[d]: (human[d], d) for d in human}
    top = max(human, key=lambda d: DIFF_RANK[slot[d]]) if human else None
    aside = set()
    for d in human:
        lab, r = slot[d], human[d]
        if d in keep or d == top:
            continue
        if d in rebuild or abs(r - TYPICAL[lab]) > 1.0 + 1e-9 or (lab == "Easy" and r > EASY_MAX):
            aside.add(d)
            notes.append(f"the human {d} rates {r:.2f}: too far from {_a(lab)} {lab}")
    changed = True
    while changed:
        changed = False
        order = sorted((slot[d] for d in human if d not in aside), key=lambda x: DIFF_RANK[x])
        for lo, hi in zip(order, order[1:]):
            rlo, dlo = kept[lo]
            rhi, dhi = kept[hi]
            if rhi - rlo < MIN_STEP:
                cands = [x for x in (dlo, dhi) if x not in keep and x != top]
                if not cands:
                    continue
                drop = max(cands, key=lambda x: abs(human[x] - TYPICAL[slot[x]]))
                aside.add(drop)
                notes.append(f"the human {dlo} ({rlo:.2f}) and {dhi} ({rhi:.2f}) are the same level: {drop} is made again")
                changed = True
                break
    final = {slot[d]: human[d] for d in human if d not in aside}
    # AI levels: made again when they don't fit between the levels that stay
    remake = set()
    for d, r in ai.items():
        if d in final or d in displaced:
            continue
        if d in keep:
            final[d] = r
            continue
        lower = [final[x] for x in final if DIFF_RANK[x] < DIFF_RANK[d]]
        upper = [final[x] for x in final if DIFF_RANK[x] > DIFF_RANK[d]]
        bad = (d in rebuild or abs(r - TYPICAL[d]) > 1.0
               or (lower and r - max(lower) < MIN_STEP) or (upper and min(upper) - r < MIN_STEP))
        if bad:
            remake.add(d)
        else:
            final[d] = r
    # the AI levels that stay must still be in order with each other (the pairs looked at again after each one
    # taken out: its neighbours meet; until 1.9.1 the next pair could name the one taken out, a KeyError)
    changed = True
    while changed:
        changed = False
        order = sorted(final, key=lambda x: DIFF_RANK[x])
        for lo, hi in zip(order, order[1:]):
            x = next((x for x in (hi, lo) if x in ai and x not in slot.values() and x not in keep), None) \
                if final[hi] - final[lo] < MIN_STEP else None
            if x is not None:
                remake.add(x)
                final.pop(x)
                changed = True
                break
    # room for the levels made again: a run of free slots between two levels that stay needs ROOM_STEP a
    # step (a level made between two is tuned towards their middle, never as busy as the one above it,
    # and lands a little off it), or two of them end up closer than MIN_STEP; then the AI level beside
    # the run (the one further from its label's usual rating) is made again with it, over more room
    stuck: set = set()                                      # (runs between two levels that cannot be made again)

    def _shy() -> tuple | None:
        lo, run = None, []
        for d in DIFFS:
            if d not in final:
                run.append(d)
                continue
            if run and lo is not None and final[d] - final[lo] < (len(run) + 1) * ROOM_STEP and (lo, d) not in stuck:
                return lo, run, d
            lo, run = d, []
        return None
    while (shy := _shy()) is not None:
        lo, run, hi = shy
        cands = [x for x in (lo, hi) if x in ai and x not in slot.values() and x not in keep]
        if not cands:
            stuck.add((lo, hi))                             # (and the runs above it are still looked at: until
            continue                                        # 1.9.0 the search stopped at the first such run)
        x = max(cands, key=lambda c: abs(final[c] - TYPICAL[c]))
        notes.append(f"the {' and '.join(run)} made again need{'s' if len(run) == 1 else ''} more room than the "
                     f"{final[hi] - final[lo]:.2f} between the {lo} ({final[lo]:.2f}) and the {hi} ({final[hi]:.2f}): "
                     f"the {x} is made again with {'it' if len(run) == 1 else 'them'}")
        final.pop(x)
        remake.add(x)
    free = [d for d in DIFFS if d not in final]
    one = one_saber_plan(song)
    return {"ratings": {d: round(r, 2) for d, (r, _) in sorted(rated.items(), key=lambda kv: DIFF_RANK[kv[0]])},
            "made_by": {d: ("AI" if lv.generated else "human") for d, (_, lv) in rated.items()},
            "relabel": {d: slot[d] for d in human if slot[d] != d and d not in aside},
            "set_aside": sorted(aside, key=lambda x: DIFF_RANK[x]),
            "displaced": displaced,
            "remake": sorted(set(free), key=lambda x: DIFF_RANK[x]),
            "stays": {d: round(final[d], 2) for d in sorted(final, key=lambda x: DIFF_RANK[x])},
            "notes": notes, "keep": sorted(keep), **({"one_saber": one} if one else {}),
            "already_even": not (aside or remake or free or any(slot[d] != d for d in human) or one.get("remake"))}


def _entries(info: dict) -> list[dict]:
    if str(info.get("version", "")).startswith("4"):
        return [e for e in info.get("difficultyBeatmaps", []) if e.get("characteristic") == "Standard"]
    return [e for s in info.get("_difficultyBeatmapSets", []) if s.get("_beatmapCharacteristicName") == "Standard"
            for e in s.get("_difficultyBeatmaps", [])]


def _relabel(e: dict, d: str, new: str, v4: bool) -> None:
    """Info.dat entry `e` of level d becomes level `new`: its difficulty (and rank), and a label that names
    the old difficulty: this plugin's own renamed, a mapper's "<old> (<mapper>)" kept with the new name,
    any other naming the old difficulty dropped."""
    e["difficulty" if v4 else "_difficulty"] = new
    if not v4:
        e["_difficultyRank"] = DIFF_RANK[new]
    cd = e.get("_customData") or e.get("customData") or {}
    for k in ("_difficultyLabel", "difficultyLabel"):
        lab = str(cd.get(k, ""))
        if lab in (GENERATED_LABEL.format(DIFF_SHOWN[d]), f"{d} (generated)", f"{d} (from audio)"):
            cd[k] = GENERATED_LABEL.format(DIFF_SHOWN[new])     # (a level this plugin made: the new name)
        elif lab.startswith((DIFF_SHOWN[d] + " (", d + " (")):
            cd[k] = DIFF_SHOWN[new] + lab[lab.index(" ("):]     # (a mapper's credit kept with the new name)
        elif lab.lower().startswith((d.lower(), DIFF_SHOWN[d].lower())):
            cd.pop(k)                                           # (a label naming the old difficulty goes)


def _lift_top(folder: Path, p: dict, created: list[str], remake_args) -> dict | None:
    """Step 5: the hardest human level, right under a level this run made again that still rates less
    than MIN_STEP above it, moves up into that slot; the level made there goes (its file was made in this
    run: the one from before stays in the backup) and the human level's old slot is made again, between
    the levels below and it. Returns what was done, None when that is not the case."""
    song = load_song(folder)
    rated = ratings(song)
    human = [d for d, (_, lv) in rated.items() if not lv.generated]
    if not human:
        return None
    top = max(human, key=lambda d: DIFF_RANK[d])
    i = DIFFS.index(top)
    if top in p.get("keep", []) or i + 1 >= len(DIFFS):
        return None
    up = DIFFS[i + 1]
    if up not in rated or not rated[up][1].generated or up not in p["remake"] or rated[up][0] - rated[top][0] >= MIN_STEP:
        return None
    v4 = song.info_version.startswith("4")
    dkey, fkey = ("difficulty", "beatmapDataFilename") if v4 else ("_difficulty", "_beatmapFilename")
    info = json.loads(song.info_path.read_text(encoding="utf-8-sig"))
    e_up = next(e for e in _entries(info) if e[dkey] == up)
    if v4:
        info["difficultyBeatmaps"].remove(e_up)
    else:
        for st in info.get("_difficultyBeatmapSets", []):
            if st.get("_beatmapCharacteristicName") == "Standard" and e_up in st.get("_difficultyBeatmaps", []):
                st["_difficultyBeatmaps"].remove(e_up)
    f_up = folder / e_up[fkey]
    if f_up.name in created and f_up.is_file():
        f_up.unlink()
        created.remove(f_up.name)
    e_top = next(e for e in _entries(info) if e[dkey] == top)
    _relabel(e_top, top, up, v4)
    ents = sorted(_entries(info), key=lambda e: DIFF_RANK[e[dkey]])
    if v4:
        info["difficultyBeatmaps"] = [e for e in info["difficultyBeatmaps"] if e.get("characteristic") != "Standard"] + ents
    else:
        for st in info.get("_difficultyBeatmapSets", []):
            if st.get("_beatmapCharacteristicName") == "Standard":
                st["_difficultyBeatmaps"] = ents
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    from create_song import add_into
    before = {x.name for x in folder.iterdir()}
    with contextlib.redirect_stdout(io.StringIO()):
        add_into(folder, remake_args, [top])
    created += sorted({x.name for x in folder.iterdir()} - before)
    return {top: up, "why": f"the {up} made again rates {rated[up][0]:.2f}, under {MIN_STEP} above the human {top} "
                            f"({rated[top][0]:.2f}): the song has no more sounds for a harder one, so the human {top} "
                            f"became the {up} and the {top} was made between the levels below and it"}


def _part_close(folder: Path, p: dict, created: list[str], moved: list[str], bdir: Path, args,
                made: set | None = None) -> list[str]:
    """Step 6: a level this run made (`made`: the plan's remade levels, after step 5's lift) that still rates
    less than MIN_STEP from an AI level that stayed beside it (the build could not tune it further: a human
    level above it plays less busy than its label): that AI level is made again too, once, tuned between its
    own neighbours. Returns the levels made again."""
    song = load_song(folder)
    rated = ratings(song)
    order = sorted(rated, key=lambda x: DIFF_RANK[x])
    made = set(p["remake"]) if made is None else set(made)
    again = []
    for lo, hi in zip(order, order[1:]):
        if rated[hi][0] - rated[lo][0] >= MIN_STEP:
            continue
        for x, other in ((lo, hi), (hi, lo)):
            if other in made and x not in made and x not in again and rated[x][1].generated and x not in p.get("keep", []):
                again.append(x)
                break
    if not again:
        return []
    v4 = song.info_version.startswith("4")
    dkey, fkey = ("difficulty", "beatmapDataFilename") if v4 else ("_difficulty", "_beatmapFilename")
    info = json.loads(song.info_path.read_text(encoding="utf-8-sig"))
    for e in _entries(info):
        if e[dkey] in again:
            f = folder / e[fkey]
            if f.name in created:
                f.unlink()                                  # (made in this run: nothing to keep)
                created.remove(f.name)
            elif f.is_file():
                shutil.move(str(f), str(bdir / f.name))
                moved.append(f.name)
    ents = [e for e in _entries(info) if e[dkey] not in again]
    if v4:
        info["difficultyBeatmaps"] = [e for e in info["difficultyBeatmaps"] if e.get("characteristic") != "Standard"] + ents
    else:
        for st in info.get("_difficultyBeatmapSets", []):
            if st.get("_beatmapCharacteristicName") == "Standard":
                st["_difficultyBeatmaps"] = ents
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    from create_song import add_into
    before = {x.name for x in folder.iterdir()}
    with contextlib.redirect_stdout(io.StringIO()):
        add_into(folder, args, sorted(again, key=lambda x: DIFF_RANK[x]))
    created += sorted({x.name for x in folder.iterdir()} - before)
    return sorted(again, key=lambda x: DIFF_RANK[x])


# A ladder's --undo puts the song back as it was: the levels it made go, those it set aside come back, and so
# do Info.dat, the song's records in .bsmapper a build of new levels writes (create_song.add_into,
# add_one_saber_into: the manifest, the restore point, the build records, the copies a level built again over
# its old name drops) and the build's own files it wrote over in the song (BUILT: Lightshow.generated.dat). Until
# 1.9.1 the records stayed as the run left them (Info.dat.original made from the run's half-way Info.dat:
# restore.py then dropped the levels the ladder had set aside) and a lightshow written over stayed.
BUILT = (".generated.dat",)
REMADE_LITTLE = 0.1      # a One Saber level made again that rates less than this further its way: the result says why


def _listing(folder: Path) -> list[str]:
    return sorted(x.name for x in folder.iterdir() if x.is_file()) if folder.is_dir() else []


def _save(bdir: Path, man: dict) -> None:
    """The ladder's record (ladder.json), written as the run goes ("complete" once it is done): --undo works
    from it after a run that stopped half way too (until 1.9.1 it was written at the end only)."""
    (bdir / "ladder.json").write_text(json.dumps(man, indent=1), encoding="utf-8")


def apply(folder: Path, p: dict) -> dict:
    """Carry out plan p. All or nothing: when a step stops (a build that fails or exits, the result's ratings
    after it), the song is put back as it was before the error or exit goes on (until 1.9.1 a stop in the
    ratings left the ladder done, with no result). A plan that builds levels from the audio of a song with a
    time offset is refused before anything changes, as create_song.py --into refuses it (until 1.9.1 they
    were built so, that much off the song's own levels in the game)."""
    import restore as R
    song = load_song(folder)
    if p.get("remake") or (p.get("one_saber") or {}).get("remake"):
        from create_song import refuse_time_offset
        refuse_time_offset(song)
    bs = folder / ".bsmapper"
    no_folder = not bs.exists()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bdir = bs / f"ladder-{stamp}"
    bdir.mkdir(parents=True)
    shutil.copy2(song.info_path, bdir / song.info_path.name)
    (bdir / "records").mkdir()
    had = [n for n in _listing(bs) if n != "ladder.json"]
    for n in had:
        shutil.copy2(bs / n, bdir / "records" / n)
    (bdir / "built").mkdir()
    built = [n for n in _listing(folder) if n.lower().endswith(BUILT)]
    for n in built:
        shutil.copy2(folder / n, bdir / "built" / n)
    man = {"plan": p, "moved": [], "created": [], "info": song.info_path.name, "before": _listing(folder),
           "built": built, "records": {"had": had, "generated": [g.get("file") for g in R.load_manifest(folder).get("generated", [])],
                                       **({"no_folder": True} if no_folder else {})},
           "complete": False}
    _save(bdir, man)
    try:
        lifted, parted, one = _apply(folder, p, song, bdir, man)
        return _result(folder, p, bdir, lifted, parted, one)
    except BaseException:
        _put_back(folder, bdir, man)
        raise


def _result(folder: Path, p: dict, bdir: Path, lifted, parted, one) -> dict:
    """apply's result: the ladder now, each level's maker and problems, the One Saber ladder's."""
    after = load_song(folder)
    import preview
    rated = ratings(after)
    order = sorted(rated, key=lambda x: DIFF_RANK[x])
    uneven = [f"{lo} {rated[lo][0]:.2f} / {hi} {rated[hi][0]:.2f}" for lo, hi in zip(order, order[1:])
              if rated[hi][0] - rated[lo][0] < MIN_STEP]
    res = {"song": folder.name, "backup": bdir.name, **({"lifted": lifted} if lifted else {}),
           **({"parted": parted} if parted else {}), **({"uneven": uneven} if uneven else {}),
           "now": {d: round(r, 2) for d, (r, _) in sorted(rated.items(), key=lambda kv: DIFF_RANK[kv[0]])},
           "made_by": {d: ("AI" if lv.generated else "human") for d, (_, lv) in rated.items()},
           "problems": {d: sum(x["sev"] == "error" for x in preview.find_problems(lv)) for d, (_, lv) in rated.items()}}
    if one:
        r1 = ratings(after, "OneSaber")
        res["one_saber_now"] = {d: round(r, 2) for d, (r, _) in sorted(r1.items(), key=lambda kv: DIFF_RANK[kv[0]])}
        res["one_saber_problems"] = {d: sum(x["sev"] == "error" for x in preview.find_problems(lv, bpm=after.bpm))
                                     for d, (_, lv) in r1.items()}
        notes = one_saber_notes((p.get("one_saber") or {}).get("ratings") or {}, {d: r for d, (r, _) in r1.items()}, one)
        res.update(notes)
    return res


def one_saber_notes(was: dict, now: dict, remade: list[str]) -> dict:
    """Why the One Saber ladder is still uneven after --apply ({} when it is even): each level made again
    that came out little more than REMADE_LITTLE further from the neighbour it was too close to (the song
    has no more sounds for a busier one; until 1.9.1 the result said nothing), and the pairs still closer
    than MIN_STEP (as the Standard ladder's "uneven"). was, now: {difficulty: rating}."""
    out, why = {}, []
    o0, o1 = sorted(was, key=lambda x: DIFF_RANK[x]), sorted(now, key=lambda x: DIFF_RANK[x])
    for d in sorted(remade, key=lambda x: DIFF_RANK[x]):
        if d not in was or d not in now:
            continue
        i = o0.index(d)
        lo = o0[i - 1] if i > 0 else None
        hi = o0[i + 1] if i + 1 < len(o0) else None
        up = lo is not None and was[d] - was[lo] < MIN_STEP            # (made again to be busier than the one under it)
        nb = lo if up else hi
        if nb is None or nb not in now or (now[d] - was[d] if up else was[d] - now[d]) >= REMADE_LITTLE:
            continue
        step = abs(now[d] - now[nb])
        why.append(f"the One Saber {d} made again rates {now[d]:.2f} ({was[d]:.2f} before): "
                   + (f"the song has no more sounds for a busier one; {step:.2f} above the {nb}" if up else
                      f"it came out about as busy as before; {step:.2f} under the {nb}"))
    uneven = [f"{lo} {now[lo]:.2f} / {hi} {now[hi]:.2f}" for lo, hi in zip(o1, o1[1:]) if now[hi] - now[lo] < MIN_STEP]
    if why:
        out["one_saber_notes"] = why
    if uneven:
        out["one_saber_uneven"] = uneven
    return out


def _apply(folder: Path, p: dict, song, bdir: Path, man: dict):
    """apply's changes, each in the ladder's record as it is made. Returns (lifted, parted, the One Saber
    levels made again)."""
    import restore as R
    v4 = song.info_version.startswith("4")
    dkey, fkey = ("difficulty", "beatmapDataFilename") if v4 else ("_difficulty", "_beatmapFilename")
    bs = folder / ".bsmapper"
    moved, created = man["moved"], man["created"]
    info = json.loads(song.info_path.read_text(encoding="utf-8-sig"))
    by_diff = {e[dkey]: e for e in _entries(info)}
    # the levels set aside, the AI levels made again and those a human level moves into
    gone = set(p["set_aside"]) | set(p.get("displaced", [])) | {d for d in p["remake"] if d in by_diff and d not in p["relabel"]}
    for d in gone:
        if d in p["relabel"]:
            continue
        e = by_diff.get(d)
        if e is None:
            continue
        f = folder / e[fkey]
        if f.exists():
            shutil.move(str(f), str(bdir / f.name))
            moved.append(f.name)
    # the song's restore point is its Info.dat from before the ladder (a build below makes one only when the
    # song has none, from the Info.dat it finds: this run's half-way one)
    if (p["remake"] or (p.get("one_saber") or {}).get("remake")) and not (bs / "Info.dat.original").exists():
        shutil.copy2(bdir / song.info_path.name, bs / "Info.dat.original")
    _save(bdir, man)
    keep_entries = []
    for e in _entries(info):
        d = e[dkey]
        if d in p["relabel"]:
            _relabel(e, d, p["relabel"][d], v4)
            keep_entries.append(e)
        elif d not in gone:
            keep_entries.append(e)
    keep_entries.sort(key=lambda e: DIFF_RANK[e[dkey]])
    if v4:
        info["difficultyBeatmaps"] = [e for e in info["difficultyBeatmaps"] if e.get("characteristic") != "Standard"] + keep_entries
    else:
        for s in info.get("_difficultyBeatmapSets", []):
            if s.get("_beatmapCharacteristicName") == "Standard":
                s["_difficultyBeatmaps"] = keep_entries
    song.info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    lifted, parted = None, []
    if p["remake"]:
        from create_song import add_into
        before = {x.name for x in folder.iterdir()}
        args = SimpleNamespace(replace=False, format=None, seed=1, derived=False, no_elements=False,
                               style="dance", moves=None, look=None, dry_run=False)
        with contextlib.redirect_stdout(io.StringIO()):
            add_into(folder, args, p["remake"])
        created += sorted({x.name for x in folder.iterdir()} - before)
        _save(bdir, man)
        lifted = _lift_top(folder, p, created, args)            # (step 5)
        made = set(p["remake"])
        for top, up in (lifted or {}).items():                 # (the human level lifted is none this run made; the
            if top != "why":                                    # one made in its old place is)
                made.discard(up)
                made.add(top)
        _save(bdir, man)
        parted = _part_close(folder, p, created, moved, bdir, args, made)   # (step 6)
    one = (p.get("one_saber") or {}).get("remake") or []
    if one:
        # the One Saber levels made again: their files set aside with the rest (the new one can have another
        # name: until 1.9.1 the old file was copied, and stayed in the song, used by nothing), then built
        # between the One Saber levels that stay (create_song.add_one_saber_into evens them out)
        from create_song import add_one_saber_into
        for lv in load_song(folder).levels:
            f = folder / lv.filename
            if lv.characteristic == "OneSaber" and lv.difficulty in one and f.is_file():
                shutil.move(str(f), str(bdir / f.name))
                moved.append(f.name)
        _save(bdir, man)
        before = {x.name for x in folder.iterdir()}
        args = SimpleNamespace(replace=True, format=None, seed=1, no_elements=False, style="dance",
                               moves=None, look=None, dry_run=False, pace=0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            add_one_saber_into(folder, args, one)
        created += sorted({x.name for x in folder.iterdir()} - before)
    # the build's own files it wrote over (a level set aside moved out of the song first: not among them)
    changed = [n for n in man["built"] if n not in moved and n not in created
               and R.fingerprint(folder / n) != R.fingerprint(bdir / "built" / n)]
    for n in man["built"]:
        if n not in changed:
            (bdir / "built" / n).unlink()
    man["built"] = changed
    left = [song.info_path.name, *created, *(m for m in moved if (folder / m).is_file()), *changed]   # (as it leaves them)
    man.update({"left": {n: R.fingerprint(folder / n) for n in dict.fromkeys(left)}, "complete": True})
    man["records"]["left"] = {n: R.fingerprint(bs / n) for n in dict.fromkeys([*man["records"]["had"], *_listing(bs)])}
    _save(bdir, man)
    return lifted, parted, one


def changed_since(folder: Path, bdir: Path, man: dict) -> list[str]:
    """The files the ladder left that another tool changed after it, and level files it set aside
    that are in the song again: its --undo would take those away. A ladder evened before ladders kept
    fingerprints (1.6.3 and older) is judged by the files' times."""
    import restore as R
    left = man.get("left")
    out = R.changed_since(folder, left, [man["info"], *man.get("created", []), *man.get("moved", [])],
                          bdir / "ladder.json")
    if left is not None:
        out += [m for m in man.get("moved", []) if m not in left and (folder / m).exists()]
    return out


def _records_back(folder: Path, bdir: Path, man: dict) -> list[str]:
    """The song's records in .bsmapper (its files there) as they were before the ladder, each one still as the
    run left it (a run that stopped half way: every one); the manifest another tool wrote to since keeps that
    tool's records and loses only the levels this run made. Returns the records left as another tool changed
    them since. (A ladder evened before 1.9.1 kept no copy of them: nothing done.)"""
    import restore as R
    rec = man.get("records")
    if not rec:
        return []
    bs = folder / ".bsmapper"
    left, kept, others = rec.get("left"), [], False
    names = list(left) if left is not None else [*rec.get("had", []), *_listing(bs)]
    names = sorted(dict.fromkeys(n for n in names if n != "ladder.json"),
                   key=lambda n: (n != "manifest.json", n != "Info.dat.original", n))
    for n in names:                                     # (the manifest first: what later tools recorded in it)
        p_ = bs / n
        if left is not None and R.fingerprint(p_) != left.get(n):
            if n == "manifest.json" and p_.is_file():
                m = R.load_manifest(folder)
                had, made = set(rec.get("generated") or []), set(man.get("created", []))
                m["generated"] = [g for g in m.get("generated", []) if g.get("file") in had or g.get("file") not in made]
                R.save_manifest(folder, m)
                others = any(g.get("file") not in had for g in m["generated"])
            else:
                kept.append(n)
            continue
        if n == "Info.dat.original" and others:
            continue                                    # (the restore point of levels added after the ladder)
        if n in rec.get("had", []):
            shutil.copy2(bdir / "records" / n, p_)
        elif p_.is_file():
            p_.unlink()
    return kept


def _put_back(folder: Path, bdir: Path, man: dict) -> list[str]:
    """The song as it was before the ladder of `bdir` (man: its record): the levels it made go, those it set
    aside come back, Info.dat and the song's records as they were (_records_back); the ladder's folder goes,
    and .bsmapper too when the run made it and nothing else is in it. A run that stopped half way: also what
    came into the song folder since its start. Returns the records left as another tool changed them."""
    created = list(man.get("created", []))
    if man.get("complete") is False and man.get("before") is not None:
        created += [n for n in _listing(folder) if n not in set(man["before"])]
    for name in dict.fromkeys(created):
        f = folder / name
        if f.is_file():
            f.unlink()
    for name in man.get("moved", []):
        if (bdir / name).exists():
            shutil.move(str(bdir / name), str(folder / name))
    for name in man.get("built", []):
        if (bdir / "built" / name).is_file():
            shutil.copy2(bdir / "built" / name, folder / name)
    if (bdir / man.get("info", "Info.dat")).is_file():
        shutil.copy2(bdir / man.get("info", "Info.dat"), folder / man.get("info", "Info.dat"))
    kept = _records_back(folder, bdir, man)
    shutil.rmtree(bdir)
    bs = folder / ".bsmapper"
    if (man.get("records") or {}).get("no_folder") and bs.is_dir() and not any(bs.iterdir()):
        bs.rmdir()
    return kept


def _record_names(man) -> list[tuple[str, object]]:
    """(field, name) for each file a ladder's record names (in the song folder, its .bsmapper or the ladder's)."""
    if not isinstance(man, dict):
        return []
    out = [("info", man["info"])] if "info" in man else []
    for k in ("created", "moved", "built"):
        out += [(k, n) for n in man.get(k) or []]
    out += [("left", n) for n in (man.get("left") or {})]
    rec = man.get("records") if isinstance(man.get("records"), dict) else {}
    out += [("records.had", n) for n in rec.get("had") or []] + [("records.left", n) for n in (rec.get("left") or {})]
    return out


def undo(folder: Path, force: bool = False) -> dict:
    """Put back the latest evened ladder, when the files it left are still as it left them; with
    `force` also over another tool's later change (which is then lost). A run that stopped half way is
    put back as far as its record goes (one with no record: what waits in its folder)."""
    bdirs = sorted(d for d in (folder / ".bsmapper").glob("ladder-*") if d.is_dir())
    if not bdirs:
        return {"song": folder.name, "undo": "nothing to undo"}
    bdir = bdirs[-1]
    try:
        man = json.loads((bdir / "ladder.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # (a run stopped before it wrote its record: the files set aside and Info.dat wait in its folder)
        man = {"moved": sorted(x.name for x in bdir.iterdir() if x.is_file() and x.name not in ("Info.dat", "info.dat",
                                                                                                "ladder.json")),
               "created": [], "info": next((n for n in ("Info.dat", "info.dat") if (bdir / n).is_file()), "Info.dat"),
               "complete": False}
    from bsmap import OutsideFolder, check_record_names
    try:                                                # (a crafted record: until 1.9.1 followed anywhere)
        check_record_names(folder, _record_names(man), f".bsmapper/{bdir.name}/ladder.json")
    except OutsideFolder as e:
        return {"song": folder.name, "undo": f"left as it is: {e}"}
    since = changed_since(folder, bdir, man) if man.get("complete") is not False else []
    if since and not force:
        return {"song": folder.name, "undo": f"left as it is: changed after the ladder of {bdir.name[len('ladder-'):]}",
                "changed_since": since, "kept": f".bsmapper/{bdir.name}",
                "next": "undo what changed them first, or --undo --force (that later change is lost)"}
    kept = _put_back(folder, bdir, man)
    return {"song": folder.name, "undo": f"put back the ladder from before {bdir.name}",
            **({"over_later_changes": since} if since else {}),
            **({"note": "the run had stopped half way: put back as far as its record goes"}
               if man.get("complete") is False else {}),
            **({"records_kept": {n: "changed by another tool since the ladder: left as it is" for n in kept}} if kept else {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song")
    ap.add_argument("--apply", action="store_true", help="carry out the plan (default: show it)")
    ap.add_argument("--keep", default="", help="levels to keep as they are, e.g. Hard,Expert")
    ap.add_argument("--rebuild", default="", help="levels to make again anyway")
    ap.add_argument("--undo", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="with --undo: also over files another tool changed since (that change is lost)")
    args = ap.parse_args(argv)
    folder = Path(args.song)
    if args.force and not args.undo:
        sys.exit("--force goes with --undo only.")
    if (args.undo or args.apply) and (folder / ".bsmapper" / "audio-swap-pending").exists():
        sys.exit(f"{folder.name}: an audio swap or lead-in is waiting (swap_audio.py): check it, then --finish it "
                 "(or --undo it) first.")
    if args.undo:
        print(json.dumps(undo(folder, args.force), indent=1))
        return 0
    keep = {x for x in args.keep.split(",") if x}
    rebuild = {x for x in args.rebuild.split(",") if x}
    p = plan(load_song(folder), keep, rebuild)
    if not args.apply or p["already_even"]:
        print(json.dumps(p, indent=1))
        return 0
    print(json.dumps({"plan": p, "result": apply(folder, p)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
