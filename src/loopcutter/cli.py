"""Command line interface.

    loopcutter init ~/loops-workspace          private workspace with its folders
    loopcutter prep                            lossless working masters
    loopcutter scan --app rekordbox            grid, phase, key and doubts per track
    loopcutter import --from rekordbox         your marked loops, snapped, as a manifest
    loopcutter resolve manifests/set.csv       fill and snap hand-typed rows
    loopcutter stems "<track_id>"              separate a master into aligned stems
    loopcutter cut manifests/set.csv           cut, verify, tag and file
    loopcutter keys library.xlsx               plan session keys
    loopcutter inspect loop.aiff --bpm 128     length in beats and bars
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import shutil
import statistics
import tempfile
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import soundfile as _sf

from .cut import cut_loop, cut_oneshot
from .keyreport import load_keys, render, render_histogram, render_sweep
from .keys import (COMFORT_SEMITONES, MAX_POSSIBLE_SEMITONES, KeyParseError, parse_key,
                   plan_sessions, sweep)
from .manifest import ManifestError, load_manifest
from .model import TrackRecord
from .naming import build_filename, copies_of, library_subdir, loop_code, same_name
from .timing import parse_position, rates_that_tile, tiling_error_ms, tiling_error_samples
from .trackdb import load_tracks, save_tracks, track_id_for
from .verify import Check, verify_cut
from .workspace import WorkspaceError, find_workspace, init_workspace

LIVE_INFERS_BARS = {1, 2, 4, 8, 16}


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _workspace_or_exit():
    ws = find_workspace()
    if ws is None:
        print("error: not inside a loopcutter workspace - run `loopcutter init DIR` and cd into it",
              file=sys.stderr)
        raise SystemExit(2)
    return ws


def _tiling_warnings(specs) -> list[str]:
    """Variation sets whose rounded lengths don't divide evenly. A warning only: DAWs
    that warp clips re-sync them, but it is worth knowing before stacking them."""
    groups = defaultdict(list)
    for spec in specs:
        groups[(str(spec.source), spec.label, spec.start_seconds)].append(spec)
    messages = []
    for members in groups.values():
        members = [m for m in members if m.kind == "loop"]       # one-shots have no tempo to tile
        if len(members) < 2:
            continue
        try:
            rate = _sf.info(str(members[0].source)).samplerate
        except RuntimeError:
            continue
        longest = max(members, key=lambda s: s.bars)
        for spec in (m for m in members if m is not longest):
            drift = tiling_error_samples(longest.bars, spec.bars, spec.bpm, rate, spec.beats_per_bar)
            if drift:
                ms = tiling_error_ms(longest.bars, spec.bars, spec.bpm, rate, spec.beats_per_bar)
                exact = [r for r in rates_that_tile(spec.bars, spec.bpm, spec.beats_per_bar) if r != rate]
                hint = f" Exact at {exact[0]} Hz." if exact else ""
                messages.append(f"{spec.slug}: drifts {drift} sample(s) ({ms:.3f} ms) per "
                                f"{longest.bars:g}-bar cycle at {spec.bpm:g} BPM / {rate} Hz; DAWs "
                                f"that warp clips re-sync it.{hint}")
    return messages


def _cmd_init(args) -> int:
    try:
        ws = init_workspace(args.directory)
    except WorkspaceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"workspace ready at {ws.root}")
    for folder in (ws.masters, ws.root / "analysis", ws.manifests, ws.reports,
                   ws.loops / "aiff", ws.loops / "wav", ws.stems):
        shown = folder.relative_to(ws.root) if folder.is_relative_to(ws.root) else folder
        print(f"  {shown}/")
    return 0


def _known_id(records, track_id: str) -> str:
    """The id tracks.csv already uses for this master, matched as a case-insensitive
    filesystem would; else the given one."""
    return next((k for k in records if k.casefold() == track_id.casefold()), track_id)


def _rebuild_master(source, master_file, ws, headroom, replaced_dir):
    """Build the lossless master beside the masters, carry the old one's tags over, keep a copy
    of the old one, then swap the new one in under the old name. Until the swap, nothing in
    masters/ has changed, so an interrupted rebuild loses nothing. Returns the copy's path."""
    from . import prep
    from .tags import copy_all_tags, copy_basic_tags

    building = Path(tempfile.mkdtemp(dir=ws.masters, prefix=".building-"))
    try:
        result = prep.prepare_master(source, building, rate=int(ws.setting("audio", "sample_rate", 48000)),
                                     subtype=ws.setting("audio", "subtype", "PCM_24"), gain_db=-headroom)
        copy_basic_tags(source, result.master)
        aside = None
        if master_file.exists():
            copy_all_tags(master_file, result.master)
            aside = prep.set_aside(master_file, replaced_dir)
        result.master.replace(master_file)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    clip = f"  CLIPPED {result.clipped} sample(s)" if result.clipped else ""
    gain = f"  {result.gain_db:+.1f} dB" if result.gain_db else ""
    print(f"  {master_file.name}  {result.source_rate} -> {result.rate} Hz{gain}{clip}")
    return aside


def _cmd_prep(args) -> int:
    from .prep import choose_sources, find_sources, is_lossless, master_path, prepare_master, same_track
    from .tags import copy_basic_tags

    ws = _workspace_or_exit()
    replaced_dir = ws.replaced_dir
    own = [d.resolve() for d in (ws.masters, replaced_dir, ws.loops, ws.stems)]   # its own sound is never a source
    sources = [s for s in find_sources(args.sources or ws.setting("sources", "paths", []))
               if not any(s.resolve().is_relative_to(d) for d in own)]
    if not sources:
        print("no audio found - pass files or folders, or set [sources] paths in loopcutter.toml "
              "(the workspace's own masters, loops and stems are never sources)", file=sys.stderr)
        return 2
    try:
        headroom = float(ws.setting("audio", "headroom_db", 0.0))
    except (TypeError, ValueError):
        headroom = -1.0
    if not math.isfinite(headroom) or headroom < 0:
        print("error: [audio] headroom_db must be a number of dB to take off, 0 or more", file=sys.stderr)
        return 2
    try:
        sources, skipped = choose_sources(sources, ws.masters)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for lossy, lossless in skipped:
        print(f"  SKIP {lossy.name}: the lossless {lossless.name} makes this master")
    records = load_tracks(ws.tracks_csv)
    made = stale = unbuilt = 0
    for source in sources:
        source = Path(source)
        track_id = _known_id(records, track_id_for(master_path(source, ws.masters)))
        earlier = records.get(track_id)
        moved_from = earlier is not None and Path(earlier.source).resolve() != source.resolve()
        master_file = ws.masters / f"{track_id}.aiff"          # the name the row and your DJ app know
        if moved_from and is_lossless(earlier.source) and is_lossless(source) is False:
            if master_file.exists():
                print(f"  KEPT {master_file.name}: built from the lossless {Path(earlier.source).name}; "
                      f"the lossy {source.name} is ignored")
            else:
                print(f"  KEPT {master_file.name}: its master is missing - run prep with "
                      f"{earlier.source} to rebuild it; the lossy {source.name} is ignored")
                unbuilt += 1
            continue
        upgrade = (moved_from and is_lossless(source) is True and is_lossless(earlier.source) is False
                   and same_track(source, earlier.duration))
        if moved_from and not upgrade and not master_file.exists():
            print(f"  CHANGED {master_file.name}: tracks.csv has it from {earlier.source}; not built "
                  "from this source - delete its tracks.csv row if this is the track you want")
            unbuilt += 1
            continue
        if upgrade:
            made += 1
            aside = _rebuild_master(source, master_file, ws, headroom, replaced_dir)
            kept = f"; a copy of the old master is in {aside}" if aside else ""
            print(f"  REBUILT {master_file.name}: from the lossless {source.name} "
                  f"(was {Path(earlier.source).name}){kept}. Run `loopcutter scan` for it again, "
                  "and re-analyse it in your DJ app: its cues were placed on the old audio")
            info = _sf.info(str(master_file))
            records[track_id] = TrackRecord(track_id=track_id, source=str(source.resolve()),
                                            master=str(master_file), sample_rate=info.samplerate,
                                            duration=info.frames / info.samplerate, bpm=0.0, phase=0.0,
                                            bar_phase=0, override_bpm=earlier.override_bpm,
                                            override_phase_ms=earlier.override_phase_ms)
            if earlier.override_phase_ms is not None:
                print(f"      check override_phase_ms for {track_id}: the new audio may start at a "
                      "slightly different point")
            save_tracks(ws.tracks_csv, records)            # the master has changed; the row must follow now
            continue
        result = prepare_master(source, ws.masters, rate=int(ws.setting("audio", "sample_rate", 48000)),
                                subtype=ws.setting("audio", "subtype", "PCM_24"), gain_db=-headroom)
        if result.stale:
            stale += 1
            print(f"  STALE {result.master.name}: its source changed; delete the master to rebuild it")
        if not result.reused:
            copy_basic_tags(source, result.master)
            made += 1
            clip = f"  CLIPPED {result.clipped} sample(s)" if result.clipped else ""
            gain = f"  {result.gain_db:+.1f} dB" if result.gain_db else ""
            print(f"  {result.master.name}  {result.source_rate} -> {result.rate} Hz{gain}{clip}")
        if earlier is None:
            records[track_id] = TrackRecord(track_id=track_id, source=str(source.resolve()),
                                            master=str(result.master), sample_rate=result.rate,
                                            duration=result.frames / result.rate,
                                            bpm=0.0, phase=0.0, bar_phase=0)
        elif moved_from:
            print(f"  CHANGED {result.master.name}: built from {earlier.source}; delete the master "
                  "and its tracks.csv row to rebuild it from this source")
        elif earlier.master != str(result.master):           # [paths] masters now points somewhere else
            records[track_id] = replace(earlier, master=str(result.master))
            print(f"  MOVED {result.master.name}: tracks.csv now has it in {result.master.parent}")
    save_tracks(ws.tracks_csv, records)
    print(f"{made} master(s) written, {len(sources) - made - unbuilt} already there, {unbuilt} not built "
          f"({stale} stale), in {ws.masters}")
    return 0


def _app_beats(app):
    if app == "serato":
        from .markers import serato_beats

        return lambda record: serato_beats(record.source)
    if app == "rekordbox":
        from .markers import open_rekordbox, rekordbox_beats

        db = open_rekordbox()
        return lambda record: rekordbox_beats(db, record.master)
    return None


def _cmd_scan(args) -> int:
    from .analyse import scan_tracks

    ws = _workspace_or_exit()
    report = scan_tracks(ws.tracks_csv, only=set(args.tracks) or None, force=args.force,
                         app=args.app or "", app_beats_for=_app_beats(args.app),
                         beats_dir=ws.beats_dir)
    text = report.text()
    print(text)
    ws.reports.mkdir(parents=True, exist_ok=True)
    (ws.reports / f"scan-{_stamp()}.txt").write_text(text + "\n")
    return 1 if report.errors else 0


def _beats_for(ws):
    from .grid import load_beats

    def load(record):
        path = ws.beats_dir / f"{record.track_id}.npz"
        return load_beats(path) if path.exists() else None
    return load


def _cmd_import(args) -> int:
    from .markers import from_rekordbox_db, from_rekordbox_xml, from_serato
    from .snap import markers_to_rows, write_manifest

    ws = _workspace_or_exit()
    tracks = load_tracks(ws.tracks_csv)
    playlist = args.playlist or ws.setting("marking", "playlist", "")
    args.source = args.source or ws.setting("marking", "app", "rekordbox")
    if args.source not in {"rekordbox", "rekordbox-xml", "serato"}:
        print(f"error: [marking] app must be rekordbox, rekordbox-xml or serato, got {args.source!r}",
              file=sys.stderr)
        return 2
    try:
        if args.source == "serato":
            paths = [Path(p) for p in args.files] or [Path(r.source) for r in tracks.values()]
            markers = from_serato(paths)
        elif args.source == "rekordbox":
            if not playlist:
                raise ValueError("name the playlist with --playlist or [marking] playlist")
            markers = from_rekordbox_db(playlist)
        else:
            if not args.xml:
                raise ValueError("--from rekordbox-xml needs --xml FILE")
            markers = from_rekordbox_xml(Path(args.xml), playlist or None)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    result = markers_to_rows(markers, tracks, beats_for=_beats_for(ws),
                             max_shift_ms=(args.max_shift_ms if args.max_shift_ms is not None else ws.setting("snap", "max_shift_ms", 60)))
    out = Path(args.out) if args.out else ws.manifests / f"import-{args.source}-{_stamp()}.csv"
    try:
        write_manifest(result.rows, out)
    except FileExistsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{len(markers)} marker(s) -> {len(result.rows)} row(s) in {out}")
    if result.moves_ms:
        moves = result.moves_ms
        print(f"  moved onto the grid: median {statistics.median(moves):+.1f} ms, "
              f"range {min(moves):+.1f} to {max(moves):+.1f} ms")
    for problem in result.problems:
        print(f"  SKIP {problem}", file=sys.stderr)
    return 1 if result.problems else 0


def _cmd_resolve(args) -> int:
    from .snap import SnapError, grid_at, snap_time

    ws = _workspace_or_exit()
    tracks = load_tracks(ws.tracks_csv)
    beats_for = _beats_for(ws)
    path = Path(args.manifest)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, restkey="_extra", restval="")
        fields, rows = list(reader.fieldnames or []), list(reader)
    ragged = [n for n, row in enumerate(rows, start=2) if "_extra" in row]
    if ragged:
        for number in ragged:
            print(f"  FAIL row {number}: more cells than the header - quote any value "
                  "that contains a comma", file=sys.stderr)
        print(f"{path} left unchanged", file=sys.stderr)
        return 2
    for column in ("source", "bpm", "key", "snap", "notes"):
        if column not in fields:
            fields.append(column)
    limit = (args.max_shift_ms if args.max_shift_ms is not None else ws.setting("snap", "max_shift_ms", 60))
    failures = changed = 0
    for number, row in enumerate(rows, start=2):
        track_id = row.get("track_id")
        mode = (row.get("snap") or "").strip().lower()
        if not track_id:
            if mode:
                print(f"  FAIL row {number}: snap needs a track_id", file=sys.stderr)
                failures += 1
            continue
        record = tracks.get(track_id)
        if record is None:
            print(f"  FAIL row {number}: {track_id!r} is not in tracks.csv", file=sys.stderr)
            failures += 1
            continue
        try:
            if mode not in {"", "beat", "bar"}:
                raise ValueError("snap must be beat, bar or empty")
            if mode and not row.get("start"):
                raise ValueError("snap needs a start")
            done = not mode and row.get("bpm") and row.get("source")
            if not row.get("start") and not row.get("bpm") and "grid-fit" in record.flags.split(";"):
                raise ValueError("this track's tempo moves, so give a start (or a bpm) for this row")
            at = row.get("start") or row.get("downbeat")
            start = parse_position(at) if at else 0.0
            grid, bpm = (None, 0.0) if done else grid_at(record, start, beats_for)
            if mode and "phase" in record.flags.split(";") and record.override_phase_ms is None:
                raise ValueError("this track's grid phase isn't confident - set override_phase_ms "
                                 "in tracks.csv, or mark it in rekordbox and import")
            moved = snap_time(start, grid, mode, limit) if mode else None
        except (SnapError, ValueError) as exc:
            print(f"  FAIL row {number}: {exc}", file=sys.stderr)
            failures += 1
            continue
        row["source"] = row.get("source") or record.master
        row["bpm"] = row.get("bpm") or f"{bpm:g}"
        row["key"] = row.get("key") or record.key
        if moved is not None:
            row["start"], row["snap"] = f"{moved.snapped:.6f}", ""
            row["notes"] = (row.get("notes", "") + f" resolved {moved.shift_ms:+.1f} ms").strip()
            print(f"  row {number}: start moved {moved.shift_ms:+.1f} ms onto the {mode}")
        changed += 1
    ws.reports.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, ws.reports / f"{path.stem}.{_stamp()}.bak.csv")
    temp = path.with_suffix(".partial.csv")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print(f"{changed} row(s) resolved in {path}; backup in {ws.reports}")
    return 1 if failures else 0


def _cmd_stems(args) -> int:
    from .stems import DEFAULT_MODEL, conform_stems, separate

    ws = _workspace_or_exit()
    tracks = load_tracks(ws.tracks_csv)
    model = args.model or (DEFAULT_MODEL if args.engine == "audio-separator" else "htdemucs_6s")
    failures = 0
    for track_id in args.tracks:
        record = tracks.get(track_id)
        if record is None:
            print(f"  FAIL {track_id}: not in tracks.csv", file=sys.stderr)
            failures += 1
            continue
        try:
            raw = separate(record.master, ws.stems, engine=args.engine, model=model)
            stems = conform_stems(raw, record.master, ws.stems / track_id)
        except ImportError as exc:
            print(f"error: {exc.name or exc} isn't installed - install loopcutter[stems]", file=sys.stderr)
            return 2
        except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
            print(f"  FAIL {track_id}: {exc}", file=sys.stderr)
            failures += 1
            continue
        clipped = sum(getattr(stems, "clipped", {}).values())
        level = f"{getattr(stems, 'gain_db', 0.0):+.2f} dB against the master"
        print(f"  {track_id}: " + ", ".join(sorted(stems)) + f" ({level}"
              + (f", {clipped} sample(s) clipped" if clipped else "") + ")")
    return 1 if failures else 0


def _tag(result, spec, extra=None) -> None:
    from .tags import write_loop_tags

    try:
        key = parse_key(spec.key) if spec.key else None
    except KeyParseError:
        key = None
    length = "oneshot" if spec.kind == "oneshot" else f"{spec.bars:g}bar"
    write_loop_tags(result.output, bpm=spec.bpm or None, key=key, stem=spec.stem,
                    title=f"{spec.track or spec.source.stem} [{spec.label}][{length}]",
                    artist=spec.artist, comment=spec.label, extra=extra)


def _provenance_tags(spec, code, source_file) -> dict[str, str]:
    from .provenance import source_text

    return {"PROVENANCE_CODE": code, "SOURCE": source_text(spec, source_file)}


def _cmd_cut(args) -> int:
    ws = find_workspace()
    tracks_csv = args.tracks or (ws.tracks_csv if ws else None)
    tracks = load_tracks(tracks_csv) if tracks_csv else {}
    try:
        specs = load_manifest(args.manifest, args.audio_root)
    except ManifestError as exc:
        print(f"manifest error: {exc}", file=sys.stderr)
        return 2
    out_root = Path(args.out) if args.out else (ws.loops / args.format if ws else Path("loops"))
    layout = args.layout or ("library" if ws else "flat")
    tagging = args.tag if args.tag is not None else (ws is not None and args.format == "aiff")
    coding = args.code if args.code is not None else ws is not None
    if tagging and args.format == "flac":
        print("error: --tag writes ID3 tags, which FLAC files don't use", file=sys.stderr)
        return 2

    print(f"{len(specs)} loop(s) in {args.manifest}")
    if importlib.util.find_spec("librosa") is None:
        print("  note: librosa isn't installed, so beat_alignment can't be judged; "
              "install loopcutter[verify]")
    for line in _tiling_warnings(specs):
        print(f"  note: {line}")
    for spec in specs:
        if spec.kind == "loop" and spec.bars not in LIVE_INFERS_BARS:
            print(f"  note: {spec.slug}: Live infers tempo only for 1, 2, 4, 8 and 16-bar clips; "
                  f"set this one to {spec.bpm:g} BPM by hand")
    if args.dry_run:
        for spec in specs:
            print(f"  row {spec.row_number}: {spec.slug}  {spec.bars:g} bars @ {spec.bpm:g} BPM "
                  f"from {spec.start_seconds:.6f}s  <- {spec.source.name}")
        return 0

    from .provenance import index_row, update_index

    failures, indexed = 0, []
    for spec in specs:
        named = spec                       # naming and identity come from the row, before a stem swaps the source
        code = loop_code(named)
        timing_source = None
        if spec.stem and spec.stem != "full" and spec.track_id and ws is not None:
            stem_file = ws.stems / spec.track_id / f"{spec.stem}.aiff"
            if not stem_file.exists():
                print(f"  FAIL row {spec.row_number}: no {spec.stem} stem yet - run "
                      f"`loopcutter stems \"{spec.track_id}\"`", file=sys.stderr)
                failures += 1
                continue
            # keep the track's name: the file is now bass.aiff, but the loop is still this track's
            timing_source = spec.source
            spec = replace(spec, source=stem_file, track=spec.track or spec.source.stem)
        elif spec.stem and spec.stem != "full":
            print(f"  note: row {spec.row_number}: the {spec.stem} row is cut from its source as given; "
                  "give it a track_id in a workspace to cut it from separated stems")
        record = tracks.get(spec.track_id) if spec.track_id else None
        out_dir = out_root / library_subdir(spec) if layout == "library" else out_root
        source_file = (record.source if record is not None and record.source else None) or named.source
        filename = build_filename(spec, args.format, code=code if coding else None)
        try:
            if spec.kind == "oneshot":
                result = cut_oneshot(spec, out_dir=out_dir, fmt=args.format, subtype=args.subtype,
                                     snap_ms=args.snap_ms, trim_db=args.trim_db, filename=filename)
            else:
                result = cut_loop(spec, out_dir=out_dir, fmt=args.format, subtype=args.subtype,
                                  snap_ms=args.snap_ms, fade_ms=args.fade_ms, trim_db=args.trim_db,
                                  xfade_ms=args.xfade_ms if spec.xfade_ms is None else spec.xfade_ms,
                                  filename=filename)
        except (FileNotFoundError, ValueError) as exc:
            print(f"  FAIL row {spec.row_number}: {exc}", file=sys.stderr)
            failures += 1
            continue
        result.timing_source = timing_source
        # A track whose tempo moves has no single tempo to check against; measure the audio.
        steady = record is not None and ("grid-fit" not in record.flags.split(";") or record.override_bpm)
        # The tempo scan proposed, which import and resolve write: machine-made tracks are rounded
        # to a whole BPM when the fit is within 0.01, and the check holds rows to that proposal.
        reference = (record.override_bpm or record.bpm or record.bpm_fitted) if steady else None
        report = verify_cut(result, check_bpm=args.check_bpm or record is not None,
                            reference_bpm=reference)
        if record is not None and not steady and spec.kind == "loop":
            from .snap import same_tempo

            track_bpm = record.bpm_fitted or record.bpm
            if track_bpm and not same_tempo(spec.bpm, track_bpm):
                report.checks.append(Check("bpm_match", False,
                                           f"declared {spec.bpm:g}, the track runs at {track_bpm:.2f}: "
                                           "a half- or double-time reading of the beats"))
        if args.lenient:
            for check in report.checks:
                if check.name == "beat_alignment" and not check.passed:
                    check.passed, check.warn = True, True
        if tagging and report.ok:
            _tag(result, spec, extra=_provenance_tags(named, code, source_file))
            if _sf.info(str(result.output)).frames != result.length_samples:
                report.checks.append(Check("tagging", False, "tagging changed the audio length"))
        if not report.ok:
            failures += 1
            result.output.unlink(missing_ok=True)          # a loop that failed its checks never reaches the library
            print(f"  FAIL {result.output.name} (not kept)", file=sys.stderr)
            for check in report.failures:
                print(f"         {check.name}: {check.detail}", file=sys.stderr)
            continue
        indexed.append(index_row(named, code, result.output, out_root, source_file, args.manifest))
        if coding:                         # an uncoded or stale-coded copy is the same loop: replace it
            for older in copies_of(result.output.parent, spec, args.format):
                if not os.path.samefile(older, result.output):        # never the file just written (on APFS an
                    older.unlink()                                    # NFD spelling of its name is that file)
        snap = f" snap {result.snap_offset_samples:+d}" if result.snap_offset_samples else ""
        print(f"  ok  {result.output.relative_to(out_root)}  {result.length_samples} samples{snap}")
        for check in report.warnings:
            print(f"      warn {check.name}: {check.detail}")

    if indexed:
        update_index(out_root, indexed)
    if failures:
        print(f"\n{failures} of {len(specs)} failed", file=sys.stderr)
        return 1
    print(f"\nall {len(specs)} loops written to {out_root}")
    return 0


def _cmd_provenance(args) -> int:
    """Codes, SOURCE tags and index rows for loops already cut (by a version without codes)."""
    from .provenance import index_row, update_index
    from .tags import write_extra_tags

    ws = find_workspace()
    tracks = load_tracks(ws.tracks_csv) if ws else {}
    out_root = Path(args.out) if args.out else (ws.loops / args.format if ws else Path("loops"))
    layout = args.layout or ("library" if ws else "flat")
    rows, missing = [], 0
    for manifest in args.manifests:
        try:
            specs = load_manifest(manifest, args.audio_root)
        except ManifestError as exc:
            print(f"manifest error: {exc}", file=sys.stderr)
            return 2
        for spec in specs:
            code = loop_code(spec)
            out_dir = out_root / library_subdir(spec) if layout == "library" else out_root
            coded = out_dir / build_filename(spec, args.format, code=code)
            found = copies_of(out_dir, spec, args.format)
            if not found:
                missing += 1
                print(f"  not cut yet: row {spec.row_number} {build_filename(spec, args.format)}")
                continue
            path = next((p for p in found if same_name(p.name, coded.name)), found[0])
            if not same_name(path.name, coded.name) and not args.keep_names and not args.dry_run:
                os.replace(path, coded)              # uncoded, or coded from another spelling of the row
                path = coded
            record = tracks.get(spec.track_id) if spec.track_id else None
            source_file = (record.source if record is not None and record.source else None) or spec.source
            if not args.dry_run and args.format == "aiff":
                write_extra_tags(path, _provenance_tags(spec, code, source_file))
            rows.append(index_row(spec, code, path, out_root, source_file, manifest))
            print(f"  {code}  {path.relative_to(out_root)}")
    if rows and not args.dry_run:
        update_index(out_root, rows)
    print(f"\n{len(rows)} loop(s) recorded in {out_root / 'provenance.csv'}" + (f", {missing} not cut yet" if missing else ""))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loopcutter")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create a private workspace (masters, manifests, loops ...)")
    init.add_argument("directory", nargs="?", default=".")
    init.set_defaults(func=_cmd_init)

    prep = sub.add_parser("prep", help="make lossless working masters at the workspace rate")
    prep.add_argument("sources", nargs="*", help="files or folders (default: [sources] paths)")
    prep.set_defaults(func=_cmd_prep)

    scan = sub.add_parser("scan", help="analyse masters: grid, phase, key, app cross-check")
    scan.add_argument("tracks", nargs="*", help="track_ids to analyse (default: all pending)")
    scan.add_argument("--app", choices=["serato", "rekordbox"], default=None)
    scan.add_argument("--force", action="store_true", help="re-analyse tracks already done")
    scan.set_defaults(func=_cmd_scan)

    imp = sub.add_parser("import", help="turn loops marked in DJ software into a resolved manifest")
    imp.add_argument("--from", dest="source", default=None, choices=["rekordbox", "rekordbox-xml", "serato"],
                     help="default: [marking] app in loopcutter.toml")
    imp.add_argument("files", nargs="*", help="Serato: audio files (default: every source)")
    imp.add_argument("--playlist", default=None)
    imp.add_argument("--xml", default=None, help="rekordbox XML export (for rekordbox-xml)")
    imp.add_argument("--out", default=None)
    imp.add_argument("--max-shift-ms", type=float, default=None)
    imp.set_defaults(func=_cmd_import)

    res = sub.add_parser("resolve", help="fill rows from tracks.csv and snap starts marked snap=beat|bar")
    res.add_argument("manifest")
    res.add_argument("--max-shift-ms", type=float, default=None)
    res.set_defaults(func=_cmd_resolve)

    cut = sub.add_parser("cut", help="cut every loop in a resolved manifest")
    cut.add_argument("manifest")
    cut.add_argument("--out", default=None, help="default: loops/<format> in a workspace, else ./loops")
    cut.add_argument("--audio-root", default=None,
                     help="base directory for relative source paths "
                          "(defaults to the current working directory)")
    cut.add_argument("--tracks", default=None, help="tracks.csv for the tempo check (default: the workspace's)")
    cut.add_argument("--layout", choices=["flat", "library"], default=None,
                     help="library files loops as <stem>/<tempo band>/ (default in a workspace)")
    cut.add_argument("--tag", action=argparse.BooleanOptionalAction, default=None,
                     help="write BPM, key and stem tags (default: on for AIFF in a workspace)")
    cut.add_argument("--format", default="aiff", choices=["aiff", "wav", "flac"])
    cut.add_argument("--subtype", default="PCM_24")
    cut.add_argument("--snap-ms", type=float, default=2.0)
    cut.add_argument("--fade-ms", type=float, default=0.5)
    cut.add_argument("--trim-db", type=float, default=0.0, help="gain for every loop, e.g. -1.0")
    cut.add_argument("--xfade-ms", type=float, default=0.0,
                     help="crossfade the loop's tail into the audio before its start (a row's xfade_ms wins)")
    cut.add_argument("--check-bpm", action="store_true",
                     help="measure the tempo from the audio (automatic for analysed tracks)")
    cut.add_argument("--lenient", action="store_true",
                     help="report beat_alignment failures as warnings (for unsteady material)")
    cut.add_argument("--dry-run", action="store_true")
    cut.add_argument("--code", action=argparse.BooleanOptionalAction, default=None,
                     help="end each name with a provenance code [LC-...] (default in a workspace)")
    cut.set_defaults(func=_cmd_cut)

    prov = sub.add_parser("provenance", help="add codes, SOURCE tags and provenance.csv rows to loops already cut")
    prov.add_argument("manifests", nargs="+")
    prov.add_argument("--out", default=None, help="default: loops/<format> in a workspace, else ./loops")
    prov.add_argument("--audio-root", default=None)
    prov.add_argument("--layout", choices=["flat", "library"], default=None)
    prov.add_argument("--format", default="aiff", choices=["aiff", "wav", "flac"])
    prov.add_argument("--keep-names", action="store_true", help="tag and index, but don't add the code to names")
    prov.add_argument("--dry-run", action="store_true")
    prov.set_defaults(func=_cmd_provenance)

    stems = sub.add_parser("stems", help="separate masters into stems at the master's rate")
    stems.add_argument("tracks", nargs="+", help="track_ids from tracks.csv")
    stems.add_argument("--engine", choices=["audio-separator", "demucs"], default="audio-separator")
    stems.add_argument("--model", default=None)
    stems.set_defaults(func=_cmd_stems)

    keys = sub.add_parser(
        "keys",
        help="work out the best session key(s) for a library of loops")
    keys.add_argument("path", help="CSV, XLSX or manifest with a key column")
    keys.add_argument("--keys", type=int, default=3,
                      help="how many session keys to plan for (default 3)")
    keys.add_argument("--semitones", type=int, default=3,
                      help="transposition limit either way, 0-6 (default 3). "
                           "4 and 5 are past the usual comfort zone but are "
                           "guidance, not physics")
    keys.add_argument("--comfort", type=int, default=COMFORT_SEMITONES,
                      help="shifts beyond this are flagged for audition "
                           f"(default {COMFORT_SEMITONES})")
    keys.add_argument("--sweep", action="store_true",
                      help="tabulate coverage at every limit from 0 to 6")
    keys.add_argument("--relative", action="store_true",
                      help="also allow relative major/minor as a free match")
    keys.add_argument("--sheet", default=None,
                      help="worksheet name, for multi-sheet xlsx files")
    keys.add_argument("--histogram", action="store_true",
                      help="also print the key distribution")
    keys.add_argument("-v", "--verbose", action="store_true",
                      help="list every loop and its transposition")
    keys.set_defaults(func=_cmd_keys)

    inspect = sub.add_parser("inspect", help="print audio file facts")
    inspect.add_argument("path")
    inspect.add_argument("--bpm", type=float, default=None)
    inspect.set_defaults(func=_cmd_inspect)

    return parser


def _cmd_inspect(args: argparse.Namespace) -> int:
    import soundfile as sf

    info = sf.info(args.path)
    print(f"{args.path}")
    print(f"  {info.samplerate} Hz, {info.channels} ch, {info.subtype}")
    print(f"  {info.frames} frames, {info.duration:.3f} s")
    if args.bpm:
        beats = info.duration * args.bpm / 60.0
        print(f"  at {args.bpm} BPM that is {beats:.4f} beats "
              f"({beats / 4:.4f} bars)")
    return 0


def _cmd_keys(args: argparse.Namespace) -> int:
    try:
        load = load_keys(args.path, sheet=args.sheet)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not load.entries:
        print("No readable keys found.", file=sys.stderr)
        return 1

    if not 0 <= args.semitones <= MAX_POSSIBLE_SEMITONES:
        print(f"error: --semitones must be 0 to {MAX_POSSIBLE_SEMITONES}. "
              "A tritone is the furthest two keys can be; past that you are "
              "travelling the other way round the circle.", file=sys.stderr)
        return 2

    plan = plan_sessions(
        load.entries,
        max_keys=args.keys,
        max_semitones=args.semitones,
        allow_relative=args.relative,
        total_rows=load.total_rows,
    )
    print(render(plan, load, verbose=args.verbose, comfort=args.comfort))

    if args.sweep:
        print()
        print(render_sweep(
            sweep(load.entries, max_keys=args.keys,
                  allow_relative=args.relative, comfort=args.comfort),
            max_keys=args.keys, comfort=args.comfort))

    if args.histogram:
        print()
        print(render_histogram(load.entries))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except WorkspaceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        # Piped into head or less and the reader went away. Not an error.
        try:
            sys.stdout.close()
        except BrokenPipeError:
            pass
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
