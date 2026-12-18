"""`merge`: combine several databases into one -- copies of one project
reviewed on different computers, separate surveys, or both.

    mbariml merge laptop.duckdb lab.duckdb ship.duckdb merged.duckdb
    mbariml merge --base original.duckdb laptop.duckdb lab.duckdb merged.duckdb

The inputs are only read; the merged database is a new file.

What counts as the same ROI
---------------------------
A row is matched across databases by its id together with the facts no
command ever rewrites: the image's filename, the model's own label, class and
confidence, and (for video) the frame and track. Copies of one database share
ids for the same ROIs, so their rows match and their edits are compared. A row
whose id another database uses for a *different* ROI -- the usual result of
two computers each drawing a box (each takes "one past the highest id") or
each ingesting a new video -- doesn't match, is kept as its own ROI, and the
later one gets a new id. Databases that never shared anything just stack.
The image *path* isn't part of the match: it differs between computers for
the same file (/Users/... here, /Volumes/... there).

Which edit wins
---------------
Each ROI's label (new_label + verified) and its box (x/y min/max, with the
crop, sharpness and embeddings that belong to that box) are decided
separately, so a relabel on one computer and a box drag on another both
survive.

* With --base (the database the copies were made from) a copy's value is an
  edit exactly when it differs from the base's. One edit, or several that
  agree, is taken. Rows the base has and a copy lacks were deleted there.
* Without it, the original is inferred: a verified label beats an unverified
  one (labelling something sets verified), and otherwise the value most
  copies still hold is taken to be the original, so the one copy that
  differs is the edit. With two copies that disagree there is no majority,
  so every such difference is a conflict -- keep the original and pass it as
  --base. A copy is taken to have deleted a row when it shares ROIs with
  higher ids with a database that still has it (ids only grow, so it must
  have had the row when it was copied). An Unverify is lost when another
  copy still has the ROI verified.

Two different edits of one thing is a conflict: the database listed first
(among those that edited it) wins, and the ROI is listed in
MERGED_merge_conflicts.csv -- open it with `mbariml review MERGED --list
MERGED_merge_conflicts.csv` to settle each one. A deletion on one computer of
an ROI another computer labelled, verified or moved keeps the ROI and lists
it too (without --base: when the copies that kept it disagree about it, or
the one copy left has it verified). Renumbered ROIs are listed in MERGED_merge_ids.csv (database, old
roi_index, new roi_index), for any list CSV that names the old numbers.

Not merged: `fixtures` tables (re-run `mbariml fixtures`; it takes seconds),
and any table mbariml doesn't own, which is copied unchanged from the first
database that has it. White-balance picks (<database>_white.json) are merged,
the first database's pick winning for a source picked on several.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import typer

from mbariml import db
from mbariml.logging_utils import get_logger

app = typer.Typer(help="Merge several databases into one.")
logger = get_logger(__name__)

# The facts that identify an ROI across copies (never rewritten by any command).
IDENTITY = ("id", "image_name", "label", "class_id", "confidence", "frame_number", "track_id")
BOX = ("x_min", "y_min", "x_max", "y_max")
OWN_TABLES = {"predictions", "run_info", "fixtures", "fixture_info"}
WHITE_SUFFIX = "_white.json"   # mbariml.gui.colour.WHITE_SUFFIX, without importing the GUI


def _columns(conn, alias: str, table: str = "predictions") -> dict[str, str]:
    return dict(conn.execute(
        "SELECT column_name, data_type FROM duckdb_columns() WHERE database_name = ? AND table_name = ? "
        "ORDER BY column_index", [alias, table]).fetchall())


def _tables(conn, alias: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT table_name FROM duckdb_tables() WHERE database_name = ? ORDER BY table_name", [alias]).fetchall()]


def _load(conn, alias: str) -> dict[tuple, tuple]:
    """identity -> (box, (new_label, verified), evoc_clust, has_embedding, has_bioclip) for every row."""
    cols = _columns(conn, alias)
    col = lambda c, default="NULL": c if c in cols else default  # old databases lack the later columns
    sql = f"""
        SELECT id, image_name, label, class_id, ROUND(confidence, 4), {col('frame_number')}, {col('track_id')},
               x_min, y_min, x_max, y_max, new_label, COALESCE({col('verified', '0')}, 0),
               {col('evoc_clust')}, {col('embedding')} IS NOT NULL, {col('bioclip_embedding')} IS NOT NULL
        FROM {alias}.predictions
    """
    return {r[:7]: (r[7:11], (r[11], int(r[12])), r[13], r[14], r[15]) for r in conn.execute(sql).fetchall()}


def _distinct(values) -> list:
    seen = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def _choose(values: dict[int, object], base, *, is_label: bool) -> tuple[int, bool]:
    """Which database's value to keep, among those holding the ROI (in input
    order). Returns (database index, conflict?). See the module docstring."""
    holders = list(values)
    if len(_distinct(values.values())) == 1:
        return holders[0], False
    if base is not None:
        edits = {k: v for k, v in values.items() if v != base}
        return next(iter(edits)), len(_distinct(edits.values())) > 1
    # Labelling sets verified, so a verified label outranks an unverified one;
    # among the rest, the value most copies still hold is the original.
    if is_label and any(v[1] == 1 for v in values.values()):
        values = {k: v for k, v in values.items() if v[1] == 1}
        if len(_distinct(values.values())) == 1:
            return next(iter(values)), False
    counts = Counter(values.values()).most_common()
    if counts[0][1] >= 2 and (len(counts) == 1 or counts[1][1] < counts[0][1]):
        edits = {k: v for k, v in values.items() if v != counts[0][0]}
        return next(iter(edits)), len(_distinct(edits.values())) > 1
    return next(iter(values)), True


def _describe(kind: str, values: dict[int, object], winner: int, model_label=None) -> str:
    if kind == "label":   # as review shows it: the new label, else the model's
        shown = {k: f"{v[0] if v[0] is not None else model_label}{' ✓' if v[1] else ''}" for k, v in values.items()}
    else:
        shown = {k: "box " + ",".join(f"{x:.0f}" for x in v) for k, v in values.items()}
    parts = " / ".join(f"#{k + 1} {s}" for k, s in shown.items())
    return f"{kind}: {parts} -> #{winner + 1}"


def _merge_white(inputs: list[Path], output: Path) -> int:
    merged: dict = {}
    for p in inputs:
        side = p.with_name(p.stem + WHITE_SUFFIX)
        if side.exists():
            try:
                for k, v in json.loads(side.read_text()).items():
                    merged.setdefault(k, v)
            except (ValueError, AttributeError):
                logger.warning("Skipping unreadable white-balance picks: %s", side)
    if merged:
        output.with_name(output.stem + WHITE_SUFFIX).write_text(json.dumps(merged, indent=1))
    return len(merged)


def merge(
    paths: list[str] = typer.Argument(..., metavar="DATABASES",  # noqa: B008 -- typer's pattern
                                      help="The databases to merge, then the merged database to write "
                                      "(a new file). List the database you trust most first: it wins conflicts."),
    base: str = typer.Option(None, "--base", help="The database the inputs were copied from, if you still have "
                             "it. Then every edit and deletion is known exactly instead of inferred."),
) -> None:
    """Merge databases: copies of one project reviewed on different computers,
    separate surveys, or both. The inputs are only read.

    Each ROI's label and box are taken from whichever copy changed them; two
    different changes of one thing are listed in MERGED_merge_conflicts.csv for
    `mbariml review MERGED --list`. ROIs added on different computers are all
    kept, renumbered where two took the same id (MERGED_merge_ids.csv).
    """
    # "db1, db2," typed with commas: forgive a trailing comma when the bare path exists.
    paths = [p[:-1] if p.endswith(",") and not Path(p).exists() and Path(p[:-1]).exists() else p for p in paths]
    if len(paths) < 3:
        raise typer.BadParameter("Give at least two databases to merge, then the merged database to write.")
    inputs, output = [Path(p) for p in paths[:-1]], Path(paths[-1])
    for p in inputs + ([Path(base)] if base else []):
        db.require_database(p)
    resolved = [p.resolve() for p in inputs]
    if len(set(resolved)) < len(resolved):
        raise typer.BadParameter("The same database is listed twice.")
    if output.exists():
        raise typer.BadParameter(f"{output} already exists. The merged database must be a new file.")
    if output.resolve() in resolved or (base and output.resolve() == Path(base).resolve()):
        raise typer.BadParameter("The merged database can't be one of the inputs.")

    t0 = time.time()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".merging")
    tmp.unlink(missing_ok=True)
    try:
        with db.init_curation_db(tmp) as conn:
            quote = lambda p: "'" + str(p).replace("'", "''") + "'"
            for k, p in enumerate(inputs):
                conn.execute(f"ATTACH {quote(p)} AS in{k} (READ_ONLY)")
            if base:
                conn.execute(f"ATTACH {quote(base)} AS base (READ_ONLY)")
            report = _merge(conn, inputs, bool(base), output)
        tmp.rename(output)
    except BaseException:
        tmp.unlink(missing_ok=True)
        Path(str(tmp) + ".wal").unlink(missing_ok=True)
        raise
    report["white"] = _merge_white(inputs, output)
    _print_report(report, inputs, base, output, time.time() - t0)


def _merge(conn, inputs: list[Path], have_base: bool, output: Path) -> dict:
    n = len(inputs)
    aliases = [f"in{k}" for k in range(n)]

    # Embeddings from different models would be compared as if they weren't.
    for column in ("embedding", "bioclip_embedding"):
        dims = {}
        for k, a in enumerate(aliases):
            if column in _columns(conn, a):
                d = conn.execute(f"SELECT len({column}) FROM {a}.predictions WHERE {column} IS NOT NULL LIMIT 1").fetchone()
                if d:
                    dims[k] = d[0]
        if len(set(dims.values())) > 1:
            raise typer.BadParameter(
                f"The databases' {column} vectors have different lengths "
                f"({', '.join(f'#{k + 1}: {d}' for k, d in dims.items())}), so they come from different models. "
                f"Re-embed with `mbariml embed --force` so they match, then merge.")

    logger.info("Reading %d databases", n)
    rows = [_load(conn, a) for a in aliases]
    base_rows = _load(conn, "base") if have_base else {}
    if have_base:
        for k, r in enumerate(rows):
            if not r.keys() & base_rows.keys():
                raise typer.BadParameter(f"{inputs[k]} shares no ROIs with --base, so it isn't a copy of it.")

    holders: dict[tuple, list[int]] = defaultdict(list)
    for k, r in enumerate(rows):
        for key in r:
            holders[key].append(k)

    # Without a base: the highest id two databases share, per pair -- a
    # database lacking a row below that line had it once, so deleted it.
    shared_max = [[-1] * n for _ in range(n)]
    if not have_base:
        for key, hs in holders.items():
            if len(hs) > 1:
                for x in hs:
                    for y in hs:
                        shared_max[x][y] = max(shared_max[x][y], key[0])

    plan = []
    stats = Counter()
    for key, hs in holders.items():
        b = base_rows.get(key)
        boxes = {k: rows[k][key][0] for k in hs}
        labels = {k: rows[k][key][1] for k in hs}

        missing = [x for x in range(n) if x not in hs]
        if have_base:
            deleted_by = missing if b is not None else []
        else:
            deleted_by = [x for x in missing if any(key[0] < shared_max[x][y] for y in hs)]
        if deleted_by:
            if have_base:
                edited = [k for k in hs if boxes[k] != b[0] or labels[k] != b[1]]
            elif len(_distinct(boxes.values())) > 1 or len(_distinct(labels.values())) > 1:
                edited = hs     # the copies that kept it disagree: someone changed it
            else:               # they agree, so it's as copied -- unless one copy is all that's left
                edited = hs if len(hs) == 1 and labels[hs[0]][1] == 1 else []
            if not edited:
                stats["deleted"] += 1
                continue
            stats["deletion_kept"] += 1
            delete_note = (f"deleted on {', '.join(f'#{x + 1}' for x in deleted_by)}; kept because "
                           f"{', '.join(f'#{k + 1}' for k in edited)} labelled, verified or moved it")
        else:
            delete_note = None

        box_src, box_conflict = _choose(boxes, b[0] if b else None, is_label=False)
        lab_src, lab_conflict = _choose(labels, b[1] if b else None, is_label=True)
        stats["box_from_other"] += box_src != hs[0]
        stats["label_from_other"] += lab_src != hs[0]
        notes = [delete_note] if delete_note else []
        if box_conflict:
            notes.append(_describe("box", boxes, box_src))
        if lab_conflict:
            notes.append(_describe("label", labels, lab_src, model_label=key[2]))

        # The embeddings belong to the box: take them from a copy holding this
        # exact box that has them (the box's own copy first).
        chosen_box = boxes[box_src]
        order = [box_src] + [k for k in hs if k != box_src]
        emb_src = next((k for k in order if boxes[k] == chosen_box and rows[k][key][3]), box_src)
        bio_src = next((k for k in order if boxes[k] == chosen_box and rows[k][key][4]), box_src)

        new_label, verified = labels[lab_src]
        plan.append({"key": key, "old_id": key[0], "box_src": box_src, "new_label": new_label,
                     "verified": verified, "evoc_clust": rows[lab_src][key][2],
                     "emb_src": emb_src, "bio_src": bio_src, "holders": hs, "in_base": b is not None,
                     "notes": notes})
        stats["shared" if len(hs) > 1 else "only_one"] += 1

    # One id per ROI: where two ROIs claim an id, the one in the base / in most
    # databases / in the earliest-listed database keeps it; the rest get new ones.
    by_id: dict[int, list[dict]] = defaultdict(list)
    for p in plan:
        by_id[p["old_id"]].append(p)
    next_id = max((p["old_id"] for p in plan), default=-1) + 1
    renumbered = []
    for old_id in sorted(by_id):
        claim = sorted(by_id[old_id], key=lambda p: (not p["in_base"], -len(p["holders"]), p["holders"][0]))
        claim[0]["new_id"] = old_id
        for p in claim[1:]:
            p["new_id"] = next_id
            next_id += 1
            renumbered.append(p)

    # Write: every row from the copy whose box was chosen, with the chosen
    # label and the ids above; then embeddings that came from another copy.
    out_cols = _columns(conn, "main")
    for a in aliases:
        for c, t in _columns(conn, a).items():
            if c not in out_cols:
                db.ensure_column(conn, "predictions", c, t)
                out_cols[c] = t
    df = pd.DataFrame([{k: p[k] for k in ("new_id", "old_id", "box_src", "new_label", "verified",
                                           "evoc_clust", "emb_src", "bio_src")} for p in plan])
    if df.empty:
        df = pd.DataFrame(columns=["new_id", "old_id", "box_src", "new_label", "verified", "evoc_clust",
                                   "emb_src", "bio_src"])
    df = df.astype({"new_id": "int64", "old_id": "int64", "box_src": "int64", "verified": "int64",
                    "emb_src": "int64", "bio_src": "int64", "evoc_clust": "Int64", "new_label": "object"})
    conn.register("merge_plan", df)
    override = {"id": "p.new_id", "roi_index": "p.new_id", "new_label": "p.new_label",
                "verified": "p.verified", "evoc_clust": "p.evoc_clust",
                "embedding": "CASE WHEN p.emb_src = p.box_src THEN s.embedding END",
                "bioclip_embedding": "CASE WHEN p.bio_src = p.box_src THEN s.bioclip_embedding END"}
    for k, a in enumerate(aliases):
        src_cols = _columns(conn, a)
        exprs = []
        for c in out_cols:
            if c in override and (c not in ("embedding", "bioclip_embedding") or c in src_cols):
                exprs.append(override[c])
            else:
                exprs.append(f"s.{c}" if c in src_cols else "NULL")
        logger.info("Writing rows from %s", inputs[k])
        conn.execute(f"""
            INSERT INTO predictions ({', '.join(out_cols)})
            SELECT {', '.join(exprs)}
            FROM merge_plan p JOIN {a}.predictions s ON s.id = p.old_id
            WHERE p.box_src = {k}
            ORDER BY p.new_id
        """)
    for column, src in (("embedding", "emb_src"), ("bioclip_embedding", "bio_src")):
        for k, a in enumerate(aliases):
            if column in _columns(conn, a):
                conn.execute(f"""
                    UPDATE predictions SET {column} = s.{column}
                    FROM merge_plan p, {a}.predictions s
                    WHERE p.{src} = {k} AND p.{src} <> p.box_src AND s.id = p.old_id AND predictions.id = p.new_id
                """)

    # run_info: every input's, once each. Other tables: see the module docstring.
    for a in aliases:
        if "run_info" in _tables(conn, a):
            conn.execute(f"INSERT INTO run_info SELECT model_path, detected_at FROM {a}.run_info "
                         f"EXCEPT SELECT model_path, detected_at FROM run_info")
    copied, had_fixtures = {}, False
    for k, a in enumerate(aliases):
        for t in _tables(conn, a):
            if t in ("fixtures", "fixture_info"):
                had_fixtures = True
            elif t not in OWN_TABLES and t not in copied:
                conn.execute(f'CREATE TABLE "{t}" AS SELECT * FROM {a}."{t}"')
                copied[t] = k

    stem = output.with_suffix("")
    conflicts = [p for p in plan if p["notes"]]
    conflict_csv = Path(f"{stem}_merge_conflicts.csv")
    ids_csv = Path(f"{stem}_merge_ids.csv")
    if conflicts:
        with conflict_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["roi_index", "note"])
            for p in sorted(conflicts, key=lambda p: p["new_id"]):
                w.writerow([p["new_id"], "; ".join(p["notes"])])
    if renumbered:
        with ids_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["database", "old_roi_index", "new_roi_index"])
            for p in sorted(renumbered, key=lambda p: p["new_id"]):
                for k in p["holders"]:
                    w.writerow([str(inputs[k]), p["old_id"], p["new_id"]])

    return {"rows_in": [len(r) for r in rows], "rows_out": db.row_count(conn), "stats": stats,
            "conflicts": len(conflicts), "conflict_csv": conflict_csv if conflicts else None,
            "renumbered": len(renumbered), "ids_csv": ids_csv if renumbered else None,
            "copied": copied, "had_fixtures": had_fixtures,
            "verified": conn.execute("SELECT COALESCE(SUM(verified), 0) FROM predictions").fetchone()[0]}


def _print_report(r: dict, inputs: list[Path], base: str | None, output: Path, seconds: float) -> None:
    s = r["stats"]
    lines = [f"Merged {len(inputs)} databases into {output} in {seconds:.0f} s:"]
    for k, (p, nrows) in enumerate(zip(inputs, r["rows_in"])):
        lines.append(f"  #{k + 1} {p}  ({nrows:,} ROIs)")
    if base:
        lines.append(f"  base: {base}")
    lines.append(f"  -> {r['rows_out']:,} ROIs ({r['verified']:,} verified): {s['shared']:,} in more than one "
                 f"database, {s['only_one']:,} in one only")
    if s["label_from_other"] or s["box_from_other"]:
        lines.append(f"  edits taken from a later-listed database: {s['label_from_other']:,} labels, "
                     f"{s['box_from_other']:,} boxes")
    if s["deleted"]:
        lines.append(f"  {s['deleted']:,} ROIs deleted on one computer are left out")
    if r["renumbered"]:
        lines.append(f"  {r['renumbered']:,} ROIs renumbered (two databases used the same id): {r['ids_csv']}")
    if r["conflicts"]:
        lines.append(f"  {r['conflicts']:,} conflicts, settled for the earliest-listed database and listed in "
                     f"{r['conflict_csv']}")
        lines.append(f"    check them with: mbariml review {output} --list {r['conflict_csv']}")
        if not base:
            lines.append("    Without --base, a change on one copy can look just like the original on another "
                         "(always so with two copies). If you still have the database the copies were made "
                         "from, merge again with --base ORIGINAL to settle these exactly.")
    else:
        lines.append("  no conflicts")
    if r["white"]:
        lines.append(f"  {r['white']} white-balance picks merged into {output.with_name(output.stem + WHITE_SUFFIX)}")
    if r["had_fixtures"]:
        lines.append(f"  fixtures weren't carried over: run `mbariml fixtures {output}` before sorting By animal")
    if r["copied"]:
        names = sorted(r["copied"])
        lines.append(f"  copied unchanged (not merged): {', '.join(names[:6])}{' ...' if len(names) > 6 else ''} "
                     f"from #{min(r['copied'].values()) + 1}")
    print("\n".join(lines))
