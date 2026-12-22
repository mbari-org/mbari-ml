# mbari-ml pipeline

[![arXiv](https://img.shields.io/badge/arXiv-2609.25500-b31b1b.svg)](https://arxiv.org/abs/2609.25500)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/mbari-org/mbari-ml/blob/main/LICENSE)

Turn raw survey imagery **or video** into a curated, labeled DuckDB database,
then out again as training data. Described in
[arXiv:2609.25500](https://arxiv.org/abs/2609.25500) (see
[Citing this work](#citing-this-work)). Five stages:

| Stage | Commands | What it does |
|---|---|---|
| **Import** | `import yolo`, `import voc` | an existing labeled dataset into a database |
| **Generate** | `infer images`, `infer video` | pixels + detections into a database |
| **Enrich** | `embed`, `cluster`, `refine`, `fixtures` | embeddings, grouping, animals for fixed cameras |
| **Review** | `review`, `remap-labels`, `merge` | human review and relabeling; combining copies |
| **Export** | `export {voc,yolo,id,html,stats}`, `query` | annotations, galleries, numbers |

![The mbariml review GUI](https://raw.githubusercontent.com/mbari-org/mbari-ml/main/docs/review_gui.png)

*`mbariml review` — the curation GUI, laid out like MBARI's vars-gridview.
Left: the label and confidence filters and the display-only view controls
(color correction, sharpening, brightness/contrast, tile size) above the ROI
mosaic, tinted by label with a green check on verified ROIs, the selected
tile outlined in blue. Right: the full source frame with every detection
overlaid as a draggable box (the selected one in red), with the tools for
adding ROIs by hand or with SAM3 above it and the selected box's details
below. Along the bottom: favourite labels, then sort, verify, label and
delete.*

**Also in this repo:** [`cheat_sheet.txt`](https://github.com/mbari-org/mbari-ml/blob/main/cheat_sheet.txt) (one worked
example per command, plus verbatim `--help` for all of them) ·
[`docs/SCHEMA.md`](https://github.com/mbari-org/mbari-ml/blob/main/docs/SCHEMA.md) (what's in the database, column by
column) · [`CHANGELOG.md`](https://github.com/mbari-org/mbari-ml/blob/main/CHANGELOG.md) (what changed, and why).

## Setup

```bash
pip install mbariml
```

This installs the `mbariml` command (Python 3.10 or newer). To work on the
code instead, install from a checkout:

```bash
git clone https://github.com/mbari-org/mbari-ml.git
cd mbari-ml
pip install -e .
```

Because that's an **editable** install,
editing any `.py` file takes effect the next time you run `mbariml` — no
reinstall needed. Re-run `pip install -e .` only when `pyproject.toml`
changes (a new dependency, mainly). (`requirements.txt` is also kept, fixed,
for anyone who just wants `pip install -r requirements.txt` — see "What
changed" below for why it needed fixing.)

**Optional: SAM3 in the review GUI.** `mbariml review` can use Meta's SAM3
to draw a box from one click and to tighten loose boxes (see "Using the
review GUI well"). Nothing else needs it, and review works exactly the same
without it. If review can't find the model, its SAM3 buttons still work: they
ask where `sam3.pt` is (so does **File > Locate SAM3 Model...**), and review
remembers it. To set it up from scratch, once:

```bash
# Ultralytics' CLIP (not on PyPI; PyPI's `clip` is an unrelated tool)
pip install git+https://github.com/ultralytics/CLIP.git
hf auth login              # after requesting access at https://huggingface.co/facebook/sam3 (gated)
mbariml sam3 download      # sam3.pt (~3.4 GB) into the Hugging Face cache
mbariml review DB_PATH     # finds it there; no flag or env var needed
```

`mbariml sam3 check` says which model review will use, or what's missing.
Review takes the first of these that exists: `--sam3-model /path/to/sam3.pt`,
`$MBARIML_SAM3_MODEL`, `$SAM3_MODEL` (what the stand-alone tightening script
reads), the model review last loaded or was pointed at, then the Hugging Face
cache. So a `sam3.pt` you already have elsewhere works without downloading it
again. If the model fails to load (out of memory, a damaged file), review says
why and the next click tries again -- or locate another `sam3.pt` -- without
restarting.

It needs a GPU (CUDA or Apple MPS) to be pleasant: on an M3 Ultra it loads in
about 6 s on first use, then takes ~0.3–0.45 s per new image and ~15–50 ms per
click.

## Start anywhere

Every command reads/writes the **same database schema** and just operates on
whatever database you point it at — there's no hidden state, and no command
needs any specific earlier one to have run, only a database that already has
what it needs (`embed` needs ROI blobs, `cluster` needs embeddings). So the
Import and Generate commands are all standalone entry points:

```bash
mbariml import yolo  dataset/images dataset/labels dataset/names.txt /data/results/
mbariml infer images runs/train/best.pt /data/new_survey/  /data/results/
mbariml infer video  runs/train/best.pt /data/dive_video/  /data/results/
```

...and because they write the same schema as everything else, you can
continue straight into anything downstream:

```bash
mbariml review      /data/results/yolo_predictions.duckdb
mbariml embed       /data/results/yolo_predictions.duckdb
mbariml export html /data/results/yolo_predictions.duckdb /data/results/html
```

All commands:

| Command | Stage | What it does |
|---|---|---|
| `mbariml import yolo`  | Import | Import an existing YOLO dataset (images + labels + names file) (see below) |
| `mbariml import voc`   | Import | Import an existing Pascal VOC dataset (images + XML) (see below) |
| `mbariml infer images` | Generate | Detect on a directory of images; crop ROIs into a database (see below) |
| `mbariml infer video`  | Generate | Detect on video, by tracking or frame striding (see below) |
| `mbariml embed`        | Enrich | Compute a DINOv3 (default) or BioCLIP-2 embedding for every ROI |
| `mbariml cluster`      | Enrich | Cluster embeddings with EVoC, name clusters, export review grids (see below) |
| `mbariml refine`       | Enrich | Re-cluster one label's ROIs into finer sub-clusters |
| `mbariml fixtures`     | Enrich | Link boxes frame to frame into animals, for review's "By animal" sort (fixed cameras) |
| `mbariml review`       | Review | Interactive GUI for labeling/deleting/adding ROIs |
| `mbariml remap-labels` | Review | Bulk-rename `new_label` values from a CSV |
| `mbariml merge`        | Review | Merge databases from several computers into one (see below) |
| `mbariml export voc`   | Export | Pascal VOC XML |
| `mbariml export yolo`  | Export | YOLO label files + names.txt + train/val/test splits (see below) |
| `mbariml export id`    | Export | `*.id` sidecar next to each source image (see below) |
| `mbariml export html`  | Export | Paginated HTML gallery of images + crops |
| `mbariml export stats` | Export | Label counts, boxes-per-image stats, image × label matrix (see below) |
| `mbariml query`        | Export | Ad hoc SQL against a database |
| `mbariml run`          | — | Chain ingest → embed → cluster → export |
| `mbariml sam3 download` | — | Fetch the optional SAM3 model for review (see Setup) |
| `mbariml sam3 check`   | — | Show which SAM3 model review would use, or what's missing |

Run `mbariml <command> --help` for the full option list (`mbariml infer
--help` / `mbariml import --help` / `mbariml export --help` / `mbariml sam3
--help` for the groups).

### Import: an existing labeled dataset

```bash
mbariml import yolo dataset/images dataset/labels dataset/names.txt /data/results/
mbariml import voc  dataset/images dataset/Annotations             /data/results/
```

The reverse of `export yolo`/`export voc`: no model, just labels someone
already drew. Every box becomes an ordinary row in
`/data/results/yolo_predictions.duckdb`, ROI crop and sharpness included, so
from there it is exactly like detector output: `review` can edit, relabel,
delete and add boxes on those images, `embed`/`cluster` pick it up, and every
export writes it back out. Point it at an existing database's directory and
it appends, so a legacy training set and a new survey's detections can live
in one database.

- **Imported boxes are verified by default.** A training set is human-labeled
  ground truth, and exports select only verified rows -- imported unverified,
  it would export back out as nothing. Pass `--unverified` when the labels
  are some other model's predictions that still need review.
- **Pairing labels with images.** By relative path first
  (`labels/train/a.txt` ↔ `images/train/a.jpg`), then by bare filename when
  that is unique. VOC uses each XML's `<filename>` (with `<folder>` breaking
  a tie), never its `<path>`, which is only right on the machine that wrote
  it. A label file whose image can't be found, or matches more than one, is
  skipped and counted.
- **YOLO names file**: `names.txt` (one per line) or an Ultralytics dataset
  `.yaml`. Every label file is checked against it before anything is written,
  so the wrong names file fails at once rather than mislabeling every box.
  A 6th column (`save_conf` confidence) and segmentation polygons (imported
  as their bounding box) are accepted too.
- **Confidence** comes from the file where it has one (the YOLO 6th column,
  or the `<confidence>` that `export voc` writes), else 1.0, as for a box
  drawn in review.
- **Re-running is safe**: images already in the database are skipped
  (`--no-skip-existing` to add their boxes anyway).
- YOLO background images (an empty label file, or no label file at all) have
  no boxes, so there is nothing to store for them; they are counted, not
  imported.

Then `mbariml embed` as usual to make the imported ROIs searchable and
clusterable.

### Generate: images

`infer images` is the merge of what used to be two nearly-identical commands,
`detect` and `infer-images` (v0.11.0). They wrote the same schema and cropped
ROIs the same way; the entire real difference was batching, annotated-image
saving, and a 16× gap in default confidence — flags and defaults, not
architecture. Keeping two copies meant every fix had to be made twice. The
intent distinction survives as `--preset`:

- **`--preset curate`** (default) — conf 0.005, NMS iou 0.2, imgsz 1952, no
  annotated images. Mine everything, then cluster/review and discard the
  noise. Default deliberately: an over-permissive threshold is recoverable
  (filter later — the review GUI even has a confidence-range slider), while a
  too-strict one silently drops detections you can't get back without a full
  re-run.
- **`--preset predict`** — conf 0.025, NMS iou 0.2, imgsz 1952, saves
  annotated images. Believable predictions over new imagery.

Any individual option overrides its preset.

The values are measured, not guessed (0.32.0). On the DeepSea MOT benchmark's
4,800 frames treated as stills (MBARI_VARS_452k_YOLO26s, IoU 0.5 against the
benchmark's boxes, test-time augmentation on as `infer images` runs it):

| | conf | precision | recall |
|---|---|---|---|
| `curate` | 0.005 | 0.87 | 0.56 |
| `predict` | 0.025 | 0.94 | 0.47 |
| `predict` before 0.32.0 (imgsz 992) | 0.08 | 0.96 | 0.41 |

NMS iou 0.2 is best at every image size tried. The old `curate` value, 0.05,
merged neighbouring animals and cost 10 points of AP50 (0.60 against 0.70);
0.7, Ultralytics' default, leaves duplicate boxes (0.66). imgsz 1952 beats 992
most on small midwater animals (AP50 0.72 against 0.69), at about 1.3x the
time with augmentation. Test-time augmentation adds 0.02 AP50 and 4 points of
recall for about 2.2x the detection time. Other models (and other imagery)
will have their own best `--conf`; NMS iou 0.2 was also best for the 1M
Megalodon model.

**Very large stills need a larger `--imgsz`.** The presets' 1952 shrinks a
6720×4480 frame 3.4x, and small animals vanish. On MegaCoralCam stills (1M
Megalodon model, conf 0.025) 1952 gave 14 boxes per image and 3200 gave 22.5,
the additions being crabs, fish and small sponges, with the large animals
unchanged; decoding the 30 MP JPEG dominates, so it cost no extra time. Those
images have no ground truth, so check a few results when you go larger.

### Generate: video

```bash
mbariml infer video models/best.pt /data/dive_video/ /data/results/
```

**`--mode track` (default) keeps ONE ROI per tracked object.** This is what
you want for building curation/training data from video: a sponge in view for
300 frames is one animal, not 300 training examples — 300 near-identical
crops would swamp clustering and be tedious to review. Measured on five
one-minute benthic clips (0.32.0 `curate` defaults): **437,311 tracked
detections collapsed to 1,013 tracks → 1,013 ROIs.** (Detection and tracking
took 14 minutes on an M3 Ultra, about 2.8 minutes per minute of video.)

Tracking is necessarily **two passes**, because a track's representative
frame can't be chosen until the track has ended:

1. Track the whole video, recording per-track *metadata* only (frame, box,
   confidence, class). No pixels retained, so memory is O(open tracks).
2. One forward sweep that extracts just the chosen frames.

Pass 2 **sweeps rather than seeks** deliberately: `CAP_PROP_POS_FRAMES` is
unreliable on long-GOP encodings and lands on the nearest keyframe, which
would silently pair a detection's box with the wrong pixels. Decode is far
cheaper than inference, so the extra pass costs a fraction of pass 1.

**The tracker has confidence thresholds of its own, and they decide how many
tracks you get, not `--conf`.** A detection starts a track only if it clears
both `track_high_thresh` and `new_track_thresh`. Ultralytics' configs set
those at 0.25 (ByteTrack, BoT-SORT) to 0.7 (TrackTrack), far above the
`curate` preset's 0.005, so on faint benthic footage they throw away nearly
everything: fewer than 0.1% of detections on five one-minute clips reached
TrackTrack's 0.7, and a 10-second clip gave **0 tracks**.

So `--tracker auto`, the default, uses mbariml's own ByteTrack config for the
preset (`src/mbariml/trackers/`):

| preset | goal | detection conf (track mode) | tracker | `--min-track-length` |
|---|---|---|---|---|
| `curate` | every animal, each by a track of its own | 0.001 | `curate.yaml` | 28 |
| `predict` | the most accurate tracks (HOTA) | 0.0001 | `predict.yaml` | 60 |

Track mode detects at its own confidence, lower than the preset's image
value: a tracker uses faint detections to carry a track through frames where
the animal is hard to see, and the tracker config plus the minimum length
decide what becomes a track. `--conf` and `--min-track-length` still override.

Both configs were tuned on the DeepSea MOT benchmark (0.32.0;
MBARI_VARS_452k_YOLO26s at imgsz 1952, NMS iou 0.2). Against the 0.31.0
settings:

| | animals found by their own track (of 319) | tracks | core HOTA |
|---|---|---|---|
| `curate` | **222** | 298 | 60.9 |
| `curate` in 0.31.0 | 203 | 324 | 55.4 |
| `predict` | 198 | 235 | **61.7** |
| `predict` in 0.31.0 (imgsz 992) | 169 | 216 | 48.6 |

"Found by its own track" counts an animal only as the main identity of a
track, so chaining two animals into one track doesn't count twice; at most 2%
of `curate` tracks were allowed to mix animals (it mixes 1 of 298). Both
configs hold up at imgsz 992 and 1280 (HOTA 59.3-59.6). Thresholds are
detector-specific: they were tuned for the 452k YOLO26s.

`--tracker` also takes an Ultralytics shipped name (`tracktrack.yaml`,
`botsort.yaml`, `bytetrack.yaml`, `ocsort.yaml`, `deepocsort.yaml`,
`fasttrack.yaml`) or a path to your own YAML. If its start threshold is more
than twice `--conf`, `infer video` warns that faint objects may produce no
tracks at all (not for mbariml's own configs at their own conf, which keep
that gap on purpose).

`--track-roi` chooses which frame of a track becomes its ROI, and
`--track-third` which third of the track the `-third` policies pick from:

- **`best-conf-third`** (default) — most confident frame of the chosen third.
- `sharpest-third` — least blurry frame of the chosen third (Laplacian
  variance), when crop quality matters more than detector confidence.
- `best-conf` / `center` — whole-track alternatives.
- `--track-third first | middle | last` — **`middle`** by default.

```bash
mbariml infer video models/best.pt dive.mp4 /data/results/ --track-third last
```

The middle third is the default from annotators' experience: a track's first
and last frames are when the animal is entering or leaving view — clipped at
the frame edge, occluded, motion-blurred — and plain max-confidence happily
picks exactly those. Measured on 684 benthic tracks (the paper's track-selection analysis),
confidence peaked most often in the **last** third, but the last third also
had the most boxes touching the frame edge (23%, against 8% in the middle), and
taking the most confident frame anywhere picked an edge-touching box for 42%
of tracks against 9% for the default. Which third gives the better training
example wasn't measured, so it's your choice: `--track-third last` if your own
footage says so.

`best-conf-central` and `sharpest-central`, the names before `--track-third`,
still work and mean the `-third` policy with the third you give (middle by
default). Tracks too short for thirds to mean anything use the whole track.

**`--mode stride`** skips all of that: sample every Nth frame, treat each as
an independent image, one pass.

**Moving a project folder.** `image_path` is recorded absolute, but every
command that opens the imagery (`review`, the four exports) first checks it,
and if the file isn't there looks under the **database's folder** for the
path's trailing parts -- a frame recorded as
`/Users/me/Desktop/survey/frames/x.jpg` is found as `<db folder>/frames/x.jpg`
once `survey/` has moved to `~/Documents/Projects/`. So keep the frames
(`infer video` writes them to `OUTPUT_DIR/frames/`, beside the database) or
your imagery somewhere under the database's folder and the whole project can
move, be renamed or be copied to another machine. The longest matching tail
wins, so same-named frames in sibling dive folders stay apart; the lookup is
done once per folder (a few ms) and logged; the database is never rewritten.
Exports write the found location (manifests, `.id` `source_image`).

**Why the frames get written to disk.** Each frame that produced a detection
is extracted to a real JPEG under `OUTPUT_DIR/frames/`, and `image_path`
points at *that file*. Video rows are therefore indistinguishable from image
rows to everything downstream — review, embed, cluster, all four exports,
html, stats all work unchanged, with **no video-aware code anywhere else in
the pipeline** (verified end-to-end). The alternative — storing the video
path plus a frame number and resolving lazily — would have meant teaching
five separate consumers to decode video, and the exports would have had to
materialize frames anyway: a VOC XML pointing at "video.mp4, frame 1234"
isn't something any trainer understands. Frames with no detections are never
written.

The trail back to the footage is kept as provenance columns (`video_path`,
`frame_number`, `frame_time_s`, `track_id`, `track_length`) — what the review
GUI's **Open Video** button uses.

**One database or several?** Either. Generate commands allocate ids from the
database's own counter, so a second run *appends* rather than colliding —
several videos, or images and video together, can share one database and be
clustered/reviewed as one set. Verified: 5 image rows + 4 video rows in one
database (ids 0–4 and 5–8), with `stats` aggregating across both.

### Clustering with a single-class detector

`cluster` names each cluster after the dominant original label of its members.
That works when the detector has enough classes to tell clusters apart, and
fails badly when it doesn't. Run a single-class detector — MBARI's Megalodon,
say, which reports only `object` — and every cluster's dominant label is the
same string, so writing it back collapses the clustering you just computed into
one undifferentiated label. The grouping survives only in `evoc_clust`, and the
review GUI (which filters and sorts on `new_label`) can no longer tell the
groups apart.

`--naming` controls this, and defaults to `auto`:

- **`auto`** (default) — use the dominant label, but when one label wins several
  clusters, suffix each with an index. A single-class run yields `object_1`,
  `object_2`, … Measured on a real 147-ROI run: 6 clusters that previously all
  became `object` now come back as `object_1`–`object_6`.
- **`dominant`** — always use the bare label (the behaviour before v0.13.0).
- **`indexed`** — always add the index.

`auto` also helps multi-class runs. On the same ROIs with real labels, one
cluster each of `Actiniaria` and `Ceriantharia` keep their bare names while four
separate sponge clusters become `Hexactinellida_1`–`_4`, rather than being
flattened into a single `Hexactinellida`. Merge them later with `remap-labels`
if that's what you want.

### Re-clustering a database you've already reviewed

`--label-source` picks **which** label the naming vote reads:

- **`original`** (default) — the raw detector class, i.e. the `label` column.
- **`new`** — your curated `new_label`, falling back to the raw class for rows
  you haven't reviewed yet (the same "curated where curated, raw where not"
  convention `stats` and `export html` use).

This matters once a database has been through review, because that's exactly
when the raw class is the useless column. Clustering a reviewed single-class
database with the default names every cluster from `object` and hands back
`object_1`, `object_2`, … — throwing away the taxon names you typed. Measured
on a 300-ROI database curated into three taxa:

| | resulting `new_label` |
|---|---|
| `--label-source original` (default) | `object_1`, `object_2`, `object_3` |
| `--label-source new` | `Muusoctopus`, `Sponge_sp_A`, `Coral_bamboo` |

With a third of the rows left unreviewed, those rows' cluster falls back to the
raw `object` while the two reviewed clusters keep their curated names.

> **Clustering overwrites `new_label` for every embedded row — verified rows
> included — whichever source you pick.** It does not merge, and there is no
> undo. `verified` is *not* cleared either, so afterwards those rows still look
> human-reviewed while carrying a machine-generated label. Never run it against
> a curated database you care about — work on a copy.

#### Worked example: test clustering without touching your curated database

```bash
# 1. Close the review GUI first, then confirm nothing is mid-write.
#    A .wal sidecar means an open connection hasn't flushed — the copy
#    would be incomplete.
ls /data/results/yolo_predictions.duckdb*
du -h /data/results/yolo_predictions.duckdb      # ROI blobs make these big

# 2. Copy into its OWN directory. `cluster` writes roi_grids/ next to the
#    database, so a same-directory copy drops grids on the originals.
mkdir -p ~/Desktop/cluster_experiment
cp /data/results/yolo_predictions.duckdb ~/Desktop/cluster_experiment/

# 3. Record what your curated labels look like now, to compare against.
mbariml export stats ~/Desktop/cluster_experiment/yolo_predictions.duckdb

# 4. Cluster the copy, naming the clusters from your curated labels.
mbariml cluster ~/Desktop/cluster_experiment/yolo_predictions.duckdb \
    --label-source new --approx-n-clusters 24 --seed 42

# 5. Compare, then look at the actual groupings.
mbariml export stats  ~/Desktop/cluster_experiment/yolo_predictions.duckdb
mbariml review ~/Desktop/cluster_experiment/yolo_predictions.duckdb
```

Your real database at `/data/results/` is never opened by any of this.

**To try different settings, start each attempt from a fresh copy** — not by
re-running `cluster` on the same file:

```bash
rm -rf ~/Desktop/cluster_experiment
mkdir -p ~/Desktop/cluster_experiment
cp /data/results/yolo_predictions.duckdb ~/Desktop/cluster_experiment/
mbariml cluster ~/Desktop/cluster_experiment/yolo_predictions.duckdb \
    --label-source new --approx-n-clusters 40 --noise-level 0.1 --seed 42
```

That matters because `--label-source new` reads the very column clustering
writes back to: a second run on the same file votes on the first run's
generated names as if they were human decisions. It's for the first pass over
a reviewed database, not for repeated re-runs.

Always pass `--seed` while tuning, or EVoC returns a different result every run
and you can't tell whether changing `--approx-n-clusters` did anything. The copy
carries the embeddings, so `embed` never re-runs and each iteration takes
seconds — the expensive stage is already done.

If an experiment turns out better, there's no merge path back: re-review in the
copy and adopt it as your working database, or carry specific renames across
with `remap-labels`. Nothing will splice new clusters into your curated database
while preserving the human labels.

### Using the review GUI well

`mbariml review DB_PATH` labels/deletes ROIs one page at a time. The window
is laid out like vars-gridview's, so moving between the two tools is easy:

- **Toolbar** (and the File / Go menus): Open List..., Previous Page, a page
  number to jump to, Next Page.
- **Above the grid:** **Filter by label** and the **Confidence** range
  (**Clear filters** resets both), a line saying what the range hides, then
  the view row: Color-correct, Local contrast, Fix color fringes, Sharpen,
  Brightness, Contrast, **Reset view** and Tile size. Under the grid: the
  status line and the Verified/Unverified counter.
- **Right:** above the image view, + Add New ROI, + Add ROI with SAM3,
  Tighten Boxes, Pick White and Auto White; below it, the selected box's
  details -- both labels, verified, confidence, size in pixels and aspect,
  position, sharpness, track, animal (fixed camera), list note, which
  embeddings it has -- and its image's: file and folder (and where it was
  found, if it moved), size, how many detections it has and how many are
  verified, the video, frame and time it came from, and the detector model
  and run. Fields a database doesn't have are left out; right-click a value
  to copy it.
- **Bottom:** favourite labels (**★ SAVE FAVORITE** keeps the label in Class
  Label as a chip; clicking a chip labels the selection with it; right-click
  removes it), then QUIT, Zoom, Hide Verified / Hide Unverified, Sort by with
  SORT and Clear Similarity Sort, OPEN VIDEO, VERIFY / UNVERIFY, Class Label
  with LABEL, SELECT PAGE, CLEAR SELECTIONS and DELETE.
- The splitters between panels can be dragged. Window size, splitters, tile
  size, favourite labels and the theme (**View > Theme**: DarkStyle, as
  vars-gridview's, or the system's Default) are kept between sessions.
  **Help > Review Tips** summarises the mouse and keyboard controls.

- **Click** a thumbnail to select it, **Shift-click** to select a range,
  **Ctrl-click** (Cmd on macOS) to add to the selection.
- **Drag** a rectangle over tiles to select them; **Cmd-drag** (Ctrl elsewhere)
  adds each rectangle to the selection, so separate patches build one
  selection. A drag that **starts on an already-selected tile deselects**
  the tiles it touches instead. Dragging past the top or bottom edge scrolls
  the grid.
- Type a label into **Class Label** (free text, or pick from the dropdown
  of labels already in use) and press **Enter**, or click **LABEL**, to
  apply it to the current selection (a favourite chip does the same in one click). The label stays in the field (until the
  GUI restarts), so the next selection takes it with another Enter; typing
  replaces it.
- **Delete** removes the current selection (asks for confirmation first —
  it's permanent). So does **right-click → Delete selected...** on a tile
  that's part of the selection; on a tile that isn't, **right-click →
  Delete...** removes just that one (also confirmed first).
- **Escape** clears the selection.
- **Confidence range** (two-handle slider above the grid, applied when you
  stop moving it): shows only ROIs
  whose YOLO confidence is in the range, both ends included -- drag the
  ends to, say, 0.20 and 0.30 to review just that band. Click a handle (or
  Tab to the slider) and the arrow keys move it by 0.01, Page Up/Down by
  0.10. Rows with no confidence show only at the full 0.00-1.00 range. The
  page counts, the Verified/Unverified counter and "Find similar" all follow
  the range. View-only: nothing stored changes. The line under the slider
  counts what the range hides (*"Hidden by confidence: 105,147 of 575,664
  ROIs (18.3%) in 48 of 56 classes"*), and **Details...** breaks it down per
  class -- total, shown, hidden, % hidden, sortable by any column, with
  **Copy table** for a spreadsheet. Both follow the search, like the
  Verified counter, and ignore Hide verified/unverified.
- **Filter by label** (above the grid; type or pick a label, Enter) shows only ROIs whose *effective*
  label matches: the new label where one is set, otherwise the original
  label -- the same label the tile shows in bold. A row renamed from `trash`
  to `animal` is found by `animal`, not by `trash`. The dropdown lists exactly
  the labels a search can find; `--label` on the command line filters the same
  way, and "Find similar" ranks within the search by the same rule.
- **Right-click** a thumbnail → **Find similar** to rank **every ROI you're
  browsing** by embedding similarity to that one (most similar first): the
  whole database, or the open list if there is one, within the current search,
  "Hide verified"/"Hide unverified" and the confidence range if set. It compares
  BioCLIP-2 embeddings when the database has them (`mbariml embed --model
  bioclip2`; see Embeddings below), otherwise DINOv3's. This is a whole-dataset re-ranking, not a re-ordering of the page
  you're on: the closest matches are pulled onto page 1 from wherever in the
  database they were, and every following page continues down the same
  ranking. The status line says so explicitly — *"sorted by similarity to
  ROI #812 (all 8,412 matching ROIs)"*. If it instead reads *"3,001 of 8,412
  matching ROIs — 5,411 not embedded yet"*, the search was narrowed by
  missing embeddings, which is the one thing that can narrow it: run
  `mbariml embed` to include the rest. Requires `mbariml embed` to have run
  first. Changing the Sort dropdown exits similarity mode and returns to
  normal sorting. **"Find similar with same label"** narrows the ranking to
  the clicked tile's label, by the same rule everywhere: a tile's name is its
  new label if it has one, otherwise its original label. So a never-renamed
  `A` tile finds every other tile named `A` -- renamed to `A` or still `A`
  from the detector -- but not one since renamed to `B`.
- **Sort by "New Label"** uses that same rule: a tile with no new label sorts
  under its original label, in among the renamed tiles, rather than all of
  them collecting at the end.
- **Sort by "By animal (fixed camera)"** shows one tile per animal for a
  time-lapse camera, after `mbariml fixtures DB` has linked the boxes frame to
  frame by position (seconds; label ignored, so a sponge the detector called
  two names is one animal; a box that doesn't look like the rest, such as a
  crab sitting on a sponge, is left out, and a differently-labelled group that
  looks unlike the rest, such as a crab using a squat lobster's crevice, is
  split into its own animal). Animals whose boxes all carry one label come
  first, the most mixed last. Each tile says how many boxes it
  stands for and how many carry a different label. **V** verifies the boxes
  carrying the animal's label and leaves the rest (the tile gets its check
  badge and says how many are left; Hide verified then hides it); **typing a label** sets
  every box of the animal; **right-click > Open this animal** pages its boxes
  least typical first (Escape returns); **Delete** removes every box of the
  selected animals after a confirmation giving the count. On a 575,639-box Coral Observatory
  database, 1,315 animals covered 76% of the boxes. One camera per database.
- **Open List...** (or `mbariml review DB --list FILE.csv`) shows just the
  boxes a CSV names, in its order: a `roi_index` column, and optionally a
  `suggested` or `note` column shown on each tile ("Polychaeta -> Actiniaria").
  Filter by label works within the list, so one kind of fix at a time is filter, Ctrl+A,
  type the label. Sort by sorts within the list too ("List order" is the
  file's order); By animal leaves the list. Right-click **Find similar** (or
  **...with same label**) ranks just the listed boxes, every page of the list;
  **Find similar in whole database** reaches past it, and Clear Similarity
  Sort comes back to the list. Close List (or Escape) goes back to the sort you had before.
- **Search by ROI number:** type `354378`, `#354378` or several (`354378, 12345`)
  into Filter by label to open just those boxes as a list, whatever their label or
  verified state (a label search, Hide verified/unverified and the confidence
  range are turned off so they show). Close List (or Escape) goes back.
- **Sort by "Outliers in label"** goes label by label, the *least typical*
  ROIs of each first (furthest from the label's mean embedding). After a
  similarity search has shown you pages of look-alikes, this surfaces the
  odd ones out instead: in a 67,750-ROI *Munida* class the first tiles were
  blurred swimming shapes, the last crisp squat lobsters. Needs `mbariml
  embed`; respects the search, Hide verified/unverified and the confidence
  range; ranking 575k ROIs takes ~7 s.
- **SELECT PAGE (Ctrl+A)** selects every tile shown on the page, so a page of
  look-alikes is verified with Ctrl+A then **V**. In a text field Ctrl+A
  still selects the text. The **tile-size slider** goes down to 25% (40
  tiles a row on a laptop screen) to see a whole page at once.
- **Sort by "Confidence (high-low)"** puts the detector's surest calls first;
  **"Confidence (low-high)"** its weakest, for clearing out false positives.
  Both respect the confidence range, so 0.10-0.30 low-high walks the
  marginal band from the bottom up.
- The status line under the grid always shows the current page, how many
  ROIs are shown, and how many are selected, so a keypress never surprises you.
- **Brightness / Contrast sliders** (in the view row above the grid) adjust the
  ROI thumbnails across the whole grid — faint animals against sediment, or
  low-contrast crops from deep footage, are often far easier to identify
  stretched than at native exposure. Both change lightness only, never
  colour; contrast pivots on each tile's own mean lightness, so the two
  sliders act independently rather than fighting each other, and
  **Reset view** turns every view adjustment off (brightness, contrast,
  Sharpen, Fix color fringes, Color-correct). They apply to the image view too.
  View-only: the
  stored ROI is never modified, so this changes nothing you export.
- **Sharpen** (in the view row) runs an adaptive unsharp mask on the tiles'
  lightness at the size they're shown, its radius following how much each
  crop is enlarged. It sharpens edges and backs off where the detail is no
  stronger than the crop's noise, so sediment and dark water don't turn to
  grain, and it leaves colour alone so fringes aren't sharpened. It can't undo
  motion blur.
- **Fix color fringes** (in the view row) shifts each tile's red and blue
  channels back onto green where they've pulled apart into rainbow edges
  (measured on each crop, kept only if it reduces the fringe), then smooths the
  colour -- not the brightness -- along edges. On crops with separated channels
  it removes about a third of the fringe; on a fast-moving animal the rainbow
  smear narrows rather than disappears. Display only; Reset view turns it off.
- **SORT** (next to Sort by, in the bottom bar) stacks sort keys, as vars-gridview does: Add
  keys, drag them into order, Reverse any of them (or double-click). The first
  key sorts and each next one breaks the ties above it -- New Label, then
  Sharpness, shows each label's sharpest crops first. The stack is added to
  Sort by under its name and works inside an open list. Sharpness on its own
  sorts sharpest first.
- **Color-correct** removes the water's colour cast and restores
  contrast and the weak reds, on the tiles and the full image alike, for
  shallow sunlit footage and strobe-lit deep-sea footage alike. Per whole
  source image (so a crop keeps its colour relative to its surroundings) it
  rebuilds red from green (Ancuti et al. 2018) and white-balances at 0.85
  strength toward a slightly warm grey (open water stays blue rather than
  going pink; sand and sediment come out beige-brown rather than lavender).
  Then, on whatever is shown -- the tile, or the full image -- it stretches
  contrast on luminance only, capped at 3x so a flat midwater frame isn't
  turned into amplified noise, with highlights rolling off toward white
  rather than clipping, so a bright animal in a dark frame keeps its detail;
  then a mild saturation boost. See
  `mbariml/gui/colour.py` for the measurements behind each step.
  Measured per image as tiles load (~3 ms each) and kept in memory; no cache
  file is written.
  With it on:
  - **Local contrast** (beside the checkbox, off by default): CLAHE on the corrected view. It
    brings out faint, low-contrast objects, at the cost of grain (sensor
    noise and JPEG blocks grow ~50-60% at 1.0) and a harsher look. Colour
    doesn't depend on it.
  - **Pick White** (above the image view), then click something you know is white or neutral grey
    on the image panel -- sand, a sponge, a calibration target; never open
    water, which isn't neutral. Every frame from the same video (or, for
    stills, the same folder) is then balanced so that spot is neutral,
    instead of each frame being guessed separately. With one camera and one
    set of lights there is one right answer, and a person who knows what's in
    the frame finds it better than any automatic estimate. A spot that is
    clipped to white or too dark is refused. **Auto White** goes back to the
    automatic estimate for that video or folder. Picks are saved in
    `<database>_white.json`, keyed by the source as recorded in the
    database, so they survive the project folder moving.
  View-only: labels, boxes, embeddings and box-edit re-crops all use the
  original pixels.
- **Hide verified / Hide unverified** narrow the grid to what still needs
  review, or to what's already done. Checking one unchecks the other, since
  both together would hide everything.
- **OPEN VIDEO** (bottom bar): for ROIs that came from `infer video`,
  opens the *source footage* at the exact moment that detection was made,
  from the row's `video_path` + `frame_time_s`. Tries **IINA** (macOS), then
  **mpv**, then **VLC**, then **ffplay** — all four honor a start position —
  falling back to the default browser with a `#t=` media fragment.

  Each is looked up on `PATH` and then where its installer actually puts it,
  since those differ: IINA ships its CLI inside the app bundle, VLC's Windows
  installer doesn't touch `PATH`, and ffmpeg on Windows is usually an unzipped
  folder. **Install any one of the four.** On Linux and in most ML environments
  `ffplay` is already there as part of ffmpeg, though it's a debug tool with no
  controls, which is why it's tried last. The browser fallback is a genuine last
  resort: for a local file the OS generally hands the `file://` URL to whatever
  owns that extension, which ignores the fragment and opens at zero, and no
  browser plays ProRes. Greyed out for ROIs that came from
  still images, so the button state itself answers "did this come from
  video?".
- **Add New ROI** (green button above the image view): for a detection
  YOLO missed entirely. Click it, drag a box on the full-image panel, type a
  label in the prompt that pops up, and repeat -- it stays armed for
  drawing as many boxes as you need, on the currently shown image or any
  other you select next, until you click the button again or press
  **Escape**. Each finished box is inserted immediately (confidence fixed at
  `1.0`, `verified` set -- a human drew and named it, there's nothing left
  to review) and shows up in the detail view right away; the grid picks it
  up shortly after via the normal page refresh. Its embedding is computed
  right after, in the background (the status line says so), using the exact
  same DINOv3 model/preprocessing `mbariml embed` uses (and BioCLIP-2's too,
  when the database has that column) -- directly
  comparable to every other embedding in the database, so a new box is
  immediately usable by similarity search/clustering, not stuck with
  `embedding IS NULL` until someone remembers to run `mbariml embed`
  (if that background step ever fails, the ROI itself is still saved and
  `mbariml embed` remains a safe fallback -- it only ever fills in rows
  that are still NULL). An empty/cancelled label prompt discards that box --
  nothing is written. While armed, existing boxes step aside -- their
  handles hide and they can't be dragged -- so a new box can be drawn on
  top of or inside one (a fish in front of a rock, a part within a whole);
  they become editable again when you click Done or press Escape.
  Wheel-zoom and right-click "Delete" keep working throughout.
- **Add ROI with SAM3** (next to Add New ROI; needs SAM3, see Setup): click
  an object on the full-image panel -- inside an existing box is fine -- and
  SAM3 draws a box around it, shown dashed yellow, with a small popup at the
  click. SAM3 usually offers up to three nested boxes (a part, the object,
  the object plus surroundings): **Tab** / **Shift-Tab** steps through them,
  starting on SAM3's highest-scoring one. Type or pick the label (it starts
  on the last one you used) and press **Enter** to save it, exactly like a
  hand-drawn box -- confidence `1.0`, `verified` set, embedding computed in
  the background. **Escape**, or clicking outside the popup, discards it. It
  stays on for more objects until you click the button again or press
  Escape; dragging pans. The two add modes are exclusive.
- **Tighten Boxes (SAM3)**: SAM3 refits every box on the shown image,
  verified or not. Each prompt is the box plus a click at its centre, and
  the new box is measured from SAM3's mask, kept within the old box and
  ignoring stray specks of mask. SAM3's box is then the next prompt, until
  it stops shrinking (up to 4 prompts per box). You see the new boxes dashed
  yellow and confirm before anything is written. Only real tightening is
  offered: boxes SAM3 leaves about the same, or shrinks to a small part of
  (it found something else there), are left alone and counted in the
  prompt. Right-click a box and choose **Tighten with SAM3** to do just that
  box (it does show a box SAM3 disagrees on, with a warning). On 60
  imported Cyprus litter boxes, tightening left a median 0.45 of the
  original area. On SeaClear, SAM3's boxes were usually tighter than the
  hand-drawn ones but occasionally cut off a thin or faint end -- a cable's
  far end, a fish's tail -- which is why every change is previewed.
- **Any change to a box's geometry recomputes its embedding** -- dragging it,
  tightening it -- along with its crop and sharpness. The stored embedding
  described the old crop, so it is cleared at once and recomputed in the
  background; if that ever fails, `mbariml embed` fills it in.
- **Zooming and panning the full image**: the mouse wheel zooms around the
  pointer, one step per wheel notch; dragging empty image pans. Scrolling
  nobody meant as zoom is ignored -- a Magic Mouse or trackpad scrolls
  whenever a finger slides on it, clicks included, and keeps "coasting" after
  the finger lifts. So the panel ignores momentum scroll, scroll while a
  button is held or within 0.3 s of a click, and sideways swipes, and no
  single scroll event zooms more than one notch. Right-drag doesn't zoom
  either (pyqtgraph's default zoomed 2% per pixel moved, so a Magic Mouse
  right-click with a slight slide made the zoom jump).

Labeling and deleting no longer rebuild the entire page of thumbnails (the
original did, on every single click, which is why review used to feel slow) —
only the affected thumbnails' captions update immediately. Sorting and
paging still do a full rebuild, since the visible set of ROIs actually
changes then.

**Sort by Sharpness now actually means something.** It used to sort by a
column that was hardcoded to `0.0` for every row -- a no-op. `mbariml
infer images`/`infer video` compute a real blur score (Laplacian variance)
per ROI as they extract it, so every database built since v0.7.0 has real
values to sort by. (A `backfill-sharpness` utility used to exist for
databases built *before* that change, recomputing the score after the fact
from each row's already-stored ROI crop; it was removed in v0.9.0 once every
current write path covered it at the source. If you're still holding a
pre-v0.7.0 database that needs backfilling, ask for that utility back rather
than assuming a migration path still exists.)

Sorting by sharpness (ascending) then surfaces the blurriest ROIs first —
useful for quickly finding and deleting unusable crops.

### Merging databases from several computers

Reviewing one project on more than one computer -- a copy on the laptop, one
in the lab, one on the ship -- ends with `mbariml merge`:

```bash
mbariml merge laptop.duckdb lab.duckdb ship.duckdb merged.duckdb
mbariml merge --base original.duckdb laptop.duckdb lab.duckdb ship.duckdb merged.duckdb
```

The inputs are only read; `merged.duckdb` is a new file. It works just as well
for databases that never shared anything (two surveys stack into one), and for
a mix (copies of a project, one of which also ingested a new video).

- **Matching.** An ROI is the same ROI in two databases when its id *and*
  what no command rewrites agree: the image's filename, the model's label,
  class and confidence, and the video frame and track. Copies of one database
  match row for row. Boxes drawn, or videos ingested, on two computers often
  take the same new id (each takes one past the highest); they don't match,
  so both are kept and the later one gets a new id, listed in
  `merged_merge_ids.csv` (database, old `roi_index`, new `roi_index`) for any
  list CSV that used the old numbers. The image *path* isn't compared -- it
  differs between computers for the same file.
- **Which edit wins.** Each ROI's label (new label + verified) and its box
  (with the crop, sharpness and embeddings that belong to that box) are
  decided separately, so a relabel on one computer and a box drag on another
  both survive.
  - With **`--base`**, the database the copies were made from, a change is
    exactly what differs from it, and an ROI the base has and a copy lacks was
    deleted there. Keep that original if you can.
  - Without it, the original is inferred: a verified label beats an
    unverified one, the copy that differs from the others is the edit, and a
    copy that lacks an ROI below the ids it shares with the others deleted it.
    With **two** copies there's no majority, so wherever they differ (on rows
    already verified on both) it's a conflict -- this is where `--base` matters
    most. An Unverify is lost if another copy still has the ROI verified.
- **Conflicts.** Two different changes to one thing, or a deletion on one
  computer of an ROI another labelled, verified or moved, keep the version
  from the database listed **first** (list the one you trust most first) and
  are written to `merged_merge_conflicts.csv` with a note per ROI
  (*"label: #1 Munida ✓ / #2 Chorilia ✓ -> #1"*). Settle them in review:
  `mbariml review merged.duckdb --list merged_merge_conflicts.csv`.
- **Everything else.** White-balance picks (`<database>_white.json`) are merged,
  the first database's pick winning for a source picked on several; every
  input's `run_info` is kept. `fixtures` isn't carried over (re-run `mbariml
  fixtures merged.duckdb`, it takes seconds), and tables mbariml doesn't own
  are copied unchanged from the first database that has them. Databases whose
  embeddings have different lengths came from different models and are
  refused -- re-embed one with `--force` first.

### Embeddings (DINOv3 and BioCLIP-2)

`mbariml embed` uses DINOv3 (ViT-Large/16, `vit_large_patch16_dinov3.lvd1689m`
general-purpose weights) — swapped in from DINOv2 for accuracy. Embeddings
from different backbones are **not comparable**: if you ever change
`EMBEDDING_MODEL_NAME` in `src/mbariml/steps/step2_embed.py`, or a database
already has embeddings from a different model, re-embed the whole thing with
`--force` so nothing ends up mixing two different embedding spaces (which
would silently corrupt both clustering and the GUI's similarity sort):

```bash
mbariml embed /data/survey_results/yolo_predictions.duckdb --force
```

**Embedding is batched** (`--batch-size`, default 32) — ROIs are decoded and
run through the model together in one forward pass per batch, instead of one
at a time. One-at-a-time was the original approach and made a GPU/MPS sit
mostly idle waiting on serialized dispatches instead of doing throughput
work. Increase `--batch-size` for more throughput up to your device's
memory limit; decrease it if you hit an out-of-memory error.

**Decoding/preprocessing is parallelized** (`--decode-workers`, default
`min(16, cpu_count)`) — this CPU-bound work (JPEG decode, resize, normalize)
used to run in a single-threaded Python loop, pinning one core while dozens
sat idle on a many-core machine and leaving the GPU waiting on it.

**Database writes are batched** (`--flush-size`, default 2000) — this was
the *dominant* real bottleneck, much bigger than either point above. New
embeddings used to be written with one `UPDATE ... WHERE id = ?` per batch.
Measured directly on real hardware: model throughput was a rock-stable ~80
items/sec, but per-batch DB write time grew from ~1s to ~15s over just 45
batches and kept climbing — DuckDB is a columnar/OLAP engine and is
[documented](https://github.com/duckdb/duckdb/discussions/3492) to be
dramatically slower at many small row-by-row UPDATEs (each carries MVCC
row-versioning overhead) than at one bulk UPDATE. New embeddings are now
staged into a temp table and applied with a single `UPDATE ... FROM` every
`--flush-size` rows instead of once per batch. Verified end-to-end: a run
that degraded from 45 it/s to 6.5 it/s (and was still falling) over 3000
ROIs became a flat ~70-75 it/s for the same 3000 ROIs after this fix — no
degradation at all, ~6x faster overall on top of removing an actively
worsening trend that would have made a large run take dramatically longer
than a naive per-item estimate suggests.

**The CPU and GPU no longer take turns, and torch's CPU pool is pinned to
one thread.** Measured on an M3 Ultra (MPS) with a 575,796-ROI database:
ViT-L/16 at 256 px forwards ~97 ROIs/s, which is the ceiling. Sixteen
decode workers each running torch's default per-core thread pool spent
141 s of kernel time in a 60 s run and held the GPU to ~83 ROIs/s; pinned,
~95 ROIs/s (that whole database in about 1 h 40 min, where it had taken
2 h 15 min). A background thread now reads and decodes the next batches
while the GPU runs the current one, and reads ROI blobs a batch at a time:
peak memory went from 41 GB (every blob in the table held for the whole
run) to under 5 GB, and `--limit` no longer reads the whole table first.
Half precision doesn't help: fp16 overflows to NaN in DINOv3, and bf16 is
only ~19% faster and moves embeddings away from their fp32 values.

**BioCLIP-2** (`mbariml embed DB --model bioclip2`; `imageomics/bioclip-2`
via open_clip, 768-d) is stored in its own column, `bioclip_embedding`, next to
DINOv3's. Trained on the tree of life, it separates deep-sea taxa better: on
Coral Observatory crops, a 20-nearest-neighbour vote from other days scored
0.622 macro accuracy against DINOv3's 0.585. Review's **Find similar** and
**Outliers in label** use it whenever a database has it, and boxes drawn or
edited in review get both embeddings; clustering and `refine` still use
DINOv3. Each crop is resized to 224x224 whole rather than centre-cropped, so
the ends of long, thin animals aren't cut off. ~107 ROIs/s on an M3 Ultra.

It's safe to interrupt and resume any time: `mbariml embed` only processes
rows with `embedding IS NULL`, so re-running after a `Ctrl-C` (or a crash)
picks up right where the last completed flush left off.

If a long embedding run is still far slower than expected after all of the
above, with a confirmed MPS/CUDA device, rule out something else competing
for the GPU or unified memory (check Activity Monitor / `nvidia-smi` while
it runs) before assuming it's this code.

**On MLX**: [`mlx-image`](https://github.com/riccardomusmeci/mlx-image) does
have a DINOv3 implementation for Apple Silicon (weights converted from the
same timm/HuggingFace source, hosted at
[huggingface.co/mlx-vision](https://huggingface.co/mlx-vision)), so it's a
real option if you want to explore it further. It wasn't adopted here: no
published benchmark showed it meaningfully outperforming a well-optimized
PyTorch/MPS pipeline for this kind of batched-inference workload (MLX's
biggest advantages are for autoregressive/LLM-style workloads, not a single
forward pass per batch), and — as the numbers above show — the actual
bottleneck was never the model or the framework at all. Porting to MLX would
not have fixed a DuckDB write pattern.

### Clustering -- and why DuckDB VSS/ANN wouldn't help

`mbariml cluster` used to be able to take *hours* on a large database, with
no visible progress. Directly measured cause: **not** the clustering math.
`evoc.EVoC.fit_predict()` isn't brute-force KNN -- it has its own
JIT-compiled approximate nearest-neighbor search built in already (similar
in spirit to DuckDB's VSS/HNSW extension), and clusters 50,000 embeddings in
~2.6 seconds, scaling roughly linearly (300k+ points finishes in well under
a minute). Adding an ANN index wouldn't touch this cost at all -- there's no
repeated similarity-search query here for an index to accelerate, just one
batch clustering call that's already fast.

The actual cost was the same DuckDB small-UPDATE problem as `embed` (see
above), except worse: writing cluster results touches the *indexed*
`new_label` column. Measured directly: 100,000 rows via one `UPDATE` per
row took 38.6 seconds and was still trending worse; the same 100,000 rows
via a staged bulk `UPDATE ... FROM` (`mbariml.db.bulk_update`) took 6.0
seconds. `cluster` now uses this, logs progress at each phase (fetching,
building the embedding matrix, clustering, writing results) so a long run
is never silent, and step 4 (`refine`) got the identical fix for the same
reason.

**A second, even more fundamental finding while chasing this down**:
DuckDB's Python driver commits (and fsyncs to disk) after *every individual
statement* by default when writing to a file-backed database -- even
within a single `executemany()` call. Measured directly: an identical
2000-row `INSERT` took **11.46 seconds** without an explicit transaction
around it, and **0.82 seconds** wrapped in one (`BEGIN TRANSACTION` /
`COMMIT`) -- a ~14x difference from transaction-wrapping alone, independent
of row count or which column is touched. This affected every step that
writes many rows directly to the persistent `predictions` table:
`mbariml.db.fast_executemany` (a drop-in replacement for
`conn.executemany`) now wraps every such call in steps 1, 2, 3, 4, 5, and 8
in an explicit transaction. Steps 1 and 8 already committed incrementally
per image/batch for resumability -- that's unchanged; this fix is about
what happens *inside* each of those commits, not how often they happen.

### What counts as a curated label

Every downstream consumer — `export yolo`, `export voc`, `export id`,
`export html` and `stats` — selects and names localizations by one shared
rule, defined once in `mbariml.db` (`EFFECTIVE_LABEL_SQL` / `curated_where()`):

| In the database | Exported? | Name used |
|---|---|---|
| verified, name unchanged | yes | the original detector `label` |
| verified, name updated | yes | `new_label` |
| not verified | **no** | — |

The reason this needs stating: the review GUI's **Verify** button sets
`verified = 1` *without* writing `new_label` — only relabelling writes it.
So `new_label IS NOT NULL` means "boxes whose name I retyped", not "boxes I
confirmed", and the three dataset exports used to filter on exactly that.
On a 35,492-row survey database that exported 2,805 boxes and silently
dropped 32,687 confirmed ones; worse, 29,917 of the dropped boxes sat on
images that *were* in the export, so YOLO read them as unlabeled background
and trained against the reviewer's own identifications.

`export html` and `stats` are diagnostics as well as previews, so they
accept `--include-unverified` to fall back to summarizing raw detector
output on a database that has not been reviewed yet. `export id` and
`export yolo` accept it too, opt-in -- `yolo` for bootstrapping a dataset
from model predictions (still excluding `noise`); verified-only stays the
default everywhere. `export voc` is the only export without it.

`cluster` is the deliberate exception: it groups and relabels **unverified**
data too, since finding names for un-reviewed ROIs is the whole point of it.

### Output filenames

Every export that writes one file per source image — `export yolo`'s
`labels/`, `export voc`'s XML, `export id`'s sidecars, `export html`'s
images and crops, the image manifest, and the `stats` matrix rows — names
that file after **the source image's own filename**:

```
/Volumes/.../PROSILICA_R/1784394530578235.tif
  -> labels/1784394530578235.txt
  -> pascal_voc/1784394530578235.xml
  -> 1784394530578235.id
```

There is one exception, and it matters. Flattening a nested mission tree
into a single output directory is exactly when `dive01/img_0001.jpg` and
`dive02/img_0001.jpg` become the same output file, and the second silently
overwrites the first — losing a whole image's annotations with no error.
So naming is decided across the export as a whole: if two source images
share a filename, **only those** fall back to `<parent_dir>_<stem>`, and the
clash is logged:

```
WARNING  1 filename(s) appear on more than one source image in this export, so
those output files keep the <parent_dir>_<filename> prefix to avoid
overwriting each other: img_0001 (2 images)
```

One unlucky pair in a 10,000-image survey therefore doesn't prefix the other
9,998. The same map names every artifact of a given export, so `labels/`,
the split lists and the manifest can never disagree about what an image is
called. If two images somehow resolve to the same name even after
disambiguation, the export fails rather than overwriting.

### Exporting to YOLO format, and pulling the matching images

`mbariml export yolo DB_PATH OUTPUT_DIR` writes a complete, trainable
dataset skeleton from curated labels — every **verified** localization,
named `new_label` where you retyped it and the original detector `label`
where you confirmed it unchanged, excluding `noise`. See
[What counts as a curated label](#what-counts-as-a-curated-label):

| Output | What it is |
|---|---|
| `labels/<name>.txt` | one per image, each line `class_id x_center y_center width height` normalized against that image's actual pixel dimensions |
| `names.txt` | class index → label, in the order the label files use |
| `train.txt` / `val.txt` / `test.txt` | the image lists training configs point at — one `./images/<file>` path per line |
| `<dataset>.yaml` | the Ultralytics dataset config — split paths, `nc`, `names` (see below) |
| `image_manifest.csv` + `copy_images.py` | fetch the matching images (see below) |

```bash
mbariml export yolo /data/survey_results/yolo_predictions.duckdb /data/survey_results/yolo_out/
python3 /data/survey_results/yolo_out/copy_images.py --dest /data/survey_results/yolo_out/images
```

Those two commands leave a directory that trains as-is.

**Blending into an existing dataset.** Class indices are assigned
alphabetically by default, so a separate export's class 3 need not be the
existing dataset's class 3. Pass `--names-file` with that dataset's
`names.txt` or dataset `.yaml` to keep its exact order: every name keeps its
index, including ones this export doesn't use, and any label it doesn't list
is appended at the end (logged, with a hint when it differs from an existing
name only by case). The written `names.txt`/YAML is then the full, extended
list — use it for the blended dataset.

```bash
mbariml export yolo new.duckdb new_export/ --names-file existing_dataset/existing.yaml
```

**Exporting only confident boxes.** `--conf` (default `all`) sets a minimum
detection confidence, as a percentage (`50`, `70`, `85%`) or a fraction
(`0.7`). It filters whole **images**: an image is exported only if every box
it would export meets the threshold, because dropping just the low box would
leave that object in the image unlabeled, which YOLO learns as background.
A **verified** box counts as 100% whatever the detector scored it (a human
confirmed it; hand-drawn boxes are verified too), so the threshold only ever
applies to unverified boxes -- use it with `--include-unverified`, to take
the verified data plus only the confident part of the raw model output. On
its own it has no effect (and says so). The log reports how many images and
boxes were dropped.

```bash
mbariml export yolo predictions.duckdb dataset/ --include-unverified --conf 70
```

**The dataset YAML.** Named `<output_dir name>.yaml` by default
(`--yaml-name` to change it), in the format Ultralytics expects:

```yaml
# train and val data
train: train.txt
val: val.txt

# number of classes
nc: 51

# class names
names: ['Actiniaria',
'Actinopterygii',
...
'tube']
```

`nc` and `names` are written from the same in-memory list that assigned the
class indices in `labels/` and produced `names.txt`, rather than being
recomputed from the database — so the three cannot disagree about which
index is which taxon. That matters more than it sounds: a YAML whose name
order differs from the indices in the label files trains every class against
the wrong name and looks completely normal while doing it.

**The split paths are relative, and there is no `path:` key.** Ultralytics
resolves them against the YAML's own directory when `path` is absent, so
naming the YAML when you kick off training is all that's needed — the same
dataset directory works read from `/Volumes/M3_ML/...` on a Mac or
`/mnt/M3_ML/...` on the Linux trainer, with nothing to rewrite in between.
(Verified against Ultralytics 8.4.154, including after moving the folder.)

**An empty split is left out of the YAML entirely.** With `--split-ratios
'85 15 0'` there is no test set, so no `test:` key is written — rather than
one pointing at an empty `test.txt`, which would fail later, at evaluation
time, long after the export looked fine.

A typical export, 85/15 train/val with no test split:

```bash
mbariml export yolo /data/survey_results/yolo_predictions.duckdb \
  /Volumes/M3_ML/training_data/2026/MBARI_lassml_my_survey_20260916/ \
  --split-ratios '85 15 0' \
  --yaml-name MBARI_lassml_my_survey_20260916_yolo26s_LL.yaml
```

Pass `--no-yaml` to skip it. It needs `--splits` (which is the default),
since it points at the split files.

**The split paths are relative on purpose.** `./images/<file>` means the
dataset directory only ever refers to itself, so it can be zipped, copied to
a training box, or moved between volumes without a single path needing to be
rewritten — which absolute paths recorded on the machine that ran the export
could not survive. Every filename in a split file is the same name
`copy_images.py` copies to and `labels/` is keyed by — the source image's own
filename (see [Output filenames](#output-filenames)) — so `images/X.jpg` ↔
`labels/X.txt` pairs up by construction — exactly the
pairing YOLO resolves by swapping `/images/` for `/labels/` in these paths.

| Option | Default | Notes |
|---|---|---|
| `--split-ratios` | `"85 10 5"` | train/val/test percentages; must sum to 100, and a set that doesn't is rejected rather than rescaled (a typo'd `"80 10 5"` means a miscount, not a request to drop 5% of the data on the floor) |
| `--split-seed` | `42` | same database + ratios + seed always reproduces the same split |
| `--test-images-file` | — | a file of image filenames (one per line) to pin into test every time — a fixed benchmark set held out across every export. Matched leniently: exported name, original filename, full path, with or without extension |
| `--no-splits` | — | skip the split files entirely |

Seeded by default deliberately: re-exporting after relabelling a handful of
ROIs should not silently reshuffle which images were held out, or every model
trained before and after the re-export becomes incomparable.

Splitting happens per **image**, never per box. Two crops of the same frame
landing on opposite sides of the train/val boundary leak the identical
background, lighting, and often the same individual animal across the split
— which quietly inflates validation scores on benthic transect imagery,
where consecutive frames already overlap heavily.

Images recorded in the database but no longer on disk are left out of the
splits (and the manifest) rather than listed: a split line pointing at an
image that was never copied surfaces much later as a training-time error.

It deliberately doesn't copy the source images into an `images/` folder
itself (they already exist on the survey volume this ran against, and
copying every JPEG would duplicate the lot). Instead,
`export yolo` and `export voc` both also write `image_manifest.csv` (every
distinct source image referenced, mapped to its destination
filename) and a standalone `copy_images.py` next to it. Run that script
later — from this machine or any other that can see the recorded source
paths — to actually pull the matching images down. The voc script
defaults to Desktop; the yolo script requires `--dest` (alias
`--output-dir`), since its images belong in the `images/` directory next to
the label files:

```bash
python3 /data/survey_results/voc_out/copy_images.py
python3 /data/survey_results/yolo_out/copy_images.py --dest /data/survey_results/yolo_out/images
```

`copy_images.py` is stdlib-only (`argparse`/`csv`/`shutil`/`pathlib`) and
doesn't import `mbariml` — it's meant to be portable, not tied to this repo
being installed wherever it eventually runs.

### Exporting `*.id` identification files

`mbariml export id DB_PATH` writes a `<image_stem>.id` sidecar file next to
every source image that has at least one curated identification (every
**verified** localization, named `new_label` where you retyped it and the
original `label` where you confirmed it unchanged, excluding `noise`) —
wherever that image actually lives on disk, so it
naturally follows a nested mission directory structure:

```bash
mbariml export id /data/survey_results/yolo_predictions.duckdb
```

`--output-dir` collects them into one directory instead, for a read-only
survey volume or a handoff that doesn't include the imagery:

```bash
mbariml export id /data/survey_results/yolo_predictions.duckdb --output-dir ~/Desktop/ids
```

Files there are named after the source image (`<stem>.id`), with the
parent-directory prefix added only where two images would otherwise collide —
see [Output filenames](#output-filenames). Each file's header records the
full source path regardless.

Each file has a commented header — generator + version, who ran the export,
the model that produced the detections (recorded automatically by the `infer`
command, or override with `--model`), the **full path** of the source image,
its pixel dimensions, the identification count, and a legend for the columns
— followed by one **CSV row** per identification:

```
# mbariml identification file
# generator: mbariml v0.20.0
# generated_by: lonny
# generated_at: 2026-09-17T21:55:59Z
# model: /path/to/best.pt
# source_image: /Volumes/SeafloorMapping/2026/20260718d1/images/.../1619554491865857.png
# image_width: 1936
# image_height: 1456
# count: 2
#
#   ... field legend ...
#
# index,label,confidence,center_x,center_y,lon,lat,depth,tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y
0,Crinoidea,0.9463,1499,482,0.0,0.0,0.0,1470,454,1528,454,1528,510,1470,510
1,marine organism,0.6110,67,230,0.0,0.0,0.0,40,200,95,200,95,260,40,260
```

**Every value is comma-separated** — the rows are plain CSV and the last
comment line names the columns, so `csv.reader` (or pandas, or a spreadsheet)
reads them directly. Rows are written with `csv.writer`, which quotes only
when it must: none of this survey's 51 labels contains a comma, but one that
did would come out as `"Nudibranchia, sp. A"` rather than silently adding a
column and shifting every coordinate after it.

**`lon,lat,depth` appear once, next to the center**, because they describe
where the *observation* is and an observation has one position — a separate
navigation-merge process fills them in per center point. They used to be
repeated per vertex, so every row shipped five identical `0.0,0.0,0.0`
triples for a single unknown.

Those three are the only columns that process should change (0-based 5, 6,
7); everything else is written back unchanged, with a CSV-aware writer so a
label that needed quoting stays quoted. Filling them in is then just:

```python
for row in csv.reader(data_rows):
    row[5], row[6], row[7] = lon, lat, depth   # fix for (center_x, center_y)
    writer.writerow(row)
```

**`center_x`/`center_y` are the observation's position** — one point to put
on a map or match to a navigation fix — and the corners give the extent. The
center is the exact integer midpoint of the `tl`/`br` corners beside it, not
a separately-rounded midpoint of the underlying floats: those differ by a
pixel on 222 of this survey's 35,492 rows, and a file whose stated center
disagrees with its own corners is the confusion the field exists to remove.

**Corner coordinates are box *edges*, not pixel indices.** A box flush
against the right side of a 1936-wide frame has `tr_x` 1936 — one past the
last column (1935). That is correct, not an off-by-one: it is what makes
`width = tr_x - tl_x` exact, the same arithmetic `export yolo` uses. On this
survey 422 boxes touch the right edge and 13 the bottom, so clamping them
would quietly shrink 435 boxes by a pixel. `center_x`/`center_y` are true
pixel indices and always stay within `0..W-1` / `0..H-1`.

**`image_width`/`image_height` record the frame size**, so a consumer can
bound-check a coordinate without opening the imagery. They come from the
image header only (PIL's lazy open), not a decode — 6.3 ms per image rather
than 43.9 ms, about 6s instead of 44s across a 995-image export. An image
that has moved writes `unknown`; the identifications are unaffected, since
all box geometry comes from the database.

`source_image` is the full recorded path for the same reason it matters
under `--output-dir`: the basename alone doesn't say which dive an
identification came from, and a survey holds many directories with
same-named images.

### Label counts and per-image detection stats

`mbariml export stats DB_PATH` prints two tables to the console: label counts (with
percent of total) and boxes-per-image summary stats (avg/min/median/max,
across every image with at least one detection). Both count the same
population the exports write — **verified** localizations, named
`COALESCE(new_label, label)` — so these numbers are a reliable preview of
what a training set will contain. Pass `--include-unverified` to count raw
un-reviewed detections too, which is what makes this useful on a database
fresh out of `infer`, before any review. `noise` is included
by default (useful while curating, to see how much of the database is still
noise/unlabeled); pass `--exclude-noise` once you want real-identification
counts only:

```bash
mbariml export stats /data/survey_results/yolo_predictions.duckdb
mbariml export stats /data/survey_results/yolo_predictions.duckdb --exclude-noise --top 20
```

Pass `--output-dir` to also write `label_by_image_matrix.csv` — an image ×
label count matrix (rows are images, columns are labels, values are box
counts) for granular, per-concept-per-image analysis, e.g. loading straight
into pandas/R for ecological statistics (per-image richness, per-label
frequency-of-occurrence across images, etc.):

```bash
mbariml export stats /data/survey_results/yolo_predictions.duckdb --output-dir /data/survey_results/stats/
```

## Running the whole chain

```bash
mbariml run best.pt /data/survey_images/ /data/results/
```

This chains ingest → embed → cluster → export (voc + html) against
`/data/results/yolo_predictions.duckdb`. Video works too — the chain is
identical after ingest:

```bash
mbariml run best.pt /data/dive_video/ /data/results/ --media video
```

Use `--from`/`--to` with **named steps** (`ingest`, `embed`, `cluster`,
`export`) to run only part of it — e.g. to resume after reviewing in the GUI
and just re-export:

```bash
mbariml run best.pt /data/survey_images/ /data/results/ --from export
```

The export step runs both `export voc` and `export html`; if you only want
one, run it directly rather than through `run`. `review`, `query`,
`remap-labels`, `merge`, `export stats`, `export yolo`, and `export id` aren't in the chain —
they're interactive, or they don't belong in the middle of a batch run.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `infer` finds **no detections at all** | Check the model path resolves, then the threshold: `--preset curate` uses conf 0.005, `--preset predict` uses 0.025 (track mode: 0.001 and 0.0001). A model trained on different imagery may genuinely find nothing. |
| `infer video --mode track` finds **few or no tracks** | Track creation is gated by the *tracker's* thresholds, not `--conf`. Use `--tracker auto` (the default), whose thresholds match the preset. With your own `--tracker`, lower its `track_high_thresh` / `new_track_thresh`; a warning at startup says when they are far above `--conf`. Lowering `--conf` alone will not help. |
| An export reports **"N image(s) could not be found on disk"** | The database references images that aren't at their recorded path and aren't under the database's folder either -- a volume that isn't mounted, or imagery moved somewhere else. Paths are recorded when rows are added (absolute since v0.11.0). A project folder moved **as a whole** is found automatically (see *Moving a project folder*); otherwise re-run `infer` or `import`. |
| `cluster` says **"too few to cluster"** | EVoC needs more rows than `--n-neighbors` (default 40). Lower `--n-neighbors`, or drop `--limit`. |
| Right-click similarity sort says **"no embedding"** | Run `mbariml embed` on the database first. |
| Similarity sort **looks like it only sorted the current page** | It never does — it ranks the whole matching set. Check the status line: it reports the pool as *"all N matching ROIs"*, or *"M of N — … not embedded yet"* when a partial/interrupted `embed` is the limit. A `--label` filter, "Hide verified" or a confidence range also narrow the pool by design. |
| Clustering or similarity results look **nonsensical** | Check you haven't mixed embeddings from two models in one database. If you changed `EMBEDDING_MODEL_NAME`, re-embed everything with `mbariml embed --force`. |
| `embed` is **slow, and getting slower** | Confirm the device (it logs MPS/CUDA/CPU at startup), then check nothing else is competing for the GPU. The historical cause was a DuckDB write pattern, long since fixed — see [CHANGELOG.md](https://github.com/mbari-org/mbari-ml/blob/main/CHANGELOG.md). |
| **"Open Video" does nothing useful** | Install IINA (macOS), mpv, VLC, or ffmpeg/ffplay — all honor a start position. Without one it falls back to your browser, which for a local file usually just hands off to the default app and opens at zero. |
| **"Open Video" reports success but no window appears** | Fixed in v0.21.1. `iina-cli` could misdetect standard input and pass `--stdin` to IINA, which then waited for media on stdin and never played the file. If you are on an older version, upgrade or launch the player by hand. |
| Opening an **older database** errors on a missing column | Only `review` and the two `infer` commands open through `init_curation_db`, which runs the `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` migrations; the rest open the file as-is. Open it once with `mbariml review` to migrate it in place, then re-run whatever failed. |

## Citing this work

The design, the workflow, and what has and has not been measured are written up
in:

> Lundsten, L., Barnard, K., & Caress, D. (2026). *mbariml: a curation pipeline
> for turning deep-sea imagery and video into object-detection training data.*
> arXiv:2609.25500. https://doi.org/10.48550/arXiv.2609.25500

[Abstract](https://arxiv.org/abs/2609.25500) ·
[PDF](https://arxiv.org/pdf/2609.25500)

```bibtex
@article{lundsten2026mbariml,
  title   = {mbariml: a curation pipeline for turning deep-sea imagery and
             video into object-detection training data},
  author  = {Lundsten, Lonny and Barnard, Kevin and Caress, Dave},
  journal = {arXiv preprint arXiv:2609.25500},
  year    = {2026},
  doi     = {10.48550/arXiv.2609.25500},
  url     = {https://arxiv.org/abs/2609.25500}
}
```

GitHub's "Cite this repository" button reads
[`CITATION.cff`](https://github.com/mbari-org/mbari-ml/blob/main/CITATION.cff), which names the paper as the preferred citation
and the software as the fallback.

## Licence

MIT — see [`LICENSE`](https://github.com/mbari-org/mbari-ml/blob/main/LICENSE). Copyright (c) 2026 Monterey Bay Aquarium
Research Institute (MBARI).

Parts of the review GUI are adapted from MBARI's
[vars-gridview](https://github.com/mbari-org/vars-gridview), also MIT. See
[`THIRD_PARTY_NOTICES.md`](https://github.com/mbari-org/mbari-ml/blob/main/THIRD_PARTY_NOTICES.md) for that attribution and for
the licences of the dependencies, which are not all permissive — in particular
Ultralytics YOLO is AGPL-3.0.

## What changed

Version-by-version history — including the measured performance findings
(DuckDB's per-statement fsync, the embedding throughput collapse, the
clustering write pattern) and the correctness bugs behind the current design
— now lives in [CHANGELOG.md](https://github.com/mbari-org/mbari-ml/blob/main/CHANGELOG.md).
