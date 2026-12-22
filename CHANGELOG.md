# Changelog

What changed, newest first. The deep-dive explanations of *how* things work
(embeddings, clustering, the export formats, the review GUI) live in
[README.md](README.md); this file records what changed and why.

Most entries below carry measurements rather than adjectives — several of
these were performance or correctness bugs that were only found by timing
each stage separately, and the numbers are kept so a future regression is
recognizable.

---

## 0.33.0 — merge databases, review by animal for fixed cameras, BioCLIP-2, new review layout, `pip install mbariml`

Measured on a 575,796-ROI Coral Observatory database (M3 Ultra).

**`pip install mbariml`.** mbariml is packaged for PyPI, so using it no longer needs a checkout;
publishing a GitHub release uploads that version. PyPI refuses packages that depend on a URL, so the
`sam3` extra is gone: SAM3's CLIP is now `pip install git+https://github.com/ultralytics/CLIP.git`. The
package now carries `THIRD_PARTY_NOTICES.md`, with vars-gridview's licence, alongside `LICENSE`.

**New `mbariml merge`: combine databases from several computers.** `mbariml merge laptop.duckdb
lab.duckdb ship.duckdb merged.duckdb` writes one new database from copies of a project reviewed on
different computers, from unrelated surveys, or both; the inputs are only read. An ROI is matched across
databases by its id plus what no command rewrites (image filename, the model's label, class and confidence,
frame and track), so copies line up row for row, while two computers' new boxes or new ingests that took
the same id stay separate ROIs and the later one is renumbered (`merged_merge_ids.csv`). Each ROI's label
and its box (with the crop and embeddings that belong to it) are decided separately, so a relabel on one
computer and a box drag on another both survive. With `--base ORIGINAL` -- the database the copies were made
from -- every edit and deletion is known exactly; without it they're inferred (a verified label beats an
unverified one, the copy that differs from the rest is the edit, and a copy that lacks an ROI below the ids
it shares with the others deleted it). Two different edits of one thing, and a deletion on one computer of
an ROI another labelled or moved, keep the first-listed database's version and are listed in
`merged_merge_conflicts.csv` for `mbariml review merged.duckdb --list`. White-balance picks and `run_info`
are merged; `fixtures` must be re-run; other tables are copied from the first database that has them.
Databases whose embeddings have different lengths (different models) are refused. Tested on three edited
copies of a 35,492-ROI survey database, with and without `--base` (every relabel, drag, deletion and new box
landed as expected, 2 s), on a survey plus an unrelated video database (35,927 ROIs, 367 renumbered, no
conflicts), and on two copies of a 3.9 GB database with 14 extra tables (9 s).

**Color-correct no longer blows out bright animals.** Tiles were toned (contrast stretch and gamma)
with their whole frame's numbers, which are set by the frame's mostly dark water, and a small bright
animal is often in the frame's top 0.5% -- so it came out far too bright and clipped to white. The colour
balance still comes from the whole frame; brightness and contrast are now measured on the tile itself, and
highlights roll off toward white above 75% instead of clipping (the full image too). Over ~200 tiles from
nine MBARI deep-sea sequences, pixels clipped to white in a tile fell from 1-15% to ~0.03%, at the same
mean lightness as a tile toned on its own. The same change is in vars-gridview, where tiles also jumped
brighter the moment their frame was opened in the image view.

**Verify from the right-click menu.** A tile's right-click menu now starts with Verify and Unverify,
as in vars-gridview. On a selected tile they read "Verify selected" / "Unverify selected" and act on the
whole selection (like Delete); on an unselected tile they select it and act on it alone. V and the toolbar
buttons work as before.

**Clearing a label search in a list brings the list back.** With a review list open (`--list`),
filtering by label and then clearing (Clear, or Clear Filters) kept the filtered list -- or showed an
empty grid when the page was past its end. Clearing now drops the cached list order, as a new search does.

**Review by animal (fixed cameras).** A time-lapse camera photographs the same
sponge in every frame: one database held 575,639 boxes from 7,479 hourly frames
but only ~1,300 animals that stay put. New `mbariml fixtures DB` links boxes
frame to frame by position (IoU >= 0.5 with a moving reference box, label
ignored, so one sponge the detector called three names stays one animal) and
keeps fixtures seen in >= 20 frames: 1,315 fixtures held 435,686 boxes (76%),
in 15 s. Boxes that don't look like their fixture (cosine < 0.5 to its mean
embedding) are left out -- a crab sitting on a sponge scored 0.13-0.55 against
the sponge's own 0.74-0.97 -- after which 35 of ~52,000 human-labelled
fixture boxes were a mobile species inside a sessile animal. A group of boxes
labelled differently from the rest of its fixture is split off when its mean
embedding is below 0.9 cosine to the rest's -- below that, play-set groups were
a different kind of animal 92-100% of the time (a Chorilia in a Munida's
crevice), above it mostly one animal under two names: mixed fixtures went 735
-> 195, boxes whose human label disagreed with their fixture 0.59% -> 0.23%,
148 split-off groups became animals of their own. Pieces of one animal that
linking left apart (same spot, never in the same frame, mean embeddings >= 0.9
-- one anemone had become three fixtures) are then joined, and short pieces
attach to the animal in their spot: 1,417 -> 1,033 animals, 6,490 more boxes
covered, human-label disagreement 0.23% -> 0.28%. Review's new sort
**"By animal (fixed camera)"** shows one tile per animal ("7,330 boxes, 8
differ"), animals whose boxes all carry one label first, the most mixed last:

- **V** verifies the animal's boxes that carry its label (39 *Actiniaria*
  animals, 34,422 boxes, at once); boxes labelled otherwise stay unverified --
  one spot can hold different animals over time. The tile then gets its check
  badge and says how many are left ("4,551 boxes, 112 left"), and the status
  line says what was done.
- **A typed or picked label** sets every box of the animal and verifies them:
  how one coral verified as both *Isididae* and *Paragorgia* (8,244 boxes)
  gets one name.
- **Right-click > Open this animal** pages its boxes least typical first;
  Escape or Back to Animals returns. Shift+V unverifies (labels stay).
- **Delete** (key or right-click > Delete this animal) removes every box of
  the selected animals after a confirmation naming them and the box count.
- Verifying or relabelling repaints those tiles in place; the grid re-sorts
  only on the next page, sort or filter change, so nothing moves under you.

**Open a list of boxes.** **Open List...** (or `review --list FILE.csv`)
shows the boxes a CSV names, in file order -- a `roi_index` (or `id`) column,
plus an optional `suggested` or `note` column each tile shows as
"current -> suggested". Search, Hide verified and the confidence range narrow
it, and Sort by sorts within it ("List order" is the file's order; By animal
leaves the list, since an animal's actions reach boxes outside it). Right-click
**Find similar in list** ranks just the listed boxes by similarity. Close List
or Escape returns to the sort from before. For lists other tools write, such
as a sweep for mislabelled verified boxes.

**Search by ROI number.** Typing `354378`, `#354378` or several (`354378,
12345`) into Search opens just those boxes, as a list, whatever their label --
to find and fix a box an outlier report names. A label search, Hide
verified/unverified or a confidence range would hide it, so they're turned off
and the status line says so; numbers no longer in the database are named.

**SAM3 in review is found, and stays usable.** It had silently stopped
working: review found its model only through `--sam3-model`,
`$MBARIML_SAM3_MODEL` or the Hugging Face cache, and with none of those (e.g.
after the cache was cleared) greyed the SAM3 buttons out, the reason only in a
tooltip -- while a working `sam3.pt` sat elsewhere on disk. Now:
- the buttons stay clickable and ask where `sam3.pt` is (also File > Locate
  SAM3 Model...); the model review loads is remembered for next time;
- `$SAM3_MODEL`, which the stand-alone tightening script reads, is checked
  too, and the first location that exists wins, so a stale variable doesn't
  hide a good model elsewhere (`mbariml sam3 check` reports the same order);
- a model that fails to load no longer switches SAM3 off for the session: the
  next click tries again, or another `sam3.pt` can be located;
- FP16 is asked for as `quantize=16` where Ultralytics has it (`half`, used
  before, is deprecated and due to be removed, which would break loading).
Checked end to end in the review window on a Greek frame: model located and
loaded with Tighten Boxes in 6 s, a click found the object (score 0.95) and
opened the box picker, and a broken model file reported its error and left
SAM3 ready to retry.

**Details panels and "Filter by label".** The panels under the image show what
matters about the selected box and its image -- both labels, verified,
confidence, size and aspect, position, sharpness, track, animal, list note and
which embeddings it has; the image's file and folder (and where it was found if
it moved), size, detections on it and how many are verified, video, frame and
time, and the detector model and run -- leaving out what a database doesn't
have. The filter above the grid reads "Filter by label".

**`review` refuses a database that isn't there.** Given a path with no
database at it, `review` created an empty one -- and any missing folders --
and opened an empty window, so a moved or mistyped database looked like one
with nothing in it. It now stops with "No such database: ...", naming any
database next to it ("Did you mean yolo_predictions.duckdb?"), as the other
commands do.

**Review window laid out like vars-gridview's.** The controls that were
stacked under the image moved to where vars-gridview has them, with its labels
and look, so moving between the two tools is easy; every feature is kept.
Toolbar and menus: Open List, page navigation. Above the grid: the Label filter
(the old Search, ROI numbers included) and the confidence range -- applied
when the slider stops moving, no Show button -- with Clear filters for both,
and the view row (Color-correct, Local contrast, Fix color fringes, Sharpen,
Brightness, Contrast, Reset view, Tile size). Above the image view: Add New
ROI, Add ROI with SAM3, Tighten Boxes, Pick White, Auto White. Below it, new:
the selected box's stored fields and its image. Bottom: favourite labels (new,
as vars-gridview's quick-label chips), then QUIT, Zoom, Hide Verified/Unverified,
Sort by + SORT, OPEN VIDEO, VERIFY/UNVERIFY, Class Label + LABEL, SELECT PAGE,
CLEAR SELECTIONS, DELETE, with vars-gridview's colours on label, verify,
unverify and delete. The theme is QDarkStyle (vars-gridview's DarkStyle; View
> Theme also offers the system's Default), replacing the hand-written dark
stylesheet; help text that took up the panel is in tooltips and Help > Review
Tips. Window size, splitters, tile size, favourites and theme are kept between
sessions. Reset view now also turns Color-correct off, as vars-gridview's does.

**Review display shares vars-gridview's code, and slider changes stay off the
GUI thread.** Colour correction, Fix colour fringes, Sharpen and
brightness/contrast now come from `mbariml/gui/display_adjust.py`, a verbatim
copy of vars-gridview's `lib/vision/display_adjust.py`, so both review tools
correct identically (same maths as before: identical pixels on 12 Greek frames,
crops and whole, with and without Local contrast and a picked white). What
changed is how it runs:
- Tiles re-render when they're painted, so a slider change only processes the
  tiles on screen -- 56 of a 436-tile page -- and the rest as they're scrolled
  to. With an adjustment on, the re-render runs on worker threads (their own
  pool, not queued behind thumbnail decodes) and a tile keeps its old picture
  until the new one is ready: a brightness/contrast or Sharpen change costs
  under 1 ms on the GUI thread, where it re-rendered every tile on the page.
- Tile pictures are rendered at 240 px for the 120 px tile, so tiles are sharp
  on a Retina screen and at 200% tile size instead of a stretched 120 px
  pixmap.
- Colour correction caches its lookup tables per measurement (tiles from one
  frame share one set) and is safe to run on several tile workers at once, so
  corrections are no longer serialised behind a lock.
- The image view reads and corrects the full frame on a worker -- a large
  frame took hundreds of ms on the GUI thread per click -- and shows the image
  and its boxes together when it's ready. Brightness/contrast now apply to it
  too, as in vars-gridview (Sharpen and Fix colour fringes stay tile-only).
Pick White, measuring from the source image on disk and finding moved images
are mbariml's own and unchanged.

**Brightness and contrast change lightness only.** They scaled B, G and R
separately about mid-grey (128), which stretched the differences between
channels too: contrast also raised saturation (~40% at 1.5x on ROV frames)
and pushed dim, warm areas toward red (mean a* -0.4 -> +2.4, b* +3.1 -> +10.6
on colour-corrected Coral Observatory frames), channels clipping at different
levels shifted hue, and since most footage is far darker than 128, more
contrast mainly darkened it -- on ROV frames 1.5x narrowed the 5-95% lightness
range (28.7 -> 23.4) -- and turned black borders grey. Both now act on Lab
lightness, with contrast pivoting on the tile's own mean lightness: at 1.5x
the range widens (ROV 28.7 -> 36.0, Coral Observatory 41 -> 62) with colour
unchanged.

**Colour correction works on what you can see.** Each corrected tile needs
its whole source frame measured (~80 ms for a 6720x4480 JPEG), and turning
correction on re-did every tile on the page: 500 tiles from 500 frames, ~40 s
of CPU, mostly for tiles never scrolled to. Now only tiles within a screen of
the view are corrected (160 of 500 on a 2400x1400 window), on-screen first,
and the rest as you scroll; tiles hidden by Hide verified/unverified wait
until they're shown. The full frame in the detail view is corrected as
before.

**Label autocomplete no longer stops working.** Partway through a session
the label and search fields stopped completing until review was restarted.
Qt's built-in completer is connected only between focus-in and focus-out
events and only hears key presses, not text from the macOS input method.
The fields now complete from every edit themselves (the first label starting
with what you typed, filled in and selected; Backspace removes it).

**BioCLIP-2 embeddings for similarity search.** `mbariml embed DB --model
bioclip2` stores BioCLIP-2 (`imageomics/bioclip-2`) embeddings in a new
`bioclip_embedding` column next to DINOv3's. On Coral Observatory crops a
20-nearest-neighbour vote from other days scored 0.622 macro accuracy with
BioCLIP-2 against 0.585 with DINOv3, so review's Find similar and Outliers in
label use it wherever a database has it, and boxes drawn or edited in review
are embedded with both models. Crops are resized to 224x224 whole: the
model's own resize-then-centre-crop cut the ends off long animals and moved
their embeddings to cosine 0.83. ~107 ROIs/s on an M3 Ultra (MPS).
Clustering and refine still use DINOv3.

**Find similar ranks what you're browsing.** With a list open, right-click
Find similar now ranks every page of the list (it ranked the whole database,
so the list's look-alikes were mixed with every verified box elsewhere);
Find similar in whole database is the way past it.

**Embedding loads no longer depend on row order.** Similarity search read
embeddings one float per result row and assumed each ROI's values came out
together; DuckDB doesn't promise that, and for a column filled by a bulk
UPDATE they came out interleaved, which the length check caught. Now each
row's list is fetched whole and stacked: ~2 s for 540,938 rows, as before.

**Sharpen checkbox.** Next to Contrast: an adaptive unsharp mask on the tiles'
lightness (Lab L) at the size they're shown, its radius following each crop's
enlargement. Lightness only, so colour fringes and colour noise aren't
sharpened; and it fades out where the detail is no stronger than the crop's
own noise. On 200 random Coral Observatory crops against plain enlargement
(median): edge gradient +26% for +23% fine-grain noise. A plain RGB unsharp
mask -- this checkbox's first version -- gave +29% for +70%; Richardson-Lucy
deconvolution +43% for +80%; an edge-aware (guided filter) detail boost +19%
for +81%. ~0.3 s to re-render a 500-tile page. It can't undo motion blur.
Display only; Reset turns it off.

**Fix colour fringes checkbox.** Bright animals show rainbow edges, red pulled
one way and blue the other. The lens accounts for little of it (~1-1.5 px at
the corners of a 6720x4480 Coral Observatory frame, measured on 1,485 patches),
but single crops are off by 2-7 px. Each crop's red and blue are aligned onto
green by ECC on gradient magnitude (kept only if that measurably reduces the
fringe), then the colour (not the brightness) is median-filtered near edges.
Fringe energy on 291 crops with separated channels (median, original = 1):
phase correlation on raw channels -- this checkbox's first version, which
barely did anything -- 0.975; ECC alone 0.80 (the best possible shift, found by
brute force, 0.785); ECC + edge colour median 0.66. ~10-24 ms a crop, on the
loading threads.

Tiles are now enlarged with bicubic interpolation (was bilinear) and shrunk
with pixel averaging, so enlarged crops are a little crisper.

**Sharpness sorts sharpest first** (it was blurriest first), and **Sort...**
stacks sort keys, as in vars-gridview: add keys, drag them into order, Reverse
any of them; the first key sorts and each next one breaks the ties above it --
New Label, then Sharpness shows each label's sharpest crops first. Keys: New
Label, Original Label, Image Name, Sharpness, Confidence, Box Size, Aspect
Ratio. The stack becomes an entry in Sort by and works inside an open list.

**The grid no longer jumps.** The status line and the confidence count were
plain labels, which ask for the width of their whole text; a long status
widened the controls panel and squeezed the grid (644 -> 396 px), which
reflowed on every status change. Both now wrap inside the panel.

**Getting through look-alikes faster.** A fixed camera fills page after page
with the same animal, so:

- **Sort by "Outliers in label"**: label by label, least typical first (cosine
  to the label's mean embedding, pool mean-centred like Find similar). 575,640
  ROIs ranked and page 1 shown in 7.2 s. In *Munida* (67,750 ROIs) the first
  500 averaged 0.31 similarity to the label's centre, the last 500 0.58 --
  blurred swimming shapes first, crisp squat lobsters last.
- **Select Page (Ctrl+A)** then **V** verifies a page. Ctrl+A in a text field
  still selects its text.
- **Tiles down to 25%** (was 50%): 40 tiles a row in a 1,426 px grid.

**Relabeling no longer freezes the GUI.** The `new_label` index served no
query (the GUI matches `COALESCE(new_label, label)`, which it can't use) but
every relabel had to maintain it, and the auto-checkpoints it inflated ran
on the GUI thread. 30 relabels of 500 ROIs: 29.4 s in all, half over 0.5 s,
worst 3.1 s → 0.6 s in all, none over 0.26 s. The index is dropped when a
database is opened (0.01 s).

| review GUI, 575,796 rows | before | now |
|---|---|---|
| Find similar, whole database | 49.7 s | 3.7 s |
| Find similar, one label (67k) | 6.7 s | 1.1 s |
| page 1 query (500 tiles) | 364 ms | 30 ms |
| last page query | 1,240 ms | 103 ms |

- Find similar loaded every embedding as a Python list of 1024 floats; it now
  fetches them flat into one numpy array. Same ranking, checked rank for rank.
- Pages no longer fetch embeddings (no tile used them), and sort only
  `(id, sort key)` before fetching the page's rows by id.
- Paging breaks ties by `id`. With a sort key shared by many rows (a label
  on 70,000 ROIs) LIMIT/OFFSET could order the ties differently per query,
  repeating some ROIs across pages and skipping others; every ROI now
  appears exactly once (checked over all 116 pages of 5,000).

**What the confidence range hides.** A line under the slider counts it
(*"Hidden by confidence: 105,147 of 575,664 ROIs (18.3%) in 48 of 56
classes"*) and **Details...** opens a per-class table (total, shown, hidden,
% hidden; sortable; Copy table). ~5 ms per count.

**Sort by confidence**, high-low and low-high.

**`embed`: ~83 → ~95 ROIs/s, peak memory 41 GB → under 5 GB.** Torch's CPU
pool is pinned to one thread (16 decode workers each spawning a per-core
pool spent 141 s of kernel time in a 60 s run); the next batches are read
and decoded while the GPU runs the current one; ROI blobs are read a batch
at a time instead of all up front, and `--limit` no longer reads the whole
table. Embeddings are unchanged (bit-identical on a 4,096-ROI re-run). The
GPU is the ceiling (~97 ROIs/s for ViT-L/16 on MPS); fp16 gives NaN in
DINOv3 and bf16 shifts the embeddings, so neither is used.

**Fixed: `review` could crash (SIGSEGV) after paging through many tiles.** A
tile's thumbnail decode held the tile itself, and the thread pool deletes a
finished decode on its own thread, so a tile retired mid-decode was
sometimes destroyed off the GUI thread (1 in ~6,600 tiles in a page-flipping
stress test; 0 in 30,000 after). Decodes now hold only the row. `review` also
prints the Python stack if it ever crashes natively.

**Fixed: `review` crashing (SIGSEGV) on a tile click after working in the detail
view.** The crash handler above caught it: a `gc.collect()` that clearing the
detail view's boxes forced inside the click handler crashed freeing a removed
box. Removing a box from the view had made Python, and so the garbage
collector, responsible for destroying it, its label and its eight handles;
now Qt deletes them (`deleteLater`) once the click is handled, and the forced
collection is gone. 5,000 rebuilds with hovers, clicks, handle drags and
collections at random moments: no crash, and only the boxes on screen stay
alive.

**Drag to select** in the review grid: drag a rectangle over tiles to select
them; Cmd-drag (Ctrl elsewhere) adds each rectangle, so separate patches build
one selection. A press that doesn't move is still a click. A drag that starts
on a tile that is already selected deselects every tile it touches and leaves
the rest of the selection alone.

**The relabel field keeps the last label** applied, so the next selection
takes it with another Enter; clicking into the field selects it, so typing
replaces it. A restart starts it empty.

---

## 0.32.0 — Detection and tracking settings tuned on the DeepSea MOT benchmark

**Every inference default is now a measured optimum** for the MBARI VARS 452k
YOLO26s model, from the DeepSea MOT benchmark (8 clips, 4,800 frames, 319
annotated animals; scored against its boxes at IoU 0.5). The earlier values
were reasonable guesses; several cost a lot.

**`infer images` (and stride mode).**

| preset | before | now |
|---|---|---|
| `curate` | conf 0.005, NMS iou 0.05, imgsz 1952 | conf 0.005, **NMS iou 0.2**, imgsz 1952 |
| `predict` | conf 0.08, NMS iou 0.15, imgsz 992 | **conf 0.025, NMS iou 0.2, imgsz 1952** |

- NMS iou 0.05 merged neighbouring animals: AP50 0.60 against 0.70 at 0.2
  (imgsz 1952). 0.2 is best at every image size tried (0.1-0.3 are within a
  point; 0.7 leaves duplicate boxes, 0.66). It was also best for the 1M
  Megalodon model, and as good as adding a containment (IoS) filter.
- `predict`: precision 0.96 → 0.94, recall 0.41 → 0.47 (augmentation on, as
  `infer images` runs). imgsz 1952 gains most on small midwater animals
  (AP50 0.72 against 0.69) for about 1.3x the detection time.
- Test-time augmentation stays on for images: +0.02 AP50, +4 points of recall,
  about 2.2x the detection time.

**`infer video --mode track`: a tuned tracker, detection conf and minimum
track length per preset.** Track mode now detects at its own conf (`curate`
0.001, `predict` 0.0001) and drops short tracks by default (`--min-track-length`
28 and 60; it was 1). Both tracker configs were re-tuned:

| | animals found by their own track (of 319) | tracks | core HOTA |
|---|---|---|---|
| `curate`, 0.31.0 | 203 | 324 | 55.4 |
| `curate`, now | **222** | **298** | 60.9 |
| `predict`, 0.31.0 (imgsz 992) | 169 | 216 | 48.6 |
| `predict`, now | 198 | 235 | **61.7** |

- `curate.yaml` comes from a two-objective sweep (animals found up, tracks
  down, at most 2% of tracks mixing animals; 1,500 trials). An animal counts
  only as the main identity of a track, so chaining two animals doesn't count
  twice. It mixes 1 track in 298.
- `predict.yaml` is the HOTA-tuned ByteTrack (2,500 trials). Requiring 0.08 to
  extend a track broke most deep-sea tracks into pieces; now every detection
  can extend one, tracks start at 0.003, and the 60-frame minimum removes junk.
- Both hold at imgsz 992 and 1280 (HOTA 59.3-59.6), so `--imgsz` overrides
  stay safe. Augmentation for video was tested and left off: +13 animals but
  +43 tracks, same HOTA, 2.2x the detection time.
- The start-threshold warning is no longer raised for mbariml's own configs
  at their own conf; it still is for any other `--tracker` or `--conf`.
- `mbariml run` (video) uses the preset's minimum track length too.
- On the five one-minute benthic clips the README quotes, `curate` now gives
  1,013 tracks from 437,311 tracked detections (0.31.0: 1,163 from 272,126):
  more of the faint detections are used, and 913 tracks shorter than 28
  frames are dropped.

**`infer images` keeps a reduced batch size instead of re-splitting every
batch.** At a large `--imgsz`, MPS rejects a batch of 50 big stills (at 3200
on 6720x4480 images only about 6-11 fit in one pass). The fallback halved and
retried, but started again at 50 for every batch, so each batch failed
three times and printed "Batch of N images too large for MPS" warnings
throughout the run. The reduced size is now kept for the rest of the run,
and the one-time notice is logged at INFO.

Tuned for the 452k YOLO26s; other models have their own best conf and
tracker thresholds. The `curate` sweep is in-sample on all 8 clips; the HOTA
sweep's leave-one-clip-out estimate is ~1 point below its in-sample score.
The benchmark's boxes miss some organisms, so true precision at low conf is
higher than measured.

---

## 0.31.0 — Color correction for deep-sea footage, Pick White; projects can be moved

**A project folder can now be moved, renamed or copied to another machine.**
`image_path` is recorded absolute, so moving a project broke every path at
once, even though `infer video` keeps its frames in `OUTPUT_DIR/frames/` right
beside the database. Review then looked fine, since its tiles come from the
crops stored in the database, but the full frame, box edits, SAM3 and colour
correction had no image, and every export skipped each frame as missing. Now
`review` and all four exports look under the **database's folder** for a
path's trailing parts when the recorded file isn't there (`<db
folder>/frames/x.jpg` for `/old/place/survey/frames/x.jpg`). The longest
matching tail wins, so same-named frames in sibling dive folders stay apart.
The search runs once per recorded folder and is logged. Nothing is written
back to the database. On a Greek survey whose folder had moved from the
Desktop, 378 of 395 recorded paths were missing; all 395 resolve, in 5 ms
total. Exports write the location the frame was found at: image manifests,
VOC `<path>`, and `.id` `source_image` and frame size. "Open Video" uses the
same lookup. See `mbariml/paths.py`.

### Color-correct display works on deep-sea footage, not just shallow

**Review's "Color-correct display" was tuned on shallow SeaClear tiles and
over-corrected everything else.** It stretched each colour channel to its
own 0.5-99.5 percentile range, which on top of gray-world acts as a second,
content-driven white balance: a channel with a narrow range gets a huge gain.
Measured as mean output Lab a* over 40 images per set (0 is neutral, + is
magenta), it turned strobe-lit Prosilica seafloor pink (a* +20, from -4.7),
pushed shallow open water magenta (top 15% of the frame: a* +14, from -3.2)
and made sediment plumes glow red, and it multiplied the ~25 grey levels of
an empty i2MAP midwater frame ~10x into blue noise.

The new correction, still measured once per whole image (~3 ms):

- **Red is rebuilt from green** (Ancuti et al. 2018) instead of multiplying
  a weak, noisy red channel. It scales with how depleted red is, so shallow
  frames get a lot of it and strobe-lit deep frames little.
- **Gray-world at 0.85 strength, aimed at a slightly warm grey** (red +4%,
  blue -8%), gains clamped to 0.5-3x, ignoring clipped and near-black pixels.
  Full strength forces a mostly-water frame to grey and tints the far water
  pink. A neutral target left sand and sediment cool and lavender (b* -7 to
  -12), since natural scenes average slightly warm.
- **Contrast is stretched on luminance only**, so it can't shift hue, with
  the gain capped at 3x, plus a gamma that lifts dark frames toward mid-grey.
  The brightest 0.5% maps to 92% white rather than full white, which had blown
  bright sand out and left it crunchy.
- Saturation boost 1.35x → 1.15x, and **CLAHE is now off by default**,
  behind a new **Local contrast** slider (0-3). Colour doesn't depend on it.
  At clip 1.0 it raised object-scale contrast by ~40-45% but also fine grain
  (sensor noise, JPEG blocks) by ~50-60%, and it equalizes whatever is shown,
  so a small tile came out differently from the same spot in the full frame.

**Pick White**: click something white or neutral grey on the image panel
(sand, a sponge, a calibration target), and every frame from the same video,
or for stills the same folder, is balanced so that spot is neutral, instead
of each frame being guessed separately. Clipped or too-dark spots are refused
with a message, and **Auto White** reverts that video or folder. Picks are
saved in `<database>_white.json`, keyed by the source as recorded in the
database. On a Prosilica frame, a picked sediment patch went from a* -4 / b*
-15 to -1 / +1.

Results (mean a*/b* over 40 images per set, +b* is yellow): Prosilica a* +0.2
/ b* +5.9 (brown sediment), MBARI ROV and i2MAP frames a* -1.9 / b* +8.5, the
Greek set a* -6.3 / b* +5.7 with its water column a* +6.0 / b* -13.7 (still
blue, not magenta). The spread of a*/b* between images fell from ~5-7 to ~1-4,
so frames from one dive look alike. Pixels clipped to white on the Greek set
fell from 2.7% to 1.5%. With Local contrast off, correcting a full 1936x1456
frame takes 9 ms (the old correction took 7 ms), and a 256-px tile 0.5 ms.

Also compared on the same three sets, and not adopted:
- Gray-world to green with fixed x1.1 red / x0.9 blue factors, CLAHE 2.0 and
  unsharp masking. It inspired the warm target, but it turns hazy water
  salmon (a* +13, b* +6), leaves dark frames dark (L 30 against 48) and adds
  crunch.
- Simplest Color Balance (Limare et al., IPOL 2011): each channel stretched
  so 1.5% clips at each end, the stretch the old correction was half of.
  Smooth and good on shallow footage, but strobe-lit Prosilica went magenta
  (a* +27, and +49 at 0.5%), varying widely between frames.
- sc-30-bit/Underwater-Image-Enhancement: histogram-equalizes red, which
  casts deep frames red (Prosilica a* +17); its "dark channel" dehazing is a
  brightness curve that darkens mid-tones (mean L 23-42).

**A source image that can't be found no longer silently disables
correction.** Tiles are drawn from the crops stored in the database, but the
correction was measured on the source frame. When that file was missing (and
not under the database's folder either), correction did nothing, and OpenCV
printed a warning for every tile, twice. Now a missing frame is tried once per
session, one warning is logged, and its tiles are corrected from the crop's
own pixels.

**No colour cache file any more.** `<database>_colour.npz` is no longer
written or read. Measuring is ~3 ms an image, done on the tile workers as
tiles load (about 1 s for a 400-frame database), so a cache saved little and
would need versioning to stay correct as the correction changes. Old
`_colour.npz` files can be deleted. The only file colour correction writes is
`<database>_white.json`, and only once a white is picked.

**This breaks the verbatim copy of mbariml-autolabel's `colour.py`**: port the
new file there to keep the two tools matching.

---

## 0.30.0 — `infer video --track-third`: choose which third of a track to pick from

**`--track-third first | middle | last`** (default `middle`) sets which third
of each track the frame is picked from. The middle third stays the default,
from annotators' experience that entry and exit frames are clipped, occluded
or blurred -- but the measurements don't settle which third makes the better
training example, so it's now your choice rather than fixed in the code.
Measured on 684 benthic tracks (curate preset, MBARI VARS YOLO26s), picking
the most confident frame within each third:

| `--track-third` | picks touching the frame edge | median confidence of the pick |
|---|---|---|
| `first` | 20.5% | 0.042 |
| `middle` (default) | 9.2% | 0.042 |
| `last` | 37.9% | 0.065 |

Confidence peaked most often in the last third (371 of 684 tracks), which
also held the most edge-clipped boxes (23.1% of observations, against 7.5% in
the middle). A box counts as touching the edge within 10 px of it.

The third-based policies are renamed to say so: **`best-conf-third`**
(default) and **`sharpest-third`**. The old names, `best-conf-central` and
`sharpest-central`, still work and mean the same policies with whatever
`--track-third` is given (middle by default), so existing commands are
unchanged. `mbariml run` passes the defaults.

**The Curate stage is now called Review**, which is what it is: `review` and
`remap-labels`. The five stages are Import, Generate, Enrich, Review, Export.
Docs and docstrings only; no command or option changed. (The `curate` preset
is a different thing and keeps its name.)

The 0.29.0 entry below said its sample of tracks was "checked by eye". It
was judged from contact sheets by an AI model (Claude), not by a person; that
entry, the README and `trackers/curate.yaml` now say so.

---

## 0.29.0 — `infer video` tracks what the preset detects

**`--tracker auto` is the new default: a tracker config matched to the
preset.** A tracker has confidence thresholds of its own, and a detection
starts a track only if it clears both `track_high_thresh` and
`new_track_thresh`. The old default, Ultralytics' `tracktrack.yaml`, needs
0.6 and 0.7. With the `curate` preset's conf of 0.005 that discarded nearly
everything on faint benthic footage -- lowering `--conf` could never help.
Measured on five one-minute benthic clips (MBARI VARS YOLO26s model):

| | before (`tracktrack.yaml`) | now (`auto`, `curate`) |
|---|---|---|
| tracks, one 60 s clip | 0 | 149 |
| tracks, a 10 s excerpt of another | 0 | 36 |

`auto` picks one of two ByteTrack configs shipped in `src/mbariml/trackers/`:

| preset | detection `--conf` | track starts at | continues at | lost track kept |
|---|---|---|---|---|
| `curate` | 0.005 | 0.01 | 0.005 | 300 frames |
| `predict` | 0.08 | 0.1 | 0.08 | 300 frames |

On the five clips, `curate` gave 1,163 tracks. In a random sample of 24 of the
684 tracks at least 30 observations long, every one stayed on a single object
(judged from contact sheets by an AI model, Claude, not by a person;
fragmentation wasn't assessed). The same 10 s excerpt gives
18 tracks with `predict`.

Any Ultralytics config or your own YAML still works through `--tracker`. When
its start threshold is more than twice `--conf`, `infer video` now warns that
faint objects may produce no tracks at all. `mbariml run` uses `auto` too.

**Review, from 0.23.0 but missing from this changelog until now:**
**"Color-correct display"** removes the green/blue water cast on the tiles and
the full image, using mbariml-autolabel's correction (copied verbatim into
`gui/colour.py`): per-channel, half a 0.5-99.5 percentile stretch and half
gray-world, measured once per whole source image, then CLAHE on lightness
and a 1.35x saturation boost. Measurements are cached in
`<database>_colour.npz`. Display only. **"Hide unverified"** is the
counterpart of "Hide verified", applied in the query like it; checking one
unchecks the other. Every checkbox in review also gained a white keyline.

---

## 0.28.0 — Tighten Boxes works on verified boxes; SAM3 tightening is much tighter

**"Tighten Boxes (SAM3)" now refits every box on the shown image, verified
or not.** It used to skip verified boxes. `import yolo`/`import voc` mark
every box verified by default, so on an imported dataset the button did
nothing except show "Nothing to tighten: N verified" in the status line.
The dashed preview and the Yes/No before anything is written are the
safeguard now.

**SAM3 tightening is tighter, and it no longer drifts.** Each prompt is the
box plus a positive click at its centre, not the box alone. The new box is
measured from SAM3's most confident mask, counting only mask pixels inside
the original box (plus 5% per side) and ignoring stray specks. That result
is the next prompt, up to 4 prompts per box. With the box alone, the mask
often spilled onto the seabed around the object, so boxes stayed loose,
grew, or slid sideways. Measured on 60 imported Cyprus litter boxes:

| | before | now |
|---|---|---|
| median area after tightening, vs the original | 0.63 | 0.45 |
| judged "SAM3 found something else" (left alone) | 14 | 2 |

About 0.6 s per box on an M3 Ultra either way, image features included.
Taking SAM3's smallest mask rather than its most confident was tighter
still, but it cut off parts of objects (a tire's rim, a bottle's cap).

---

## 0.27.0 — SAM3 setup in two commands: `pip install -e ".[sam3]"` and `mbariml sam3 download`

**SAM3 in review now takes two setup commands, and no flag after that.**
Before, you installed Ultralytics' CLIP from GitHub by hand, downloaded
`sam3.pt` yourself, and passed `--sam3-model` or set `MBARIML_SAM3_MODEL`
every time. Upgrading Python dropped CLIP without any warning, and nothing
remembered where the model was.

```bash
pip install -e ".[sam3]"   # new `sam3` extra: Ultralytics' CLIP
hf auth login              # facebook/sam3 is gated: request access first
mbariml sam3 download      # sam3.pt into the Hugging Face cache
mbariml review DB          # finds it there
```

- **`mbariml sam3 download`** fetches `sam3.pt` (~3.4 GB) from
  `facebook/sam3` into the Hugging Face cache. Running it again reuses the
  existing download. Without access or a login, it says how to get them.
- **Review finds the model by itself.** It looks at `--sam3-model`, then
  `$MBARIML_SAM3_MODEL`, then the Hugging Face cache. The cache lookup only
  reads the disk, never the network. A `sam3.pt` kept elsewhere still works
  through the flag or the variable.
- **`mbariml sam3 check`** prints the model review would use and where it
  was found. If SAM3 isn't usable, it prints why (no model, or CLIP missing
  or the wrong `clip`) and exits 1. It doesn't load the model.
- **The `sam3` extra** installs `clip @ git+https://github.com/ultralytics/CLIP.git`.
  This works because mbariml is installed from its checkout, not PyPI.
  Reinstalling with `.[sam3]` after a Python upgrade brings CLIP back.

`huggingface_hub` is now a direct dependency (it already came in with
`timm`). `requirements.txt` gains it, and also `pyqtgraph`, which the review GUI needs
and which was missing from that file.

---

## 0.26.1 — stages renamed: Import, Generate, Enrich, Curate, Export

**Two stages have new names:** Ingest is now **Generate**, and Emit is now
**Export**. The five stages are Import, Generate, Enrich, Curate, Export.
The README, the cheat sheet and the docstrings use the new names everywhere
they name a stage. Docs only. No command, flag or `--help` text changed,
and `mbariml run --from`/`--to` still takes `ingest` as its first step.

---

## 0.26.0 — import existing YOLO and Pascal VOC datasets; five stages, not four phases

**New: `mbariml import yolo` and `mbariml import voc`**, the new first
stage, Import. Bring an existing
labeled dataset in as ordinary rows, ROI crops and sharpness included, so
review, embed, cluster and every export work on it exactly as on detector
output -- the reverse of `export yolo`/`export voc`.

```bash
mbariml import yolo IMAGES_DIR LABELS_DIR NAMES_FILE OUTPUT_DIR
mbariml import voc  IMAGES_DIR XML_DIR OUTPUT_DIR
```

- Imported boxes are **verified** by default: a training set is ground
  truth, and exports select only verified rows. `--unverified` for another
  model's predictions.
- Label files pair with images by relative path, then by unique filename.
  VOC uses `<filename>`, with `<folder>` to break a tie, never `<path>`.
- YOLO label files are all checked against the names file before anything is
  written. A 6th confidence column and segmentation polygons are accepted.
- Confidence is kept where the file has one, including the `<confidence>`
  `export voc` writes, so a VOC export imports back without loss. Checked by
  round-tripping a YOLO dataset through import → `export voc` → `import voc`
  → `export yolo`: identical boxes, labels and confidences.
- Appends to an existing database. Images already in it are skipped, so
  re-running an import doesn't duplicate boxes (`--no-skip-existing` to
  override).

The names-file reader `export yolo --names-file` used moved to
`mbariml.yolo_utils.read_names_file`, so both directions read it the same way.

**"Phases" are now "stages"**, the term the paper uses, and there are five:
Import, Ingest, Enrich, Curate, Emit. README, cheat sheet and docstrings all
use it; entries below keep the wording they were written with. To keep the
word unambiguous, `mbariml run`'s `--from`/`--to` units (`ingest`, `embed`,
`cluster`, `export`) are now called **steps** in its help and the docs; the
flags and their values are unchanged.

---

## 0.25.0 — confidence range slider; search matches the new label, else the original; SAM3 tightens loose boxes further

**Review: the confidence slider has two handles.** "Min confidence" is now a
range, both ends included, so a band like 0.20-0.30 can be reviewed on its
own. Show applies it, as before; page counts, the Verified/Unverified counter
and "Find similar" all follow it. Rows with no confidence show only at the
full 0.00-1.00 range. It's a small painted widget (`gui/range_slider.py`), not
a new dependency.

Fixed with it: `confidence` is a 32-bit FLOAT, so a stored 0.70 is really
0.69999999, and a minimum of 0.70 left those rows out. Both ends of the range
now allow for that rounding.


**Review: Search (and `--label`) match each ROI's effective label** -- its new
label where one is set, otherwise its original label -- the label the tile
shows in bold. It used to match a row if *either* label matched, so searching
`trash` kept showing tiles already relabeled `animal`, and a search's page
counts included them. The search dropdown now lists exactly the labels a
search can find: an original class every row has been renamed away from is
no longer offered (the relabel dropdown still lists both).

"Find similar" within a search now ranks by the same rule. It matched the new
label alone, so within a search on a class nobody had renamed yet -- every row
before review -- it had nothing to rank.

**Tighten Boxes (SAM3) now tightens loose boxes much further.** SAM3's box
prompt stays close to the box it's given, so a loose box came back only partly
tightened. Its result is now fed back in as the next prompt until it stops
changing (at most 5 prompts; ~15-50 ms each). Measured on 150 verified
SeaClear boxes loosened on every side, median IoU with the original box:

| loosened by | one prompt (before) | iterated (now) |
|---|---|---|
| 15% | 0.86 | 0.89 |
| 30% | 0.58 | 0.75 |
| 50% | 0.34 | 0.45 |

Boxes that were already tight move about as little as before (0.94 vs 0.92).
Very loose boxes are still only partly fixed; for those, "Add ROI with SAM3"
(click the object) gives a tight box directly.

---

## 0.24.0 — delete from a tile's right-click menu; no more Magic Mouse zoom jumps

**Review: Delete on a grid tile's right-click menu.** Right-clicking a tile
now offers "Delete..." for just that ROI, or "Delete selected..." when the
tile is part of the selection, which deletes the whole selection, as in a
file browser. Both confirm first, naming what will go, exactly like the
Delete key.

**Clicking the full image in review could zoom it dramatically with a Magic
Mouse.** Two pyqtgraph defaults combined with how a Magic Mouse reports
input. Every scroll event zoomed, and a Magic Mouse scrolls whenever a finger
slides on its surface -- the slight slide of a click included -- and keeps
sending momentum scroll after the finger lifts. And a right-button drag zoomed
2% per pixel moved, while a Magic Mouse's right half clicks as a right button
(Secondary Click): measured, a 25 px slide during a right-click zoomed 1.6x.

The panel now ignores momentum scroll, scroll while a button is held or within
0.3 s of a press or release, and sideways swipes; no single scroll event zooms
more than one wheel notch (a real notch zooms exactly as before); and
right-drag no longer zooms. Left-drag panning and right-click menus are
unchanged.

---

## 0.23.0 — optional SAM3 in review; box edits recompute embeddings

**Review: "Add ROI with SAM3" and "Tighten Boxes (SAM3)"**, both optional.
With `--sam3-model PATH` (or `$MBARIML_SAM3_MODEL`) and Ultralytics' CLIP
installed, a click on an object gets its box from SAM3 (Tab steps through
SAM3's nested boxes; the label is picked in a popup at the click), and
"Tighten Boxes" refits the shown image's unverified boxes -- previewed,
confirmed before writing, and only where SAM3 actually tightened the box. A
box's right-click menu gains "Tighten with SAM3" for one box, verified or not.
SAM3 loads on first use, off the GUI thread. If it's not set up, or fails to
load, the buttons are greyed out with the reason as their tooltip and review
behaves exactly as before. "Add New ROI" is now sized to its label instead of
spanning the panel, and its label prompt starts on the last label used.

Measured on SeaClear (80 verified boxes, M3 Ultra): boxes loosened by 15% per
side came back at a median IoU of 0.78 with the original (from 0.59); 82% got
closer. SAM3 also offers to shrink most boxes people drew -- usually rightly,
since hand-drawn boxes carry margin, but now and then it cuts off a thin or
faint end (a cable's far end, a fish's tail). Hence the preview, and why
verified boxes are skipped unless asked for one at a time.

**Every box geometry change now recomputes the embedding and sharpness.**
Dragging a box used to regenerate its crop but keep the embedding of the old
crop, so similarity search and clustering placed it by what it used to
contain. `update_bbox` now clears the embedding and updates sharpness; the GUI
recomputes the embedding in the background (`mbariml embed` fills it in if
that fails). A box edited twice in quick succession keeps the later crop's
embedding.

**Review's background work no longer accumulates.** Every worker the window
started was kept for the whole session; now each is released when it
finishes. Before, that held only small query results, but SAM3 jobs carry
full-resolution frames. GPU work (DINOv3 for new and edited boxes, SAM3) runs
on its own one-thread pool, so a model loading or a queue of embeddings never
holds up thumbnail and page loads. SAM3 requests superseded while queued are
skipped, and a failed SAM3 load is not retried by every queued request.

**Smaller review fixes.** Tightening leaves alone a box moved or deleted
while SAM3 was working. A click outside the image isn't sent to SAM3. While
an add mode is on, right-clicking a box shows only the box's own menu.
`docs/SCHEMA.md` notes that review recomputes `embedding` and `sharpness`, and
its generator now says `export stats`, as the committed document already did.

---

## 0.22.1 — `export yolo --conf` treats verified boxes as 100%; label matching in review

**Review: "Find similar with same label" and the "New Label" sort now use the
effective label** -- `new_label` where set, else the original `label`, for
the clicked tile and for every candidate alike. "Same label" used to match one
fixed column: `new_label` if the clicked tile had one, else `label`. From a
never-renamed tile that missed every other tile of that name that had been
renamed to it, and pulled in tiles since renamed to something else; from a
renamed tile it missed every never-renamed tile sharing the name. The
"New Label" sort ordered by `new_label` alone, so every not-yet-renamed tile
collected, unsorted, at the end. An empty-string `new_label` counts as none,
as it already did for the clicked tile.


A verified box's detector score says nothing once a human has confirmed it,
so `--conf` now counts every verified box as 100% and applies the threshold
only to unverified ones. In 0.22.0 a box you had verified or relabelled could
drop its whole image for having a low original score.

Consequence: `--conf` only has an effect together with `--include-unverified`
(verified data, plus only the confident part of the raw output), and warns
when given without it. A NULL confidence on an unverified box still counts as
below the threshold.

---

## 0.22.0 — `export yolo` filters and class order; nested boxes; MPS batch fix

**`export yolo --conf`** (default `all`) exports only confident training data:
`--conf 70`, `0.7` or `85%`. It filters whole *images*, not boxes: an image is
exported only if every box it would export meets the threshold. Dropping just
the low box would leave that object in the image unlabeled, which YOLO learns
as background -- training against the very class it belongs to. Hand-drawn
boxes are stored at confidence 1.0 and always pass; relabelled boxes keep the
detector's confidence; a NULL confidence counts as below.

**`export yolo --names-file`** takes an existing dataset's `names.txt` or
dataset YAML (list or `{index: name}` mapping) and keeps its exact class
order, so an export can be blended into that dataset without indices
shifting. Every name keeps its index, including ones this export doesn't use.
Labels it doesn't list are appended at the end with a warning, plus a hint
when one differs from an existing name only by case. A file listing a name
twice is rejected. Without it, classes stay alphabetical (case-sensitive
`sorted()`) as before.

**`export yolo --include-unverified`** (opt-in; verified-only stays the
default) also exports un-reviewed detections, still excluding `noise` --
e.g. to bootstrap a dataset from model output. It matches the flag
`export id`, `export html` and `stats` already had; `export voc` is now the
only export without it.

**Drawing a box inside or on top of an existing one.** With "Add New ROI"
armed, a drag that started inside an existing box was claimed by that box
(pyqtgraph hands a drag to whichever item accepted it on hover, with no
fallback), so it moved the old box instead of drawing a new one. Existing
boxes now step aside while drawing -- handles hidden, not translatable, body
ignores drags -- and become editable again on Done/Escape.

**`infer images` batches failing on MPS with "MPSGraph does not support
tensor dims larger than INT_MAX".** Ultralytics runs a list of paths as one
forward pass (B = the whole batch, whatever its `batch` setting and the
"shape (1, 3, ...)" log line say). A batch mixing image sizes can't share a
rectangular letterbox, so every image is padded to imgsz x imgsz; at
50 x 1952^2 the C2PSA attention matrix (B * heads * (H*W)^2 at stride 32)
reached 1.29x INT_MAX and MPS refused it. Same-size batches stay under, which
is why only some batches failed -- in the J-Litter run, batch 150 mixed 14
1080x1920 frames with 36 360x480 ones. Such a batch is now halved and retried
until it fits, with results kept in order; batches that fit are unaffected.

---

## 0.21.2 — "Open Video" now works off macOS

The player chain was IINA, mpv, VLC, and only IINA had a non-PATH lookup. That
is a macOS-shaped assumption: on Windows neither VLC's nor mpv's installer puts
anything on PATH, so a machine with VLC sitting in Program Files would find
nothing and fall through to the browser, which for a local file opens at zero
if it opens anything.

Each player is now looked up on PATH first and then where its installer
actually puts it -- VLC and mpv under both Program Files directories, VLC's
snap path on Linux, IINA's bundled CLI as before.

**ffplay is added as a fourth option.** ffmpeg is already installed on most
Linux boxes and in most ML environments, which frequently makes it the only one
of these present -- it was installed on the very machine where "Open Video" was
reported broken, and was never tried. It is tried last of the four because it
is a debug tool: no controls, no scrubbing, no window chrome. Its `-ss` is a
keyframe seek, so playback can begin a fraction of a second before the
requested time (measured: 46.98s for a 47.25s request on 60fps footage), which
for reviewing a detection is harmless and arguably useful.

Verified on macOS: the chain resolves IINA and ffplay and skips the two that
are absent; with IINA, mpv and VLC all made unavailable, ffplay launches at the
right offset; and a player that spawns but exits non-zero is skipped in favour
of the next rather than reported as success. The Windows and Linux install
paths are written from documented defaults and are **not** verified -- nobody
has run this on either platform yet.

---

## 0.21.1 — "Open Video" launched IINA but never played anything

The button reported success and nothing happened: no window, no playback, and
the position was never reached because the file was never opened.

`iina-cli` tries to guess whether standard input holds media, and when it
guesses wrong it passes `--stdin` through to IINA. IINA then waits for media on
standard input and ignores the file it was handed. Caught in the process tree:

```
iina-cli --mpv-start=12.500 ... → IINA --stdin --mpv-start=12.500 ... <file>
```

`iina-cli` also never returned, though it is documented to exit as soon as IINA
has the file. Its own `--help` says to "supply `--no-stdin` when you are not
intend to use stdin", which is now passed. A GUI launched from a terminal hands
its stdin to every child process, which is what made the misdetection likely
here, so the player is additionally spawned with stdin closed rather than
inherited.

Two related problems, both of which kept this invisible:

- Launching was treated as playing. `Popen` succeeding only means the process
  was spawned, so the status line said "IINA at 12.5s" no matter what happened
  next. Each candidate player is now checked briefly after launch and, if it
  has already exited non-zero, the next one is tried instead. Exiting zero
  immediately is expected for `iina-cli`; staying alive is expected for mpv and
  VLC.
- The browser fallback was described as though it seeks. For a local file macOS
  generally hands the `file://` URL to whatever owns the extension, which
  ignores the `#t=` fragment and opens at zero — and no browser decodes ProRes.
  It is now documented as a last resort rather than an equivalent option.

---

## 0.21.0 — exports are named after the source image, not `<parent>_<image>`

Every export that writes one file per source image prefixed it with the
image's parent directory, so an export of `PROSILICA_L` imagery produced
`PROSILICA_L_1784391225718813.id`, `PROSILICA_L_...txt`, `PROSILICA_L_...xml`
and so on. The prefix is noise when filenames are already unique — survey
imagery is named by timestamp, and neither of this deployment's databases has
a single colliding filename across 1,095 images.

Files are now named after the source image itself: `1784391225718813.id`.

The prefix existed for a real reason, though, and that reason still holds:
flattening a nested mission tree into one output directory is exactly when
`dive01/img_0001.jpg` and `dive02/img_0001.jpg` become the same output file,
and the second silently overwrites the first — an entire image's annotations
gone with no error. So naming is now decided for the export as a *whole*
rather than per file: unique filenames are used bare, and only the names that
genuinely clash fall back to `<parent_dir>_<stem>`, with a warning naming
them. One unlucky pair in a 10,000-image survey no longer prefixes the other
9,998. If two images resolve to the same name even after disambiguation, the
export fails rather than overwriting.

This also consolidates the rule. `export voc` and `export html` each built
the prefix inline with their own f-string rather than calling the shared
helper, so "how are output files named" had three implementations and could
drift. There is now one `export_stem_map`, computed once per export and
threaded through every artifact — label files, XML, sidecars, gallery images
and crops, the manifest, the split lists, the stats matrix. That threading is
load-bearing for `export yolo`: the split lists deliberately see a narrower
path set than the label files (images missing from disk are dropped), so a
map recomputed per artifact is precisely how `images/X.jpg` would stop lining
up with `labels/X.txt`.

Verified on a 995-image export: 995 label files, 995 split entries, 995
manifest rows, 0 mismatches between any pair of them, 0 names carrying a
prefix. Then verified the fallback by rewriting two images to share a
filename across two dives: 993 bare names, 2 prefixed (`dive01_CLASH.id`,
`dive02_CLASH.id`), warning emitted.

---

## 0.20.0 — .id rows are flat CSV, and lon/lat/depth are stated once

Each identification is now one plain CSV row:

```
# index,label,confidence,center_x,center_y,lon,lat,depth,tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y
0,Crinoidea,0.9463,1499,482,0.0,0.0,0.0,1470,454,1528,454,1528,510,1470,510
```

Two changes from 0.19.0's TAB-delimited, point-grouped rows.

**Every value is comma-separated**, so `csv.reader`, pandas or a spreadsheet
reads the rows with no custom splitting, and the last comment line is a
usable header. The tab delimiter existed only to survive labels containing
spaces; commas do that too, since no taxon name contains one. Rows are
written with `csv.writer`, which quotes only when it must — a future
`Nudibranchia, sp. A` comes out as `"Nudibranchia, sp. A"` instead of
silently adding a column and shifting every coordinate after it.

**`lon,lat,depth` appear once, beside the center**, instead of once per
vertex. They describe where the observation *is*, and an observation has one
position; the old layout shipped five identical `0.0,0.0,0.0` triples per row
for a single unknown. Rows are a third shorter (80 chars vs ~120 on this
survey).

This matches what actually happens downstream: a separate process populates
lat/lon/depth per center point, so one triple per observation is the right
shape. Per-vertex geolocation, which the original format reserved space for
and nothing ever filled, would now be a format change rather than filling in
existing columns.

The header names those three as the only columns that process should change
(0-based 5, 6, 7), and tells it to rewrite with a CSV-aware writer so a
quoted label stays quoted. Checked by simulating the merge end to end:
lon/lat/depth replaced on every row, re-read, 16 fields intact and all
geometry byte-identical.

Verified across all 35,492 rows of a real export: every row parses to exactly
16 fields, `center` is the integer midpoint of its corners, the four corners
form a rectangle, every corner lies within `[0,W]x[0,H]`, every center within
`[0,W-1]x[0,H-1]`, and all 436 rows whose label contains a space round-trip
intact.

---

## 0.19.0 — .id rows are TAB-delimited, and the header explains itself

**The data rows were ambiguous.** Fields were space-separated, but taxon
names routinely contain spaces, so `index, label, confidence, *corners =
row.split()` yielded `label="marine"`, `confidence="organism"` — wrong, and
wrong silently. Measured on one real survey export: **436 of 35,492
identifications** across 7 taxa (`marine organism`, `Heteropolypus
ritteri`, `Spectrunculus grandis`, `Geological feature`, `LRJ Complex`,
`Saccocalyx pedunculatus`, `Bathyalcyon robustum`). Since the entire purpose
of these files is that a navigation process re-parses them later to fill in
lon/lat/depth, that is exactly where it would have surfaced.

Rows are now TAB-delimited. A tab cannot occur inside a taxon name, so
`row.split('\t')` is unambiguous for every label with no quoting or
escaping. Verified by re-parsing all 35,492 rows in all 995 files of a real
export: 0 malformed, 51 distinct labels recovered intact.

**The header now explains the format instead of compressing it.** It was one
line:

```
# index label confidence  vertices(TL,TR,BR,BL as px_x,px_y,lon,lat,depth)
```

which describes a nested structure — four corners, each itself five values —
inside a single parenthesis, so it reads as one flat list of nine things and
leaves the reader to work out where a corner ends. It is now a field-by-field
legend naming each column, the corner order, the five values within a corner,
their units, and the parse. Whoever writes the navigation merge reads this to
learn the format; nine comment lines per file is a fair price.

**Each row now carries the observation's position as a `center` point**, in
front of the four corners and in the identical five-value encoding, so the
navigation merge fills in its lon/lat/depth like any other point. One pixel
position is what most consumers actually want; the corners remain for
anything needing the extent.

The center is the integer midpoint of the *rounded* TL/BR corners printed
beside it, not a separately-rounded midpoint of the underlying floats. Those
two disagree by a pixel on 222 of this survey's 35,492 rows — either is
defensible alone, but a file whose stated center contradicts its own corners
recreates the "two consumers compute different centers" problem the field
exists to remove. Integer `//` rather than `round()` on the midpoint, since
Python's round-half-to-even would make an odd span's tie-break depend on
coordinate parity. Verified across all 35,492 rows: 0 disagreements.

**The header records `image_width`/`image_height`.** A consumer can now
bound-check a coordinate, or place it in the frame, without opening the
imagery. Read via PIL's lazy `Image.open`, which parses the header and
stops: 6.3 ms/image against cv2.imread's 43.9 ms on this survey's 1936x1456
TIFFs, so ~6s rather than ~44s across a 995-image export. This is the only
reason `export id` touches the imagery at all. An image that has moved or
won't open writes `unknown` and logs a count; its identifications are
unaffected, since all box geometry comes from the database.

Adding the dimensions immediately caught something: **884 coordinates sat
outside the frame** — all of them exactly `x=1936` or `y=1456`, only ever on
the right/bottom corners, from 422 boxes touching the right edge and 13 the
bottom. Not a data bug. Corner coordinates are box *edges*, spanning
`[0,W]x[0,H]`, not pixel indices spanning `[0,W-1]x[0,H-1]`: a box flush
against the right side legitimately has `px_x` one past the last column, and
that is precisely what makes `width = right - left` exact — the same
arithmetic `export yolo` already relies on. So the legend now states the
real rule rather than declaring 884 good coordinates invalid, and notes that
`center`, being a true pixel, does stay within `0..W-1`/`0..H-1`. Verified
across all 35,492 rows: 0 corners outside `[0,W]x[0,H]`, 0 centers outside
`[0,W-1]x[0,H-1]`.

The point legend spells out that `px_x`/`px_y` are a *pair* — column from
the left edge, row from the top, both 0-based — rather than "pixel
coordinates", which read ambiguously enough that the first question asked of
the new format was whether a pixel has a single unique number. (It does not.)

**`source_image` records the full path**, not the basename. With
`--output-dir` the sidecars no longer sit beside their imagery, so a
basename alone would not say which dive an identification came from — and a
survey has many directories holding an image of the same name.

---

## 0.18.0 — `stats` is an export subcommand only, and `export id` can emit raw detections

**`mbariml stats` is gone; use `mbariml export stats`.** 0.17.0 registered it
in both places to avoid breaking muscle memory, which left two names for one
command and no clear answer about which was canonical. One name now. Every
reference in the README, cheat sheet and SCHEMA.md was updated, and the
cheat sheet's captured `--help` block was regenerated from the live CLI
rather than hand-edited — it had drifted to v0.15.0 and was missing
`--include-unverified`, `--yaml-name` and `--output-dir` entirely.

**`export id` takes `--include-unverified`.** The sidecars are an
identification product, not only a training input — sometimes what's wanted
is everything the detector found, not only what a human confirmed. Default
is unchanged (verified only, matching `export yolo`/`voc`), and the log line
now says which population it wrote. `export yolo` and `export voc`
deliberately still have no such flag: unverified boxes in a training set is
the failure 0.16.0 exists to prevent.

---

## 0.17.0 — `export stats`, `export id --output-dir`, and a version that had drifted

**`stats` is now also `mbariml export stats`.** It reports the same
population the annotation exports write (`mbariml.db.curated_where`), so it
belongs with them — its numbers are a preview of what a training set will
hold, not a separate kind of thing. Registered in both places rather than
moved: `mbariml stats` is what the docs, the cheat sheet and muscle memory
all say, and breaking that to relocate a command earns nothing. Same
callback, so the two cannot diverge.

**`export id` takes `--output-dir`.** It wrote every sidecar next to its own
source image, which is the right default but the only option — no good on a
read-only survey volume, or when handing the identifications off without the
imagery. Unset, behaviour is unchanged. Set, the files are collected in one
directory and named by `disambiguated_stem` (`<parent>_<stem>.id`), because
flattening a nested mission tree is exactly the case where two dives'
identically-named images would silently overwrite each other's
identifications. Each file's header still records the original image name,
so provenance survives the flattening.

**`__version__` was three releases stale.** It was a second, hand-maintained
copy of the version in `src/mbariml/__init__.py`, reading `0.13.0` against a
`pyproject.toml` that said `0.16.1`. Not decorative: `export id` stamps it
into every sidecar as `# generator: mbariml vX.Y.Z`, so every .id file
written since 0.13.0 named a version that had not produced it. It now comes
from the installed package metadata (`importlib.metadata.version`), which
cannot drift from `pyproject.toml`. Note this reads what was *installed*, so
an editable checkout reports the version as of its last `pip install -e .` —
re-run that after a version bump, as the cheat sheet already advises for any
`pyproject.toml` change.

---

## 0.16.1 — a mistyped database path created an empty database

`db.connect()` passes its path straight to `duckdb.connect()`, which
**creates** a database at whatever path it is handed. Every read-only
command used it, so one mistyped character was enough to make a new, empty
database and then fail four frames deep with:

```
CatalogException: Catalog Error: Table with name predictions does not exist!
```

That message points at the schema, which is not the problem. Reproduced from
a real invocation: `yolo_predictions.duckdbb` (a doubled `b`) left a 12 KB
phantom database sitting next to the real 1 GB one, where it would have been
easy to later mistake for a failed export rather than a typo.

`connect(must_exist=True)` now checks first and is used by all ten commands
that read an existing database (`export {yolo,voc,id,html}`, `stats`,
`query`, `embed`, `cluster`, `refine`, `remap-labels`). The two ingest
commands still create, which is their job. The error names the typo and
looks in the same directory for what was probably meant:

```
Error: Invalid value: No such database: .../yolo_predictions.duckdbb.
Did you mean yolo_predictions.duckdb?
```

It is raised as `typer.BadParameter` specifically — checked against click
8.5.0, a bare `click.UsageError`, a bare `ClickException` and even a
`BadParameter` *subclass* all print a full rich traceback instead, and a
stack dump for a typo buries the one line that says what is wrong. Exits 2,
touches nothing on disk, and needs no reinstall (it rides the existing
console-script entry point rather than changing it).

`require_verified_column` also reports a database with no `predictions`
table as not being an mbariml database, rather than letting the raw
CatalogException through.

---

## 0.16.0 — exports dropped the localizations you verified but didn't rename

`export yolo`, `export voc` and `export id` selected rows with
`new_label IS NOT NULL AND new_label != 'noise'`. That filter means "boxes
whose name I retyped", not "boxes I confirmed": the review GUI's Verify
button sets `verified = 1` and leaves `new_label` NULL, and only relabelling
writes it (`gui/annotation_service.py`). Every ROI where the detector was
already right and the reviewer simply confirmed it was invisible to all
three exports.

Measured on a real 35,492-row survey database, every row of it verified:

| | boxes | images | classes |
|---|---|---|---|
| exported before | 2,805 | 896 | 50 |
| exported after | **35,492** | 995 | 51 |

92% of the reviewer's work was being discarded. The class count barely
moved, which is what made this hard to spot from the outside: nearly every
taxon was present in the export, just represented by a tiny and badly
unrepresentative fraction of its boxes. Per class the loss was
lopsided, because it fell hardest on the classes the detector got *right*
most often: Ophiuroidea exported 86 of 11,251 verified boxes,
Hexactinellida 35 of 3,601, Muusoctopus 11 of 2,063.

Worse than the omission: 29,917 of the dropped boxes sat on images that
*were* in the export. Those images got a label file listing only the
handful of retyped boxes, so every other animal in the frame had no label
line — and YOLO reads an unlabeled object as background. The export was
actively teaching the model that 10,149 Ophiuroidea and 3,242
Hexactinellida were empty seafloor, which is why training on it went
backwards rather than merely plateauing.

`export voc` had the same bug wearing a disguise: `WHERE new_label !=
'noise'` looks permissive, but SQL three-valued logic makes
`NULL != 'noise'` evaluate to NULL rather than TRUE, so it dropped the
identical rows.

The rule is now defined once, in `mbariml.db` (`EFFECTIVE_LABEL_SQL` and
`curated_where()`), and used by every consumer:

| In the database | Exported? | Name used |
|---|---|---|
| verified, name unchanged | yes | the original detector `label` |
| verified, name updated | yes | `new_label` |
| not verified | no | — |

It lives in one place because it previously did not: `stats`, `cluster
--label-source new` and `export html` already used `COALESCE(new_label,
label)` — `stats` even documented it as "the effective label" — while the
three dataset exports had drifted onto the bare `new_label` filter. Nothing
connected them, so `stats` would report 35,492 localizations across 51
classes while `export yolo` beside it wrote 2,805, with no indication the
two numbers meant different things.

Also changed:

- `stats` and `export html` now default to the verified-only population, so
  their output matches what the dataset exports write. Both gained
  `--include-unverified` to restore summarizing/browsing raw detector
  output on a database that has not been reviewed yet — their other
  documented use, which a hard filter would have broken silently.
- `stats` says which population it counted in its table headers
  (`verified only` / `verified + unverified`), and warns rather than
  printing an empty table when a database has no verified rows.
- The dataset exports fail with an explanatory error on a database
  predating the `verified` column, instead of writing a well-formed empty
  dataset — the exact silent failure this release exists to end.
- `export voc`'s `new_names.txt` now applies the same rule as the XML files
  beside it (it was computing its label list from a different query) and is
  sorted, so re-exporting is byte-stable.
- `cluster` is deliberately unchanged: it still groups and relabels
  unverified rows, since naming un-reviewed ROIs is the point of it.

### `export yolo` now writes the dataset YAML

Previously it wrote `names.txt` and left assembling the Ultralytics config
to whoever ran the training, which meant hand-maintaining a `names:` list
against a file that changes every time the database is re-reviewed — and
this release changes the class list on every existing database, so that
hand-maintenance was about to go wrong quietly.

`<output_dir name>.yaml` is written alongside the splits, in the same format
the existing MBARI training configs use (`train`/`val`/`test`, `nc`,
`names`). `nc` and `names` come from the same in-memory list that assigned
the class indices in `labels/` and was written to `names.txt`, not from a
second query, so no reordering can get between them: resolving every label
file's class index through the YAML's `names` reproduces the database's
per-class counts exactly, which is checked directly.

Its split paths are relative and it writes no `path:` key, so Ultralytics
resolves them against the YAML's own directory — naming the YAML at training
time is all that's needed, and the dataset directory works unchanged whether
it's read from `/Volumes/M3_ML/...` on macOS or `/mnt/M3_ML/...` on the
Linux trainer. Same reasoning as the `./images/<file>` lines already inside
the split files. Checked against Ultralytics 8.4.154 via
`check_det_dataset`, from an unrelated working directory and again after
copying the folder to a different path.

An empty split is omitted from the YAML rather than written as a key
pointing at an empty file: with `--split-ratios '85 15 0'` there is no test
set, and a `test:` line promising one would fail at evaluation, long after
the export looked fine. An empty *val* split warns, since Ultralytics needs
one to train. `--yaml-name` overrides the filename, `--no-yaml` skips it.

---

## 0.15.0 — choose which label names a cluster

`cluster` names each cluster after the most common label among its members, and
it read the raw detector class (`label`) to do it, unconditionally. On a
database that has already been through review that is precisely the wrong
column: a single-class detector puts `object` in it for every row, and the
human decisions live in `new_label`, invisible to the naming step. So
re-clustering a curated database discarded the curation twice over — the bulk
UPDATE overwrites `new_label`, and the replacement names were voted on from a
column the reviewer never touched.

The new `--label-source` says which label to use:

- `original` (default, unchanged behaviour) — the raw detector class.
- `new` — the curated `new_label`, falling back to the raw class for
  un-reviewed rows, the same convention `stats` and `export html` already use.

Measured on a 300-ROI database curated into three taxa and clustered into three
groups: the default returns `object_1`/`object_2`/`object_3`, while
`--label-source new` returns `Muusoctopus`/`Sponge_sp_A`/`Coral_bamboo`. With a
third of the rows' reviews removed, that third's cluster falls back to the raw
`object` while the two reviewed clusters keep their curated names.

Both sources are wrapped in `COALESCE(..., 'unlabeled')` so the vote can never
elect NULL and name a cluster `None_1` — reachable in `original` mode too, for
a row whose detector class was never recorded.

Two things worth stating plainly, since neither is obvious from the command and
both cost real work to discover:

- **Clustering overwrites `new_label` for every embedded row, verified rows
  included, whichever source is chosen.** It does not merge and there is no
  undo, and `verified` is not cleared either, so afterwards those rows still
  look human-reviewed while carrying a machine-generated label. Work on a copy
  of the database. Copy it into its own directory — `cluster` writes
  `roi_grids/` next to the database, so a same-directory copy lands grids on
  top of the originals. The copy carries the embeddings, so `embed` never
  re-runs and each clustering iteration takes seconds.
- `--label-source new` reads the very column clustering writes back to, so
  running it twice in a row feeds the first run's generated names back in as if
  they were human decisions. It is for the first pass over a reviewed database,
  not for repeated re-runs.

Also fixed: `mbariml run` calls `cluster()` directly as a Python function
rather than through Typer, so every parameter must be passed explicitly — an
omitted one arrives as a `typer.OptionInfo` object instead of its default. The
new parameter is passed explicitly there, which the chain's cluster stage was
re-run end to end to confirm.

---

## 0.14.0 — YOLO train/val/test splits, and a visible similarity-search scope

### `export yolo` now writes a dataset, not just labels

`export yolo` wrote `labels/` and `names.txt`, which is most of a YOLO
dataset but not a trainable one — the image lists a training config actually
points at still had to be produced by hand. It now also writes `train.txt`,
`val.txt` and `test.txt`, one `./images/<file>` path per line.

Relative paths deliberately: the dataset directory only refers to itself, so
it can be zipped and moved to a training box without rewriting anything,
which absolute paths recorded on the exporting machine could not survive.
The filenames are the same collision-safe `<parent_dir>_<stem>` names
`copy_images.py` copies to and `labels/` is keyed by, so `images/X.jpg` ↔
`labels/X.txt` pairs up by construction — the pairing YOLO resolves by
swapping `/images/` for `/labels/`. Export plus copy script now leaves a
directory that trains as-is:

```bash
mbariml export yolo predictions.duckdb dataset/
python3 dataset/copy_images.py --dest dataset/images
```

`--split-ratios "85 10 5"` (default), `--split-seed 42` (default),
`--test-images-file` to pin a fixed benchmark set into test across every
export, `--no-splits` to skip. Ratios that don't sum to 100 are rejected
rather than rescaled — a typo'd `"80 10 5"` is a miscount, not a request for
a dataset missing 5% of its data.

Seeded by default so re-exporting after relabelling a handful of ROIs
reproduces the same split. An unseeded shuffle would silently reshuffle what
was held out on every export, making any two models trained across one
incomparable.

Splitting is per **image**, never per box: two crops of one frame on opposite
sides of the train/val boundary leak the same background, lighting and often
the same individual animal across the split, which inflates validation scores
on benthic transect imagery where consecutive frames already overlap heavily.

Also fixed alongside: images recorded in the database but missing from disk
were listed in `image_manifest.csv` despite no label file being written for
them. They're now excluded from both the manifest and the splits — a split
line pointing at an image that was never copied surfaces much later as a
training-time error.

### Similarity search now states its own scope

The right-click similarity search always ranked the entire matching ROI set,
every page of it — a full-table scan and a numpy matmul over every stored
embedding, not a re-ordering of the visible page. But nothing in the GUI said
so, and one situation makes it look otherwise: `compute_similarity_order` can
only rank rows that *have* an embedding, and a partial, interrupted, or
`--limit`ed `mbariml embed` leaves the rest out silently. A search ranking
3,001 of 20,000 ROIs and one ranking all 3,001 there were displayed
identically, as a page count — which reads exactly like "it only sorted what
I was looking at".

The status line now reports the pool outright: *"sorted by similarity to ROI
#812 (all 8,412 matching ROIs)"*, or *"(3,001 of 8,412 matching ROIs — 5,411
not embedded yet)"*, with a matching log warning naming the fix. The new
`query_service.count_similarity_pool` counts the same pool the ranking uses
minus its embedding requirement, sharing one WHERE-clause builder with
`compute_similarity_order` so the two can't drift into describing different
populations — the denominator is only worth showing if it's truthful.

---

## 0.13.0 — cluster naming for single-class detectors

`cluster` labelled each cluster with the dominant original label of its
members. With a single-class detector that is the same string for every
cluster, so the clustering was immediately thrown away: every row came back
labelled `object`, and since the review GUI filters and sorts on `new_label`,
the groups became indistinguishable. Only `evoc_clust` still held the
structure.

The new `--naming` option defaults to `auto`, which keeps the dominant label
but appends an index whenever one label wins more than one cluster. A
single-class run now produces `object_1`, `object_2`, … Verified on a 147-ROI
run: six clusters that previously collapsed to a single `object` label come
back as `object_1`–`object_6` with 34/35/12/16/12/26 ROIs.

This helps multi-class runs too. On the same ROIs with the detector's real
labels, `Actiniaria` and `Ceriantharia` each won one cluster and keep their
bare names, while four distinct sponge clusters become `Hexactinellida_1`–`_4`
instead of being flattened together. `dominant` restores the old behaviour and
`indexed` always suffixes. The suffixing matches what `refine` already did for
sub-clusters, and numbering follows cluster id so re-runs with the same seed are
stable.

---

## 0.12.0 — brightness/contrast for the review grid

Two sliders below the tile-size slider adjust the ROI thumbnails across the
whole mosaic. Faint animals against sediment, and low-contrast crops from
deep footage, are considerably easier to identify stretched than at native
exposure — and previously the only way to get a better look was to open the
source image outside the tool.

Contrast pivots around mid-grey rather than around black: `convertScaleAbs`'s
plain `alpha * pixel + beta` scales about zero, so raising contrast would
also wash the tile brighter and the two controls would fight each other.
Folding `128 * (1 - alpha)` into beta keeps mid-grey fixed, so contrast
stretches the range about the middle while brightness alone shifts it.

Applied per tile in `RectWidget.getpic`, *after* the thumbnail resize, so the
work happens on a ~120×120 image rather than the full-resolution crop; slider
movement is debounced (70 ms) so dragging across a 500-tile page coalesces
into one re-render rather than 30. Strictly view-only — the stored `roi` blob
is never touched, so nothing exported changes. A **Reset** button returns
both to neutral, and the setting carries across paging and sorting.

---

## 0.11.0 — video ingest, `infer` merge, phases instead of step numbers

### Added

**`mbariml infer video`** — video ingest, in two modes.

`--mode track` (default) keeps **one ROI per tracked object**, which is what
you want for building curation/training data from video: an animal in view
for 300 frames is one observation, not 300 training examples. Measured on a
real ten-second benthic clip: 711 detections collapsed to 7 tracks → 7 ROIs.
Tracking is necessarily two passes, because a track's representative frame
can't be chosen until the track has ended — pass 1 tracks the whole video
recording *metadata only* (memory is O(open tracks), not O(video)); pass 2
sweeps forward once, extracting just the chosen frames. Pass 2 sweeps rather
than seeks deliberately: `CAP_PROP_POS_FRAMES` is unreliable on long-GOP
encodings and lands on the nearest keyframe, which would silently pair a
detection's box with the wrong pixels.

`--track-roi` chooses which frame represents a track, defaulting to
`best-conf-central` — the most confident frame of the track's *middle third*.
A track's first and last frames are when the animal is entering or leaving
view (clipped at the frame edge, occluded, motion-blurred), and plain
max-confidence picks exactly those. `sharpest-central`, `best-conf`, and
`center` are also available; short tracks fall back automatically.

`--tracker` takes any Ultralytics tracker config — default `tracktrack.yaml`,
or a path to your own YAML. Note that **track count is governed by the
tracker's own thresholds** (`track_high_thresh`, `new_track_thresh`), not by
`--conf`: the same clip gave 1 track with stock settings and 4 with lowered
ones.

`--mode stride` skips all of that and samples every Nth frame as an
independent image.

Chosen frames are extracted to real JPEGs under `OUTPUT_DIR/frames/`, with
`image_path` pointing at those files, so **video rows are indistinguishable
from image rows to every downstream command** — review, embed, cluster, all
four exports, html, and stats work unchanged, with no video-aware code
anywhere else in the pipeline. The alternative (store the video path plus a
frame number, resolve lazily) would have meant teaching five separate
consumers to decode video, and the exports would have had to materialize
frames anyway. Provenance is kept in new nullable columns — `video_path`,
`frame_number`, `frame_time_s`, `track_id`, `track_length`. Frames with no
detections are never written.

**"Open Video" button in the review GUI** — for video-derived ROIs, opens the
source footage at the exact moment of that detection, from the row's
`video_path` + `frame_time_s`. Tries IINA, then mpv, then VLC (all of which
honor a start position), falling back to the default browser with a `#t=`
media fragment. Disabled for image-derived ROIs, so the button state itself
answers "did this come from video?".

### Changed

**`detect` and `infer-images` merged into `mbariml infer images`.** They were
~90% redundant: same schema, same ROI cropping, same provenance record,
differing only in batching, annotated-image saving, and a 16× gap in default
confidence — flags and defaults, not architecture. Keeping two copies meant
every fix had to be made twice. The intent distinction survives as
`--preset curate` (conf 0.005, imgsz 1952, no annotated images — mine
everything, then cluster/review and discard the noise) and `--preset predict`
(conf 0.08, imgsz 992, saves annotated images). `curate` is the default
deliberately: an over-permissive threshold is recoverable by filtering later,
while a too-strict one silently drops detections you can't get back without a
full re-run. Any individual option overrides its preset.

**Numbered steps replaced by four phases** — Ingest, Enrich, Curate, Emit.
The numbering had been reshuffled three times as commands merged and moved,
each pass rippling through every docstring and both documents, for a sequence
that was never actually linear. Step modules lost their numeric filename
prefixes to match (`step8_inference.py` → `infer_images.py`, and so on), and
`mbariml run` now takes named stages (`--from export`) instead of
`--from-step 6`. `mbariml run` also gained `--media images|video`.

### Fixed

**Ingest recorded `image_path` verbatim**, so a relative input directory
produced relative paths that stopped resolving the moment `review` or an
export ran from a different working directory — the whole "images are located
via the path recorded at ingest" contract depends on those paths being
resolvable later. Both ingest commands now store absolute paths.

**Ingest always numbered rows from 0**, so a second run into an existing
database collided on the UNIQUE `id` index instead of appending. Ids now
continue from the database's own counter (`db.next_free_id`), which is what
makes one database holding several videos — or images and video together —
actually work. Verified: 5 image rows + 4 video rows in one database, ids 0–4
and 5–8, with `stats` aggregating across both.

---

## 0.10.0 — "Add New ROI" in the review GUI

Previously the only way to fix a missed detection was to re-run ingest with a
lower `--conf`, or add it out-of-band and re-import — there was no way to just
draw the box the model should have found.

The review GUI now has a green "Add New ROI" button that arms drawing mode on
the full-image panel: drag a box, type its label, and repeat for as many as
needed before clicking the button again or pressing Escape. Implemented as
`_DrawableViewBox` in `detail_view.py` (a `pyqtgraph.ViewBox` subclass that
reuses pyqtgraph's own built-in `RectMode` scale-box mechanics for the
rubber-band visual and coordinate math, but reports the finished rectangle
instead of zooming to it), plus `annotation_service.insert_roi` (new row:
`confidence` fixed at `1.0`, `class_id` left `NULL`, `new_label` and `label`
both set to the typed value, `verified` set immediately — a human drew and
named it, so there's nothing left to review).

The embedding is computed right after, off the GUI thread
(`MainWindow._embed_new_roi_worker`, applied via
`annotation_service.set_embedding`), using `embed.embed_roi_bgr` — a
single-item entry point into the exact same model and preprocessing the
batched `mbariml embed` pipeline uses. Verified byte-for-byte identical to
running the same crop through the batched path, so a hand-drawn box's
embedding is guaranteed comparable to every other embedding in the database
rather than a second, potentially drifting implementation.

Not adapted from vars-gridview; new here.

---

## 0.9.0 — `html` folded into `export`, `backfill-sharpness` removed

`mbariml html` became `mbariml export html`, joining `export voc`/`yolo`/`id`
— one step for "produce some downstream output from curated data" instead of
two.

`backfill-sharpness` was removed. It existed to compute sharpness scores for
databases created before ingest did so automatically; every write path has
computed a real Laplacian-variance blur score since 0.7.0, so it no longer
had a database to migrate.

---

## 0.8.0 — `export` group, YOLO export, `stats`

The flat `export-voc` and `export-ids` commands became `mbariml export voc`
and `mbariml export id`, alongside a new `mbariml export yolo` (YOLO-format
label files + `names.txt`) — one downstream annotation format per subcommand,
now that there were three.

`export voc`/`export yolo` also each write `image_manifest.csv` plus a
standalone, stdlib-only `copy_images.py`, so the matching source images can
be pulled down later (e.g. to a laptop's Desktop) without walking the
mission's nested directory structure by hand.

New `mbariml stats`: label counts, boxes-per-image summary statistics, and an
optional image × label count matrix CSV for ecological analysis.

---

## 0.7.0 — clustering could take hours; DuckDB fsyncs per statement

Clustering could run for *hours* on a large database with no visible
progress. The clustering math was never the problem: `evoc.fit_predict()`
has its own JIT-compiled approximate nearest-neighbor search and clusters
50,000 embeddings in ~2.6 seconds, scaling roughly linearly — so DuckDB's
VSS/HNSW extension would not have helped, as there's no repeated
similarity-search query for an index to accelerate. The real cost was writing
results back with one `UPDATE ... WHERE id = ?` per row against the *indexed*
`new_label` column. Measured at 100,000 rows: 38.6 seconds via the per-row
pattern (still trending worse) versus ~6 seconds via a staged bulk
`UPDATE ... FROM` (`mbariml.db.bulk_update`).

Chasing that down surfaced something more fundamental: **DuckDB's Python
driver commits (and fsyncs to disk) after every individual statement** by
default when writing to a file-backed database, even inside a single
`executemany()` call. Measured: an identical 2000-row INSERT took 11.46s
without an explicit transaction and 0.82s wrapped in one — a ~14× difference
from transaction-wrapping alone. `mbariml.db.fast_executemany` now wraps
every bulk write in the pipeline.

---

## 0.5.0 / 0.6.0 — embedding was slow, and got slower the longer it ran

On a real run against 327,045 ROIs on a Mac Studio M3 Ultra with a confirmed
MPS device, throughput was still crawling after an hour. Three compounding
causes, found by isolating and timing each stage rather than guessing:

1. ROIs were embedded one at a time (decode, preprocess, transfer to GPU,
   forward pass, transfer back, single-row DB write, repeat) — fixed by
   batching (`--batch-size`, default 32).
2. Decode/preprocess (JPEG decode, resize, normalize) is CPU-bound work that
   ran in a single-threaded Python loop, pinning one core while dozens sat
   idle — fixed by parallelizing across a thread pool (`--decode-workers`,
   default up to 16 cores).
3. **The dominant bottleneck**: each batch's embeddings were written with
   their own `UPDATE ... WHERE id = ?` executemany call. Model throughput was
   a rock-stable ~80 items/sec, but per-batch DB write time grew from ~1s to
   ~15s over just 45 batches and kept climbing. Fixed by staging embeddings
   into a temp table and applying them with a single `UPDATE ... FROM` every
   `--flush-size` rows (default 2000). Verified: a run that degraded from 45
   it/s to 6.5 it/s (still falling) over 3000 ROIs became a flat ~70–75 it/s
   for the same 3000 ROIs, with no degradation at all.

An earlier attempt to fix the degradation with periodic
`torch.mps.empty_cache()` calls was tested and found to have no effect — the
cause was never GPU memory — and was removed once the real cause was
isolated. See the README's "Embeddings (DINOv3)" section for the full
numbers, including why an MLX port was investigated and not adopted.

The embedding backbone also switched from DINOv2 to DINOv3 for accuracy.
Preprocessing switched from hand-picked constants (a fixed 518×518 resize
plus CLIP's mean/std, regardless of which backbone was loaded) to
`timm.data.resolve_data_config`, which builds the exact pipeline for whatever
model is actually loaded.

---

## Earlier — replacing the original numbered scripts

**Image inference wrote a different schema than every other step**, missing
`roi_index`, `roi` (the crop blob), `embedding`, and `new_label`. That meant
`review`, `cluster`, `refine`, `export voc`, and `remap-labels` all failed
outright against its output — only the HTML gallery and `query` happened to
work. Fixed by having it write the same curation schema as everything else,
cropping each ROI directly from Ultralytics' already-loaded image rather than
re-reading files. While fixing it, a related gap surfaced: the HTML gallery
picked its label column (`new_label` vs raw `label`) once per *database*
based on whether the column existed — but every database has a `new_label`
column now, so a freshly-ingested, not-yet-curated database showed "None" as
every caption instead of the model's actual prediction. Fixed to fall back
per *row* (`COALESCE(new_label, label)`).

**"Code seemed to run, but no results saved, no db generated."** The original
`9_inference.py` buffered every detection row from every batch in memory and
wrote them in a single `executemany()` call *after the entire run finished*,
outside any try/except. YOLO would visibly process every image and even save
annotated copies, but if anything went wrong in that one final insert — or
the process was interrupted before reaching it — nothing ever reached the
database. Rows are now written after every batch, so progress is durable as
the run proceeds. Alongside that:

- bad model paths and input directories raise immediately with a clear
  message instead of failing silently or deep inside Ultralytics;
- `--device` defaults to `auto` (it was hardcoded to `mps`, which errors or
  silently produces nothing on a machine without Apple Silicon);
- the database connection is always closed via a context manager, which
  DuckDB requires to guarantee writes are flushed;
- every run ends with an explicit summary — images processed, rows written,
  and where — so "nothing happened" is impossible to miss.

**Cross-dive image collision (VOC export, HTML gallery).** Both grouped
detections by *bare filename* and reconstructed each path as
`image_dir / image_name`. For a mission with nested per-dive subdirectories,
two images sharing a filename (`dive01/img_0001.jpg` and
`dive02/img_0001.jpg`) collided into one key, and both were silently mapped
onto whichever flat path happened to exist — merging detections from
different dives onto the wrong image. Fixed by grouping on the full
`image_path` recorded at ingest (which is also why these commands no longer
need a separate `image_dir` argument) and disambiguating output filenames
with their parent directory name.

**Other real bugs fixed along the way:**

- `requirements.txt` contained a dump of raw `import` statements copied from
  the GUI script (e.g. `from PySide6.QtCore import Qt`), not package names —
  `pip install -r requirements.txt` would have failed outright, silently
  leaving `duckdb`/`evoc` uninstalled.
- Clustering's `--limit` ran `DELETE FROM predictions WHERE rowid NOT IN
  (...)` — passing `--limit` for a quick test **permanently deleted** every
  row beyond N. It now only limits what's read.
- Refine needed the original full-frame images to build review grids, but its
  CLI never exposed an `--image-dir` option — it hardcoded `Path(".")`, so
  every ROI silently failed to render unless you happened to run it from
  inside the image directory. It now reads the ROI crop already stored in the
  database, removing the need for that argument entirely.
- The GUI's label filter was interpolated directly into SQL and broke on
  labels containing a quote; it's now parameterized. Its database connection
  is closed on exit too.
- Hardcoded `device="mps"` is now resolved against actual hardware
  (`mbariml.yolo_utils.resolve_device`), with a clear error if you explicitly
  request a device that isn't available.
- Exceptions were caught and printed as a single line, discarding the
  traceback (`print(f"Error ...: {e}")`). Everything goes through `logging`
  now, with `logger.exception(...)` for unexpected failures.
- The review GUI's "Sort by Sharpness" sorted by a column hardcoded to `0.0`
  for every row — a no-op. Ingest now computes a real per-ROI blur score.
  While reworking that screen, labeling and deleting were changed to update
  only the affected thumbnails instead of rebuilding the entire
  ~500-thumbnail page on every action.
- `mbariml run`'s internal calls to each command's function bypass Click,
  which normally resolves `typer.Option(...)` defaults to real values, so
  every non-required parameter must be passed explicitly or the raw sentinel
  object leaks through and is treated as truthy. Adding `--force` to
  `mbariml embed` without updating `run`'s call site would have made every
  `mbariml run` silently re-embed the entire database on every invocation;
  caught before it shipped.
- A taxa-by-image CSV export interpolated image filenames into SQL while
  escaping only the column alias, not the string literal — any filename
  containing a single quote broke the query with a syntax error.
- `remap-labels` applied each rename as its own sequential UPDATE, so a
  changes file that swapped two labels (`A,B` then `B,A`) renamed every A to
  B and then every B — including the just-renamed As — back to A, silently
  collapsing both into one label. Every pair is now applied in one pass
  against the original state.

**Structure**: shared logic (DB schema/connection handling, image directory
scanning, YOLO model loading and device selection) lives in `src/mbariml/`
instead of being copy-pasted across each numbered script; each command's
implementation is in `src/mbariml/steps/`. `8_query.py` was a notebook-style
script with a hardcoded absolute database path and an uncommented query that
nulled out every label — it's now a small, safe, reusable
`mbariml query DB_PATH "SELECT ..."`.

The original numbered scripts (`1_generate_detections.py`, etc.) have been
removed in favor of the `mbariml` CLI.
