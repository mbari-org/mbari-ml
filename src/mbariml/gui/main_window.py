"""Main window for the interactive ROI review/labeling GUI (``mbariml review``).

Orchestrates the pieces adapted from MBARI vars-gridview (mosaic rendering,
threaded tile loading, selection/keyboard-nav, the pyqtgraph-based detail
view -- see ``THIRD_PARTY_NOTICES.md``) together with mbariml's own
DuckDB-native services (``query_service``, ``roi_service``,
``annotation_service``). vars-gridview splits this responsibility across
``ui/MainWindow.py`` (window chrome) and ``ui/mosaic/image_mosaic.py``
(mosaic manager) because it also has to juggle VARS session/login state,
video-sequence prefetching, and knowledgebase dialogs; none of that exists
here, so it's one class.

Preserves every feature of the previous (synchronous, no-cache) revision of
this GUI: label filter, sort by label/name/sharpness, a relabel box (free
text, or pick from a dropdown of labels already in use), delete-with-
confirmation, right-click similarity sort, full-image preview with
selection boxes, and page navigation. What's new: threaded/bounded-
concurrency ROI decoding, a bounded LRU cache for full-image previews,
diff-based grid re-layout instead of full rebuilds on every page/sort
change, a tile zoom slider, a "verified" flag (with a Verify button and
"hide verified"/"hide unverified" display filters), a display-only colour
correction toggle (see ``mbariml.gui.colour``), arrow-key tile navigation with Shift/Ctrl
range selection, wheel-zoom/drag-pan on the full-image panel, and
draggable/resizable bounding boxes for every detection on the shown image
(not just the current mosaic page's rows -- other detections on the same
source frame may be sorted onto a different page). Also new: an "Add New
ROI" tool for detections YOLO missed entirely -- click the green button,
drag a box on the full-image panel, type a label, and repeat for as many
boxes as needed before clicking the button again (or pressing Esc) to stop.
See ``_DrawableViewBox`` in ``detail_view.py`` for the drawing mechanics and
``_on_new_box_drawn`` below for what happens on each finished box.

Optional, when SAM3 is set up (see ``mbariml.gui.sam3_service``): "Add ROI
with SAM3" -- click an object, SAM3 draws its box, pick the label in a popup
at the click -- and "Tighten Boxes (SAM3)" for the shown image (or "Tighten
with SAM3" on one box's right-click menu), previewed before anything is
written. Without SAM3 those controls are greyed out and nothing else changes.
Whenever a box is added or its geometry changes -- by hand or by SAM3 -- its
embedding and sharpness are recomputed from the new crop.
"""

from __future__ import annotations

from collections import Counter

from pathlib import Path
from threading import Event

from PySide6.QtCore import QEvent, QPoint, QThreadPool, Qt, QTimer, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QApplication,
    QCheckBox,
    QComboBox,
    QGraphicsView,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mbariml import db
from mbariml.gui import annotation_service, query_service, sam3_service
from mbariml.gui.combo_completion import complete_inline
from mbariml.gui.confidence_dialog import ConfidenceHiddenDialog, summarize as summarize_hidden
from mbariml.gui.detail_view import DetailView
from mbariml.gui.display_adjust import brightness_contrast
from mbariml.gui.mosaic_view import MosaicView, MosaicVisibilityFilters
from mbariml.gui.range_slider import RangeSlider
from mbariml.gui.rect_widget import RectWidget
from mbariml.gui.roi_loading_coordinator import MosaicRoiLoadingCoordinator
from mbariml.gui.roi_service import RoiService, crop_and_encode
from mbariml.gui.runnables import Worker
from mbariml.gui.sam3_popup import Sam3BoxPopup
from mbariml.gui.selection_coordinator import MosaicSelectionCoordinator, RubberBandSelector, SelectionModel
from mbariml.image_quality import compute_sharpness
from mbariml.logging_utils import get_logger
from mbariml.paths import ImageLocator
from mbariml.steps.embed import EMBEDDING_COLUMNS, embed_roi_bgr
from mbariml import video

logger = get_logger(__name__)

# 25%: a page of near-identical tiles (a fixed camera's sponge, every hour)
# fits on one screen to check at a glance, then Ctrl+A, V.
ZOOM_MIN, ZOOM_MAX, ZOOM_DEFAULT = 25, 200, 100  # percent

# Display-only brightness/contrast for the mosaic thumbnails. Brightness is an
# additive offset in 0-255 pixel units; contrast is a multiplier x100 (so 100
# is neutral, 250 is 2.5x). Applied per tile in RectWidget.getpic -- nothing
# stored is ever modified.
BRIGHTNESS_MIN, BRIGHTNESS_MAX, BRIGHTNESS_DEFAULT = -100, 100, 0
CONTRAST_MIN, CONTRAST_MAX, CONTRAST_DEFAULT = 25, 300, 100
# Re-rendering every loaded tile costs a small cv2 op plus a QPixmap
# conversion each, so a slider drag firing 30+ times a second would stutter
# on a full page. Coalesce to the last value after a short pause instead --
# short enough to still feel live.
DISPLAY_ADJUST_DEBOUNCE_MS = 70
# "Local contrast" (CLAHE clip limit, see mbariml.gui.colour), in steps of
# 0.5; 0 is off and the default. Re-decoding every tile is heavier than a
# brightness change, so slider movement is coalesced over a longer wait.
LOCAL_CONTRAST_MAX_STEPS = 6
LOCAL_CONTRAST_DEBOUNCE_MS = 200
ROI_LOAD_CONCURRENCY = 8
# With colour correction on, a tile costs a measurement of its whole source
# frame (~80 ms for a 6720x4480 JPEG): a 500-tile page from 500 frames was
# ~40 s of CPU, mostly for tiles never scrolled to. So only tiles within this
# many screen heights of the view are decoded; scrolling brings in the rest.
COLOUR_LOAD_MARGIN_SCREENS = 1
SCROLL_LOAD_DEBOUNCE_MS = 100

# Each pyqtgraph RectROI overlay (handles, region-changed wiring, a TextItem
# label) costs ~1-1.5ms to construct on the GUI thread -- fine for the tens
# of detections a typical frame has, but a frame with hundreds+ (a dense
# fish/coral count) would freeze the UI for a second or more if every one
# became a fully interactive overlay. Cap it, always keeping whichever
# detection(s) are currently active so the thing you clicked never
# disappears, and say so in the status bar rather than truncating silently.
MAX_DETAIL_BOXES = 200

# Dark palette for the whole window -- the default light Qt theme's bright
# white panels are genuinely hard on the eyes reviewing imagery in a dark
# room for long stretches. Applied once via self.setStyleSheet() in
# __init__, so it cascades to every child widget in the controls panel;
# per-widget stylesheets set elsewhere (the red Quit button, tile fills in
# RectWidget.paint()) still take precedence for their own widget, same as
# any CSS cascade. The mosaic QGraphicsView/QGraphicsScene background and
# the pyqtgraph detail view aren't styleable via Qt stylesheets -- see
# their own setBackground()/setBackgroundBrush() calls below.
_BG = "#1e1f22"  # window background
_PANEL = "#2b2d31"  # inputs/buttons
_PANEL_HOVER = "#35373c"
_PANEL_PRESSED = "#222327"
_BORDER = "#46484d"
_TEXT = "#e3e3e3"
_TEXT_DISABLED = "#6f7278"
_ACCENT = "#34a1eb"  # matches RectWidget.SELECTION_HIGHLIGHT_COLOR
_KEYLINE = "#ffffff"  # checkbox indicator outline -- see QCheckBox::indicator below
# Styling QCheckBox::indicator at all replaces the platform's native
# indicator, checkmark included, so the checked state draws its own. as_posix:
# Qt stylesheet url()s want forward slashes on every platform.
_CHECK_ICON = (Path(__file__).parent / "check.svg").as_posix()

DARK_STYLESHEET = f"""
    QWidget {{
        background-color: {_BG};
        color: {_TEXT};
        selection-background-color: {_ACCENT};
        selection-color: #ffffff;
    }}
    QMainWindow, QGraphicsView {{
        background-color: {_BG};
        border: none;
    }}
    QLabel {{
        background: transparent;
    }}
    QPushButton {{
        background-color: {_PANEL};
        border: 1px solid {_BORDER};
        border-radius: 4px;
        padding: 4px 10px;
    }}
    QPushButton:hover {{
        background-color: {_PANEL_HOVER};
    }}
    QPushButton:pressed {{
        background-color: {_PANEL_PRESSED};
    }}
    QPushButton:disabled {{
        color: {_TEXT_DISABLED};
        background-color: {_PANEL_PRESSED};
    }}
    QComboBox, QLineEdit, QSpinBox {{
        background-color: {_PANEL};
        border: 1px solid {_BORDER};
        border-radius: 4px;
        padding: 3px 6px;
    }}
    QComboBox:disabled, QLineEdit:disabled, QSpinBox:disabled {{
        color: {_TEXT_DISABLED};
    }}
    QComboBox QAbstractItemView {{
        background-color: {_PANEL};
        color: {_TEXT};
        selection-background-color: {_ACCENT};
        outline: none;
    }}
    QCheckBox {{
        background: transparent;
        spacing: 6px;
    }}
    /* A white keyline so an unchecked box doesn't vanish into the dark panel. */
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border: 1px solid {_KEYLINE};
        border-radius: 3px;
        background-color: {_PANEL};
    }}
    QCheckBox::indicator:hover {{
        background-color: {_PANEL_HOVER};
    }}
    QCheckBox::indicator:checked {{
        background-color: {_ACCENT};
        image: url("{_CHECK_ICON}");
    }}
    QCheckBox::indicator:disabled {{
        border-color: {_TEXT_DISABLED};
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {_BORDER};
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {_ACCENT};
        width: 14px;
        margin: -6px 0;
        border-radius: 7px;
    }}
    QMenu {{
        background-color: {_PANEL};
        color: {_TEXT};
        border: 1px solid {_BORDER};
    }}
    QMenu::item:selected {{
        background-color: {_ACCENT};
    }}
    QScrollBar:vertical, QScrollBar:horizontal {{
        background: {_BG};
        border: none;
    }}
    QScrollBar::handle {{
        background: {_PANEL_HOVER};
        border-radius: 4px;
    }}
    QMessageBox {{
        background-color: {_BG};
    }}
"""


def _frame_for_display(roi_service: RoiService, image_path: str, brightness: int, contrast: float,
                       generation: int, with_boxes: bool):
    """Worker body for the image view: the full frame as shown -- colour-
    corrected (with the whole frame's measurement) and brightness/contrast-
    adjusted, as vars-gridview's image view. Fringes and Sharpen are
    tile-scale and left out. Reading and correcting a large frame takes
    hundreds of ms, so it isn't done on the GUI thread. The frame
    ``fetch_full_image`` caches stays the original pixels (box edits re-crop
    from it); this returns a new array when anything is applied."""
    image = roi_service.fetch_full_image(image_path)
    if image is not None:
        image = brightness_contrast(roi_service.correct_for_display(image, image_path), brightness, contrast)
    return generation, image_path, image, with_boxes, (brightness, contrast)


def _wrap_without_widening(label: QLabel) -> None:
    """For a label whose text changes as you work (status line, counts).

    A plain QLabel asks for the width of its whole text. The status line
    reached ~140 characters ("1,315 animals, 435,686 boxes -- ..."), the
    controls panel grew to fit it, the grid beside it shrank from 644 to 396 px
    and reflowed -- so the grid jumped every time the status changed. Wrapping,
    and ignoring the text's width when the panel is sized, keeps the grid still.
    """
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)


class MainWindow(QMainWindow):
    def __init__(
        self, database_path: str, label: str | None = None, page_size: int = 500, sam3_model: str | None = None,
        box_list: str | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("ROI Labeling App")
        self.setGeometry(100, 100, 2400, 1400)
        self.setStyleSheet(DARK_STYLESHEET)

        # mbariml.db.init_curation_db() is a context manager (guarantees the
        # DuckDB connection is flushed/closed) but this window needs a
        # connection that lives as long as it does; enter it manually and
        # exit in closeEvent() rather than bypassing it with a raw
        # duckdb.connect(). Deliberately init_curation_db(), not the plain
        # db.connect() an earlier revision used: every *pipeline* step reads
        # a database that some earlier step already created (and therefore
        # already schema-migrated), but `review` is often the very first
        # thing pointed at a database in this session -- e.g. right after
        # `detect`/`infer-images` on an older mbariml version, or reopening
        # a database from before a column (like `verified`) existed. Plain
        # connect() only opens the file; it never runs CURATION_SCHEMA_SQL's
        # ALTER TABLE ADD COLUMN IF NOT EXISTS migrations, so a column added
        # after that database was created would 500 on the first query
        # referencing it -- confirmed directly: exactly this "Referenced
        # column 'verified' not found" error against a real pre-existing
        # database.
        self._database_path = database_path
        self._db_ctx = db.init_curation_db(database_path)
        self.conn = self._db_ctx.__enter__()
        self._roi_service = RoiService(locator=ImageLocator(database_path))

        self.label_filter = label
        self.page_size = page_size
        self.current_page = 0
        self._total_rows = 0  # updated by every load_page() -- see _fetch_page_worker
        self._verified_count = 0  # updated by every load_page() and verify/label/delete action
        self._unverified_count = 0
        self.sort_option = query_service.DEFAULT_SORT_OPTION
        self._stacked_sort_item: str | None = None  # the Sort... dialog's entry in the dropdown
        # A precomputed ranking paged instead of SQL ORDER BY: a similarity
        # search (similarity_reference = the clicked ROI) or the "Outliers in
        # label" sort (similarity_reference None) -- see load_page.
        self.similarity_order: list[int] | None = None
        self.similarity_reference: int | None = None
        self._similarity_in_list = False  # the ranking covers just the open list
        self._outlier_generation = 0
        # "By animal" sort: the ranking is one representative ROI per fixture
        # (`mbariml fixtures`), keyed here by that ROI. Opening an animal pages
        # its boxes instead (_animal_open), until Back/Escape.
        self._animals: dict[int, query_service.AnimalInfo] | None = None
        self._animal_open: query_service.AnimalInfo | None = None
        self._animal_list_page = 0
        self._animal_generation = 0
        # Open List / `review --list`: boxes from a CSV, each tile showing
        # the list's note (e.g. a suggested label). Opens in file order
        # ("List order"); the other sorts reorder just the listed boxes until
        # Close List, which brings back the sort from before the list.
        self._box_list: list[int] | None = None
        self._box_list_notes: dict[int, str] = {}
        self._box_list_name = ""
        self._sort_before_list = self.sort_option
        # Denominator for the status bar's "ranked M of T": how many ROIs
        # matched the search's filters at all, including any that had to be
        # skipped for want of an embedding. See count_similarity_pool.
        self.similarity_pool_total: int | None = None
        self.hide_verified = False
        self.hide_unverified = False
        # Built on first use of "Color-correct display" -- see
        # _on_colour_correct_toggled. Kept after it's turned off so turning it
        # back on reuses every measurement already made.
        self._colour_corrector = None
        self._local_contrast = 0.0  # CLAHE clip on the colour-corrected display; 0 = off
        self._white_pick_active = False
        # The confidence range shown, both ends inclusive; 0.0-1.0 = no
        # filter (every value passes, NULL included). Applied at the query
        # level everywhere label_filter/exclude_verified are -- see
        # query_service._confidence_conditions.
        self.min_confidence: float = 0.0
        self.max_confidence: float = 1.0
        # (class, total, hidden) per class for the range above, from the last
        # page load -- see query_service.count_hidden_by_confidence. Empty
        # while the range is the full 0-1.
        self._confidence_hidden: list[tuple[str, int, int]] = []
        self._zoom_percent = ZOOM_DEFAULT
        self._brightness = BRIGHTNESS_DEFAULT
        self._contrast_percent = CONTRAST_DEFAULT
        self._sharpen = False

        self._rect_widgets: list[RectWidget] = []
        self._n_columns = 0
        # The widgets actually laid out in the grid as of the last
        # render_mosaic() call -- may be a subset of _rect_widgets when
        # "Hide verified" is on. Keyboard navigation must use this, not
        # _rect_widgets, or its index arithmetic (paired with _n_columns,
        # itself computed from this same set) disagrees with what's
        # actually on screen -- see MosaicSelectionCoordinator's
        # visible_widgets_getter.
        self._visible_widgets: list[RectWidget] = []
        # Tiles of this page not decoded yet: hidden ones wait until shown (_load_shown_tiles).
        self._unloaded_tiles: set[RectWidget] = set()
        self._page_load_generation = 0
        self._roi_loading_cancel_event = Event()

        # QRunnable (unlike QObject) isn't kept alive by parent-child
        # ownership once handed to QThreadPool -- with nothing else
        # referencing a dispatched Worker, CPython can garbage-collect it
        # (and its `signals` QObject) while the pool is still running it on
        # another thread, which crashes (this was an actual segfault hit
        # during testing). Every Worker dispatched from this window is kept
        # here until it finishes -- see _start_worker/_forget_worker.
        self._workers: list[Worker] = []
        # GPU models (DINOv3 embeddings for new/edited boxes, SAM3) run on
        # their own one-thread pool: one job at a time -- PyTorch makes no
        # promise that two threads can share one MPS device safely -- and
        # never tying up the global pool's threads, which thumbnail and page
        # loads need, while a model loads (several seconds) or a queue drains.
        self._gpu_pool = QThreadPool(self)
        self._gpu_pool.setMaxThreadCount(1)
        self._closing = False

        # Full-image detail view state: every detection on the currently
        # shown image (not just this page's rows -- see fetch_rois_for_image),
        # plus which one is highlighted when it isn't also a loaded grid tile.
        self._current_detail_image_path: str | None = None
        # The image view loads frames on a worker (_frame_for_display): the
        # frame being loaded, a counter that drops overtaken loads, and the
        # brightness/contrast the shown frame was rendered with.
        self._detail_loading_path: str | None = None
        self._detail_generation = 0
        self._detail_shown_bc: tuple[int, float] | None = None
        self._frame_rois: list[query_service.FrameRoi] = []
        self._frame_roi_total: int = 0
        self._detail_only_active_roi_index: int | None = None

        # "Add New ROI" tool state -- see _on_add_new_toggled/_on_new_box_drawn.
        self._add_new_active = False
        self._last_new_label: str | None = None  # the label popup starts on it

        # Optional SAM3 (see mbariml.gui.sam3_service). _sam3_unavailable is
        # the reason it can't be used (shown as the controls' tooltip), or
        # None; the model itself loads on first use, off the GUI thread.
        sam3_path = sam3_service.resolve_model_path(sam3_model)
        self._sam3_unavailable = sam3_service.unavailable(sam3_path)
        self._sam3 = sam3_service.Sam3(sam3_path) if self._sam3_unavailable is None else None
        self._sam3_add_active = False
        # Request numbers, bumped by each new click / tighten (and by leaving
        # the mode, an error, or closing): see the "SAM3 (optional)" section.
        self._sam3_point_request = 0
        self._sam3_tighten_request = 0
        self._sam3_popup: Sam3BoxPopup | None = None

        # roi_index -> generation of its latest embedding request: a box
        # dragged twice in quick succession starts two workers, and the older
        # result must not overwrite the newer one if it happens to land last.
        self._embed_generation: dict[int, int] = {}
        # Models a new or edited box is embedded with: DINOv3 always, and
        # BioCLIP-2 too once the database has its column (`mbariml embed
        # --model bioclip2`), so similarity search can find the box.
        self._embed_models = ["dinov3"] + (["bioclip2"] if db.has_column(self.conn, "bioclip_embedding") else [])
        # (message, message once done, ROIs still embedding) -- see _show_embedding_status.
        self._embed_status: tuple[str, str, set[int]] | None = None

        self._display_adjust_timer = QTimer(self)
        self._display_adjust_timer.setSingleShot(True)
        self._display_adjust_timer.timeout.connect(self._apply_display_adjustment)
        self._local_contrast_timer = QTimer(self)
        self._local_contrast_timer.setSingleShot(True)
        self._local_contrast_timer.timeout.connect(self._apply_local_contrast)

        self.graphics_view = QGraphicsView()
        self.graphics_view.installEventFilter(self)
        self._scroll_load_timer = QTimer(self)
        self._scroll_load_timer.setSingleShot(True)
        self._scroll_load_timer.timeout.connect(self._load_shown_tiles)
        self.graphics_view.verticalScrollBar().valueChanged.connect(
            lambda _value: self._scroll_load_timer.start(SCROLL_LOAD_DEBOUNCE_MS)
        )
        self._mosaic_view = MosaicView(self.graphics_view)

        self.selection_model = SelectionModel(parent=self)
        self.selection_model.selection_changed.connect(self._on_selection_changed)
        self._selection = MosaicSelectionCoordinator(
            parent=self,
            selection_model=self.selection_model,
            mosaic_view=self._mosaic_view,
            all_widgets_getter=lambda: self._rect_widgets,
            visible_widgets_getter=lambda: self._visible_widgets,
        )
        self._rubber_band = RubberBandSelector(
            parent=self,
            graphics_view=self.graphics_view,
            selection_model=self.selection_model,
            visible_widgets_getter=lambda: self._visible_widgets,
        )

        self._roi_loading = MosaicRoiLoadingCoordinator(parent=self, max_concurrency=ROI_LOAD_CONCURRENCY)
        self._roi_loading.progress.connect(self._on_roi_loading_progress)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.graphics_view, stretch=3)

        right_layout = QVBoxLayout()
        right_layout.addWidget(self._create_full_image_view(), stretch=2)
        right_layout.addWidget(self._create_controls(), stretch=1)
        right_container = QWidget()
        right_container.setLayout(right_layout)
        main_layout.addWidget(right_container, stretch=2)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        self._install_shortcuts()
        self._refresh_known_labels()
        if box_list:
            self.open_box_list(box_list)
        else:
            self.load_page()

    # -- Lifecycle ----------------------------------------------------------

    def closeEvent(self, event) -> None:
        """Stop pending background loads and flush/close the DuckDB connection."""
        self._closing = True  # results still in flight are ignored from here on
        self._sam3_point_request += 1
        self._sam3_tighten_request += 1
        self._gpu_pool.clear()  # drop queued GPU jobs; a running one finishes on its own
        if self._sam3_popup is not None:
            self._sam3_popup.close()
        self._roi_loading_cancel_event.set()
        self._roi_loading.cancel_pending()
        try:
            self._db_ctx.__exit__(None, None, None)
        except Exception:
            logger.exception("Error closing database connection")
        super().closeEvent(event)

    def _install_shortcuts(self) -> None:
        """Delete removes the selection (with confirmation); Escape stops
        "Add New ROI" or "Add ROI with SAM3" mode if one is active, otherwise clears the selection; V
        verifies the selection, Shift+V unverifies it; Ctrl+A selects every
        tile shown on the page (in a text field it still selects the text);
        arrow keys navigate/extend the selection (handled in eventFilter)."""
        QShortcut(QKeySequence(QKeySequence.StandardKey.SelectAll), self, activated=self.select_all_on_page)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected_rois)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._on_escape_pressed)
        QShortcut(QKeySequence(Qt.Key.Key_V), self, activated=self.verify_selected)
        QShortcut(QKeySequence("Shift+V"), self, activated=self.unverify_selected)

    def _on_escape_pressed(self) -> None:
        if self._add_new_active:
            self.add_new_button.setChecked(False)  # triggers _on_add_new_toggled(False)
        elif self._sam3_add_active:
            self.sam3_add_button.setChecked(False)  # triggers _on_sam3_add_toggled(False)
        elif self._white_pick_active:
            self.white_pick_button.setChecked(False)  # triggers _on_white_pick_toggled(False)
        elif self._box_list is not None and not self.selection_model.selected:
            self.close_box_list()
        elif self._animal_open is not None and not self.selection_model.selected:
            self._close_animal()
        else:
            self.unselect_all()

    def eventFilter(self, source, event) -> bool:  # noqa: N802
        # getattr: the graphics view's events reach this filter before the
        # controls panel (and so label_combo) is built.
        label_combo = getattr(self, "label_combo", None)
        if label_combo is not None and source is label_combo.lineEdit() and event.type() == QEvent.Type.FocusIn:
            # Deferred: a click's own mouse press would otherwise undo the selection.
            QTimer.singleShot(0, source.selectAll)
        if source is self.graphics_view and event.type() == QEvent.Type.Resize:
            self.render_mosaic()
        if source is self.graphics_view and event.type() == QEvent.Type.KeyPress:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if self._selection.select_relative(
                key=event.key(),
                columns=self._n_columns,
                activate_callback=lambda w: self._on_rect_clicked(w, None),
                shift=shift,
            ):
                return True  # consume so QGraphicsView doesn't also auto-scroll
        return super().eventFilter(source, event)

    # -- Controls panel -------------------------------------------------------

    def _create_full_image_view(self) -> QWidget:
        self._detail_view = DetailView(self)
        return self._detail_view

    def _create_controls(self) -> QWidget:
        controls_layout = QVBoxLayout()

        add_new_layout = QHBoxLayout()
        self.add_new_button = QPushButton("+ Add New ROI")
        self.add_new_button.setCheckable(True)
        self.add_new_button.setStyleSheet(
            "QPushButton { background-color: #2fa84f; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #36bd59; }"
            "QPushButton:checked { background-color: #1f7a38; }"
        )
        self.add_new_button.toggled.connect(self._on_add_new_toggled)
        self.sam3_add_button = QPushButton("+ Add ROI with SAM3")
        self.sam3_add_button.setCheckable(True)
        self.sam3_add_button.setStyleSheet(
            "QPushButton { background-color: #1f8a9e; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #26a0b7; }"
            "QPushButton:checked { background-color: #155f6d; }"
            f"QPushButton:disabled {{ background-color: {_PANEL}; color: {_TEXT_DISABLED}; }}"
        )
        self.sam3_add_button.toggled.connect(self._on_sam3_add_toggled)
        self.sam3_tighten_button = QPushButton("Tighten Boxes (SAM3)")
        self.sam3_tighten_button.clicked.connect(self._on_tighten_image_clicked)
        for button in (self.add_new_button, self.sam3_add_button, self.sam3_tighten_button):
            # Sized to their text, not stretched across the whole panel.
            button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
            add_new_layout.addWidget(button)
        add_new_layout.addStretch(1)
        self._set_sam3_controls_enabled(self._sam3_unavailable)
        controls_layout.addLayout(add_new_layout)
        add_help = QLabel(
            "Missed a detection? Add New ROI: drag a box on the image panel above, then type its label. "
            "Add ROI with SAM3: click the object, Tab to pick the box size, type its label, Enter. "
            "Both stay on for more boxes until clicked again (or Esc). "
            "Tighten Boxes refits every box on the shown image; you preview them first."
        )
        add_help.setWordWrap(True)
        controls_layout.addWidget(add_help)

        sort_layout = QHBoxLayout()
        sort_layout.addWidget(QLabel("Sort by:"))
        self.sort_dropdown = QComboBox()
        self.sort_dropdown.addItems(
            [*query_service.SORT_COLUMNS, query_service.OUTLIER_SORT_OPTION, query_service.ANIMAL_SORT_OPTION]
        )
        self.sort_dropdown.setCurrentText(self.sort_option)
        self.sort_dropdown.currentTextChanged.connect(self._on_sort_changed)
        sort_layout.addWidget(self.sort_dropdown)
        sort_dialog_button = QPushButton("Sort...")
        sort_dialog_button.setToolTip(
            "Stack sort keys: sort by one, then break its ties by the next -- e.g. New Label, then "
            "Sharpness, for each label's sharpest crops first. The stack is added to Sort by."
        )
        sort_dialog_button.clicked.connect(self._on_sort_dialog_clicked)
        sort_layout.addWidget(sort_dialog_button)
        self.clear_similarity_button = QPushButton("Clear Similarity Sort")
        self.clear_similarity_button.setEnabled(False)
        self.clear_similarity_button.clicked.connect(self._on_clear_similarity_sort)
        sort_layout.addWidget(self.clear_similarity_button)
        self.open_list_button = QPushButton("Open List...")
        self.open_list_button.setToolTip(
            "Show the boxes listed in a CSV (a roi_index column; a 'suggested' or 'note' column is shown on each "
            "tile) -- e.g. an anomaly list. Sort by then sorts within the list; Close List returns to the sort."
        )
        self.open_list_button.clicked.connect(self._on_open_list_clicked)
        sort_layout.addWidget(self.open_list_button)
        controls_layout.addLayout(sort_layout)
        controls_layout.addWidget(QLabel("Right-click an ROI to rank every ROI in the database by similarity to it (all pages, not just this one)."))

        controls_layout.addWidget(
            QLabel("Tile/box captions show both labels: bold = curated, plain = original YOLO class.")
        )

        controls_layout.addWidget(QLabel("Search (filters the grid to matching ROIs):"))
        search_layout = QHBoxLayout()
        self.search_combo = QComboBox()
        self.search_combo.setEditable(True)
        self.search_combo.setPlaceholderText("Type or select a concept, or ROI numbers (#354378)... (Enter to search)")
        # Same reasoning as label_combo below: only _refresh_known_labels()
        # should change this list.
        self.search_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.search_combo.setCurrentText(self.label_filter or "")
        self.search_combo.lineEdit().returnPressed.connect(self._on_search)
        complete_inline(self.search_combo)
        # activated (not currentTextChanged) fires only when an item is
        # actually picked from the popup list, not on every keystroke while
        # typing -- typing shouldn't reload the whole grid character by
        # character.
        self.search_combo.activated.connect(lambda _index: self._on_search())
        search_layout.addWidget(self.search_combo)
        search_button = QPushButton("Search")
        search_button.clicked.connect(self._on_search)
        search_layout.addWidget(search_button)
        self.clear_search_button = QPushButton("Clear Search")
        self.clear_search_button.setEnabled(bool(self.label_filter))
        self.clear_search_button.clicked.connect(self._on_clear_search)
        search_layout.addWidget(self.clear_search_button)
        controls_layout.addLayout(search_layout)

        zoom_layout = QHBoxLayout()
        zoom_layout.addWidget(QLabel("Tile size:"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setMinimum(ZOOM_MIN)
        self.zoom_slider.setMaximum(ZOOM_MAX)
        self.zoom_slider.setValue(ZOOM_DEFAULT)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider)
        controls_layout.addLayout(zoom_layout)

        # Brightness/contrast for the ROI grid -- faint or low-contrast
        # animals against sediment are much easier to pick out with these
        # than at native exposure. View-only, like the tile-size slider.
        brightness_layout = QHBoxLayout()
        self.brightness_label = QLabel("Brightness:   0")
        brightness_layout.addWidget(self.brightness_label)
        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setMinimum(BRIGHTNESS_MIN)
        self.brightness_slider.setMaximum(BRIGHTNESS_MAX)
        self.brightness_slider.setValue(BRIGHTNESS_DEFAULT)
        self.brightness_slider.valueChanged.connect(self._on_brightness_changed)
        brightness_layout.addWidget(self.brightness_slider)
        controls_layout.addLayout(brightness_layout)

        contrast_layout = QHBoxLayout()
        self.contrast_label = QLabel("Contrast: 1.00x")
        contrast_layout.addWidget(self.contrast_label)
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setMinimum(CONTRAST_MIN)
        self.contrast_slider.setMaximum(CONTRAST_MAX)
        self.contrast_slider.setValue(CONTRAST_DEFAULT)
        self.contrast_slider.valueChanged.connect(self._on_contrast_changed)
        contrast_layout.addWidget(self.contrast_slider)
        self.sharpen_box = QCheckBox("Sharpen")
        self.sharpen_box.setToolTip(
            "Crisp up the tiles' edges (unsharp mask, scaled to how much each crop is "
            "enlarged). Helps soft legs and texture; can't fix motion blur, and adds "
            "grain to very dark crops. Display only."
        )
        self.sharpen_box.toggled.connect(self._on_sharpen_toggled)
        contrast_layout.addWidget(self.sharpen_box)
        self.fringes_box = QCheckBox("Fix colour fringes")
        self.fringes_box.setToolTip(
            "Shift each tile's red and blue back onto green where they've separated into "
            "rainbow edges (measured on each crop). Narrows the rainbow smear on moving "
            "animals rather than removing it. Display only."
        )
        self.fringes_box.toggled.connect(self._on_fringes_toggled)
        contrast_layout.addWidget(self.fringes_box)
        reset_display_button = QPushButton("Reset")
        reset_display_button.setToolTip(
            "Return brightness and contrast to neutral, and turn Sharpen and Fix colour fringes off."
        )
        reset_display_button.clicked.connect(self._reset_display_adjustment)
        contrast_layout.addWidget(reset_display_button)
        controls_layout.addLayout(contrast_layout)
        self.colour_correct_box = QCheckBox("Color-correct display")
        self.colour_correct_box.setToolTip(
            "Remove the water's colour cast and restore contrast and colour in what you see "
            "(tiles and the image), measured on each whole image so a tile keeps its own "
            "colour. Display only: labels, boxes and embeddings use the original pixels."
        )
        self.colour_correct_box.toggled.connect(self._on_colour_correct_toggled)
        colour_layout = QHBoxLayout()
        colour_layout.addWidget(self.colour_correct_box)
        self.local_contrast_label = QLabel("Local contrast: off")
        colour_layout.addWidget(self.local_contrast_label)
        self.local_contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.local_contrast_slider.setRange(0, LOCAL_CONTRAST_MAX_STEPS)
        self.local_contrast_slider.setValue(0)
        self.local_contrast_slider.setToolTip(
            "CLAHE on the colour-corrected display: brings out faint, low-contrast "
            "objects, at the cost of grain and a harsher look. Off by default."
        )
        self.local_contrast_slider.valueChanged.connect(self._on_local_contrast_changed)
        colour_layout.addWidget(self.local_contrast_slider)
        self.white_pick_button = QPushButton("Pick White")
        self.white_pick_button.setCheckable(True)
        self.white_pick_button.setToolTip(
            "Click something you know is white or grey (sand, a sponge, a calibration "
            "target) on the image panel: every frame from the same video -- or, for "
            "stills, the same folder -- is then balanced so that it's neutral."
        )
        self.white_pick_button.toggled.connect(self._on_white_pick_toggled)
        colour_layout.addWidget(self.white_pick_button)
        self.white_clear_button = QPushButton("Auto White")
        self.white_clear_button.setToolTip(
            "Forget the picked white for this image's video or folder and go back "
            "to the automatic estimate."
        )
        self.white_clear_button.clicked.connect(self._on_white_clear_clicked)
        colour_layout.addWidget(self.white_clear_button)
        for widget in (self.local_contrast_label, self.local_contrast_slider,
                       self.white_pick_button, self.white_clear_button):
            widget.setEnabled(False)  # until "Color-correct display" is on
        controls_layout.addLayout(colour_layout)
        controls_layout.addWidget(
            QLabel("View-only: brightens/stretches/sharpens the ROI thumbnails to help spot faint "
                   "animals. Never changes stored data.")
        )

        confidence_layout = QHBoxLayout()
        self.confidence_label = QLabel(self._confidence_text(0, 100))
        confidence_layout.addWidget(self.confidence_label)
        self.confidence_slider = RangeSlider(0, 100)  # 0-100 -> 0.00-1.00
        self.confidence_slider.valuesChanged.connect(self._on_confidence_slider_moved)
        confidence_layout.addWidget(self.confidence_slider)
        show_confidence_button = QPushButton("Show")
        show_confidence_button.clicked.connect(self._on_confidence_filter_clicked)
        confidence_layout.addWidget(show_confidence_button)
        controls_layout.addLayout(confidence_layout)
        controls_layout.addWidget(
            QLabel("View-only: shows only ROIs whose YOLO detection confidence is in this range (drag either "
                   "end, then Show). Never changes stored data.")
        )
        confidence_hidden_layout = QHBoxLayout()
        self.confidence_hidden_label = QLabel("")
        _wrap_without_widening(self.confidence_hidden_label)
        confidence_hidden_layout.addWidget(self.confidence_hidden_label, 1)
        self.confidence_details_button = QPushButton("Details...")
        self.confidence_details_button.setToolTip("How many ROIs of each class the confidence range hides.")
        self.confidence_details_button.setEnabled(False)
        self.confidence_details_button.clicked.connect(self._on_confidence_details_clicked)
        confidence_hidden_layout.addWidget(self.confidence_details_button)
        controls_layout.addLayout(confidence_hidden_layout)

        visibility_layout = QHBoxLayout()
        verify_button = QPushButton("Verify (V)")
        verify_button.clicked.connect(self.verify_selected)
        visibility_layout.addWidget(verify_button)
        unverify_button = QPushButton("Unverify (Shift+V)")
        unverify_button.clicked.connect(self.unverify_selected)
        visibility_layout.addWidget(unverify_button)
        self.hide_verified_box = QCheckBox("Hide verified")
        self.hide_verified_box.toggled.connect(self._on_hide_verified_toggled)
        visibility_layout.addWidget(self.hide_verified_box)
        self.hide_unverified_box = QCheckBox("Hide unverified")
        self.hide_unverified_box.toggled.connect(self._on_hide_unverified_toggled)
        visibility_layout.addWidget(self.hide_unverified_box)
        controls_layout.addLayout(visibility_layout)

        controls_layout.addWidget(QLabel("Relabel selected (type a new label, or pick an existing one):"))
        label_editor_layout = QHBoxLayout()
        self.label_combo = QComboBox()
        self.label_combo.setEditable(True)
        self.label_combo.setPlaceholderText("Enter or select a label... (Enter to apply)")
        # Editable QComboBox defaults to inserting whatever you type into
        # its own item list on Enter -- that would pile up ad hoc duplicate
        # entries every time this is used. _refresh_known_labels() is the
        # only thing that should ever change the item list (it already adds
        # a newly-used label next refresh, sourced from the database).
        self.label_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.label_combo.lineEdit().returnPressed.connect(self.update_labels)
        # The last applied label stays in the field; focusing it selects
        # that text so typing replaces it (see eventFilter).
        self.label_combo.lineEdit().installEventFilter(self)
        complete_inline(self.label_combo)
        label_editor_layout.addWidget(self.label_combo)
        label_button = QPushButton("Label")
        label_button.clicked.connect(self.update_labels)
        label_editor_layout.addWidget(label_button)
        controls_layout.addLayout(label_editor_layout)

        action_layout = QHBoxLayout()
        delete_button = QPushButton("Delete (Del)")
        delete_button.clicked.connect(self.delete_selected_rois)
        action_layout.addWidget(delete_button)
        select_page_button = QPushButton("Select Page (Ctrl+A)")
        select_page_button.setToolTip("Select every tile shown on this page -- then V verifies them all.")
        select_page_button.clicked.connect(self.select_all_on_page)
        action_layout.addWidget(select_page_button)
        unselect_button = QPushButton("Unselect All (Esc)")
        unselect_button.clicked.connect(self.unselect_all)
        action_layout.addWidget(unselect_button)
        # Only meaningful for video-derived ROIs; enabled/disabled per
        # selection in _refresh_open_video_button so a greyed-out button is
        # itself the answer to "did this come from video?".
        self.open_video_button = QPushButton("Open Video")
        self.open_video_button.setEnabled(False)
        self.open_video_button.setToolTip(
            "Open the source video at this detection's timestamp. "
            "Only available for ROIs that came from `mbariml infer video`."
        )
        self.open_video_button.clicked.connect(self.open_source_video)
        action_layout.addWidget(self.open_video_button)
        controls_layout.addLayout(action_layout)

        nav_layout = QHBoxLayout()
        prev_button = QPushButton("Previous")
        prev_button.clicked.connect(self.previous_page)
        next_button = QPushButton("Next")
        next_button.clicked.connect(self.next_page)
        nav_layout.addWidget(prev_button)
        nav_layout.addWidget(next_button)
        nav_layout.addWidget(QLabel("Go to page:"))
        self.page_jump_spinbox = QSpinBox()
        self.page_jump_spinbox.setMinimum(1)
        self.page_jump_spinbox.setMaximum(1)  # widened once a page has actually loaded
        self.page_jump_spinbox.setValue(1)
        nav_layout.addWidget(self.page_jump_spinbox)
        jump_button = QPushButton("Go")
        jump_button.clicked.connect(self._on_jump_to_page)
        nav_layout.addWidget(jump_button)
        # Enter in the spinbox jumps too, without needing the button.
        self.page_jump_spinbox.editingFinished.connect(self._on_jump_to_page)
        self.verified_count_label = QLabel("")
        nav_layout.addWidget(self.verified_count_label)
        quit_button = QPushButton("Quit")
        quit_button.clicked.connect(self.close)
        quit_button.setStyleSheet(
            "QPushButton { background-color: #ff3b30; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #e0342b; }"
        )
        nav_layout.addWidget(quit_button)
        controls_layout.addLayout(nav_layout)

        self.status_label = QLabel("")
        _wrap_without_widening(self.status_label)
        controls_layout.addWidget(self.status_label)

        controls_widget = QWidget()
        controls_widget.setLayout(controls_layout)
        return controls_widget

    # -- Status / quick labels ------------------------------------------------

    @property
    def total_pages(self) -> int:
        """Total pages for the current filter/similarity-sort state. At
        least 1 even when _total_rows is 0 (nothing loaded yet), so "Page
        1/1" rather than a division-by-zero-flavored "Page 1/0"."""
        return max(1, -(-self._total_rows // self.page_size))  # ceil division

    def _update_page_jump_range(self) -> None:
        """Keep the jump-to-page spinbox's range in sync with the current
        total_pages -- called whenever _total_rows changes (every page load,
        since a label filter/similarity sort/delete can all change it)."""
        self.page_jump_spinbox.blockSignals(True)
        self.page_jump_spinbox.setMaximum(self.total_pages)
        self.page_jump_spinbox.blockSignals(False)

    def update_status_bar(self) -> None:
        total = len(self._rect_widgets)
        selected = len(self.selection_model.selected)
        filter_text = f" | filter: {self.label_filter}" if self.label_filter else ""
        confidence_text = (
            f" | confidence {self.min_confidence:.2f}-{self.max_confidence:.2f}"
            if self.min_confidence > 0 or self.max_confidence < 1
            else ""
        )
        similarity_active = self.similarity_order is not None and self.similarity_reference is not None
        animals_active = self._animal_mode() and self.similarity_order is not None
        list_active = self._box_list is not None and self.similarity_order is not None and self.similarity_reference is None
        outliers_active = (self.similarity_order is not None and self.similarity_reference is None
                           and not animals_active and not list_active)
        # Spelled out as "ranked M of T ROIs" rather than just naming the
        # reference: a similarity search always re-ranks the whole matching
        # ROI set across every page, and the only thing that can narrow it
        # is rows with no embedding yet. M == T says so outright; M < T names
        # the shortfall instead of leaving it looking like the sort only
        # covered the page it was launched from.
        if similarity_active:
            ranked = len(self.similarity_order)
            pool_total = self.similarity_pool_total
            where = f" in list {self._box_list_name}" if self._similarity_in_list and self._box_list is not None else ""
            if pool_total is None or pool_total == ranked:
                scope_text = f"all {ranked} matching ROIs{where}"
            else:
                scope_text = f"{ranked} of {pool_total} matching ROIs{where} -- {pool_total - ranked} not embedded yet"
            mode_text = f" | sorted by similarity to ROI #{self.similarity_reference} ({scope_text})"
        elif outliers_active:
            mode_text = f" | least typical first within each label ({len(self.similarity_order)} ROIs)"
        elif list_active:
            sorted_text = "" if self.sort_option == query_service.LIST_ORDER_OPTION else f" by {self.sort_option}"
            mode_text = (f" | list {self._box_list_name}{sorted_text}: "
                         f"{len(self.similarity_order):,} of {len(self._box_list):,} boxes shown")
        elif animals_active and self._animal_open is not None:
            a = self._animal_open
            mode_text = f" | animal #{a.fixture} ({a.label}): {len(self.similarity_order):,} boxes, least typical first"
        elif animals_active:
            n_boxes = sum(a.n for a in self._animals.values())
            mode_text = f" | {len(self.similarity_order):,} animals, {n_boxes:,} boxes (right-click opens one)"
        else:
            mode_text = ""
        # Only actionable while a similarity sort is actually narrowing the
        # grid -- e.g. a same-label search that matches just one concept,
        # with nothing else in the controls panel telling you how to get
        # back to the normal view short of picking a different sort option
        # (which does clear it, but non-obviously -- see _on_sort_changed).
        # Inside an opened animal it's the way back to the animal grid.
        self.clear_similarity_button.setEnabled(similarity_active or self._animal_open is not None or list_active)
        self.clear_similarity_button.setText(
            "Clear Similarity Sort" if similarity_active
            else "Close List" if list_active
            else "Back to Animals" if self._animal_open is not None
            else "Clear Similarity Sort"
        )
        capped_text = (
            f" | showing {len(self._frame_rois)}/{self._frame_roi_total} boxes on this frame"
            if self._frame_roi_total > len(self._frame_rois)
            else ""
        )
        self.status_label.setText(
            f"Page {self.current_page + 1}/{self.total_pages} | {total} shown | {selected} selected"
            f"{filter_text}{confidence_text}{mode_text}{capped_text}"
        )
        self._refresh_verified_count_label()
        # Keep the spinbox showing the page we're actually on, without
        # re-triggering a jump (it only acts on an explicit Enter/click).
        self.page_jump_spinbox.blockSignals(True)
        self.page_jump_spinbox.setValue(self.current_page + 1)
        self.page_jump_spinbox.blockSignals(False)

    def _refresh_verified_count_label(self) -> None:
        """Show the review-progress counter next to the page controls.

        Kept as its own small setter (rather than only inline in
        update_status_bar()) because a couple of paths -- e.g. the detail-
        view delete, which sets a custom one-off status_label message
        instead of calling update_status_bar() -- still need to keep this
        counter in sync without also overwriting that custom message.
        """
        self.verified_count_label.setText(
            f"Verified: {self._verified_count} | Unverified: {self._unverified_count}"
        )

    def _refresh_known_labels(self) -> None:
        """Repopulate the relabel dropdown (every label in use, new or
        original -- see ``query_service.fetch_known_labels``) and the search
        dropdown (every effective label, i.e. exactly what a search can
        match -- see ``query_service.fetch_effective_labels``), both
        alphabetical. Called at startup and after every label change, so a
        freshly-typed label shows up as a pick-list option immediately.
        Doesn't restrict what you can type into either."""
        labels = query_service.fetch_known_labels(self.conn)

        current_label_text = self.label_combo.currentText()
        self.label_combo.blockSignals(True)
        self.label_combo.clear()
        self.label_combo.addItems(labels)
        self.label_combo.setCurrentText(current_label_text)
        self.label_combo.blockSignals(False)

        current_search_text = self.search_combo.currentText()
        self.search_combo.blockSignals(True)
        self.search_combo.clear()
        self.search_combo.addItem("")  # "" = no filter/show everything
        self.search_combo.addItems(query_service.fetch_effective_labels(self.conn))
        self.search_combo.setCurrentText(current_search_text)
        self.search_combo.blockSignals(False)

    # -- Paging / loading -----------------------------------------------------

    def load_page(self) -> None:
        """Fetch the current page off the GUI thread, then (re)build tiles."""
        if self.sort_option == query_service.OUTLIER_SORT_OPTION and self.similarity_order is None:
            # The ranking comes first (every filter change clears it); its
            # worker calls back here once it's ready.
            self._start_outlier_order()
            return
        if self._box_list is not None and self.similarity_order is None and self.similarity_reference is None:
            self.similarity_order = query_service.filter_box_list(
                self.conn.cursor(), self._box_list, self.label_filter, sort_option=self.sort_option,
                exclude_verified=self.hide_verified, exclude_unverified=self.hide_unverified,
                min_confidence=self.min_confidence, max_confidence=self.max_confidence,
            )
        if self._animal_mode() and self.similarity_order is None:
            # A filter change or an animal-wide verify/relabel cleared the
            # ranking: rebuild the animal list, or the open animal's boxes.
            if self._animal_open is not None:
                self.similarity_order = query_service.fetch_animal_members(
                    self.conn.cursor(), self._animal_open.fixture,
                    exclude_verified=self.hide_verified, exclude_unverified=self.hide_unverified,
                )
            else:
                self._start_animal_order()
                return
        self._page_load_generation += 1
        generation = self._page_load_generation
        offset = self.current_page * self.page_size

        # Immediate feedback: the query dispatched below runs on a worker
        # thread and can take a moment on a large database (a full similarity
        # ordering, a big label filter, ...) -- without this, the status bar
        # just shows stale info from before the click until the page lands.
        self.status_label.setText("Loading page...")

        # self.conn itself (not a cursor made from it) is passed to the
        # worker thread, which calls .cursor() on it from within its own
        # run(): per DuckDB's own docs, a cursor must be created *on* the
        # thread that will use it, not created on the GUI thread and handed
        # to a worker -- doing it backwards (as an earlier revision of this
        # code did) is undefined behavior and was the actual cause of a
        # SIGSEGV under load (a large similarity-sort result feeding
        # straight into the next page load). See
        # https://duckdb.org/docs/current/guides/python/multiple_threads.
        #
        # The signal is connected to a genuine bound method (`self` is a
        # QObject), not a lambda: PySide can only auto-detect that a
        # cross-thread emission needs to be queued onto the GUI event loop
        # when the receiver is a QObject method with known thread affinity.
        # A lambda has none, so Qt invokes it immediately on the worker
        # thread instead -- which "works" in a bare script with no event
        # loop contention but silently never touches the GUI once a real
        # window/event loop is running. The per-call context (`generation`)
        # is threaded through as part of the worker's own return value
        # instead, following the same pattern as RectWidget's ROI refresh.
        worker = Worker(
            self._fetch_page_worker,
            generation,
            self.conn,
            offset=offset,
            page_size=self.page_size,
            label_filter=self.label_filter,
            sort_option=self.sort_option,
            similarity_order=self.similarity_order,
            exclude_verified=self.hide_verified,
            exclude_unverified=self.hide_unverified,
            min_confidence=self.min_confidence,
            max_confidence=self.max_confidence,
        )
        worker.signals.result.connect(self._on_page_loaded)
        worker.signals.error.connect(self._on_page_load_error)
        self._start_worker(worker)

    @staticmethod
    def _fetch_page_worker(generation: int, conn, **kwargs) -> tuple[int, list, int, int, int, list]:
        # .cursor() called here, i.e. on the worker thread that will use it.
        cursor = conn.cursor()
        rows = query_service.fetch_page(cursor, **kwargs)
        # Total row count for "Page X/Y" and the jump-to-page range. In
        # similarity mode the ranking already covers every matching row
        # (already filtered by exclude_verified and the confidence range -- see
        # compute_similarity_order), so its length is the total for free --
        # no need for a second query.
        similarity_order = kwargs.get("similarity_order")
        label_filter = kwargs.get("label_filter")
        min_confidence = kwargs.get("min_confidence")
        max_confidence = kwargs.get("max_confidence")
        if similarity_order is not None:
            total_rows = len(similarity_order)
        else:
            total_rows = query_service.count_rows(
                cursor,
                label_filter=label_filter,
                exclude_verified=kwargs.get("exclude_verified", False),
                exclude_unverified=kwargs.get("exclude_unverified", False),
                min_confidence=min_confidence,
                max_confidence=max_confidence,
            )
        # Review-progress counter (see update_status_bar): deliberately
        # scoped to label_filter and the confidence range only, not hide_(un)verified or
        # any active similarity sort -- see count_verified's docstring for
        # why.
        verified_count, unverified_count = query_service.count_verified(
            cursor, label_filter=label_filter, min_confidence=min_confidence, max_confidence=max_confidence
        )
        # What the confidence range hides, per class -- same scope as the
        # verified counter. Skipped with the full range, which hides nothing.
        confidence_hidden = (
            query_service.count_hidden_by_confidence(
                cursor, label_filter, min_confidence=min_confidence, max_confidence=max_confidence
            )
            if (min_confidence or 0) > 0 or (max_confidence if max_confidence is not None else 1) < 1
            else []
        )
        return generation, rows, total_rows, verified_count, unverified_count, confidence_hidden

    @Slot(object)
    def _on_page_loaded(self, payload) -> None:
        generation, rows, total_rows, verified_count, unverified_count, confidence_hidden = payload
        if generation != self._page_load_generation:
            return  # superseded by a newer page/sort/filter change
        self._total_rows = total_rows
        self._verified_count = verified_count
        self._unverified_count = unverified_count
        self._confidence_hidden = confidence_hidden
        self._refresh_confidence_hidden_label()
        self._update_page_jump_range()
        self._build_rect_widgets(rows)

    @Slot(tuple)
    def _on_page_load_error(self, err: tuple) -> None:
        logger.error("Failed to load page: %s", err[1])
        QMessageBox.critical(self, "Load Error", f"Failed to load page:\n{err[1]}")

    def _build_rect_widgets(self, rows: list[query_service.RoiRow]) -> None:
        self._roi_loading.cancel_pending()
        self._selection.reset()  # also forgets anchor/nav-cursor -- see its docstring
        self._mosaic_view.clear(self._rect_widgets)

        zoom = self._zoom_percent / 100.0
        self._rect_widgets = [
            RectWidget(
                row,
                self._roi_service,
                clicked_slot=self._on_rect_clicked,
                similarity_sort_slot=self._on_similarity_sort_requested,
                delete_slot=self._on_tile_delete_requested,
                zoom=zoom,
                brightness=self._brightness,
                contrast=self._contrast_percent / 100.0,
                sharpen=self._sharpen,
            )
            for row in rows
        ]
        if self._box_list is not None:
            for rect_widget in self._rect_widgets:
                note = self._box_list_notes.get(rect_widget.roi_index)
                if note:  # in place of the original-label line, so keep that label in it
                    rect_widget.caption = f"{rect_widget.row.original_label or ''} -> {note}"
                # Find similar (the tile's own entries) ranks the list; these reach past it.
                rect_widget.menu_actions = [
                    ("Find similar in whole database",
                     lambda rw=rect_widget: self._on_similarity_sort_requested(rw, False, False)),
                    ("Find similar in whole database with same label",
                     lambda rw=rect_widget: self._on_similarity_sort_requested(rw, True, False)),
                ]
        if self._in_animal_grid():
            for rect_widget in self._rect_widgets:
                animal = self._animals.get(rect_widget.roi_index)
                if animal is None:
                    continue
                # Display only: the tile shows the animal, not its representative box.
                rect_widget.row.label = animal.label
                rect_widget.row.verified = animal.confirmed  # the check badge
                rect_widget.caption = animal.caption
                rect_widget.menu_actions = [
                    (f"Open this animal ({animal.n:,} boxes)", lambda a=animal: self._open_animal(a)),
                    (f"Delete this animal ({animal.n:,} boxes)...", lambda rw=rect_widget: self._delete_animals([rw])),
                ]
        self._unloaded_tiles = set(self._rect_widgets)
        self.render_mosaic()  # loads the shown tiles
        self.update_status_bar()

    def render_mosaic(self) -> None:
        visible_widgets = self._mosaic_view.select_visible_widgets(
            all_widgets=self._rect_widgets,
            filters=MosaicVisibilityFilters(
                hide_verified=self.hide_verified, hide_unverified=self.hide_unverified
            ),
        )
        result = self._mosaic_view.render(all_widgets=self._rect_widgets, visible_widgets=visible_widgets)
        self._n_columns = result.columns
        # Kept for keyboard navigation -- see MosaicSelectionCoordinator's
        # visible_widgets_getter docstring for why this must stay in sync
        # with what was actually just laid out, not _rect_widgets.
        self._visible_widgets = visible_widgets
        self._load_shown_tiles()

    def _load_shown_tiles(self) -> None:
        """Decode the shown tiles that haven't been yet, those on screen first.
        Tiles hidden by Hide verified/unverified wait until they're shown;
        with colour correction on, so do tiles more than a screen above or
        below the view (COLOUR_LOAD_MARGIN_SCREENS) until scrolled to."""
        if not self._unloaded_tiles:
            return
        on_screen = self.graphics_view.mapToScene(self.graphics_view.viewport().rect()).boundingRect()
        if self.colour_correct_box.isChecked():
            margin = on_screen.height() * COLOUR_LOAD_MARGIN_SCREENS
            near = on_screen.adjusted(0, -margin, 0, margin)
            wanted = [w for w in self._visible_widgets if w.sceneBoundingRect().intersects(near)]
        else:
            wanted = self._visible_widgets
        if not any(w in self._unloaded_tiles for w in wanted):
            return  # e.g. a resize: leave the pass that's running alone
        # Still queued from the last pass: hand back what isn't wanted now, keep the rest.
        self._unloaded_tiles.update(self._roi_loading.pending)
        todo = [w for w in wanted if w in self._unloaded_tiles]
        self._unloaded_tiles.difference_update(todo)
        todo.sort(key=lambda w: not w.sceneBoundingRect().intersects(on_screen))  # stable: grid order within each
        self._roi_loading_cancel_event = Event()
        self._roi_loading.start_loading(
            rect_widgets=todo,
            on_complete=lambda: None,
            cancel_event=self._roi_loading_cancel_event,
        )

    @Slot(int, int)
    def _on_roi_loading_progress(self, done: int, total: int) -> None:
        if done < total:
            self.status_label.setText(f"Loading thumbnails: {done}/{total}...")
        else:
            self.update_status_bar()

    # -- Sort / filter / zoom / visibility controls --------------------------

    def _on_sort_changed(self, text: str) -> None:
        if text == query_service.ANIMAL_SORT_OPTION and not query_service.has_fixtures(self.conn):
            QMessageBox.information(
                self, "No Animals Yet",
                "The By animal sort needs the boxes linked into animals first. Close review and run\n\n"
                f"    mbariml fixtures {self._database_path}\n\n"
                "(it takes seconds), then reopen. It's for a fixed camera: one field of view per database.",
            )
            self.sort_dropdown.blockSignals(True)
            self.sort_dropdown.setCurrentText(self.sort_option)
            self.sort_dropdown.blockSignals(False)
            return
        if text == query_service.ANIMAL_SORT_OPTION and self._box_list is not None:
            # An animal's V/relabel/delete reaches its boxes outside the list.
            self._drop_box_list()
        self.sort_option = text
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self._animals = None
        self._animal_open = None
        self.current_page = 0
        self.load_page()

    # The dropdown's single SQL sorts as Sort... dialog keys, to start the
    # dialog from what's shown.
    _DROPDOWN_SORT_KEYS = {
        "New Label": ("New Label", False),
        "Original Label": ("Original Label", False),
        "Image Name": ("Image Name", False),
        "Sharpness": ("Sharpness", True),
        "Aspect Ratio": ("Aspect Ratio", False),
        "Confidence (high-low)": ("Confidence", True),
        "Confidence (low-high)": ("Confidence", False),
    }

    def _on_sort_dialog_clicked(self) -> None:
        """Sort...: compose a stacked sort (see mbariml.gui.sort_dialog). The
        result becomes one entry in the Sort by dropdown -- the latest stack
        replaces the previous one -- and is selected, which loads it."""
        from mbariml.gui.sort_dialog import SortDialog

        keys = query_service.stacked_sort_keys(self.sort_option)
        if keys is None:
            single = self._DROPDOWN_SORT_KEYS.get(self.sort_option)
            keys = [single] if single else []
        dialog = SortDialog(self, keys)
        if not dialog.exec() or not dialog.keys():
            return
        name = query_service.stacked_sort_option(dialog.keys())
        self.sort_dropdown.blockSignals(True)
        if self._stacked_sort_item and self._stacked_sort_item != name:
            self.sort_dropdown.removeItem(self.sort_dropdown.findText(self._stacked_sort_item))
        if self.sort_dropdown.findText(name) < 0:
            self.sort_dropdown.addItem(name)
        self._stacked_sort_item = name
        self.sort_dropdown.blockSignals(False)
        if self.sort_dropdown.currentText() == name:
            self._on_sort_changed(name)  # same stack again: reload anyway
        else:
            self.sort_dropdown.setCurrentText(name)

    def _on_clear_similarity_sort(self) -> None:
        """Drop the current similarity ranking and go back to normal
        sort/paging. Changing the "Sort by" dropdown already clears this as
        a side effect, but that's a non-obvious way to escape a similarity
        search that happens to match just one (or a handful of) ROI(s) --
        this button is the explicit, always-available way out. Inside an
        opened animal (and no similarity search on top) it's "Back to
        Animals" instead."""
        if self._box_list is not None and self.similarity_reference is None:
            self.close_box_list()
            return
        if self._animal_open is not None and self.similarity_reference is None:
            self._close_animal()
            return
        if self.similarity_order is None:
            return
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self.current_page = 0
        self.load_page()

    def _on_search(self) -> None:
        """Filter the grid to ROIs whose effective label -- new_label where
        set, else the original label -- matches the selected/typed concept
        (see ``query_service._build_where``), jump back to page 1, and
        clear any active similarity sort -- fetch_page's similarity-mode
        branch ignores label_filter entirely, so leaving a stale similarity
        ranking in place would make a brand-new search silently do nothing
        until the ranking was cleared some other way.

        ROI numbers instead (``354378``, ``#354378``, ``354378, 12345``) open
        just those boxes, as a list -- whatever their label, verified or not
        -- so a box an outlier report or a CSV names can be found and fixed;
        Close List (or Escape) goes back."""
        text = self.search_combo.currentText().strip()
        roi_ids = query_service.parse_roi_search(text)
        if roi_ids is not None:
            self._search_rois(roi_ids)
            return
        self.label_filter = text or None
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self.current_page = 0
        self.clear_search_button.setEnabled(bool(self.label_filter))
        self.load_page()

    def _search_rois(self, roi_ids: list[int]) -> None:
        """Open the typed ROI numbers as a list. The label search, Hide
        verified/unverified and the confidence range would hide a box the
        user asked for by number, so they're lifted (and say so)."""
        found = {r[0] for r in self.conn.cursor().execute(
            "SELECT roi_index FROM predictions WHERE roi_index IN (SELECT unnest(?::INTEGER[]))", [roi_ids]
        ).fetchall()}
        missing = [i for i in roi_ids if i not in found]
        if not found:
            QMessageBox.information(
                self, "Search", f"No ROI {', '.join(f'#{i}' for i in roi_ids)} in this database (deleted?)."
            )
            return
        lifted = []
        if self.label_filter:
            lifted.append(f"search '{self.label_filter}'")
            self.label_filter = None
            self.clear_search_button.setEnabled(False)
        for name, box in (("Hide verified", self.hide_verified_box), ("Hide unverified", self.hide_unverified_box)):
            if box.isChecked():
                lifted.append(name)
                box.blockSignals(True)
                box.setChecked(False)
                box.blockSignals(False)
        self.hide_verified = self.hide_unverified = False
        if self.min_confidence > 0 or self.max_confidence < 1:
            lifted.append("confidence range")
            self.confidence_slider.setValues(0, 100)  # its valuesChanged only updates the label
            self.min_confidence, self.max_confidence = 0.0, 1.0
        ids = [i for i in roi_ids if i in found]
        # Said in the list's name, which the status line keeps showing (a
        # status message of its own would be overwritten by the page load).
        name = f"ROI #{ids[0]}" if len(ids) == 1 else f"{len(ids)} ROIs"
        if missing:
            name += f" (not in this database: {', '.join(f'#{i}' for i in missing)})"
        if lifted:
            name += f" ({', '.join(lifted)} turned off to show them)"
        self._open_ids(ids, {}, name)

    def _on_clear_search(self) -> None:
        """Drop the search filter and go back to showing everything."""
        if not self.label_filter:
            return
        self.search_combo.setCurrentText("")
        self.label_filter = None
        self.current_page = 0
        self.clear_search_button.setEnabled(False)
        self.load_page()

    def _on_zoom_changed(self, value: int) -> None:
        self._zoom_percent = value
        zoom = value / 100.0
        for rect_widget in self._rect_widgets:
            rect_widget.update_zoom(zoom)
        self.render_mosaic()

    def _on_brightness_changed(self, value: int) -> None:
        self._brightness = value
        self.brightness_label.setText(f"Brightness: {value:+4d}" if value else "Brightness:   0")
        self._schedule_display_adjustment()

    def _on_contrast_changed(self, value: int) -> None:
        self._contrast_percent = value
        self.contrast_label.setText(f"Contrast: {value / 100:.2f}x")
        self._schedule_display_adjustment()

    def _reset_display_adjustment(self) -> None:
        """Back to neutral. Dragging both sliders back to exactly 0/1.00x by
        hand is fiddly, and 'what did this actually look like?' is a question
        you ask constantly while reviewing."""
        self.brightness_slider.setValue(BRIGHTNESS_DEFAULT)
        self.contrast_slider.setValue(CONTRAST_DEFAULT)
        self.sharpen_box.setChecked(False)
        self.fringes_box.setChecked(False)

    def _on_sharpen_toggled(self, checked: bool) -> None:
        # One re-render per click, so no debounce like the sliders.
        self._sharpen = checked
        self._apply_display_adjustment()

    def _on_fringes_toggled(self, checked: bool) -> None:
        # Measured on the decoded crop, before colour correction, so the shown
        # tiles are decoded again (threaded; hidden ones when they're shown).
        self._roi_service.set_fix_fringes(checked)
        self._unloaded_tiles = set(self._rect_widgets)
        self._load_shown_tiles()

    def _schedule_display_adjustment(self) -> None:
        """Coalesce slider movement into one re-render (see
        DISPLAY_ADJUST_DEBOUNCE_MS) -- the label updates immediately, so the
        control still feels responsive while dragging."""
        self._display_adjust_timer.start(DISPLAY_ADJUST_DEBOUNCE_MS)

    def _apply_display_adjustment(self) -> None:
        contrast = self._contrast_percent / 100.0
        for rect_widget in self._rect_widgets:
            # Cheap: tiles re-render when painted, so only those on screen do.
            rect_widget.set_display_adjustment(self._brightness, contrast, self._sharpen)
        # Brightness/contrast apply to the image view too (Sharpen doesn't).
        if self._detail_shown_bc is not None and self._detail_shown_bc != (self._brightness, contrast):
            self._refresh_detail_display()

    @staticmethod
    def _confidence_text(low: int, high: int) -> str:
        return f"Confidence: {low / 100:.2f}-{high / 100:.2f}"

    def _on_confidence_slider_moved(self, low: int, high: int) -> None:
        """Live-update the label only -- actually narrowing the view is an
        explicit "Show" click, not tied to every intermediate drag/keyboard
        step. Unlike the zoom slider (purely client-side, cheap), this
        drives a requery; QSlider's sliderReleased signal doesn't fire for
        keyboard-driven changes, so tying the filter to that would silently
        never apply when adjusted via arrow keys -- an explicit button
        sidesteps that regardless of input method."""
        self.confidence_label.setText(self._confidence_text(low, high))

    def _on_confidence_filter_clicked(self) -> None:
        """Apply the slider's current range as the confidence range of what's
        SHOWN (both ends inclusive), and requery -- clearing any active
        similarity sort, same as search/sort/hide-verified changes, since
        it also narrows the ranking pool.

        Purely a view constraint, exactly like "Hide verified": it's a
        WHERE clause on SELECT queries only (see
        query_service._build_where) -- nothing here ever UPDATEs the
        stored `confidence` column or any other row data.
        """
        low, high = (v / 100.0 for v in self.confidence_slider.values())
        if (low, high) == (self.min_confidence, self.max_confidence):
            return
        self.min_confidence, self.max_confidence = low, high
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self.current_page = 0
        self.load_page()

    def _refresh_confidence_hidden_label(self) -> None:
        """One line under the confidence slider: how much the range hides."""
        narrowed = self.min_confidence > 0 or self.max_confidence < 1
        self.confidence_details_button.setEnabled(narrowed)
        if not narrowed:
            self.confidence_hidden_label.setText("No confidence range set: nothing hidden.")
            return
        total, hidden, classes_hit, classes = summarize_hidden(self._confidence_hidden)
        share = f" ({hidden / total:.1%})" if total else ""
        self.confidence_hidden_label.setText(
            f"Hidden by confidence: {hidden:,} of {total:,} ROIs{share} in {classes_hit} of {classes} classes"
        )

    def _on_confidence_details_clicked(self) -> None:
        """Per-class table of what the range hides. Recounted on open (a
        ~5 ms aggregate, like fetch_rois_for_image safe on the GUI thread)
        so labels or deletions since the last page load are included."""
        self._confidence_hidden = query_service.count_hidden_by_confidence(
            self.conn, self.label_filter, min_confidence=self.min_confidence, max_confidence=self.max_confidence
        )
        self._refresh_confidence_hidden_label()
        ConfidenceHiddenDialog(
            self._confidence_hidden,
            min_confidence=self.min_confidence,
            max_confidence=self.max_confidence,
            label_filter=self.label_filter,
            parent=self,
        ).exec()

    def _on_hide_verified_toggled(self, checked: bool) -> None:
        self._set_verified_visibility(hide_verified=checked, hide_unverified=self.hide_unverified and not checked)

    def _on_hide_unverified_toggled(self, checked: bool) -> None:
        self._set_verified_visibility(hide_verified=self.hide_verified and not checked, hide_unverified=checked)

    def _set_verified_visibility(self, *, hide_verified: bool, hide_unverified: bool) -> None:
        """Toggling either box requeries (not just a client-side re-render):
        exclude_verified/exclude_unverified are applied at the query level
        (see query_service._build_where's docstring for why -- otherwise "Page
        X/Y" and per-page counts include rows that can never actually be
        shown). A stale similarity ranking computed under the old setting
        would still contain/omit the wrong rows, so it's cleared, same as
        a sort or search change.

        The two boxes are mutually exclusive -- both on would hide every ROI
        -- so checking one unchecks the other, with signals blocked so that
        is still one requery, not two."""
        for box, value in ((self.hide_verified_box, hide_verified), (self.hide_unverified_box, hide_unverified)):
            box.blockSignals(True)
            box.setChecked(value)
            box.blockSignals(False)
        self.hide_verified = hide_verified
        self.hide_unverified = hide_unverified
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self.current_page = 0
        self.load_page()

    def _on_colour_correct_toggled(self, checked: bool) -> None:
        """Display-only colour correction for underwater images, shallow and
        deep (see mbariml.gui.colour): tiles and the full image both, each
        measured on the whole frame it came from. Labels, boxes, embeddings
        and box-edit re-crops all keep using the original pixels --
        RoiService.fetch_full_image never returns the corrected frame.

        Measurements are kept in memory only (~3 ms an image); picked whites
        ("Pick White") are saved in ``<database>_white.json`` next to the
        database as they're picked -- the only file this writes.
        """
        if checked and self._colour_corrector is None:
            from mbariml.gui.colour import WHITE_SUFFIX, Corrector

            db_path = Path(self._database_path)
            self._colour_corrector = Corrector(db_path.with_name(db_path.stem + WHITE_SUFFIX))
            self._colour_corrector.set_sources(self._colour_sources())
            self._colour_corrector.set_local_contrast(self._local_contrast)
        if not checked and self._white_pick_active:
            self.white_pick_button.setChecked(False)
        for widget in (self.local_contrast_label, self.local_contrast_slider,
                       self.white_pick_button, self.white_clear_button):
            widget.setEnabled(checked)
        self._roi_service.set_corrector(self._colour_corrector if checked else None)
        self._refresh_colour_display()

    def _colour_sources(self) -> dict[str, str]:
        """Each image (as found on disk now) -> the source a picked white
        applies to: the video it was extracted from, else its folder, both as
        recorded in the database so picks survive the project moving."""
        rows = self.conn.execute(
            "SELECT DISTINCT image_path, video_path FROM predictions"
            if db.has_column(self.conn, "video_path") else
            "SELECT DISTINCT image_path, NULL FROM predictions"
        ).fetchall()
        return {self._roi_service.locate(path): video or str(Path(path).parent) for path, video in rows if path}

    def _refresh_colour_display(self) -> None:
        """Re-show the tiles and the full image after the colour correction
        changed (on/off, local contrast, a white picked or cleared)."""
        # Re-decode the shown tiles (threaded; each measures its frame on
        # the worker if it isn't cached yet); hidden ones when they're shown.
        # Brightness/contrast still apply on top, in getpic.
        self._unloaded_tiles = set(self._rect_widgets)
        self._load_shown_tiles()
        # Same path as what's shown, so show_image keeps the zoom/pan; the
        # box overlays are separate items and stay as they are.
        self._refresh_detail_display()

    def _on_local_contrast_changed(self, value: int) -> None:
        self._local_contrast = value / 2
        self.local_contrast_label.setText(
            f"Local contrast: {self._local_contrast:.1f}" if value else "Local contrast: off"
        )
        self._local_contrast_timer.start(LOCAL_CONTRAST_DEBOUNCE_MS)

    def _apply_local_contrast(self) -> None:
        if self._colour_corrector is None:
            return
        self._colour_corrector.set_local_contrast(self._local_contrast)
        self._refresh_colour_display()

    def _on_white_pick_toggled(self, checked: bool) -> None:
        """"Pick White": while on, a click on the image panel sets the white
        point for every frame from that image's video (or folder) -- see
        Corrector.set_white. One click, then it turns itself off. Exclusive
        with the two add modes."""
        if checked and not self._require_image_for(
            self.white_pick_button, "Select an ROI first so its source image is shown in the "
                                    "panel above -- the white is picked on that image."
        ):
            return
        if checked and self._add_new_active:
            self.add_new_button.setChecked(False)
        if checked and self._sam3_add_active:
            self.sam3_add_button.setChecked(False)

        self._white_pick_active = checked
        self.white_pick_button.setText("Cancel (Esc)" if checked else "Pick White")
        self._detail_view.set_point_mode(checked, self._on_white_point_clicked if checked else None)
        if checked:
            self.status_label.setText(
                "Click something white or neutral grey on the image panel above "
                "(light, but not blown out)."
            )
        else:
            self.update_status_bar()

    def _on_white_point_clicked(self, x: float, y: float, _screen_pos) -> None:
        image_path = self._current_detail_image_path
        if image_path is None or self._colour_corrector is None:
            return
        image = self._roi_service.fetch_full_image(image_path)  # original pixels, cached
        if image is None:
            self.status_label.setText("Can't read this image's file, so a white can't be picked on it.")
            return
        try:
            source = self._colour_corrector.set_white(self._roi_service.locate(image_path), image, x, y)
        except ValueError as exc:
            self.status_label.setText(str(exc))  # stay in pick mode: try another spot
            return
        self.white_pick_button.setChecked(False)  # one pick per click of the button
        self._refresh_colour_display()
        self.status_label.setText(
            f"White set from this point for every frame of {Path(source).name}. "
            "\"Auto White\" goes back to the automatic estimate."
        )

    def _on_white_clear_clicked(self) -> None:
        image_path = self._current_detail_image_path
        if image_path is None or self._colour_corrector is None:
            self.status_label.setText("Select an ROI first: Auto White applies to its image's video or folder.")
            return
        source = self._colour_corrector.clear_white(self._roi_service.locate(image_path))
        if source is None:
            self.status_label.setText("This image's video or folder already uses the automatic white balance.")
            return
        self._refresh_colour_display()
        self.status_label.setText(f"Back to the automatic white balance for {Path(source).name}.")

    # -- Selection / preview --------------------------------------------------

    def _on_rect_clicked(self, rect_widget: RectWidget, event) -> None:
        """Left click: select (Ctrl to toggle, Shift to range-select), as before."""
        modifiers = event.modifiers() if event is not None else Qt.KeyboardModifier.NoModifier

        if modifiers & Qt.KeyboardModifier.ShiftModifier and self._selection.anchor is not None:
            add = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
            self._selection.select_range(self._selection.anchor, rect_widget, add=add)
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            if self.selection_model.is_selected(rect_widget):
                self._selection.deselect(rect_widget)
            else:
                self._selection.select(rect_widget, clear=False)
        else:
            self._selection.select(rect_widget, clear=True)

        self._detail_only_active_roi_index = None
        if rect_widget.row.image_path == self._detail_loading_path:
            pass  # its boxes are drawn for the selection as it is when the frame arrives
        elif rect_widget.row.image_path != self._current_detail_image_path:
            self._show_image_and_boxes(rect_widget.row.image_path)
        else:
            # Same image already shown (e.g. selecting a different detection
            # on it, or Ctrl/Cmd-multi-selecting several tiles on it in a
            # row) -- the set of boxes hasn't changed, only which one(s) are
            # active, so just recolor the existing overlays in place. This
            # must NOT be a full rebuild: every additional box in
            # a Cmd-click multi-select would otherwise tear down and
            # recreate every pyqtgraph box overlay on the image, which is
            # both slow and -- confirmed by an actual SIGSEGV under rapid
            # multi-select on a real database -- can crash under repeated
            # rapid teardown/recreate of the underlying Qt graphics items.
            self._detail_view.update_active(self._active_roi_indices())

    @Slot(list)
    def _on_selection_changed(self, selected: list[RectWidget]) -> None:
        self._selection.update_widget_selection_flags(selected)
        self._refresh_open_video_button()
        self.update_status_bar()
        # Recolor only -- see the comment in _on_rect_clicked's "same image"
        # branch for why this must not rebuild the box overlays.
        self._detail_view.update_active(self._active_roi_indices())

    def _show_image_and_boxes(self, image_path: str) -> None:
        """Show the full image, then overlay every detection on it as an
        editable box -- not just the current mosaic page's rows, since other
        detections on the same frame may be sorted onto a different page.
        The frame is read and adjusted on a worker (_frame_for_display); the
        image and its boxes appear together when it's ready."""
        self._detail_loading_path = image_path
        self._start_frame_worker(image_path, with_boxes=True)

    def _refresh_detail_display(self) -> None:
        """Re-render the shown frame after a view setting changed (colour
        correction, local contrast, a white, brightness/contrast), keeping
        its zoom, pan and boxes. A frame still loading is loaded again, so it
        arrives with the new settings."""
        if self._detail_loading_path is not None:
            self._show_image_and_boxes(self._detail_loading_path)
        elif self._current_detail_image_path is not None:
            self._start_frame_worker(self._current_detail_image_path, with_boxes=False)

    def _start_frame_worker(self, image_path: str, with_boxes: bool) -> None:
        self._detail_generation += 1
        worker = Worker(
            _frame_for_display, self._roi_service, image_path, self._brightness,
            self._contrast_percent / 100.0, self._detail_generation, with_boxes,
        )
        worker.signals.result.connect(self._on_frame_ready)
        worker.signals.error.connect(self._on_frame_failed)
        self._start_worker(worker)

    @Slot(object)
    def _on_frame_ready(self, payload) -> None:
        generation, image_path, image, with_boxes, shown_bc = payload
        if generation != self._detail_generation:
            return  # another frame was asked for, or the settings changed
        self._detail_loading_path = None
        if image is None:
            logger.warning("Image not found: %s", image_path)
            return
        # Display only: the cached frame stays the original pixels, which is
        # what box edits re-crop from.
        self._detail_view.show_image(image_path, image)
        self._detail_shown_bc = shown_bc
        if with_boxes:
            self._current_detail_image_path = image_path
            self._show_boxes_for(image_path)

    @Slot(tuple)
    def _on_frame_failed(self, err: tuple) -> None:
        self._detail_loading_path = None
        logger.error("Could not show the frame: %s", err[1] if len(err) > 1 else err)

    def _show_boxes_for(self, image_path: str) -> None:
        """Every detection on the shown frame, as editable boxes (capped at
        MAX_DETAIL_BOXES, the selected ones always kept)."""
        all_frame_rois = query_service.fetch_rois_for_image(self.conn, image_path)
        self._frame_roi_total = len(all_frame_rois)
        if len(all_frame_rois) > MAX_DETAIL_BOXES:
            active = self._active_roi_indices()
            kept_active = [f for f in all_frame_rois if f.roi_index in active]
            rest = [f for f in all_frame_rois if f.roi_index not in active]
            self._frame_rois = kept_active + rest[: max(0, MAX_DETAIL_BOXES - len(kept_active))]
            logger.warning(
                "Image %s has %d detections; showing %d (capped at %d) to keep the "
                "detail view responsive.",
                image_path,
                len(all_frame_rois),
                len(self._frame_rois),
                MAX_DETAIL_BOXES,
            )
        else:
            self._frame_rois = all_frame_rois

        self._rebuild_detail_boxes()
        # update_status_bar() already ran once via the selection-changed
        # signal that led here, but that was before _frame_roi_total above
        # was known -- run it again so a capped-boxes note actually shows.
        self.update_status_bar()

    def _active_roi_indices(self) -> set[int]:
        active = {rw.roi_index for rw in self.selection_model.selected}
        if self._detail_only_active_roi_index is not None:
            active.add(self._detail_only_active_roi_index)
        return active

    def _rebuild_detail_boxes(self) -> None:
        """Tear down and recreate every box overlay for the current image.

        Only call this when the set of detections being shown actually
        changed (i.e. after fetching a new image's rows in
        _show_image_and_boxes). For a selection-only change, call
        ``self._detail_view.update_active(...)`` instead -- see the comment
        in _on_rect_clicked for why: rebuilding on every selection change
        (as an earlier revision did) is both slow and was the actual cause
        of a SIGSEGV under rapid Ctrl/Cmd-multi-select on a real database.
        """
        self._detail_view.set_boxes(
            self._frame_rois,
            self._active_roi_indices(),
            on_clicked=self._on_detail_box_clicked,
            on_changed=self._on_detail_box_changed,
            on_delete=self._on_detail_box_delete_requested,
            on_tighten=self._on_tighten_box_requested if self._sam3 is not None else None,
        )

    def _find_rect_widget(self, roi_index: int) -> RectWidget | None:
        """Return the loaded tile for *roi_index*, if its page is currently loaded."""
        for rect_widget in self._rect_widgets:
            if rect_widget.roi_index == roi_index:
                return rect_widget
        return None

    def _on_detail_box_clicked(self, roi_index: int, event) -> None:
        """A box was clicked (not dragged) in the detail view."""
        rect_widget = self._find_rect_widget(roi_index)
        if rect_widget is not None:
            # Loaded on the current page -- route through the normal tile
            # click so grid selection (and Ctrl/Shift semantics) stay in sync.
            self._detail_only_active_roi_index = None
            self._on_rect_clicked(rect_widget, event)
        else:
            # Row lives on another page: just highlight it here. Quick-label/
            # delete still act on the grid selection, so labeling this
            # particular detection means paging to it -- an acceptable edge
            # case, not the primary workflow.
            self._detail_only_active_roi_index = roi_index
            self._detail_view.update_active(self._active_roi_indices())

    def _on_detail_box_changed(
        self, roi_index: int, x_min: float, y_min: float, x_max: float, y_max: float
    ) -> None:
        """A box was dragged/resized and released (or tightened by SAM3):
        persist immediately, with its crop and sharpness regenerated, then
        recompute its embedding in the background -- the stored one described
        the old crop (update_bbox clears it in the meantime)."""
        image = (
            self._roi_service.fetch_full_image(self._current_detail_image_path)
            if self._current_detail_image_path
            else None
        )
        roi_blob = crop_and_encode(image, x_min, y_min, x_max, y_max) if image is not None else None
        roi_bgr = self._roi_service.decode_roi(roi_blob) if roi_blob is not None else None
        sharpness = compute_sharpness(roi_bgr) if roi_bgr is not None else None

        try:
            annotation_service.update_bbox(
                self.conn, roi_index, x_min, y_min, x_max, y_max, roi_blob, sharpness=sharpness
            )
        except Exception:
            logger.exception("Error updating bounding box for ROI #%s", roi_index)
            self.status_label.setText(f"Failed to save bounding box for ROI #{roi_index} -- see log.")
            return

        for frame_roi in self._frame_rois:
            if frame_roi.roi_index == roi_index:
                frame_roi.x_min, frame_roi.y_min = x_min, y_min
                frame_roi.x_max, frame_roi.y_max = x_max, y_max
                break

        rect_widget = self._find_rect_widget(roi_index)
        if rect_widget is not None:
            rect_widget.row.x_min, rect_widget.row.y_min = x_min, y_min
            rect_widget.row.x_max, rect_widget.row.y_max = x_max, y_max
            rect_widget.row.roi_blob = roi_blob
            if sharpness is not None and hasattr(rect_widget.row, "sharpness"):
                rect_widget.row.sharpness = sharpness
            rect_widget.request_roi_refresh()  # redecode the tile thumbnail, threaded

        logger.info("Updated bounding box for ROI #%s", roi_index)
        self._show_embedding_status(f"Saved bounding box for ROI #{roi_index}. Recomputing its embedding...",
                                    f"Saved bounding box for ROI #{roi_index} and recomputed its embedding.",
                                    [roi_index])
        self._start_embedding(roi_index, roi_bgr)

    def _on_detail_box_delete_requested(self, roi_index: int) -> None:
        """A box's right-click "Delete" was chosen."""
        confirmed = QMessageBox.question(
            self,
            "Delete ROI",
            f"Permanently delete ROI #{roi_index}? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmed != QMessageBox.StandardButton.Yes:
            return

        # This delete path doesn't go through load_page() (see the in-place
        # update comment on the RectWidget branch below), so the review-
        # progress counter needs its own explicit adjustment -- look up the
        # row's verified state before it's gone.
        rect_widget = self._find_rect_widget(roi_index)
        if rect_widget is not None:
            was_verified = rect_widget.row.verified
        else:
            row = self.conn.execute(
                "SELECT verified FROM predictions WHERE roi_index = ?", (roi_index,)
            ).fetchone()
            was_verified = bool(row[0]) if row else False

        annotation_service.delete_rois(self.conn, [roi_index])
        if was_verified:
            self._verified_count = max(0, self._verified_count - 1)
        else:
            self._unverified_count = max(0, self._unverified_count - 1)
        self._frame_rois = [f for f in self._frame_rois if f.roi_index != roi_index]
        self._frame_roi_total = max(0, self._frame_roi_total - 1)
        self._detail_view.remove_box(roi_index)
        if self._detail_only_active_roi_index == roi_index:
            self._detail_only_active_roi_index = None

        # rect_widget (looked up above, before the delete) is still valid --
        # nothing in between touched self._rect_widgets.
        if rect_widget is not None:
            if rect_widget in self.selection_model.selected:
                self.selection_model.remove(rect_widget)
            rect_widget.hide()  # see MosaicView.clear()'s docstring: layout
            rect_widget.setParentItem(None)  # detach from the scene graph -- see MosaicView.clear()
            rect_widget.cleanup()  # break the reference cycle -- see RectWidget.cleanup()
            self._rect_widgets.remove(rect_widget)  # removal alone won't hide a stale tile
            self._unloaded_tiles.discard(rect_widget)
            self.render_mosaic()

        logger.info("Deleted ROI #%s via the detail view.", roi_index)
        self.status_label.setText(f"Deleted ROI #{roi_index}.")
        self._refresh_verified_count_label()

    # -- Source video ----------------------------------------------------------

    def _selected_row(self) -> object | None:
        """The row the source-video actions apply to: the first selected tile,
        or -- when the selection is empty but a box in the detail view is
        highlighted -- that ROI's tile, if its page happens to be loaded."""
        selected = self.selection_model.selected
        if selected:
            return selected[0].row
        if self._detail_only_active_roi_index is not None:
            rect_widget = self._find_rect_widget(self._detail_only_active_roi_index)
            if rect_widget is not None:
                return rect_widget.row
        return None

    def _refresh_open_video_button(self) -> None:
        row = self._selected_row()
        self.open_video_button.setEnabled(bool(row is not None and getattr(row, "video_path", None)))

    def open_source_video(self) -> None:
        """Open the selected ROI's source video, seeked to the moment it was
        detected (see mbariml.video.open_video_at for which player is used).

        Video-derived ROIs point image_path at an extracted frame on disk --
        that's what makes them work everywhere else in the pipeline with no
        video-aware code -- so the trail back to the footage lives in the
        video_path/frame_time_s provenance columns, which is what this uses.
        """
        row = self._selected_row()
        if row is None:
            self.status_label.setText("Select an ROI first.")
            return
        video_path = getattr(row, "video_path", None)
        if not video_path:
            self.status_label.setText("That ROI came from a still image, not video -- nothing to open.")
            return

        video_path = self._roi_service.locate(video_path)  # same moved-folder lookup as the frames
        seconds = getattr(row, "frame_time_s", None) or 0.0
        try:
            opened_in = video.open_video_at(video_path, seconds)
        except Exception as exc:
            logger.exception("Could not open source video %s", video_path)
            QMessageBox.warning(self, "Could Not Open Video", str(exc))
            return
        self.status_label.setText(f"Opened {Path(video_path).name} in {opened_in}.")

    # -- Add New ROI -----------------------------------------------------------

    def _require_image_for(self, button: QPushButton, message: str | None = None) -> bool:
        """The add modes (and Pick White) work on the image in the detail
        panel, so turning one on with no image shown is refused with an
        explanatory message (and the button un-checked) instead of silently
        doing nothing."""
        if self._current_detail_image_path is not None:
            return True
        QMessageBox.information(
            self,
            "No Image Shown",
            message or "Select an ROI first so its source image is shown in the panel above -- "
            "new boxes are drawn on that image.",
        )
        button.blockSignals(True)
        button.setChecked(False)
        button.blockSignals(False)
        return False

    def _on_add_new_toggled(self, checked: bool) -> None:
        """The green "Add New ROI" button: toggling it on arms drawing mode
        on the detail view (see DetailView.set_draw_mode); toggling it off
        (button click, or Esc via _on_escape_pressed) disarms it. Requires an
        image already shown in the detail panel (see _require_image_for).
        Exclusive with "Add ROI with SAM3": turning one on turns the other off."""
        if checked and not self._require_image_for(self.add_new_button):
            return
        if checked and self._sam3_add_active:
            self.sam3_add_button.setChecked(False)  # triggers _on_sam3_add_toggled(False)
        if checked and self._white_pick_active:
            self.white_pick_button.setChecked(False)  # triggers _on_white_pick_toggled(False)

        self._add_new_active = checked
        self.add_new_button.setText("Done Adding (Esc)" if checked else "+ Add New ROI")
        self._detail_view.set_draw_mode(checked, self._on_new_box_drawn if checked else None)
        if checked:
            self.status_label.setText(
                "Drag a box on the image panel above, then enter a label for it."
            )
        else:
            self.update_status_bar()

    def _on_new_box_drawn(self, x_min: float, y_min: float, x_max: float, y_max: float) -> None:
        """A box was just rubber-banded on the detail view while "Add New
        ROI" is active: prompt for a label (starting on the last one used),
        then save it (see _insert_new_roi).

        Cancelling the label prompt (Escape, or an empty label) discards the
        box entirely -- nothing is written to the database, and the
        temporary rubber-band rectangle is already gone (removed by
        _DrawableViewBox itself on drag-release, before this is even
        called), so there's nothing left to clean up.
        """
        image_path = self._current_detail_image_path
        if image_path is None:
            return  # shouldn't happen -- draw mode requires an image (see _on_add_new_toggled)

        known_labels = self._known_labels()
        current = known_labels.index(self._last_new_label) if self._last_new_label in known_labels else 0
        label, ok = QInputDialog.getItem(
            self, "New ROI", "Label for this box:", known_labels, current, editable=True,
        )
        label = label.strip() if ok else ""
        if not label:
            logger.info("New ROI discarded (no label entered).")
            self.status_label.setText("New ROI discarded (no label entered). Draw another, or click Done.")
            return
        self._insert_new_roi(image_path, (x_min, y_min, x_max, y_max), label)

    def _insert_new_roi(self, image_path: str, box: tuple[float, float, float, float], label: str) -> None:
        """Persist a new box -- drawn by hand or by SAM3 -- as a brand-new ROI
        (annotation_service.insert_roi: confidence 1.0, verified, since a
        person placed and named it). Cropping/encoding/sharpness follow the
        exact same path a box *edit* uses (_on_detail_box_changed), just
        inserting instead of updating; its embedding follows in the
        background (see _start_embedding), so it's immediately usable by
        similarity search/clustering instead of sitting with embedding IS
        NULL until someone remembers to run `mbariml embed`."""
        x_min, y_min, x_max, y_max = box
        image = self._roi_service.fetch_full_image(image_path)
        roi_blob = crop_and_encode(image, x_min, y_min, x_max, y_max) if image is not None else None
        roi_bgr = self._roi_service.decode_roi(roi_blob) if roi_blob is not None else None
        sharpness = compute_sharpness(roi_bgr) if roi_bgr is not None else 0.0

        try:
            roi_index = annotation_service.insert_roi(
                self.conn,
                image_name=Path(image_path).name,
                image_path=image_path,
                x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max,
                label=label,
                roi_blob=roi_blob,
                sharpness=sharpness,
            )
        except Exception:
            logger.exception("Error saving new ROI")
            self.status_label.setText("Failed to save new ROI -- see log.")
            return
        self._last_new_label = label

        # Reflect it in the detail view immediately (synchronous -- it's the
        # panel this whole tool operates on); the grid tile and the total/
        # verified counts follow shortly after via load_page()'s async
        # requery, same as delete_selected_rois() does for the opposite
        # operation.
        self._frame_rois.append(query_service.FrameRoi(
            id=roi_index, roi_index=roi_index, label=label,
            x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max, original_label=label,
        ))
        self._frame_roi_total += 1
        self._rebuild_detail_boxes()
        self._refresh_known_labels()
        self.load_page()

        logger.info("Added new ROI #%s ('%s') on %s", roi_index, label, image_path)
        self._show_embedding_status(f'Added ROI #{roi_index} ("{label}"). Computing its embedding...',
                                    f'Added ROI #{roi_index} ("{label}") and computed its embedding.',
                                    [roi_index])
        self._start_embedding(roi_index, roi_bgr)

    # -- Background workers ------------------------------------------------------

    def _start_worker(self, worker: Worker, pool: QThreadPool | None = None) -> None:
        """Run *worker* on *pool* (default: the global pool), keeping it
        referenced until it finishes -- see the ``_workers`` comment in
        __init__ -- and no longer: a worker's arguments (an image, a crop)
        would otherwise stay in memory for the whole session."""
        worker.signals.finished.connect(self._forget_worker)
        self._workers.append(worker)
        (pool or QThreadPool.globalInstance()).start(worker)

    @Slot()
    def _forget_worker(self) -> None:
        # Safe to drop here: by the time `finished` is delivered, the worker's
        # run() has emitted its result/error, and its own executing frame --
        # not this list -- is what keeps it alive until run() returns.
        signals = self.sender()
        self._workers = [w for w in self._workers if w.signals is not signals]

    # -- Embeddings for new and edited boxes -------------------------------------

    def _start_embedding(self, roi_index: int, roi_bgr) -> None:
        """(Re)compute one ROI's embedding from its current crop, on the GPU
        pool. Called for every new box and every geometry change."""
        # Bumped even when there's nothing to embed, so an older embedding
        # still in flight for this ROI -- of a crop it no longer has -- is
        # dropped on arrival instead of saved.
        generation = self._embed_generation.get(roi_index, 0) + 1
        self._embed_generation[roi_index] = generation
        if roi_bgr is None:
            logger.warning("ROI #%s has no crop to embed (degenerate box); leaving embedding NULL.", roi_index)
            return
        worker = Worker(self._embed_roi_worker, roi_index, generation, roi_bgr, list(self._embed_models))
        worker.signals.result.connect(self._on_roi_embedded)
        worker.signals.error.connect(self._on_roi_embed_error)
        self._start_worker(worker, self._gpu_pool)

    @staticmethod
    def _embed_roi_worker(roi_index: int, generation: int, roi_bgr, models: list[str]) -> tuple[int, int, dict]:
        """Compute one box's embeddings ({column: vector}, one per model in
        *models*) off the GUI thread -- the first call in a session loads
        (and caches) each model, which can take a while
        (weight download on a fresh machine, then loading it onto the
        GPU/MPS device); every call after that is fast. See
        mbariml.steps.embed.embed_roi_bgr for the model/preprocessing
        itself, shared with `mbariml embed` so embeddings computed here are
        directly comparable to every other embedding in the database."""
        return roi_index, generation, {EMBEDDING_COLUMNS[m]: embed_roi_bgr(roi_bgr, m) for m in models}

    def _show_embedding_status(self, text: str, done_text: str, roi_indices) -> None:
        """Show *text* while the embeddings of *roi_indices* are computed, then
        *done_text* once they're all saved -- unless something else has
        replaced the message in the meantime."""
        self._embed_status = (text, done_text, set(roi_indices))
        self.status_label.setText(text)

    @Slot(object)
    def _on_roi_embedded(self, payload) -> None:
        if self._closing:
            return
        roi_index, generation, embeddings = payload
        if self._embed_generation.get(roi_index) != generation:
            return  # the box changed again since; a newer embedding is on its way
        try:
            for column, embedding in embeddings.items():
                annotation_service.set_embedding(self.conn, roi_index, embedding, column)
        except Exception:
            logger.exception("Error saving embedding for ROI #%s", roi_index)
            self.status_label.setText(f"ROI #{roi_index} saved, but its embedding failed to save -- see log.")
            return
        logger.info("Computed and saved embedding for ROI #%s", roi_index)
        if self._embed_status is not None and roi_index in self._embed_status[2]:
            text, done_text, pending = self._embed_status
            pending.discard(roi_index)
            if not pending:
                self._embed_status = None
                if self.status_label.text() == text:
                    self.status_label.setText(done_text)

    @Slot(tuple)
    def _on_roi_embed_error(self, err: tuple) -> None:
        if self._closing:
            return
        logger.error("Failed to compute an embedding: %s\n%s", err[1], err[2])
        self._embed_status = None
        self.status_label.setText(
            "Box saved, but computing its embedding failed -- see log. "
            + ("Run `mbariml embed` and `mbariml embed --model bioclip2` later to fill it in."
               if "bioclip2" in self._embed_models else "Run `mbariml embed` later to fill it in.")
        )

    # -- SAM3 (optional) -----------------------------------------------------------
    #
    # Every SAM3 call runs on the one-thread GPU pool (see __init__), so calls
    # queue rather than block pool threads. Point clicks and tightening each
    # carry a request number; a request superseded before it runs is skipped
    # without inference, and a result that arrives after the user has moved
    # on is dropped.

    def _set_sam3_controls_enabled(self, reason: str | None) -> None:
        """Enable the SAM3 controls, or grey them out with *reason* -- why
        SAM3 can't be used -- as their tooltip."""
        for button in (self.sam3_add_button, self.sam3_tighten_button):
            button.setEnabled(reason is None)
        self.sam3_add_button.setToolTip(
            reason or "Click an object on the image: SAM3 draws its box. Tab picks the size, type the label, Enter."
        )
        self.sam3_tighten_button.setToolTip(
            reason or "SAM3 refits every box on the shown image. You see its boxes before anything is saved."
        )

    def _run_sam3(self, fn, on_result, *args) -> None:
        worker = Worker(fn, *args)
        worker.signals.result.connect(on_result)
        worker.signals.error.connect(self._on_sam3_error)
        self._start_worker(worker, self._gpu_pool)

    def _known_labels(self) -> list[str]:
        """Every label in use, from the relabel dropdown -- kept current by
        _refresh_known_labels after every label change, so no query needed."""
        return [self.label_combo.itemText(i) for i in range(self.label_combo.count())]

    @Slot(tuple)
    def _on_sam3_error(self, err: tuple) -> None:
        """A SAM3 call failed. If the model never loaded, SAM3 is off for the
        rest of the session -- controls greyed out, the reason as their
        tooltip -- and review carries on exactly as without it."""
        if self._closing:
            return
        logger.error("SAM3 failed: %s\n%s", err[1], err[2])
        # Supersede everything still queued, so it's skipped, not retried.
        self._sam3_point_request += 1
        self._sam3_tighten_request += 1
        self._detail_view.clear_preview()
        if self._sam3 is not None and not self._sam3.loaded:
            reason = f"SAM3 could not be loaded: {err[0].__name__}: {err[1]}"
            self._sam3 = None
            self._sam3_unavailable = reason
            if self._sam3_add_active:
                self.sam3_add_button.setChecked(False)
            self._set_sam3_controls_enabled(reason)
            self._rebuild_detail_boxes()  # drops "Tighten with SAM3" from the box menus
            QMessageBox.warning(self, "SAM3 Unavailable", f"{reason}\n\nReview works as usual without it.")
        else:
            self.sam3_tighten_button.setEnabled(self._sam3 is not None)
            self.status_label.setText(f"SAM3 failed: {err[1]} -- see log.")

    def _on_sam3_add_toggled(self, checked: bool) -> None:
        """"Add ROI with SAM3": while on, a click on the image asks SAM3 for
        the object's box (see _on_sam3_point_clicked). Exclusive with "Add
        New ROI". The model loads the first time this is turned on."""
        if checked and not self._require_image_for(self.sam3_add_button):
            return
        if checked and self._add_new_active:
            self.add_new_button.setChecked(False)  # triggers _on_add_new_toggled(False)
        if checked and self._white_pick_active:
            self.white_pick_button.setChecked(False)  # triggers _on_white_pick_toggled(False)

        self._sam3_add_active = checked
        self._sam3_point_request += 1
        self.sam3_add_button.setText("Done Adding (Esc)" if checked else "+ Add ROI with SAM3")
        self._detail_view.set_point_mode(checked, self._on_sam3_point_clicked if checked else None)
        if not checked:
            self._detail_view.clear_preview()
            self.update_status_bar()
        elif self._sam3.loaded:
            self.status_label.setText("Click an object on the image panel above.")
        else:
            self.status_label.setText("Loading SAM3 (first use, about 10 s) -- you can click an object already.")
            self._run_sam3(self._sam3.load, self._on_sam3_loaded)

    @Slot(object)
    def _on_sam3_loaded(self, _result) -> None:
        if self._sam3_add_active and self.status_label.text().startswith("Loading SAM3"):
            self.status_label.setText("SAM3 ready: click an object on the image panel above.")

    def _on_sam3_point_clicked(self, x: float, y: float, screen_pos) -> None:
        image_path = self._current_detail_image_path
        if image_path is None or self._sam3 is None or self._sam3_popup is not None:
            return
        size = self._detail_view.image_size
        if size is None or not (0 <= x < size[0] and 0 <= y < size[1]):
            self.status_label.setText("Click on the image itself.")
            return
        self._sam3_point_request += 1
        request = self._sam3_point_request
        if self._sam3.loaded:
            self.status_label.setText("SAM3 is finding the object...")
        self._run_sam3(self._sam3_point_worker, self._on_sam3_point_result,
                       self._sam3, self._roi_service, lambda: request == self._sam3_point_request,
                       request, image_path, x, y, screen_pos.toPoint())

    @staticmethod
    def _sam3_point_worker(sam3, roi_service, is_current, request, image_path, x, y, screen_pos):
        if not is_current():
            return None  # superseded while queued: skip the inference
        image = roi_service.fetch_full_image(image_path)  # cached: it's the image on screen
        if image is None:
            raise RuntimeError(f"Could not read {image_path}")
        return request, image_path, sam3.point_candidates(image_path, image, x, y), screen_pos

    @Slot(object)
    def _on_sam3_point_result(self, payload) -> None:
        if payload is None or self._closing:
            return
        request, image_path, candidates, screen_pos = payload
        if (request != self._sam3_point_request or not self._sam3_add_active
                or image_path != self._current_detail_image_path):
            return  # the user moved on while SAM3 was working
        if not candidates:
            self.status_label.setText("SAM3 found nothing there -- try nearer the object's middle.")
            return
        self.status_label.setText("Pick the box (Tab) and its label, then Enter.")
        self._sam3_popup = Sam3BoxPopup(
            self,
            candidates,
            self._known_labels(),
            self._last_new_label,
            on_preview=lambda box: self._detail_view.show_preview([box]),
            on_accept=lambda box, label: self._on_sam3_box_accepted(image_path, box, label),
            on_cancel=self._on_sam3_box_cancelled,
        )
        self._sam3_popup.popup_at(screen_pos)

    def _on_sam3_box_accepted(self, image_path: str, box, label: str) -> None:
        self._sam3_popup = None
        self._detail_view.clear_preview()
        if image_path != self._current_detail_image_path:
            return
        self._insert_new_roi(image_path, box, label)

    def _on_sam3_box_cancelled(self) -> None:
        self._sam3_popup = None
        self._detail_view.clear_preview()
        if self._sam3_add_active and not self._closing:
            self.status_label.setText("Nothing added. Click another object, or Esc when done.")

    def _on_tighten_image_clicked(self) -> None:
        """"Tighten Boxes (SAM3)": refit every box on the shown image,
        verified or not. It used to skip verified boxes, which made it do
        nothing on an imported dataset (imports are verified by default);
        the preview and Yes/No before anything is written is the safeguard."""
        if self._current_detail_image_path is None:
            QMessageBox.information(self, "No Image Shown",
                                    "Select an ROI first so its source image is shown in the panel above.")
            return
        rois = list(self._frame_rois)
        notes = []
        if self._frame_roi_total > len(rois):
            notes.append(f"{self._frame_roi_total - len(rois)} not shown (over {MAX_DETAIL_BOXES} on this image)")
        if not rois:
            self.status_label.setText("Nothing to tighten: no boxes on this image.")
            return
        self._start_tightening(rois, notes=notes, single=False)

    def _on_tighten_box_requested(self, roi_index: int) -> None:
        """A box's right-click "Tighten with SAM3": that box only, verified or not."""
        roi = next((r for r in self._frame_rois if r.roi_index == roi_index), None)
        if roi is not None:
            self._start_tightening([roi], notes=[], single=True)

    def _start_tightening(self, rois: list, *, notes: list[str], single: bool) -> None:
        image_path = self._current_detail_image_path
        if self._sam3 is None or image_path is None:
            return
        if self._add_new_active:
            self.add_new_button.setChecked(False)
        if self._sam3_add_active:
            self.sam3_add_button.setChecked(False)
        self._sam3_tighten_request += 1
        request = self._sam3_tighten_request
        self.sam3_tighten_button.setEnabled(False)  # until this request finishes
        loading = "" if self._sam3.loaded else " (loading SAM3 first, about 10 s)"
        self.status_label.setText(f"SAM3 is refitting {len(rois)} box(es){loading}...")
        self._run_sam3(self._sam3_tighten_worker, self._on_sam3_tighten_result,
                       self._sam3, self._roi_service, lambda: request == self._sam3_tighten_request,
                       request, image_path, [r.roi_index for r in rois],
                       [(r.x_min, r.y_min, r.x_max, r.y_max) for r in rois], notes, single)

    @staticmethod
    def _sam3_tighten_worker(sam3, roi_service, is_current, request, image_path, roi_indices, old_boxes,
                             notes, single):
        if not is_current():
            return None  # superseded while queued: skip the inference
        image = roi_service.fetch_full_image(image_path)
        if image is None:
            raise RuntimeError(f"Could not read {image_path}")
        new_boxes = sam3.tighten(image_path, image, old_boxes)
        return request, image_path, roi_indices, old_boxes, new_boxes, notes, single

    @Slot(object)
    def _on_sam3_tighten_result(self, payload) -> None:
        """Show SAM3's boxes as a dashed preview and ask before writing any.

        For a whole image, only boxes SAM3 actually tightened are offered:
        not ones already tight, and not ones where SAM3's box reaches well
        outside the current one or shrinks to a small part of it (see
        sam3_service.judge_tightening) -- SAM3 found something else there.
        For one box tightened on purpose, that case is offered too, with a
        warning, since the person asking can see it. A box moved or deleted
        while SAM3 was working is left as it now is."""
        if payload is None or self._closing:
            return
        request, image_path, roi_indices, old_boxes, new_boxes, notes, single = payload
        if request != self._sam3_tighten_request:
            return  # a newer tighten is running; it re-enables the button
        self.sam3_tighten_button.setEnabled(self._sam3 is not None)
        if image_path != self._current_detail_image_path:
            return

        current = {f.roi_index: (f.x_min, f.y_min, f.x_max, f.y_max) for f in self._frame_rois}
        proposals: dict[int, tuple[float, float, float, float]] = {}
        unchanged = disagrees = nothing = edited = 0
        warn = False
        for roi_index, old, new in zip(roi_indices, old_boxes, new_boxes):
            if current.get(roi_index) != old:
                edited += 1
                continue
            if new is None:
                nothing += 1
                continue
            verdict = sam3_service.judge_tightening(old, new)
            if verdict == "tighter" or (single and verdict == "disagrees"):
                proposals[roi_index] = new
                warn = warn or verdict == "disagrees"
            elif verdict == "unchanged":
                unchanged += 1
            else:
                disagrees += 1
        notes = list(notes)
        if unchanged:
            notes.insert(0, f"{unchanged} already tight")
        if disagrees:
            notes.insert(0, f"{disagrees} where SAM3 found something else")
        if nothing:
            notes.insert(0, f"{nothing} where SAM3 found nothing")
        if edited:
            notes.insert(0, f"{edited} moved or deleted while SAM3 was working")
        if not proposals:
            self.status_label.setText("Nothing to tighten" + (f": {'; '.join(notes)}." if notes else "."))
            return

        self._detail_view.show_preview(list(proposals.values()))
        text = f"Replace {len(proposals)} box(es) with SAM3's (dashed yellow)?"
        if warn:
            text += "\n\nSAM3's box reaches well outside the current one, or is much smaller -- check it's the right object."
        if notes:
            text += f"\n\nLeft as they are: {'; '.join(notes)}."
        dialog = QMessageBox(QMessageBox.Icon.Question, "Tighten Boxes", text,
                             QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
        dialog.setDefaultButton(QMessageBox.StandardButton.Yes)
        # Beside the image panel, not centred over it, so the preview stays
        # visible -- kept on the panel's screen.
        dialog.adjustSize()
        corner = self._detail_view.mapToGlobal(QPoint(0, 0))
        screen = (self._detail_view.screen() or QApplication.primaryScreen()).availableGeometry()
        dialog.move(max(screen.left(), corner.x() - dialog.width() - 12), max(screen.top(), corner.y() + 40))
        answer = dialog.exec()
        self._detail_view.clear_preview()
        if answer != QMessageBox.StandardButton.Yes:
            self.status_label.setText("Tightening cancelled -- nothing changed.")
            return
        for roi_index, (x_min, y_min, x_max, y_max) in proposals.items():
            self._on_detail_box_changed(roi_index, x_min, y_min, x_max, y_max)
        self._rebuild_detail_boxes()  # the overlays still show the old geometry
        n = len(proposals)
        self._show_embedding_status(f"Tightened {n} box(es); recomputing their embeddings...",
                                    f"Tightened {n} box(es) and recomputed their embeddings.", proposals)

    def _on_similarity_sort_requested(
        self, rect_widget: RectWidget, same_label_only: bool, in_list: bool | None = None
    ) -> None:
        """Right-click menu action: re-rank every ROI you're browsing --
        every page of it, within the current search, Hide verified/unverified,
        confidence range and open list (optionally only the clicked tile's own
        label) -- by embedding similarity to it, most similar first on page 1.
        *in_list* None: the open list if there is one; False: the whole
        database ("Find similar in whole database")."""
        roi_index = rect_widget.roi_index
        if in_list is None:
            in_list = self._box_list is not None
        roi_indices = self._box_list if in_list else None
        if same_label_only:
            # The clicked tile's effective label -- new_label if it has one,
            # else its original label -- matched against every candidate's
            # effective label by the same rule. Matching one fixed column
            # instead (new_label, or label) missed every never-renamed tile
            # that shares the name, and in "original" mode also pulled in
            # tiles since renamed to something else.
            label_filter = rect_widget.row.label or rect_widget.row.original_label
            label_mode = "effective"
        else:
            # Within the current search, if any -- matched by the same
            # effective-label rule as the search itself (see _build_where).
            label_filter = self.label_filter
            label_mode = "effective"

        # See load_page()'s comment: self.conn (not a cursor made from it on
        # this thread) is passed through, and a real bound method -- not a
        # lambda -- is connected so PySide correctly queues delivery onto
        # the GUI thread. exclude_verified/exclude_unverified/the confidence range narrow the
        # ranking pool itself (see compute_similarity_order's docstring for
        # why that has to happen here, not just as a display-time filter).
        worker = Worker(
            self._compute_similarity_worker,
            roi_index,
            self.conn,
            label_filter,
            label_mode,
            self.hide_verified,
            self.hide_unverified,
            self.min_confidence,
            self.max_confidence,
            roi_indices,
        )
        worker.signals.result.connect(self._on_similarity_computed)
        worker.signals.error.connect(self._on_similarity_error)
        self._start_worker(worker)
        self.status_label.setText(f"Sorting by similarity to ROI #{roi_index}...")

    @staticmethod
    def _compute_similarity_worker(
        roi_index: int,
        conn,
        label_filter: str | None,
        label_mode: str,
        exclude_verified: bool,
        exclude_unverified: bool,
        min_confidence: float | None,
        max_confidence: float | None,
        roi_indices: list[int] | None,
    ):
        # .cursor() called here, i.e. on the worker thread that will use it.
        cursor = conn.cursor()
        order = query_service.compute_similarity_order(
            cursor,
            roi_index,
            label_filter,
            label_mode,
            exclude_verified=exclude_verified,
            exclude_unverified=exclude_unverified,
            min_confidence=min_confidence,
            max_confidence=max_confidence,
            roi_indices=roi_indices,
        )
        # Same pool, minus the embedding requirement -- so the GUI can say
        # "ranked M of T" and make it obvious whether the search really did
        # span everything or was quietly limited by missing embeddings.
        pool_total = query_service.count_similarity_pool(
            cursor,
            label_filter,
            label_mode,
            exclude_verified=exclude_verified,
            exclude_unverified=exclude_unverified,
            min_confidence=min_confidence,
            max_confidence=max_confidence,
            roi_indices=roi_indices,
        )
        return roi_index, order, pool_total, roi_indices is not None

    @Slot(object)
    def _on_similarity_computed(self, payload) -> None:
        roi_index, order, pool_total, in_list = payload
        if order is None:
            QMessageBox.warning(
                self, "No Embedding",
                f"ROI #{roi_index} has no embedding yet -- run "
                f"`{query_service.embed_command_for(query_service.similarity_embedding_column(self.conn))}` first."
            )
            self.update_status_bar()
            return
        self.similarity_order = order
        self.similarity_reference = roi_index
        self.similarity_pool_total = pool_total
        self._similarity_in_list = in_list and self._box_list is not None
        self.current_page = 0
        logger.info(
            "Sorted %d of %d matching ROI(s) by similarity to ROI #%s (every page, not just the one on screen)",
            len(order), pool_total, roi_index,
        )
        # Not a modal: it's a "your data is incomplete" notice, not an error,
        # and the ranking that did happen is still useful. The status bar
        # keeps saying "ranked M of T" for as long as the sort is active.
        if pool_total > len(order):
            logger.warning(
                "%d ROI(s) matching this search have no embedding and could not be ranked -- "
                "run `%s` on this database to include them.",
                pool_total - len(order), query_service.embed_command_for(query_service.similarity_embedding_column(self.conn)),
            )
        self.load_page()

    def _start_outlier_order(self) -> None:
        """Rank the current pool for "Outliers in label" off the GUI thread."""
        self._outlier_generation += 1
        self.status_label.setText("Ranking the least typical ROIs in each label...")
        worker = Worker(
            self._compute_outlier_worker,
            self._outlier_generation,
            self.conn,
            label_filter=self.label_filter,
            exclude_verified=self.hide_verified,
            exclude_unverified=self.hide_unverified,
            min_confidence=self.min_confidence,
            max_confidence=self.max_confidence,
            roi_indices=self._box_list,
        )
        worker.signals.result.connect(self._on_outlier_order_computed)
        worker.signals.error.connect(self._on_similarity_error)
        self._start_worker(worker)

    @staticmethod
    def _compute_outlier_worker(generation: int, conn, **filters):
        cursor = conn.cursor()  # on the worker thread that uses it -- see load_page
        return generation, query_service.compute_outlier_order(cursor, **filters)

    @Slot(object)
    def _on_outlier_order_computed(self, payload) -> None:
        generation, order = payload
        if generation != self._outlier_generation or self.sort_option != query_service.OUTLIER_SORT_OPTION:
            return  # superseded by a newer filter or a different sort
        if self.similarity_order is not None:
            return  # a similarity search took over meanwhile
        self.similarity_order = order
        self.similarity_reference = None
        self.similarity_pool_total = len(order)
        self.load_page()

    # -- Box lists (Open List / review --list) -------------------------------

    def _on_open_list_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a list of boxes", str(Path(self._database_path).parent), "CSV files (*.csv);;All files (*)"
        )
        if path:
            self.open_box_list(path)

    def open_box_list(self, path: str) -> None:
        """Page the boxes listed in *path* (see query_service.read_box_list)."""
        try:
            ids, notes = query_service.read_box_list(path)
        except Exception as exc:  # noqa: BLE001 -- shown to the user, who picked the file
            QMessageBox.warning(self, "Open List", f"Can't read {path}:\n{exc}")
            return
        self._open_ids(ids, notes, Path(path).name)

    def _open_ids(self, ids: list[int], notes: dict[int, str], name: str) -> None:
        """Page just the boxes *ids*, in that order, as a list named *name*
        (Open List, and ROI numbers typed into Search)."""
        if self._box_list is None:
            self._sort_before_list = self.sort_option
        self._box_list, self._box_list_notes, self._box_list_name = ids, notes, name
        self.sort_dropdown.blockSignals(True)
        if self.sort_dropdown.findText(query_service.LIST_ORDER_OPTION) < 0:
            self.sort_dropdown.insertItem(0, query_service.LIST_ORDER_OPTION)
        self.sort_dropdown.setCurrentText(query_service.LIST_ORDER_OPTION)
        self.sort_dropdown.blockSignals(False)
        self.sort_option = query_service.LIST_ORDER_OPTION
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self._animal_open = None
        self.current_page = 0
        self.load_page()

    def close_box_list(self) -> None:
        self._drop_box_list()
        self.similarity_order = None
        self.similarity_reference = None
        self.similarity_pool_total = None
        self.current_page = 0
        self.load_page()

    def _drop_box_list(self) -> None:
        """Forget the list and its "List order" sort (back to the sort from
        before the list, unless another was picked meanwhile); no reload."""
        self._box_list = None
        self._box_list_notes = {}
        self.sort_dropdown.blockSignals(True)
        if self.sort_dropdown.currentText() == query_service.LIST_ORDER_OPTION:
            self.sort_dropdown.setCurrentText(self._sort_before_list)
        self.sort_dropdown.removeItem(self.sort_dropdown.findText(query_service.LIST_ORDER_OPTION))
        self.sort_dropdown.blockSignals(False)
        if self.sort_option == query_service.LIST_ORDER_OPTION:
            self.sort_option = self._sort_before_list

    # -- By animal (fixed camera) ------------------------------------------

    def _animal_mode(self) -> bool:
        """The By animal sort is on and no similarity search has taken over."""
        return (self.sort_option == query_service.ANIMAL_SORT_OPTION and self.similarity_reference is None
                and self._box_list is None)

    def _in_animal_grid(self) -> bool:
        """Tiles are whole animals: actions on them apply to every box."""
        return self._animal_mode() and self._animal_open is None and self._animals is not None

    def _start_animal_order(self) -> None:
        self._animal_generation += 1
        self.status_label.setText("Gathering animals...")
        worker = Worker(
            self._compute_animal_worker,
            self._animal_generation,
            self.conn,
            label_filter=self.label_filter,
            exclude_verified=self.hide_verified,
            exclude_unverified=self.hide_unverified,
        )
        worker.signals.result.connect(self._on_animal_order_computed)
        worker.signals.error.connect(self._on_similarity_error)
        self._start_worker(worker)

    @staticmethod
    def _compute_animal_worker(generation: int, conn, **filters):
        cursor = conn.cursor()  # on the worker thread that uses it -- see load_page
        return generation, query_service.compute_animal_order(cursor, **filters)

    @Slot(object)
    def _on_animal_order_computed(self, payload) -> None:
        generation, animals = payload
        if generation != self._animal_generation or not self._animal_mode() or self._animal_open is not None:
            return  # superseded by a newer filter, a different sort, or an opened animal
        self._animals = {a.rep_roi_index: a for a in animals}
        self.similarity_order = [a.rep_roi_index for a in animals]
        self.similarity_pool_total = len(animals)
        self.current_page = min(self.current_page, max(0, (len(animals) - 1) // self.page_size))
        self.load_page()

    def _open_animal(self, animal: query_service.AnimalInfo) -> None:
        """Page one animal's boxes, least typical first; Back/Escape returns."""
        self._animal_list_page = self.current_page
        self._animal_open = animal
        self.similarity_order = None  # load_page fetches the animal's boxes
        self.current_page = 0
        self.load_page()

    def _close_animal(self) -> None:
        self._animal_open = None
        self.similarity_order = None  # rebuilt with fresh counts
        self.current_page = self._animal_list_page
        self.load_page()

    def _selected_animals(self) -> list[query_service.AnimalInfo]:
        return [self._animals[rw.roi_index] for rw in self.selection_model.selected if rw.roi_index in self._animals]

    def _label_selected_animals(self, new_label: str | None) -> None:
        """V (*new_label* None): verify each selected animal's boxes that carry
        its label; boxes labelled otherwise stay for a closer look. A typed or
        picked label: every box of the animal takes it, verified."""
        animals = self._selected_animals()
        if not animals:
            self.status_label.setText("No animals selected: click a tile (or Ctrl+A for the page) first.")
            return
        labels = {a.fixture: new_label or a.label for a in animals}
        try:
            verified, relabelled = annotation_service.label_animals(self.conn, labels, relabel=new_label is not None)
        except Exception:
            logger.exception("Error labelling animals")
            return
        left = sum(a.n - a.n_agree for a in animals) if new_label is None else 0
        message = (f"{len(animals)} animal(s): verified {verified:,} box(es)"
                   + (f", relabelled {relabelled:,}" if relabelled else "")
                   + (f"; {left:,} labelled otherwise left to check -- open the animal, or type a label to set all"
                      if left else ""))
        logger.info(message)
        self.selection_model.clear()
        self._refresh_known_labels()
        self._refresh_animal_tiles(animals)
        self.status_label.setText(message)  # after the refresh, which rewrites the status line

    def _unverify_selected_animals(self) -> None:
        animals = self._selected_animals()
        if not animals:
            self.status_label.setText("No animals selected: click a tile (or Ctrl+A for the page) first.")
            return
        n = annotation_service.set_animals_verified(self.conn, [a.fixture for a in animals], False)
        message = f"Unverified {len(animals)} animal(s): {n:,} box(es); labels unchanged."
        logger.info(message)
        self.selection_model.clear()
        self._refresh_animal_tiles(animals)
        self.status_label.setText(message)

    def _delete_animals(self, tiles: list[RectWidget]) -> None:
        """Delete every box of these animals, after a confirmation naming the
        count. The tiles go and the rest close up; nothing else re-sorts."""
        animals = [self._animals[rw.roi_index] for rw in tiles if rw.roi_index in self._animals]
        if not animals:
            return
        n_boxes = sum(a.n for a in animals)
        names = Counter(a.label for a in animals)
        listing = ", ".join(f"{label} x{k}" if k > 1 else label for label, k in names.most_common(6))
        if len(names) > 6:
            listing += ", ..."
        what = f"this animal ({animals[0].label})" if len(animals) == 1 else f"these {len(animals)} animals ({listing})"
        confirmed = QMessageBox.question(
            self,
            "Delete Animals",
            f"Delete {what}?\n\nThat permanently removes {n_boxes:,} box(es) from the database -- every frame "
            "they were seen in. This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmed != QMessageBox.StandardButton.Yes:
            return
        try:
            gone = set(annotation_service.delete_animals(self.conn, [a.fixture for a in animals]))
        except Exception:
            logger.exception("Error deleting animals")
            return
        reps = {a.rep_roi_index for a in animals}
        removed = [rw for rw in self._rect_widgets if rw.roi_index in reps]
        self.selection_model.clear()
        self._mosaic_view.discard(removed)
        self._rect_widgets = [rw for rw in self._rect_widgets if rw.roi_index not in reps]
        self._unloaded_tiles.difference_update(removed)
        for rep in reps:
            self._animals.pop(rep, None)
        self.similarity_order = [i for i in self.similarity_order if i not in reps]
        self._total_rows = len(self.similarity_order)
        for frame_roi in self._frame_rois:
            if frame_roi.roi_index in gone:  # only the shown frame's boxes, not every frame's
                self._detail_view.remove_box(frame_roi.roi_index)
        self._frame_rois = [f for f in self._frame_rois if f.roi_index not in gone]
        self._verified_count, self._unverified_count = query_service.count_verified(
            self.conn.cursor(), label_filter=self.label_filter,
            min_confidence=self.min_confidence, max_confidence=self.max_confidence,
        )
        self._refresh_known_labels()
        self.render_mosaic()
        self.update_status_bar()
        message = f"Deleted {len(animals)} animal(s): {len(gone):,} box(es)."
        logger.info(message)
        self.status_label.setText(message)

    def _refresh_animal_tiles(self, animals: list[query_service.AnimalInfo]) -> None:
        """Re-read these animals' counts and labels and repaint their tiles in
        place. The grid is not re-sorted, so nothing moves under the cursor (a
        verified animal used to jump to the end, shifting every tile after it);
        the order catches up on the next page, sort or filter change."""
        cursor = self.conn.cursor()
        fresh = {a.fixture: a for a in query_service.compute_animal_order(cursor, fixtures=[a.fixture for a in animals])}
        for rect_widget in self._rect_widgets:
            old = self._animals.get(rect_widget.roi_index)
            if old is None or old.fixture not in fresh:
                continue
            new = fresh[old.fixture]
            self._animals[rect_widget.roi_index] = new
            rect_widget.row.label = new.label
            rect_widget.row.verified = new.confirmed
            rect_widget.caption = new.caption
            rect_widget.update()
        self._verified_count, self._unverified_count = query_service.count_verified(
            cursor, label_filter=self.label_filter, min_confidence=self.min_confidence, max_confidence=self.max_confidence
        )
        if self.hide_verified or self.hide_unverified:
            self.render_mosaic()  # a fully verified animal disappears under Hide verified, as a box would
        self.update_status_bar()

    @Slot(tuple)
    def _on_similarity_error(self, err: tuple) -> None:
        logger.error("Similarity sort failed: %s", err[1])
        QMessageBox.critical(self, "Error", f"Similarity sort failed:\n{err[1]}")

    # -- Labeling (in-place, no grid rebuild) ----------------------------------

    def update_labels(self) -> None:
        """Apply the typed-or-picked label to the selected ROIs."""
        new_label = self.label_combo.currentText().strip()
        if not new_label:
            logger.info("No label entered.")
            return
        self._apply_label_to_selected(new_label)
        # Kept for the next selection (Enter or Label applies it again), and
        # selected so typing a different label replaces it.
        self.label_combo.lineEdit().selectAll()

    def _apply_label_to_selected(self, new_label: str) -> None:
        """Write new_label to the database for every selected ROI -- which
        also marks them verified (see ``annotation_service.apply_label``:
        labeling something is itself an act of review) -- then update just
        those tiles' captions/badges in place -- no requery, no rebuild."""
        if self._in_animal_grid():
            self._label_selected_animals(new_label)
            return
        selected = self.selection_model.selected
        if not selected:
            logger.info("No ROIs selected.")
            return

        roi_indices = [rw.roi_index for rw in selected]
        try:
            annotation_service.apply_label(self.conn, roi_indices, new_label)
        except Exception:
            logger.exception("Error applying label '%s'", new_label)
            return

        # Count *before* mutating row.verified below, so this reflects how
        # many actually flip from unverified -- some selected ROIs may
        # already have been verified, which shouldn't double-count.
        newly_verified = sum(1 for rw in selected if not rw.row.verified)
        self._verified_count += newly_verified
        self._unverified_count = max(0, self._unverified_count - newly_verified)

        for rect_widget in selected:
            rect_widget.set_label(new_label)
            rect_widget.set_verified(True)
            self._detail_view.update_label(rect_widget.roi_index, new_label)

        logger.info("Applied label '%s' to %d ROI(s) (also verified).", new_label, len(selected))
        self.selection_model.clear()
        self._refresh_known_labels()
        if self.hide_verified or self.hide_unverified:
            self.render_mosaic()  # newly-verified tiles may need to disappear/appear now
        self.update_status_bar()

    def verify_selected(self) -> None:
        """Mark every selected ROI as verified."""
        self._set_verified_for_selected(True)

    def unverify_selected(self) -> None:
        """Clear the verified flag on every selected ROI -- the explicit way
        back after ``verify_selected()`` or an auto-verifying label apply."""
        self._set_verified_for_selected(False)

    def _set_verified_for_selected(self, verified: bool) -> None:
        if self._in_animal_grid():
            # V confirms the boxes already carrying the animal's label; typing
            # a label is how to settle a whole animal the detector called two
            # names (see _label_selected_animals).
            if verified:
                self._label_selected_animals(None)
            else:
                self._unverify_selected_animals()
            return
        selected = self.selection_model.selected
        if not selected:
            logger.info("No ROIs selected.")
            return

        roi_indices = [rw.roi_index for rw in selected]
        try:
            annotation_service.set_verified(self.conn, roi_indices, verified)
        except Exception:
            logger.exception("Error setting verified=%s", verified)
            return

        # Count *before* mutating row.verified below -- set_verified() sets
        # every selected ROI to the same target state regardless of its
        # prior value, so some may already have been there; only count the
        # ones that actually flip.
        flipped = sum(1 for rw in selected if bool(rw.row.verified) != verified)
        if verified:
            self._verified_count += flipped
            self._unverified_count = max(0, self._unverified_count - flipped)
        else:
            self._verified_count = max(0, self._verified_count - flipped)
            self._unverified_count += flipped

        for rect_widget in selected:
            rect_widget.set_verified(verified)

        logger.info("%s %d ROI(s).", "Verified" if verified else "Unverified", len(selected))
        if self.hide_verified or self.hide_unverified:
            self.render_mosaic()  # verified/unverified tiles may need to appear/disappear now
        self.update_status_bar()

    def delete_selected_rois(self) -> None:
        """Delete the selected ROIs from the database, after confirmation."""
        self._delete_rois(list(self.selection_model.selected), "selected ")

    def _on_tile_delete_requested(self, rect_widget: RectWidget) -> None:
        """A tile's right-click "Delete": the whole selection if that tile is
        part of it (as in a file browser), otherwise just that tile."""
        if rect_widget in self.selection_model.selected:
            self.delete_selected_rois()
        else:
            self._delete_rois([rect_widget], "")

    def _delete_rois(self, selected: list[RectWidget], what: str) -> None:
        """Delete these tiles' ROIs from the database, after confirmation."""
        if not selected:
            logger.info("No ROIs selected.")
            return
        if self._in_animal_grid():
            self._delete_animals(selected)
            return

        count = len(selected)
        noun =f"ROI #{selected[0].roi_index}" if count == 1 and not what else f"{count} {what}ROI(s)"
        confirmed = QMessageBox.question(
            self,
            "Delete ROIs",
            f"Permanently delete {noun}? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmed != QMessageBox.StandardButton.Yes:
            return

        roi_indices = [rw.roi_index for rw in selected]
        annotation_service.delete_rois(self.conn, roi_indices)
        logger.info("Deleted %d ROI(s).", count)

        deleted = set(roi_indices)
        self._frame_rois = [f for f in self._frame_rois if f.roi_index not in deleted]
        self._frame_roi_total = max(0, self._frame_roi_total - len(deleted))
        for roi_index in deleted:
            self._detail_view.remove_box(roi_index)

        self.load_page()

    def unselect_all(self) -> None:
        self.selection_model.clear()

    def select_all_on_page(self) -> None:
        """Select every tile currently shown -- not ones hidden by Hide
        verified/unverified, and not other pages."""
        self.selection_model.set_selection(list(self._visible_widgets))

    # -- Page navigation --------------------------------------------------

    def next_page(self) -> None:
        self.current_page += 1
        self.load_page()

    def previous_page(self) -> None:
        if self.current_page > 0:
            self.current_page -= 1
            self.load_page()

    def _on_jump_to_page(self) -> None:
        """Jump straight to the page typed into the spinbox (button click or
        Enter/focus-loss in the spinbox -- both can fire for one "type a
        number then click Go" interaction, so this is a no-op if already on
        the target page rather than double-loading it)."""
        target_page = self.page_jump_spinbox.value() - 1
        if target_page == self.current_page:
            return
        self.current_page = target_page
        self.load_page()


__all__ = ["MainWindow"]
