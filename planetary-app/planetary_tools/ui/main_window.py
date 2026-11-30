"""Planetary Tools by Con Kolivas <kernel@kolivas.org>"""

from __future__ import annotations

import os
import sys
import threading
from copy import deepcopy
from pathlib import Path
from typing import Callable

import numpy as np
from PyQt6.QtCore import QEvent, QEventLoop, QSettings, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QCloseEvent, QGuiApplication, QKeySequence
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QScrollArea,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from planetary_tools import __version__
from planetary_tools.core.align import align_channel
from planetary_tools.core.crop import crop_image
from planetary_tools.core.document import ImageDocument
from planetary_tools.core.presets import save_last_params
from planetary_tools.core.rotate import rotate_image
from planetary_tools.core.scale import scale_image
from planetary_tools.core.undo import AppliedOperation, UndoManager
# from planetary_tools.filters import oklab_compose, oklab_decompose
from planetary_tools.batch.pipeline import (
    WORKFLOW_EXTENSION,
    BatchWorkflow,
    PipelineStep,
    load_workflow,
    run_steps,
    save_workflow,
    steps_from_operations,
    workflow_path_for,
)
from planetary_tools.io.loader import (
    load_image,
    save_channel,
    save_image,
)
from planetary_tools.filters.registry import FILTERS
from planetary_tools.ui.batch_dialog import BatchDialog
from planetary_tools.ui.busy import BusyState, busy_cursor, cancellable, run_waiting
from planetary_tools.ui.clipboard import (
    document_from_qimage, image_file_from_mime, qimage_from_document,
)
from planetary_tools.ui.file_dialog import QFileDialog
from planetary_tools.ui.file_drop import ImageDropTarget
from planetary_tools.ui.floating_resize import FloatingResizeBorder
from planetary_tools.ui.file_filters import image_file_filters, save_path_for_filter
from planetary_tools.ui.canvas import ZOOM_LEVELS, ImageCanvas
from planetary_tools.ui.caption_dialog import CaptionDialog
from planetary_tools.ui.animate_dialog import AnimateDialog
from planetary_tools.ui.align_rgb_dialog import AlignRgbDialog
from planetary_tools.ui.field_derotate_dialog import FieldDerotateDialog
from planetary_tools.ui.compose_dialog import RGBComposeDialog
from planetary_tools.ui.curves_dialog import CurvesDialog
from planetary_tools.ui.fft_denoise_dialog import FftDenoiseDialog
from planetary_tools.ui.optical_correction_dialog import OpticalCorrectionDialog
from planetary_tools.ui.dialogs import (
    FILTER_PANEL_WIDTH,
    AdaptiveDeconvDialog,
    ColourMatrixDialog,
    ExtractComponentDialog,
    LevelsDialog,
    MergeWaveletDetailDialog,
    MoonEnhanceDialog,
    DeglowDialog,
    # InstantFilterDialog,
    SaturationVibranceDialog,
    StretchContrastDialog,
    WaveletDenoiseDialog,
    WaveletSharpenDialog,
    WienerDeconvDialog,
    _FilterDialog,
)
from planetary_tools.ui.preview import (
    PreviewController, array_to_display_rgb, difference_display_rgb, display_srgb,
    luminance_display_rgb,
)
from planetary_tools.ui.crop_dialog import CropImageDialog
from planetary_tools.ui.rotate_dialog import RotateImageDialog
from planetary_tools.ui.scale_dialog import ScaleImageDialog
from planetary_tools.ui.update_dialog import UpdateCheckDialog, check_at_startup, set_check_at_startup
from planetary_tools.ui.value_slider import guard_combo_wheels
from planetary_tools.ui.recent_files import (
    add_recent,
    last_open_directory,
    last_save_filter,
    list_recent,
    remember_open_path,
    remember_save_filter,
    remember_save_path,
    remember_save_workflow_with_image,
    remove_recent,
    save_workflow_with_image,
)

# Rec. 601 luma weights, used to derive a missing RGB channel from the other two.
_LUMA_WEIGHTS = {"Red": 0.299, "Green": 0.587, "Blue": 0.114}

# Preferred reference channel order when aligning compose-from-files channels.
_ALIGN_PRIORITY = ("Green", "Red", "Blue")


def _compose_channels(assignment: dict[str, str], align: bool) -> np.ndarray:
    """Load, optionally align, and stack the channel files as one RGB image."""
    channels: dict[str, np.ndarray] = {}
    for name, path in assignment.items():
        channels[name] = load_image(path, pin_noise=False).data[..., 0]
    if len({arr.shape for arr in channels.values()}) != 1:
        raise ValueError("All channel images must have identical dimensions.")
    if align and len(channels) > 1:
        reference_name = next(
            name for name in _ALIGN_PRIORITY if name in channels
        )
        reference = channels[reference_name]
        for name in list(channels.keys()):
            if name != reference_name:
                channels[name] = align_channel(reference, channels[name])
    if len(channels) == 2:
        missing = ({"Red", "Green", "Blue"} - channels.keys()).pop()
        name_a, name_b = channels.keys()
        w_a, w_b = _LUMA_WEIGHTS[name_a], _LUMA_WEIGHTS[name_b]
        calculated = (
            w_a * channels[name_a] + w_b * channels[name_b]
        ) / (w_a + w_b)
        channels[missing] = calculated.astype(np.float32)
    return np.stack(
        [channels["Red"], channels["Green"], channels["Blue"]], axis=-1
    ).astype(np.float32)


class _WorkflowWorker(QThread):
    """Runs a batch workflow's steps on the open image, off the GUI thread."""

    step_started = pyqtSignal(int)
    step_done = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, data: np.ndarray, is_grayscale: bool, steps: list[PipelineStep],
                 parent=None) -> None:
        super().__init__(parent)
        self._data = data
        self._is_grayscale = is_grayscale
        self._steps = steps
        self._cancel = threading.Event()
        self._current = 0

    def cancel(self) -> None:
        """Stop after the step in progress, discarding its result."""
        self._cancel.set()

    def run(self) -> None:
        def started(index, _step):
            self._current = index
            self.step_started.emit(index)
        try:
            run_steps(self._data, self._is_grayscale, self._steps, on_start=started,
                      on_step=lambda i, _step, result: self.step_done.emit(i, result),
                      cancelled=self._cancel.is_set)
        except Exception as exc:
            self.failed.emit(self._current, str(exc))


def _platform_window_drag() -> bool:
    """Whether Qt drags floating panels as a window-system drag (Wayland)."""
    return QGuiApplication.platformName().lower().startswith("wayland")


class _ToolDock(QDockWidget):
    closed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAutoFillBackground(True)
        self._panel_width: int | None = None
        self._panel_key: str | None = None
        self._floating_size: QSize | None = None
        self._restoring_size = False
        self._redock_refresh = QTimer(self)
        self._redock_refresh.setSingleShot(True)
        self._redock_refresh.timeout.connect(self._refresh_after_redock)
        self.topLevelChanged.connect(self._on_top_level_changed)
        self._update_button_tooltips()
        self._resize_border = FloatingResizeBorder(self)

    def _update_button_tooltips(self) -> None:
        float_button = self.findChild(QAbstractButton, "qt_dockwidget_floatbutton")
        if float_button is not None:
            float_button.setToolTip(
                "Reattach panel to the main window."
                if self.isFloating()
                else "Undock panel into a separate window."
            )
        close_button = self.findChild(QAbstractButton, "qt_dockwidget_closebutton")
        if close_button is not None:
            close_button.setToolTip("Close panel and cancel unapplied changes.")

    def set_panel_width(self, width: int, panel_key: str | None = None) -> None:
        """Keep docked controls compact, but let floating panels grow freely."""
        self.finish_panel()
        self._panel_key = panel_key
        if panel_key:
            saved = QSettings().value(f"floatingPanels/{panel_key}/size")
            if isinstance(saved, QSize) and saved.width() > 0 and saved.height() > 0:
                self._floating_size = saved
        self._panel_width = width
        self._restoring_size = True
        try:
            self._update_width_constraint()
        finally:
            self._restoring_size = False
        if self.isFloating() and self.isVisible():
            self._restore_floating_size()

    def _save_floating_size(self) -> None:
        if self._panel_key and self._floating_size is not None:
            settings = QSettings()
            settings.setValue(f"floatingPanels/{self._panel_key}/size", self._floating_size)
            settings.sync()

    def finish_panel(self) -> None:
        """Save before removing controls, whose layout changes can resize the dock."""
        self._save_floating_size()
        self._panel_key = None
        self._floating_size = None

    def _restore_floating_size(self) -> None:
        if self._floating_size is None:
            return
        self._restoring_size = True
        try:
            self.layout().activate()
            size = QSize(self._floating_size)
            screen = self.screen()
            if screen is not None:
                # A different monitor or display scale may have less room.
                frame = self.frameGeometry().size() - self.size()
                size = size.boundedTo(screen.availableGeometry().size() - frame)
            size = size.expandedTo(self.minimumSizeHint()).expandedTo(self.minimumSize())
            self.resize(size)
        finally:
            self._restoring_size = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if (self._panel_key and not self._restoring_size and self.isFloating()
                and self.isVisible() and not self.isMaximized() and not self.isFullScreen()):
            self._floating_size = QSize(event.size())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.isFloating():
            self._restore_floating_size()

    def hideEvent(self, event) -> None:
        self._save_floating_size()
        super().hideEvent(event)

    def _update_width_constraint(self) -> None:
        if self._panel_width is None:
            return
        if self.isFloating():
            self.setMaximumWidth(16777215)  # Qt's QWIDGETSIZE_MAX
            self.setMinimumWidth(self._panel_width)
        else:
            self.setFixedWidth(self._panel_width)

    def _on_top_level_changed(self, floating: bool) -> None:
        if not floating:
            self._save_floating_size()
        self._restoring_size = True
        try:
            self._update_width_constraint()
        finally:
            self._restoring_size = False
        self._update_button_tooltips()
        if floating:
            self._redock_refresh.stop()
            self._restore_floating_size()
        else:
            # Repaint after Qt has finished switching the floating window
            # back into the main window's backing store.
            self._redock_refresh.start(0)

    def _refresh_after_redock(self) -> None:
        if self.isFloating() or not self.isVisible():
            return
        self.update()
        if self.widget() is not None:
            self.widget().update()
        if self.parentWidget() is not None:
            self.parentWidget().update()

    def event(self, event: QEvent) -> bool:
        grabber = QWidget.mouseGrabber()
        handled = super().event(event)
        # On Wayland, Qt drags the panel by its title bar as a window-system
        # drag that runs to the drop within this mouse move, then grabs the
        # mouse for a drag already over, and never releases it. Until the
        # next click every move then goes to the panel itself, so the cursor
        # of whatever was under the pointer, such as the resize border's,
        # stays as it moves on.
        if (event.type() == QEvent.Type.MouseMove and grabber is not self
                and QWidget.mouseGrabber() is self and _platform_window_drag()):
            self.releaseMouse()
        return handled

    def closeEvent(self, event: QCloseEvent) -> None:
        super().closeEvent(event)
        if event.isAccepted():
            self.closed.emit()


class MainWindow(QMainWindow):
    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Not during the resize itself: on Wayland, restoring the layout
        # there makes Qt drop the window's next resize.
        QTimer.singleShot(0, self._settle_layout)

    def _settle_layout(self) -> None:
        """Lay the window out again if Qt still holds a panel drag's layout.

        Dragging a panel out by its title bar can leave Qt keeping the layout
        it saved for the drag, and the window then stops laying out: the
        canvas ignores window resizes and the panel cannot redock. The layout
        then no longer reaches the window's bottom-right corner (it starts
        below the menu bar). Restoring the window's own state clears it. No panel drag runs while the window resizes or redocks a
        panel, so nothing still needs the saved layout.
        """
        layout = self.layout()
        if layout is None or layout.geometry().bottomRight() == self.rect().bottomRight():
            return
        dock = getattr(self, "_filter_dock", None)
        # Restoring also places a floating panel where it was saved; keep it
        # where it is now.
        floating = dock.geometry() if dock is not None and dock.isFloating() else None
        self.restoreState(self.saveState())
        if floating is not None:
            dock.setGeometry(floating)
        layout.invalidate()
        layout.activate()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Planetary Tools")
        self.resize(1200, 800)
        # Avoid animating a dock while its native floating surface is being
        # replaced, which can leave stale/transparent areas after redocking.
        self.setAnimated(False)

        self._document: ImageDocument | None = None
        self._active_filter_dlg: _FilterDialog | None = None
        # (original array, its sRGB) for Show difference, reused across previews.
        self._difference_base: tuple[np.ndarray, np.ndarray] | None = None
        self._filter_dialog_open = False
        self._active_tool_dlg: QDialog | None = None
        self._undo = UndoManager(on_change=self._update_undo_actions)
        self._preview = PreviewController(parent=self)
        self._preview_busy = BusyState()
        self._preview.preview_updated.connect(self._refresh_canvas_display)
        self._preview.preview_failed.connect(self._on_preview_failed)
        self._preview.busy_changed.connect(self._on_preview_busy)

        self._canvas = ImageCanvas()
        self._canvas.zoom_changed.connect(self._sync_zoom_combo)
        self.setCentralWidget(self._canvas)
        self._image_drop = ImageDropTarget(self, lambda paths: self._open_path(paths[0]), single=True)
        self._canvas_drop = ImageDropTarget(
            self._canvas.viewport(), lambda paths: self._open_path(paths[0]), single=True,
        )
        self._canvas.setToolTip("Drop one image file here to open it.")

        self._filter_dock = _ToolDock(self)
        self._filter_dock.setObjectName("FilterDock")
        self._filter_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self._filter_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._filter_host = QWidget()
        self._filter_host.setAutoFillBackground(True)
        self._filter_host_layout = QVBoxLayout(self._filter_host)
        self._filter_host_layout.setContentsMargins(8, 8, 8, 8)
        # Scroll rather than cut off a panel taller than the dock; a panel's
        # full height as the dock's minimum pushed the window past the screen.
        self._filter_scroll = QScrollArea()
        self._filter_scroll.setWidgetResizable(True)
        self._filter_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._filter_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._filter_scroll.setWidget(self._filter_host)
        self._filter_dock.setWidget(self._filter_scroll)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._filter_dock)
        self._filter_dock.hide()
        self._filter_dock.topLevelChanged.connect(
            lambda floating: floating or QTimer.singleShot(0, self._settle_layout))
        self._filter_loop: QEventLoop | None = None
        self._filter_accepted = False

        self._status = QStatusBar()
        self.setStatusBar(self._status)

        self._build_toolbar()
        self._build_menus()
        self._update_actions()
        self._status.showMessage("Open an image to begin. All images are stored as 32-bit float linear colour.")

    def _build_toolbar(self) -> None:
        bar = QToolBar("View")
        bar.setObjectName("ViewToolBar")  # Lets the window save its state.
        bar.setMovable(False)
        self.addToolBar(bar)

        self._zoom_combo = QComboBox()
        self._custom_zoom_idx: int | None = None
        for z in ZOOM_LEVELS:
            self._zoom_combo.addItem(f"{int(z * 100)}%", z)
        self._zoom_combo.setCurrentText("100%")
        self._zoom_combo.currentIndexChanged.connect(self._on_zoom_combo)
        bar.addWidget(QLabel(" Zoom: "))
        bar.addWidget(self._zoom_combo)

        fit_act = QAction("Fit", self)
        fit_act.setToolTip("Fit the image to the window.")
        fit_act.triggered.connect(self._canvas.zoom_to_fit)
        bar.addAction(fit_act)

        actual_act = QAction("100%", self)
        actual_act.setToolTip("Reset the zoom level to 100%.")
        actual_act.triggered.connect(lambda: self._canvas.set_zoom(1.0))
        bar.addAction(actual_act)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self._open_act = QAction("&Open…", self)
        self._open_act.setShortcut(QKeySequence.StandardKey.Open)
        self._open_act.setToolTip("Open an image file for editing.")
        self._open_act.triggered.connect(self._open_file)
        file_menu.addAction(self._open_act)

        self._recent_menu = QMenu("Open &Recent", self)
        self._recent_menu.setToolTipsVisible(True)
        self._recent_menu.aboutToShow.connect(self._populate_recent_menu)
        file_menu.addMenu(self._recent_menu)

        self._save_act = QAction("&Save", self)
        self._save_act.setShortcut(QKeySequence.StandardKey.Save)
        self._save_act.setToolTip("Save changes to the current file.")
        self._save_act.triggered.connect(self._save_file)
        file_menu.addAction(self._save_act)

        self._save_as_act = QAction("Save &As…", self)
        self._save_as_act.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self._save_as_act.setToolTip(
            "Save the current image to a new file, choosing format and bit depth."
        )
        self._save_as_act.triggered.connect(self._save_file_as)
        file_menu.addAction(self._save_as_act)

        self._save_workflow_act = QAction("Save &Workflow With Image", self)
        self._save_workflow_act.setCheckable(True)
        self._save_workflow_act.setChecked(save_workflow_with_image())
        self._save_workflow_act.setToolTip(
            "When saving, also save the edits applied to the image as a batch "
            "workflow (.ptbatch) beside it, with the same name, as the batch "
            "Current workflow button would build it."
        )
        self._save_workflow_act.toggled.connect(remember_save_workflow_with_image)
        file_menu.addAction(self._save_workflow_act)

        file_menu.addSeparator()
        self._batch_act = QAction("&Batch Processing…", self)
        self._batch_act.setToolTip(
            "Apply one or more filters to every image in a folder."
        )
        self._batch_act.triggered.connect(self._run_batch)
        file_menu.addAction(self._batch_act)

        self._apply_workflow_act = QAction("A&pply Workflow to Image…", self)
        self._apply_workflow_act.setToolTip(
            "Choose a saved batch workflow (.ptbatch) and run its steps on the "
            "open image, in order. Each step is its own undo entry; Cancel "
            "stops after the step in progress."
        )
        self._apply_workflow_act.triggered.connect(self._apply_workflow_to_image)
        file_menu.addAction(self._apply_workflow_act)

        file_menu.addSeparator()
        self._close_act = QAction("&Close", self)
        self._close_act.setShortcut(QKeySequence.StandardKey.Close)
        self._close_act.setToolTip("Close the current image, keeping Planetary Tools open.")
        self._close_act.triggered.connect(self._close_document)
        file_menu.addAction(self._close_act)
        quit_act = QAction("&Quit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.setToolTip("Close Planetary Tools.")
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)
        file_menu.setToolTipsVisible(True)

        edit_menu = self.menuBar().addMenu("&Edit")
        self._undo_act = QAction("&Undo", self)
        self._undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        self._undo_act.setToolTip("Undo the last change.")
        self._undo_act.triggered.connect(self._undo_action)
        edit_menu.addAction(self._undo_act)

        self._redo_act = QAction("&Redo", self)
        self._redo_act.setShortcut(QKeySequence.StandardKey.Redo)
        self._redo_act.setToolTip("Redo the last undone change.")
        self._redo_act.triggered.connect(self._redo_action)
        edit_menu.addAction(self._redo_act)

        edit_menu.addSeparator()
        self._copy_act = QAction("&Copy Image", self)
        self._copy_act.setShortcut(QKeySequence.StandardKey.Copy)
        self._copy_act.setToolTip(
            "Copy the image to the clipboard as 16-bit sRGB, without any "
            "tool preview that has not been applied."
        )
        self._copy_act.triggered.connect(self._copy_image)
        edit_menu.addAction(self._copy_act)

        self._paste_act = QAction("&Paste Image", self)
        self._paste_act.setShortcut(QKeySequence.StandardKey.Paste)
        self._paste_act.setToolTip(
            "Open the clipboard's image as a new untitled image, or open a "
            "copied image file."
        )
        self._paste_act.triggered.connect(self._paste_image)
        edit_menu.addAction(self._paste_act)

        edit_menu.addSeparator()
        self._scale_act = QAction("&Scale Image…", self)
        self._scale_act.setToolTip(
            "Resize the image by percentage, width, or height."
        )
        self._scale_act.triggered.connect(self._run_scale_image)
        edit_menu.addAction(self._scale_act)

        self._rotate_act = QAction("&Rotate Image…", self)
        self._rotate_act.setToolTip(
            "Rotate or flip the image with high-quality bicubic resampling. Positive "
            "angles are counter-clockwise; the canvas expands to fit unless "
            "cropped."
        )
        self._rotate_act.triggered.connect(self._run_rotate_image)
        edit_menu.addAction(self._rotate_act)

        self._crop_act = QAction("&Crop/Expand Image…", self)
        self._crop_act.setToolTip(
            "Crop or expand the image. A dashed outline on the canvas shows "
            "the proposed canvas. Sizes larger than the image pad with black. "
            "Offsets are from the image centre; Autocrop finds the central object."
        )
        self._crop_act.triggered.connect(self._run_crop_image)
        edit_menu.addAction(self._crop_act)
        edit_menu.setToolTipsVisible(True)

        enhance_menu = self.menuBar().addMenu("&Enhance")
        self._sharpen_act = QAction("Wavelet &Sharpen…", self)
        self._sharpen_act.setToolTip(
            "Sharpen fine detail using multi-scale wavelet decomposition."
        )
        self._sharpen_act.triggered.connect(self._run_wavelet_sharpen)
        enhance_menu.addAction(self._sharpen_act)

        self._denoise_act = QAction("Wavelet &Denoise…", self)
        self._denoise_act.setToolTip(
            "Reduce noise using multi-scale wavelet decomposition."
        )
        self._denoise_act.triggered.connect(self._run_wavelet_denoise)
        enhance_menu.addAction(self._denoise_act)

        self._fft_denoise_act = QAction("&FFT Denoise…", self)
        self._fft_denoise_act.setToolTip("Reduce frequency-domain noise with a smooth cutoff and automatic starting points.")
        self._fft_denoise_act.triggered.connect(self._run_fft_denoise)
        enhance_menu.addAction(self._fft_denoise_act)

        self._deconv_act = QAction("Adaptive &Deconvolution…", self)
        self._deconv_act.setToolTip(
            "Sharpen detail using adaptive deconvolution, useful for final sharpening."
        )
        self._deconv_act.triggered.connect(self._run_adaptive_deconv)
        enhance_menu.addAction(self._deconv_act)

        self._moon_enhance_act = QAction("&Moon Enhance…", self)
        self._moon_enhance_act.setToolTip(
            "Detect faint moons outside the planet and brighten them "
            "without lifting the disk."
        )
        self._moon_enhance_act.triggered.connect(self._run_moon_enhance)
        enhance_menu.addAction(self._moon_enhance_act)

        self._deglow_act = QAction("De&glow…", self)
        self._deglow_act.setToolTip("Reduce diffuse glow around the planet while protecting the disk and rings.")
        self._deglow_act.triggered.connect(self._run_deglow)
        enhance_menu.addAction(self._deglow_act)

        # Wiener deconvolution is implemented but not exposed: weaker denoise
        # than wavelet for typical planetary stacks. Re-enable when improved.
        self._wiener_act = QAction("&Wiener Deconvolution…", self)
        self._wiener_act.setToolTip(
            "PSF deconvolution denoising. (Disabled — not as effective as wavelet denoise.)"
        )
        self._wiener_act.triggered.connect(self._run_wiener_deconv)
        self._wiener_act.setEnabled(False)
        self._wiener_act.setVisible(False)
        enhance_menu.addAction(self._wiener_act)

        enhance_menu.addSeparator()
        self._merge_detail_act = QAction("&Merge Wavelet Detail…", self)
        self._merge_detail_act.setToolTip(
            "Load an aligned higher resolution (eg. NIR) image to merge its detail into a colour image."
        )
        self._merge_detail_act.triggered.connect(self._run_merge_wavelet_detail)
        enhance_menu.addAction(self._merge_detail_act)
        enhance_menu.setToolTipsVisible(True)

        colours_menu = self.menuBar().addMenu("&Colours")
        self._stretch_act = QAction("Stretch Contrast &OKLab…", self)
        self._stretch_act.setToolTip(
            "Stretch contrast in OKLab lightness while preserving colour."
        )
        self._stretch_act.triggered.connect(self._run_stretch)
        colours_menu.addAction(self._stretch_act)

        self._colour_matrix_act = QAction("Colour Correction &Matrix…", self)
        self._colour_matrix_act.setToolTip(
            "Apply a 3×3 colour correction matrix, with predefined camera matrices available."
        )
        self._colour_matrix_act.triggered.connect(self._run_colour_matrix)
        colours_menu.addAction(self._colour_matrix_act)

        self._saturation_act = QAction("Saturation && &Vibrance…", self)
        self._saturation_act.setToolTip(
            "Adjust overall saturation and targeted vibrance."
        )
        self._saturation_act.triggered.connect(self._run_saturation_vibrance)
        colours_menu.addAction(self._saturation_act)

        self._levels_act = QAction("&Levels…", self)
        self._levels_act.setToolTip("Adjust per-channel black and white points.")
        self._levels_act.triggered.connect(self._run_levels)
        colours_menu.addAction(self._levels_act)

        self._curves_act = QAction("&Curves…", self)
        self._curves_act.setToolTip("Adjust Value and colour channels using editable tonal curves.")
        self._curves_act.triggered.connect(self._run_curves)
        colours_menu.addAction(self._curves_act)

        self._extract_component_act = QAction("E&xtract Component…", self)
        self._extract_component_act.setToolTip(
            "Extract BT.709 or OKLab luminance, RGB mean, RGB, or CMY as greyscale, or invert the image."
        )
        self._extract_component_act.triggered.connect(self._run_extract_component)
        colours_menu.addAction(self._extract_component_act)

        self._align_rgb_act = QAction("&Align RGB…", self)
        self._align_rgb_act.setToolTip(
            "Align red and blue to green with adjustable brightness masking and derotation."
        )
        self._align_rgb_act.triggered.connect(self._run_align_rgb)
        colours_menu.addAction(self._align_rgb_act)

        colours_menu.addSeparator()
        self._rgb_decompose_act = QAction("RGB &Decompose to Files…", self)
        self._rgb_decompose_act.setToolTip(
            "Save the red, green, and blue channels of the current image as separate files.\n"
            "The chosen filename will have -red, -green, and -blue appended before the extension."
        )
        self._rgb_decompose_act.triggered.connect(self._run_rgb_decompose)
        colours_menu.addAction(self._rgb_decompose_act)

        self._rgb_compose_act = QAction("RGB &Compose from Files…", self)
        self._rgb_compose_act.setToolTip(
            "Combine 2 or 3 separate channel image files into a single colour "
            "image. Files may be in different folders."
        )
        self._rgb_compose_act.triggered.connect(self._run_rgb_compose)
        colours_menu.addAction(self._rgb_compose_act)

        colours_menu.setToolTipsVisible(True)

        tools_menu = self.menuBar().addMenu("&Tools")
        self._caption_act = QAction("&Caption…", self)
        self._caption_act.setToolTip("Add a caption with a system font, text colour and border inset.")
        self._caption_act.triggered.connect(self._run_caption)
        tools_menu.addAction(self._caption_act)
        self._field_derot_act = QAction("&Derotate/Align…", self)
        self._field_derot_act.setToolTip(
            "Align stacked stills to a chosen reference by best luminance "
            "match. Rotation (derotation) is optional; uncheck it to shift "
            "only. Not WinJUPOS CM derotation."
        )
        self._field_derot_act.triggered.connect(self._run_field_derotate)
        tools_menu.addAction(self._field_derot_act)
        self._optical_act = QAction("Correct &Optical Aberrations…", self)
        self._optical_act.setToolTip(
            "Use a small moon as the image's point spread function to correct "
            "coma and trefoil blur. Auto-selects the most suitable moons, or "
            "click one on the image."
        )
        self._optical_act.triggered.connect(self._run_optical_correction)
        tools_menu.addAction(self._optical_act)
        self._animate_act = QAction("&Animate…", self)
        self._animate_act.setToolTip(
            "Write a looping GIF, animated PNG, WebP, or MP4 video from a sequence of stills, with optional motion interpolation."
        )
        self._animate_act.triggered.connect(self._run_animate)
        tools_menu.addAction(self._animate_act)
        tools_menu.setToolTipsVisible(True)

        # self._lum_act = QAction("OKLab &Luminance", self)
        # self._lum_act.triggered.connect(self._run_luminance)
        # colours_menu.addAction(self._lum_act)
        #
        # colours_menu.addSeparator()
        # self._decompose_act = QAction("OKLab &Decompose…", self)
        # self._decompose_act.triggered.connect(self._run_decompose)
        # colours_menu.addAction(self._decompose_act)
        #
        # self._compose_act = QAction("OKLab &Compose…", self)
        # self._compose_act.triggered.connect(self._run_compose)
        # colours_menu.addAction(self._compose_act)
        # self._compose_act.setEnabled(True)

        view_menu = self.menuBar().addMenu("&View")
        zoom_in = QAction("Zoom &In", self)
        zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        zoom_in.setToolTip("Increase the zoom level.")
        zoom_in.triggered.connect(lambda: self._canvas.set_zoom(self._canvas.zoom * 1.25))
        view_menu.addAction(zoom_in)

        zoom_out = QAction("Zoom &Out", self)
        zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        zoom_out.setToolTip("Decrease the zoom level.")
        zoom_out.triggered.connect(lambda: self._canvas.set_zoom(self._canvas.zoom / 1.25))
        view_menu.addAction(zoom_out)

        actual = QAction("&Actual Size (100%)", self)
        actual.setShortcut(QKeySequence("Ctrl+0"))
        actual.setToolTip("Reset the zoom level to 100%.")
        actual.triggered.connect(lambda: self._canvas.set_zoom(1.0))
        view_menu.addAction(actual)

        fit = QAction("&Fit to Window", self)
        fit.setToolTip("Fit the entire image in the window.")
        fit.triggered.connect(self._canvas.zoom_to_fit)
        view_menu.addAction(fit)
        view_menu.setToolTipsVisible(True)

        help_menu = self.menuBar().addMenu("&Help")
        about_act = QAction("&About Planetary Tools", self)
        about_act.setToolTip("Show version and author information.")
        about_act.triggered.connect(self._show_about)
        help_menu.addAction(about_act)
        updates_act = QAction("Check for &Updates…", self)
        updates_act.setToolTip("Check GitHub releases for a newer version of Planetary Tools.")
        updates_act.triggered.connect(self._check_for_updates)
        help_menu.addAction(updates_act)
        startup_updates_act = QAction("Check for Updates at &Startup", self)
        startup_updates_act.setCheckable(True)
        startup_updates_act.setChecked(check_at_startup())
        startup_updates_act.setToolTip("Quietly check GitHub releases when Planetary Tools starts, "
                                       "showing a notice only when a newer version is available.")
        startup_updates_act.toggled.connect(set_check_at_startup)
        help_menu.addAction(startup_updates_act)
        help_menu.setToolTipsVisible(True)

        # Keep the existing command groups, sorting by visible labels rather
        # than Qt's ampersand markers for keyboard mnemonics.
        def label_key(action: QAction) -> str:
            label = action.text().replace("&&", "\0").replace("&", "").replace("\0", "&")
            return label.removesuffix("…").removesuffix("...").strip().casefold()

        for menu in (file_menu, edit_menu, enhance_menu, colours_menu, tools_menu,
                     help_menu):
            actions = menu.actions()
            ordered: list[QAction] = []
            group: list[QAction] = []
            for action in actions:
                if action.isSeparator():
                    ordered.extend(group if self._undo_act in group else sorted(group, key=label_key))
                    ordered.append(action)
                    group = []
                else:
                    group.append(action)
            ordered.extend(group if self._undo_act in group else sorted(group, key=label_key))
            for action in actions:
                menu.removeAction(action)
            menu.addActions(ordered)

    def _check_for_updates(self) -> None:
        dialog = self.findChild(UpdateCheckDialog)
        if dialog is not None and not dialog.isVisible():
            # Replace a pending quiet startup check with the interactive one.
            dialog.reject()
            dialog = None
        if dialog is None:
            dialog = UpdateCheckDialog(self)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def check_for_updates_at_startup(self) -> None:
        if check_at_startup() and self.findChild(UpdateCheckDialog) is None:
            UpdateCheckDialog(self, quiet=True)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About Planetary Tools",
            f"Planetary Tools {__version__}\nby Con Kolivas <kernel@kolivas.org>\nLicense: GPLv3",
        )

    def _update_actions(self) -> None:
        has_doc = self._document is not None
        for act in (
            self._save_act, self._save_as_act, self._close_act, self._copy_act,
            self._scale_act, self._rotate_act,
            self._apply_workflow_act,
            self._crop_act, self._caption_act, self._optical_act,
            self._sharpen_act, self._denoise_act, self._fft_denoise_act, self._deconv_act,
            self._moon_enhance_act, self._deglow_act, self._merge_detail_act,
            self._stretch_act, self._colour_matrix_act, self._saturation_act,
            self._levels_act, self._curves_act, self._extract_component_act, self._rgb_decompose_act,
            self._align_rgb_act,
            # self._lum_act, self._decompose_act,
        ):
            act.setEnabled(has_doc)
        self._update_undo_actions()

    def _update_undo_actions(self) -> None:
        stack = self._undo.stack
        for action, verb, enabled, label in (
            (self._undo_act, "Undo", stack.can_undo(), stack.undo_label()),
            (self._redo_act, "Redo", stack.can_redo(), stack.redo_label()),
        ):
            text = f"{verb} {label}".rstrip() if enabled else verb
            action.setEnabled(enabled)
            # Operation names can contain a literal ampersand (Saturation & Vibrance).
            action.setText(text.replace("&", "&&"))
            action.setToolTip(text)

    def _on_preview_busy(self, busy: bool) -> None:
        self._preview_busy.set(busy)
        if busy:
            self._status.showMessage("Updating preview…")
        elif self._status.currentMessage() == "Updating preview…":
            # Clear only our own message so failure/save texts survive.
            self._status.clearMessage()

    def _on_preview_failed(self, message: str) -> None:
        self._status.showMessage(f"Preview failed: {message}")

    def _refresh_canvas_display(self) -> None:
        with busy_cursor():
            self._show_canvas_display()

    def _show_canvas_display(self) -> None:
        if self._document is None:
            return
        if self._preview.is_active:
            data = self._preview.display_data()
            if data is not None:
                dlg = self._active_filter_dlg
                original = self._preview.original_data()
                is_diff = bool(
                    dlg is not None and dlg.difference_shown() and original is not None
                    and data is not original and data.shape == original.shape
                )
                is_luma = (not is_diff and dlg is not None and dlg.luminance_view_shown())
                mode = "diff" if is_diff else ("luma" if is_luma else "normal")
                cache = getattr(self, "_display_rgb_cache", None)
                if cache is None:
                    cache = self._display_rgb_cache = {}
                key = (id(data), mode)
                hit = cache.get(key)
                if hit is not None and hit[0] is data:
                    self._canvas.show_rgb_uint8(hit[1])
                    return
                if is_diff:
                    rgb = self._difference_rgb(data)
                elif is_luma:
                    rgb = luminance_display_rgb(data)
                else:
                    rgb = array_to_display_rgb(data, data.ndim == 2)
                if rgb is not None:
                    while len(cache) >= 4:
                        cache.pop(next(iter(cache)))
                    cache[key] = (data, rgb)
                    self._canvas.show_rgb_uint8(rgb)
                    return
        self._canvas.refresh()

    def _difference_rgb(self, data: np.ndarray | None) -> np.ndarray | None:
        """Show-difference display of a filter preview, or None to show it as is."""
        dlg = self._active_filter_dlg
        original = self._preview.original_data()
        if (dlg is None or not dlg.difference_shown() or data is None
                or original is None or data is original or data.shape != original.shape):
            return None
        if self._difference_base is None or self._difference_base[0] is not original:
            self._difference_base = (original, display_srgb(original))
        return difference_display_rgb(self._difference_base[1], data)

    def _sync_zoom_combo(self, zoom: float) -> None:
        pct = f"{int(round(zoom * 100))}%"
        self._zoom_combo.blockSignals(True)
        if self._custom_zoom_idx is not None:
            self._zoom_combo.removeItem(self._custom_zoom_idx)
            self._custom_zoom_idx = None
        idx = self._zoom_combo.findText(pct)
        if idx < 0:
            # Non-preset zoom (Fit, Ctrl+wheel): show it as a temporary
            # entry inserted in sorted position.
            idx = next(
                (i for i in range(self._zoom_combo.count()) if self._zoom_combo.itemData(i) > zoom),
                self._zoom_combo.count(),
            )
            self._zoom_combo.insertItem(idx, pct, zoom)
            self._custom_zoom_idx = idx
        self._zoom_combo.setCurrentIndex(idx)
        self._zoom_combo.blockSignals(False)

    def _on_zoom_combo(self, index: int) -> None:
        if index < 0:
            return
        zoom = self._zoom_combo.itemData(index)
        if zoom is not None:
            self._canvas.set_zoom(float(zoom))

    def _set_document(self, doc: ImageDocument) -> None:
        self._document = doc
        self._undo.clear()
        with busy_cursor():
            self._canvas.set_document(doc)
        self._canvas.set_zoom(1.0)
        self._zoom_combo.setCurrentText("100%")
        self.setWindowTitle(f"Planetary Tools — {doc.title()}")
        self._update_actions()
        self._status.showMessage(
            f"{doc.width}×{doc.height}  {'Greyscale' if doc.is_grayscale else 'RGB'}  "
            f"32-bit float linear"
        )

    def _file_filter(self) -> str:
        return image_file_filters()

    def _save_as_filters(self) -> str:
        return (
            "TIFF float32 (*.tif *.tiff);;"
            "TIFF 16-bit (*.tif *.tiff);;"
            "PNG 16-bit (*.png);;"
            "PNG 8-bit (*.png);;"
            "JPEG (*.jpg *.jpeg);;"
            "All Files (*)"
        )

    def _default_save_as_filter(self) -> str:
        remembered = last_save_filter()
        if remembered in self._save_as_filters().split(";;"):
            return remembered
        if self._document is None:
            return "PNG 16-bit (*.png)"
        if self._document.storage_bits <= 8:
            return "PNG 8-bit (*.png)"
        return "PNG 16-bit (*.png)"

    def _bit_depth_for_save(self, path: str, selected_filter: str) -> int:
        sel = selected_filter.lower()
        if "float32" in sel:
            return 32
        if "png 8-bit" in sel or ("png" in sel and "8-bit" in sel):
            return 8
        if "png 16-bit" in sel or ("png" in sel and "16-bit" in sel):
            return 16
        if "tiff 16-bit" in sel or ("tiff" in sel and "16-bit" in sel):
            return 16
        if "jpeg" in sel:
            return 8
        suffix = Path(path).suffix.lower()
        if suffix in {".tif", ".tiff"}:
            return 16
        if suffix == ".png" and self._document is not None:
            bits = self._document.storage_bits
            return bits if bits in (8, 16) else 16
        return 8

    def _save_as_dialog_options(self) -> QFileDialog.Option:
        # Windows/macOS native dialogs merge filters that share the same
        # extension, so PNG 8-bit and PNG 16-bit collapse to a single entry.
        return QFileDialog.Option.DontUseNativeDialog

    def _write_document(self, path: str, bit_depth: int | None = None) -> None:
        if self._document is None:
            return
        run_waiting(save_image, self._document, path, bit_depth=bit_depth)
        self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
        message = f"Saved {path}"
        if self._save_workflow_act.isChecked():
            message += self._save_workflow_alongside(path, bit_depth)
        self._status.showMessage(message)

    def _save_workflow_alongside(self, image_path: str | Path, bit_depth: int | None) -> str:
        """Save the edits behind the image as a batch workflow beside it; the
        status-bar note on what was saved."""
        steps, skipped = steps_from_operations(self._undo.stack.applied_operations())
        if not steps:
            return "; no edits with a batch step, so no workflow saved"
        depth = bit_depth if bit_depth in (8, 16, 32) else (
            self._document.storage_bits if self._document.storage_bits in (8, 16, 32) else 16)
        path = workflow_path_for(image_path)
        if path.exists() and not self._confirm_replace_workflow(path):
            return f"; existing workflow {path.name} kept"
        try:
            save_workflow(path, BatchWorkflow(steps=steps, bit_depth=depth))
        except Exception as exc:
            QMessageBox.warning(self, "Workflow not saved",
                                f"The image was saved, but its workflow could not be:\n{exc}")
            return "; workflow not saved"
        note = f"; workflow saved to {path.name}"
        if skipped:
            note += f" ({len(skipped)} edit{'s' if len(skipped) > 1 else ''} with no batch step left out)"
        return note

    def _confirm_replace_workflow(self, path: Path) -> bool:
        """Ask before replacing a workflow file; the image is already saved."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Replace Workflow?")
        box.setText(f"{path.name} already exists.")
        box.setInformativeText(
            "Replace it with the workflow for this image? The image itself has "
            "been saved either way."
        )
        replace = box.addButton("Replace", QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton("Keep Existing", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        return box.clickedButton() is replace

    def _populate_recent_menu(self) -> None:
        self._recent_menu.clear()
        paths = list_recent()
        if not paths:
            empty = self._recent_menu.addAction("No recent files")
            empty.setEnabled(False)
            return
        for path in paths:
            label = Path(path).name
            if not Path(path).is_file():
                label = f"{label} (not found)"
            action = self._recent_menu.addAction(label)
            action.setToolTip(path)
            action.setEnabled(Path(path).is_file())
            action.triggered.connect(
                lambda _checked=False, p=path: self._open_recent(p),
            )

    def _open_path(self, path: str | Path, *, confirm_unsaved: bool = True) -> bool:
        if self._guard_filter_dialog(
            "Open Image",
            lambda: self._open_path(path, confirm_unsaved=confirm_unsaved),
        ):
            return False
        if confirm_unsaved and not self._confirm_unsaved_changes(
            "before opening another file"
        ):
            return False
        error = None
        with busy_cursor():  # One hourglass through loading and display.
            try:
                doc = run_waiting(load_image, path)
            except Exception as exc:
                error = exc
            else:
                self._set_document(doc)
        if error is not None:
            QMessageBox.critical(self, "Open failed", str(error))
            return False
        add_recent(path)
        return True

    def _open_recent(self, path: str) -> None:
        if not Path(path).is_file():
            remove_recent(path)
            self._populate_recent_menu()
            QMessageBox.warning(self, "Open failed", f"File not found:\n{path}")
            return
        self._open_path(path)

    def _open_file(self) -> None:
        if self._guard_filter_dialog("Open Image", self._open_file):
            return
        if not self._confirm_unsaved_changes("before opening another file"):
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            last_open_directory(),
            self._file_filter(),
        )
        if not path:
            return
        self._open_path(path, confirm_unsaved=False)

    def _save_as_initial_path(self, selected_filter: str) -> Path:
        """The last open directory and the image's name, in the chosen format."""
        initial_path = Path(last_open_directory())
        if self._document is not None and self._document.path is not None:
            filename = Path(self._document.path).name
            for format_name, extensions in (
                ("png", (".png",)),
                ("jpeg", (".jpg", ".jpeg")),
                ("tiff", (".tif", ".tiff")),
            ):
                if format_name in selected_filter.lower():
                    if Path(filename).suffix.lower() not in extensions:
                        filename = str(Path(filename).with_suffix(extensions[0]))
                    break
            initial_path /= filename
        return initial_path

    def _try_save_document_as(self) -> bool:
        if self._document is None:
            return True
        selected_filter = self._default_save_as_filter()
        initial_path = self._save_as_initial_path(selected_filter)
        workflow_box = QCheckBox("Save workflow with image (.ptbatch)")
        workflow_box.setToolTip(self._save_workflow_act.toolTip())
        workflow_box.setChecked(self._save_workflow_act.isChecked())
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Save Image As",
            str(initial_path),
            self._save_as_filters(),
            selected_filter,
            options=self._save_as_dialog_options(),
            option=workflow_box,
        )
        if not path:
            return False
        # Read before the dialog (which owns the box) is deleted.
        self._save_workflow_act.setChecked(workflow_box.isChecked())
        if selected:
            selected_filter = selected
        remember_save_filter(selected_filter)
        chosen_path = path
        path = save_path_for_filter(path, selected_filter)
        if path != chosen_path and Path(path).exists():
            reply = QMessageBox.question(
                self, "Overwrite existing file?", f"{path} already exists. Overwrite it?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False
        bit_depth = self._bit_depth_for_save(path, selected_filter)
        try:
            self._write_document(path, bit_depth)
            remember_save_path(path)
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False

    def _try_save_document(self) -> bool:
        if self._document is None:
            return True
        if self._document.path is None:
            return self._try_save_document_as()
        try:
            self._write_document(str(self._document.path))
            return True
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", str(exc))
            return False

    def _save_file(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Save", self._save_file):
            return
        self._try_save_document()

    def _save_file_as(self) -> None:
        if self._guard_filter_dialog("Save As", self._save_file_as):
            return
        self._try_save_document_as()

    def _confirm_unsaved_changes(self, action: str) -> bool:
        if self._document is None or not self._document.modified:
            return True

        name = self._document.path.name if self._document.path else "Untitled"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved changes")
        box.setText(f'Save changes to "{name}" {action}?')
        save_btn = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        save_as_btn = box.addButton("Save As…", QMessageBox.ButtonRole.ActionRole)
        discard_btn = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()

        clicked = box.clickedButton()
        if clicked == cancel_btn:
            return False
        if clicked == discard_btn:
            return True
        if clicked == save_btn:
            return self._try_save_document()
        if clicked == save_as_btn:
            return self._try_save_document_as()
        return False

    def _close_document(self) -> None:
        if self._guard_filter_dialog("Close", self._close_document):
            return
        if self._document is None or not self._confirm_unsaved_changes("before closing"):
            return
        self._document = None
        self._undo.clear()
        self._canvas.set_document(None)
        self.setWindowTitle("Planetary Tools")
        self._status.clearMessage()
        self._update_actions()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._confirm_unsaved_changes("before closing"):
            self._on_filter_dock_closed()
            event.accept()
        else:
            event.ignore()

    def _clear_filter_panel(self) -> None:
        self._filter_dock.finish_panel()
        while self._filter_host_layout.count():
            item = self._filter_host_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _on_filter_dock_closed(self) -> None:
        # Floating and redocking can temporarily hide the dock; only an
        # explicit close should cancel the active operation.
        if self._active_tool_dlg is not None:
            self._active_tool_dlg.reject()
            return
        if (
            self._filter_dialog_open
            and self._filter_loop is not None
            and self._filter_loop.isRunning()
        ):
            self._filter_accepted = False
            self._filter_loop.quit()

    def _resolve_active_filter_dialog(self, new_label: str) -> bool:
        """Ask whether to apply or cancel the open filter before switching.

        Returns True if the open dialog was closed (applied or cancelled)
        and the new one should be opened, False to keep the current dialog.
        """
        tool_dlg = self._active_tool_dlg
        active = self._active_filter_dlg
        if tool_dlg is None and (active is None or self._filter_loop is None):
            return False
        current = tool_dlg.windowTitle() if tool_dlg is not None else self._filter_dock.windowTitle()
        box = QMessageBox(self)
        box.setWindowTitle("Filter in progress")
        box.setText(f"{current} is still open.")
        box.setInformativeText(
            f"Apply its settings or cancel it before continuing to {new_label}?"
        )
        apply_btn = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        cancel_filter_btn = box.addButton(
            f"Cancel {current}", QMessageBox.ButtonRole.DestructiveRole
        )
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(apply_btn)
        if tool_dlg is not None:
            ok = tool_dlg.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
            apply_btn.setEnabled(ok.isEnabled())
        box.exec()
        clicked = box.clickedButton()
        if clicked is apply_btn:
            (tool_dlg.accept if tool_dlg is not None else active._accept)()
            return True
        if clicked is cancel_filter_btn:
            (tool_dlg.reject if tool_dlg is not None else active._reject)()
            return True
        return False

    def _guard_filter_dialog(self, label: str, retry: Callable[[], None]) -> bool:
        """Resolve an open filter dock before running another action.

        Returns True when the caller must return immediately: either the
        user kept the dialog open, or it was applied/cancelled and ``retry``
        is rescheduled to run after the dialog's nested event loop has
        unwound and committed its result.
        """
        if not self._filter_dialog_open:
            return False
        if self._resolve_active_filter_dialog(label):
            QTimer.singleShot(0, lambda: self._run_after_tool_closes(retry))
        return True

    def _run_after_tool_closes(self, action: Callable[[], None]) -> None:
        # Timers still run while the closing tool renders its result.
        if self._filter_dialog_open:
            QTimer.singleShot(10, lambda: self._run_after_tool_closes(action))
        else:
            action()

    def _panel_width_for(self, dlg: QWidget) -> int:
        """Dock width that fits the panel, with room for the scroll bar a
        short dock shows."""
        margins = self._filter_host_layout.contentsMargins()
        width = max(FILTER_PANEL_WIDTH, dlg.sizeHint().width())
        scroll_bar = self._filter_scroll.verticalScrollBar().sizeHint().width()
        return width + margins.left() + margins.right() + scroll_bar

    def _run_filter_dialog(self, dlg: _FilterDialog, label: str) -> None:
        """Show filter controls in the dock with optional live canvas preview."""
        if self._document is None:
            return
        if self._guard_filter_dialog(
            label, lambda: self._run_filter_dialog(dlg, label)
        ):
            return

        self._filter_dialog_open = True
        self._filter_accepted = False
        try:
            # Setting up measures the image and runs the first preview.
            with busy_cursor():
                self._clear_filter_panel()
                guard_combo_wheels(dlg)
                self._filter_host_layout.addWidget(dlg)
                self._filter_dock.setWindowTitle(label)
                # Size the dock to this dialog's rendered content so nothing is
                # clipped regardless of font metrics.
                self._filter_dock.set_panel_width(self._panel_width_for(dlg), type(dlg).__name__)
                self._filter_dock.show()

                tex, chroma = self._document.noise_context()
                dlg.set_input_brightness(
                    self._document.data,
                    self._document.is_grayscale,
                    noise_texture_scale=tex,
                    noise_chromatic=chroma,
                )

                self._preview.start(self._document.data, self._document.is_grayscale)
                self._preview.set_filter_func(dlg.build_preview_func())
                self._preview.set_preview_enabled(dlg.preview.isChecked())

                dlg.params_changed.connect(self._on_dialog_params_changed)
                dlg.preview_now.connect(self._preview.update_now)
                dlg.preview_toggled.connect(self._preview.set_preview_enabled)
                dlg.difference_toggled.connect(self._refresh_canvas_display)
                dlg.view_changed.connect(self._refresh_canvas_display)
                self._preview.preview_updated.connect(self._update_dialog_brightness)
                self._filter_dock.closed.connect(self._on_filter_dock_closed)
                picks_region = bool(getattr(dlg, "picks_canvas_region", False))
                if picks_region:
                    self._canvas.region_picked.connect(dlg.set_picked_region)
                    dlg.markers_changed.connect(self._canvas.set_markers)
                    # A dialog with region_pick_active picks only while it says so.
                    active = getattr(dlg, "region_pick_active", None)
                    self._canvas.set_region_pick_enabled(active() if active else True)
                    if active:
                        dlg.region_pick_toggled.connect(self._canvas.set_region_pick_enabled)
                    dlg.refresh_markers()

                def on_accept() -> None:
                    self._filter_accepted = True
                    if self._filter_loop is not None:
                        self._filter_loop.quit()

                def on_reject() -> None:
                    self._filter_accepted = False
                    if self._filter_loop is not None:
                        self._filter_loop.quit()

                dlg.accepted.connect(on_accept)
                dlg.rejected.connect(on_reject)

                self._active_filter_dlg = dlg
                self._preview.update_now()
                self._update_dialog_brightness()

            self._filter_loop = QEventLoop(self)
            self._filter_loop.exec()
            self._filter_loop = None

            dlg.params_changed.disconnect(self._on_dialog_params_changed)
            dlg.preview_now.disconnect(self._preview.update_now)
            dlg.preview_toggled.disconnect(self._preview.set_preview_enabled)
            dlg.difference_toggled.disconnect(self._refresh_canvas_display)
            dlg.view_changed.disconnect(self._refresh_canvas_display)
            self._preview.preview_updated.disconnect(self._update_dialog_brightness)
            self._filter_dock.closed.disconnect(self._on_filter_dock_closed)
            if picks_region:
                self._canvas.region_picked.disconnect(dlg.set_picked_region)
                dlg.markers_changed.disconnect(self._canvas.set_markers)
                if hasattr(dlg, "region_pick_active"):
                    dlg.region_pick_toggled.disconnect(self._canvas.set_region_pick_enabled)
            dlg.accepted.disconnect(on_accept)
            dlg.rejected.disconnect(on_reject)
            self._active_filter_dlg = None

            with busy_cursor():
                if self._filter_accepted:
                    dlg.save_last_preset()
                    operation = self._applied_operation(
                        label, dlg.filter_id, dlg.reusable_params())
                    result = self._preview.finish(apply=True)
                    if result is not None:
                        as_gray = bool(getattr(dlg, "result_is_grayscale", False))
                        if as_gray and result.ndim == 3:
                            result = result[..., 0]
                        self._commit_filter(label, result, grayscale=as_gray or None,
                                            operation=operation)
                    else:
                        self._preview.finish(apply=False)
                        self._canvas.refresh()
                else:
                    self._preview.finish(apply=False)
                    self._canvas.refresh()
        finally:
            if getattr(dlg, "picks_canvas_region", False):
                self._canvas.set_region_pick_enabled(False)
                self._canvas.clear_marker()
            self._clear_filter_panel()
            self._filter_dock.hide()
            self._filter_dialog_open = False
            self._difference_base = None
            cache = getattr(self, "_display_rgb_cache", None)
            if cache is not None:
                cache.clear()

    def _update_dialog_brightness(self) -> None:
        dlg = getattr(self, "_active_filter_dlg", None)
        if dlg is None or self._document is None:
            return
        preview_on = self._preview.is_active and dlg.preview.isChecked()
        if not preview_on:
            dlg.update_output_brightness(None)
            dlg.update_preview_details(None)
            dlg.update_histogram_display(None)
            return
        stats = self._preview.output_stats()
        if stats is None:
            return
        dlg.update_output_brightness(
            stats.brightness,
            stats.brightness_increase_pct,
            stats.noise_level,
            stats.source_noise_level,
            channel_info=stats.channel_brightness,
        )
        dlg.update_preview_details(self._preview.output_details())
        preview_data = self._preview.display_data()
        if preview_data is not None:
            dlg.update_histogram_display(preview_data)
        else:
            dlg.update_histogram_display(None)

    def _on_dialog_params_changed(self) -> None:
        sender = self.sender()
        if isinstance(sender, _FilterDialog):
            self._preview.set_filter_func(sender.build_preview_func())
        self._preview.schedule_update()

    def _commit_filter(
        self,
        label: str,
        result: np.ndarray,
        *,
        grayscale: bool | None = None,
        operation: AppliedOperation | None = None,
    ) -> None:
        if self._document is None:
            return
        with busy_cursor():
            self._commit_result(label, result, grayscale, operation)

    def _commit_result(self, label: str, result: np.ndarray, grayscale: bool | None,
                       operation: AppliedOperation | None) -> None:
        self._undo.record(
            self._document.data,
            self._document.is_grayscale,
            label,
            operation,
        )
        try:
            self._document.set_data(result, grayscale=grayscale)
            if grayscale:
                # New mono source — re-pin noise probes to this plane.
                self._document.pin_noise_context()
            self._canvas.refresh()
            self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
            self._status.showMessage(f"Applied {label}")
            self._update_undo_actions()
            self._update_actions()
            # Status line colour mode
            self._status.showMessage(
                f"Applied {label}  "
                f"({self._document.width}×{self._document.height}  "
                f"{'Greyscale' if self._document.is_grayscale else 'RGB'})"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Filter failed", str(exc))
            restored = self._undo.stack.undo(
                self._document.data,
                self._document.is_grayscale,
            )
            if restored:
                data, gray = restored
                self._document.set_data(data, grayscale=gray)
                self._canvas.refresh()
            self._update_undo_actions()

    def _run_wavelet_sharpen(self) -> None:
        if self._document is None:
            return
        self._run_filter_dialog(
            WaveletSharpenDialog(self._document.is_grayscale, self),
            "Wavelet Sharpen",
        )

    def _run_fft_denoise(self) -> None:
        if self._document is not None:
            self._run_filter_dialog(FftDenoiseDialog(self), "FFT Denoise")

    def _run_wavelet_denoise(self) -> None:
        self._run_filter_dialog(WaveletDenoiseDialog(self), "Wavelet Denoise")

    def _run_adaptive_deconv(self) -> None:
        if self._document is None:
            return
        self._run_filter_dialog(
            AdaptiveDeconvDialog(self._document.is_grayscale, self),
            "Adaptive Deconvolution",
        )

    def _run_moon_enhance(self) -> None:
        self._run_filter_dialog(MoonEnhanceDialog(self), "Moon Enhance")

    def _run_optical_correction(self) -> None:
        if self._document is None:
            return
        self._run_filter_dialog(
            OpticalCorrectionDialog(self._document.is_grayscale, self,
                                    source_path=self._document.path),
            "Correct Optical Aberrations",
        )

    def _run_deglow(self) -> None:
        self._run_filter_dialog(DeglowDialog(self), "Deglow")

    def _run_wiener_deconv(self) -> None:
        if self._document is None:
            return
        self._run_filter_dialog(
            WienerDeconvDialog(self._document.is_grayscale, self),
            "Wiener Deconvolution",
        )

    def _run_merge_wavelet_detail(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog(
            "Merge Wavelet Detail", self._run_merge_wavelet_detail
        ):
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load secondary image for wavelet detail merge",
            last_open_directory(),
            self._file_filter(),
        )
        if not path:
            return
        try:
            sec_doc = run_waiting(load_image, path, pin_noise=False)
        except Exception as exc:
            QMessageBox.critical(self, "Load failed", str(exc))
            return
        remember_open_path(path)
        self._run_filter_dialog(
            MergeWaveletDetailDialog(path, sec_doc.data, self),
            "Merge Wavelet Detail",
        )

    def _run_stretch(self) -> None:
        if self._document is None or self._document.is_grayscale:
            QMessageBox.information(self, "Stretch Contrast OKLab", "This filter requires an RGB image.")
            return
        self._run_filter_dialog(StretchContrastDialog(self), "Stretch Contrast OKLab")

    def _run_colour_matrix(self) -> None:
        if self._document is None or self._document.is_grayscale:
            QMessageBox.information(
                self, "Colour Correction Matrix", "This filter requires an RGB image."
            )
            return
        self._run_filter_dialog(ColourMatrixDialog(self), "Colour Correction Matrix")

    def _run_saturation_vibrance(self) -> None:
        if self._document is None or self._document.is_grayscale:
            QMessageBox.information(
                self, "Saturation & Vibrance", "This filter requires an RGB image."
            )
            return
        self._run_filter_dialog(SaturationVibranceDialog(self), "Saturation & Vibrance")

    def _run_levels(self) -> None:
        if self._document is None or self._document.is_grayscale:
            QMessageBox.information(self, "Levels", "This filter requires an RGB image.")
            return
        self._run_filter_dialog(LevelsDialog(self), "Levels")

    def _run_curves(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Curves", self._run_curves):
            return
        dlg = CurvesDialog(self)
        dlg.attach_canvas(self._canvas)
        try:
            self._run_filter_dialog(dlg, "Curves")
        finally:
            dlg.detach_canvas()

    def _run_extract_component(self) -> None:
        if self._document is None:
            return
        if self._document.is_grayscale:
            QMessageBox.information(
                self,
                "Extract Component",
                "The current image is already greyscale.",
            )
            return
        self._run_filter_dialog(ExtractComponentDialog(self), "Extract Component")

    def _run_rgb_decompose(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog(
            "RGB Decompose to Files", self._run_rgb_decompose
        ):
            return
        if self._document.is_grayscale or self._document.data.ndim != 3:
            QMessageBox.information(
                self,
                "RGB Decompose to Files",
                "This filter requires an RGB image.",
            )
            return
        selected_filter = self._default_save_as_filter()
        path, selected = QFileDialog.getSaveFileName(
            self,
            "RGB Decompose to Files",
            str(self._save_as_initial_path(selected_filter)),
            self._save_as_filters(),
            selected_filter,
            # The chosen name gets -red/-green/-blue suffixes, so only those
            # files are checked for overwriting, below.
            options=self._save_as_dialog_options()
            | QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        if selected:
            selected_filter = selected
        remember_save_filter(selected_filter)
        path = save_path_for_filter(path, selected_filter)
        bit_depth = self._bit_depth_for_save(path, selected_filter)
        base = Path(path)
        out_paths = {
            name: base.with_name(f"{base.stem}-{name}{base.suffix}")
            for name in ("red", "green", "blue")
        }
        existing = [str(p) for p in out_paths.values() if p.exists()]
        if existing:
            reply = QMessageBox.question(
                self,
                "RGB Decompose to Files",
                "The following file(s) already exist and will be overwritten:\n\n"
                + "\n".join(existing)
                + "\n\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        try:
            data = self._document.data

            def save_channels() -> None:
                for name, idx in (("red", 0), ("green", 1), ("blue", 2)):
                    save_channel(data[..., idx], out_paths[name], bit_depth=bit_depth)
            run_waiting(save_channels)
            remember_save_path(base)
            self._status.showMessage(f"Saved RGB channels to {base.parent}")
        except Exception as exc:
            QMessageBox.critical(self, "RGB Decompose failed", str(exc))

    def _copy_image(self) -> None:
        if self._document is None:
            return
        QApplication.clipboard().setImage(qimage_from_document(self._document))
        self._status.showMessage(
            f"Copied the {self._document.width}×{self._document.height} image to the clipboard"
        )

    def _paste_image(self) -> None:
        mime = QApplication.clipboard().mimeData()
        path = image_file_from_mime(mime)
        if path is not None:
            self._open_path(path)  # Resolves an open tool panel itself.
            return
        if mime is None or not mime.hasImage():
            self._status.showMessage("The clipboard has no image to paste")
            return
        if self._guard_filter_dialog("Paste Image", self._paste_image):
            return
        if not self._confirm_unsaved_changes("before pasting an image"):
            return
        try:
            with busy_cursor():
                doc = document_from_qimage(QApplication.clipboard().image())
        except Exception as exc:
            QMessageBox.critical(self, "Paste failed", str(exc))
            return
        self._set_document(doc)
        self._status.showMessage(
            f"Pasted a {doc.width}×{doc.height} image from the clipboard"
        )

    def _run_rgb_compose(self) -> None:
        if self._guard_filter_dialog(
            "RGB Compose from Files", self._run_rgb_compose
        ):
            return
        if not self._confirm_unsaved_changes("before composing a new image"):
            return
        dlg = RGBComposeDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        assignment = dlg.channel_assignment()
        try:
            with busy_cursor():  # One hourglass through loading and display.
                composed = run_waiting(_compose_channels, assignment, dlg.align_channels())
                doc = ImageDocument(data=composed, is_grayscale=False, modified=True)
                doc.pin_noise_context()
                self._set_document(doc)
            self._status.showMessage("Composed RGB image from files")
        except Exception as exc:
            QMessageBox.critical(self, "RGB Compose failed", str(exc))

    def _run_align_rgb(self) -> None:
        if self._document is None:
            return
        if self._document.is_grayscale:
            QMessageBox.information(
                self, "Align RGB", "This operation requires an RGB image."
            )
            return
        if self._guard_filter_dialog("Align RGB", self._run_align_rgb):
            return
        try:
            self._run_filter_dialog(AlignRgbDialog(self), "Align RGB")
        except Exception as exc:
            if self._preview.is_active:
                self._preview.finish(apply=False)
            self._canvas.refresh()
            QMessageBox.critical(self, "Align RGB", str(exc))

    # def _run_luminance(self) -> None:
    #     if self._document is None or self._document.is_grayscale:
    #         QMessageBox.information(self, "OKLab Luminance", "This filter requires an RGB image.")
    #         return
    #     self._run_filter_dialog(
    #         InstantFilterDialog("OKLab Luminance", "oklab_luminance", self),
    #         "OKLab Luminance",
    #     )

    def _run_batch(self) -> None:
        if self._guard_filter_dialog("Batch Processing", self._run_batch):
            return
        operations = self._undo.stack.applied_operations() if self._document is not None else []
        dlg = BatchDialog(self, current_operations=operations)
        dlg.exec()

    def _apply_workflow_to_image(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Apply Workflow to Image", self._apply_workflow_to_image):
            return
        ext = WORKFLOW_EXTENSION.lstrip(".")
        path, _ = QFileDialog.getOpenFileName(
            self, "Apply Workflow to Image", last_open_directory(),
            f"Batch workflows (*.{ext});;All Files (*)")
        if not path:
            return
        try:
            workflow, warnings = load_workflow(path)
        except Exception as exc:
            QMessageBox.critical(self, "Apply Workflow to Image", f"Could not read the workflow:\n{exc}")
            return
        name = Path(path).name
        if not workflow.steps:
            QMessageBox.warning(self, "Apply Workflow to Image",
                                f"{name} contains no steps that can be run.")
            return
        if warnings:
            QMessageBox.information(self, "Apply Workflow to Image",
                                    f"{name}:\n" + "\n".join(warnings))
        self._run_workflow_steps(workflow.steps, name)

    def _run_workflow_steps(self, steps: list[PipelineStep], name: str) -> int:
        """Run the steps on the open image with a cancellable progress
        dialog, committing each finished step as its own edit. Returns the
        number of steps applied."""
        doc = self._document
        total = len(steps)
        progress = QProgressDialog(f"Running {name}…", "Cancel", 0, total, self)
        progress.setWindowTitle("Apply Workflow to Image")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        worker = _WorkflowWorker(doc.data.copy(), doc.is_grayscale, steps, self)
        self._workflow_worker = worker
        applied: list[int] = []
        error: list[tuple[int, str]] = []

        def started(index: int) -> None:
            if not progress.wasCanceled():
                progress.setLabelText(f"Step {index + 1} of {total}: {steps[index].label}")
            progress.setValue(index)

        def done(index: int, result) -> None:
            step = steps[index]
            self._commit_filter(step.label, result, operation=AppliedOperation(
                step.label, step.filter_id, deepcopy(step.params)))
            applied.append(index)
            progress.setValue(index + 1)

        def cancel() -> None:
            worker.cancel()
            progress.setLabelText("Cancelling after the step in progress…")

        worker.step_started.connect(started)
        worker.step_done.connect(done)
        worker.failed.connect(lambda index, message: error.append((index, message)))
        progress.canceled.connect(cancel)
        loop = QEventLoop(self)
        worker.finished.connect(loop.quit)
        with cancellable():
            progress.show()
            worker.start()
            loop.exec()
            worker.wait()
            progress.close()
        progress.deleteLater()
        self._workflow_worker = None
        count = len(applied)
        if error:
            index, message = error[0]
            QMessageBox.critical(
                self, "Apply Workflow to Image",
                f"Step {index + 1} ({steps[index].label}) failed:\n{message}\n\n"
                f"{count} of {total} steps were applied.")
            self._status.showMessage(f"{name}: stopped at step {index + 1}; {count} of {total} applied")
        elif count < total:
            self._status.showMessage(
                f"{name}: cancelled; {count} of {total} steps applied"
                + (" (Undo removes them)" if count else ""))
        else:
            self._status.showMessage(f"{name}: all {total} steps applied")
        return count

    def _run_field_derotate(self) -> None:
        if self._guard_filter_dialog("Derotate/Align", self._run_field_derotate):
            return
        dlg = FieldDerotateDialog(self)
        dlg.exec()

    def _run_animate(self) -> None:
        if self._guard_filter_dialog("Animate", self._run_animate):
            return
        dlg = AnimateDialog(self)
        dlg.exec()

    # def _run_decompose(self) -> None:
    #     if self._document is None or self._document.is_grayscale:
    #         QMessageBox.information(self, "OKLab Decompose", "This filter requires an RGB image.")
    #         return
    #     channels = oklab_decompose(self._document.data)
    #     self._document.oklab_channels = channels
    #     folder = QFileDialog.getExistingDirectory(self, "Save OKLab channels to folder")
    #     if folder:
    #         import tifffile
    #         base = self._document.path.stem if self._document.path else "image"
    #         for name, arr in channels.items():
    #             out = Path(folder) / f"{base}_oklab_{name}.tif"
    #             tifffile.imwrite(out, arr.astype(np.float32))
    #         self._status.showMessage(f"Saved OKLab channels to {folder}")
    #     else:
    #         self._status.showMessage("OKLab channels stored in memory — use Compose or save to folder")
    #
    # def _run_compose(self) -> None:
    #     paths, _ = QFileDialog.getOpenFileNames(
    #         self, "Select OKLab L, a, and b channel images", "",
    #         "TIFF (*.tif *.tiff);;All Files (*)",
    #     )
    #     if len(paths) != 3:
    #         QMessageBox.warning(self, "OKLab Compose", "Select exactly three channel images (L, a, b).")
    #         return
    #     try:
    #         import tifffile
    #         channels = [tifffile.imread(p).astype(np.float32) for p in paths]
    #         if not all(c.shape == channels[0].shape for c in channels):
    #             raise ValueError("All three channels must have identical dimensions.")
    #         composed = oklab_compose(channels[0], channels[1], channels[2])
    #         doc = ImageDocument(data=composed, is_grayscale=False, modified=True)
    #         self._set_document(doc)
    #         self._status.showMessage("Composed image from OKLab channels")
    #     except Exception as exc:
    #         QMessageBox.critical(self, "Compose failed", str(exc))

    def _undo_action(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Undo", self._undo_action):
            return
        with busy_cursor():
            result = self._undo.stack.undo(
                self._document.data,
                self._document.is_grayscale,
            )
            if result is None:
                return
            data, grayscale = result
            self._document.set_data(data, grayscale=grayscale)
            self._canvas.refresh()
        self._update_undo_actions()
        self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
        self._status.showMessage(
            f"{self._document.width}×{self._document.height}  "
            f"{'Greyscale' if self._document.is_grayscale else 'RGB'}  "
            f"32-bit float linear"
        )

    def _redo_action(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Redo", self._redo_action):
            return
        with busy_cursor():
            result = self._undo.stack.redo(
                self._document.data,
                self._document.is_grayscale,
            )
            if result is None:
                return
            data, grayscale = result
            self._document.set_data(data, grayscale=grayscale)
            self._canvas.refresh()
        self._update_undo_actions()
        self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
        self._status.showMessage(
            f"{self._document.width}×{self._document.height}  "
            f"{'Greyscale' if self._document.is_grayscale else 'RGB'}  "
            f"32-bit float linear"
        )

    @staticmethod
    def _applied_operation(label: str, filter_id: str | None, params: dict) -> AppliedOperation:
        """An undo-history entry, carrying batch settings when the edit has a batch step."""
        fdef = FILTERS.get(filter_id or "")
        if fdef is None or not fdef.batch_enabled:
            return AppliedOperation(label)
        return AppliedOperation(label, fdef.id, deepcopy(params))

    @staticmethod
    def _remember_batch_params(filter_id: str, params: dict) -> None:
        """Applied geometry tools have no preset menu; batch steps still start from them."""
        save_last_params(filter_id, FILTERS[filter_id].default_params, params)

    def _run_scale_image(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Scale Image", self._run_scale_image):
            return
        dlg = ScaleImageDialog(
            self._document.width,
            self._document.height,
            self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        new_w, new_h = dlg.output_size()
        if new_w == self._document.width and new_h == self._document.height:
            return
        error = None
        with busy_cursor():  # One hourglass through scaling and display.
            try:
                result = run_waiting(
                    scale_image, self._document.data, new_w, new_h, dlg.interpolation(),
                )
            except Exception as exc:
                error = exc
            else:
                self._apply_scaled(result, dlg)
        if error is not None:
            QMessageBox.critical(self, "Scale Image", str(error))
            return
        self._update_undo_actions()
        self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
        self._status.showMessage(
            f"{new_w}×{new_h}  "
            f"{'Greyscale' if self._document.is_grayscale else 'RGB'}  "
            f"32-bit float linear"
        )

    def _apply_scaled(self, result: np.ndarray, dlg: ScaleImageDialog) -> None:
        self._undo.record(
            self._document.data,
            self._document.is_grayscale,
            "Scale Image",
            self._applied_operation("Scale Image", "scale_image", dlg.batch_params()),
        )
        self._remember_batch_params("scale_image", dlg.batch_params())
        self._document.set_data(result)
        self._canvas.refresh()

    def _run_caption(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog('Caption', self._run_caption):
            return
        dlg = CaptionDialog(self._document.width, self._document.height, self)

        def update_caption():
            self._preview.set_filter_func(dlg.build_filter_func())
            self._preview.schedule_update()

        self._filter_dialog_open = True
        self._active_tool_dlg = dlg
        self._preview.start(self._document.data, self._document.is_grayscale)
        dlg.params_changed.connect(update_caption)
        dlg.preview_toggled.connect(self._preview.set_preview_enabled)
        result = None
        try:
            update_caption()
            self._preview.set_preview_enabled(dlg.preview.isChecked())
            accepted = dlg.exec() == dlg.DialogCode.Accepted
            result = self._preview.finish(apply=accepted and dlg.has_caption())
            if result is not None:
                dlg.save_settings()
        except Exception as exc:
            QMessageBox.critical(self, 'Caption', str(exc))
            return
        finally:
            dlg.params_changed.disconnect(update_caption)
            dlg.preview_toggled.disconnect(self._preview.set_preview_enabled)
            if self._preview.is_active:
                self._preview.finish(apply=False)
            if result is None:
                self._canvas.refresh()
            self._active_tool_dlg = None
            self._filter_dialog_open = False
            dlg.deleteLater()
        if result is not None:
            self._commit_filter('Caption', result, grayscale=result.ndim == 2)

    def _run_rotate_image(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Rotate Image", self._run_rotate_image):
            return
        dlg = RotateImageDialog(
            self._document.width,
            self._document.height,
            self,
        )

        def update_rotation() -> None:
            # Snapshot settings so an in-flight preview cannot pick up edits.
            angle = dlg.angle_deg()
            crop = dlg.crop_to_original()
            horizontal = dlg.flip_horizontal()
            vertical = dlg.flip_vertical()
            self._preview.set_filter_func(
                lambda data, grayscale: rotate_image(
                    data, angle, expand=True, crop_to_original=crop,
                    flip_horizontal=horizontal, flip_vertical=vertical,
                )
            )
            self._preview.schedule_update()

        self._filter_dialog_open = True
        self._active_tool_dlg = dlg
        self._preview.start(self._document.data, self._document.is_grayscale)
        dlg.params_changed.connect(update_rotation)
        dlg.preview_toggled.connect(self._preview.set_preview_enabled)
        result = None
        try:
            update_rotation()
            self._preview.set_preview_enabled(dlg.preview.isChecked())
            accepted = dlg.exec() == dlg.DialogCode.Accepted
            result = self._preview.finish(
                apply=accepted and (
                    dlg.angle_deg() % 360.0 != 0.0 or dlg.flip_horizontal() or dlg.flip_vertical()
                )
            )
        except Exception as exc:
            QMessageBox.critical(self, "Rotate Image", str(exc))
            return
        finally:
            dlg.params_changed.disconnect(update_rotation)
            dlg.preview_toggled.disconnect(self._preview.set_preview_enabled)
            if self._preview.is_active:
                self._preview.finish(apply=False)
            if result is None:
                self._canvas.refresh()
            self._active_tool_dlg = None
            self._filter_dialog_open = False
            dlg.deleteLater()
        if result is None:
            return
        flipped = dlg.flip_horizontal() or dlg.flip_vertical()
        with busy_cursor():
            self._undo.record(
                self._document.data,
                self._document.is_grayscale,
                "Rotate Image",
                # Batch rotation has no flips, so a flipped result cannot be rebuilt.
                self._applied_operation(
                    "Rotate Image", None if flipped else "rotate_image", dlg.batch_params(),
                ),
            )
            self._remember_batch_params("rotate_image", dlg.batch_params())
            self._document.set_data(result)
            self._canvas.refresh()
        self._update_undo_actions()
        self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
        self._status.showMessage(
            f"{self._document.width}×{self._document.height}  "
            f"{'Greyscale' if self._document.is_grayscale else 'RGB'}  "
            f"32-bit float linear"
        )

    def _run_crop_image(self) -> None:
        if self._document is None:
            return
        if self._guard_filter_dialog("Crop/Expand Image", self._run_crop_image):
            return

        dlg = CropImageDialog(
            self._document.width,
            self._document.height,
            self._document.data,
            self._document.is_grayscale,
            self,
        )
        self._filter_dialog_open = True
        self._filter_accepted = False
        try:
            self._clear_filter_panel()
            self._filter_host_layout.addWidget(dlg)
            self._filter_dock.setWindowTitle("Crop/Expand Image")
            self._filter_dock.set_panel_width(self._panel_width_for(dlg), type(dlg).__name__)
            self._filter_dock.show()

            dlg.rect_changed.connect(self._canvas.set_crop_overlay)
            self._canvas.crop_selected.connect(dlg.set_selected_rect)
            self._canvas.set_crop_selection_enabled(True)
            self._filter_dock.closed.connect(self._on_filter_dock_closed)

            def on_accept() -> None:
                self._filter_accepted = True
                if self._filter_loop is not None:
                    self._filter_loop.quit()

            def on_reject() -> None:
                self._filter_accepted = False
                if self._filter_loop is not None:
                    self._filter_loop.quit()

            dlg.accepted.connect(on_accept)
            dlg.rejected.connect(on_reject)
            self._active_filter_dlg = dlg  # type: ignore[assignment]
            dlg.emit_current_rect()

            self._filter_loop = QEventLoop(self)
            self._filter_loop.exec()
            self._filter_loop = None

            dlg.rect_changed.disconnect(self._canvas.set_crop_overlay)
            self._filter_dock.closed.disconnect(self._on_filter_dock_closed)
            dlg.accepted.disconnect(on_accept)
            dlg.rejected.disconnect(on_reject)
            self._active_filter_dlg = None
            self._canvas.clear_crop_overlay()

            if self._filter_accepted:
                rect = dlg.crop_rect()
                if not (
                    rect.x == 0
                    and rect.y == 0
                    and rect.width == self._document.width
                    and rect.height == self._document.height
                ):
                    try:
                        with busy_cursor():
                            result = crop_image(
                                self._document.data,
                                rect.x,
                                rect.y,
                                rect.width,
                                rect.height,
                            )
                    except Exception as exc:
                        QMessageBox.critical(self, "Crop/Expand Image", str(exc))
                        return
                    with busy_cursor():
                        self._undo.record(
                            self._document.data,
                            self._document.is_grayscale,
                            "Crop/Expand Image",
                            self._applied_operation(
                                "Crop/Expand Image", "crop_image", dlg.batch_params(),
                            ),
                        )
                        self._remember_batch_params("crop_image", dlg.batch_params())
                        self._document.set_data(result)
                        self._canvas.refresh()
                    self._update_undo_actions()
                    self.setWindowTitle(f"Planetary Tools — {self._document.title()}")
                    self._status.showMessage(
                        f"{self._document.width}×{self._document.height}  "
                        f"{'Greyscale' if self._document.is_grayscale else 'RGB'}  "
                        f"32-bit float linear"
                    )
        finally:
            self._canvas.set_crop_selection_enabled(False)
            try:
                self._canvas.crop_selected.disconnect(dlg.set_selected_rect)
            except (TypeError, RuntimeError):
                pass
            self._canvas.clear_crop_overlay()
            self._clear_filter_panel()
            self._filter_dock.hide()
            self._filter_dialog_open = False


def _close_splash() -> None:
    """Dismiss the PyInstaller startup splash screen, if one is showing."""
    # The bootloader only sets this when a splash screen is active; importing
    # pyi_splash without it prints a spurious traceback to stderr.
    if "_PYI_SPLASH_IPC" not in os.environ:
        return
    try:
        import pyi_splash
        pyi_splash.close()
    except Exception:
        pass


def run_app(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv
    app = QApplication(argv)
    app.setApplicationName("Planetary Tools")
    app.setOrganizationName("PlanetaryTools")
    window = MainWindow()
    window.show()
    QTimer.singleShot(0, _close_splash)
    QTimer.singleShot(0, window.check_for_updates_at_startup)
    if len(argv) > 1 and not argv[1].startswith("-"):
        # Once the window is up, so a slow load shows it with the hourglass.
        path = argv[1]
        QTimer.singleShot(0, lambda: window._open_path(path))
    return app.exec()
