"""Derotate/Align — align and optionally rotate a set to a reference image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from planetary_tools.core.field_derotate import (
    IDENTITY_MATCH,
    DerotateSetResult,
    RigidMatch,
    derotate_set,
    estimate_rigid,
    mask_alignment_background,
    pad_to_common,
    plan_output_paths,
)
from planetary_tools.io.loader import load_image, supported_extensions
from planetary_tools.ui.busy import BusyState
from planetary_tools.ui.file_dialog import QFileDialog
from planetary_tools.ui.file_drop import ImageDropTarget, FileDropTable
from planetary_tools.ui.file_filters import image_file_filters
from planetary_tools.ui.recent_files import last_open_directory, remember_open_path
from planetary_tools.ui.recent_files import last_output_option, remember_output_option
from planetary_tools.ui.value_slider import DoubleSpinBox, add_spin_row

_COL_FILE = 0
_COL_ANGLE = 1
_COL_DX = 2
_COL_DY = 3
_COL_SCORE = 4
_COL_STATUS = 5

_TITLE = "Derotate/Align"


@dataclass
class _Row:
    path: Path
    match: RigidMatch | None = None
    status: str = ""


class _EstimateWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        paths: list[Path],
        ref_index: int,
        max_angle: float,
        rotate: bool,
        mask_fraction: float | None = .25,
    ) -> None:
        super().__init__()
        self._paths = paths
        self._ref_index = ref_index
        self._max_angle = max_angle
        self._rotate = rotate
        self._mask_fraction = mask_fraction

    def run(self) -> None:
        try:
            n = len(self._paths)
            loaded: list = []
            for i, path in enumerate(self._paths):
                self.progress.emit(i, n * 2, f"Loading {path.name}")
                data = load_image(path, pin_noise=False).data
                if self._mask_fraction is not None:
                    data = mask_alignment_background(data, self._mask_fraction)
                loaded.append(data)
            padded = pad_to_common(loaded)
            ref = padded[self._ref_index]
            matches: list[RigidMatch] = [IDENTITY_MATCH] * n
            matches[self._ref_index] = IDENTITY_MATCH
            for i, arr in enumerate(padded):
                if i == self._ref_index:
                    continue
                self.progress.emit(n + i, n * 2, f"Matching {self._paths[i].name}")
                matches[i] = estimate_rigid(
                    ref,
                    arr,
                    max_angle=self._max_angle,
                    rotate=self._rotate,
                )
            self.finished_ok.emit(matches)
        except Exception as exc:
            self.failed.emit(str(exc))


class _RunWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        paths: list[Path],
        matches: list[RigidMatch],
        output_dir: Path,
        suffix: str,
        bit_depth: int,
        subpixel: bool,
        ref_index: int,
    ) -> None:
        super().__init__()
        self._paths = paths
        self._matches = matches
        self._output_dir = output_dir
        self._suffix = suffix
        self._bit_depth = bit_depth
        self._subpixel = subpixel
        self._ref_index = ref_index

    def run(self) -> None:
        try:
            items = []
            total = len(self._paths)
            for i, (path, match) in enumerate(zip(self._paths, self._matches)):
                self.progress.emit(i, total, f"Loading {path.name}")
                doc = load_image(path, pin_noise=False)
                items.append((path, doc.data, match))
            result = derotate_set(
                items,
                self._output_dir,
                suffix=self._suffix,
                bit_depth=self._bit_depth,
                subpixel=self._subpixel,
                ref_index=self._ref_index,
                on_progress=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class FieldDerotateDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(_TITLE)
        self.setMinimumWidth(740)
        self._rows: list[_Row] = []
        self._ref_index = 0
        self._worker: QThread | None = None
        self._running_cursor = BusyState()
        self._estimated = False

        root = QVBoxLayout(self)
        root.addWidget(
            QLabel(
                "Align stacked stills to a chosen reference image by best "
                "luminance match. Add or drop files from different folders into the same list. "
                "Frames may differ in size; smaller ones are "
                "centred on a black canvas that fits the largest. Rotation "
                "(derotation) is optional. This is not WinJUPOS CM / longitude "
                "derotation, and it does not use site or sky coordinates."
            )
        )

        files = QGroupBox("Files")
        fl = QVBoxLayout(files)
        pick = QHBoxLayout()
        btn_add = QPushButton("Add files…")
        btn_add.setToolTip("Add images from any folder, keeping the files already selected.")
        btn_add.clicked.connect(self._add_files)
        btn_folder = QPushButton("Add folder…")
        btn_folder.setToolTip("Add every image in another folder, keeping the current list.")
        btn_folder.clicked.connect(self._pick_folder)
        pick.addWidget(btn_add)
        pick.addWidget(btn_folder)
        pick.addStretch()
        fl.addLayout(pick)

        self._table = FileDropTable(0, 6)
        self._table.can_drop = lambda: not self._busy()
        self._table.files_dropped.connect(self._receive_files)
        self._table.order_changed.connect(self._reorder_files)
        self._file_drop = ImageDropTarget(self, self._receive_files, enabled=lambda: not self._busy())
        self._table.setHorizontalHeaderLabels(
            ["File", "Δ°", "dx", "dy", "Score", "Status"]
        )
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        header.setToolTip("Drag column dividers to resize; double-click a divider to fit the contents.")
        header.sectionHandleDoubleClicked.connect(self._table.resizeColumnToContents)
        header.resizeSection(_COL_FILE, 320)
        for column in (_COL_ANGLE, _COL_DX, _COL_DY, _COL_SCORE):
            header.resizeSection(column, 72)
        header.resizeSection(
            _COL_STATUS, max(150, self._table.fontMetrics().horizontalAdvance("Hit search limit") + 24),
        )
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        fl.addWidget(self._table)

        ref_row = QHBoxLayout()
        set_ref = QPushButton("Set as reference")
        set_ref.setToolTip(
            "Use the selected file as the alignment reference "
            "(WaveSharp “Set Reference”)."
        )
        set_ref.clicked.connect(self._set_reference)
        btn_remove = QPushButton("Remove")
        btn_remove.setToolTip("Remove the selected file(s) from the list.")
        btn_remove.clicked.connect(self._remove)
        btn_clear = QPushButton("Clear")
        btn_clear.setToolTip("Remove all files from the list.")
        btn_clear.clicked.connect(self._clear)
        ref_row.addWidget(set_ref)
        ref_row.addWidget(btn_remove)
        ref_row.addWidget(btn_clear)
        ref_row.addStretch()
        fl.addLayout(ref_row)
        QShortcut(QKeySequence.StandardKey.Delete, self._table).activated.connect(
            self._remove
        )
        self._files_group = files
        root.addWidget(files)

        opts = QGroupBox("Match")
        of = QFormLayout(opts)
        self._derotate = QCheckBox("Derotate")
        self._derotate.setChecked(True)
        self._derotate.setToolTip(
            "Search and apply a rotation to match the reference. Uncheck to "
            "shift only — faster, and leaves each frame’s orientation unchanged."
        )
        self._derotate.toggled.connect(self._on_derotate_toggled)
        of.addRow(self._derotate)
        self._max_angle = DoubleSpinBox()
        self._max_angle.setRange(0.5, 180.0)
        self._max_angle.setDecimals(2)
        self._max_angle.setSingleStep(1.0)
        self._max_angle.setValue(45.0)
        self._max_angle.setSuffix(" °")
        self._max_angle.setToolTip(
            "Search this many degrees either side of 0. Warns if the "
            "best match sits on the limit. Used only when Derotate is on."
        )
        add_spin_row(of, "Max search angle", self._max_angle, power=2)
        self._max_angle.valueChanged.connect(self._on_match_options_changed)
        self._mask_enabled = QCheckBox("Mask dim pixels")
        self._mask_enabled.setChecked(True)
        self._mask_enabled.setToolTip(
            "Exclude dim pixels from alignment using each image's own perceptual "
            "brightness range. The saved images retain all their original pixels."
        )
        of.addRow(self._mask_enabled)
        self._mask_percent = DoubleSpinBox()
        self._mask_percent.setRange(0, 100)
        self._mask_percent.setDecimals(1)
        self._mask_percent.setSingleStep(1)
        self._mask_percent.setValue(25)
        self._mask_percent.setSuffix(" %")
        self._mask_percent.setKeyboardTracking(False)
        self._mask_percent.setToolTip(
            "Mask below minimum + percentage × (maximum − minimum), "
            "measured separately for each image in perceptual (sRGB) brightness."
        )
        add_spin_row(of, "Brightness mask", self._mask_percent)
        self._mask_enabled.toggled.connect(self._on_match_options_changed)
        self._mask_percent.valueChanged.connect(self._on_match_options_changed)
        self._subpixel = QCheckBox("Subpixel alignment")
        self._subpixel.setChecked(True)
        self._subpixel.setToolTip(
            "Apply the measured fractional-pixel translation. Rotation and "
            "translation are refined against the planet’s limbs, rings and belts, "
            "then applied in one resampling step. Uncheck to round shifts to whole pixels."
        )
        of.addRow(self._subpixel)
        root.addWidget(opts)

        out = QGroupBox("Output")
        ouf = QFormLayout(out)
        out_row = QHBoxLayout()
        self._output_dir = QLineEdit()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_output)
        out_row.addWidget(self._output_dir)
        out_row.addWidget(browse)
        ouf.addRow("Folder", out_row)
        self._suffix = QLineEdit("_derot")
        ouf.addRow("Filename suffix", self._suffix)
        self._bit_depth = QComboBox()
        self._bit_depth.addItem("32-bit float", 32)
        self._bit_depth.addItem("16-bit", 16)
        self._bit_depth.addItem("8-bit", 8)
        depth = int(last_output_option("alignDepth", "32", ("8", "16", "32")))
        self._bit_depth.setCurrentIndex(self._bit_depth.findData(depth))
        self._bit_depth.currentIndexChanged.connect(
            lambda _index: remember_output_option("alignDepth", self._bit_depth.currentData())
        )
        ouf.addRow("Output depth", self._bit_depth)
        self._out_group = out
        root.addWidget(out)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._status = QLabel("")
        root.addWidget(self._progress)
        root.addWidget(self._status)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self._est_btn = QPushButton("Estimate")
        self._est_btn.clicked.connect(self._estimate)
        self._run_btn = QPushButton("Run")
        self._run_btn.clicked.connect(self._run)
        buttons.addButton(self._est_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.addButton(self._run_btn, QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self._update_action_buttons()

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _receive_files(self, paths: list[Path]) -> None:
        if self._busy() or not paths:
            return
        remember_open_path(paths[0])
        self._append_paths(paths)

    def _add_files(self) -> None:
        if self._busy():
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add images", last_open_directory(), image_file_filters()
        )
        if not paths:
            return
        self._receive_files([Path(p) for p in paths])

    def _append_paths(self, paths: list[Path]) -> None:
        existing = {r.path.resolve() for r in self._rows}
        added = 0
        for path in paths:
            key = path.resolve()
            if key in existing:
                continue
            self._rows.append(_Row(path=path, status=""))
            existing.add(key)
            added += 1
        if not added:
            return
        if not self._output_dir.text().strip():
            self._output_dir.setText(str(self._rows[0].path.parent))
        self._invalidate_estimate()
        self._refresh_table()

    def _pick_folder(self) -> None:
        if self._busy():
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Add folder of stacked images", last_open_directory()
        )
        if not folder:
            return
        remember_open_path(folder)
        exts = {e.lower() for e in supported_extensions()}
        paths = sorted(
            p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        self._append_paths(paths)

    def _pick_output(self) -> None:
        current = self._output_dir.text().strip()
        start = current if current and Path(current).expanduser().is_dir() else last_open_directory()
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", start)
        if folder:
            self._output_dir.setText(folder)

    def _reorder_files(self, order: list[int]) -> None:
        if self._busy():
            return
        self._rows = [self._rows[i] for i in order]
        self._ref_index = order.index(self._ref_index)
        self._refresh_table()

    def _selected_rows(self) -> list[int]:
        return sorted({idx.row() for idx in self._table.selectedIndexes()})

    def _remove(self) -> None:
        if self._busy():
            return
        rows = self._selected_rows()
        if not rows:
            QMessageBox.information(
                self, _TITLE, "Select a file in the table first."
            )
            return
        removed_before_ref = sum(1 for r in rows if r < self._ref_index)
        ref_removed = self._ref_index in rows
        for r in reversed(rows):
            del self._rows[r]
        if not self._rows:
            self._ref_index = 0
            self._invalidate_estimate()
        elif ref_removed:
            self._ref_index = 0
            self._invalidate_estimate()
            self._status.setText(f"Reference: {self._rows[0].path.name}")
        else:
            self._ref_index = max(
                0, min(self._ref_index - removed_before_ref, len(self._rows) - 1)
            )
            self._update_action_buttons()
        self._refresh_table()
        if self._rows:
            self._table.selectRow(min(rows[0], len(self._rows) - 1))

    def _clear(self) -> None:
        if self._busy():
            return
        self._rows = []
        self._ref_index = 0
        self._invalidate_estimate()
        self._refresh_table()

    def _invalidate_estimate(self) -> None:
        self._estimated = False
        for r in self._rows:
            r.match = None
            r.status = ""
        self._update_action_buttons()

    def _update_action_buttons(self, *, running: bool | None = None) -> None:
        if running is None:
            running = self._busy()
        if running:
            self._est_btn.setEnabled(False)
            self._run_btn.setEnabled(False)
            return
        enough = len(self._rows) >= 2
        self._est_btn.setEnabled(enough and not self._estimated)
        self._run_btn.setEnabled(enough and self._estimated)

    def _on_derotate_toggled(self, checked: bool) -> None:
        self._max_angle.setEnabled(checked)
        had_matches = self._estimated
        self._invalidate_estimate()
        self._refresh_table()
        mode = "Derotate on." if checked else "Shift only."
        if had_matches:
            mode += " Run Estimate again."
        self._status.setText(mode)

    def _on_match_options_changed(self, *_args) -> None:
        self._mask_percent.setEnabled(self._mask_enabled.isChecked() and not self._busy())
        had_matches = self._estimated
        self._invalidate_estimate()
        self._refresh_table()
        if had_matches:
            self._status.setText("Match options changed. Run Estimate again.")

    def _set_reference(self) -> None:
        if self._busy():
            return
        row = self._table.currentRow()
        if row < 0 or row >= len(self._rows):
            QMessageBox.information(
                self, "Derotate/Align", "Select a file in the table first."
            )
            return
        self._ref_index = row
        self._invalidate_estimate()
        self._refresh_table()
        self._status.setText(f"Reference: {self._rows[row].path.name}")

    def _refresh_table(self) -> None:
        self._table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            name = row.path.name
            if i == self._ref_index:
                name = "★ " + name
            file_item = QTableWidgetItem(name)
            file_item.setFlags(file_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            file_item.setToolTip(str(row.path))
            self._table.setItem(i, _COL_FILE, file_item)

            m = row.match
            vals = (
                "" if m is None else f"{m.angle_deg:.2f}",
                "" if m is None else f"{m.dx:.1f}",
                "" if m is None else f"{m.dy:.1f}",
                "" if m is None else f"{m.score:.3f}",
            )
            status = row.status
            if i == self._ref_index and not status:
                status = "Reference"
            for col, text in zip(
                (_COL_ANGLE, _COL_DX, _COL_DY, _COL_SCORE), vals
            ):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._table.setItem(i, col, item)
            st = QTableWidgetItem(status)
            st.setToolTip(status)
            st.setFlags(st.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, _COL_STATUS, st)

    def _set_running(self, running: bool) -> None:
        # Estimating and running have no cancel, so the hourglass shows until it ends.
        self._running_cursor.set(running)
        self._files_group.setEnabled(not running)
        self._derotate.setEnabled(not running)
        self._max_angle.setEnabled(not running and self._derotate.isChecked())
        self._mask_enabled.setEnabled(not running)
        self._mask_percent.setEnabled(not running and self._mask_enabled.isChecked())
        self._subpixel.setEnabled(not running)
        self._out_group.setEnabled(not running)
        self._progress.setVisible(running)
        self._update_action_buttons(running=running)

    def _estimate(self) -> None:
        if self._busy():
            return
        if len(self._rows) < 2:
            QMessageBox.warning(
                self, "Derotate/Align", "Select at least two images."
            )
            return
        self._set_running(True)
        self._status.setText("Estimating…")
        self._worker = _EstimateWorker(
            [r.path for r in self._rows],
            self._ref_index,
            float(self._max_angle.value()),
            self._derotate.isChecked(),
            self._mask_percent.value() / 100 if self._mask_enabled.isChecked() else None,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_estimated)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_estimated(self, matches: object) -> None:
        typed = matches  # type: list[RigidMatch]
        for row, match in zip(self._rows, typed):
            row.match = match
            row.status = match.status
        self._estimated = True
        self._set_running(False)
        self._refresh_table()
        if self._derotate.isChecked():
            self._status.setText("Estimate complete. Review Δ° / dx / dy, then Run.")
        else:
            self._status.setText("Estimate complete. Review dx / dy, then Run.")

    def _run(self) -> None:
        if self._busy():
            return
        if any(r.match is None for r in self._rows):
            QMessageBox.warning(
                self,
                "Derotate/Align",
                "Run Estimate first so each file has a match to the reference.",
            )
            return
        out_text = self._output_dir.text().strip()
        if not out_text:
            QMessageBox.warning(self, "Derotate/Align", "Select an output folder.")
            return
        output_dir = Path(out_text)
        suffix = self._suffix.text().strip() or "_derot"
        planned = plan_output_paths([r.path for r in self._rows], output_dir, suffix)
        existing = [p for p in planned if p.exists()]
        if existing:
            sample = "\n".join(str(p) for p in existing[:12])
            if len(existing) > 12:
                sample += f"\n… and {len(existing) - 12} more"
            reply = QMessageBox.warning(
                self,
                "Overwrite existing files?",
                (
                    f"{len(existing)} of {len(planned)} output file(s) already exist:\n\n"
                    f"{sample}\n\nOverwrite them?"
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._set_running(True)
        self._status.setText("Writing…")
        assert all(r.match is not None for r in self._rows)
        self._worker = _RunWorker(
            [r.path for r in self._rows],
            [r.match for r in self._rows],  # type: ignore[misc]
            output_dir,
            suffix,
            int(self._bit_depth.currentData()),
            self._subpixel.isChecked(),
            self._ref_index,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_ran)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_ran(self, result: object) -> None:
        self._set_running(False)
        r = result  # type: DerotateSetResult
        size = ""
        if r.canvas_size:
            size = f" Canvas {r.canvas_size[0]}×{r.canvas_size[1]}."
        msg = f"Wrote {r.processed} image(s).{size}"
        if r.failed:
            msg += f" {len(r.failed)} failed."
            details = "\n".join(f"{p}: {e}" for p, e in r.failed[:10])
            QMessageBox.warning(self, "Derotate/Align", msg + "\n\n" + details)
        else:
            QMessageBox.information(self, "Derotate/Align", msg)
        self._status.setText(msg)

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self._progress.setMaximum(max(total, 1))
        self._progress.setValue(min(current, total))
        self._status.setText(f"{message} ({current}/{total})")

    def _on_failed(self, message: str) -> None:
        if isinstance(self._worker, _EstimateWorker):
            self._estimated = False
        self._set_running(False)
        self._status.setText("Failed")
        QMessageBox.critical(self, "Derotate/Align", message)

    def reject(self) -> None:
        if self._busy():
            QMessageBox.warning(
                self, "Derotate/Align", "Wait for the run to finish before closing."
            )
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._busy():
            QMessageBox.warning(
                self, "Derotate/Align", "Wait for the run to finish before closing."
            )
            event.ignore()
            return
        super().closeEvent(event)
        # Closed with no run in progress: no hourglass may outlast it.
        self._running_cursor.set(False)
