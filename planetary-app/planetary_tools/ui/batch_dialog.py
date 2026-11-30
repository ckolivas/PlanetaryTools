"""Batch processing dialog."""

from __future__ import annotations

from copy import deepcopy
from os.path import commonpath
from pathlib import Path

from PyQt6.QtCore import Qt, QSettings, QThread, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from planetary_tools.batch.pipeline import (
    WORKFLOW_EXTENSION,
    BatchResult,
    BatchWorkflow,
    PipelineStep,
    collect_paths,
    existing_output_paths,
    load_workflow,
    planned_output_paths,
    run_batch,
    save_workflow,
    steps_from_operations,
)
from planetary_tools.core.presets import ensure_builtin_presets
from planetary_tools.core.undo import AppliedOperation
from planetary_tools.filters.registry import FILTERS, batch_filters
from planetary_tools.ui.dialogs import edit_filter_params
from planetary_tools.ui.busy import BusyState
from planetary_tools.ui.file_dialog import QFileDialog
from planetary_tools.ui.file_drop import ImageDropTarget, FileDropList
from planetary_tools.ui.file_filters import image_file_filters
from planetary_tools.ui.recent_files import (
    last_open_directory,
    remember_open_path,
    remember_save_path,
)
from planetary_tools.ui.recent_files import last_output_option, remember_output_option


class _BatchWorker(QThread):
    progress = pyqtSignal(int, int, str)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        input_paths: list[Path],
        output_dir: Path,
        steps: list[PipelineStep],
        suffix: str,
        bit_depth: int,
        preserve_tree: bool,
        input_root: Path | None,
    ) -> None:
        super().__init__()
        self._input_paths = input_paths
        self._output_dir = output_dir
        self._steps = steps
        self._suffix = suffix
        self._bit_depth = bit_depth
        self._preserve_tree = preserve_tree
        self._input_root = input_root
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            result = run_batch(
                self._input_paths,
                self._output_dir,
                self._steps,
                suffix=self._suffix,
                bit_depth=self._bit_depth,
                preserve_tree=self._preserve_tree,
                input_root=self._input_root,
                on_progress=lambda c, t, m: self.progress.emit(c, t, m),
                cancelled=lambda: self._cancelled,
            )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class BatchDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        current_operations: list[AppliedOperation] | None = None,
    ) -> None:
        super().__init__(parent)
        # The batch has no cancel, so the hourglass shows while it runs.
        self._running_cursor = BusyState()
        self._current_operations = list(current_operations or [])
        self.setWindowTitle("Batch Processing")
        self.setMinimumWidth(520)
        self._settings = QSettings()
        self._input_directory = str(self._settings.value("batch/lastInputDir", "") or "")
        self.finished.connect(lambda _result: self._settings.sync())
        self._steps: list[PipelineStep] = []
        self._input_files: list[Path] = []
        self._input_folder: Path | None = None
        self._worker: _BatchWorker | None = None
        saved_folder = self._settings.value("batch/inputFolder", "")
        if saved_folder and Path(str(saved_folder)).is_dir():
            self._input_folder = Path(str(saved_folder))

        root = QVBoxLayout(self)

        # Input
        self._in_group = QGroupBox("Input")
        in_layout = QFormLayout(self._in_group)
        self._input_label = QLabel(str(self._input_folder) if self._input_folder else "No input selected")
        self._input_label.setWordWrap(True)
        add_files = QPushButton("Add files…")
        add_files.setToolTip("Add images from any folder to the current input selection.")
        add_files.clicked.connect(self._add_files)
        pick_folder = QPushButton("Add folder…")
        pick_folder.clicked.connect(self._pick_folder)
        in_btns = QHBoxLayout()
        in_btns.addWidget(add_files)
        in_btns.addWidget(pick_folder)
        in_layout.addRow(self._input_label)
        in_layout.addRow(in_btns)
        self._recursive = QCheckBox("Include subfolders")
        self._recursive.setChecked(self._settings.value("batch/recursive", False, type=bool))
        self._recursive.setToolTip("Include subfolders when adding a folder. Updates the list while a single folder is selected.")
        self._recursive.toggled.connect(self._refresh_folder_inputs)
        in_layout.addRow(self._recursive)
        self._input_list = FileDropList()
        self._input_list.can_drop = lambda: not self._busy()
        self._input_list.files_dropped.connect(self._receive_files)
        self._input_list.order_changed.connect(self._reorder_inputs)
        self._file_drop = ImageDropTarget(self, self._receive_files, enabled=lambda: not self._busy())
        self._input_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._input_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._input_list.setMinimumHeight(90)
        self._input_list.setMaximumHeight(160)
        QShortcut(
            QKeySequence.StandardKey.Delete, self._input_list,
            context=Qt.ShortcutContext.WidgetShortcut,
        ).activated.connect(self._remove_input_files)
        in_layout.addRow(self._input_list)
        remove_files = QPushButton("Remove")
        remove_files.clicked.connect(self._remove_input_files)
        clear_files = QPushButton("Clear")
        clear_files.clicked.connect(self._clear_input_files)
        edit_inputs = QHBoxLayout()
        edit_inputs.addWidget(remove_files)
        edit_inputs.addWidget(clear_files)
        edit_inputs.addStretch()
        in_layout.addRow(edit_inputs)
        self._refresh_folder_inputs()
        root.addWidget(self._in_group)

        # Pipeline
        self._pipe_group = QGroupBox("Filter pipeline")
        pipe_layout = QVBoxLayout(self._pipe_group)
        self._step_list = QListWidget()
        self._step_list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self._step_list.model().rowsMoved.connect(self._on_steps_reordered)
        QShortcut(
            QKeySequence.StandardKey.Delete, self._step_list,
            context=Qt.ShortcutContext.WidgetShortcut,
        ).activated.connect(self._remove_step)
        pipe_layout.addWidget(self._step_list)

        filter_row = QHBoxLayout()
        self._filter_combo = QComboBox()
        for fdef in batch_filters():
            self._filter_combo.addItem(fdef.label, fdef.id)
        self._filter_combo.currentIndexChanged.connect(self._refresh_preset_combo)
        filter_row.addWidget(QLabel("Filter:"))
        filter_row.addWidget(self._filter_combo, stretch=1)
        pipe_layout.addLayout(filter_row)

        preset_row = QHBoxLayout()
        self._preset_combo = QComboBox()
        self._preset_combo.setToolTip(
            "Saved preset to apply when adding this filter to the pipeline "
            "(Default, Last, and any user presets for that filter)."
        )
        preset_row.addWidget(QLabel("Preset:"))
        preset_row.addWidget(self._preset_combo, stretch=1)
        pipe_layout.addLayout(preset_row)

        step_btns = QHBoxLayout()
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._add_step)
        edit_btn = QPushButton("Edit")
        edit_btn.clicked.connect(self._edit_step)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_step)
        up_btn = QPushButton("Up")
        up_btn.clicked.connect(lambda: self._move_step(-1))
        down_btn = QPushButton("Down")
        down_btn.clicked.connect(lambda: self._move_step(1))
        step_btns.addWidget(add_btn)
        step_btns.addWidget(edit_btn)
        step_btns.addWidget(remove_btn)
        step_btns.addWidget(up_btn)
        step_btns.addWidget(down_btn)
        pipe_layout.addLayout(step_btns)

        wf_row = QHBoxLayout()
        save_wf_btn = QPushButton("Save workflow…")
        save_wf_btn.setToolTip(
            "Save the filter pipeline and output options to a reusable workflow file."
        )
        save_wf_btn.clicked.connect(self._save_workflow)
        load_wf_btn = QPushButton("Load workflow…")
        load_wf_btn.setToolTip(
            "Load a previously saved batch workflow (pipeline and output options)."
        )
        load_wf_btn.clicked.connect(self._load_workflow)
        self._current_wf_btn = QPushButton("Current workflow")
        self._current_wf_btn.setToolTip(
            "Replace the pipeline with the edits applied to the open image, "
            "in order. Undone edits are left out, and edits with no batch "
            "equivalent are skipped."
        )
        self._current_wf_btn.setEnabled(bool(self._current_operations))
        self._current_wf_btn.clicked.connect(self._import_current_workflow)
        wf_row.addWidget(save_wf_btn)
        wf_row.addWidget(load_wf_btn)
        wf_row.addWidget(self._current_wf_btn)
        wf_row.addStretch(1)
        pipe_layout.addLayout(wf_row)
        root.addWidget(self._pipe_group)

        self._refresh_preset_combo()

        # Output
        self._out_group = QGroupBox("Output")
        out_layout = QFormLayout(self._out_group)
        self._output_dir = QLineEdit(str(self._settings.value("batch/lastOutputDir", "") or ""))
        self._output_dir.textChanged.connect(self._remember_output_directory)
        self._output_dir.editingFinished.connect(self._settings.sync)
        browse_out = QPushButton("Browse…")
        browse_out.clicked.connect(self._pick_output)
        out_row = QHBoxLayout()
        out_row.addWidget(self._output_dir)
        out_row.addWidget(browse_out)
        out_layout.addRow("Folder", out_row)
        self._suffix = QLineEdit("_processed")
        out_layout.addRow("Filename suffix", self._suffix)
        self._bit_depth = QComboBox()
        self._bit_depth.addItem("32-bit float TIFF", 32)
        self._bit_depth.addItem("16-bit TIFF / PNG", 16)
        self._bit_depth.addItem("8-bit PNG / JPEG", 8)
        depth = int(last_output_option("batchDepth", "32", ("8", "16", "32")))
        self._bit_depth.setCurrentIndex(self._bit_depth.findData(depth))
        self._bit_depth.currentIndexChanged.connect(
            lambda _index: remember_output_option("batchDepth", self._bit_depth.currentData())
        )
        out_layout.addRow("Output depth", self._bit_depth)
        self._preserve_tree = QCheckBox("Preserve subfolder structure")
        out_layout.addRow(self._preserve_tree)
        root.addWidget(self._out_group)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._status = QLabel("")
        root.addWidget(self._progress)
        root.addWidget(self._status)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close
        )
        self._run_btn = QPushButton("Run batch")
        self._run_btn.clicked.connect(self._run_batch)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._cancel_batch)
        self._buttons.addButton(self._run_btn, QDialogButtonBox.ButtonRole.ActionRole)
        self._buttons.addButton(self._cancel_btn, QDialogButtonBox.ButtonRole.ActionRole)
        self._buttons.rejected.connect(self.reject)
        root.addWidget(self._buttons)

        self._refresh_step_list()

    def _refresh_input_list(self) -> None:
        self._input_list.clear()
        for path in self._input_files:
            item = QListWidgetItem(f"{path.name} — {path.parent}")
            item.setToolTip(str(path))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self._input_list.addItem(item)
        self._input_label.setText(str(self._input_folder) if self._input_folder
                                  else f"{len(self._input_files)} file(s) added")
        self._input_label.setToolTip("")

    def _refresh_folder_inputs(self) -> None:
        self._settings.setValue("batch/recursive", self._recursive.isChecked())
        if self._input_folder is not None:
            self._input_files = collect_paths(folder=self._input_folder,
                                              recursive=self._recursive.isChecked())
        self._refresh_input_list()

    def _append_input_files(self, paths: list[Path]) -> None:
        seen = {p.resolve() for p in self._input_files}
        for path in paths:
            if path.resolve() not in seen:
                self._input_files.append(path)
                seen.add(path.resolve())
        self._refresh_input_list()

    def _remove_input_files(self) -> None:
        rows = sorted((self._input_list.row(item) for item in self._input_list.selectedItems()), reverse=True)
        if not rows:
            return
        for row in rows:
            del self._input_files[row]
        self._input_folder = None
        self._settings.remove("batch/inputFolder")
        self._refresh_input_list()

    def _clear_input_files(self) -> None:
        self._input_files = []
        self._input_folder = None
        self._settings.remove("batch/inputFolder")
        self._refresh_input_list()

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def _reorder_inputs(self, order: list[int]) -> None:
        if self._busy():
            return
        self._input_files = [self._input_files[i] for i in order]
        self._input_folder = None
        self._settings.remove("batch/inputFolder")
        self._refresh_input_list()

    def _receive_files(self, paths: list[Path]) -> None:
        if self._busy() or not paths:
            return
        self._input_folder = None
        self._append_input_files(paths)
        remember_open_path(paths[0])
        self._remember_input_directory(paths[0].parent, selected_folder=False)

    def _add_files(self) -> None:
        if self._busy():
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add input images", self._input_start_directory(), image_file_filters()
        )
        if not paths:
            return
        self._receive_files([Path(p) for p in paths])

    def _pick_folder(self) -> None:
        if self._busy():
            return
        folder = QFileDialog.getExistingDirectory(self, "Add input folder", self._input_start_directory())
        if folder:
            path = Path(folder)
            self._input_folder = path if not self._input_files or self._input_folder == path else None
            self._append_input_files(collect_paths(folder=path, recursive=self._recursive.isChecked()))
            self._remember_input_directory(path, selected_folder=self._input_folder is not None)

    def _pick_output(self) -> None:
        if self._busy():
            return
        directory = Path(self._input_start_directory()).expanduser()
        while not directory.is_dir() and directory.parent != directory:
            directory = directory.parent
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", str(directory))
        if folder:
            self._output_dir.setText(folder)
            self._settings.sync()

    def _input_start_directory(self) -> str:
        if self._input_directory:
            directory = Path(self._input_directory).expanduser()
            if directory.is_dir():
                return str(directory)
        return last_open_directory()

    def _remember_input_directory(self, directory: Path, *, selected_folder: bool) -> None:
        self._input_directory = str(directory.expanduser().resolve())
        self._settings.setValue("batch/lastInputDir", self._input_directory)
        if selected_folder:
            self._settings.setValue("batch/inputFolder", self._input_directory)
        else:
            # Remember where the file picker was, without silently turning a
            # selected subset of files into the entire folder on reopening.
            self._settings.remove("batch/inputFolder")
        self._settings.sync()

    def _remember_output_directory(self, text: str) -> None:
        text = text.strip()
        directory = str(Path(text).expanduser().resolve()) if text else ""
        self._settings.setValue("batch/lastOutputDir", directory)

    def _refresh_step_list(self) -> None:
        self._step_list.clear()
        for i, step in enumerate(self._steps):
            item = QListWidgetItem(f"{i + 1}. {step.label}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            self._step_list.addItem(item)

    def _on_steps_reordered(self, *_args) -> None:
        if self._busy():
            self._refresh_step_list()
            return
        order = [
            self._step_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self._step_list.count())
        ]
        if len(order) == len(self._steps) and sorted(order) == list(range(len(self._steps))):
            self._steps = [self._steps[i] for i in order]
        row = self._step_list.currentRow()
        self._refresh_step_list()
        if 0 <= row < len(self._steps):
            self._step_list.setCurrentRow(row)

    def _refresh_preset_combo(self) -> None:
        fid = self._filter_combo.currentData()
        self._preset_combo.blockSignals(True)
        self._preset_combo.clear()
        if not fid:
            self._preset_combo.blockSignals(False)
            return
        fdef = FILTERS[fid]
        presets = ensure_builtin_presets(fid, fdef.default_params)
        # Prefer Last when present (most recent interactive settings), else Default.
        preferred = "Last" if "Last" in presets else "Default"
        for name in sorted(presets.keys()):
            self._preset_combo.addItem(name)
        idx = self._preset_combo.findText(preferred)
        self._preset_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._preset_combo.blockSignals(False)

    def _params_from_selected_preset(self) -> tuple[dict, str]:
        fid = self._filter_combo.currentData()
        fdef = FILTERS[fid]
        presets = ensure_builtin_presets(fid, fdef.default_params)
        name = self._preset_combo.currentText()
        if name not in presets:
            name = "Default" if "Default" in presets else next(iter(presets), "")
        if name and name in presets:
            params = deepcopy(presets[name])
        else:
            params = deepcopy(fdef.default_params)
            name = "Default"
        # Merge defaults so older presets missing new keys still run.
        merged = {**fdef.default_params, **params}
        return merged, name

    def _add_step(self) -> None:
        fid = self._filter_combo.currentData()
        if not fid:
            return
        params, preset_name = self._params_from_selected_preset()
        self._steps.append(
            PipelineStep(filter_id=fid, params=params, preset_name=preset_name)
        )
        self._refresh_step_list()
        self._step_list.setCurrentRow(len(self._steps) - 1)

    def _selected_index(self) -> int | None:
        row = self._step_list.currentRow()
        return row if row >= 0 else None

    def _edit_step(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        step = self._steps[idx]
        result = edit_filter_params(
            step.filter_id,
            step.params,
            is_grayscale=False,
            parent=self,
            preset_name=step.preset_name,
        )
        if result is not None:
            step.params, step.preset_name = result
            self._refresh_step_list()
            self._step_list.setCurrentRow(idx)

    def _remove_step(self) -> None:
        idx = self._selected_index()
        if idx is not None:
            self._steps.pop(idx)
            self._refresh_step_list()

    def _move_step(self, delta: int) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        new_idx = idx + delta
        if 0 <= new_idx < len(self._steps):
            self._steps[idx], self._steps[new_idx] = self._steps[new_idx], self._steps[idx]
            self._refresh_step_list()
            self._step_list.setCurrentRow(new_idx)

    def _current_workflow(self) -> BatchWorkflow:
        bit = self._bit_depth.currentData()
        return BatchWorkflow(
            steps=[
                PipelineStep(
                    filter_id=s.filter_id,
                    params=deepcopy(s.params),
                    preset_name=s.preset_name,
                )
                for s in self._steps
            ],
            suffix=self._suffix.text().strip() or "_processed",
            bit_depth=int(bit) if bit is not None else 32,
            preserve_tree=self._preserve_tree.isChecked(),
            recursive=self._recursive.isChecked(),
            output_dir=self._output_dir.text().strip(),
        )

    def _apply_workflow(self, workflow: BatchWorkflow) -> None:
        self._steps = [
            PipelineStep(
                filter_id=s.filter_id,
                params=deepcopy(s.params),
                preset_name=s.preset_name,
            )
            for s in workflow.steps
        ]
        self._suffix.setText(workflow.suffix or "_processed")
        idx = self._bit_depth.findData(int(workflow.bit_depth))
        if idx >= 0:
            self._bit_depth.setCurrentIndex(idx)
        self._preserve_tree.setChecked(bool(workflow.preserve_tree))
        self._recursive.setChecked(bool(workflow.recursive))
        if workflow.output_dir:
            self._output_dir.setText(workflow.output_dir)
        self._refresh_step_list()

    def _import_current_workflow(self) -> None:
        steps, skipped = steps_from_operations(self._current_operations)
        if not steps:
            QMessageBox.information(
                self, "Current workflow",
                "None of the edits applied to the open image have a batch step:\n"
                + "\n".join(skipped),
            )
            return
        if self._steps:
            reply = QMessageBox.question(
                self, "Current workflow",
                f"Replace the {len(self._steps)}-step pipeline with the "
                f"{len(steps)} edits applied to the open image?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._steps = steps
        self._refresh_step_list()
        self._step_list.setCurrentRow(len(self._steps) - 1)
        if skipped:
            QMessageBox.information(
                self, "Current workflow",
                "These edits have no batch step and were skipped:\n" + "\n".join(skipped),
            )

    def _workflow_file_filter(self) -> str:
        ext = WORKFLOW_EXTENSION.lstrip(".")
        return f"Batch workflows (*.{ext});;All Files (*)"

    def _save_workflow(self) -> None:
        if not self._steps:
            QMessageBox.warning(
                self,
                "Save workflow",
                "Add at least one filter step before saving a workflow.",
            )
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save batch workflow",
            last_open_directory(),
            self._workflow_file_filter(),
        )
        if not path:
            return
        try:
            save_workflow(path, self._current_workflow())
            out = Path(path)
            if out.suffix.lower() != WORKFLOW_EXTENSION:
                out = out.with_suffix(WORKFLOW_EXTENSION)
            remember_save_path(str(out))
            self._status.setText(f"Saved workflow to {out.name}")
        except Exception as exc:
            QMessageBox.critical(self, "Save workflow failed", str(exc))

    def _load_workflow(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load batch workflow",
            last_open_directory(),
            self._workflow_file_filter(),
        )
        if not path:
            return
        try:
            workflow, warnings = load_workflow(path)
        except Exception as exc:
            QMessageBox.critical(self, "Load workflow failed", str(exc))
            return
        if not workflow.steps:
            QMessageBox.warning(
                self,
                "Load workflow",
                "The workflow file contains no usable filter steps.",
            )
            return
        if self._steps:
            reply = QMessageBox.question(
                self,
                "Load workflow",
                "Replace the current pipeline with the loaded workflow?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._apply_workflow(workflow)
        remember_open_path(path)
        msg = f"Loaded workflow ({len(workflow.steps)} step(s))"
        self._status.setText(msg)
        if warnings:
            QMessageBox.warning(
                self,
                "Load workflow",
                msg + " with warnings:\n\n" + "\n".join(warnings),
            )

    def _run_batch(self) -> None:
        if not self._steps:
            QMessageBox.warning(self, "Batch", "Add at least one filter to the pipeline.")
            return

        paths = list(self._input_files)
        if not paths:
            QMessageBox.warning(self, "Batch", "Add input files or a folder containing images.")
            return

        out_text = self._output_dir.text().strip()
        if not out_text:
            QMessageBox.warning(self, "Batch", "Select an output folder.")
            return
        output_dir = Path(out_text).expanduser()

        suffix = self._suffix.text().strip() or "_processed"
        preserve_tree = self._preserve_tree.isChecked()
        input_root = self._input_folder if preserve_tree else None
        if preserve_tree and input_root is None:
            input_root = Path(commonpath([str(p.parent) for p in paths]))

        planned = planned_output_paths(
            paths,
            output_dir,
            suffix=suffix,
            preserve_tree=preserve_tree,
            input_root=input_root,
        )
        existing = existing_output_paths(planned)
        if existing:
            sample = "\n".join(str(p) for p in existing[:12])
            if len(existing) > 12:
                sample += f"\n… and {len(existing) - 12} more"
            reply = QMessageBox.warning(
                self,
                "Overwrite existing files?",
                (
                    f"{len(existing)} of {len(planned)} output file(s) already exist:\n\n"
                    f"{sample}\n\n"
                    "Overwrite them?"
                ),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._set_running(True)
        self._progress.setVisible(True)
        self._progress.setMaximum(len(paths))
        self._progress.setValue(0)
        self._status.setText("Starting…")

        self._worker = _BatchWorker(
            paths,
            output_dir,
            list(self._steps),
            suffix,
            self._bit_depth.currentData(),
            preserve_tree,
            input_root,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _set_running(self, running: bool) -> None:
        self._running_cursor.set(False)
        self._in_group.setEnabled(not running)
        self._pipe_group.setEnabled(not running)
        self._out_group.setEnabled(not running)
        self._run_btn.setEnabled(not running)
        self._cancel_btn.setVisible(running)
        self._cancel_btn.setEnabled(running)

    def _cancel_batch(self) -> None:
        if not self._busy():
            return
        self._worker.cancel()
        self._cancel_btn.setEnabled(False)
        self._status.setText("Cancelling…")

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self._progress.setMaximum(max(total, 1))
        self._progress.setValue(min(current, total))
        self._status.setText(f"Processing {message} ({current}/{total})")

    def _on_finished(self, result: object) -> None:
        self._set_running(False)
        r = result  # type: BatchResult
        if r.cancelled:
            msg = f"Cancelled after {r.processed} image(s)."
        else:
            msg = f"Processed {r.processed} image(s)."
        if r.failed:
            msg += f" {len(r.failed)} failed."
        self._status.setText(msg)
        if r.failed:
            details = "\n".join(f"{p}: {e}" for p, e in r.failed[:10])
            if len(r.failed) > 10:
                details += f"\n… and {len(r.failed) - 10} more"
            title = "Batch cancelled with errors" if r.cancelled else "Batch complete with errors"
            QMessageBox.warning(self, title, msg + "\n\n" + details)
        elif r.cancelled:
            QMessageBox.information(self, "Batch cancelled", msg)
        else:
            QMessageBox.information(self, "Batch complete", msg)

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self._status.setText("Batch failed")
        QMessageBox.critical(self, "Batch failed", message)

    def reject(self) -> None:
        if self._busy():
            QMessageBox.warning(self, "Batch", "Wait for the batch to finish before closing.")
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._busy():
            QMessageBox.warning(self, "Batch", "Wait for the batch to finish before closing.")
            event.ignore()
            return
        super().closeEvent(event)
        # Closed with no run in progress: no hourglass may outlast it.
        self._running_cursor.set(False)
