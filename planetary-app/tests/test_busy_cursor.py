"""The hourglass shows while work runs that cannot be cancelled."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from planetary_tools.core.document import ImageDocument
from planetary_tools.ui import busy
from planetary_tools.ui.busy import (
    BusyState, busy_cursor, cancellable, cursor_is_busy, run_waiting,
)
from planetary_tools.ui.dialogs import WaveletSharpenDialog
from planetary_tools.ui.main_window import MainWindow


def cursor_shape():
    cursor = QApplication.overrideCursor()
    return None if cursor is None else cursor.shape()


def image():
    return (np.random.default_rng(4).random((48, 64, 3)) * .3).astype(np.float32)


class BusyCursorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self):
        # Nothing may leave the hourglass behind.
        self.assertIsNone(QApplication.overrideCursor())
        self.assertEqual(busy._cursor.depth, 0)

    def test_hourglass_while_busy_nested_and_after_errors(self):
        with busy_cursor():
            self.assertEqual(cursor_shape(), Qt.CursorShape.WaitCursor)
            with busy_cursor():
                self.assertTrue(cursor_is_busy())
            self.assertEqual(cursor_shape(), Qt.CursorShape.WaitCursor)
        self.assertIsNone(cursor_shape())
        with self.assertRaises(ValueError), busy_cursor():
            raise ValueError

    def test_cancel_option_on_screen_has_no_hourglass(self):
        with busy_cursor():
            with cancellable():
                self.assertIsNone(cursor_shape())
                with busy_cursor():
                    self.assertFalse(cursor_is_busy())
            self.assertTrue(cursor_is_busy())

    def test_modal_prompt_opened_while_busy_suspends_it(self):
        seen = []
        with busy_cursor():
            box = QMessageBox(QMessageBox.Icon.Warning, 'Title', 'Text')

            def answer():
                seen.append(cursor_is_busy())
                box.accept()
            QTimer.singleShot(0, answer)
            box.exec()
            self.assertTrue(cursor_is_busy())
        self.assertEqual(seen, [False])
        # A modeless window is no prompt.
        with busy_cursor():
            window = QDialog()
            window.show()
            self.assertTrue(cursor_is_busy())
            window.close()

    def test_run_waiting_works_off_the_gui_thread_while_events_run(self):
        import threading
        import time
        ticks = []
        timer = QTimer()
        timer.timeout.connect(lambda: ticks.append(cursor_is_busy()))
        timer.start(5)
        self.addCleanup(timer.stop)

        def work(a, b=0):
            time.sleep(.1)
            return threading.current_thread() is threading.main_thread(), a + b
        self.assertEqual(run_waiting(work, 2, b=3), (False, 5))
        # The window kept handling events, under the hourglass.
        self.assertTrue(ticks)
        self.assertTrue(all(ticks))
        timer.stop()
        with self.assertRaisesRegex(OSError, 'unreadable'):
            run_waiting(lambda: (_ for _ in ()).throw(OSError('unreadable')))

    def test_nested_run_waiting_runs_directly(self):
        import threading

        def inner():
            return threading.current_thread().name
        name = run_waiting(lambda: run_waiting(inner))
        self.assertEqual(name, 'PT busy work')

    def test_busy_state_counts_once(self):
        state = BusyState()
        state.set(True)
        state.set(True)
        self.assertTrue(cursor_is_busy())
        state.set(False)
        state.set(False)
        self.assertFalse(cursor_is_busy())


class MainWindowBusyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.root = root

        def settings():
            return QSettings(str(root/'settings.ini'), QSettings.Format.IniFormat)
        for target, value in (('planetary_tools.core.presets.PRESET_DIR', root/'presets'),
                              ('planetary_tools.ui.recent_files._settings', settings)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.window = MainWindow()

        def close():
            if self.window._document is not None:
                self.window._document.modified = False
            self.window.close()
        self.addCleanup(close)

    def tearDown(self):
        self.assertIsNone(QApplication.overrideCursor())

    def test_open_save_undo_and_preview_show_the_hourglass(self):
        seen = {}

        def load(path):
            seen['load'] = cursor_is_busy()
            return ImageDocument(image())
        with patch('planetary_tools.ui.main_window.load_image', load):
            self.assertTrue(self.window._open_path(self.root/'a.png', confirm_unsaved=False))

        def save(doc, path, bit_depth=None):
            seen['save'] = cursor_is_busy()
        with patch('planetary_tools.ui.main_window.save_image', save):
            self.window._write_document(str(self.root/'b.png'))

        self.window._commit_filter('Edit', image() * 2)
        with patch.object(self.window._canvas, 'refresh',
                          lambda: seen.setdefault('undo', cursor_is_busy())):
            self.window._undo_action()

        # Background preview work has no cancel of its own.
        self.window._preview.busy_changed.emit(True)
        seen['preview'] = cursor_is_busy()
        self.window._preview.busy_changed.emit(True)
        self.window._preview.busy_changed.emit(False)
        seen['preview done'] = cursor_is_busy()
        self.assertEqual(seen, {'load': True, 'save': True, 'undo': True,
                                'preview': True, 'preview done': False})

    def test_failed_open_shows_its_error_without_the_hourglass(self):
        seen = []

        def critical(*args):
            seen.append(cursor_is_busy())

        def fail(path):
            raise OSError('unreadable')
        with patch('planetary_tools.ui.main_window.load_image', fail), \
             patch.object(QMessageBox, 'critical', critical):
            self.assertFalse(self.window._open_path(self.root/'a.png', confirm_unsaved=False))
        self.assertEqual(seen, [False])

    def test_auto_search_progress_offers_cancel_so_no_hourglass(self):
        panel = WaveletSharpenDialog(False)
        self.addCleanup(panel.close)
        seen = []

        def search(*args, progress, **kwargs):
            seen.append(cursor_is_busy())
            progress(1.0, 0.0, 0.0, 0.0, 1.0, 1.0)
            seen.append(cursor_is_busy())
            from types import SimpleNamespace
            return SimpleNamespace(fine=1.0, medium=0.0, coarse=0.0, chunky=0.0)
        panel._auto_wavelet_sharpen_params = search
        panel.set_input_brightness(image(), False)
        # Even with a preview running behind it.
        with busy_cursor():
            panel._run_auto_search()
            self.assertTrue(cursor_is_busy())
        self.assertEqual(seen, [False, False])


if __name__ == '__main__':
    unittest.main()
