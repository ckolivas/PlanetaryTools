"""Floating/redocking must preserve edits; closing a dock must cancel them."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtCore import QSettings, Qt, QTimer
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtWidgets import QApplication, QDockWidget, QWidget

from planetary_tools.core.crop import CropRect
from planetary_tools.core.document import ImageDocument
from planetary_tools.ui.dialogs import _FilterDialog
from planetary_tools.ui.main_window import MainWindow


class _TestFilter(_FilterDialog):
    def _build_filter_params(self):
        pass

    def build_filter_func(self):
        return lambda data, grayscale: data + 0.1


class DetachableDockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = QSettings(str(Path(folder.name) / 'settings.ini'), QSettings.Format.IniFormat)
        for p in (patch('planetary_tools.ui.main_window.QSettings', return_value=settings),
                  patch('planetary_tools.core.presets.PRESET_DIR', Path(folder.name) / 'presets')):
            p.start()
            self.addCleanup(p.stop)

    def test_edit_survives_detach_redock_and_close_still_cancels(self):
        for tool in ('filter', 'crop'):
            for action in ('cancel', 'apply', 'close_window'):
                with self.subTest(tool=tool, action=action):
                    self.exercise_dock(tool, action)

    def test_tall_panel_scrolls_and_readouts_keep_their_height(self):
        from planetary_tools.ui.dialogs import AdaptiveDeconvDialog
        window = MainWindow()
        self.addCleanup(window.close)
        panel = AdaptiveDeconvDialog(False)
        window._filter_host_layout.addWidget(panel)
        window._filter_dock.set_panel_width(window._panel_width_for(panel))
        window._filter_dock.show()
        readouts = [panel._input_label, panel._output_label, panel._increase_label,
                    panel._noise_label]
        # A tall dock: spare height must not go to the readout lines.
        window.resize(1200, 1400)
        window.show()
        self.app.processEvents()
        self.assertGreater(window._filter_dock.height(), panel.sizeHint().height() + 200)
        for label in readouts:
            self.assertEqual(label.height(), label.sizeHint().height(), label.text())
        # A short one scrolls rather than cutting off OK/Cancel or forcing
        # the window taller than the screen.
        self.assertLess(window.minimumSizeHint().height(), panel.minimumSizeHint().height())
        window.resize(1200, 450)
        self.app.processEvents()
        self.assertTrue(window._filter_scroll.verticalScrollBar().isVisible())
        self.assertGreaterEqual(panel.height(), panel.minimumSizeHint().height())

    def test_grab_left_by_a_wayland_panel_drag_is_released(self):
        from PyQt6.QtCore import QEvent, QPoint, QPointF
        from PyQt6.QtGui import QMouseEvent
        window = MainWindow()
        self.addCleanup(window.close)
        dock = window._filter_dock
        dock.show()
        window.show()
        self.app.processEvents()
        real_event = QDockWidget.event

        def drag_then_grab(widget, event):
            # Qt 6.11 on Wayland: the drag runs to its drop, then the dock grabs.
            handled = real_event(widget, event)
            if event.type() == QEvent.Type.MouseMove:
                widget.grabMouse()
            return handled
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(50, 8), QPointF(50, 8),
                           Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier)
        self.addCleanup(lambda: QWidget.mouseGrabber() and QWidget.mouseGrabber().releaseMouse())
        with patch.object(QDockWidget, 'event', drag_then_grab):
            with patch('planetary_tools.ui.main_window._platform_window_drag', return_value=True):
                dock.event(move)
                self.assertIsNone(QWidget.mouseGrabber())
            # Elsewhere the grab carries a drag in progress, so it stays.
            with patch('planetary_tools.ui.main_window._platform_window_drag', return_value=False):
                dock.event(move)
                self.assertIs(QWidget.mouseGrabber(), dock)
        dock.releaseMouse()

    def test_window_resizes_and_redocks_after_title_bar_drag(self):
        from PyQt6.QtCore import QPoint
        from PyQt6.QtTest import QTest
        window = MainWindow()
        dock = window._filter_dock
        panel = _TestFilter('Test')
        window._filter_host_layout.addWidget(panel)
        dock.set_panel_width(window._panel_width_for(panel))
        window.resize(1200, 800)
        window.show()
        dock.show()
        self.addCleanup(window.close)
        self.app.processEvents()

        def pump():
            for _ in range(5):
                QTest.qWait(60)
        start = QPoint(100, 8)
        QTest.mousePress(dock, Qt.MouseButton.LeftButton, pos=start)
        for i in range(1, 8):
            QTest.mouseMove(dock, start + QPoint(-15*i, 5*i))
            self.app.processEvents()
        QTest.mouseRelease(dock, Qt.MouseButton.LeftButton, pos=start + QPoint(-105, 35))
        pump()
        self.assertTrue(dock.isFloating())
        floating_at = dock.geometry()
        canvas = window.centralWidget()
        for size in ((1400, 900), (1000, 700)):
            window.resize(*size)
            pump()
            self.assertEqual(canvas.width(), size[0])
        # The floating panel stays where it was dropped.
        self.assertEqual(dock.geometry(), floating_at)
        dock.setFloating(False)
        pump()
        # Redocked beside the canvas, which shares the width with it.
        self.assertFalse(dock.isFloating())
        self.assertGreater(canvas.width() + dock.width(), 1000 - 20)
        self.assertLessEqual(canvas.width() + dock.width(), 1000)
        window.resize(1300, 850)
        pump()
        self.assertGreater(canvas.width() + dock.width(), 1300 - 20)

    def test_background_is_painted_after_repeated_redocking(self):
        window = MainWindow()
        dock = window._filter_dock
        host = window._filter_host
        window.show()
        dock.show()
        try:
            self.assertFalse(window.isAnimated())
            for _ in range(5):
                for area in (Qt.DockWidgetArea.LeftDockWidgetArea,
                             Qt.DockWidgetArea.RightDockWidgetArea):
                    dock.setFloating(True)
                    self.app.processEvents()
                    window.addDockWidget(area, dock)
                    dock.setFloating(False)
                    self.app.processEvents()
                    self.assertFalse(dock._redock_refresh.isActive())
                    # Render without forcing a window background. The host
                    # must paint its own opaque surface after reparenting.
                    image = QImage(host.size(), QImage.Format.Format_ARGB32)
                    image.fill(Qt.GlobalColor.transparent)
                    painter = QPainter(image)
                    try:
                        host.render(painter, flags=QWidget.RenderFlag.DrawChildren)
                    finally:
                        painter.end()
                    self.assertEqual(image.pixelColor(1, 1).alpha(), 255)
                    self.assertEqual(image.pixelColor(1, 1).rgb(),
                                     host.palette().color(host.backgroundRole()).rgb())
            # A queued refresh must not reopen a closed dock or affect a
            # second detach performed before the queued update is delivered.
            dock.setFloating(True)
            dock.setFloating(False)
            dock.hide()
            self.app.processEvents()
            self.assertFalse(dock.isVisible())
            dock.show()
            dock.setFloating(True)
            dock.setFloating(False)
            dock.setFloating(True)
            self.app.processEvents()
            self.assertTrue(dock.isFloating())
            self.assertFalse(dock._redock_refresh.isActive())
        finally:
            window.close()

    def exercise_dock(self, tool, action):
        accept = action == 'apply'
        window = MainWindow()
        data = np.full((40, 60, 3), 0.25, dtype=np.float32)
        window._set_document(ImageDocument(data.copy()))
        window.show()
        errors = []
        dock = window._filter_dock

        def interact():
            try:
                panel = window._active_filter_dlg
                required = (QDockWidget.DockWidgetFeature.DockWidgetMovable
                            | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
                for child in window.findChildren(QDockWidget):
                    self.assertEqual(child.features() & required, required)
                if tool == 'crop':
                    panel.set_selected_rect(5, 6, 20, 15)
                for area in (Qt.DockWidgetArea.LeftDockWidgetArea,
                             Qt.DockWidgetArea.RightDockWidgetArea):
                    dock.setFloating(True)
                    self.app.processEvents()
                    self.assertTrue(dock.isFloating())
                    self.assertTrue(window._filter_loop.isRunning())
                    # Window managers can temporarily hide a floating dock.
                    dock.hide()
                    self.app.processEvents()
                    dock.show()
                    window.addDockWidget(area, dock)
                    dock.setFloating(False)
                    self.app.processEvents()
                    self.assertFalse(dock.isFloating())
                    self.assertEqual(window.dockWidgetArea(dock), area)
                    self.assertTrue(window._filter_loop.isRunning())
                    self.assertIs(window._active_filter_dlg, panel)
                    if tool == 'crop':
                        self.assertEqual(panel.crop_rect(), CropRect(5, 6, 20, 15))
                        self.assertTrue(window._canvas._crop_selection_enabled)
                    else:
                        self.assertTrue(window._preview.is_active)
                dock.setFloating(True)
                if accept:
                    panel._accept()
                elif action == 'close_window':
                    window.close()
                else:
                    dock.close()
            except BaseException as exc:
                errors.append(exc)
                window._active_filter_dlg._reject()

        try:
            QTimer.singleShot(30, interact)
            if tool == 'crop':
                window._run_crop_image()
            else:
                window._run_filter_dialog(_TestFilter('Test'), 'Test')
            self.assertFalse(errors, errors)
            self.assertFalse(window._filter_dialog_open)
            self.assertFalse(window._preview.is_active)
            self.assertFalse(dock.isVisible())
            expected = data if not accept else (data[6:21, 5:25] if tool == 'crop' else data + 0.1)
            np.testing.assert_array_equal(window._document.data, expected)
            if accept:
                window._undo_action()
                np.testing.assert_array_equal(window._document.data, data)
            else:
                self.assertFalse(window._undo.stack.can_undo())
        finally:
            window._document.modified = False
            window.close()


if __name__ == '__main__':
    unittest.main()
