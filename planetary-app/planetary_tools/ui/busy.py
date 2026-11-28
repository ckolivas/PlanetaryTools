"""The hourglass cursor, shown while work runs that cannot be cancelled.

Work marks itself with :func:`busy_cursor` (a context manager) or a
:class:`BusyState` (for work that starts and ends in different slots, such
as a background thread). The hourglass shows while any work is marked,
except when a cancel option is on screen: a progress dialog with Cancel
marks itself with :func:`cancellable`, and a modal dialog opened while
busy, such as an error message or a question, suspends it until it closes.

Slow work runs through :func:`run_waiting`, which keeps the window handling
window-system events meanwhile. Without that, on Wayland, work started from
a menu or dialog shows no hourglass: the compositor tells PT the pointer is
back over the main window only through an event, which the work would hold
up until it ended.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import threading
from typing import Any, TypeVar

from PyQt6.QtCore import QEvent, QEventLoop, QObject, Qt, QThread
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QApplication, QDialog


class _BusyCursor(QObject):
    """Counts busy work and cancel options, and shows the cursor they call for."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.cancellable = 0
        self.prompts: set[int] = set()
        self.shown = False
        self.watching: QApplication | None = None

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        kind = event.type()
        if kind == QEvent.Type.Show and isinstance(obj, QDialog) and obj.isModal():
            self.prompts.add(id(obj))
            self.update()
        elif kind == QEvent.Type.Hide and id(obj) in self.prompts:
            self.prompts.discard(id(obj))
            self.update()
        return False

    def update(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        # Watch for modal dialogs only while busy, so idle events skip Python.
        if self.depth and self.watching is None:
            app.installEventFilter(self)
            self.watching = app
        elif not self.depth and self.watching is not None:
            self.watching.removeEventFilter(self)
            self.watching = None
            self.prompts.clear()
        want = bool(self.depth) and not self.cancellable and not self.prompts
        if want == self.shown:
            return
        self.shown = want
        if want:
            QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        else:
            QApplication.restoreOverrideCursor()


_cursor = _BusyCursor()


def busy_begin() -> None:
    """Mark work as running; pair with :func:`busy_end`."""
    _cursor.depth += 1
    _cursor.update()


def busy_end() -> None:
    _cursor.depth = max(0, _cursor.depth - 1)
    _cursor.update()


@contextmanager
def busy_cursor() -> Iterator[None]:
    """Show the hourglass while the block runs."""
    busy_begin()
    try:
        yield
    finally:
        busy_end()


@contextmanager
def cancellable() -> Iterator[None]:
    """A cancel option is on screen, so no hourglass while the block runs."""
    _cursor.cancellable += 1
    _cursor.update()
    try:
        yield
    finally:
        _cursor.cancellable = max(0, _cursor.cancellable - 1)
        _cursor.update()


_T = TypeVar("_T")
_waiting = False


def run_waiting(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """Run ``fn`` with the hourglass, and return its result or raise its error.

    ``fn`` runs on a worker thread while the GUI thread handles window-system
    events, so the hourglass reaches the screen and the window repaints.
    Clicks and keys stay queued until ``fn`` returns. ``fn`` must not touch
    widgets. Nested calls, and calls off the GUI thread, run ``fn`` directly.
    """
    global _waiting
    app = QApplication.instance()
    with busy_cursor():
        if _waiting or app is None or QThread.currentThread() is not app.thread():
            return fn(*args, **kwargs)
        outcome: list[tuple[bool, Any]] = []
        done = threading.Event()

        def work() -> None:
            try:
                outcome.append((True, fn(*args, **kwargs)))
            except BaseException as exc:  # Re-raised on the GUI thread.
                outcome.append((False, exc))
            finally:
                done.set()

        _waiting = True
        try:
            threading.Thread(target=work, name="PT busy work", daemon=True).start()
            while not done.wait(0.01):
                app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        finally:
            _waiting = False
        ok, value = outcome[0]
        if ok:
            return value
        raise value


def cursor_is_busy() -> bool:
    """Whether the hourglass is showing (for tests)."""
    return _cursor.shown


class BusyState:
    """Busy work that starts and ends in separate slots, such as a thread.

    Setting it busy twice, or idle twice, counts once.
    """

    def __init__(self) -> None:
        self._busy = False

    def set(self, busy: bool) -> None:
        busy = bool(busy)
        if busy == self._busy:
            return
        self._busy = busy
        if busy:
            busy_begin()
        else:
            busy_end()
