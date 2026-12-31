"""Keep requests within a provider's limit for each minute, also when several are sent at once."""
from contextlib import contextmanager
import threading
import time

from app.media.process import check_cancelled
from app.storage.resource_service import check_execution


class Pacer:
    def __init__(self, starts=10, seconds=61.0, *, clock=time.monotonic, sleep=time.sleep):
        self.starts, self.seconds, self.clock, self.sleep = starts, seconds, clock, sleep
        self._running, self._ended, self._lock = 0, [], threading.Lock()

    @contextmanager
    def turn(self):
        """A request counts until a minute after its end. The provider counts it when the upload arrives, not when it starts."""
        while True:
            with self._lock:
                now = self.clock()
                self._ended = [end for end in self._ended if now - end < self.seconds]
                if self._running + len(self._ended) < self.starts:
                    self._running += 1
                    break
                left = self.seconds - (now - self._ended[0]) if self._ended else .5
            check_execution()
            check_cancelled()
            self.sleep(min(.5, left))
        try:
            yield
        finally:
            with self._lock:
                self._running -= 1
                self._ended.append(self.clock())
