"""Publisher process with independent maintenance and provider loops."""
from datetime import timedelta
import threading
import time

from app.core.observability import log_event
from app.domain.base import new_id, utc_now
from app.domain.publishing_delivery import ProviderReply, PublishingProvider
from app.storage.publishing_dispatch import ClaimLost, HEARTBEAT_SECONDS, PublishingDispatch
from app.storage.publishing_service import PublishingQueue
from app.storage.publishing_staging import PublishingStaging
from app.storage.repository import StoreError


class Publisher:
    def __init__(self, repository, store, providers: dict[str, PublishingProvider], *, max_bytes, clock=utc_now,
                 instagram_owner=None, sending_enabled=True):
        self.worker_id = new_id()
        self.providers = providers
        self.clock = clock
        self.queue = PublishingQueue(repository, max_bytes=max_bytes, clock=clock)
        self.staging = PublishingStaging(repository, store, max_bytes=max_bytes, clock=clock)
        self.dispatch = PublishingDispatch(repository, clock=clock, instagram_owner=instagram_owner,
                                           sending_enabled=sending_enabled)

    def deliver_next(self, platform):
        provider = self.providers[platform]
        claim = self.dispatch.claim(platform, self.worker_id, prepare=callable(getattr(provider, "prepare", None)))
        if claim is None:
            return False
        transfer = None
        try:
            if not claim.checking:
                try:
                    transfer = self.staging.acquire_transfer(claim.operation.delivery_id)
                except StoreError as error:
                    if error.code not in {"staged_media_unavailable", "staged_media_expired"}:
                        raise
            if self.dispatch.start(claim, transfer):
                self._call(provider, claim, transfer)
        except ClaimLost:
            log_event("publisher_claim_lost", attempt_id=claim.id, outcome="stale")
        finally:
            if transfer:
                self.staging.release_transfer(transfer.id)
        return True

    def _call(self, provider, claim, transfer):
        finished, lost = threading.Event(), threading.Event()

        def renew():
            lease = transfer
            while not finished.wait(HEARTBEAT_SECONDS):
                try:
                    self.dispatch.heartbeat(claim)
                    if lease and lease.expires_at - self.clock() <= timedelta(minutes=5):
                        lease = self.staging.renew_transfer(lease.id)
                except Exception:
                    lost.set()
                    return

        heartbeat = threading.Thread(target=renew, name="publisher-heartbeat", daemon=True)
        heartbeat.start()
        try:
            try:
                if claim.preparing:
                    reply = provider.prepare(claim.operation, transfer.object_id)
                elif claim.checking:
                    reply = provider.check(claim.operation)
                else:
                    reply = provider.send(claim.operation, transfer.object_id)
                reply = ProviderReply.model_validate(reply)
            except Exception:
                # A transport or parsing failure could follow a successful write.
                # Never store raw exceptions, account information, or URLs here.
                reply = ProviderReply(outcome="unknown")
            if lost.is_set():
                raise ClaimLost()
            self.dispatch.finish(claim, reply)
        finally:
            finished.set()
            heartbeat.join()

    def prepare_next(self):
        batch = self.queue.expand_next()
        staged = self.staging.stage_next()
        return batch is not None or staged is not None

    def run_once(self):
        self.prepare_next()
        for platform in self.providers:
            self.deliver_next(platform)
        self.staging.sweep()
        self.staging.sweep_orphans()

    def run(self, stop=None, *, poll_seconds=1, heartbeat=None):
        """A stalled provider cannot occupy another provider's thread or the render worker."""
        stop = stop or threading.Event()

        def poll(callback):
            while not stop.is_set():
                try:
                    busy = callback()
                except Exception as error:
                    log_event("publisher_poll_failed", worker_id=self.worker_id, cause=type(error).__name__,
                              outcome="failed")
                    busy = False
                if not busy:
                    stop.wait(poll_seconds)

        next_sweep = 0

        def maintain():
            nonlocal next_sweep
            if heartbeat is not None:
                heartbeat()
            if time.monotonic() >= next_sweep:
                next_sweep = time.monotonic() + 60
                self.staging.sweep()
                self.staging.sweep_orphans()
            return self.prepare_next()

        threads = [threading.Thread(target=poll, name=f"publisher-{platform}",
                                    args=(lambda p=platform: self.deliver_next(p),)) for platform in self.providers]
        for thread in threads:
            thread.start()
        try:
            poll(maintain)
        finally:
            stop.set()
            for thread in threads:
                thread.join()
