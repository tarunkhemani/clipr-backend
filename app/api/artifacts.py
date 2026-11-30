"""Range-capable file responses hold a renewable lease through the last send."""
import anyio
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse


class LeasedFileResponse(FileResponse):
    def __init__(self, *args, retention, lease_id, **kwargs):
        super().__init__(*args, **kwargs)
        self.retention, self.lease_id = retention, lease_id

    async def __call__(self, scope, receive, send):
        async def renew():
            while True:
                await anyio.sleep(self.retention.settings.worker_heartbeat_seconds)
                await run_in_threadpool(self.retention.renew_download, self.lease_id)

        try:
            await run_in_threadpool(self.retention.renew_download, self.lease_id)
            async with anyio.create_task_group() as group:
                group.start_soon(renew)
                # ASGI pathsend can hand the path to a server which reads it
                # after this response returns. Stream here so lease release
                # means the file has been fully read and all sends awaited.
                scoped = dict(scope)
                scoped["extensions"] = {key: value for key, value in scope.get("extensions", {}).items()
                    if key != "http.response.pathsend"}
                await super().__call__(scoped, receive, send)
                group.cancel_scope.cancel()
        finally:
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(self.retention.release_download, self.lease_id)
