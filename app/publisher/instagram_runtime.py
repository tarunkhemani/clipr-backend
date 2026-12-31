"""Wire the real owner queue separately from offline publishing simulations."""
from app.domain.base import utc_now
from app.publisher.instagram import InstagramAdapter
from app.publisher.instagram_graph import InstagramGraph
from app.publisher.runtime import Publisher
from app.publisher.youtube import YouTubeAdapter
from app.publisher.youtube_data import YouTubeData
from app.storage.publishing_accounts import AccountService, ConnectedProvider
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES


def build_instagram_publisher(repository, store, login, *, owner, key, sending_enabled=False, clock=utc_now,
                              google=None):
    if not owner or type(sending_enabled) is not bool:
        raise ValueError("The Instagram publisher requires an owner and a boolean sending setting")
    accounts = AccountService(repository, {"instagram": login, **({"youtube": google} if google else {})},
                              key=key, clock=clock)
    adapter = InstagramAdapter(repository, store, InstagramGraph(), sign_get=store.sign_get,
                               clock=clock, instagram_owner=owner)
    providers = {"instagram": ConnectedProvider(accounts, owner, adapter)}
    if google:
        providers["youtube"] = ConnectedProvider(accounts, owner, YouTubeAdapter(
            repository, store, YouTubeData(), key=key, clock=clock, instagram_owner=owner))
    return Publisher(repository, store, providers, max_bytes=DEFAULT_STAGING_BYTES,
                     clock=clock, instagram_owner=owner, sending_enabled=sending_enabled)
