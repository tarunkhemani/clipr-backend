"""Wire the real-user Reel queue separately from offline publishing simulations."""
from app.domain.base import utc_now
from app.publisher.instagram import InstagramAdapter
from app.publisher.instagram_graph import InstagramGraph
from app.publisher.runtime import Publisher
from app.storage.publishing_accounts import AccountService, ConnectedProvider
from app.storage.publishing_staging import DEFAULT_STAGING_BYTES


def build_instagram_publisher(repository, store, login, *, owner, key, sending_enabled=False, clock=utc_now):
    if not owner or type(sending_enabled) is not bool:
        raise ValueError("The Instagram publisher requires an owner and a boolean sending setting")
    accounts = AccountService(repository, {"instagram": login}, key=key, clock=clock)
    adapter = InstagramAdapter(repository, store, InstagramGraph(), sign_get=store.sign_get,
                               clock=clock, instagram_owner=owner)
    provider = ConnectedProvider(accounts, owner, adapter)
    return Publisher(repository, store, {"instagram": provider}, max_bytes=DEFAULT_STAGING_BYTES,
                     clock=clock, instagram_owner=owner, sending_enabled=sending_enabled)
