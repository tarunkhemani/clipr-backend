from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import numpy as np
from pydantic import ValidationError
import pytest
import sqlalchemy as sa

from app.core.settings import get_settings, initialize_storage
from app.domain.base import Rational
from app.domain.proxy import FrameMap, ProxySpec
from app.domain.records import ProjectCreate
from app.media.errors import MediaError
from app.media.import_limits import ImportLimits
from app.media.normalization import geometry_for
from app.media.probe import binary, probe_media
from app.media.process import run_process
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.proxy_service import ProxyService
from app.storage.repository import Repository, StoreError
from app.storage import tables as t


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv("CLIPR_ENV_FILE", "")
    monkeypatch.setenv("CLIPR_DATA_DIR", str(tmp_path / "data"))
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PEXELS_API_KEY", "PIXABAY_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    settings = get_settings()
    initialize_storage(settings)
    yield settings
    get_settings.cache_clear()


@pytest.fixture
def repo(environment):
    database = Database(environment.data_dir)
    database.upgrade()
    yield Repository(database)
    database.close()


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    folder = tmp_path_factory.mktemp("proxy-sources")
    from tools.generate_proxy_fixtures import generate
    return generate(folder)


def imported(repo, path):
    with path.open("rb") as stream:
        return AssetService(repo).import_stream(stream, path.name)


def decoded_rgb(repo, path):
    probe = probe_media(path)
    with repo.store.attempt() as attempt:
        raw = Path(attempt.path(".rgb"))
        run_process([binary("ffmpeg"), "-v", "error", "-noautorotate", "-threads", "1", "-i", str(path),
                     "-map", f"0:{probe.video.index}", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "1", str(raw)])
        return np.fromfile(raw, dtype=np.uint8).reshape(-1, probe.video.height, probe.video.width, 3)


def frame_map(repo, proxy):
    _, path = AssetService(repo).resolve(proxy.frame_map_asset_id)
    return FrameMap.model_validate_json(path.read_text())


@pytest.mark.parametrize("source", ["source.mp4", "narrow.mp4", "sar.mp4", "rotated_sar.mp4", "offset.mp4", "delayed_audio.mp4", "audio_tail.mp4", "video_delay.mp4"])
def test_proxy_preserves_source_and_records_geometry_audio_and_origin(repo, media, source):
    asset = imported(repo, media / source)
    before = repo.get_asset(asset.id)
    proxy = ProxyService(repo).create(asset.id, ProxySpec(width=128, height=128))
    assert repo.get_asset(asset.id) == before
    assert AssetService(repo).resolve(asset.id)[1].read_bytes() == (media / source).read_bytes()
    metadata, path = AssetService(repo).resolve(proxy.proxy_asset_id)
    assert metadata.metadata.rotation in (None, 0)
    assert metadata.metadata.sample_aspect_ratio.fraction() == 1
    assert (metadata.metadata.width, metadata.metadata.height) == (128, 128)
    mapping = frame_map(repo, proxy)
    assert mapping.source_time_us(proxy.source_duration_us) == proxy.source_duration_us
    assert len(decoded_rgb(repo, path)) == proxy.proxy_frame_count
    if source == "offset.mp4":
        assert proxy.source_origin_us == 5_000_000
        assert mapping.source_frame_time_us(0) == 0
    if source == "sar.mp4":
        assert proxy.geometry.source_sar.fraction() == 2
        assert (proxy.geometry.scaled_width, proxy.geometry.scaled_height) == (128, 40)
    if source == "rotated_sar.mp4":
        assert (proxy.geometry.scaled_width, proxy.geometry.scaled_height) == (40, 128)
    if source in {"delayed_audio.mp4", "audio_tail.mp4", "video_delay.mp4"}:
        assert proxy.audio_state == "present" and proxy.speech_state == "not_analyzed"
    else:
        assert proxy.audio_state == "absent" and proxy.speech_state == "unavailable"
    if source == "audio_tail.mp4":
        assert mapping.source_video_end_us == 1_000_000
        assert any("last video frame" in warning for warning in proxy.warnings)
    if source == "video_delay.mp4":
        assert mapping.source_frame_time_us(0) > 0
        assert any("first video frame" in warning for warning in proxy.warnings)
    assert not list((repo.store.root / "tmp").iterdir())


@pytest.mark.parametrize("rotation,colors", [
    (90, [(0, 255, 0), (255, 255, 0), (255, 0, 0), (0, 0, 255)]),
    (180, [(255, 255, 0), (0, 0, 255), (0, 255, 0), (255, 0, 0)]),
    (270, [(0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 0)]),
])
def test_rotations_match_visible_corner_colors(repo, media, rotation, colors):
    asset = imported(repo, media / f"rotated{rotation}.mp4")
    proxy = ProxyService(repo).create(asset.id, ProxySpec(width=128, height=128))
    _, path = AssetService(repo).resolve(proxy.proxy_asset_id)
    frame = decoded_rgb(repo, path)[0]
    g = proxy.geometry
    for (x, y), color in zip(((.25, .25), (.75, .25), (.25, .75), (.75, .75)), colors):
        actual = frame[g.offset_y + int(y * g.scaled_height), g.offset_x + int(x * g.scaled_width)]
        assert np.max(np.abs(actual.astype(int) - color)) < 20
    assert probe_media(path).video.rotation in (None, 0)


@pytest.mark.parametrize("source,rate", [("vfr.mp4", Rational(numerator=30, denominator=1)), ("ntsc.mp4", Rational(numerator=30000, denominator=1001))])
def test_frame_map_identifies_actual_decoded_frames_across_vfr_and_ntsc(repo, media, source, rate):
    asset = imported(repo, media / source)
    proxy = ProxyService(repo).create(asset.id, ProxySpec(width=96, height=64, frame_rate=rate))
    mapping = frame_map(repo, proxy)
    _, path = AssetService(repo).resolve(proxy.proxy_asset_id)
    originals = decoded_rgb(repo, media / source)[:, 32, 48].astype(int)
    encoded = decoded_rgb(repo, path)[:, 32, 48].astype(int)
    observed = np.square(encoded[:, None] - originals[None, :]).sum(axis=2).argmin(axis=1).tolist()
    assert observed == mapping.proxy_source_frames
    if source == "vfr.mp4":
        assert len(set(b - a for a, b in zip(mapping.source_pts, mapping.source_pts[1:]))) > 1
    else:
        assert mapping.proxy_source_frames == list(range(6))


def test_contain_and_cover_are_explicit_and_fill_narrow_sources(repo, media):
    source = imported(repo, media / "narrow.mp4")
    contain = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128, fit="contain"))
    cover = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128, fit="cover"))
    assert contain.id != cover.id
    assert contain.geometry.offset_x > 0
    assert cover.geometry.offset_y < 0
    assert cover.geometry.scaled_width >= 128 and cover.geometry.scaled_height >= 128
    frame = decoded_rgb(repo, AssetService(repo).resolve(contain.proxy_asset_id)[1])[0]
    # Exclude the codec/chroma boundary next to the colored image.
    assert frame[:, :contain.geometry.offset_x - 8].max() < 10
    filled = decoded_rgb(repo, AssetService(repo).resolve(cover.proxy_asset_id)[1])[0]
    assert filled[:, :8].max(axis=2).mean() > 100


def test_audio_offset_and_tail_are_not_dropped(repo, media):
    source = imported(repo, media / "delayed_audio.mp4")
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128))
    _, path = AssetService(repo).resolve(proxy.proxy_asset_id)
    with repo.store.attempt() as attempt:
        raw = Path(attempt.path(".pcm"))
        run_process([binary("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "f32le", str(raw)])
        samples = np.fromfile(raw, dtype=np.float32)
    assert len(samples) >= 48_000
    assert np.sqrt(np.mean(samples[:9600] ** 2)) < .001
    assert np.sqrt(np.mean(samples[16800:24000] ** 2)) > .03
    assert np.sqrt(np.mean(samples[43200:48000] ** 2)) < .001


def test_proxy_reuse_restart_missing_artifact_and_immutable_links(repo, media, monkeypatch):
    source = imported(repo, media / "source.mp4")
    project = repo.create_project(ProjectCreate(name="Original stays editable"))
    revision = repo.save(project.id, 1, add_asset=source.id)
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=128, height=128))
    assert repo.get_revision(project.id) == revision
    assert ProxyService(repo).create(source.id, proxy.spec) == proxy
    root = repo.store.root
    repo.database.close()
    restarted = Database(root)
    restarted.upgrade()
    restored = Repository(restarted)
    try:
        assert ProxyService(restored).resolve(proxy.id) == proxy
        with restarted.engine.connect() as connection:
            assert connection.exec_driver_sql("PRAGMA foreign_key_check").all() == []
        with pytest.raises(sa.exc.IntegrityError, match="immutable"):
            with restarted.engine.begin() as connection:
                connection.execute(t.analysis_proxies.update().values(record={}))
        _, path = AssetService(restored).resolve(proxy.frame_map_asset_id)
        path.write_bytes(b"damaged mapping")
        with pytest.raises(StoreError) as caught:
            ProxyService(restored).resolve(proxy.id)
        assert caught.value.code == "asset_changed"
        replacement = ProxyService(restored).create(source.id, proxy.spec)
        assert replacement.id != proxy.id and replacement.input_hash == proxy.input_hash
        assert ProxyService(restored).create(source.id, proxy.spec) == replacement
        assert restored.get_proxy(proxy.id) == proxy
        assert AssetService(restored).resolve(source.id)[1].read_bytes() == (media / "source.mp4").read_bytes()
    finally:
        restarted.close()


def test_migration_preserves_0002_asset_json_exactly(environment, media):
    from legacy_records import seed_asset
    database = Database(environment.data_dir)
    database.upgrade("0002")
    repo = Repository(database)
    source = seed_asset(repo, media / "source.mp4")
    with repo.engine.connect() as connection:
        before = connection.exec_driver_sql("SELECT record FROM assets WHERE id = ?", (source.id,)).scalar_one()
    database.upgrade()
    with repo.engine.connect() as connection:
        assert connection.exec_driver_sql("SELECT record FROM assets WHERE id = ?", (source.id,)).scalar_one() == before
        assert connection.exec_driver_sql("SELECT version_num FROM alembic_version").scalar_one() == "0012"
    database.close()


@pytest.mark.parametrize("spec", [{"width": 65}, {"height": 2048}, {"fit": "stretch"}, {"frame_rate": {"numerator": 120, "denominator": 1}}])
def test_invalid_proxy_settings_rejected(spec):
    with pytest.raises(ValidationError):
        ProxySpec(**spec)


def test_invalid_timing_and_proxy_tail_cannot_be_used_as_source_cuts(repo, media):
    source = imported(repo, media / "ntsc.mp4")
    proxy = ProxyService(repo).create(source.id, ProxySpec(width=96, height=64))
    mapping = frame_map(repo, proxy)
    with pytest.raises(ValueError):
        mapping.source_time_us(proxy.source_duration_us + 1)
    for field, value in (("source_pts", [0] * len(mapping.source_pts)),
                         ("proxy_source_frames", [0] * len(mapping.proxy_source_frames))):
        payload = mapping.model_dump(mode="json")
        payload[field] = value
        with pytest.raises(ValidationError):
            FrameMap.model_validate(payload)


def test_render_failure_and_byte_limit_preserve_original(repo, media, monkeypatch):
    import app.storage.proxy_service as service
    source = imported(repo, media / "source.mp4")
    original = service.run_process
    def failed(args, **kwargs):
        if "-vf" in args:
            raise MediaError("fixture_failure", "Render failed")
        return original(args, **kwargs)
    monkeypatch.setattr(service, "run_process", failed)
    with pytest.raises(MediaError):
        ProxyService(repo).create(source.id, ProxySpec(width=128, height=128))
    assert not repo.list_proxies(source.id)
    assert not list((repo.store.root / "tmp").iterdir())
    assert AssetService(repo).resolve(source.id)[1].read_bytes() == (media / "source.mp4").read_bytes()
    monkeypatch.setattr(service, "run_process", original)
    monkeypatch.setattr(ImportLimits, "configured", classmethod(lambda cls: replace(ImportLimits(), max_bytes=10)))
    with pytest.raises(StoreError) as caught:
        ProxyService(repo).create(source.id, ProxySpec(width=128, height=128))
    assert caught.value.code == "import_too_large"
    assert not repo.list_proxies(source.id)


def test_audio_only_source_is_preserved_without_invalid_proxy(repo, media):
    source = imported(repo, media / "tone.wav")
    with pytest.raises(StoreError) as caught:
        ProxyService(repo).create(source.id)
    assert caught.value.code == "no_video"
    assert AssetService(repo).resolve(source.id)[1].read_bytes() == (media / "tone.wav").read_bytes()


def test_proxy_api_exposes_checked_assets_and_keeps_source_revision(environment, media, monkeypatch):
    import main
    monkeypatch.setattr(main, "settings", environment)
    with TestClient(main.app) as client:
        source = client.post("/api/v1/assets/upload", files={"file": ("video", (media / "source.mp4").read_bytes())}).json()
        result = client.post(f"/api/v1/assets/{source['id']}/proxies", json={"width": 128, "height": 128})
        assert result.status_code == 201, result.text
        proxy = result.json()
        assert client.get(f"/api/v1/proxies/{proxy['id']}").json() == proxy
        assert client.get(f"/api/v1/assets/{source['id']}/proxies").json() == [proxy]
        mapping = client.get(f"/api/v1/assets/{proxy['frame_map_asset_id']}/content")
        assert mapping.status_code == 200
        FrameMap.model_validate(mapping.json())
        assert client.get(f"/api/v1/assets/{source['id']}").json() == source
        assert client.post(f"/api/v1/assets/{source['id']}/proxies", json={"width": 99}).status_code == 422


def test_unsupported_transform_is_explicit_and_extreme_contain_is_safe(media):
    video = probe_media(media / "source.mp4").video
    with pytest.raises(MediaError) as caught:
        geometry_for(replace(video, rotation=45), ProxySpec())
    assert caught.value.code == "unsupported_rotation"
    extreme = replace(video, width=2, height=8192, sample_aspect_ratio=Fraction(1))
    geometry = geometry_for(extreme, ProxySpec())
    assert geometry.scaled_width == 2 and geometry.scaled_height == 640
    with pytest.raises(MediaError) as caught:
        geometry_for(extreme, ProxySpec(fit="cover"))
    assert caught.value.code == "unsupported_proxy_geometry"


@pytest.mark.parametrize("a,b,c,d", [(131072, 0, 0, 65536), (65536, 1000, 0, 65536), (-65536, 0, 0, 65536)])
def test_nonrotation_display_matrices_are_not_silently_discarded(media, a, b, c, d):
    video = probe_media(media / "source.mp4").video
    matrix = f"00000000: {a} {b} 0\n00000001: {c} {d} 0\n00000002: 0 0 1073741824\n"
    with pytest.raises(MediaError) as caught:
        geometry_for(replace(video, rotation=0, display_matrix=matrix), ProxySpec())
    assert caught.value.code == "unsupported_display_transform"


def test_normalization_concurrency_rejects_extra_work(repo, media):
    from app.storage.resource_service import operation
    source = imported(repo, media / "source.mp4")
    with operation(repo, "held-normalization") as context:
        lease = context.service.acquire(context, "render", "")
        try:
            with pytest.raises(StoreError) as caught:
                ProxyService(repo).create(source.id)
        finally:
            context.service.release(context, lease)
    assert caught.value.code == "normalization_busy"
    assert not repo.list_proxies(source.id)


def test_frame_map_missing_timing_and_bounds_do_not_become_invented_frames(repo, media, monkeypatch):
    import app.media.normalization as normalization
    def broken(args, **kwargs):
        Path(args[args.index("-o") + 1]).write_text("pts=N/A|duration=1\n")
    monkeypatch.setattr(normalization, "run_process", broken)
    source = imported(repo, media / "source.mp4")
    with pytest.raises(MediaError) as caught:
        ProxyService(repo).create(source.id)
    assert caught.value.code == "invalid_frame_timing"
    assert not repo.list_proxies(source.id)
    assert not list((repo.store.root / "tmp").iterdir())
