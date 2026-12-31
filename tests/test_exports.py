"""Decoded media checks for the shared export grid, source mapping and publication."""
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest

from app.core.settings import get_settings, initialize_storage
from app.domain.base import Rational, new_id
from app.domain.export import ExportSpec
from app.domain.timeline import AudioItem, Interval, Sequence, SequenceItem
from app.media.arcade_split import (GTA_ID, LEGACY_ID, REEL_FRAMES, STOCK_ID, SUBWAY_ID,
                                   accelerated_gameplay, resolve_loop)
from app.media.assets import AssetStore
from app.media.errors import MediaError
from app.media.export import render_sequence, render_source
from app.media.probe import binary, probe_media
from app.media.process import run_process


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


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    from tools.generate_proxy_fixtures import generate
    folder = generate(tmp_path_factory.mktemp("export-sources"))
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                 "sine=frequency=660:sample_rate=44100:duration=1.17346", "-c:a", "pcm_s16le",
                 str(folder / "narration.wav")])
    run_process([binary("ffmpeg"), "-v", "error", "-copyts", "-itsoffset", "5", "-i", str(folder / "delayed_audio.mp4"),
                 "-c", "copy", str(folder / "offset_av.mkv")])
    return folder


def destination(environment, name="export.mp4"):
    return str(environment.data_dir / "clips" / name)


def rgb(path, size=None):
    metadata = probe_media(path)
    with AssetStore().attempt() as attempt:
        raw = attempt.path(".rgb")
        run_process([binary("ffmpeg"), "-v", "error", "-noautorotate", "-threads", "1", "-i", str(path),
                     "-map", "0:v:0", *(["-vf", f"scale={size[0]}:{size[1]}"] if size else []),
                     "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo",
                     "-threads", "1", raw])
        width, height = size or (metadata.video.width, metadata.video.height)
        return np.fromfile(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def pcm(path, rate=48000):
    with AssetStore().attempt() as attempt:
        raw = attempt.path(".pcm")
        run_process([binary("ffmpeg"), "-v", "error", "-i", str(path), "-map", "0:a:0",
                     "-ac", "1", "-ar", str(rate), "-f", "f32le", raw])
        return np.fromfile(raw, dtype=np.float32)


def rms(samples):
    return np.sqrt(np.mean(samples ** 2))


def item(asset_id, start, end, source_start=0):
    return SequenceItem(id=new_id(), asset_id=asset_id,
                        source=Interval(start_us=source_start, end_us=source_start + end - start),
                        timeline=Interval(start_us=start, end_us=end))


@pytest.mark.parametrize(("identity", "rate", "output_frames", "duration_us", "start"), [
    (STOCK_ID, "5/4", 48, 1_600_000, 454), (STOCK_ID, "3/2", 48, 1_600_000, 454),
    (STOCK_ID, "2/1", 48, 1_600_000, 454), (STOCK_ID, "2/1", 600, 30_000_000, 430),
    (GTA_ID, "2/1", 48, 1_600_000, 133), (SUBWAY_ID, "3/2", 48, 1_600_000, 309),
])
def test_gameplay_clock_keeps_start_and_wraps_at_exact_frame(environment, identity, rate, output_frames, duration_us, start):
    spec = ExportSpec(width=128, height=192, duration_us=duration_us)
    source_offset = start * 30
    tail_count = REEL_FRAMES[identity] - source_offset
    offsets = [int(i * Fraction(rate)) for i in range(output_frames)]
    head_count = offsets[-1] - tail_count + 1
    assert head_count > 0

    def frames(args, graph, count):
        scan = run_process([binary("ffmpeg"), "-v", "error", "-copyts", *args,
                            "-filter_complex", graph, "-map", "[out]", "-an", "-frames:v", str(count),
                            "-fps_mode", "passthrough", "-f", "framemd5", "-"])
        return [line.rsplit(",", 1)[1].strip() for line in scan.stdout.splitlines() if line.startswith("0,")]

    resize = "scale=64:48,format=gray[out]"
    path = str(resolve_loop(identity))
    tail = frames(["-ss", str(start), "-i", path], "[0:v:0]" + resize, tail_count)
    head = frames(["-i", path], "[0:v:0]" + resize, head_count)
    args, _, filters, label, clock = accelerated_gameplay(path, 0, start, spec, rate, frame_count=output_frames,
                                                                    reel_frames=REEL_FRAMES[identity])
    actual = frames(args, ";".join([*filters, f"{label}{clock},{resize}"]), output_frames)
    assert len(tail) == tail_count and len(head) == head_count
    assert actual == [(tail + head)[index] for index in offsets]


def test_gameplay_speed_keeps_the_main_panel_and_audio_before_encoding(environment, media, monkeypatch):
    from app.media import export

    asset_id = new_id()
    interval = Interval(start_us=0, end_us=800_000)
    sequence = Sequence(id=new_id(), width=128, height=192, duration_us=interval.end_us, arcade_loop=LEGACY_ID,
        items=[item(asset_id, 0, interval.end_us)], audio=[AudioItem(id=new_id(), asset_id=asset_id, source=interval,
            timeline=interval, role="original")])
    clocks = []
    render = export.render_media

    def inspect(options, *args, **kwargs):
        graph_index = options.index("-filter_complex_script")
        filters = Path(options[graph_index + 1]).read_text().splitlines()
        # The original clocks end before the reel and composite are introduced.
        end = next(index for index, line in enumerate(filters) if line.rstrip(";").endswith("[audio]"))
        command = options[:graph_index] + ["-filter_complex", "\n".join(filters[:end + 1]).rstrip(";"),
            "-map", "[picture]", "-map", "[audio]", "-c:v", "rawvideo", "-threads:v", "1", "-c:a", "pcm_s16le",
            "-f", "streamhash", "-"]
        clocks.append(run_process([binary("ffmpeg"), "-v", "error", *command]).stdout)
        return render(options, *args, **kwargs)

    monkeypatch.setattr(export, "render_media", inspect)
    original = destination(environment, "gameplay-normal.mp4")
    faster = destination(environment, "gameplay-faster.mp4")
    paths = {asset_id: str(media / "delayed_audio.mp4")}
    render_sequence(sequence, paths, original)
    render_sequence(sequence, paths, faster, gameplay_rate="2/1")
    assert len(clocks) == 2 and clocks[0] == clocks[1] and "0,v," in clocks[0] and "1,a," in clocks[0]
    assert np.array_equal(pcm(original), pcm(faster))


def test_exact_absolute_frame_and_sample_boundaries_and_reverse_mapping():
    spec = ExportSpec(width=128, height=128, duration_us=600_003,
                      frame_rate=Rational(numerator=30000, denominator=1001))
    assert spec.frame_count == 18
    assert spec.sample_count == 28801
    cuts = (0, 17777, 278111, spec.duration_us)
    assert sum(spec.frame_boundary(b) - spec.frame_boundary(a) for a, b in zip(cuts, cuts[1:])) == spec.frame_count
    edit = item(new_id(), 100_003, 200_007, source_start=555_555)
    for point in (100_003, 123_456, 200_007):
        assert edit.source_to_sequence_us(edit.sequence_to_source_us(point)) == point
    for point in (True, 100_003.0, 100_002, 200_008):
        with pytest.raises(ValueError):
            edit.sequence_to_source_us(point)


@pytest.mark.parametrize("invalid", [
    {"width": 127}, {"height": 1}, {"width": 4096, "height": 4096}, {"duration_us": 0},
    {"sample_rate": 16000}, {"channels": 3}, {"crf": True},
    {"channels": True}, {"sample_rate": 48000.0},
    {"frame_rate": {"numerator": 61, "denominator": 1}}, {"duration_us": 0.1},
])
def test_unsupported_export_settings_fail(invalid):
    with pytest.raises(ValidationError):
        ExportSpec(**{"duration_us": 1_000_000, **invalid})


@pytest.mark.parametrize("source", ["source.mp4", "narrow.mp4", "sar.mp4", "rotated90.mp4", "rotated180.mp4",
                                     "rotated270.mp4", "rotated_sar.mp4", "offset.mp4", "delayed_audio.mp4",
                                     "audio_tail.mp4", "video_delay.mp4", "vfr.mp4", "ntsc.mp4", "offset_av.mkv"])
def test_exports_normalize_geometry_streams_and_exact_duration(environment, media, source):
    before = (media / source).read_bytes()
    duration = probe_media(media / source).duration_us
    rate = Rational(numerator=30000, denominator=1001) if source == "ntsc.mp4" else Rational(numerator=30, denominator=1)
    spec = ExportSpec(width=128, height=128, duration_us=duration, frame_rate=rate, preset="ultrafast")
    output = destination(environment)
    render_source(str(media / source), output, spec)
    result = probe_media(output)
    assert (result.video.width, result.video.height, result.video.pixel_format) == (128, 128, "yuv420p")
    assert result.video.start_us == 0 and result.video.rotation in (None, 0) and result.video.sample_aspect_ratio == 1
    assert result.video.frame_rate == rate.fraction()
    assert len(rgb(output)) == spec.frame_count
    assert abs(result.video.duration_us - Fraction(spec.frame_count * 1_000_000, 1) / rate.fraction()) <= 2
    if result.audio:
        assert (result.audio.start_us, result.audio.sample_rate, result.audio.channels) == (0, 48000, 2)
        samples = pcm(output)
        assert spec.sample_count <= len(samples) < spec.sample_count + 1024
    assert (media / source).read_bytes() == before
    assert not list((environment.data_dir / "tmp").iterdir())


@pytest.mark.parametrize("rotation,colors", [
    (90, [(0, 255, 0), (255, 255, 0), (255, 0, 0), (0, 0, 255)]),
    (180, [(255, 255, 0), (0, 0, 255), (0, 255, 0), (255, 0, 0)]),
    (270, [(0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 0)]),
])
def test_encoded_rotation_matches_visible_corners(environment, media, rotation, colors):
    output = destination(environment)
    render_source(str(media / f"rotated{rotation}.mp4"), output,
                  ExportSpec(width=128, height=128, duration_us=500_000, preset="ultrafast"))
    frame = rgb(output)[0]
    for (x, y), color in zip(((.25, .25), (.75, .25), (.25, .75), (.75, .75)), colors):
        assert np.max(np.abs(frame[int(y * 128), int(x * 128)].astype(int) - color)) < 25


@pytest.mark.parametrize("clip_rate", ["1/1", "5/4", "3/2", "2/1"])
def test_fractional_cuts_share_one_global_grid_and_select_original_frames(environment, media, clip_rate):
    aid = new_id()
    cuts = (0, 17777, 278111, 600003)
    source_starts = (0, 133467, 33367)
    sequence = Sequence(id=new_id(), width=96, height=64, frame_rate=Rational(numerator=30000, denominator=1001),
                        duration_us=cuts[-1], items=[item(aid, a, b, offset) for a, b, offset in zip(cuts, cuts[1:], source_starts)])
    # The six-colour NTSC fixture is too short for all intervals; loop it explicitly.
    output = destination(environment)
    render_sequence(sequence, {aid: str(media / "ntsc.mp4")}, output, loop_asset_ids={aid},
                    spec=ExportSpec.from_sequence(sequence, preset="ultrafast"), clip_rate=clip_rate)
    frames = rgb(output)
    spec = ExportSpec.from_sequence(sequence)
    fps = spec.frame_rate.fraction()
    speed = Fraction(clip_rate)
    assert len(frames) == -(-Fraction(sequence.duration_us, 1_000_000) * fps // speed)
    original = rgb(media / "ntsc.mp4")[:, 32, 48].astype(int)
    observed = np.square(frames[:, 32, 48].astype(int)[:, None] - original[None, :]).sum(axis=2).argmin(axis=1)
    # Exact source frame for each output grid point, including the subframe cut.
    for edit in sequence.items:
        first, end = (-(-Fraction(us, 1_000_000) * fps // speed) for us in (edit.timeline.start_us, edit.timeline.end_us))
        for index in range(first, end):
            time = index * speed / fps
            source_time = time + Fraction(edit.source.start_us - edit.timeline.start_us, 1_000_000)
            expected = int(source_time * sequence.frame_rate.fraction()) % len(original)
            assert observed[index] == expected


def test_thirty_seconds_becomes_twenty_with_the_original_pitch(environment):
    source = destination(environment, "timed-source.mp4")
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30:duration=32",
                 "-f", "lavfi", "-i", r"aevalsrc=0.25*sin(2*PI*if(lt(t\,8)\,440\,if(lt(t\,17)\,660\,880))*t):s=48000:d=32",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "0", "-c:a", "aac", source])
    asset_id = new_id()
    interval = Interval(start_us=0, end_us=30_000_000)
    shot = item(asset_id, 0, interval.end_us, source_start=1_000_000)
    sequence = Sequence(id=new_id(), width=96, height=64, duration_us=interval.end_us, items=[shot],
        audio=[AudioItem(id=new_id(), asset_id=asset_id, source=shot.source, timeline=interval, role="original")])
    output = destination(environment, "twenty-seconds.mp4")
    render_sequence(sequence, {asset_id: source}, output, clip_rate="3/2",
                    spec=ExportSpec.from_sequence(sequence, crf=0, preset="ultrafast"))
    media = probe_media(output)
    assert media.video.duration_us == media.audio.duration_us == 20_000_000
    source_frames, output_frames = rgb(source), rgb(output)
    assert len(output_frames) == 600
    assert np.array_equal(output_frames, source_frames[30 + np.arange(600) * 3 // 2])
    samples = pcm(output)
    assert 960_000 <= len(samples) <= 961_023
    for second, frequency in ((1, 440), (6, 660), (12, 880), (19, 880)):
        window = samples[second * 48000:(second + 1) * 48000]
        spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window))))
        assert abs(int(spectrum.argmax()) - frequency) <= 1
    # The two pitch changes follow the retimed source within the tempo window.
    for center, before, after in ((7 / 1.5, 440, 660), (16 / 1.5, 660, 880)):
        for sign, frequency in ((-1, before), (1, after)):
            first = round((center + sign * 0.12) * 48000)
            window = samples[first:first + 2400]
            assert abs(int(np.abs(np.fft.rfft(window)).argmax()) * 20 - frequency) <= 20


@pytest.mark.parametrize("start,duration", [(0, 1_000_000), (250000, 500000)])
def test_audio_offset_and_requested_silence_survive_source_trim(environment, media, start, duration):
    output = destination(environment)
    render_source(str(media / "delayed_audio.mp4"), output,
                  ExportSpec(width=96, height=64, duration_us=duration, preset="ultrafast"), source_start_us=start)
    samples = pcm(output)
    assert rms(samples[:int((.20 if not start else .015) * 48000)]) < .001
    assert rms(samples[int((.35 - start / 1e6) * 48000):int((.50 - start / 1e6) * 48000)]) > .03
    if not start:
        assert rms(samples[43200:48000]) < .001


def test_video_holds_across_leading_and_trailing_audio(environment, media):
    for source in ("video_delay.mp4", "audio_tail.mp4"):
        output = destination(environment, source)
        duration = probe_media(media / source).duration_us
        render_source(str(media / source), output, ExportSpec(width=96, height=64, duration_us=duration, preset="ultrafast"))
        frames = rgb(output)
        assert np.max(np.abs(frames[0].astype(int) - frames[-1].astype(int))) < 10
        if source == "audio_tail.mp4":
            assert rms(pcm(output)[-4800: -1024]) > .03


@pytest.mark.parametrize("start_us", [5_167_003, 8_007_000])
def test_late_seek_matches_sequential_decode_on_offset_source_and_audio_tail(environment, monkeypatch, start_us):
    from app.media import export

    source = environment.directory("uploads") / "late.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=7",
                 "-f", "lavfi", "-i", "sine=frequency=600:duration=9", "-c:v", "libx264", "-g", "24",
                 "-c:a", "aac", "-output_ts_offset", "5", str(source)])
    spec = ExportSpec(width=96, height=64, duration_us=450_003, preset="ultrafast")
    fast = render_source(source, destination(environment), spec, source_start_us=start_us)
    render = export.render_media

    def sequential(arguments, *args, **kwargs):
        arguments = list(arguments)
        seek = arguments.index("-ss")
        assert arguments[seek + 2] == "-noaccurate_seek"
        del arguments[seek:seek + 3]
        return render(arguments, *args, **kwargs)

    monkeypatch.setattr(export, "render_media", sequential)
    reference = render_source(source, destination(environment, "sequential.mp4"), spec, source_start_us=start_us)
    np.testing.assert_array_equal(rgb(fast), rgb(reference))
    np.testing.assert_array_equal(pcm(fast), pcm(reference))


def late_sound(folder, name, codec, *options):
    """Twelve seconds in which the pitch of the sound rises every second, so any wrong moment is heard."""
    path = folder / name
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=12",
                 "-f", "lavfi", "-i", "aevalsrc='.3*sin(2*PI*(300*t+50*t*t))':s=48000:d=12", "-c:v", "libx264", "-g", "48",
                 "-c:a", codec, *options, str(path)])
    return path


def sound_delay(samples, reference):
    """How many samples the first sound comes after the second, from the best match."""
    size = 2 * len(reference)
    match = np.fft.irfft(np.fft.rfft(samples, size) * np.conj(np.fft.rfft(reference, size)), size)
    at = int(np.argmax(match))
    return at - size if at > size // 2 else at


@pytest.mark.parametrize("name,codec,options", [
    ("aac.mp4", "aac", ()),
    ("aac.mkv", "aac", ()),
    ("opus.webm.mkv", "libopus", ()),
    ("late-start.mkv", "aac", ("-output_ts_offset", "5")),
    ("late-start.mp4", "aac", ("-output_ts_offset", "5")),
    ("uneven.mp4", "aac", ("-vf", "select='not(eq(mod(n,7),3))'", "-fps_mode", "vfr")),
    ("44100.mkv", "aac", ("-ar", "44100")),
])
def test_the_sound_jumps_to_a_late_clip_and_stays_in_sync(environment, monkeypatch, name, codec, options):
    from app.media import export

    source = late_sound(environment.directory("uploads"), name, codec, *options)
    render, commands, jump = export.render_media, [], True

    def spy(arguments, *args, **kwargs):
        arguments = list(arguments)
        inputs = [index for index, value in enumerate(arguments) if value == "-i"]
        assert len(inputs) == 2 and arguments[inputs[1] - 1] == "-noaccurate_seek", "the sound is read from the start"
        assert arguments[inputs[1] - 2] == "6.000000"
        if not jump:
            del arguments[inputs[1] - 3:inputs[1]]
        commands.append(arguments)
        return render(arguments, *args, **kwargs)

    monkeypatch.setattr(export, "render_media", spy)
    spec = ExportSpec(width=96, height=64, duration_us=2_000_000, preset="ultrafast")
    quick = render_source(source, destination(environment, "quick.mp4"), spec, source_start_us=8_000_000)
    jump = False
    slow = render_source(source, destination(environment, "slow.mp4"), spec, source_start_us=8_000_000)
    assert commands[0].count("-ss") == 2 and commands[1].count("-ss") == 1
    np.testing.assert_array_equal(rgb(quick), rgb(slow))
    quick, slow = pcm(quick), pcm(slow)
    assert len(quick) == len(slow) and rms(slow) > .1
    # MKV keeps times in whole milliseconds, so two honest readings can differ by one (48 samples).
    # Nobody hears that, and one picture lasts 33.
    assert abs(sound_delay(quick, slow)) <= 48


def test_sound_that_ended_before_a_late_clip_stays_silent(environment):
    source = environment.directory("uploads") / "short-sound.mkv"
    run_process([binary("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=12",
                 "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "libx264", "-g", "48", "-c:a", "aac", str(source)])
    output = render_source(source, destination(environment), ExportSpec(width=96, height=64, duration_us=1_000_000, preset="ultrafast"),
                           source_start_us=8_000_000)
    samples = pcm(output)
    assert len(samples) >= 48000 and rms(samples) < .001


def test_sound_files_without_exact_times_are_read_from_the_start(environment, monkeypatch):
    from app.media import export

    folder, render, commands = environment.directory("uploads"), export.render_media, []
    video = late_sound(folder, "video.mp4", "aac")
    music = folder / "music.mp3"
    run_process([binary("ffmpeg"), "-v", "error", "-i", str(video), "-vn", "-c:a", "libmp3lame", "-q:a", "5", str(music)])
    monkeypatch.setattr(export, "render_media", lambda arguments, *args, **kwargs: (
        commands.append([str(a) for a in arguments]), render(arguments, *args, **kwargs))[1])
    render_source(video, destination(environment), ExportSpec(width=96, height=64, duration_us=1_000_000, preset="ultrafast"),
                  source_start_us=0, audio_path=music, audio_start_us=8_000_000)
    assert "-ss" not in commands[0]


@pytest.mark.parametrize("sample_rate", [44100, 48000])
def test_looped_background_uses_narration_duration_and_independent_audio_grid(environment, media, sample_rate):
    duration = probe_media(media / "narration.wav").duration_us
    spec = ExportSpec(width=96, height=64, duration_us=duration, sample_rate=sample_rate, channels=1, preset="ultrafast")
    output = destination(environment)
    render_source(str(media / "source.mp4"), output, spec, audio_path=str(media / "narration.wav"), loop=True)
    result = probe_media(output)
    assert result.audio.duration_us >= duration - 1000 and result.audio.sample_rate == sample_rate
    decoded = pcm(output, sample_rate)
    assert spec.sample_count <= len(decoded) < spec.sample_count + 1024
    assert rms(decoded[spec.sample_count - 2200:spec.sample_count - 500]) > .03
    assert len(rgb(output)) == spec.frame_count


def test_explicit_black_and_audio_mix_cover_sequence_without_automatic_fallback(environment, media):
    aid = new_id()
    sequence = Sequence(id=new_id(), width=96, height=64, duration_us=1_000_000,
        items=[SequenceItem(id=new_id(), intentional_black=True, timeline=Interval(start_us=0, end_us=1_000_000))],
        audio=[AudioItem(id=new_id(), asset_id=aid, source=Interval(start_us=0, end_us=500_000),
                         timeline=Interval(start_us=200_000, end_us=700_000), role="music", gain=.5)])
    output = destination(environment)
    render_sequence(sequence, {aid: str(media / "tone.wav")}, output)
    assert rgb(output).max() < 8
    samples = pcm(output)
    assert rms(samples[:8000]) < .001 and .015 < rms(samples[15000:30000]) < .06 and rms(samples[40000:48000]) < .001


def test_invalid_source_or_format_never_publishes_partial_output(environment, media):
    output = destination(environment)
    with pytest.raises(MediaError) as error:
        render_source(str(media / "source.mp4"), output, ExportSpec(width=96, height=64, duration_us=2_000_000))
    assert error.value.code == "export_source_bounds" and not Path(output).exists()
    with pytest.raises(MediaError) as error:
        render_source(str(media / "source.mp4"), output.replace(".mp4", ".mov"), ExportSpec(duration_us=100_000))
    assert error.value.code == "unsupported_export"
    assert not list((environment.data_dir / "tmp").iterdir())


def test_failed_export_postvalidation_preserves_source_and_cleans_attempt(environment, media, monkeypatch):
    import app.media.export as exporter
    before = (media / "source.mp4").read_bytes()
    def reject(*args):
        raise MediaError("fixture_export_rejected", "Measured export does not match its timeline.")
    monkeypatch.setattr(exporter, "validate_export", reject)
    output = destination(environment)
    with pytest.raises(MediaError, match="timeline"):
        render_source(str(media / "source.mp4"), output, ExportSpec(width=96, height=64, duration_us=200_000))
    assert not Path(output).exists() and (media / "source.mp4").read_bytes() == before
    assert not list((environment.data_dir / "tmp").iterdir())


def test_nonzero_matroska_origin_keeps_trimmed_audio_in_sync(environment, media):
    source = media / "offset_av.mkv"
    assert probe_media(source).start_us == 5_000_000
    output = destination(environment)
    render_source(str(source), output, ExportSpec(width=96, height=64, duration_us=500_000), source_start_us=250000)
    samples = pcm(output)
    assert rms(samples[:700]) < .001 and rms(samples[5000:10000]) > .03


def test_legacy_scene_plan_discards_visual_buffers_and_keeps_absolute_cut_times(environment, media, monkeypatch):
    from copy import deepcopy
    import scene_video_builder as scenes
    from app.media.render import render_media
    plan = [{"scene_id": "../model-value", "duration": 5, "visual_description": "fixture"} for _ in range(3)]
    before = deepcopy(plan)
    def prepare(scene, image_path, output):
        color = ("red", "lime", "blue")[scene["scene_id"] - 1]
        # Deliberately buffered asset: the final timeline must ignore its extra half-second.
        render_media(["-f", "lavfi", "-i", f"color=c={color}:s=96x64:r=30:d={scene['duration'] + .5}",
                      "-c:v", "libx264", "-pix_fmt", "yuv420p"], output)
        return {"path": output, "kind": "video"}
    monkeypatch.setattr(scenes, "prepare_scene_asset", prepare)
    output = destination(environment)
    scenes.build_script_video(plan, str(media / "narration.wav"), str(environment.data_dir / "tmp"), output)
    spec = ExportSpec(duration_us=probe_media(media / "narration.wav").duration_us)
    frames = rgb(output, size=(96, 64))
    assert len(frames) == spec.frame_count and plan == before
    colors = np.array([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    observed = np.square(frames[:, 32, 48].astype(int)[:, None] - colors[None, :]).sum(axis=2).argmin(axis=1)
    cuts = (0, spec.duration_us // 3, 2 * spec.duration_us // 3, spec.duration_us)
    for index, (left, right) in enumerate(zip(cuts, cuts[1:])):
        assert np.all(observed[spec.frame_boundary(left):spec.frame_boundary(right)] == index)
    assert rms(pcm(output)[spec.sample_count - 2200:spec.sample_count - 500]) > .03


@pytest.mark.parametrize("mode", ["center", "static", "dynamic"])
def test_vertical_clip_adapter_uses_original_audio_and_bounded_normalized_geometry(environment, media, monkeypatch, mode):
    import face_crop
    import clipper
    data = {"mode": mode, "median_cx": .25, "detection_rate": 1,
            "detections": [{"time": .1, "cx_fraction": .1}, {"time": .3, "cx_fraction": .9}]}
    monkeypatch.setattr(face_crop, "analyze_face_positions", lambda *args, **kwargs: data)
    output = destination(environment)
    clipper.extract_clip(str(media / "delayed_audio.mp4"), .25, .75, output)
    result = probe_media(output)
    assert (result.video.width, result.video.height, result.video.sample_aspect_ratio) == (1080, 1920, 1)
    samples = pcm(output)
    assert rms(samples[:700]) < .001 and rms(samples[5000:10000]) > .03
    assert not list((environment.data_dir / "tmp").iterdir())


def test_imported_pixel_format_is_persisted_and_old_metadata_still_loads(environment, media):
    from app.domain.records import StreamMetadata
    from app.storage.asset_service import inspect_asset
    metadata, _ = inspect_asset(media / "source.mp4")
    assert metadata.streams[0].pixel_format == "yuv420p"
    legacy = metadata.streams[0].model_dump(exclude={"pixel_format"})
    assert StreamMetadata.model_validate(legacy).pixel_format is None


def test_subframe_edits_and_output_alias_are_explicit_failures(environment, media):
    from shutil import copyfile
    aid = new_id()
    sequence = Sequence(id=new_id(), width=96, height=64, duration_us=500000,
                        items=[item(aid, 0, 1000), item(aid, 1000, 2000), item(aid, 2000, 500000)])
    output = destination(environment)
    with pytest.raises(MediaError) as error:
        render_sequence(sequence, {aid: str(media / "source.mp4")}, output)
    assert error.value.code == "edit_shorter_than_frame" and not Path(output).exists()
    copyfile(media / "source.mp4", output)
    before = Path(output).read_bytes()
    with pytest.raises(MediaError) as error:
        render_source(output, output, ExportSpec(width=96, height=64, duration_us=100000))
    assert error.value.code == "input_output_alias" and Path(output).read_bytes() == before
