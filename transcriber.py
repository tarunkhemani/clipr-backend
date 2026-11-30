"""Compatibility clip analysis backed by persisted, validated speech results."""
from app.core.providers import get_groq_client
from app.core.settings import get_settings
from app.media.errors import MediaError
from app.providers.groq_speech import GroqTranscriptionProvider
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.repository import Repository
from app.storage.speech_service import SpeechService


class TranscribedSegments(list):
    """Keep the selection API while carrying canonical captions to the renderer."""
    def __init__(self, segments, transcript):
        super().__init__(segments)
        from app.media.captions import entries_from_transcript
        self.caption_entries = entries_from_transcript(transcript)


def extract_audio(video_path: str, output_path: str) -> str:
    from app.media.probe import probe_media
    from app.media.render import render_media
    probe_media(video_path, required=("audio",))
    return render_media(["-i", video_path, "-vn", "-acodec", "libmp3lame", "-ar", "16000", "-ac", "1", "-q:a", "5"],
                        output_path, inputs=(video_path,), required=("audio",), timeout=120)


def transcribe_audio(video_path: str, repository=None) -> list:
    database = None
    if repository is None:
        database = Database(get_settings().data_dir)
        database.upgrade()
        repository = Repository(database)
    try:
        source = AssetService(repository).import_source_path(video_path)
        result = SpeechService(repository, GroqTranscriptionProvider(client_factory=get_groq_client)).create(source.id)
        if result.error:
            error = result.error
            failure = ProviderError.from_detail(error)
            raise failure
        if result.outcome in {"no_audio", "no_speech"}:
            message = "The source has no audio stream." if result.outcome == "no_audio" else "No speech was found in the audio."
            raise MediaError(result.outcome, message, stage="transcription")
        transcript = result.transcript
        if transcript.segments:
            segments = [{"start": interval.start_us / 1_000_000, "end": interval.end_us / 1_000_000, "text": text}
                        for interval, text in zip(transcript.segments, transcript.segment_texts)]
        else:
            segments = [{"start": word.source.start_us / 1_000_000, "end": word.source.end_us / 1_000_000, "text": word.text}
                        for word in transcript.words]
        return TranscribedSegments(segments, transcript)
    finally:
        if database:
            database.close()
