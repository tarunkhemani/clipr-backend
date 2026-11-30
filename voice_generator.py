"""Legacy voice entry point backed by persisted approved-script alignment."""
from pathlib import Path
import shutil
from uuid import NAMESPACE_URL, uuid5

from app.core.settings import get_settings
from app.domain.narration import NarrationRequest, VOICES
from app.domain.timeline import ScriptWord
from app.media.assets import AssetStore, staged_output
from app.media.errors import MediaError
from app.providers.retry import ProviderError
from app.storage.asset_service import AssetService
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository

DEFAULT_VOICE = "christopher"


def generate_voice(text: str, voice_key: str, output_path: str, repository=None) -> list:
    # Check output ownership before starting any provider operation.
    destination = AssetStore().output(output_path)
    if voice_key not in VOICES:
        raise MediaError("invalid_voice", "Choose an available narration voice.", stage="narration")
    namespace = uuid5(NAMESPACE_URL, str(destination))
    request = NarrationRequest(text=text, voice=voice_key,
        script=[ScriptWord(id=uuid5(namespace, f"word:{i}:{word}").hex, text=word) for i, word in enumerate(text.split())])
    database = None
    if repository is None:
        database = Database(get_settings().data_dir)
        database.upgrade()
        repository = Repository(database)
    try:
        result = NarrationService(repository).create(request)
        if result.error:
            error = result.error
            failure = ProviderError.from_detail(error)
            raise failure
        _, audio = AssetService(repository).resolve(result.audio_asset_id)
        with staged_output(destination, inputs=(audio,), required=("audio",)) as temporary:
            shutil.copyfile(audio, temporary)
        if result.outcome == "aligned":
            return [{"id": w.id, "word": w.text, "start_us": w.source.start_us,
                     "end_us": w.source.end_us, "timing_granularity": "word"} for w in result.alignment.words]
        return [{"id": uuid5(namespace, f"phrase:{i}").hex, "text": p.text,
                 "word_ids": p.script_word_ids, "start_us": p.source.start_us,
                 "end_us": p.source.end_us, "timing_granularity": "segment"}
                for i, p in enumerate(result.alignment.phrases)]
    finally:
        if database:
            database.close()


def get_voices_list() -> list:
    return [{"key": key, "label": label, "gender": gender} for key, (_, label, gender) in VOICES.items()]
