"""Explicit, bounded, dated live checks. Never called by startup or ordinary tests."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from app.core.settings import get_settings, initialize_storage
from app.domain.base import new_id
from app.domain.narration import NarrationRequest, VOICES
from app.domain.timeline import ScriptWord
from app.media.errors import MediaError
from app.media.process import run_process
from app.storage.database import Database
from app.storage.narration_service import NarrationService
from app.storage.repository import Repository
from app.storage.speech_service import SpeechService
from app.storage.asset_service import AssetService
from app.media.probe import probe_media

COMMON_CHECKS = ("voices", "narration", "groq_model", "transcription")


def error_summary(error):
    """Classify without serializing SDK exception text, URLs, headers or keys."""
    current, network, status = error, False, None
    for _ in range(12):
        if current is None:
            break
        network |= type(current).__name__ in {"ClientConnectorError", "ClientConnectorDNSError", "ClientProxyConnectionError",
            "ConnectError", "ConnectTimeout", "APIConnectionError", "ConnectionError", "ProxyError"}
        for field in ("status_code", "status", "code"):
            candidate = getattr(current, field, None)
            if status is None and type(candidate) is int:
                status = candidate
        if status is None:
            status = getattr(getattr(current, "response", None), "status_code", None)
        current = current.__cause__ or current.__context__
    return {"status": "failed", "error": "network_unavailable" if network else
            "authentication_failed" if status in (401, 403) else "provider_check_failed",
            "network_error": network, "http_status": status if type(status) is int else None}


def probe(name):
    settings = get_settings()
    if name == "voices":
        import edge_tts
        voices = asyncio.run(asyncio.wait_for(edge_tts.list_voices(), timeout=20))
        available = {voice["ShortName"] for voice in voices}
        supported = {key: voice[0] in available for key, voice in VOICES.items()}
        return {"status": "passed" if all(supported.values()) else "failed", "advertised_voices": supported}
    if name == "groq_model":
        if not settings.groq_api_key:
            return {"status": "unconfigured"}
        from app.core.providers import get_groq_client
        models = get_groq_client().with_options(timeout=15, max_retries=0).models.list()
        found = settings.transcription_model in {model.id for model in models.data}
        return {"status": "passed" if found else "failed", "model": settings.transcription_model, "listed": found}
    if name == "codex":
        from dataclasses import replace
        from app.providers.text_generation import generate_text
        response = generate_text('Return JSON with one boolean field ok set to true.', temperature=0, max_tokens=128,
                                 json_output=True, settings=replace(settings, text_provider="codex"))
        valid = json.loads(response.text or "null") == {"ok": True}
        return {"status": "passed" if valid else "failed", "model": settings.codex_model, "structured_json": valid}
    if name == "openrouter":
        if not settings.openrouter_api_key:
            return {"status": "unconfigured"}
        from app.providers.text_generation import openrouter_completion
        response = openrouter_completion(settings, 'Return JSON with one boolean field ok set to true.',
            temperature=0, max_tokens=512, json_output=True, timeout=30)
        valid = json.loads(response.text or "null") == {"ok": True}
        return {"status": "passed" if valid else "failed", "model": settings.openrouter_model, "structured_json": valid}
    if name == "agentrouter":
        from requests import RequestException

        from app.core.observability import sanitize
        from app.domain.strict_json import strict_json
        from app.providers.retry import ProviderError, provider_error
        from app.providers.text_generation import agentrouter_completion
        from app.providers.usage import Receipt

        missing = [field for field, value in (("AGENTROUTER_API_KEY", settings.agentrouter_api_key),
                   ("CLIPR_AGENTROUTER_MODEL", settings.agentrouter_model)) if not value]
        if missing:
            return {"status": "unconfigured", "missing": missing}
        receipt = Receipt("agentrouter", settings.agentrouter_model)
        result = sanitize({"model": settings.agentrouter_model})
        result["transport"] = settings.agentrouter_transport
        try:
            response = agentrouter_completion(settings, 'Return JSON with one boolean field ok set to true.',
                temperature=0, max_tokens=512, json_output=True, timeout=30, receipt=receipt)
        except (ProviderError, RequestException) as error:
            failure = provider_error(error, stage="model")
            return {**result, "status": "failed", "error": failure.code, "http_status": failure.status_code,
                    "network_error": failure.code == "provider_connection"}
        try:
            answer = strict_json(response.text)
            valid = isinstance(answer, dict) and answer.keys() == {"ok"} and answer["ok"] is True
        except (ValueError, TypeError):
            valid = False
        usage = receipt.usage
        limit_field = "requested_output_tokens" if settings.agentrouter_transport == "codex" else "output_token_cap"
        return {**result, "status": "passed" if valid else "failed", "structured_json": valid, limit_field: 512,
                "usage": {"input_tokens": usage.input_units, "output_tokens": usage.output_units} if usage else None}
    if name == "gemini":
        if not settings.gemini_api_key:
            return {"status": "unconfigured"}
        from google import genai
        from google.genai import types
        with genai.Client(api_key=settings.gemini_api_key, http_options=types.HttpOptions(timeout=15000,
                         retry_options=types.HttpRetryOptions(attempts=1))) as client:
            model = client.models.get(model=settings.gemini_model)
            response = client.models.generate_content(model=settings.gemini_model, contents='Return JSON with one boolean field ok set to true.',
                config=types.GenerateContentConfig(max_output_tokens=128, temperature=0, response_mime_type="application/json",
                    response_schema={"type": "OBJECT", "properties": {"ok": {"type": "BOOLEAN"}}, "required": ["ok"]}))
            valid = json.loads(response.text or "null") == {"ok": True}
            return {"status": "passed" if valid else "failed", "model": model.name,
                    "structured_json": valid, "output_token_cap": 128,
                    "usage": response.usage_metadata.model_dump(exclude_none=True) if response.usage_metadata else None}
    initialize_storage(settings)
    database = Database(settings.data_dir)
    database.upgrade()
    try:
        repo = Repository(database)
        reference = settings.data_dir / "live-narration-reference.json"
        if name == "narration":
            from app.providers.edge_narration import EdgeNarrationProvider
            diagnostic = {}
            class DiagnosticProvider(EdgeNarrationProvider):
                def synthesize(self, request, path):
                    try:
                        return super().synthesize(request, path)
                    except Exception as error:
                        diagnostic.update(error_summary(error))
                        chain, current = [], error
                        for _ in range(8):
                            if current is None:
                                break
                            http_status = getattr(current, "status", None)
                            chain.append({"type": type(current).__name__, "http_status": http_status if type(http_status) is int else None})
                            current = current.__cause__ or current.__context__
                        diagnostic["exception_chain"] = chain
                        raise
            text = "Go, go! Dr. Singh paid forty two dollars."
            request = NarrationRequest(text=text, script=[ScriptWord(id=new_id(), text=w) for w in text.split()])
            result = NarrationService(repo, DiagnosticProvider()).create(request)
            reference.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            return {"status": "passed" if result.outcome == "aligned" else "failed", "voice": VOICES[request.voice][0],
                    "outcome": result.outcome, "narration_id": result.id, "duration_us": result.duration_us,
                    "error": result.error.code if result.error else None, "word_onset_benchmark": "not_measured", "diagnostic": diagnostic}
        if not settings.groq_api_key:
            return {"status": "unconfigured"}
        audio_id = json.loads(reference.read_text(encoding="utf-8")).get("audio_asset_id") if reference.exists() else None
        fixture = os.environ.get("CLIPR_PROVIDER_CHECK_AUDIO")
        if not audio_id and fixture:
            if probe_media(fixture, required=("audio",)).duration_us > 30_000_000:
                raise MediaError("probe_audio_limit", "Live transcription fixtures are limited to 30 seconds.")
            audio_id = AssetService(repo).import_source_path(fixture).id
        if not audio_id:
            return {"status": "skipped", "reason": "No validated narration or explicitly supplied short audio fixture is available."}
        result = SpeechService(repo).create(audio_id)
        valid = result.outcome == "speech" and result.transcript.timing_granularity == "word"
        return {"status": "passed" if valid else "partial" if result.outcome == "speech" else "failed", "model": settings.transcription_model,
                "outcome": result.outcome, "analysis_id": result.id, "word_timing": valid,
                "word_count": len(result.transcript.words) if result.transcript else 0,
                "error": result.error.code if result.error else None, "word_onset_benchmark": "not_measured"}
    finally:
        database.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Permit short live provider checks")
    parser.add_argument("--probe", choices=(*COMMON_CHECKS, "gemini", "openrouter", "codex", "agentrouter"), help="Run just this provider check")
    parser.add_argument("--audio", help="Optional owned speech fixture, at most 30 seconds, for independent ASR checking")
    args = parser.parse_args()
    if not args.live:
        parser.error("Live provider calls require the explicit --live flag")
    if args.audio:
        os.environ["CLIPR_PROVIDER_CHECK_AUDIO"] = str(Path(args.audio).resolve())
    if args.probe:
        try:
            result = probe(args.probe)
        except Exception as error:
            result = error_summary(error)
        print(json.dumps(result))
        return
    root = Path(__file__).resolve().parents[2]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    os.environ["CLIPR_DATA_DIR"] = str(root / "backend/.data/provider-checks" / stamp)
    get_settings.cache_clear()
    report = {"created_utc": stamp, "live": True, "scope": "Advertised voices, narration, configured Groq model/timing and text provider JSON",
              "word_onset_benchmark": "not_measured", "youtube_and_visual_providers": "not_checked", "checks": {}}
    for check in (*COMMON_CHECKS, get_settings().text_provider):
        try:
            response = run_process([sys.executable, "-B", "-m", "tools.check_providers", "--live", "--probe", check], timeout=45)
            result = json.loads(response.stdout.strip().splitlines()[-1])
        except (MediaError, ValueError, IndexError) as error:
            result = {"status": "failed", "error": error.code if isinstance(error, MediaError) else "invalid_probe_result"}
        report["checks"][check] = result
        print(f"{check}: {result['status']}", flush=True)
    report["passed"] = all(c["status"] == "passed" for c in report["checks"].values())
    destination = root / "review/p03" / f"provider-checks-{stamp}.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Dated results: {destination}")
    if any(c.get("network_error") for c in report["checks"].values()):
        raise SystemExit(3)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
