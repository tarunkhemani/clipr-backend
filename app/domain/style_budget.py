"""Captured per-recording token limits for style selection and comparison."""
from dataclasses import dataclass

from app.media.errors import MediaError


PROFILE_VERSION = "style-tokens-v1"
SHORT_RECORDING_US = 3_600_000_000
REQUEST_ENVELOPE_TOKENS = 1024
CODEX_ENVELOPE_TOKENS = 10_240
RANK_INPUT_RESERVE = 24_000
RANK_OUTPUT_RESERVE = 3_500


@dataclass(frozen=True)
class StyleTokens:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other):
        return StyleTokens(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens)

    def reconcile(self, input_tokens, output_tokens):
        """Replace each estimate only when the provider reported that count."""
        return StyleTokens(
            self.input_tokens if input_tokens is None else input_tokens,
            self.output_tokens if output_tokens is None else output_tokens,
        )


@dataclass(frozen=True)
class StyleTokenProfile:
    name: str
    short_input_tokens: int
    short_output_tokens: int
    long_input_tokens: int
    long_output_tokens: int
    version: str = PROFILE_VERSION

    def limits_for(self, duration_us):
        if self.version != PROFILE_VERSION:
            raise MediaError("style_token_profile_unavailable", "The worker cannot apply the saved style token profile.",
                             stage="selection")
        if duration_us <= SHORT_RECORDING_US:
            return StyleTokens(self.short_input_tokens, self.short_output_tokens)
        return StyleTokens(self.long_input_tokens, self.long_output_tokens)


S10_PROFILE = StyleTokenProfile("s10", 120_000, 18_000, 200_000, 28_000)
LOCAL_PROFILE = StyleTokenProfile("local", 240_000, 36_000, 400_000, 56_000)


def token_envelope(provider, agentrouter_transport="chat"):
    uses_cli = provider == "codex" or (provider == "agentrouter" and agentrouter_transport == "codex")
    return CODEX_ENVELOPE_TOKENS if uses_cli else REQUEST_ENVELOPE_TOKENS


@dataclass
class StyleBudget:
    limits: StyleTokens
    provider: str
    rank_reserve: StyleTokens = StyleTokens(RANK_INPUT_RESERVE, RANK_OUTPUT_RESERVE)
    agentrouter_transport: str = "chat"

    def estimate(self, size, max_tokens):
        # For unknown tokenizers, count a token per UTF-8 byte and include wrapper overhead.
        return StyleTokens(size + token_envelope(self.provider, self.agentrouter_transport), max_tokens)

    def reserve_ranking(self, prompt_bytes, request_bytes):
        # A split comparison cannot put more than one complete request in the final call.
        size = min(prompt_bytes, request_bytes)
        estimated = self.estimate(size, RANK_OUTPUT_RESERVE)
        if estimated.input_tokens > self.rank_reserve.input_tokens:
            self.rank_reserve = estimated

    def admit(self, charged, estimate, *, keep_ranking):
        planned = charged + estimate
        if keep_ranking:
            planned += self.rank_reserve
        if planned.input_tokens > self.limits.input_tokens or planned.output_tokens > self.limits.output_tokens:
            raise MediaError("style_token_budget", "The style selection token allowance is too small for this request.",
                             stage="selection")
