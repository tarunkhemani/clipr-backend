from dataclasses import asdict

import pytest

from app.core.settings import load_settings
from app.domain.style_budget import LOCAL_PROFILE, S10_PROFILE, StyleBudget, StyleTokenProfile, StyleTokens
from app.media.errors import MediaError


@pytest.mark.parametrize("profile", [S10_PROFILE, LOCAL_PROFILE])
def test_profile_is_captured_and_sixty_minutes_uses_the_short_limit(profile):
    captured = StyleTokenProfile(**asdict(profile))
    assert captured.limits_for(3_600_000_000) == StyleTokens(profile.short_input_tokens, profile.short_output_tokens)
    assert captured.limits_for(3_600_000_001) == StyleTokens(profile.long_input_tokens, profile.long_output_tokens)


def test_local_totals_can_be_edited_and_legacy_jobs_omit_the_profile():
    env = {"CLIPR_ENV_FILE": "", "CLIPR_STYLE_CLIP_SHORT_INPUT_TOKENS": "123456"}
    assert load_settings(env).style_token_profile is None
    assert load_settings({**env, "CLIPR_STYLE_CLIP_TOKEN_PROFILE": "s10"}).style_token_profile == S10_PROFILE
    local = load_settings({**env, "CLIPR_STYLE_CLIP_TOKEN_PROFILE": "local"}).style_token_profile
    assert local.short_input_tokens == 123456 and local.long_input_tokens == LOCAL_PROFILE.long_input_tokens


@pytest.mark.parametrize("shortfall", [StyleTokens(1, 0), StyleTokens(0, 1)])
def test_exact_fit_and_one_token_short_for_optional_work_and_final_rank(shortfall):
    charged = StyleTokens(5_000, 1_000)
    request = StyleTokens(2_000, 500)
    exact = StyleBudget(StyleTokens(31_000, 5_000), "agentrouter")
    exact.admit(charged, request, keep_ranking=True)
    exact.admit(charged + request, exact.rank_reserve, keep_ranking=False)
    tight = StyleBudget(StyleTokens(exact.limits.input_tokens - shortfall.input_tokens,
                                  exact.limits.output_tokens - shortfall.output_tokens), "agentrouter")
    with pytest.raises(MediaError) as failure:
        tight.admit(charged, request, keep_ranking=True)
    assert failure.value.code == "style_token_budget"
    with pytest.raises(MediaError):
        tight.admit(charged + request, exact.rank_reserve, keep_ranking=False)


def test_larger_serialized_comparison_expands_the_reserve_and_estimates_survive_partial_usage():
    budget = StyleBudget(LOCAL_PROFILE.limits_for(0), "agentrouter")
    budget.reserve_ranking(29_000, 80 * 1024)
    assert budget.rank_reserve == StyleTokens(30_024, 3_500)
    estimate = budget.estimate(2_000, 3_500)
    assert estimate.reconcile(0, None) == StyleTokens(0, 3_500)
    assert estimate.reconcile(None, 12) == StyleTokens(3_024, 12)


def test_agentrouter_responses_includes_cli_overhead_in_requests_and_final_rank():
    budget = StyleBudget(LOCAL_PROFILE.limits_for(0), "agentrouter", agentrouter_transport="codex")
    assert budget.estimate(2_000, 512) == StyleTokens(12_240, 512)
    budget.reserve_ranking(20_000, 80 * 1024)
    assert budget.rank_reserve == StyleTokens(30_240, 3_500)
