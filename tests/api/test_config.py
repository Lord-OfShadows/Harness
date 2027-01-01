import pytest

from harness.api.config import DEFAULT_REPO_HOSTS, load_api_config
from harness.errors import ConfigError

TOKEN = "t" * 16


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HARNESS_API_TOKENS",
        "HARNESS_API_REPO_HOSTS",
        "HARNESS_API_RUN_TESTS",
        "HARNESS_API_MAX_ACTIVE_RUNS",
        "HARNESS_API_RUNS_PER_HOUR",
        "HARNESS_API_RUN_TIMEOUT",
        "HARNESS_API_MAX_STEPS",
    ):
        monkeypatch.delenv(name, raising=False)


def test_defaults_with_only_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_API_TOKENS", f" {TOKEN} , ")
    config = load_api_config()
    assert config.tokens == {TOKEN}
    assert config.repo_hosts == DEFAULT_REPO_HOSTS
    assert config.allow_tests is False
    assert (config.max_active_runs, config.runs_per_hour) == (2, 10)


def test_reads_every_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_API_TOKENS", f"{TOKEN},{'u' * 20}")
    monkeypatch.setenv("HARNESS_API_REPO_HOSTS", "GitHub.com")
    monkeypatch.setenv("HARNESS_API_RUN_TESTS", "true")
    monkeypatch.setenv("HARNESS_API_MAX_ACTIVE_RUNS", "1")
    monkeypatch.setenv("HARNESS_API_RUNS_PER_HOUR", "3")
    monkeypatch.setenv("HARNESS_API_RUN_TIMEOUT", "60")
    monkeypatch.setenv("HARNESS_API_MAX_STEPS", "5")
    config = load_api_config()
    assert len(config.tokens) == 2
    assert config.repo_hosts == ("github.com",)
    assert config.allow_tests is True
    assert (config.max_active_runs, config.runs_per_hour) == (1, 3)
    assert (config.run_timeout, config.max_steps) == (60.0, 5)


def test_no_tokens_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="HARNESS_API_TOKENS"):
        load_api_config()


def test_short_token_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HARNESS_API_TOKENS", "short")
    with pytest.raises(ConfigError, match="16 characters"):
        load_api_config()


@pytest.mark.parametrize("value", ["two", "0"])
def test_bad_numbers_are_config_errors(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("HARNESS_API_TOKENS", TOKEN)
    monkeypatch.setenv("HARNESS_API_MAX_ACTIVE_RUNS", value)
    with pytest.raises(ConfigError):
        load_api_config()
