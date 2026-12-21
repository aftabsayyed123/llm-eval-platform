import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "fake")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    monkeypatch.delenv("EVALKIT_URL", raising=False)


@pytest.fixture
def session(tmp_path):
    from evalkit.store import make_session
    with make_session(f"sqlite:///{tmp_path / 'e.sqlite'}")() as s:
        yield s
