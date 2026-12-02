import pytest
from langsmith import tracing_context


@pytest.fixture(autouse=True)
def disable_tracing(monkeypatch):
    for variable in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(variable, "false")
    with tracing_context(enabled=False):
        yield
