import pytest


def test_admission_select_forwards_failed_models(monkeypatch):
    """next_task admission must read task.context['failed_models'] and pass them
    as failures= to fatih_hoca.select. Text path wraps names in Failure objects."""
    import general_beckman as gb
    captured = {}

    def _fake_select(**kw):
        captured.update(kw)
        from fatih_hoca.types import Pick
        from fatih_hoca.registry import ModelInfo
        return Pick(
            model=ModelInfo(name="x", location="cloud", provider="p", litellm_name="p/x"),
            min_time_seconds=0.0,
        )
    monkeypatch.setattr("fatih_hoca.select", _fake_select)

    spec = {
        "kind": "main_work",
        "agent_type": "coder",
        "context": {"failed_models": ["groq/oss-120b", "gemini/2.5-flash"]},
    }
    gb._select_for_admission(spec)  # helper added in this task
    raw = captured.get("failures") or []
    # TEXT path forwards real Failure dataclasses where `.model` is a STRING.
    names = []
    for f in raw:
        n = getattr(f, "model", None) if not isinstance(f, str) else f
        if isinstance(n, str) and n:
            names.append(n)
    assert "groq/oss-120b" in names
    assert "gemini/2.5-flash" in names
    from fatih_hoca.types import Failure
    assert all(isinstance(f, Failure) for f in raw)


def test_admission_select_no_failed_models_passes_empty(monkeypatch):
    import general_beckman as gb

    def _fake_select(**kw):
        assert "failures" in kw
        assert kw["failures"] == []
        from fatih_hoca.types import Pick
        from fatih_hoca.registry import ModelInfo
        return Pick(
            model=ModelInfo(name="x", location="cloud", provider="p", litellm_name="p/x"),
            min_time_seconds=0.0,
        )
    monkeypatch.setattr("fatih_hoca.select", _fake_select)
    gb._select_for_admission({"kind": "main_work", "agent_type": "coder",
                              "context": {}})


def _capture_select(monkeypatch):
    captured = {}

    def _fake_select(**kw):
        captured.update(kw)
        from fatih_hoca.types import Pick
        from fatih_hoca.registry import ModelInfo
        return Pick(
            model=ModelInfo(name="x", location="cloud", provider="p", litellm_name="p/x"),
            min_time_seconds=0.0,
        )
    monkeypatch.setattr("fatih_hoca.select", _fake_select)
    return captured


def test_admission_select_forwards_raw_dispatch_exclude_models(monkeypatch):
    """A raw_dispatch child (e.g. the 2nd grade reviewer after a parse-fail)
    carries its exclusions in context.llm_call.exclude_models. Admission
    pre-selects the model and the dispatcher trusts that pick, so admission
    must honour them — m91 task 1906322 re-picked the excluded grader."""
    import general_beckman as gb
    captured = _capture_select(monkeypatch)
    gb._select_for_admission({
        "kind": "overhead", "agent_type": "reviewer",
        "context": {"llm_call": {"raw_dispatch": True,
                                 "exclude_models": ["gemini/gemma-4-31b-it"]}},
    }, {"task": "reviewer", "agent_type": "reviewer"})
    assert captured.get("exclude_models") == ["gemini/gemma-4-31b-it"]


def test_admission_select_merges_top_level_and_llm_call_exclusions(monkeypatch):
    import general_beckman as gb
    captured = _capture_select(monkeypatch)
    gb._select_for_admission({
        "kind": "overhead", "agent_type": "reviewer",
        "context": {"exclude_models": ["a/one"],
                    "llm_call": {"raw_dispatch": True, "exclude_models": ["b/two", "a/one"]}},
    })
    assert sorted(captured.get("exclude_models") or []) == ["a/one", "b/two"]


def test_admission_select_no_exclusions_omits_kwarg(monkeypatch):
    import general_beckman as gb
    captured = _capture_select(monkeypatch)
    gb._select_for_admission({"kind": "main_work", "agent_type": "coder", "context": {}})
    assert not captured.get("exclude_models")
