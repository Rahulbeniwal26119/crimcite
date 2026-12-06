import pytest

from config import _choice, _whole_number


def test_unset_uses_the_default(monkeypatch):
    monkeypatch.delenv("CRIMCITE_TEST_NUMBER", raising=False)
    assert _whole_number("CRIMCITE_TEST_NUMBER", 16) == 16


def test_set_value_wins(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_NUMBER", "8")
    assert _whole_number("CRIMCITE_TEST_NUMBER", 16) == 8


@pytest.mark.parametrize("bad", ["sixteen", "0", "-4"])
def test_bad_values_fail_loudly(monkeypatch, bad):
    monkeypatch.setenv("CRIMCITE_TEST_NUMBER", bad)
    with pytest.raises(ValueError, match="CRIMCITE_TEST_NUMBER"):
        _whole_number("CRIMCITE_TEST_NUMBER", 16)


def test_device_choice_is_checked(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_DEVICE", "GPU")
    with pytest.raises(ValueError, match="one of auto, cuda, cpu"):
        _choice("CRIMCITE_TEST_DEVICE", "auto", ("auto", "cuda", "cpu"))


def test_device_choice_ignores_case(monkeypatch):
    monkeypatch.setenv("CRIMCITE_TEST_DEVICE", " CPU ")
    assert _choice("CRIMCITE_TEST_DEVICE", "auto", ("auto", "cuda", "cpu")) == "cpu"
