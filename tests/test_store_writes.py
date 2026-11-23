from pathlib import Path

import pytest

from src.session import store


@pytest.mark.parametrize('winerror', [5, 32, 33])
def test_atomic_replacement_retries_a_temporary_windows_file_lock(tmp_path, monkeypatch, winerror):
    destination = tmp_path / 'room.json'
    temporary = tmp_path / 'room.json.tmp'
    destination.write_text('old', encoding='utf-8')
    temporary.write_text('new', encoding='utf-8')
    replace = Path.replace
    calls = []
    delays = []

    def locked(source, target):
        calls.append(target)
        if len(calls) <= 2:
            assert destination.read_text(encoding='utf-8') == 'old'
            error = PermissionError('Destination is temporarily in use')
            error.winerror = winerror
            raise error
        return replace(source, target)

    monkeypatch.setattr(Path, 'replace', locked)
    monkeypatch.setattr(store.time, 'sleep', delays.append)
    store._replace(temporary, destination)
    assert destination.read_text(encoding='utf-8') == 'new'
    assert not temporary.exists()
    assert len(calls) == 3
    assert delays == [0.02, 0.04]


@pytest.mark.parametrize('winerror,attempts', [(32, 8), (None, 1)])
def test_replacement_failure_is_bounded_and_keeps_original_bytes(tmp_path, monkeypatch, winerror, attempts):
    destination = tmp_path / 'room.json'
    temporary = tmp_path / 'room.json.tmp'
    destination.write_text('old', encoding='utf-8')
    temporary.write_text('new', encoding='utf-8')
    calls = []

    def blocked(source, target):
        calls.append(target)
        error = PermissionError('Still locked')
        error.winerror = winerror
        raise error

    monkeypatch.setattr(Path, 'replace', blocked)
    monkeypatch.setattr(store.time, 'sleep', lambda _: None)
    with pytest.raises(PermissionError):
        store._replace(temporary, destination)
    assert len(calls) == attempts
    assert destination.read_text(encoding='utf-8') == 'old'
    assert temporary.read_text(encoding='utf-8') == 'new'
