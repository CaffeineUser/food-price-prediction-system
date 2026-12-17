import pytest

from src.errors import LockViolationError, SelectionNotLockedError
from src.train import validate_selection_lock


pytestmark = pytest.mark.unit


def test_locked_selection_accepts_unchanged_config_hash():
    validate_selection_lock({"locked": True, "config_hash": "config-a"}, "config-a")


def test_locked_selection_rejects_changed_config_hash():
    with pytest.raises(LockViolationError, match="kedaluwarsa"):
        validate_selection_lock({"locked": True, "config_hash": "config-a"}, "config-b")


def test_unlocked_selection_is_rejected():
    with pytest.raises(SelectionNotLockedError, match="belum dikunci"):
        validate_selection_lock({"locked": False, "config_hash": "config-a"}, "config-a")
