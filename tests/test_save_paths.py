import pytest

from tel311_paths import REPOSITORY_ROOT, resolve_save_dir


def test_resolve_save_dir_allows_paths_inside_repository():
    save_dir = REPOSITORY_ROOT / "figures"
    assert resolve_save_dir(save_dir) == save_dir.resolve()


def test_resolve_save_dir_rejects_paths_outside_repository():
    with pytest.raises(ValueError, match="must resolve inside the repository"):
        resolve_save_dir(REPOSITORY_ROOT / ".." / "outside")
