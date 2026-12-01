"""Path validation helpers shared by the standalone exercise scripts."""

from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent


def resolve_save_dir(save_dir):
    """Resolve a figure output directory and keep it inside the repository."""
    resolved = Path(save_dir).expanduser().resolve()
    try:
        resolved.relative_to(REPOSITORY_ROOT)
    except ValueError:
        raise ValueError(
            f"--save-dir must resolve inside the repository ({REPOSITORY_ROOT})"
        ) from None
    return resolved
