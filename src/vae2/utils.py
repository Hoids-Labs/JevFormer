import re
from pathlib import Path


def resolve_run_dir(
    out_dir: str | Path, resume_from: Path | int | None = None
) -> tuple[Path, Path | None]:
    """
    Returns (run_dir, resolved_checkpoint_file).
    - If resume_from is None: creates out_dir/run_<next_num>.
    - If resume_from is an int: uses out_dir/run_<resume_from>/latest.pt.
    - If resume_from points to a run directory: uses <resume_from>/latest.pt.
    - If resume_from points to a .pt file: uses its parent directory as run_dir.
    """
    root = Path(out_dir)

    if resume_from is not None:
        resolved = (
            (root / f"run_{resume_from}").resolve()
            if isinstance(resume_from, int)
            else Path(resume_from).resolve()
        )
        if resolved.is_dir():
            ckpt_file = resolved / "latest.pt"
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"[train] No latest.pt found inside {resolved}")
            return resolved, ckpt_file

        if resolved.is_file():
            return resolved.parent, resolved

        raise FileNotFoundError(f"[train] Checkpoint path not found: {resolved}")

    root.mkdir(parents=True, exist_ok=True)
    existing_nums: list[int] = []
    for entry in root.iterdir():
        if entry.is_dir():
            match = re.fullmatch(r"run_(\d+)", entry.name)
            if match:
                existing_nums.append(int(match.group(1)))

    next_num = max(existing_nums, default=0) + 1
    run_dir = root / f"run_{next_num}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, None
