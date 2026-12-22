"""Reproduce the Spanish IFEval comparison in two isolated environments."""

import subprocess
from pathlib import Path

MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
DATASET = "9d595fc42ac6df86998633aaa79c2ab17dfb1851"
FORK = "a46f1975df64ab7a004246277b14b67f9cccee08"
OUT = Path(__file__).resolve().parents[1] / ".cache" / "c6"


def check_fork():
    import lighteval

    if not __debug__:
        raise RuntimeError("Run Python without -O to enable validation")
    root = Path(lighteval.__file__).resolve().parents[2]
    git = ["git", "-C", str(root)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != FORK:
        raise RuntimeError(f"Install the editable Lighteval checkout at {FORK}")
    subprocess.run(
        [*git, "diff", "--exit-code", "HEAD", "--", "src/lighteval"], check=True
    )
