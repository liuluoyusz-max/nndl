"""Repository-wide path resolution.

Every member works on a separate machine, so no absolute path may be baked
into the code.  The three locations the project needs are resolved in one
place, in this order:

1. the ``NNDL_*`` environment variable, if it is set;
2. a sensible default relative to the repository root.

The project root is the directory containing this file, independent of
the current working directory. Keep paths.py beside train.py when moving
the project to another machine or Colab.

Layout assumed under the data root::

    <DATA_ROOT>/images/<domain>/<class>/<image>     original PACS images
    <DATA_ROOT>/augmented/<group>/<image>         stylized images
    <DATA_ROOT>/aug_sp/images/<class>/<image>     structure-preserving images

Layout assumed under the runs root::

    <RUNS_ROOT>/<tag>/                             one run directory
    <RUNS_ROOT>/summary_<tag>.json                one result summary
"""
from __future__ import annotations

import os
from pathlib import Path

def find_repo_root(start: Path | None = None) -> Path:
    """Return the code directory, without requiring member folders."""
    here = Path(start).expanduser().resolve() if start is not None else Path(__file__).resolve()
    return here if here.is_dir() else here.parent


REPO_ROOT = find_repo_root()


def _resolve(env_name: str, default: Path) -> Path:
    """Environment variable wins; otherwise use the default, resolved absolutely."""
    raw = os.environ.get(env_name)
    chosen = Path(raw).expanduser() if raw else default
    if not chosen.is_absolute():
        chosen = REPO_ROOT / chosen
    return chosen.resolve()


#: Root that contains ``images/`` and the generated augmentation folders.
DATA_ROOT = _resolve("NNDL_DATA_ROOT", REPO_ROOT / "data")

#: Root that contains the run directories and the summary JSON files.
RUNS_ROOT = _resolve("NNDL_RUNS_ROOT", REPO_ROOT.parent / "runs")

#: Root of the PACS images themselves.
IMAGE_ROOT = DATA_ROOT / "images"

#: Where members 2 and 3 write their generated images.
AUGMENTED_ROOT = DATA_ROOT / "augmented"

#: The one frozen split directory.  Member 1 owns it; everyone else reads it.
SPLIT_DIR = DATA_ROOT / "project_splits"

#: The frozen style pool (10 external paintings, never from PACS).
#:
#: ``NNDL_STYLE_POOL_DIR`` points the whole pipeline at a *different* pool
#: directory -- one that carries its own ``images/`` folder and its own
#: ``style_pool.json`` -- without any code change.  It is how the
#: style-pool-size ablation selects the pool a run is generated and trained
#: against.  It is unset by default, so every existing run keeps seeing
#: exactly the frozen pool it has always seen.
STYLE_POOL_DIR = Path(
    os.environ.get("NNDL_STYLE_POOL_DIR")
    or (REPO_ROOT / "member4_training_eval" / "style_pool")
).resolve()
STYLE_POOL_IMAGES = STYLE_POOL_DIR / "images"

#: The style-pool manifest that the generators and the checkers read.  It is
#: the frozen ten-painting pool by default; the ``NNDL_STYLE_POOL``
#: environment variable points the whole pipeline at one of the half-pools
#: of the sensitivity experiment, without any code change.
STYLE_POOL_MANIFEST = Path(
    os.environ.get("NNDL_STYLE_POOL")
    or (STYLE_POOL_DIR / "style_pool.json")
).resolve()

#: Where the LaTeX sources and figures live.
REPORT_DIR = REPO_ROOT / "report"


def ensure_data_root() -> Path:
    """Return the data root, or explain how to point the project at a PACS copy."""
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(
            f"No PACS images at {IMAGE_ROOT}.\n"
            "Put the dataset at <repo>/data/images, or set the environment "
            "variable NNDL_DATA_ROOT to the folder that contains images/:\n"
            "    $env:NNDL_DATA_ROOT = '<path>\\to\\data'"
        )
    return DATA_ROOT


def relative_to_repo(path: Path) -> str:
    """Render a path for display: relative to the repo when possible."""
    path = Path(path)
    for base in (REPO_ROOT, REPO_ROOT.parent):
        try:
            return path.resolve().relative_to(base).as_posix()
        except ValueError:
            continue
    return str(path.resolve())
