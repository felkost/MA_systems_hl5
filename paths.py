"""Filesystem locations, anchored to the checkout rather than to the caller.

`Settings` keeps its paths relative (`data`, `index`) so that no machine-
specific string ever reaches `.env`; resolving them here is what makes
`python ingest.py` write the same index whatever directory it is run from.
The caches live inside the project for the same reason, and because they are
large enough that the author wants them on one known drive.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / ".cache"
MODEL_CACHE_DIR = CACHE_DIR / "models"


def resolve(path: str | Path) -> Path:
    """Anchor a configured path to the project root.

    Parameters
    ----------
    path : str or Path
        Value of a `Settings` path field. An absolute path is returned
        unchanged, so tests can point at a temporary directory.

    Returns
    -------
    Path
        Absolute path.

    Examples
    --------
    >>> resolve("index") == PROJECT_ROOT / "index"
    True
    """
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def manifest_path(index_dir: str | Path) -> Path:
    """Locate the manifest describing how the index was built.

    See Also
    --------
    corpus_path : The chunk dump BM25 reads.
    """
    return resolve(index_dir) / "manifest.json"


def corpus_path(index_dir: str | Path) -> Path:
    """Locate the chunk dump.

    Notes
    -----
    BM25 scores raw text and cannot read Chroma's vectors, so the chunks are
    written a second time in plain JSON rather than rebuilt from the store.
    """
    return resolve(index_dir) / "chunks.json"
