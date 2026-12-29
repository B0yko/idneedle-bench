"""Publish a complete file or leave the previous version intact."""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


@contextmanager
def atomic_write(path: Path) -> Iterator[IO[bytes]]:
    partial = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            partial = Path(handle.name)
            yield handle
        partial.replace(path)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)
