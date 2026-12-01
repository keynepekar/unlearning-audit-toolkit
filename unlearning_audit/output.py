"""Write audit artifacts without leaving partially written files."""

import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO


def write_artifact(path: Path, text: str | Callable[[TextIO], None], *, inputs: tuple[Path, ...] = ()) -> None:
    """Atomically write text or stream it through a callback."""
    destination = path.resolve()
    if any(
        destination == source.resolve()
        or (destination.exists() and destination.samefile(source))
        for source in inputs
    ):
        raise ValueError("output path must differ from every input path")

    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            if isinstance(text, str):
                stream.write(text)
            else:
                text(stream)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
