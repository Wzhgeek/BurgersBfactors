"""Read experiment inputs directly from a working directory or the equivalent tar files."""

from contextlib import contextmanager
import tarfile


@contextmanager
def reader(root, name):
    """Yield a function reading a relative path within name/ as bytes."""
    folder = root / name
    if folder.is_dir():
        yield lambda key: (folder / key).read_bytes()
    else:
        with tarfile.open(root / f"{name}.tar.gz") as tar:
            yield lambda key: tar.extractfile(f"{name}/{key}").read()
