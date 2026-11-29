"""Read SST logs in their original or archived form."""

from contextlib import contextmanager
import io
from pathlib import Path
import subprocess


def has_sst_log(path):
    path = Path(path)
    return (path / "sst.log").is_file() or (path / "sst.log.zst").is_file()


def open_sst_log(path, *, binary=False):
    return open_log(Path(path) / "sst.log", binary=binary)


@contextmanager
def open_log(path, *, binary=False, errors=None):
    path = Path(path)
    if not path.is_file() and path.with_name(path.name + ".zst").is_file():
        path = path.with_name(path.name + ".zst")
    if path.suffix != ".zst":
        with path.open("rb" if binary else "r", errors=errors) as stream:
            yield stream
        return

    command = ["zstd", "-q", "-dc", "--", str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        stream = process.stdout if binary else io.TextIOWrapper(process.stdout, errors=errors)
        try:
            yield stream
            # Verify the whole compressed frame even when the parser stops early.
            while stream.read(1 << 20):
                pass
        except BaseException:
            process.kill()
            raise
        finally:
            stream.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def read_sst_log(path):
    with open_sst_log(path) as stream:
        return stream.read()
