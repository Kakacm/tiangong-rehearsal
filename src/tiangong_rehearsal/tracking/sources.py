"""Enumerate the package's Python sources, vendored code included, for run fingerprints and server transfer."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def package_sources(directory=PACKAGE):
    """Descend only into Python packages."""
    directory = Path(directory)
    yield from sorted(directory.glob("*.py"))
    for child in sorted(directory.iterdir()):
        if child.name.startswith((".", "__")) or child.is_symlink():
            continue
        if (child / "__init__.py").is_file():
            yield from package_sources(child)
