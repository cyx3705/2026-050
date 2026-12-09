"""Activate a staged set of related height-field files during offline maintenance."""
import os
import shutil
import tempfile
from pathlib import Path


def install(staging: Path, root: Path, paths):
    with tempfile.TemporaryDirectory(dir=staging) as backup:
        originals = Path(backup)
        installed = []
        try:
            for relative in paths:
                target = root / relative
                saved = originals / relative
                if target.exists():
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(target, saved)
                    except OSError:
                        shutil.copyfile(target, saved)
                (staging / relative).replace(target)
                installed.append(relative)
        except BaseException:
            for relative in reversed(installed):
                saved = originals / relative
                if saved.exists():
                    saved.replace(root / relative)
                else:
                    (root / relative).unlink()
            raise
