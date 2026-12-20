"""Load the owner of offline GPU plans once per compiler process."""
from functools import lru_cache
import importlib.util
import os
from pathlib import Path


@lru_cache(maxsize=1)
def operators():
    core = Path(os.environ.get('NOMOS_CORE_DIR', Path(__file__).resolve().parents[3]/'2026-052-NomosCore'))
    path = core/'b-算子库/src/offline.py'
    spec = importlib.util.spec_from_file_location('nomos_offline', path)
    if not path.is_file() or not spec or not spec.loader:
        raise RuntimeError('Set NOMOS_CORE_DIR to the 052 operator library owner')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
