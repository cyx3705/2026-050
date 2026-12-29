"""Stable source and checkout locations shared by the offline tools."""
from pathlib import Path
import os
import sys

CODE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_ROOT.parent
CORE = Path(os.environ.get('NOMOS_CORE_DIR', PROJECT_ROOT.parent / '2026-052-NomosCore'))


def field_api():
    path = str(CORE / 'b-code-内核' / 'python')
    if path not in sys.path:
        sys.path.insert(0,path)
    import nomos_fields
    return nomos_fields
