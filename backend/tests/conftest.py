"""Pytest configuration: isolate tests from the local dev agsis.db database."""
import os
import tempfile
from pathlib import Path

_test_db_path = Path(tempfile.gettempdir()) / "agsis_pytest.db"
if _test_db_path.exists():
    try:
        _test_db_path.unlink()
    except OSError:
        pass

os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_test_db_path.as_posix()}"
