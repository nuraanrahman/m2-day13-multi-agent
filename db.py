"""
Bridge to the capstone's DB session factory.
We add m2_week1_capstone to sys.path so its services are importable.
The capstone's pydantic-settings reads DATABASE_URL from this project's .env (CWD at runtime).
"""
import sys
from pathlib import Path

_CAPSTONE = Path(__file__).parent.parent / "m2_week1_capstone"
if str(_CAPSTONE) not in sys.path:
    sys.path.insert(0, str(_CAPSTONE))

from app.core.db import AsyncSessionLocal  # noqa: E402

__all__ = ["AsyncSessionLocal"]
