import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "smart_meter_data.csv"


def ensure_data_dir() -> None:
    """
    Ensure that the data directory exists.
    """
    os.makedirs(DATA_DIR, exist_ok=True)


def get_default_data_path() -> str:
    """
    Return the default path for the smart meter dataset CSV.
    """
    ensure_data_dir()
    return str(DEFAULT_DATA_PATH)


def resolve_path(relative_path: str) -> str:
    """
    Resolve a path relative to the project root.

    Parameters
    ----------
    relative_path : str
        Relative path from the project root.

    Returns
    -------
    str
        Absolute, normalized path.
    """
    return str((PROJECT_ROOT / relative_path).resolve())


def data_path(filename: str) -> Path:
    """Return absolute path to a file inside the data directory."""
    ensure_data_dir()
    return DATA_DIR / filename

