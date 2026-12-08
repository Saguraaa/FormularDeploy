"""Streamlit entry point; also works directly from a source checkout."""

import sys
from pathlib import Path

SOURCE_DIR = str(Path(__file__).resolve().parent / "src")
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

from formula_deployment.ui import main

if __name__ == "__main__":
    main()
