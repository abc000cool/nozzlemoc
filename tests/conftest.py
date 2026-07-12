import sys
from pathlib import Path

# fallback so tests run without an editable install
src = Path(__file__).resolve().parents[1] / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))
