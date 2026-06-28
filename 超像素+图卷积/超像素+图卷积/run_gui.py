"""从项目根目录启动 GUI：python run_gui.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsi_app.main_gui import main  # noqa: E402

if __name__ == "__main__":
    main()
