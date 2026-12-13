from pathlib import Path
import runpy
import sys


project_dir = Path(__file__).resolve().parent
app_dir = project_dir / "hostel_saathi"
sys.path.insert(0, str(app_dir))
app_path = app_dir / "app.py"
runpy.run_path(str(app_path), run_name="__main__")
