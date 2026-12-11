from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parents[1]
subprocess.run([sys.executable,str(root/'launchers/film_story_analysis.py')],check=True,cwd=root)
