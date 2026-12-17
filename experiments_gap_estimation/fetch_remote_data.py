from dotenv import load_dotenv
from pathlib import Path
import os
import subprocess

load_dotenv()

scratch_dir = Path(os.getenv("SCRATCH_DIR", "."))
remote_dir = Path(os.getenv("REMOTE_DATA_DIR", "."))

excludes = ["*.bin", "*.d", "*.o", "*.qcptckpt", "*.hpp", "*.cpp", "*.err", "*.out"]
exclude_args = [arg for ext in excludes for arg in ("--exclude", ext)]

subprocess.run(
    ["rsync", "-avz", *exclude_args, remote_dir, scratch_dir],
    check=True,
)
