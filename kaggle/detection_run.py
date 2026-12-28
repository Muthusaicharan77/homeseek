"""Kaggle T4 script of the detection-at-distance test (plan 2, Task 6).

Input: a private dataset holding ``detection_set.tar`` (records.jsonl, render_summary.json and
images/ from ``homeseek.tools.render_detection_set``). Installs homeseek at COMMIT and the
pinned transformers, runs both detectors one after the other on the GPU and leaves
``detections_<name>.jsonl`` and ``.meta.json`` in /kaggle/working for
``python -m homeseek.tools.eval_detection score``.
"""

import glob
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

COMMIT = "REPLACE_WITH_COMMIT"
REPO = "https://github.com/Muthusaicharan77/homeseek"
TRANSFORMERS = "5.27.1"  # same as the laptop env perc
DATA = Path("/kaggle/temp/detection")
OUT = Path("/kaggle/working")


def sh(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


sh(sys.executable, "-m", "pip", "install", "-q", f"transformers=={TRANSFORMERS}")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"git+{REPO}@{COMMIT}")
tar = glob.glob("/kaggle/input/**/detection_set.tar", recursive=True)[0]
DATA.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar) as t:
    t.extractall(DATA)
for name in ("owlv2", "grounding_dino"):
    sh(sys.executable, "-m", "homeseek.tools.eval_detection", "run", "--detector", name,
       "--data", str(DATA), "--device", "cuda")
    for f in DATA.glob(f"detections_{name}.*"):
        shutil.copy(f, OUT / f.name)
