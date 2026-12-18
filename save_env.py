"""Write the exact library versions and hardware: requirements.txt and outputs/environment.txt"""
import platform
from importlib.metadata import version
from pathlib import Path

import torch

PACKAGES = ["torch", "torchvision", "numpy", "pillow", "pillow-heif", "matplotlib"]
# "2.9.0+cu126" -> "2.9.0": the plain version can be installed from PyPI
Path("requirements.txt").write_text("".join(f"{p}=={version(p).split('+')[0]}\n" for p in PACKAGES))
Path("outputs").mkdir(exist_ok=True)
gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
Path("outputs/environment.txt").write_text(
    f"python {platform.python_version()}\nsystem {platform.platform()}\ngpu {gpu}\n"
    + "".join(f"{p} {version(p)}\n" for p in PACKAGES))
print(Path("outputs/environment.txt").read_text())
