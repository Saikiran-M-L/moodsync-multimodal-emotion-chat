import os
import subprocess
import sys
from pathlib import Path


def download_dataset() -> None:
    project_root = Path(__file__).resolve().parent.parent
    target_dir = project_root / "src"
    env = os.environ.copy()
    token = env.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        env["KAGGLE_USERNAME"] = "__token__"
        env["KAGGLE_KEY"] = token
    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "deadskull7/fer2013",
                "-p",
                str(target_dir),
                "--unzip",
            ],
            cwd=str(project_root),
            check=True,
            env=env,
        )
    except FileNotFoundError:
        print("Kaggle CLI not found. Install it with: pip install kaggle")
        sys.exit(1)
    except subprocess.CalledProcessError:
        print("Dataset download failed. Check Kaggle credentials and try again.")
        sys.exit(1)


if __name__ == "__main__":
    download_dataset()
