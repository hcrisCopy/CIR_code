"""Install and verify the authors' exact TIP 2026 source revision."""

import subprocess
from pathlib import Path


REPOSITORY = "https://github.com/iLearn-Lab/TIP26-COMBINER.git"
REVISION = "4feab4c9af99c4db6f0c24bcba4a32990806fc95"
SOURCE = Path(__file__).resolve().parent / "upstream"


def verify():
    if not (SOURCE / ".git").is_dir():
        raise FileNotFoundError("Install COMBINER first with python -m combiner.prepare")
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected COMBINER {REVISION}, found {revision} in {SOURCE}")
    subprocess.run(["git", "-C", str(SOURCE), "diff", "--quiet", "HEAD", "--"], check=True)


def main():
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "--no-checkout", REPOSITORY, str(SOURCE)], check=True)
        subprocess.run(["git", "-C", str(SOURCE), "checkout", "--detach", REVISION], check=True)
    verify()
    print(f"COMBINER source ready: {SOURCE} ({REVISION})")


if __name__ == "__main__":
    main()
