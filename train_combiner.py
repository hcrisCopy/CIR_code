"""Launch the official COMBINER training script with the paper's settings."""

from pathlib import Path
import runpy
import sys

import torch


def main():
    repo = Path.cwd()
    if not (repo / "datasets_openclip.py").is_file():
        sys.exit("Run this command from the TIP26-COMBINER directory.")

    if (torch.__version__.split("+")[0] == "2.0.0"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (8, 9)):
        torch.backends.cuda.enable_flash_sdp(False)
        print("Flash SDPA disabled for PyTorch 2.0.0 on SM89.", flush=True)

    # Put paper settings first so explicit command-line options take precedence.
    sys.argv[1:1] = [
        "--batch_size", "32", "--num_epochs", "10",
        "--lr", "1e-4", "--clip_lr", "1e-6",
        "--P", "4", "--Q", "4", "--num_cluster", "1900",
        "--pro_w", "1.6", "--kappa_", "0.5", "--kl_w", "0.5",
    ]
    # Both repositories contain model.py. Import the author's modules from here.
    sys.path[0] = str(repo)
    runpy.run_path(str(repo / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
