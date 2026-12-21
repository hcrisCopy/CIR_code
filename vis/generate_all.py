"""Generate all PPDS-CIR publication & presentation figures in one command.

Run from CIR_code/:
  python vis/generate_all.py --clean
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=Path("../CIR_data/analysis/vis_v41"))
    p.add_argument("--from-meta", action="store_true",
                   help="Re-render Fig. 4 rapidly from cached fig4_cases_meta.json without GPU re-mining.")
    p.add_argument("--skip-qualitative", action="store_true",
                   help="Skip Fig. 4 GPU qualitative case mining (runs Figs. 1-3 from JSONs only).")
    p.add_argument("--clean", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.clean and args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scripts = [
        "vis/plot_fig1_spherical_regimes.py",
        "vis/plot_fig2_causal_interventions.py",
        "vis/plot_fig3_sensitivity_and_backbones.py",
    ]
    if not args.skip_qualitative:
        scripts.append("vis/plot_fig4_qualitative_cases.py")

    for sc in scripts:
        print(f"\n>>> Running {sc} ...", flush=True)
        cmd = [sys.executable, sc, "--output-dir", str(args.output_dir)]
        if args.from_meta and sc.endswith("plot_fig4_qualitative_cases.py"):
            cmd.append("--from-meta")
        subprocess.run(cmd, check=True)
    print(f"\nAll figures generated under {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
