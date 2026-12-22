"""Chain the compute stages after prep_global.py has finished.

Usage: python run_pipeline.py [--configs G6 G5 G3] [--skip-pretrain]
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(script, *args):
    cmd = [PY, os.path.join(HERE, script), *args]
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        raise SystemExit(f"{script} failed with {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["G6", "G5", "G3"])
    ap.add_argument("--skip-pretrain", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--stages", nargs="*",
                    default=["pretrain", "finetune", "baselines", "evaluate", "coverage", "figures", "qa", "tables"])
    args = ap.parse_args()
    st = set(args.stages)
    if "pretrain" in st and not args.skip_pretrain:
        run("patch_tiles.py")
        for cfg in args.configs:
            run("pretrain.py", "--config", cfg)
    if "finetune" in st:
        for cfg in args.configs:
            run("finetune.py", "--config", cfg)
    if "baselines" in st and not args.skip_baselines:
        run("baselines.py")
    if "evaluate" in st:
        run("evaluate.py", "--config", "G6")
        for cfg in args.configs:
            if cfg != "G6":
                run("evaluate.py", "--config", cfg, "--methods", "CNN-LoRA")
    if "coverage" in st:
        run("coverage.py")
    if "figures" in st:
        run("figures.py", "--config", "G6")
    if "qa" in st:
        run("qa.py")
    if "tables" in st:
        run("make_tables.py")
    print("PIPELINE DONE", flush=True)


if __name__ == "__main__":
    main()