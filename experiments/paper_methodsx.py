"""Compatibility entry point for the original paper asset generator."""
from experiments.paper_assets import REPO_ROOT, main

if __name__ == "__main__":
    main(default_out=REPO_ROOT / "paper" / "methodsx")
