# Round 28d reproducibility report

## Paired fixed-cap analyses

- Updated all five `experiments/results/jmlr/run_paired_*.cmd` launchers to create `replay-output/` and put fresh replay JSON and logs there. The reference archives lack the current resume keys `ebm`, `panels`, and `record_fixed_caps`. Reports can read those archives directly because the fixed-cap workload records are already present.
- In a scratch copy, the three documented shipped-archive `fixedcap_paired` commands and the `fixedcap_testacc --output` command reproduced their archived Markdown exactly. Compared each of the five portable replay commands with its Windows counterpart and confirmed that the flags and JSON paths match. The full learned-gate replays were outside the quick verification run.

## LCBench frontier

- Regenerated `experiments/results/jmlr/figures/fig_frontier_v2.pdf` and `fig_frontier_v2.png` using the current `figures_v2.frontier` function and all five reference inputs, including `phase2c_union.json`. The render took 4.80 CPU seconds and peaked at 0.407 GiB working set. The regenerated PDF matches `paper/tmlr/figures/fig_frontier_v2.pdf` byte for byte after removing the creation timestamp. Both include the matched-count series. The PNG passed image validation at 975 × 750 pixels.
- Ran `.venv-p1/Scripts/python.exe -B experiments/jmlr/verify_paper_numbers.py` before and after figure regeneration. Both audits returned 4,295 PASS, 0 FAIL, and 0 UNMATCHED. The manuscript source hash matched its pre-edit value.

## Python 3.12 environment

- Added `experiments/jmlr/requirements.txt` with pinned replay and plotting dependencies. It includes the direct imports `psutil` and `threadpoolctl`, pykan’s undeclared `tqdm` dependency, and PySR for historical symbolic replay. Windows and Linux use the CPU-index Torch build. macOS uses the standard wheel. Generating LC-PFN model scores remains a separate environment.
- Created a clean Windows Python 3.12.12 environment with `uv venv --seed --python 3.12`. One `python -m pip install -r experiments/jmlr/requirements.txt` installed the final requirements, and `python -m pip check` found no broken dependencies. Imported pykan, Interpret’s EBM regressor, the replay and thinning runners, and the figure generator. The install resolved Torch 2.15.0+cpu and PySR 2.7.3. The PySR check covered package installation. Julia initialization was outside this test.

## Anonymous README snippets

- Added `paper/tmlr/README-anon-additions.md` with the ZIP link, Python 3.12 setup and seeded `uv` fallback, headline reproduction commands, paired replay and report commands, frontier inputs, and the TMLR supplement note.
- Ran the common-risk, source-menu and full thinning commands in a scratch copy. All three matched their archived Markdown exactly. Thinning rebuilt all seven stride and offset combinations from the recorded curves and verified stride 1 against the primary archives. The documented frontier module also ran successfully in that copy.
- At the next anonymous sync, use the snippets to replace the old setup, paired replay rows and frontier instructions, and add the headline reproduction section. Include both regenerated frontier assets and the replay requirements file in the release export.
