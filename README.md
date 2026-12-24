# CoVeS: Consistent Velocity Spoofs

This is the code release for the paper "Benchmarking AIS Spoof Detection on Injected Spoofs: Pitfalls, Checks, and a Self-Consistent Benchmark" by Arun Sharma. It holds the benchmark, the study scripts, their tests and the run records behind the numbers in the paper.

## Quick check without any data

You need Python 3.12 or later. These commands run the tests and rebuild the result tables and every result number with three decimals from the saved run records. They take a few minutes on a laptop.

```bash
git clone https://github.com/arunshar/coves
cd coves
pip install -r requirements.txt
export PYTHONPATH=.
python -m pytest -q
python scripts/paper_assets.py --runs runs/mac --out rebuilt
diff -r generated rebuilt
```

The last command should report one difference. `fig_example.dat` holds the example window of Figure 2, and the script writes it only when you add `--example data/physbench/ais_2023_10_01_strict_T64.npz`.

## Evaluate your own detector

First get the curated files. Run these commands in the top folder of the repository. They download `coves-data.zip` (112 MB) and put its files into `data/physbench/`.

```bash
curl -L -o coves-data.zip https://github.com/arunshar/coves/releases/download/v1.0.2/coves-data.zip
mkdir -p data/physbench
unzip -j coves-data.zip -d data/physbench
```

To check the download, run `shasum -a 256 -c SHA256SUMS` in `data/physbench`. The hashes in `INPUT_SHA256.txt` belong to files that you build yourself. They differ, because those files hold the public identifiers.

You can also build them yourself (see "Data"). Do not mix downloaded and self-built files in one command, because their vessel numbers differ. Then one command runs a built-in detector, here boosted trees with joint training on five seeds. It takes under one minute. A network takes several minutes for each seed, and the command reports each finished seed.

```bash
python -m coves.physbench.benchmark --development data/physbench/ais_2023_01_01_T64.npz data/physbench/ais_2023_01_02_T64.npz data/physbench/ais_2023_04_01_T64.npz data/physbench/ais_2023_07_15_T64.npz --test data/physbench/ais_2023_10_01_strict_T64.npz --detector trees
```

It prints this table, which agrees with Tables 4 and 5 of the paper:

```text
                                                     AUC        found at 1% false alarms
test group                budget  detector   rule  cons.  detector   rule  cons.  best rules (AUC, found)
held-out smooth shapes         2     0.716  0.676  0.501     0.073  0.050  0.010  distinct_speeds, speed_change_lag1
abrupt mechanisms              2     0.793  0.658  0.500     0.225  0.012  0.010  speed_step_max, distinct_speeds
new abrupt shapes              2     0.834  0.683  0.501     0.222  0.012  0.010  speed_step_max, distinct_speeds
hand-coded spoofs           none     0.514  0.977  0.977     0.011  0.633  0.633  motion_gap_max, motion_gap_max
dead reckoning              none     0.386  0.504  0.501     0.015  0.010  0.010  motion_gap_mean, motion_gap_mean
```

The file `ais_2023_11_15_fresh_T64.npz` holds a second test day, 15 November 2023. Its vessels appear on none of the five other days. Pass it to `--test` to see whether a result repeats.

The columns are the detector, the best untrained rule and the consistency rule. To test a detector of your own, write a function `fit(x, y, seed)` that returns a scoring function, and pass it as `--detector my_module:fit`. The label is 1 for a spoofed window, and a higher score must mean more suspicious. A window is an array `(64, 5)` with seconds, latitude, longitude, speed in knots and course in degrees. The windows come to your function in shuffled batches, and no batch holds a window together with its own spoof.

This example trains on genuine windows only. Save it as `my_module.py` in the top folder, or add the folder of your module to `PYTHONPATH`.

```python
import numpy as np

def fit(x, y, seed):
    genuine = np.ptp(x[y == 0][:, :, 3], axis=1)      # speed range of the genuine windows
    center, spread = genuine.mean(), genuine.std()
    return lambda w: (np.ptp(w[:, :, 3], axis=1) - center) / spread
```

With the command above it scores an AUC of 0.627, 0.591 and 0.612 on the first three groups.

- **What to report:** the AUC and the share found at 1% false alarms on the first three groups at 2 knots with joint training. Add the last two groups, because detectors of consistent spoofs often miss them.
- **How to tune:** use a development day and keep the strict test file for the final run. For example, pass the first three days to `--development` and `data/physbench/ais_2023_07_15_T64.npz` to `--test`. The command removes the vessels that both share. This check uses the same shapes as the final test, so report which settings you tuned on it.
- **Other options:** `--training-set` picks the spoofs in training, `--budgets` picks the sizes in testing, and `--out` saves the settings and the values of each seed. A detector that needs no spoofs can train on `x[y == 0]`.

## Contents

- **`coves/physbench/`:** the benchmark. `windows.py` curates raw AIS files, `spoofs.py` makes the spoofs, `features.py` holds the untrained rules, the mark rules and the network inputs, `study.py` trains and tests the detectors, `matched.py` holds the matched tests, and `benchmark.py` is the entry point for new detectors.
- **`coves/baselines/`:** PyTorch reimplementations of GeoTrackNet, OmniAnomaly and the GRU of Agrebi et al., a wrapper that loads the authors' TrAISformer code from a local copy, and wrappers of MultiRocket-Hydra (aeon) and the isolation forest (scikit-learn).
- **`coves/data/`, `coves/first/`, `coves/eval/`, `coves/models/`:** the first benchmark of the paper and shared helpers.
- **`scripts/`:** one script per study. `run_seeds.sh` runs five seeds at once and merges them.
- **`runs/mac/`:** the run records that the tables and numbers read. `RUNS.md` lists the script and the settings of each one.
- **`generated/`:** the tables and numbers as the paper uses them.

`DATASHEET.md` describes the data: source, content, processing, uses and limits.

## Data

The curated files of the benchmark come as a second download, `coves-data.zip` (112 MB). They hold a rank in place of the identifier of each vessel. You can also build them from the raw files, which are 2.0 GB as downloads for the six days. One day takes about one minute. The curated windows are under CC0 1.0, as is their source. `INPUT_SHA256.txt` gives the SHA-256 of every raw file and of every file that the code builds, with the public identifiers.

- **AIS data:** NOAA publishes one file per day. The 2023 and 2024 files are under `https://coast.noaa.gov/htdata/CMSP/AISDataHandler/`, for example `https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_2023_01_01.zip`. The 2025 file is `https://noaaocm.blob.core.windows.net/ais/csv2/csv2025/ais-2025-01-01.csv.zst`. The benchmark uses 1 and 2 January, 1 April, 15 July, 1 October and 15 November 2023. The case study adds 31 December 2024 and 1 January 2025.
- **Published benchmark:** the audit reads `omad_data.zip`, which Hwang et al. (arXiv 2606.29721) link from their repository, https://github.com/snudial/open-maritime-anomaly-detection. Put it in `data/external/`.
- **TrAISformer:** put `models.py` of `github.com/CIA-Oceanix/TrAISformer`, commit 433de392, in `data/external/TrAISformer/`.

Run every command from the top folder of this release, with `PYTHONPATH=.` set as above. Unzip each file of 2023 and 2024 into `data/raw/AIS_<date>/`. The 2025 file is `ais-2025-01-01.csv.zst`, and `zstd -d` unpacks it to `data/raw/AIS_2025_01_01/ais-2025-01-01.csv`. Then build the curated windows, here for one day:

```bash
python -m coves.physbench.windows data/raw/AIS_2023_01_01/AIS_2023_01_01.csv data/physbench/ais_2023_01_01_T64.npz
```

The strict test set removes every vessel that appears in the raw files of the development days:

```bash
python scripts/strict_new_vessels.py data/physbench/ais_2023_10_01_T64.npz data/physbench/ais_2023_10_01_strict_T64.npz data/raw/AIS_2023_01_01/AIS_2023_01_01.csv data/raw/AIS_2023_01_02/AIS_2023_01_02.csv data/raw/AIS_2023_04_01/AIS_2023_04_01.csv data/raw/AIS_2023_07_15/AIS_2023_07_15.csv
```

The file of the second test day also leaves out the vessels of 1 October:

```bash
python scripts/strict_new_vessels.py data/physbench/ais_2023_11_15_T64.npz data/physbench/ais_2023_11_15_fresh_T64.npz data/raw/AIS_2023_01_01/AIS_2023_01_01.csv data/raw/AIS_2023_01_02/AIS_2023_01_02.csv data/raw/AIS_2023_04_01/AIS_2023_04_01.csv data/raw/AIS_2023_07_15/AIS_2023_07_15.csv data/raw/AIS_2023_10_01/AIS_2023_10_01.csv
```

Except for the second test day, the recorded runs used curated files of an earlier form. They stored the time with a constant offset, and the files of the development days were saved before the last filter was added. Every script applies the filter again when it loads a file. We compared both forms for the six files of the first five days, and after loading they hold the same windows apart from that offset. No score reads the offset. `INPUT_SHA256.txt` lists the files that this code builds, and the records leave out the hashes of the earlier form.

The first benchmark uses other windows. This command builds one day. The file stores the path of its source, so its hash matches the list only with these names:

```bash
python -m coves.data.datapipes.ais_cache data/raw/AIS_2023_01_01/AIS_2023_01_01.csv data/cache/ais_2023_01_01_T64.pt --T 64
```

## Run the main study again

```bash
SEEDS="20 21 22 23 24" bash scripts/run_seeds.sh runs/new/main scripts/physbench_study.py --caches data/physbench/ais_2023_01_01_T64.npz data/physbench/ais_2023_01_02_T64.npz data/physbench/ais_2023_04_01_T64.npz data/physbench/ais_2023_07_15_T64.npz --test-caches data/physbench/ais_2023_10_01_strict_T64.npz
```

The recorded run took about half an hour on a laptop with a 14-core processor.

## Run the published detectors

MultiRocket-Hydra and the isolation forest need two more packages (`pip install -r requirements-detectors.txt`). Their tests are skipped without them. This command runs one seed of one detector:

```bash
python scripts/detector_study.py seed --detector agrebi --variant absolute_norm --seed 20 --threads 2 --choices runs/mac/2026-12-23_detector_choices/choices.json --caches data/physbench/ais_2023_01_01_T64.npz data/physbench/ais_2023_01_02_T64.npz data/physbench/ais_2023_04_01_T64.npz data/physbench/ais_2023_07_15_T64.npz --test-caches data/physbench/ais_2023_10_01_strict_T64.npz --out runs/new/agrebi_seed20
```

`--detector` takes `multirocket`, `agrebi`, `omni` or `forest`, and `RUNS.md` lists the variants. MultiRocket-Hydra needs about 15 GB of memory. The thread count can change the scores of the Agrebi GRU by about 0.02, because that network starts to learn late.

## Limits of this release

- **Records and not every file of a run:** the release holds the merged record of each study. Apart from the time-course records of the matched tests, it leaves out the files of single seeds. It also leaves out the model weights and the window scores. The window scores hold vessel identifiers.
- **Changed from the working copy:** commit ids and local paths are removed, and the package has a new name. The code is the latest version of the study code, and some modules are cut down to the part that the paper uses.
- **Study log:** some descriptions name a study log, which is not part of this release. The appendix of the paper lists the conditions and readings that it fixed.
- **AI tools:** an AI assistant (Claude, Anthropic) wrote much of this code and ran the studies under the author's direction. The last appendix of the paper describes this use.
- **Side scripts:** the exploratory edge test, one untrained rule of the first benchmark and the count of rejected windows came from small scripts, which sit beside their records in `runs/mac/`. The curation record comes from `coves/physbench/windows.py` and `scripts/strict_new_vessels.py`.
- **Vessel identifiers:** the curated files that you build hold the public identifier of each vessel, because the splits need it. No record in this release holds one.

## Use of the spoof generator

The spoof shapes are simple and follow public attack models. We release them so that detectors can be tested against them.

## Cite

`CITATION.cff` holds the citation. The repository is at https://github.com/arunshar/coves, and errors can be reported there as issues.
