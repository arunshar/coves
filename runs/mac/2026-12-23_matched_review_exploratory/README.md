# Exploratory checks of the matched study

These checks of `runs/mac/2026-12-23_matched` were not planned. They use seeds 20 to 22 only. Every value is an AUC on the strict test set, one per seed, under the key `group|shape|budget|detector_arm`.

- `cnn4.json`: pairs that agree within a factor of 1.25 in peak added speed, mean added speed, largest shift and last shift (`CM4` smooth, `BM4` steps), with trees, logistic regression and CNN.
- `cnnc2.json`: the control for `cnn4.json`. It uses almost the same windows and matches only peak and largest shift (`CM2`, `BM2`).
- `cnn.json` and `gru.json`: a one-sided step (`ST`) against the same step with a raised-cosine edge over 40% of the window (`RA`).
- Commands: run `pool.py 20 21 22` first. Then `arms_net.py cnn 20,21,22 cnn.json edge` and `arms_net.py gru 20,21,22 gru.json edge` make the edge test, `arms_net.py cnn 20,21,22 cnn4.json four` makes `cnn4.json`, and `arms_c2.py cnn 20,21,22 cnnc2.json four` makes `cnnc2.json`.
- `pool.py`, `arms_net.py`, `arms_c2.py`: the scripts, kept as they ran. Set `TMPDIR` and make the folders `matched_check` and `matched_check/rev` in it.
