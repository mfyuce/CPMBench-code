# CPMBench code (revision R1)

Generator, injector, realism layers, features, detectors and evaluation scripts for the CPMBench data. Code comments are partly in Turkish.

| Path | What |
|---|---|
| `scripts/cp_scenario_gen.py`, `cpm_encoder.py`, `carla_docker/` | CARLA 0.9.15 scenario generation (needs CARLA) |
| `scripts/inject_offline.py`, `attack_injector.py` | offline attack injection into stored clean streams; needs the ground truth in a directory `truth` next to the clean streams |
| `scripts/realism_layers.py` | perception errors and message generation rules |
| `scripts/feature_extractor.py`, `world_frame.py`, `rx_graph.py` | receiver-side matching, features, graphs |
| `scripts/gnn_models.py`, `e9_tune.py`, `train_eval.py` | detectors, tuning, evaluation |
| `scripts/asn1_cpm.py`, `third_party/etsi_asn1/` | ETSI TS 103 324 v2.1.1 UPER round trip |
| `scripts/isinma_probe.py` | control without the history before the attack (Supplement Section S-IV) |
| `scripts/mk_onset.py`, `onset_ozet.py` | variant with random attack starts and its scoring (Supplement Section S-IV) |
| `scripts/hizalama_ozet.py` | scoring of the start-alignment controls; `CPM_GNN_WINDOW=all` averages all ten ticks of a window, `CPM_ACC_RESID=signed` uses the signed acceleration residual (default `abs`, as in the paper) |
| `scripts/kasaba_bootstrap.py` | scenario bootstrap for the held-out towns |
| `scripts/yogunluk_bolme.py` | split balance and F1 by object density |
| `results_r1/e9*/secim.json` | selected detector configurations |
| `data/ref5_v3/` | latest version of our earlier data set, for the cross-dataset test |
| `sensor/scripts/` | separate code version for the sensor data (Supplement Section S-X): scene generation, sensor model, conditions, training, bootstrap |

Install: `pip install -r requirements_ml.txt` (Python 3.10). Tests: `python -m pytest tests` (no CARLA, CPU only; tests that need local files are skipped).
Data, result tables and the commands that reproduce them: <https://doi.org/10.5281/zenodo.25521542>. The two script folders share file names but are different versions; run each from its own folder. License: MIT.
