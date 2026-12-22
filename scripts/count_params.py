"""Count parameters of the CPMBench detectors by instantiating them (CPU only, no training, no data).

Run:  CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/cpmbench/bin/python scripts/count_params.py
Neural counts use the constructor arguments train_eval.py / e9_tune.py pass.
Tree counts come from best_iter recorded in results_r1/e10/{lgbm,xgb}*/s*/tNN.json for the trial in secim.json.
"""
import json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from gnn_models import (EvolveGCNModel, TGNModel, EvolveGCNHImprovedModel,
                        LocalTemporalPreservingGNNModel, EDGE_FEATURE_DIM)

R = os.path.expanduser("~/cpmbench_r1/results_r1/e10")
npar = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
out = {}
for fd in (28, 20):
    out[f"EvolveGCN-O hidden64 in={fd}"] = npar(EvolveGCNModel(fd, hidden=64))
    out[f"TGN mem64/hid64 in={fd}"] = npar(TGNModel(fd, memory_dim=64, hidden=64))
    out[f"EvolveGCN-H-Improved N=8 rec16 in={fd}"] = npar(EvolveGCNHImprovedModel(fd, 8, recurrent_dim=16))
    out[f"LP-GNN default hidden16 in={fd}"] = npar(LocalTemporalPreservingGNNModel(fd, recurrent_dim=16, edge_dim=EDGE_FEATURE_DIM))
out["EvolveGCN-H-Improved N=60 rec16 in=28 (N-independence check)"] = npar(EvolveGCNHImprovedModel(28, 60, recurrent_dim=16))
for v in ("gru_only", "gat_only"):
    out[f"LP-GNN {v} hidden16 in=28"] = npar(LocalTemporalPreservingGNNModel(28, recurrent_dim=16, edge_dim=4, variant=v))
def tuned_lp(root, tag, logged_of):
    sel = json.load(open(f"{root}/secim.json"))["secim"]
    for k, v in sel.items():
        if not k.startswith("lp_s"):
            continue
        c = v["config"]
        m = LocalTemporalPreservingGNNModel(28, recurrent_dim=c["hidden"], edge_dim=4, dropout=c["dropout"], heads=c["heads"],
                                            gat_layers=c["gat_layers"], conv=c.get("conv", "gatv2"))
        out[f"{tag} tuned LP-GNN {k} (hidden {c['hidden']}, layers {c['gat_layers']}, heads {c['heads']}, {c.get('conv', 'gatv2')}); logged={logged_of(k, v)}"] = npar(m)

E9 = os.path.expanduser("~/cpmbench_r1/results_r1/e9_t3fix")   # selection used for the paper's tuned rows (v3_t3fix)
tuned_lp(E9, "E9", lambda k, v: json.load(open(f"{E9}/sel/s{k.split('_s')[1]}/lp.json")).get("n_params"))
tuned_lp(R, "E10", lambda k, v: json.load(open(f"{R}/lp/s{k.split('_s')[1]}/t{v['trial']:02d}.json")).get("n_params"))
for k, val in out.items():
    print(f"{val:>14,}  {k}")

# TabNet with train_eval.py defaults, input = 112 tabular unit features (see main_plaus_s42.log)
try:
    from pytorch_tabnet.tab_network import TabNet
    for d in (112,):
        net = TabNet(d, 2, n_d=32, n_a=32, n_steps=4, gamma=1.3, n_independent=2, n_shared=2,
                     virtual_batch_size=256, momentum=0.02, mask_type="sparsemax",
                     group_attention_matrix=torch.eye(d))
        print(f"{npar(net):>14,}  TabNet n_d=n_a=32, steps 4, indep 2, shared 2, input {d}")
except Exception as e:
    print("TabNet not importable:", e)

print("\nTree ensembles: root family seed trial best_iter(=trees kept) num_leaves|max_depth")
for tag, root, trial_json in (("E9", E9, lambda r, f, sd, v: f"{r}/sel/s{sd}/{f}.json"),
                              ("E10", R, lambda r, f, sd, v: f"{r}/{f}/s{sd}/t{v['trial']:02d}.json")):
    sel = json.load(open(f"{root}/secim.json"))["secim"]
    for fam in ("lgbm", "lgbm_nbr", "xgb", "xgb_nbr"):
        for seed in (42, 43, 44, 45, 46):
            v = sel[f"{fam}_s{seed}"]
            j = json.load(open(trial_json(root, fam, seed, v)))
            c = v["config"]
            print(tag, fam, seed, v["trial"], j.get("best_iter"), c.get("num_leaves", ("max_depth", c.get("max_depth"))))
print("Defaults in train_eval.py: RF n_estimators=300 (sklearn default max_depth=None); LGBM num_leaves=63, <=500 rounds ES 30; "
      "XGB max_depth=6, <=500 rounds ES 30. Mean leaves/tree is not recorded anywhere.")
