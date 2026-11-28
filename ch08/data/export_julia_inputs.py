"""Export three Python-generated inputs so the Julia Labs of Ch.8 use exactly the same data as the Python Labs.

Writes  data/82_mcts_networks.json        (Lab 8.6: the 100 solvable reaction networks)
        data/splits/mlip_i6.csv, mlip_i10.csv   (Lab 8.10: the 600 K and 1000 K test frames)
        data/86_test_sets.npz             (Lab 8.16: the test landscapes, their global maxima and start points)

These inputs come from NumPy random streams, which Julia cannot reproduce.  Without the files the Julia
Labs (julia/lab_8_6.jl, lab_8_10.jl, lab_8_16.jl) draw their own with Julia's RNG, and their numbers then
agree with the Python output only statistically.  The reference outputs julia/lab_8_6.out, lab_8_10.out
and lab_8_16.out in this repository were produced that way (without these files).
Run once, from any folder:  python export_julia_inputs.py   (about a minute, mostly imports)."""
import os, sys, json, importlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))          # ch08/data
LABS = os.path.join(HERE, "..", "labs")
S = os.path.join(HERE, "splits"); os.makedirs(S, exist_ok=True)
sys.path.insert(0, LABS); os.chdir(LABS)                   # the lab modules use paths relative to labs/


def save(name, idx):
    pd.DataFrame({"idx": np.asarray(idx)}).to_csv(os.path.join(S, name), index=False)


# Lab 8.6: 100 solvable reaction networks
m = importlib.import_module("82_mcts"); out = []
for s in range(400):
    net = m.make_network(s)
    if m.dp_best(net)[0] > 0:
        out.append(dict(seed=s, lev=net["lev"].tolist(), buyable=net["buyable"].tolist(),
                        rxns={str(k): [[y, pre] for y, pre in v] for k, v in dict(net["rxns"]).items()}))
    if len(out) == 100: break
json.dump(out, open(os.path.join(HERE, "82_mcts_networks.json"), "w"))

# Lab 8.10: test-frame indices (0-based; read_idx8() adds 1)
save("mlip_i6.csv", np.sort(np.random.default_rng(1).choice(3000, 500, replace=False)))
save("mlip_i10.csv", np.sort(np.random.default_rng(2).choice(1000, 500, replace=False)))

# Lab 8.16: test landscapes and their global maxima
d = importlib.import_module("86_dro"); z = {}
for tag, K, c in (("id", 6, 0.3), ("rugged", 12, 0.15), ("noisy", 6, 0.3)):
    rng = np.random.default_rng(99); G = d.sample_gmm(150, rng, K=K, c=c)
    z.update({f"{tag}_{k}": v for k, v in G.items()})
    z[f"{tag}_Fs"] = d.global_max(G); z[f"{tag}_x0"] = d.x0_batch(150, rng)
np.savez(os.path.join(HERE, "86_test_sets.npz"), **z)
print("wrote 82_mcts_networks.json, 86_test_sets.npz and splits/mlip_i6.csv, mlip_i10.csv to", HERE)
