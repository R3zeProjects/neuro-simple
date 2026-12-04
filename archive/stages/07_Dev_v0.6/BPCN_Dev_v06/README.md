# BPCN-Dev v0.6

Research prototype: task-routed BPCN with learned adaptive compute operators (ACC) and a hybrid using PyTorch GRUCell within the FPN bank. Existing v0.5 modules copied unchanged; no change to original project directories. CPU Python/PyTorch benchmark, not the full C++23 biophysical neuron.

Run:

```
python -m pip install torch numpy scikit-learn
python compute.py --out results_aux.json
python report.py
```

See REPORT.md for complete experimental design, results and limitations. `--alpha 0` disables the intermediate training labels; it is an optional untested comparison. The task-specific markers and output routing are design priors, not spontaneously learned functions. No trained model weights are included; results can be reproduced by training from the specified seeds.
