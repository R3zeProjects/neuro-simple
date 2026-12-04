# Existing scientific implementations: optional reference backend

The main C++23 library is a new reduced integration of established mathematical
mechanisms, **not** a redistribution or validated port of published human-cell
source code. This directory provides an adapter that calls the real NEURON
simulator and already-created cell mechanisms without reimplementing them.
NEURON, AllenSDK, published model assets and NMODL compiler are not bundled.
They could not be installed or executed in the offline delivery environment.
Only Python syntax compilation was performed on the adapter.

## Human-specific model sources

- Eyal et al. (2018), human L2/3 pyramidal cells: https://modeldb.science/238347
- Gidon et al. (2020), dendritic calcium events: https://github.com/ModelDBRepository/254217
- Rich et al. (2021), human L5 model: https://github.com/ModelDBRepository/266984
- Allen all-active human cell models (Mosher, Wei et al. 2020):
  https://github.com/AllenInstitute/Human_all_active_models_EAP
- Allen Cell Types: https://celltypes.brain-map.org/
- NEURON: https://www.neuronsimulator.org/
- RxD: https://www.neuronsimulator.org/en/latest/progref/modelspec/programmatic/rxd.html
- edNEG model: https://github.com/CINPLA/edNEGmodel (separate electrodiffusion model,
  not integrated; see its license, dependencies and reproduction instructions).

Review individual licenses. Download the original models from their maintainers;
use the original model-specific environment/version. Do not mix incompatible MOD
mechanisms in one process. No third-party model files are redistributed here.

## Run the Allen model (Linux/WSL recommended)

Use a Python environment supported by your downloaded model, AllenSDK and NEURON.
Install the dependencies per their documentation. The model directory must include
manifest.json, fit parameters, morphology, modfiles and all required HOC files.
Select a *human* model; not every record in Allen Cell Types is human.

```
cd /path/to/downloaded_model
nrnivmodl modfiles
python /path/to/BPCN_Core/reference/allen_single.py manifest.json \
  --v-init -70 --temperature 37 --pA 200 --duration 100 --output trace.csv
```

The initial voltage and temperature above are illustrative. Use the original
model's documented values for replication. The Allen SDK calls follow its
public `load_description`, `create_utils`, `generate_morphology` and
`load_cell_parameters` APIs. Older SDKs may need their pinned dependencies.

## Register published cell templates directly

Create a cell from the original HOC/Python factory (no GUI or automatic run),
compile/load its .mod files once, keep its owning object alive, then:

```python
from neuron_backend import Simulation
sim = Simulation(0.025)
# cell_a and cell_b are objects from the original published model factory.
# adapt the section list and output section to that factory's actual API.
a = sim.add_cell(sections_a, axon_a, owner=cell_a)
b = sim.add_cell(sections_b, axon_b, owner=cell_b)
syn = sim.add_synapse(b, section_index=0)
sim.connect(a, syn, weight_nS=1.5, delay_ms=1.0)
sim.set_current(a, 200.)
sim.initialize(v_mV=-70., temperature_C=37.)
sim.advance(100.)
print(sim.take_spikes(a), sim.snapshot(b))
```

`add_synapse` uses NEURON's existing Exp2Syn (not a full NMDA or GABA-B mechanism).
To reuse a published receptor mechanism, register its existing point process
with `register_synapse`. `connect` assumes that weight[0] is conductance in uS;
for another convention, construct a native NetCon with the original model's
units and use the original mechanism API. The adapter does not automatically
attach RxD to existing calcium mechanisms: double-counted fluxes are unsafe for
model validity. A fully coupled reference backend requires a joint, reviewed
reaction/transport specification. Run one Simulation per process; NEURON time
and sections are process-global. No C++ <-> NEURON co-simulation is implemented.
