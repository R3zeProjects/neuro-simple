# BPCN Core v0.1.0

Headless C++23 research kernel for a reduced biological neuron and networks.
No GUI. No external dependencies for the native library. Not an experimentally
calibrated whole-human-neuron simulator. Existing NEURON/Allen scientific model
reuse is provided as a separate optional Python adapter; its execution requires
local installation of published assets and dependencies. See `reference/`.

## Build and test

CMake >= 3.21 and a C++23-capable compiler. Tested with GCC 14.2 on Linux.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Linux / single-config generators:

```sh
./build/bpcn_demo r1 > electrical.csv
./build/bpcn_demo r2 > electrochemical.csv
./build/bpcn_demo r3 > biological.csv
./build/bpcn_network > network.csv
```

Windows with Visual Studio generator: executables normally reside in
`build/Release/`; run `build/Release/bpcn_demo.exe r3` from the terminal.
Windows build was not executed in the delivery environment.

Optional independent numerical comparison (Python, NumPy, SciPy):

```sh
python tests/compare_scipy.py build/bpcn_hh_trace
```

## Embed into your own C++ project

```cmake
add_subdirectory(path/to/BPCN_Core)
target_link_libraries(your_target PRIVATE bpcn)
```

```cpp
#include <bpcn/neuron.hpp>
using namespace bpcn;

Neuron cell(Config::pyramidal(Mode::Biological));
const auto syn = cell.add_synapse({.target=1,.fast_nS=2.,.slow_nS=1.});
cell.schedule({syn, 5., 10.}); // synapse, absolute ms, presynaptic Ca uM
cell.set_current(0, 300.); // soma, pA
cell.advance(20.); // relative ms
const auto soma = cell.compartments()[0];
const auto ions = soma.intracellular_mM();
const auto spikes = cell.take_spikes();
const auto diag = cell.diagnostics();
```

Network:

```cpp
Network net(0.05);
const auto a = net.add(Neuron(Config::pyramidal(Mode::Biological)));
const auto b = net.add(Neuron(Config::pyramidal(Mode::Biological)));
net.connect(a,b,{.target=1,.fast_nS=12.,.slow_nS=6.},1.);
net.neuron(a).set_current(0,400.);
net.advance_ticks(1000); // 50 ms
```

Mode and configuration are fixed per instance. Event timing is absolute;
advance takes a duration. Connection delay must be >= network tick. A neuron
owned by Network must not be advanced independently. To integrate with another
scheduler use Neuron directly, consume output spikes and deliver events with
explicit delay. Each C++ Neuron owns its own state; no GUI is required.

## Files

- `include/bpcn/neuron.hpp`: public C++ API, config, state and diagnostics.
- `src/neuron.cpp`: implementation, including reference scheduler.
- `docs/MODEL.md`: complete equations of implemented kernel, units, mode
  semantics, and explicit mathematical contracts for missing extensions.
- `examples/`: console CSV and multi-neuron examples.
- `tests/`: native test suite and independent SciPy cross-check.
- `reference/`: adapter for existing NEURON/Allen models; optional, unverified.
- `results/`: actual outputs and test logs from delivery environment.

## Important constraints

The six-compartment default is a coarse synthetic geometry and its parameters
are not fitted to one human neuron. R3 is a reduced biological approximation:
not full molecular chemistry, genes, organelles, morphology, mechanics, glia,
vascular metabolism, shared ECS or thermodynamic energy conservation. The
mathematical spec distinguishes implemented and proposed equations. Numerical
checks establish limited algorithmic behavior only. Published models and their
licenses must be acquired separately. Do not use for medical decisions.
