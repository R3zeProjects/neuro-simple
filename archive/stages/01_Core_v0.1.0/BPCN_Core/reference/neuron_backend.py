"""Thin headless adapter around the existing NEURON simulator.

This module does NOT replace published MOD/HOC mechanisms. A caller supplies
cell sections produced by an existing, locally installed model. One global
NEURON simulation context per process. Units exposed here match the C++ core
(pA, nS, ms, mV); conversion to nA/uS occurs at the NEURON boundary.
Requires NEURON with Python support. No GUI is imported.
"""
from dataclasses import dataclass, field
import math


@dataclass
class Cell:
    sections: tuple
    source: object
    source_x: float
    spikes: object
    detector: object
    owner: object = None
    clamps: dict = field(default_factory=dict)
    cursor: int = 0


class Simulation:
    def __init__(self, dt_ms=0.025):
        from neuron import h
        if not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError("dt must be positive")
        self.h = h
        h.load_file("stdrun.hoc")
        self.dt_ms = dt_ms
        self.cells = []
        self.synapses = []
        self.connections = []
        self.initialized = False

    def _before_init(self):
        if self.initialized:
            raise RuntimeError("finish configuring the network before initialize()")

    def add_cell(self, sections, output_section, output_x=0.5, threshold_mV=-10., owner=None):
        self._before_init()
        sections = tuple(sections)
        if not sections or output_section not in sections or not 0 < output_x < 1:
            raise ValueError("invalid cell sections/output location")
        if not math.isfinite(threshold_mV):
            raise ValueError("invalid detection threshold")
        for cell in self.cells:
            if any(sec in cell.sections for sec in sections):
                raise ValueError("sections already registered")
        detector = self.h.NetCon(output_section(output_x)._ref_v, None, sec=output_section)
        detector.threshold = threshold_mV
        spikes = self.h.Vector()
        detector.record(spikes)
        self.cells.append(Cell(sections, output_section, output_x, spikes, detector, owner))
        return len(self.cells)-1

    def add_synapse(self, cell_id, section_index=0, x=0.5, inhibitory=False,
                    tau1_ms=0.3, tau2_ms=3., reversal_mV=None):
        """Existing built-in Exp2Syn for a simple reference synapse.

        To use a published NMDA/GABA/other mechanism, call register_synapse()
        with that model's already-created point process instead.
        """
        self._before_init()
        if not 0 < x < 1 or not 0 < tau1_ms < tau2_ms:
            raise ValueError("invalid synaptic location/time constants")
        sec = self.cells[cell_id].sections[section_index]
        syn = self.h.Exp2Syn(sec(x))
        syn.tau1, syn.tau2 = tau1_ms, tau2_ms
        syn.e = (-75. if inhibitory else 0.) if reversal_mV is None else reversal_mV
        return self.register_synapse(syn)

    def register_synapse(self, existing_point_process):
        self._before_init()
        self.synapses.append(existing_point_process)
        return len(self.synapses)-1

    def connect(self, source_id, synapse_id, weight_nS, delay_ms=1.):
        self._before_init()
        if not math.isfinite(weight_nS) or weight_nS < 0 or not math.isfinite(delay_ms) or delay_ms < 0:
            raise ValueError("invalid connection")
        cell = self.cells[source_id]
        nc = self.h.NetCon(cell.source(cell.source_x)._ref_v,
                          self.synapses[synapse_id], sec=cell.source)
        nc.threshold = cell.detector.threshold
        nc.delay = delay_ms
        nc.weight[0] = weight_nS/1000.  # only mechanisms whose weight[0] is uS
        self.connections.append(nc)
        return len(self.connections)-1

    def external_input(self, synapse_id, weight_nS):
        self._before_init()
        if not math.isfinite(weight_nS) or weight_nS < 0:
            raise ValueError("invalid weight")
        nc = self.h.NetCon(None, self.synapses[synapse_id])
        nc.weight[0] = weight_nS/1000.
        self.connections.append(nc)
        return len(self.connections)-1

    def schedule(self, input_id, time_ms):
        if not self.initialized or not math.isfinite(time_ms) or time_ms < self.h.t:
            raise ValueError("initialize first; event cannot be in the past")
        self.connections[input_id].event(time_ms)

    def set_current(self, cell_id, current_pA, section_index=0, x=0.5):
        if not math.isfinite(current_pA) or not 0 < x < 1:
            raise ValueError("invalid current/location")
        cell = self.cells[cell_id]
        key = section_index, x
        if key not in cell.clamps:
            self._before_init()
            clamp = self.h.IClamp(cell.sections[section_index](x))
            clamp.delay, clamp.dur = 0., 1e9
            cell.clamps[key] = clamp
        cell.clamps[key].amp = current_pA/1000.

    def initialize(self, v_mV=-70., temperature_C=37.):
        self._before_init()
        self.h.cvode_active(0)
        self.h.dt = self.dt_ms
        self.h.celsius = temperature_C
        self.h.finitialize(v_mV)
        self.initialized = True

    def advance(self, duration_ms):
        if not self.initialized or not math.isfinite(duration_ms) or duration_ms < 0:
            raise ValueError("invalid simulation duration")
        n = round(duration_ms/self.dt_ms)
        if not math.isclose(n*self.dt_ms, duration_ms, abs_tol=1e-9, rel_tol=0.):
            raise ValueError("duration must be a multiple of dt")
        for _ in range(n):
            self.h.fadvance()

    def snapshot(self, cell_id):
        """Read available section-centre states; absent ion mechanisms -> None."""
        result = []
        for sec in self.cells[cell_id].sections:
            seg = sec(0.5)
            result.append({"section": sec.name(), "v_mV": float(seg.v),
                           **{name: float(getattr(seg, name)) if hasattr(seg, name) else None
                              for name in ("nai", "nao", "ki", "ko", "cli", "clo", "cai", "cao")}})
        return result

    def take_spikes(self, cell_id):
        c = self.cells[cell_id]
        result = [float(c.spikes[i]) for i in range(c.cursor, len(c.spikes))]
        c.cursor = len(c.spikes)
        return result
