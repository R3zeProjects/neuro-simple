"""Load a real downloaded Allen model through the existing AllenSDK loader.

Run from the downloaded model directory after compiling its modfiles.
This is a one-cell reference experiment, not an R3 simulation.
The manifest must refer to a verified human cell if human calibration is desired.
"""
import argparse
import csv
import os
from pathlib import Path
from neuron_backend import Simulation


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--pA", type=float, default=200.)
    p.add_argument("--duration", type=int, default=100)
    p.add_argument("--temperature", type=float, required=True)
    p.add_argument("--v-init", type=float, required=True)
    p.add_argument("--output", type=Path, default=Path("allen_trace.csv"))
    a = p.parse_args()
    from allensdk.model.biophysical.runner import load_description
    from allensdk.model.biophysical.utils import create_utils
    from neuron import h, load_mechanisms
    manifest = a.manifest.resolve()
    out = a.output.resolve()
    os.chdir(manifest.parent)
    # NEURON can already have loaded the local compiled mechanisms on import.
    load_mechanisms(str(manifest.parent))
    if list(h.allsec()):
        raise RuntimeError("run in a clean NEURON process")
    description = load_description(str(manifest))
    utils = create_utils(description)
    if utils is None:
        raise RuntimeError("unknown Allen biophysical model type")
    utils.generate_morphology(description.manifest.get_path("MORPHOLOGY").encode("ascii"))
    utils.load_cell_parameters()
    sections = tuple(h.allsec())
    soma = next((s for s in sections if s.name().split(".")[-1].startswith("soma")), None)
    if soma is None:
        raise RuntimeError("cannot identify soma; use the generic adapter explicitly")
    sections = (soma,) + tuple(s for s in sections if s != soma)
    sim = Simulation(0.025)
    cell = sim.add_cell(sections, soma, owner=utils)
    sim.set_current(cell, 0.)
    sim.initialize(a.v_init, a.temperature)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_ms", "soma_mV", "spikes"])
        for t in range(a.duration):
            sim.set_current(cell, a.pA if 10 <= t < a.duration-10 else 0.)
            sim.advance(1.)
            w.writerow([h.t, soma(0.5).v, len(sim.take_spikes(cell))])
    print(out)


if __name__ == "__main__":
    main()
