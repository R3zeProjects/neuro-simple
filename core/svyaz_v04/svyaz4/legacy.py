from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def load_structured(seed=11,native=True):
    """Previous categorical 4-address / ACC pathway. Uses original weights, no retraining."""
    from operator_train import load_final
    return load_final(seed,native=native,compact=True,fused=True)

def load_continuous(seed=11,native=False):
    """Full 16x32 dual association core, not the four-address categorical shortcut.
    Caller must supply the documented continuous feature adapter and event protocol.
    """
    import torch
    from smoke import load
    from svyaz import merge_from
    from native_merge import MergePlan,NativeMerge
    m=load(seed);core=m.block.core;merge_from(core,True)
    m.load_state_dict(torch.load(ROOT/'checkpoints'/f'svyaz_{seed}.pt',map_location='cpu',weights_only=True))
    # Bring forward ACC improvements from v0.2, keeping all other inherited weights.
    sd=torch.load(ROOT/'checkpoints'/f'operator_{seed}.pt',weights_only=True)
    core.cells[1].load_state_dict(sd['cell']) if 'cell' in sd else None
    if native:
        core.native_plan=MergePlan(core,5,1,16);core.__class__=NativeMerge
    return core.eval()
