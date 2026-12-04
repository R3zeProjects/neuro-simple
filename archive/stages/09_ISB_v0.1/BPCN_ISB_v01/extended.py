"""Additional control series with equal data/updates and similar allocated parameters."""
import torch
from isb import Model, SimpleState
import run

class ExtendedModel(Model):
    def __init__(self,mode,seed):
        if mode=='full64':
            super().__init__('full',seed,d=64);self.mode=mode
        elif mode=='gru256':
            super().__init__('window',seed);self.mode=mode
            st=torch.random.get_rng_state();probe=Model('A256',seed);target=probe.size()['allocated']-self.size()['allocated'];del probe;torch.random.set_rng_state(st)
            self.width=min(range(4,513),key=lambda w:abs(3*w*(56+w+2)+32*w+32-target));self.blocks['3']=SimpleState(32,'gru',self.width)
        else:super().__init__(mode,seed)
run.Model=ExtendedModel
run.MODES=['A256','gru256','full64']
if __name__=='__main__':run.main()
