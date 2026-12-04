from experiment import *
from address_core import *
from native_address import *
@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    for seed in (11,22):
        for route in ('query','all'):
            m=load(seed);c=m.block.core;merge_from(c,False);address_from(c,route)
            x,y=make_case(3,611111+seed,96,4);p,s,_=m(x);plan=AddressPlan(c,5,1,16);c.native_plan=plan;c.__class__=NativeAddress;q,t,_=m(x);print('equivalence',seed,route,float((p-q).abs().max()),flush=True)
            for T,w,g,st in ((24,0,0,False),(96,0,0,False),(4096,0,0,False),(1024,1,0,False),(1024,64,0,False),(1024,64,256,False),(1024,64,0,True)):
                x,y=make_case(32,611111+seed,T,w,g,st);print(seed,route,T,w,g,st,assess(m,x,y),flush=True)
            plan.close()
if __name__=='__main__':main()
