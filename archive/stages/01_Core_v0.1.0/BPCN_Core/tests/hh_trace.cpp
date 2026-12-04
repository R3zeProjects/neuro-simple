// A reduced HH subsystem for comparison with an independent SciPy solver.
#include "bpcn/neuron.hpp"
#include <iomanip>
#include <iostream>
int main(){
    using namespace bpcn;
    auto cfg=Config::pyramidal(Mode::Electrical);
    cfg.compartments.resize(1);cfg.edges.clear();cfg.output_compartment=0;
    cfg.max_step_ms=.00025;
    auto& ch=cfg.compartments[0].channels;
    ch.na=1.2;ch.k=.36;ch.leak_cl=.003;
    ch.nap=ch.a=ch.m=ch.ca=ch.hcn=ch.sk=ch.bk=ch.leak_na=ch.leak_k=0;
    ch.nak_max=ch.pmca_max=ch.ncx_max=ch.kcc_max=ch.nkcc_max=0;
    Neuron n(cfg);
    n.set_current(0,200.);
    std::cout<<"time_ms,v_mV\n"<<std::setprecision(14);
    for(int k=0;k<=200;k++){
        std::cout<<n.time_ms()<<','<<n.compartments()[0].voltage_mV<<'\n';
        if(k<200)n.advance(.1);
    }
}
