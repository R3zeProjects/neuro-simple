#include "bpcn/neuron.hpp"
#include <iostream>
int main(){
    using namespace bpcn;
    Network network(0.05);
    auto cfg=Config::pyramidal(Mode::Biological);
    const auto a=network.add(Neuron(cfg));
    cfg.seed=98;
    const auto b=network.add(Neuron(cfg));
    network.connect(a,b,{.target=1,.receptor=Receptor::Glutamate,.fast_nS=12,.slow_nS=6},1.0);
    network.neuron(a).set_current(0,400);
    std::cout<<"time_ms,cell_A_soma_mV,cell_B_soma_mV,cell_B_received_events\n";
    for(int i=0;i<60;i++){
        network.advance_ticks(20);
        std::cout<<network.time_ms()<<','<<network.neuron(a).compartments()[0].voltage_mV<<','
                 <<network.neuron(b).compartments()[0].voltage_mV<<','<<network.neuron(b).synapses()[0].events<<'\n';
    }
}
