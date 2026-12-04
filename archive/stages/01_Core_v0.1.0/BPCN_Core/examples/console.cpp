#include "bpcn/neuron.hpp"
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
int main(int argc,char** argv){
    try{
        using namespace bpcn;
        Mode mode=Mode::Biological;
        if(argc>1){std::string_view m=argv[1];if(m=="r1")mode=Mode::Electrical;else if(m=="r2")mode=Mode::Electrochemical;else if(m!="r3")throw std::invalid_argument("usage: bpcn_demo [r1|r2|r3]");}
        Neuron cell(Config::pyramidal(mode));
        auto input=cell.add_synapse({.target=1,.fast_nS=3,.slow_nS=2});
        for(int i=10;i<80;i+=5)cell.schedule({input,double(i),10});
        std::cout<<"time_ms,soma_mV,ais_mV,Na_i_mM,K_i_mM,Ca_i_uM,ATP_mM,spikes\n"<<std::setprecision(9);
        for(int t=0;t<100;t++){
            cell.set_current(0,t>=10&&t<70?350.:0.);
            cell.advance(1);
            auto s=cell.compartments()[0];auto ions=s.intracellular_mM();auto spikes=cell.take_spikes();
            std::cout<<cell.time_ms()<<','<<s.voltage_mV<<','<<cell.compartments()[3].voltage_mV<<','<<ions[Na]<<','<<ions[K]<<','<<1000*ions[Ca]<<','<<s.atp_mM()<<','<<spikes.size()<<'\n';
        }
        auto d=cell.diagnostics();std::cerr<<"accepted="<<d.accepted_steps<<" rejected="<<d.rejected_steps<<" charge_error="<<d.max_charge_error_pA_ms<<" ATP_error="<<d.max_atp_ledger_error_amol<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
