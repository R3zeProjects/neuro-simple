#include "bpcn/neuron.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace bpcn;
void check(bool condition,const char* reason){if(!condition)throw std::runtime_error(reason);}
void balance(const Neuron& n){auto d=n.diagnostics();if(d.ion_balance_active){for(double err:d.mass_error_amol)check(std::abs(err)<1e-5,"ion mass balance");check(d.max_charge_error_pA_ms<.01,"charge balance");}if(d.energy_balance_active){check(d.max_adenylate_error_amol<1e-6,"adenylate balance");check(d.max_atp_ledger_error_amol<1e-6,"ATP ledger balance");}}
int main(){try{
    for(auto mode:{Mode::Electrical,Mode::Electrochemical,Mode::Biological}){
        Neuron n(Config::pyramidal(mode));auto id=n.add_synapse({.target=1});n.schedule({id,2,10});n.set_current(0,350);n.advance(40);
        check(n.time_ms()==40,"exact time");check(n.synapses()[id].events==1,"event delivery");
        check(n.synapses()[id].released>0,"release");check(!n.take_spikes().empty(),"depolarizing drive must evoke spike");
        for(auto& s:n.compartments()){check(std::isfinite(s.voltage_mV),"voltage finite");for(auto x:s.inside)check(x>0,"positive ion amounts");check(s.atp>=0,"ATP nonnegative");}
        balance(n);auto d=n.diagnostics();check(d.ion_balance_active==(mode!=Mode::Electrical),"ion mode");check(d.energy_balance_active==(mode==Mode::Biological),"energy mode");
        if(mode==Mode::Electrical)check(n.compartments()[0].intracellular_mM()[Na]==15.,"fixed concentration mode");
    }
    std::cout<<"PASS three modes, spike, positivity, ledgers\n";
    {Neuron n;auto id=n.add_synapse({});n.schedule({id,0,0});n.schedule({id,1,10});n.advance(0);check(n.synapses()[id].events==1&&n.synapses()[id].released==0,"zero calcium release");n.advance(1);check(n.synapses()[id].events==2,"endpoint event");bool threw=false;try{n.schedule({id,.5,10});}catch(const std::invalid_argument&){threw=true;}check(threw,"past event rejected");}
    std::cout<<"PASS event timing and invalid input\n";
    {auto c=Config::pyramidal();c.stochastic_release=true;Neuron a(c),b(c);auto i=a.add_synapse({}),j=b.add_synapse({});for(int k=0;k<10;k++){a.schedule({i,double(k),10});b.schedule({j,double(k),10});}a.advance(10);b.advance(10);check(a.synapses()[i].released==b.synapses()[j].released,"seed reproducibility");check(a.compartments()[0].voltage_mV==b.compartments()[0].voltage_mV,"reproducible state");}
    std::cout<<"PASS stochastic reproducibility\n";
    {Network net(.05);auto a=net.add(Neuron(Config::pyramidal(Mode::Electrical)));auto b=net.add(Neuron(Config::pyramidal(Mode::Electrical)));net.connect(a,b,{.target=0,.fast_nS=20,.slow_nS=10},1);net.neuron(a).set_current(0,400);net.advance_ticks(1000);check(net.neuron(b).synapses()[0].events>0,"network spike forwarding");check(std::abs(net.time_ms()-50)<1e-9,"network time");}
    std::cout<<"PASS network coupling\n";
    {Environment e;e.bath_tau_ms=std::numeric_limits<double>::infinity();Neuron n(Config::pyramidal(),e);n.set_current(0,400);n.advance(50);balance(n);for(auto& s:n.compartments())for(auto x:s.bath_exchange)check(x==0,"closed bath");}
    std::cout<<"PASS closed reservoir conservation\n";
    {auto c=Config::pyramidal();c.max_step_ms=.01;Neuron a(c);c.max_step_ms=.005;Neuron b(c);a.set_current(0,300);b.set_current(0,300);a.advance(20);b.advance(20);auto x=a.take_spikes(),y=b.take_spikes();check(!x.empty()&&x.size()==y.size(),"step-halving spike count");check(std::abs(x.front().time_ms-y.front().time_ms)<.5,"step-halving first spike timing");check(std::abs(a.compartments()[0].voltage_mV-b.compartments()[0].voltage_mV)<5,"step-halving final voltage");std::cout<<"step-halving: first spike difference="<<std::abs(x.front().time_ms-y.front().time_ms)<<" ms\n";}
    std::cout<<"PASS limited convergence smoke check\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}}
