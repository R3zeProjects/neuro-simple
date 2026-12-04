#include "bpcn/neuron.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace bpcn {
namespace {
constexpr double eps=1e-12;
constexpr double rt_f=0.08617333262; // mV/K
constexpr double pi=std::numbers::pi_v<double>;
bool finite(double x){return std::isfinite(x);}
bool positive(double x){return finite(x)&&x>0;}
bool nonnegative(double x){return finite(x)&&x>=0;}
void require(bool ok,const char* message){if(!ok)throw std::invalid_argument(message);}
double logistic(double x){return 1/(1+std::exp(-std::clamp(x,-700.,700.)));}
double hill(double x,double k,double n){if(x<=0)return 0;return logistic(n*std::log(x/k));}
double relax(double x,double target,double dt,double tau){return target+(x-target)*std::exp(-dt/tau);}
double trap(double x,double k){const double y=x/k;return std::abs(y)<1e-6?k*(1+y/2+y*y/12):x/(-std::expm1(-y));}
double gate(double x,double a,double b,double dt,double q){return relax(x,a/(a+b),dt,1/((a+b)*q));}
Gates update_gates(Gates g,double v,double dt,double T){
    const double q=std::pow(2.3,(T-310.15)/10.);
    // Classical HH rate shapes, shifted only by the conventional absolute-voltage convention.
    // Reference temperature and extra gates are illustrative, not fitted human channel kinetics.
    g.m=gate(g.m,0.1*trap(v+40,10),4*std::exp(-(v+65)/18),dt,q);
    g.h=gate(g.h,0.07*std::exp(-(v+65)/20),logistic((v+35)/10),dt,q);
    g.n=gate(g.n,0.01*trap(v+55,10),0.125*std::exp(-(v+65)/80),dt,q);
    g.p=relax(g.p,logistic((v+52)/5),dt,4/q);
    g.a=relax(g.a,logistic((v+50)/7),dt,2/q);
    g.b=relax(g.b,logistic(-(v+75)/7),dt,25/q);
    g.q=relax(g.q,logistic((v+35)/10),dt,80/q);
    g.ca=relax(g.ca,logistic((v+22)/7),dt,2/q);
    g.hcn=relax(g.hcn,logistic(-(v+82)/8),dt,100/q);
    return g;
}
double reversal(double in,double out,int z,double T){return rt_f*T/z*std::log(out/in);}
Ions concentration(const Ions& a,double volume){Ions c{};for(std::size_t i=0;i<4;i++)c[i]=a[i]/volume;return c;}
double calcium_total(const CompartmentState& s){return s.ca_bound+s.ca_er+s.ca_mito;}
double ion_charge(const CompartmentState& s){double a=0;for(std::size_t i=0;i<4;i++)a+=valence[i]*s.inside[i];return faraday*(a+2*calcium_total(s));}
void check_environment(const Environment& e){
    for(auto x:e.bath_mM)require(positive(x),"bath concentrations must be positive");
    require(finite(e.temperature_K)&&e.temperature_K>=280&&e.temperature_K<=330,"temperature outside supported interval [280,330] K");
    require(nonnegative(e.glucose_mM)&&nonnegative(e.oxygen_mM)&&finite(e.ph)&&e.ph>=5&&e.ph<=9,"invalid environment");
    for(auto x:{e.dopamine,e.acetylcholine,e.serotonin,e.noradrenaline})require(nonnegative(x)&&x<=1,"modulator must be in [0,1]");
    require(positive(e.bath_tau_ms)||e.bath_tau_ms==std::numeric_limits<double>::infinity(),"invalid bath tau");
}
void check_synapse(const SynapseConfig& s,std::size_t n){
    require(s.target<n,"invalid synapse target");
    require(s.receptor==Receptor::Glutamate||s.receptor==Receptor::GABA,"invalid receptor");
    require(nonnegative(s.fast_nS)&&nonnegative(s.slow_nS)&&nonnegative(s.release_probability)&&s.release_probability<=1,"invalid synaptic parameters");
    require(positive(s.vesicles)&&s.vesicles<=100000&&std::floor(s.vesicles)==s.vesicles,"vesicles must be a positive integer");
    require(positive(s.recovery_ms)&&positive(s.facilitation_ms)&&positive(s.transmitter_tau_ms),"invalid synaptic time constant");
}
}
Ions CompartmentState::intracellular_mM() const{return concentration(inside,volume_um3);}
Ions CompartmentState::extracellular_mM() const{return concentration(outside,ecs_volume_um3);}

Config Config::pyramidal(Mode mode){
    Config c;c.mode=mode;
    auto region=[&](Region r,double L,double radius,double cm,double na,double k){
        CompartmentConfig p;p.region=r;p.length_um=L;p.radius_um=radius;p.cm_density=cm;p.channels.na=na;p.channels.k=k;return p;};
    c.compartments={region(Region::Soma,20,10,.01,.6,.18),
                    region(Region::Dendrite,100,1,.01,.10,.08),
                    region(Region::Dendrite,100,.8,.01,.08,.08),
                    region(Region::AIS,30,.6,.01,1.8,.45),
                    region(Region::Axon,100,.5,.006,.9,.28),
                    region(Region::Terminal,5,1,.01,.6,.18)};
    // Coarse effective couplings, not a reconstruction of a measured neuron.
    c.edges={{0,1,.15},{1,2,.07},{0,3,.16},{3,4,.09},{4,5,.06}};
    c.output_compartment=3;return c;
}

bool Neuron::Later::operator()(const Queued& a,const Queued& b)const noexcept{
    return a.event.time_ms==b.event.time_ms?a.order>b.order:a.event.time_ms>b.event.time_ms;
}
Neuron::Neuron(Config config,Environment environment):config_(std::move(config)),environment_(environment),rng_(config_.seed){
    validate();state_.reserve(config_.compartments.size());
    for(const auto& p:config_.compartments){
        CompartmentState s;
        s.volume_um3=pi*p.radius_um*p.radius_um*p.length_um;
        s.area_um2=2*pi*p.radius_um*p.length_um*p.area_factor;
        s.ecs_volume_um3=s.volume_um3*config_.ecs_ratio;
        s.voltage_mV=config_.initial_mV;
        for(std::size_t k=0;k<4;k++){s.inside[k]=config_.initial_mM[k]*s.volume_um3;s.outside[k]=environment_.bath_mM[k]*s.ecs_volume_um3;}
        s.ca_bound=s.volume_um3*.02*config_.initial_mM[Ca]/(.001+config_.initial_mM[Ca]);
        s.ca_er=s.volume_um3*.1*.1;s.ca_mito=s.volume_um3*.05*.0002;
        s.atp=2*s.volume_um3;s.adp=.5*s.volume_um3;
        s.glucose=environment_.glucose_mM*s.volume_um3;s.oxygen=environment_.oxygen_mM*s.volume_um3;
        s.gates=update_gates({},s.voltage_mV,1e6,environment_.temperature_K);
        require(positive(s.volume_um3)&&positive(s.area_um2)&&positive(s.ecs_volume_um3),"invalid computed geometry");
        for(auto a:s.inside)require(positive(a),"invalid initial amount");
        for(auto a:s.outside)require(positive(a),"invalid initial amount");
        state_.push_back(s);
    }
    initial_=state_;next_=state_;current_.assign(state_.size(),0);armed_=config_.initial_mV<config_.spike_threshold_mV;
}
void Neuron::validate()const{
    check_environment(environment_);
    require(config_.mode==Mode::Electrical||config_.mode==Mode::Electrochemical||config_.mode==Mode::Biological,"invalid mode");
    const auto n=config_.compartments.size();require(n>0&&config_.output_compartment<n,"invalid compartment count/output");
    require(positive(config_.max_step_ms)&&config_.max_step_ms<=1&&positive(config_.ecs_ratio),"invalid step or ECS ratio");
    require(finite(config_.initial_mV)&&config_.initial_mV>=-180&&config_.initial_mV<=100,"invalid initial voltage");
    require(finite(config_.spike_threshold_mV)&&finite(config_.spike_rearm_mV)&&config_.spike_rearm_mV<config_.spike_threshold_mV,"invalid spike thresholds");
    for(auto c:config_.initial_mM)require(positive(c),"initial concentrations must be positive");
    for(auto d:config_.diffusion_um2_ms)require(nonnegative(d),"invalid diffusion coefficient");
    for(const auto& p:config_.compartments){
        require(positive(p.length_um)&&positive(p.radius_um)&&positive(p.area_factor)&&positive(p.cm_density),"invalid geometry");
        const auto& g=p.channels;
        for(auto x:{g.na,g.k,g.nap,g.a,g.m,g.ca,g.hcn,g.sk,g.bk,g.leak_na,g.leak_k,g.leak_cl,g.nak_max,g.pmca_max,g.ncx_max,g.kcc_max,g.nkcc_max})require(nonnegative(x),"negative channel or transporter parameter");
    }
    for(const auto& e:config_.edges)require(e.a<n&&e.b<n&&e.a!=e.b&&positive(e.area_over_length_um),"invalid edge");
}
std::size_t Neuron::add_synapse(SynapseConfig c){check_synapse(c,state_.size());syn_config_.push_back(c);syn_.emplace_back();return syn_.size()-1;}
void Neuron::schedule(InputEvent e){require(e.synapse<syn_.size()&&finite(e.time_ms)&&e.time_ms>=time_&&nonnegative(e.calcium_uM),"invalid or past synaptic event");queue_.push({e,order_++});}
void Neuron::set_current(std::size_t c,double pA){require(finite(pA),"non-finite current");current_.at(c)=pA;}
void Neuron::set_environment(Environment e){
    check_environment(e);environment_=e;
    if(config_.mode==Mode::Electrical)for(auto& s:state_)for(std::size_t i=0;i<4;i++)
        s.outside[i]=e.bath_mM[i]*s.ecs_volume_um3;
}
std::vector<Spike> Neuron::take_spikes(){return std::exchange(spikes_,{});}
void Neuron::deliver_due(){
    while(!queue_.empty()&&queue_.top().event.time_ms<=time_){
        auto e=queue_.top().event;queue_.pop();auto& s=syn_[e.synapse];const auto& c=syn_config_[e.synapse];
        const double probability=std::clamp((c.release_probability+(1-c.release_probability)*s.facilitation)*hill(e.calcium_uM,2.,4.),0.,1.);
        double released=0;
        if(config_.stochastic_release){
            // Integer available pool approximated by rounding down; recovery is continuous.
            const int n=static_cast<int>(std::floor(c.vesicles*s.available+1e-10));
            released=std::binomial_distribution<int>(n,probability)(rng_)/c.vesicles;
        }else released=s.available*probability;
        released=std::min(s.available,released);
        s.available-=released;s.released+=released*c.vesicles;s.events+=1;
        s.transmitter+=released;s.facilitation+=.15*(1-s.facilitation);s.pre_trace+=1;
    }
}

bool Neuron::try_step(double dt){
    const bool chemistry=config_.mode!=Mode::Electrical;
    const bool biology=config_.mode==Mode::Biological;
    const double T=environment_.temperature_K,thermal=rt_f*T;
    next_=state_;syn_next_=syn_;
    // All membrane fluxes use one shared ledger. Positive means outward.
    std::vector<Ions> flux(state_.size()),axial(state_.size());
    std::vector<double> syn_cost(state_.size()),pump_cost(state_.size());
    auto add_current=[&](std::size_t j,std::size_t i,double pA){flux[j][i]+=pA/(faraday*valence[i]);};
    for(std::size_t j=0;j<state_.size();j++){
        const auto& s=state_[j];auto& u=next_[j];const auto& c=config_.compartments[j].channels;
        const auto in=s.intracellular_mM();const auto out=chemistry?s.extracellular_mM():environment_.bath_mM;
        const auto v=s.voltage_mV;const auto A=s.area_um2;const auto vol=s.volume_um3;
        u.gates=update_gates(s.gates,v,dt,T);const auto& g=s.gates;
        Ions E{};for(std::size_t k=0;k<4;k++)E[k]=reversal(in[k],out[k],valence[k],T);
        const double mod=biology?std::clamp(1+.15*environment_.dopamine+.1*environment_.acetylcholine-.1*environment_.serotonin,.5,1.5):1.;
        const double scale=biology?s.channel_scale*mod:1.;
        const double atpf=biology?hill(s.atp_mM(),.3,1.):1.;
        const double ca=in[Ca];
        const double gn=c.na*g.m*g.m*g.m*g.h+c.nap*g.p;
        const double gk=c.k*std::pow(g.n,4)+c.a*g.a*g.a*g.a*g.b+c.m*g.q+c.sk*hill(ca,.0005,4)+c.bk*hill(ca,.003,2)*logistic((v+20)/15);
        add_current(j,Na,A*(scale*gn+c.leak_na+.2*c.hcn*g.hcn)*(v-E[Na]));
        add_current(j,K,A*(scale*gk+c.leak_k+.8*c.hcn*g.hcn)*(v-E[K]));
        add_current(j,Cl,A*c.leak_cl*(v-E[Cl]));
        add_current(j,Ca,A*scale*c.ca*g.ca*g.ca*(v-E[Ca]));
        // Forward Na/K pump: 3 Na out, 2 K in, 1 ATP per cycle.
        const double pump=A*c.nak_max/faraday*hill(in[Na],10,3)*hill(out[K],1.5,2)*atpf;
        flux[j][Na]+=3*pump;flux[j][K]-=2*pump;pump_cost[j]+=pump;
        // PMCA: effective Ca extrusion, no explicit proton countertransport.
        const double pmca=A*c.pmca_max*hill(ca,.0005,1)*atpf;
        flux[j][Ca]+=pmca;pump_cost[j]+=pmca;
        // NCX: reversible 3 Na in / 1 Ca out, bounded affinity-driven approximation.
        const double aff=3*std::log(out[Na]/in[Na])+std::log(in[Ca]/out[Ca])-v/thermal;
        const double ncx=A*c.ncx_max*std::tanh(aff/2);
        flux[j][Na]-=3*ncx;flux[j][Ca]+=ncx;
        // Electroneutral cotransporters: signed outward cycles.
        const double kcc=A*c.kcc_max*std::tanh(.5*std::log(in[K]*in[Cl]/(out[K]*out[Cl])));
        const double nkcc=A*c.nkcc_max*std::tanh(.5*(std::log(in[Na]/out[Na])+std::log(in[K]/out[K])+2*std::log(in[Cl]/out[Cl])));
        flux[j][K]+=kcc+nkcc;flux[j][Na]+=nkcc;flux[j][Cl]+=kcc+2*nkcc;
        if(chemistry){
            // Cytosol buffer with finite capacity. Stores exchange amounts, not concentrations.
            const double bfree=.02*vol-s.ca_bound;
            const double jb=100*ca*bfree-.1*s.ca_bound;
            const double jer=vol*.00004*hill(ca,.0003,2)*atpf-s.ca_er*.001;
            const double jmito=vol*.00001*hill(ca,.001,2)-s.ca_mito*.001;
            u.ca_bound+=dt*jb;u.ca_er+=dt*jer;u.ca_mito+=dt*jmito;
            u.inside[Ca]-=dt*(jb+jer+jmito);
            pump_cost[j]+=std::max(0.,vol*.00004*hill(ca,.0003,2)*atpf)/2;
        }
        if(biology){
            const double activity_target=logistic((v+40)/8);
            u.activity=relax(s.activity,activity_target,dt,1000);
            u.camkii=relax(s.camkii,hill(ca,.001,3),dt,100);
            u.phosphatase=relax(s.phosphatase,hill(ca,.0003,2),dt,300);
            u.camp=relax(s.camp,std::clamp(.05+.4*environment_.dopamine+.2*environment_.noradrenaline,0.,1.),dt,500);
            u.ip3=relax(s.ip3,std::clamp(.02+.3*environment_.acetylcholine+.1*s.activity,0.,1.),dt,500);
            u.transcript=relax(s.transcript,.8+.5*s.camkii+.3*s.camp,dt,10000);
            u.protein=relax(s.protein,s.transcript,dt,30000);
            u.channel_scale=relax(s.channel_scale,std::clamp(s.protein*(1.1-.8*s.activity),.3,2.),dt,100000);
        }
    }
    for(std::size_t k=0;k<syn_.size();k++){
        const auto& s=syn_[k];auto& u=syn_next_[k];const auto& c=syn_config_[k];const auto j=c.target;const auto& cs=state_[j];
        const auto in=cs.intracellular_mM();const auto out=chemistry?cs.extracellular_mM():environment_.bath_mM;const double v=cs.voltage_mV;
        u.available=relax(s.available,1,dt,c.recovery_ms);u.facilitation=relax(s.facilitation,0,dt,c.facilitation_ms);
        u.transmitter=relax(s.transmitter,0,dt,c.transmitter_tau_ms);
        // First-order receptor kinetics using a normalized transmitter activity, not molarity.
        const double a=5*s.transmitter,b=c.receptor==Receptor::Glutamate?.5:.2;
        const double as=.6*s.transmitter,bs=c.receptor==Receptor::Glutamate?.0125:.02;
        u.fast_open=relax(s.fast_open,a/(a+b),dt,1/(a+b));u.slow_open=relax(s.slow_open,as/(as+bs),dt,1/(as+bs));
        const double w=biology?s.receptors*s.spine:1.;
        const double fast=c.fast_nS*s.fast_open*w,slow=c.slow_nS*s.slow_open*w;
        auto drive=[&](std::size_t i){return v-reversal(in[i],out[i],valence[i],T);};
        if(c.receptor==Receptor::Glutamate){
            const double block=1/(1+std::exp(-.062*v)/3.57); // 1 mM extracellular Mg approximation
            add_current(j,Na,(.5*fast+.45*slow*block)*drive(Na));
            add_current(j,K,(.5*fast+.45*slow*block)*drive(K));
            add_current(j,Ca,.10*slow*block*drive(Ca));
        }else{add_current(j,Cl,fast*drive(Cl));add_current(j,K,slow*drive(K));}
        u.pre_trace=relax(s.pre_trace,0,dt,20);u.post_trace=relax(s.post_trace,0,dt,30);
        if(biology&&c.plastic){
            const double ca=in[Ca];const double eta=hill(cs.atp_mM(),.5,1);
            const double ltp=hill(ca,.001,4),ltd=hill(ca,.0003,4)*(1-ltp);
            const double target=std::clamp(1+ltp*.8-ltd*.45,.4,2.);
            u.receptors=relax(s.receptors,target,dt*eta*(1+s.pre_trace+s.post_trace),2000);
            u.spine=relax(s.spine,std::clamp(s.receptors,.5,1.7),dt*eta,30000);
            syn_cost[j]+=std::abs(u.receptors-s.receptors)*.002/dt;
        }
    }
    for(const auto& e:config_.edges){
        const auto& a=state_[e.a];const auto& b=state_[e.b];auto ca=a.intracellular_mM(),cb=b.intracellular_mM();
        for(std::size_t i=0;i<4;i++){
            // Linearized Nernst-Planck flux. Extracellular potential is a common reference.
            const double J=config_.diffusion_um2_ms[i]*e.area_over_length_um*(ca[i]-cb[i]+valence[i]*(ca[i]+cb[i])*.5*(a.voltage_mV-b.voltage_mV)/thermal);
            axial[e.a][i]-=J;axial[e.b][i]+=J;
        }
    }
    for(std::size_t j=0;j<state_.size();j++){
        const auto& s=state_[j];auto& u=next_[j];double I=current_[j];const double vol=s.volume_um3;
        for(std::size_t i=0;i<4;i++){
            I+=faraday*valence[i]*(axial[j][i]-flux[j][i]);
            if(chemistry){
                const double bath=(environment_.bath_mM[i]*s.ecs_volume_um3-s.outside[i])*(-std::expm1(-dt/environment_.bath_tau_ms));
                u.inside[i]+=dt*(axial[j][i]-flux[j][i]);u.outside[i]+=dt*flux[j][i]+bath;u.bath_exchange[i]+=bath;
            }
        }
        const double C=config_.compartments[j].cm_density*s.area_um2;
        const double dv=dt*I/C;u.voltage_mV+=dv;u.injected_charge+=dt*current_[j];
        // Explicit method: reject excessive voltage increments rather than clip the state.
        if(!finite(u.voltage_mV)||std::abs(dv)>2||u.voltage_mV< -220||u.voltage_mV>150)return false;
        if(chemistry){
            for(std::size_t i=0;i<4;i++)if(!positive(u.inside[i])||!positive(u.outside[i]))return false;
            if(!nonnegative(u.ca_bound)||u.ca_bound>.02*vol||!nonnegative(u.ca_er)||!nonnegative(u.ca_mito))return false;
        }
        if(biology){
            // Open glucose/O2 pools. Reduced metabolic stoichiometry, not a full biochemical reaction network.
            const double g=s.glucose/vol,o=s.oxygen/vol,ad=s.adp/vol;
            const double production_control=hill(ad,.2,1.);
            const double glycol=vol*.00004*hill(g,.5,1.)*production_control;
            const double oxidative=vol*.000025*hill(g,.5,1.)*hill(o,.01,1.)*production_control;
            const double prod=2*glycol+30*oxidative;
            const double basal=vol*.00012*hill(s.atp_mM(),.3,1.);
            const double cost=pump_cost[j]+syn_cost[j]+basal;
            u.atp+=dt*(prod-cost);u.adp+=dt*(cost-prod);u.atp_produced+=dt*prod;u.atp_used+=dt*cost;
            u.glucose+=dt*(vol*(environment_.glucose_mM-g)/1000-glycol-oxidative);
            u.oxygen+=dt*(vol*(environment_.oxygen_mM-o)/100-6*oxidative);
            u.lactate+=dt*(2*glycol-s.lactate/10000);
            u.ros=relax(s.ros,.01+.05*hill(oxidative/vol,.00002,1)+.1*(1-hill(o,.01,1)),dt,1000);
            u.ph=relax(s.ph,std::clamp(environment_.ph-.2-.1*u.lactate/vol,6.,7.6),dt,1000);
            const double injury=(1-hill(s.atp_mM(),.2,3))*hill(s.ros,.05,2);
            u.damage=relax(s.damage,injury,dt,100000);
            if(!nonnegative(u.atp)||!nonnegative(u.adp)||!nonnegative(u.glucose)||!nonnegative(u.oxygen)||!nonnegative(u.lactate))return false;
        }
        if(u.voltage_mV> -40)u.phase=dv>0?Phase::Depolarizing:Phase::Repolarizing;
        else if(u.voltage_mV<config_.initial_mV-5)u.phase=Phase::Afterhyperpolarized;
        else if(std::abs(dv/dt)<.05&&std::abs(u.voltage_mV-config_.initial_mV)<5)u.phase=Phase::Resting;
        else u.phase=Phase::Integrating;
    }
    const auto output=config_.output_compartment;
    const auto before=state_[output].voltage_mV,after=next_[output].voltage_mV;
    if(armed_&&before<config_.spike_threshold_mV&&after>=config_.spike_threshold_mV){
        const double f=(config_.spike_threshold_mV-before)/(after-before);
        // Output calcium is from the selected output compartment, not a calibrated presynaptic microdomain.
        const double ca=1000*next_[output].inside[Ca]/next_[output].volume_um3;
        spikes_.push_back({time_+dt*f,ca});armed_=false;
        for(auto& s:syn_next_)s.post_trace+=1;
    }
    if(after<=config_.spike_rearm_mV)armed_=true;
    state_.swap(next_);syn_.swap(syn_next_);return true;
}

void Neuron::advance(double duration){
    require(nonnegative(duration)&&finite(time_+duration),"invalid duration");
    const double end=time_+duration;if(duration>0&&end<=time_)throw std::runtime_error("time precision exhausted");
    deliver_due();
    while(time_<end){
        double stop=end;if(!queue_.empty())stop=std::min(stop,queue_.top().event.time_ms);
        double dt=std::min(config_.max_step_ms,stop-time_);
        if(!(dt>0)){deliver_due();continue;}
        while(!try_step(dt)){
            ++rejected_;dt*=.5;
            if(dt<1e-10||time_+dt==time_)throw std::runtime_error("step failed: reduce step or inspect model state");
        }
        ++accepted_;
        // Assign exact boundary when the accepted step reaches it.
        if(dt>=stop-time_)time_=stop;else{double t=time_+dt;if(t<=time_)throw std::runtime_error("time precision exhausted");time_=t;}
        deliver_due();
    }
}
Diagnostics Neuron::diagnostics()const{
    Diagnostics d;d.accepted_steps=accepted_;d.rejected_steps=rejected_;
    d.ion_balance_active=config_.mode!=Mode::Electrical;d.energy_balance_active=config_.mode==Mode::Biological;
    for(std::size_t j=0;j<state_.size();j++){
        const auto& a=initial_[j];const auto& b=state_[j];
        if(d.ion_balance_active){
            for(std::size_t i=0;i<4;i++)d.mass_error_amol[i]+=(b.inside[i]-a.inside[i])+(b.outside[i]-a.outside[i])-b.bath_exchange[i];
            d.mass_error_amol[Ca]+=calcium_total(b)-calcium_total(a);
            const double C=config_.compartments[j].cm_density*b.area_um2;
            const double error=C*(b.voltage_mV-a.voltage_mV)-(ion_charge(b)-ion_charge(a))-b.injected_charge;
            d.max_charge_error_pA_ms=std::max(d.max_charge_error_pA_ms,std::abs(error));
        }
        if(d.energy_balance_active){
            d.max_adenylate_error_amol=std::max(d.max_adenylate_error_amol,std::abs((b.atp+b.adp)-(a.atp+a.adp)));
            d.max_atp_ledger_error_amol=std::max(d.max_atp_ledger_error_amol,std::abs((b.atp-a.atp)-(b.atp_produced-b.atp_used)));
        }
    }return d;
}
Network::Network(double tick):tick_(tick){require(positive(tick),"invalid network tick");}
std::size_t Network::add(Neuron n){require(n.time_ms()==time_,"neuron/network time mismatch");neurons_.push_back(std::move(n));return neurons_.size()-1;}
void Network::connect(std::size_t from,std::size_t to,SynapseConfig c,double delay){
    require(from<neurons_.size()&&to<neurons_.size()&&finite(delay)&&delay>=tick_,"network delay must be >= tick and IDs valid");
    const auto id=neurons_[to].add_synapse(c);connections_.push_back({from,to,id,delay});
}
void Network::advance_ticks(std::size_t ticks){
    for(std::size_t k=0;k<ticks;k++){
        for(const auto& n:neurons_)if(n.time_ms()!=time_)throw std::logic_error("network neuron advanced independently");
        const double end=time_+tick_;if(!finite(end)||end<=time_)throw std::runtime_error("network time exhausted");
        for(auto& n:neurons_)n.advance(end-n.time_ms());
        for(std::size_t i=0;i<neurons_.size();i++)for(const auto& spike:neurons_[i].take_spikes())for(const auto& c:connections_)if(c.from==i){
            // Nominal terminal calcium amplitude; AIS calcium is not a terminal nanodomain measurement.
            double delivery=spike.time_ms+c.delay;if(delivery<end&&end-delivery<1e-9)delivery=end;
            neurons_[c.to].schedule({c.synapse,delivery,10.});
        }
        time_=end;
    }
}
} // namespace bpcn
