#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <random>
#include <span>
#include <vector>

namespace bpcn {
// Units: ms, mV, pA, nS, pF, um, um^3, mM. Amount = mM*um^3 = amol.
inline constexpr double faraday = 96.48533212; // pA*ms/amol per unit charge
inline constexpr std::array<int,4> valence{1,1,-1,2};
enum Ion : std::size_t { Na, K, Cl, Ca };
using Ions = std::array<double,4>;
enum class Mode { Electrical, Electrochemical, Biological };
enum class Region { Soma, Dendrite, AIS, Axon, Terminal };
enum class Receptor { Glutamate, GABA };
enum class Phase { Resting, Integrating, Depolarizing, Repolarizing, Afterhyperpolarized };
struct Channels {
    // Conductance densities nS/um^2; pump maxima pA/um^2 (Na/K) or amol/(ms*um^2) (others).
    double na=0.6, k=0.18, nap=0.001, a=0.015, m=0.004;
    double ca=0.002, hcn=0.001, sk=0.004, bk=0.002;
    double leak_na=0.0007, leak_k=0.003, leak_cl=0.001;
    double nak_max=0.055, pmca_max=0.00008, ncx_max=0.000025;
    double kcc_max=0.000015, nkcc_max=0.000004;
};
struct CompartmentConfig {
    Region region=Region::Soma;
    double length_um=20, radius_um=10, area_factor=1, cm_density=0.01;
    Channels channels{};
};
struct Edge {
    std::size_t a{}, b{};
    double area_over_length_um=0.1; // effective conducting cross section / path length
};
struct Environment {
    Ions bath_mM{140,4.5,116,1.2};
    double temperature_K=310.15, glucose_mM=2.5, oxygen_mM=0.05;
    double ph=7.4, dopamine=0, acetylcholine=0, serotonin=0, noradrenaline=0;
    double bath_tau_ms=100; // infinity = no exchange with external reservoir
};
struct Config {
    Mode mode=Mode::Biological;
    std::vector<CompartmentConfig> compartments;
    std::vector<Edge> edges;
    std::size_t output_compartment=0;
    double initial_mV=-70, max_step_ms=0.01, ecs_ratio=1.0;
    Ions initial_mM{15,130,8.45,0.0001};
    Ions diffusion_um2_ms{1.0,1.3,1.3,0.2};
    double spike_threshold_mV=-10, spike_rearm_mV=-40;
    bool stochastic_release=false;
    std::uint64_t seed=97;
    static Config pyramidal(Mode mode=Mode::Biological);
};
struct SynapseConfig {
    std::size_t target=0;
    Receptor receptor=Receptor::Glutamate;
    double fast_nS=0.8, slow_nS=1.2; // AMPA/NMDA or GABA-A/B
    double release_probability=0.5, vesicles=4, recovery_ms=150;
    double facilitation_ms=50, transmitter_tau_ms=0.5;
    bool plastic=true;
};
struct Gates { double m{}, h{}, n{}, p{}, a{}, b{}, q{}, ca{}, hcn{}; };
struct CompartmentState {
    double voltage_mV{}, volume_um3{}, area_um2{}, ecs_volume_um3{};
    Ions inside{}, outside{}, bath_exchange{}; // amounts; bath_exchange positive into ECS
    double ca_bound{}, ca_er{}, ca_mito{}; // amount
    double atp{}, adp{}, glucose{}, oxygen{}, lactate{}; // amounts
    double atp_produced{}, atp_used{}, injected_charge{}; // amounts, amounts, pA*ms
    double ph=7.2, ros=0.01, camkii=0, phosphatase=0, camp=0, ip3=0;
    double activity=0, transcript=1, protein=1, channel_scale=1, damage=0;
    Gates gates{};
    Phase phase=Phase::Resting;
    [[nodiscard]] Ions intracellular_mM() const;
    [[nodiscard]] Ions extracellular_mM() const;
    [[nodiscard]] double atp_mM() const { return atp/volume_um3; }
};
struct SynapseState {
    double available=1, facilitation=0, transmitter=0, fast_open=0, slow_open=0;
    double pre_trace=0, post_trace=0, receptors=1, spine=1;
    double released=0, events=0;
};
struct Spike { double time_ms{}, calcium_uM{}; };
struct InputEvent { std::size_t synapse{}; double time_ms{}, calcium_uM=10; };
struct Diagnostics {
    Ions mass_error_amol{}; // dynamic modes only, includes outside pools and bath ledger
    double max_charge_error_pA_ms{}, max_adenylate_error_amol{}, max_atp_ledger_error_amol{};
    std::uint64_t accepted_steps{}, rejected_steps{};
    bool ion_balance_active{}, energy_balance_active{};
};

class Neuron final {
public:
    explicit Neuron(Config config=Config::pyramidal(), Environment environment={});
    ~Neuron()=default;
    Neuron(const Neuron&)=default;
    Neuron(Neuron&&) noexcept=default;
    Neuron& operator=(const Neuron&)=default;
    Neuron& operator=(Neuron&&) noexcept=default;
    [[nodiscard]] std::size_t add_synapse(SynapseConfig config);
    void schedule(InputEvent event);
    void set_current(std::size_t compartment, double pA);
    void set_environment(Environment environment);
    void advance(double duration_ms); // advances to time+duration; processes events at the endpoint
    [[nodiscard]] std::vector<Spike> take_spikes();
    [[nodiscard]] double time_ms() const noexcept { return time_; }
    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Environment& environment() const noexcept { return environment_; }
    [[nodiscard]] std::span<const CompartmentState> compartments() const noexcept { return state_; }
    [[nodiscard]] std::span<const SynapseState> synapses() const noexcept { return syn_; }
    [[nodiscard]] Diagnostics diagnostics() const;
private:
    struct Queued { InputEvent event; std::uint64_t order; };
    struct Later { bool operator()(const Queued& a,const Queued& b) const noexcept; };
    bool try_step(double dt);
    void deliver_due();
    void validate() const;
    Config config_;
    Environment environment_;
    std::vector<CompartmentState> state_, initial_, next_;
    std::vector<SynapseConfig> syn_config_;
    std::vector<SynapseState> syn_, syn_next_;
    std::vector<double> current_;
    std::vector<Spike> spikes_;
    std::priority_queue<Queued,std::vector<Queued>,Later> queue_;
    std::mt19937_64 rng_;
    double time_=0;
    std::uint64_t order_=0, accepted_=0, rejected_=0;
    bool armed_=true;
};

// Reference scheduler only. Neurons have independent local ECS and exchange events, not a shared field.
class Network final {
public:
    explicit Network(double tick_ms=0.05);
    std::size_t add(Neuron neuron);
    void connect(std::size_t from, std::size_t to, SynapseConfig synapse, double delay_ms);
    void advance_ticks(std::size_t ticks);
    Neuron& neuron(std::size_t index) { return neurons_.at(index); }
    const Neuron& neuron(std::size_t index) const { return neurons_.at(index); }
    [[nodiscard]] double time_ms() const noexcept { return time_; }
private:
    struct Connection { std::size_t from,to,synapse; double delay; };
    std::vector<Neuron> neurons_;
    std::vector<Connection> connections_;
    double tick_, time_=0;
};
} // namespace bpcn
