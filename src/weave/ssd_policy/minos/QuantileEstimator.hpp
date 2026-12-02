#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace wasp {
namespace ssd_policy {
namespace minos {

// Jain and Chlamtac's P-squared online quantile estimator.  MINOS uses one
// independent estimator per CDF boundary, so memory is constant in the trace
// length and no samples leave the policy.
struct QuantileState {
    double probability;
    uint64_t observations;
    std::vector<double> bootstrap;
    std::array<double, 5> heights;
    std::array<double, 5> positions;
    std::array<double, 5> desired;

    QuantileState();
};

class QuantileEstimator {
public:
    explicit QuantileEstimator(double probability);

    void observe(double value);
    double estimate() const;
    uint64_t observations() const { return state_.observations; }

    const QuantileState& state() const { return state_; }
    void restore(const QuantileState& state);

private:
    QuantileState state_;

    void initialize_markers();
};

}  // namespace minos
}  // namespace ssd_policy
}  // namespace wasp
