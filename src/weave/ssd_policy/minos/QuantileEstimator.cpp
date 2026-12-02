#include "ssd_policy/minos/QuantileEstimator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace wasp {
namespace ssd_policy {
namespace minos {

QuantileState::QuantileState()
    : probability(0.0), observations(0), bootstrap(), heights(), positions(),
      desired() {}

QuantileEstimator::QuantileEstimator(double probability) : state_() {
    if (!(probability > 0.0 && probability < 1.0)) {
        throw std::invalid_argument("P-squared probability must be in (0, 1)");
    }
    state_.probability = probability;
}

void QuantileEstimator::initialize_markers() {
    if (state_.bootstrap.size() != 5) {
        throw std::logic_error("P-squared bootstrap requires five observations");
    }
    std::sort(state_.bootstrap.begin(), state_.bootstrap.end());
    for (size_t index = 0; index < 5; ++index) {
        state_.heights[index] = state_.bootstrap[index];
        state_.positions[index] = static_cast<double>(index + 1);
    }
    const double p = state_.probability;
    state_.desired[0] = 1.0;
    state_.desired[1] = 1.0 + 2.0 * p;
    state_.desired[2] = 1.0 + 4.0 * p;
    state_.desired[3] = 3.0 + 2.0 * p;
    state_.desired[4] = 5.0;
    state_.bootstrap.clear();
}

void QuantileEstimator::observe(double value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("P-squared observation must be finite");
    }
    ++state_.observations;
    if (state_.observations <= 5) {
        state_.bootstrap.push_back(value);
        if (state_.observations == 5) {
            initialize_markers();
        }
        return;
    }

    size_t cell = 0;
    if (value < state_.heights[0]) {
        state_.heights[0] = value;
        cell = 0;
    } else if (value >= state_.heights[4]) {
        state_.heights[4] = value;
        cell = 3;
    } else {
        for (cell = 0; cell < 4; ++cell) {
            if (value < state_.heights[cell + 1]) {
                break;
            }
        }
    }
    for (size_t index = cell + 1; index < 5; ++index) {
        state_.positions[index] += 1.0;
    }
    const double p = state_.probability;
    const double increment[5] = {0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0};
    for (size_t index = 0; index < 5; ++index) {
        state_.desired[index] += increment[index];
    }

    for (size_t index = 1; index < 4; ++index) {
        const double delta = state_.desired[index] - state_.positions[index];
        const double direction = delta >= 1.0 ? 1.0 : (delta <= -1.0 ? -1.0 : 0.0);
        if (direction == 0.0 ||
            state_.positions[index + 1] - state_.positions[index] <= direction ||
            state_.positions[index - 1] - state_.positions[index] >= direction) {
            continue;
        }
        const double left_span =
            state_.positions[index] - state_.positions[index - 1];
        const double right_span =
            state_.positions[index + 1] - state_.positions[index];
        const double whole_span =
            state_.positions[index + 1] - state_.positions[index - 1];
        const double parabolic = state_.heights[index] + direction / whole_span * (
            (left_span + direction) *
                (state_.heights[index + 1] - state_.heights[index]) / right_span +
            (right_span - direction) *
                (state_.heights[index] - state_.heights[index - 1]) / left_span);
        if (parabolic > state_.heights[index - 1] &&
            parabolic < state_.heights[index + 1]) {
            state_.heights[index] = parabolic;
        } else {
            const size_t neighbor = direction > 0.0 ? index + 1 : index - 1;
            state_.heights[index] += direction *
                (state_.heights[neighbor] - state_.heights[index]) /
                (state_.positions[neighbor] - state_.positions[index]);
        }
        state_.positions[index] += direction;
    }
}

double QuantileEstimator::estimate() const {
    if (state_.observations == 0) {
        return 0.0;
    }
    if (state_.observations < 5) {
        std::vector<double> ordered = state_.bootstrap;
        std::sort(ordered.begin(), ordered.end());
        const size_t index = static_cast<size_t>(
            std::floor(state_.probability * static_cast<double>(ordered.size() - 1)));
        return ordered[index];
    }
    return state_.heights[2];
}

void QuantileEstimator::restore(const QuantileState& state) {
    if (!(state.probability > 0.0 && state.probability < 1.0) ||
        state.bootstrap.size() > 4 ||
        (state.observations < 5 && state.bootstrap.size() != state.observations) ||
        (state.observations >= 5 && !state.bootstrap.empty())) {
        throw std::invalid_argument("invalid P-squared checkpoint state");
    }
    state_ = state;
}

}  // namespace minos
}  // namespace ssd_policy
}  // namespace wasp
