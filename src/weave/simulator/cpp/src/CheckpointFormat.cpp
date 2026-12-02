#include "CheckpointFormat.hpp"

#include <cstring>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wasp {
namespace checkpoint_format {
namespace {

const char V2_MAGIC[] = "wasp-ssd-checkpoint-v2";
const char V3_MAGIC[] = "wasp-ssd-checkpoint-v3";
const char MINOS_SECTION[] = "wasp-minos-state-v1";

template <typename T>
void write_value(std::ostream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("failed to write adaptive checkpoint state");
    }
}

template <typename T>
T read_value(std::istream& input) {
    T value;
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("truncated adaptive checkpoint state");
    }
    return value;
}





template <typename T>
void write_vector(std::ostream& output, const std::vector<T>& values) {
    write_value<uint64_t>(output, values.size());
    for (size_t index = 0; index < values.size(); ++index) {
        write_value<T>(output, values[index]);
    }
}

template <typename T>
std::vector<T> read_vector(std::istream& input, uint64_t maximum) {
    const uint64_t count = read_value<uint64_t>(input);
    if (count > maximum || count > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("adaptive checkpoint vector exceeds its bound");
    }
    std::vector<T> result;
    result.reserve(static_cast<size_t>(count));
    for (uint64_t index = 0; index < count; ++index) {
        result.push_back(read_value<T>(input));
    }
    return result;
}

}  // namespace

const char* v2_magic() { return V2_MAGIC; }
const char* v3_magic() { return V3_MAGIC; }

void write_minos_state(
    std::ostream& output,
    const ssd_policy::minos::PolicyState& state) {
    const uint32_t section_size = static_cast<uint32_t>(std::strlen(MINOS_SECTION));
    write_value<uint32_t>(output, section_size);
    output.write(MINOS_SECTION, section_size);
    write_value<uint64_t>(output, state.write_clock);
    write_value<uint64_t>(output, state.reclusterings);
    write_vector<uint32_t>(output, state.virtual_to_physical);
    write_vector<uint64_t>(output, state.slot_generation);
    write_vector<uint64_t>(output, state.writes);
    write_vector<uint64_t>(output, state.invalidations);

    const std::vector<ssd_policy::minos::QuantileState>* sets[2] = {
        &state.user_quantiles, &state.gc_quantiles,
    };
    for (size_t set = 0; set < 2; ++set) {
        write_value<uint64_t>(output, sets[set]->size());
        for (size_t index = 0; index < sets[set]->size(); ++index) {
            const ssd_policy::minos::QuantileState& quantile = (*sets[set])[index];
            write_value<double>(output, quantile.probability);
            write_value<uint64_t>(output, quantile.observations);
            write_vector<double>(output, quantile.bootstrap);
            for (size_t marker = 0; marker < 5; ++marker) {
                write_value<double>(output, quantile.heights[marker]);
                write_value<double>(output, quantile.positions[marker]);
                write_value<double>(output, quantile.desired[marker]);
            }
        }
    }
}

ssd_policy::minos::PolicyState read_minos_state(
    std::istream& input,
    uint32_t total_segments) {
    const uint32_t section_size = read_value<uint32_t>(input);
    if (section_size != std::strlen(MINOS_SECTION)) {
        throw std::runtime_error("MINOS checkpoint section header mismatch");
    }
    std::string section(section_size, '\0');
    input.read(&section[0], section_size);
    if (!input || section != MINOS_SECTION) {
        throw std::runtime_error("MINOS checkpoint section header mismatch");
    }
    ssd_policy::minos::PolicyState state;
    state.write_clock = read_value<uint64_t>(input);
    state.reclusterings = read_value<uint64_t>(input);
    state.virtual_to_physical = read_vector<uint32_t>(
        input, ssd_policy::minos::MINOS_VIRTUAL_STREAMS);
    state.slot_generation = read_vector<uint64_t>(input, total_segments);
    const uint64_t maximum_cells =
        static_cast<uint64_t>(total_segments) * ssd_policy::minos::MINOS_VIRTUAL_STREAMS;
    state.writes = read_vector<uint64_t>(input, maximum_cells);
    state.invalidations = read_vector<uint64_t>(input, maximum_cells);

    std::vector<ssd_policy::minos::QuantileState>* sets[2] = {
        &state.user_quantiles, &state.gc_quantiles,
    };
    const uint64_t expected[2] = {
        ssd_policy::minos::MINOS_USER_VIRTUAL_STREAMS - 1,
        ssd_policy::minos::MINOS_GC_VIRTUAL_STREAMS - 1,
    };
    for (size_t set = 0; set < 2; ++set) {
        const uint64_t count = read_value<uint64_t>(input);
        if (count != expected[set]) {
            throw std::runtime_error("MINOS checkpoint quantile count mismatch");
        }
        sets[set]->reserve(static_cast<size_t>(count));
        for (uint64_t index = 0; index < count; ++index) {
            ssd_policy::minos::QuantileState quantile;
            quantile.probability = read_value<double>(input);
            quantile.observations = read_value<uint64_t>(input);
            quantile.bootstrap = read_vector<double>(input, 4);
            for (size_t marker = 0; marker < 5; ++marker) {
                quantile.heights[marker] = read_value<double>(input);
                quantile.positions[marker] = read_value<double>(input);
                quantile.desired[marker] = read_value<double>(input);
            }
            sets[set]->push_back(quantile);
        }
    }
    return state;
}

}  // namespace checkpoint_format
}  // namespace wasp
