#pragma once
#include "ssd_policy/minos/Policy.hpp"

#include <cstddef>
#include <cstdint>
#include <iosfwd>

namespace wasp {
namespace checkpoint_format {

static const std::size_t BASIC_METADATA_RECORD_BYTES = 16;
static const std::size_t SEPBIT_METADATA_RECORD_BYTES = 24;
static const std::size_t MINOS_METADATA_RECORD_BYTES = 56;

const char* v2_magic();
const char* v3_magic();

void write_minos_state(
    std::ostream& output,
    const ssd_policy::minos::PolicyState& state);
ssd_policy::minos::PolicyState read_minos_state(
    std::istream& input,
    uint32_t total_segments);

}  // namespace checkpoint_format
}  // namespace wasp
