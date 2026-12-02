#pragma once
#include "ssd_policy/minos/Policy.hpp"
#include <string>
namespace wasp {
struct MinosPolicyInput {
    std::string source_sha256;
    ssd_policy::minos::PolicyConfig policy;
};
MinosPolicyInput read_minos_policy_input(const std::string& path);
}  // namespace wasp
