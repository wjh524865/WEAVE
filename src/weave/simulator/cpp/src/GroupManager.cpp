#include "GroupManager.hpp"

#include <stdexcept>

namespace wasp {

GroupManager::GroupManager()
    : frontier_classes_(), sealed_counts_(), dynamic_(false) {}

void GroupManager::configure(
    const std::vector<uint8_t>& frontier_classes) {
    if (frontier_classes.empty()) {
        throw std::invalid_argument("group manager requires open frontiers");
    }
    frontier_classes_ = frontier_classes;
    dynamic_ = false;
    uint8_t maximum_class = 0;
    for (size_t index = 0; index < frontier_classes_.size(); ++index) {
        maximum_class = frontier_classes_[index] > maximum_class
                            ? frontier_classes_[index] : maximum_class;
    }
    sealed_counts_.assign(static_cast<size_t>(maximum_class), 0);
}

void GroupManager::configure_dynamic(
    uint32_t maximum_frontiers,
    uint32_t active_frontiers) {
    if (maximum_frontiers == 0 || maximum_frontiers > UINT8_MAX ||
        active_frontiers == 0 || active_frontiers > maximum_frontiers) {
        throw std::invalid_argument("invalid dynamic group frontier layout");
    }
    frontier_classes_.assign(maximum_frontiers, 0);
    sealed_counts_.assign(maximum_frontiers, 0);
    dynamic_ = true;
    for (uint32_t frontier = 0; frontier < active_frontiers; ++frontier) {
        frontier_classes_[frontier] = static_cast<uint8_t>(frontier + 1);
    }
}

uint8_t GroupManager::class_for_frontier(uint32_t frontier) const {
    if (frontier >= frontier_classes_.size()) {
        throw std::logic_error("frontier is outside group layout");
    }
    return frontier_classes_[frontier];
}

bool GroupManager::frontier_active(uint32_t frontier) const {
    return frontier < frontier_classes_.size() &&
           (!dynamic_ || frontier_classes_[frontier] != 0);
}

void GroupManager::activate_frontier(uint32_t frontier, uint8_t class_id) {
    if (frontier >= frontier_classes_.size() || class_id == 0 ||
        class_id > sealed_counts_.size() || frontier_classes_[frontier] != 0 ||
        !dynamic_) {
        throw std::logic_error("cannot activate dynamic group frontier");
    }
    frontier_classes_[frontier] = class_id;
}

void GroupManager::deactivate_frontier(uint32_t frontier) {
    if (frontier >= frontier_classes_.size() || frontier_classes_[frontier] == 0 ||
        !dynamic_) {
        throw std::logic_error("cannot deactivate dynamic group frontier");
    }
    const uint8_t class_id = frontier_classes_[frontier];
    if (sealed_counts_[group_index(class_id)] != 0) {
        throw std::logic_error("cannot deactivate group with sealed units");
    }
    frontier_classes_[frontier] = 0;
}

void GroupManager::reassign_sealed(
    uint8_t source_class,
    uint8_t target_class,
    uint32_t count) {
    const uint32_t source = group_index(source_class);
    const uint32_t target = group_index(target_class);
    if (source == target || sealed_counts_[source] < count) {
        throw std::logic_error("invalid sealed group reassignment");
    }
    sealed_counts_[source] -= count;
    sealed_counts_[target] += count;
}

uint32_t GroupManager::group_index(uint8_t class_id) const {
    if (class_id == 0 || class_id > sealed_counts_.size()) {
        throw std::logic_error("segment class is outside group layout");
    }
    return static_cast<uint32_t>(class_id - 1);
}

void GroupManager::on_seal(uint8_t class_id) {
    if (class_id != 0) {
        ++sealed_counts_[group_index(class_id)];
    }
}

void GroupManager::on_release(uint8_t class_id) {
    if (class_id == 0) {
        return;
    }
    const uint32_t group = group_index(class_id);
    if (sealed_counts_[group] == 0) {
        throw std::logic_error("sealed group accounting underflow");
    }
    --sealed_counts_[group];
}

void GroupManager::clear_sealed_counts() {
    for (size_t index = 0; index < sealed_counts_.size(); ++index) {
        sealed_counts_[index] = 0;
    }
}

const std::vector<uint32_t>& GroupManager::sealed_counts() const {
    return sealed_counts_;
}

uint32_t GroupManager::active_frontiers() const {
    if (!dynamic_) {
        return static_cast<uint32_t>(frontier_classes_.size());
    }
    uint32_t result = 0;
    for (size_t index = 0; index < frontier_classes_.size(); ++index) {
        result += frontier_classes_[index] == 0 ? 0U : 1U;
    }
    return result;
}

void GroupManager::validate_counts(
    const std::vector<uint8_t>& sealed_classes) const {
    std::vector<uint32_t> counted(sealed_counts_.size(), 0);
    for (size_t index = 0; index < sealed_classes.size(); ++index) {
        if (sealed_classes[index] == 0) {
            continue;
        }
        const uint32_t group = group_index(sealed_classes[index]);
        ++counted[group];
    }
    if (counted != sealed_counts_) {
        throw std::logic_error("sealed group counts drifted");
    }
}

}  // namespace wasp
