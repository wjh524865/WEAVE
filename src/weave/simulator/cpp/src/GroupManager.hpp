#pragma once

#include <cstdint>
#include <vector>

namespace wasp {

// Physical group accounting shared by fixed-stream internal policies. Groups
// share the simulator's free-unit pool; this class only tracks frontiers and
// observed sealed occupancy, never placement, victims, or capacity quotas.
class GroupManager {
public:
    GroupManager();

    void configure(const std::vector<uint8_t>& frontier_classes);
    void configure_dynamic(uint32_t maximum_frontiers, uint32_t active_frontiers);
    uint8_t class_for_frontier(uint32_t frontier) const;
    bool frontier_active(uint32_t frontier) const;
    void activate_frontier(uint32_t frontier, uint8_t class_id);
    void deactivate_frontier(uint32_t frontier);
    void reassign_sealed(uint8_t source_class, uint8_t target_class, uint32_t count);
    void on_seal(uint8_t class_id);
    void on_release(uint8_t class_id);
    void clear_sealed_counts();

    const std::vector<uint32_t>& sealed_counts() const;
    uint32_t active_frontiers() const;
    void validate_counts(const std::vector<uint8_t>& sealed_classes) const;

private:
    std::vector<uint8_t> frontier_classes_;
    std::vector<uint32_t> sealed_counts_;
    bool dynamic_;

    uint32_t group_index(uint8_t class_id) const;
};

}  // namespace wasp
