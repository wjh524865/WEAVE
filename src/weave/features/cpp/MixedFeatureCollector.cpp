#include "MixedFeatureCollector.hpp"

#include "foundation/cpp/FlatHashMap.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wasp_features {
namespace {

uint64_t checked_add(uint64_t left, uint64_t right, const char* label) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left + right;
}

uint64_t checked_mul(uint64_t left, uint64_t right, const char* label) {
    if (
        left != 0 &&
        right > std::numeric_limits<uint64_t>::max() / left
    ) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left * right;
}

}  // namespace

MixedFeatureConfig::MixedFeatureConfig()
    : time_start_us(0),
      time_end_us(0),
      window_seconds(0),
      bit_quantiles(0),
      expected_wss(0) {}

MixedFeatureSummary::MixedFeatureSummary()
    : enabled(false),
      total_blocks(0),
      input_requests(0),
      tracked_vbas(0),
      invalidation_count(0),
      window_size_seconds(0),
      avg_request_size(0.0),
      sequential_ratio(0.0) {}

std::vector<wasp_trace::CanonicalTempSource> make_canonical_temp_sources(
    const std::vector<MixedFeatureSource>& feature_sources) {
    if (feature_sources.empty()) {
        throw std::runtime_error("mixed feature replay requires at least one source");
    }
    std::vector<size_t> order;
    order.reserve(feature_sources.size());
    for (size_t index = 0; index < feature_sources.size(); ++index) {
        const MixedFeatureSource& source = feature_sources[index];
        if (source.source_index != index) {
            throw std::runtime_error(
                "mixed feature source indices must be contiguous and ordered");
        }
        if (
            source.temp_path.empty() ||
            source.numeric_disk_id > wasp_trace::MAX_CANONICAL_DISK_ID ||
            source.has_disk != !source.disk_id.empty()
        ) {
            throw std::runtime_error("invalid mixed feature source");
        }
        order.push_back(index);
    }
    std::sort(
        order.begin(),
        order.end(),
        [&feature_sources](size_t left, size_t right) {
            const MixedFeatureSource& left_source = feature_sources[left];
            const MixedFeatureSource& right_source = feature_sources[right];
            if (left_source.disk_id != right_source.disk_id) {
                return left_source.disk_id < right_source.disk_id;
            }
            return left_source.source_index < right_source.source_index;
        });
    std::vector<size_t> merge_ranks(feature_sources.size(), 0);
    for (size_t rank = 0; rank < order.size(); ++rank) {
        merge_ranks[order[rank]] = rank;
    }

    std::vector<wasp_trace::CanonicalTempSource> sources;
    sources.reserve(feature_sources.size());
    for (size_t index = 0; index < feature_sources.size(); ++index) {
        const MixedFeatureSource& spec = feature_sources[index];
        wasp_trace::CanonicalTempSource source;
        source.merge_rank = merge_ranks[index];
        source.has_disk = spec.has_disk;
        source.numeric_disk_id = spec.numeric_disk_id;
        source.disk_id = spec.disk_id;
        source.temp_path = spec.temp_path;
        sources.push_back(source);
    }
    return sources;
}

class MixedFeatureCollector::Impl {
public:
    FlatHashMap<uint64_t, uint64_t> last_access;
    std::vector<uint64_t> invalidation_times;
};

MixedFeatureCollector::MixedFeatureCollector(const MixedFeatureConfig& config)
    : time_start_us_(config.time_start_us),
      time_end_us_(config.time_end_us),
      window_seconds_(config.window_seconds),
      window_us_(checked_mul(
          config.window_seconds,
          1000000ULL,
          "window microseconds")),
      quantiles_(config.bit_quantiles),
      block_index_(0),
      request_count_(0),
      sequential_count_(0),
      have_previous_end_(false),
      previous_lba_end_(0),
      impl_(new Impl()) {
    if (
        config.time_end_us < config.time_start_us ||
        config.window_seconds == 0 ||
        config.bit_quantiles == 0
    ) {
        throw std::runtime_error("invalid mixed feature configuration");
    }
    if (
        config.expected_wss > std::numeric_limits<size_t>::max() ||
        config.bit_quantiles > std::numeric_limits<size_t>::max()
    ) {
        throw std::runtime_error("mixed feature configuration exceeds size_t");
    }
    const int64_t span_us = config.time_end_us - config.time_start_us;
    const uint64_t count = window_us_ == 0
        ? 0
        : static_cast<uint64_t>(span_us) / window_us_;
    if (count > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("mixed-feature window count exceeds size_t");
    }
    window_counts_.assign(static_cast<size_t>(count), 0);
    impl_->last_access.reserve(static_cast<size_t>(config.expected_wss));
}

MixedFeatureCollector::~MixedFeatureCollector() {
}

void MixedFeatureCollector::feed(
    const wasp_trace::CanonicalTempRecord& record) {
    if (record.length > std::numeric_limits<uint64_t>::max() - record.lba) {
        throw std::overflow_error("measurement extent overflows LBA");
    }
    const int64_t delta_us = record.timestamp_us - time_start_us_;
    if (delta_us >= 0) {
        uint64_t index = static_cast<uint64_t>(delta_us) / window_us_;
        if (
            index == window_counts_.size() &&
            record.timestamp_us == time_end_us_ &&
            !window_counts_.empty()
        ) {
            --index;
        }
        if (index < window_counts_.size()) {
            window_counts_[static_cast<size_t>(index)] = checked_add(
                window_counts_[static_cast<size_t>(index)],
                record.length,
                "window write blocks");
        }
    }
    if (have_previous_end_ && record.lba == previous_lba_end_) {
        ++sequential_count_;
    }
    previous_lba_end_ = record.lba + record.length;
    have_previous_end_ = true;
    ++request_count_;

    const uint64_t first_vba =
        (record.numeric_disk_id << wasp_trace::CANONICAL_LBA_BITS) |
        record.lba;
    for (uint64_t offset = 0; offset < record.length; ++offset) {
        const uint64_t index = checked_add(
            block_index_, offset, "mixed feature block index");
        const uint64_t vba = first_vba + offset;
        uint64_t* previous = impl_->last_access.find(vba);
        if (previous != NULL) {
            impl_->invalidation_times.push_back(index - *previous);
        }
        impl_->last_access[vba] = index;
    }
    block_index_ = checked_add(
        block_index_, record.length, "mixed feature total blocks");
}

MixedFeatureSummary MixedFeatureCollector::finish() {
    MixedFeatureSummary summary;
    summary.enabled = true;
    summary.total_blocks = block_index_;
    summary.input_requests = request_count_;
    summary.tracked_vbas = impl_->last_access.size();
    summary.invalidation_count = impl_->invalidation_times.size();
    summary.window_size_seconds = window_seconds_;
    summary.avg_request_size = request_count_ == 0
        ? 0.0
        : static_cast<double>(block_index_) /
              static_cast<double>(request_count_);
    const uint64_t ratio_denominator =
        request_count_ > 1 ? request_count_ - 1 : 1;
    summary.sequential_ratio = static_cast<double>(sequential_count_) /
                               static_cast<double>(ratio_denominator);
    summary.write_blocks_per_window = window_counts_;

    std::sort(
        impl_->invalidation_times.begin(),
        impl_->invalidation_times.end());
    const size_t points = std::min<size_t>(
        static_cast<size_t>(quantiles_), impl_->invalidation_times.size());
    summary.bit_invalidation_times.reserve(points);
    summary.bit_cdf_probs.reserve(points);
    for (size_t index = 0; index < points; ++index) {
        size_t sample = 0;
        if (points > 1) {
            const size_t span = impl_->invalidation_times.size() - 1;
            const size_t denominator = points - 1;
            sample = index * (span / denominator) +
                     (index * (span % denominator)) / denominator;
        }
        summary.bit_invalidation_times.push_back(
            impl_->invalidation_times[sample]);
        summary.bit_cdf_probs.push_back(
            static_cast<double>(sample + 1) /
            static_cast<double>(impl_->invalidation_times.size()));
    }
    return summary;
}

uint64_t MixedFeatureCollector::total_blocks() const {
    return block_index_;
}

uint64_t MixedFeatureCollector::input_requests() const {
    return request_count_;
}

uint64_t MixedFeatureCollector::tracked_vbas() const {
    return impl_->last_access.size();
}

uint64_t MixedFeatureCollector::invalidation_count() const {
    return impl_->invalidation_times.size();
}

void print_mixed_features_json(const MixedFeatureSummary& summary) {
    if (!summary.enabled) {
        return;
    }
    std::cout << std::setprecision(17)
              << "mixed_features_json: {"
              << "\"schema\":\"mixed-features-v1\""
              << ",\"collection_mode\":\"cpp-file-replay\""
              << ",\"total_blocks\":" << summary.total_blocks
              << ",\"input_request_count\":" << summary.input_requests
              << ",\"tracked_vba_count\":" << summary.tracked_vbas
              << ",\"bit_invalidation_count\":" << summary.invalidation_count
              << ",\"window_size_seconds\":" << summary.window_size_seconds
              << ",\"avg_request_size\":" << summary.avg_request_size
              << ",\"sequential_ratio\":" << summary.sequential_ratio
              << ",\"write_blocks_per_window\":[";
    for (
        size_t index = 0;
        index < summary.write_blocks_per_window.size();
        ++index
    ) {
        if (index) {
            std::cout << ',';
        }
        std::cout << summary.write_blocks_per_window[index];
    }
    std::cout << "],\"bit_invalidation_times\":[";
    for (
        size_t index = 0;
        index < summary.bit_invalidation_times.size();
        ++index
    ) {
        if (index) {
            std::cout << ',';
        }
        std::cout << summary.bit_invalidation_times[index];
    }
    std::cout << "],\"bit_cdf_probs\":[";
    for (size_t index = 0; index < summary.bit_cdf_probs.size(); ++index) {
        if (index) {
            std::cout << ',';
        }
        std::cout << summary.bit_cdf_probs[index];
    }
    std::cout << "]}\n";
}

}  // namespace wasp_features
