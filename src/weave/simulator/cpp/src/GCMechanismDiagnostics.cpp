#include "GCMechanismDiagnostics.hpp"

#include "Simulator.hpp"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace wasp {

namespace {

const char* LABEL_HEADER =
    "# wasp-gc-support-labels-v1 chunk_pages=256 dimensions=17";
const uint64_t LBA_MASK = (1ULL << LBA_BITS) - 1ULL;
const uint64_t SEGMENT_INDEX_BITS = 32;
const uint32_t MIXING_EDGES_PPM[] = {
    1000, 5000, 10000, 25000, 50000,
    100000, 150000, 200000, 250000,
};

uint64_t parse_u64(const std::string& text, const std::string& context) {
    if (text.empty() || text[0] == '-') {
        throw std::invalid_argument("invalid diagnostic label " + context);
    }
    size_t parsed = 0;
    uint64_t value = 0;
    try {
        value = std::stoull(text, &parsed, 0);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid diagnostic label " + context);
    }
    if (parsed != text.size()) {
        throw std::invalid_argument("invalid diagnostic label " + context);
    }
    return value;
}

void require_tab_end(std::istringstream& row, const std::string& context) {
    std::string extra;
    if (row >> extra) {
        throw std::invalid_argument("extra diagnostic label field at " + context);
    }
}

template <size_t N>
void write_u64_array(
    std::ostream& output,
    const std::array<uint64_t, N>& values) {
    output << '[';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) {
            output << ',';
        }
        output << values[index];
    }
    output << ']';
}

}  // namespace

GCMechanismDiagnostics::BandSupport::BandSupport()
    : counts(), labeled_pages(0), unknown_pages(0) {
    counts.fill(0);
}

void GCMechanismDiagnostics::BandSupport::clear() {
    counts.fill(0);
    labeled_pages = 0;
    unknown_pages = 0;
}

GCMechanismDiagnostics::MixingBucket::MixingBucket()
    : victims(0), copied_pages(0), reclaimed_pages(0), live_pages(0) {}

GCMechanismDiagnostics::SourceStats::SourceStats()
    : victims(0),
      copied_pages(0),
      reclaimed_pages(0),
      erased_pages(0),
      fill_labeled_pages(0),
      fill_unknown_pages(0),
      survivor_labeled_pages(0),
      survivor_unknown_pages(0),
      fill_mixing_weighted_sum(0.0L),
      fill_mixing_weight(0.0L),
      survivor_mixing_weighted_sum(0.0L),
      survivor_mixing_weight(0.0L),
      seal_age_log2_hist(),
      fill_mixing_buckets(),
      fill_bit_pages(),
      survivor_bit_pages() {
    seal_age_log2_hist.fill(0);
    fill_bit_pages.fill(0);
    survivor_bit_pages.fill(0);
}

GCMechanismDiagnostics::GCMechanismDiagnostics(
    const std::string& labels_path,
    const std::string& output_path,
    uint32_t physical_segment_count,
    uint32_t physical_segment_size)
    : output_path_(output_path),
      physical_segment_size_(physical_segment_size),
      volume_segment_counts_(),
      support_masks_(),
      band_support_(physical_segment_count),
      sources_(),
      measurement_sources_(),
      measuring_(false),
      labeled_appends_(0),
      unknown_appends_(0) {
    std::ifstream input(labels_path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open GC mechanism labels: " + labels_path);
    }
    std::string line;
    if (!std::getline(input, line) || line != LABEL_HEADER) {
        throw std::invalid_argument("invalid GC mechanism label header");
    }
    uint64_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            continue;
        }
        std::istringstream row(line);
        std::string kind;
        std::string first;
        std::string second;
        std::string third;
        row >> kind >> first >> second;
        const std::string context =
            labels_path + ":" + std::to_string(line_number);
        if (kind == "V") {
            if (first.empty() || second.empty()) {
                throw std::invalid_argument("short V row at " + context);
            }
            require_tab_end(row, context);
            const uint64_t volume = parse_u64(first, context);
            const uint64_t count = parse_u64(second, context);
            if (volume > MAX_DISK_NUM || count == 0 ||
                count > std::numeric_limits<uint32_t>::max() ||
                !volume_segment_counts_.emplace(
                    static_cast<uint32_t>(volume),
                    static_cast<uint32_t>(count)).second) {
                throw std::invalid_argument("invalid/duplicate V row at " + context);
            }
        } else if (kind == "S") {
            row >> third;
            if (first.empty() || second.empty() || third.empty()) {
                throw std::invalid_argument("short S row at " + context);
            }
            require_tab_end(row, context);
            const uint64_t volume = parse_u64(first, context);
            const uint64_t segment = parse_u64(second, context);
            const uint64_t mask = parse_u64(third, context);
            const std::unordered_map<uint32_t, uint32_t>::const_iterator geometry =
                volume_segment_counts_.find(static_cast<uint32_t>(volume));
            if (volume > MAX_DISK_NUM || geometry == volume_segment_counts_.end() ||
                segment >= geometry->second || mask == 0 || mask >= (1ULL << 17)) {
                throw std::invalid_argument("invalid S row at " + context);
            }
            const uint64_t key = (volume << SEGMENT_INDEX_BITS) | segment;
            if (!support_masks_.emplace(key, static_cast<uint32_t>(mask)).second) {
                throw std::invalid_argument("duplicate S row at " + context);
            }
        } else {
            throw std::invalid_argument("unknown diagnostic label row at " + context);
        }
    }
    if (volume_segment_counts_.empty() || support_masks_.empty()) {
        throw std::invalid_argument("GC mechanism labels are empty");
    }
}

uint32_t GCMechanismDiagnostics::support_mask(uint64_t vba, bool* known) const {
    const uint32_t volume = static_cast<uint32_t>(vba >> LBA_BITS);
    const std::unordered_map<uint32_t, uint32_t>::const_iterator geometry =
        volume_segment_counts_.find(volume);
    if (geometry == volume_segment_counts_.end()) {
        *known = false;
        return 0;
    }
    const uint64_t lba = vba & LBA_MASK;
    const uint32_t segment = static_cast<uint32_t>(
        (lba / 256ULL) % static_cast<uint64_t>(geometry->second));
    const uint64_t key =
        (static_cast<uint64_t>(volume) << SEGMENT_INDEX_BITS) | segment;
    const std::unordered_map<uint64_t, uint32_t>::const_iterator found =
        support_masks_.find(key);
    if (found == support_masks_.end()) {
        *known = false;
        return 0;
    }
    *known = true;
    return found->second;
}

void GCMechanismDiagnostics::record_append(
    uint32_t physical_segment_id,
    uint64_t vba) {
    if (physical_segment_id >= band_support_.size()) {
        throw std::logic_error("diagnostic physical segment id is out of range");
    }
    BandSupport& band = band_support_[physical_segment_id];
    bool known = false;
    const uint32_t mask = support_mask(vba, &known);
    if (!known) {
        ++band.unknown_pages;
        ++unknown_appends_;
        return;
    }
    ++band.labeled_pages;
    ++labeled_appends_;
    for (uint32_t bit = 0; bit < SUPPORT_DIMENSIONS; ++bit) {
        if (mask & (1U << bit)) {
            ++band.counts[bit];
        }
    }
}

double GCMechanismDiagnostics::normalized_mixing(
    const std::array<uint32_t, SUPPORT_DIMENSIONS>& counts,
    uint32_t labeled_pages) {
    if (labeled_pages == 0) {
        return 0.0;
    }
    long double disagreement = 0.0L;
    for (uint32_t bit = 0; bit < SUPPORT_DIMENSIONS; ++bit) {
        disagreement +=
            static_cast<long double>(counts[bit]) *
            static_cast<long double>(labeled_pages - counts[bit]);
    }
    const long double n = static_cast<long double>(labeled_pages);
    return static_cast<double>(
        disagreement / (static_cast<long double>(SUPPORT_DIMENSIONS) * n * n));
}

uint32_t GCMechanismDiagnostics::mixing_bucket(double value) {
    const double ppm = value * 1000000.0;
    for (uint32_t index = 0; index + 1 < MIXING_BUCKETS; ++index) {
        if (ppm < MIXING_EDGES_PPM[index]) {
            return index;
        }
    }
    return MIXING_BUCKETS - 1;
}

uint32_t GCMechanismDiagnostics::age_bucket(uint64_t age) {
    uint32_t bucket = 0;
    while (age > 1 && bucket + 1 < AGE_BUCKETS) {
        age >>= 1;
        ++bucket;
    }
    return bucket;
}

void GCMechanismDiagnostics::record_victim(
    uint32_t physical_segment_id,
    uint8_t source_class,
    uint32_t used_pages,
    uint32_t live_pages,
    uint32_t invalid_pages,
    uint64_t seal_age_writes,
    const uint64_t* physical_slots) {
    if (source_class == 0 || source_class >= sources_.size()) {
        throw std::logic_error("GC diagnostic observed an unknown source class");
    }
    if (used_pages > physical_segment_size_ ||
        live_pages + invalid_pages != used_pages) {
        throw std::logic_error("diagnostic victim geometry is inconsistent");
    }
    if (physical_segment_id >= band_support_.size()) {
        throw std::logic_error("diagnostic victim segment id is out of range");
    }
    const BandSupport& fill = band_support_[physical_segment_id];
    if (fill.labeled_pages + fill.unknown_pages != used_pages) {
        throw std::logic_error("diagnostic fill accounting differs from victim usage");
    }

    std::array<uint32_t, SUPPORT_DIMENSIONS> survivor_counts;
    survivor_counts.fill(0);
    uint32_t survivor_labeled = 0;
    uint32_t survivor_unknown = 0;
    for (uint32_t offset = 0; offset < used_pages; ++offset) {
        const uint64_t vba = physical_slots[offset];
        if (vba == INVALID_VBA) {
            continue;
        }
        bool known = false;
        const uint32_t mask = support_mask(vba, &known);
        if (!known) {
            ++survivor_unknown;
            continue;
        }
        ++survivor_labeled;
        for (uint32_t bit = 0; bit < SUPPORT_DIMENSIONS; ++bit) {
            if (mask & (1U << bit)) {
                ++survivor_counts[bit];
            }
        }
    }
    if (survivor_labeled + survivor_unknown != live_pages) {
        throw std::logic_error("diagnostic survivor accounting differs from victim live pages");
    }

    const double fill_mixing = normalized_mixing(fill.counts, fill.labeled_pages);
    const double survivor_mixing =
        normalized_mixing(survivor_counts, survivor_labeled);
    SourceStats* targets[2] = {
        &sources_[source_class],
        measuring_ ? &measurement_sources_[source_class] : NULL,
    };
    for (uint32_t view = 0; view < 2; ++view) {
        if (targets[view] == NULL) {
            continue;
        }
        SourceStats& stats = *targets[view];
        ++stats.victims;
        stats.copied_pages += live_pages;
        stats.reclaimed_pages += invalid_pages;
        stats.erased_pages += used_pages;
        stats.fill_labeled_pages += fill.labeled_pages;
        stats.fill_unknown_pages += fill.unknown_pages;
        stats.survivor_labeled_pages += survivor_labeled;
        stats.survivor_unknown_pages += survivor_unknown;
        stats.fill_mixing_weighted_sum +=
            static_cast<long double>(fill_mixing) * fill.labeled_pages;
        stats.fill_mixing_weight += fill.labeled_pages;
        stats.survivor_mixing_weighted_sum +=
            static_cast<long double>(survivor_mixing) * survivor_labeled;
        stats.survivor_mixing_weight += survivor_labeled;
        ++stats.seal_age_log2_hist[age_bucket(seal_age_writes)];
        MixingBucket& bucket = stats.fill_mixing_buckets[
            mixing_bucket(fill_mixing)];
        ++bucket.victims;
        bucket.copied_pages += live_pages;
        bucket.reclaimed_pages += invalid_pages;
        bucket.live_pages += live_pages;
        for (uint32_t bit = 0; bit < SUPPORT_DIMENSIONS; ++bit) {
            stats.fill_bit_pages[bit] += fill.counts[bit];
            stats.survivor_bit_pages[bit] += survivor_counts[bit];
        }
    }
}

void GCMechanismDiagnostics::begin_measurement() {
    measuring_ = true;
}

void GCMechanismDiagnostics::reset_physical_segment(uint32_t physical_segment_id) {
    if (physical_segment_id >= band_support_.size()) {
        throw std::logic_error("diagnostic reset segment id is out of range");
    }
    band_support_[physical_segment_id].clear();
}

void GCMechanismDiagnostics::write_result(uint64_t simulator_gc_writes) const {
    std::ofstream output(output_path_.c_str(), std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot write GC mechanism diagnostics: " + output_path_);
    }
    uint64_t classified = 0;
    for (uint32_t source = 1; source <= MAX_CLASSES; ++source) {
        classified += sources_[source].copied_pages;
    }
    if (classified != simulator_gc_writes) {
        throw std::logic_error(
            "diagnostic class copies do not equal simulator GC writes");
    }
    output << std::setprecision(17)
           << "{\"schema\":\"wasp-gc-mechanism-v2\""
           << ",\"support_dimensions\":" << SUPPORT_DIMENSIONS
           << ",\"physical_segment_size_pages\":" << physical_segment_size_
           << ",\"labeled_segments\":" << support_masks_.size()
           << ",\"labeled_appends\":" << labeled_appends_
           << ",\"unknown_appends\":" << unknown_appends_
           << ",\"simulator_gc_write_pages\":" << simulator_gc_writes
           << ",\"classified_gc_write_pages\":" << classified
           << ",\"measurement_started\":" << (measuring_ ? "true" : "false")
           << ",\"mixing_bucket_upper_ppm\":[";
    for (uint32_t index = 0; index + 1 < MIXING_BUCKETS; ++index) {
        if (index) output << ',';
        output << MIXING_EDGES_PPM[index];
    }
    output << ",250001],\"sources\":";
    write_sources(output, sources_);
    output << ",\"measurement_sources\":";
    write_sources(output, measurement_sources_);
    output << "}\n";
    output.flush();
    if (!output) {
        throw std::runtime_error(
            "failed while writing GC mechanism diagnostics: " + output_path_);
    }
}

void GCMechanismDiagnostics::write_sources(
    std::ostream& output, const SourceTable& table) {
    output << '[';
    bool first = true;
    for (uint32_t source = 1; source <= MAX_CLASSES; ++source) {
        const SourceStats& stats = table[source];
        if (stats.victims == 0) {
            continue;
        }
        if (!first) output << ',';
        first = false;
        output << "{\"class_id\":" << source
               << ",\"victims\":" << stats.victims
               << ",\"copied_pages\":" << stats.copied_pages
               << ",\"reclaimed_pages\":" << stats.reclaimed_pages
               << ",\"erased_pages\":" << stats.erased_pages
               << ",\"fill_labeled_pages\":" << stats.fill_labeled_pages
               << ",\"fill_unknown_pages\":" << stats.fill_unknown_pages
               << ",\"survivor_labeled_pages\":" << stats.survivor_labeled_pages
               << ",\"survivor_unknown_pages\":" << stats.survivor_unknown_pages
               << ",\"fill_mixing_mean\":"
               << (stats.fill_mixing_weight == 0.0L ? 0.0L :
                   stats.fill_mixing_weighted_sum / stats.fill_mixing_weight)
               << ",\"survivor_mixing_mean\":"
               << (stats.survivor_mixing_weight == 0.0L ? 0.0L :
                   stats.survivor_mixing_weighted_sum / stats.survivor_mixing_weight)
               << ",\"seal_age_log2_hist\":";
        write_u64_array(output, stats.seal_age_log2_hist);
        output << ",\"fill_mixing_buckets\":[";
        for (uint32_t bucket = 0; bucket < MIXING_BUCKETS; ++bucket) {
            if (bucket) output << ',';
            const MixingBucket& row = stats.fill_mixing_buckets[bucket];
            output << "{\"victims\":" << row.victims
                   << ",\"copied_pages\":" << row.copied_pages
                   << ",\"reclaimed_pages\":" << row.reclaimed_pages
                   << ",\"live_pages\":" << row.live_pages << '}';
        }
        output << "],\"fill_bit_pages\":";
        write_u64_array(output, stats.fill_bit_pages);
        output << ",\"survivor_bit_pages\":";
        write_u64_array(output, stats.survivor_bit_pages);
        output << '}';
    }
    output << ']';
}

}  // namespace wasp
