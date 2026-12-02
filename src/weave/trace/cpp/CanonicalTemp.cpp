#include "CanonicalTemp.hpp"

#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wasp_trace {
namespace {

const char* const TEMP_HEADER_PREFIX = "# wasp-temp-v2 ";

uint64_t parse_u64_span(
    const std::string& text,
    size_t start,
    size_t end,
    const std::string& label) {
    if (start >= end || end > text.size()) {
        throw std::runtime_error(label + " is empty");
    }
    uint64_t value = 0;
    for (size_t index = start; index < end; ++index) {
        const char ch = text[index];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(label + " is not an unsigned integer");
        }
        const uint32_t digit = static_cast<uint32_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
            throw std::runtime_error(label + " overflows uint64");
        }
        value = value * 10ULL + digit;
    }
    return value;
}

uint64_t parse_u64(const std::string& text, const std::string& label) {
    return parse_u64_span(text, 0, text.size(), label);
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t tab = line.find('\t', start);
        fields.push_back(line.substr(
            start,
            tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) {
            return fields;
        }
        start = tab + 1;
    }
}

void split_six_fields(
    const std::string& line,
    size_t starts[6],
    size_t ends[6]) {
    size_t start = 0;
    for (size_t field = 0; field < 5; ++field) {
        const size_t tab = line.find('\t', start);
        if (tab == std::string::npos) {
            throw std::runtime_error(
                "canonical temp requires six tab-separated fields");
        }
        starts[field] = start;
        ends[field] = tab;
        start = tab + 1;
    }
    if (line.find('\t', start) != std::string::npos) {
        throw std::runtime_error(
            "canonical temp requires six tab-separated fields");
    }
    starts[5] = start;
    ends[5] = line.size();
}

uint8_t hex_nibble(char ch) {
    if (ch >= '0' && ch <= '9') {
        return static_cast<uint8_t>(ch - '0');
    }
    if (ch >= 'a' && ch <= 'f') {
        return static_cast<uint8_t>(ch - 'a' + 10);
    }
    if (ch >= 'A' && ch <= 'F') {
        return static_cast<uint8_t>(ch - 'A' + 10);
    }
    throw std::runtime_error("manifest contains invalid hexadecimal text");
}

std::string hex_decode(const std::string& encoded) {
    if (encoded.size() % 2 != 0) {
        throw std::runtime_error("manifest hexadecimal field has odd length");
    }
    std::string decoded;
    decoded.reserve(encoded.size() / 2);
    for (size_t index = 0; index < encoded.size(); index += 2) {
        decoded.push_back(static_cast<char>(
            (hex_nibble(encoded[index]) << 4) |
            hex_nibble(encoded[index + 1])));
    }
    return decoded;
}

bool is_leap_year(int64_t year) {
    return year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
}

int days_in_month(int64_t year, int month) {
    static const int DAYS[] = {
        31, 28, 31, 30, 31, 30,
        31, 31, 30, 31, 30, 31,
    };
    return month == 2 && is_leap_year(year) ? 29 : DAYS[month - 1];
}

int64_t days_from_civil(int64_t year, unsigned month, unsigned day) {
    year -= month <= 2;
    const int64_t era = (year >= 0 ? year : year - 399) / 400;
    const unsigned year_of_era = static_cast<unsigned>(year - era * 400);
    const int shifted_month = static_cast<int>(month) + (month > 2 ? -3 : 9);
    const unsigned day_of_year = static_cast<unsigned>(
        (153 * shifted_month + 2) / 5) + day - 1;
    const unsigned day_of_era =
        year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    return era * 146097 + static_cast<int64_t>(day_of_era) - 719468;
}

int fixed_digits(
    const std::string& text,
    size_t start,
    size_t count,
    size_t end,
    const std::string& label) {
    if (end > text.size() || start > end || count > end - start) {
        throw std::runtime_error("truncated timestamp in " + label);
    }
    int value = 0;
    for (size_t index = start; index < start + count; ++index) {
        if (text[index] < '0' || text[index] > '9') {
            throw std::runtime_error("invalid timestamp in " + label);
        }
        value = value * 10 + static_cast<int>(text[index] - '0');
    }
    return value;
}

int64_t parse_timestamp_us_span(
    const std::string& text,
    size_t start,
    size_t end,
    const std::string& label) {
    const size_t length = end >= start ? end - start : 0;
    if (
        end > text.size() || length < 19 || length > 26 ||
        text[start + 4] != '-' || text[start + 7] != '-' ||
        text[start + 10] != ' ' || text[start + 13] != ':' ||
        text[start + 16] != ':'
    ) {
        throw std::runtime_error("unsupported timestamp format in " + label);
    }
    const int64_t year = fixed_digits(text, start, 4, end, label);
    const int month = fixed_digits(text, start + 5, 2, end, label);
    const int day = fixed_digits(text, start + 8, 2, end, label);
    const int hour = fixed_digits(text, start + 11, 2, end, label);
    const int minute = fixed_digits(text, start + 14, 2, end, label);
    const int second = fixed_digits(text, start + 17, 2, end, label);
    if (
        year < 1 || month < 1 || month > 12 || day < 1 ||
        day > days_in_month(year, month) || hour > 23 || minute > 59 ||
        second > 59
    ) {
        throw std::runtime_error("timestamp is out of range in " + label);
    }
    int64_t micros = 0;
    if (length > 19) {
        if (text[start + 19] != '.' || length == 20) {
            throw std::runtime_error("invalid fractional timestamp in " + label);
        }
        int digits = 0;
        for (size_t index = start + 20; index < end; ++index) {
            if (text[index] < '0' || text[index] > '9') {
                throw std::runtime_error(
                    "invalid fractional timestamp in " + label);
            }
            micros = micros * 10 + static_cast<int64_t>(text[index] - '0');
            ++digits;
        }
        while (digits++ < 6) {
            micros *= 10;
        }
    }
    const int64_t days = days_from_civil(
        year, static_cast<unsigned>(month), static_cast<unsigned>(day));
    const int64_t seconds =
        days * 86400LL + hour * 3600LL + minute * 60LL + second;
    if (
        seconds > std::numeric_limits<int64_t>::max() / 1000000LL ||
        seconds < std::numeric_limits<int64_t>::min() / 1000000LL
    ) {
        throw std::runtime_error("timestamp overflows int64 in " + label);
    }
    return seconds * 1000000LL + micros;
}

int64_t parse_timestamp_us(const std::string& text, const std::string& label) {
    return parse_timestamp_us_span(text, 0, text.size(), label);
}

bool record_less(
    const CanonicalTempRecord& left,
    const CanonicalTempRecord& right) {
    if (left.timestamp_us != right.timestamp_us) {
        return left.timestamp_us < right.timestamp_us;
    }
    if (left.source_sequence != right.source_sequence) {
        return left.source_sequence < right.source_sequence;
    }
    if (left.fragment_index != right.fragment_index) {
        return left.fragment_index < right.fragment_index;
    }
    if (left.merge_rank != right.merge_rank) {
        return left.merge_rank < right.merge_rank;
    }
    if (*left.disk_id != *right.disk_id) {
        return *left.disk_id < *right.disk_id;
    }
    if (left.lba != right.lba) {
        return left.lba < right.lba;
    }
    return left.source_index < right.source_index;
}

void validate_temp_header(const std::string& line) {
    std::istringstream tokens(line.substr(std::string(TEMP_HEADER_PREFIX).size()));
    std::map<std::string, std::string> values;
    std::string token;
    while (tokens >> token) {
        const size_t separator = token.find('=');
        if (separator != std::string::npos) {
            const std::string key = token.substr(0, separator);
            if (!values.insert(std::make_pair(
                    key, token.substr(separator + 1))).second) {
                throw std::runtime_error(
                    "canonical temp header contains a duplicate field: " + key);
            }
        }
    }
    if (
        values["block_size_bytes"] != "4096" ||
        values["chunk_size_blocks"] != "256"
    ) {
        throw std::runtime_error(
            "canonical temp requires 4 KiB/256-block geometry");
    }
}

class TempReader {
public:
    TempReader(
        const CanonicalTempSource& source,
        size_t source_index,
        int64_t time_start_us,
        int64_t time_end_us)
        : source_(source),
          source_index_(source_index),
          input_(source.temp_path.c_str()),
          time_start_us_(time_start_us),
          time_end_us_(time_end_us),
          line_number_(0),
          saw_header_(false),
          saw_data_(false),
          have_previous_(false),
          exhausted_(false) {
        if (!input_) {
            throw std::runtime_error(
                "cannot open canonical temp: " + source.temp_path);
        }
    }

    bool next(CanonicalTempRecord& output) {
        if (exhausted_) {
            return false;
        }
        std::string line;
        while (std::getline(input_, line)) {
            ++line_number_;
            if (line.empty()) {
                continue;
            }
            if (line.compare(0, std::string(TEMP_HEADER_PREFIX).size(),
                             TEMP_HEADER_PREFIX) == 0) {
                if (saw_header_ || saw_data_) {
                    fail("temp header must appear once before data");
                }
                try {
                    validate_temp_header(line);
                } catch (const std::runtime_error& error) {
                    fail(error.what());
                }
                saw_header_ = true;
                continue;
            }
            if (!saw_header_) {
                fail("canonical temp is missing a wasp-temp-v2 header");
            }
            saw_data_ = true;
            CanonicalTempRecord record;
            size_t starts[6];
            size_t ends[6];
            try {
                split_six_fields(line, starts, ends);
                record.timestamp_us = parse_timestamp_us_span(
                    line, starts[0], ends[0], "temp timestamp");
                if (
                    !source_.has_disk ||
                    ends[1] - starts[1] != source_.disk_id.size() ||
                    line.compare(
                        starts[1], ends[1] - starts[1], source_.disk_id) != 0
                ) {
                    throw std::runtime_error(
                        "temp disk id does not match manifest");
                }
                record.lba = parse_u64_span(
                    line, starts[2], ends[2], "temp lba");
                record.length = parse_u64_span(
                    line, starts[3], ends[3], "temp length");
                record.source_sequence = parse_u64_span(
                    line, starts[4], ends[4], "source_sequence");
                record.fragment_index = parse_u64_span(
                    line, starts[5], ends[5], "fragment_index");
            } catch (const std::runtime_error& error) {
                fail(error.what());
            }
            record.numeric_disk_id = source_.numeric_disk_id;
            record.source_index = source_index_;
            record.merge_rank = source_.merge_rank;
            record.disk_id = &source_.disk_id;
            if (
                record.length == 0 || record.lba >= CANONICAL_LBA_LIMIT ||
                record.length > CANONICAL_LBA_LIMIT - record.lba
            ) {
                fail("temp extent exceeds the valid 40-bit LBA range");
            }
            if (have_previous_ && record_less(record, previous_)) {
                fail("temp records are not ordered by the canonical merge key");
            }
            previous_ = record;
            have_previous_ = true;
            if (record.timestamp_us < time_start_us_) {
                continue;
            }
            if (record.timestamp_us > time_end_us_) {
                exhausted_ = true;
                return false;
            }
            output = record;
            return true;
        }
        exhausted_ = true;
        if (!saw_header_) {
            throw std::runtime_error(
                "canonical temp has no wasp-temp-v2 header: " +
                source_.temp_path);
        }
        return false;
    }

private:
    const CanonicalTempSource& source_;
    size_t source_index_;
    std::ifstream input_;
    int64_t time_start_us_;
    int64_t time_end_us_;
    size_t line_number_;
    bool saw_header_;
    bool saw_data_;
    bool have_previous_;
    CanonicalTempRecord previous_;
    bool exhausted_;

    void fail(const std::string& message) const {
        throw std::runtime_error(
            message + " at " + source_.temp_path + ":" +
            std::to_string(line_number_));
    }
};

struct RecordGreater {
    bool operator()(
        const CanonicalTempRecord& left,
        const CanonicalTempRecord& right) const {
        return record_less(right, left);
    }
};

}  // namespace

uint64_t parse_decimal_u64(
    const std::string& text,
    const std::string& label) {
    return parse_u64(text, label);
}

std::vector<std::string> split_tab_fields(const std::string& line) {
    return split_tabs(line);
}

std::string decode_hex_text(const std::string& encoded) {
    return hex_decode(encoded);
}

int64_t parse_trace_timestamp_us(
    const std::string& text,
    const std::string& label) {
    return parse_timestamp_us(text, label);
}

class CanonicalTempMerger::Impl {
public:
    Impl(
        const std::vector<CanonicalTempSource>& sources,
        int64_t time_start_us,
        int64_t time_end_us)
        : sources_(sources) {
        if (time_end_us < time_start_us) {
            throw std::runtime_error(
                "canonical temp time_end precedes time_start");
        }
        std::map<std::string, uint64_t> disks_by_name;
        std::map<uint64_t, std::string> names_by_disk;
        std::set<std::string> temp_paths;
        for (size_t index = 0; index < sources_.size(); ++index) {
            const CanonicalTempSource& source = sources_[index];
            if (
                source.temp_path.empty() ||
                source.numeric_disk_id > MAX_CANONICAL_DISK_ID ||
                source.has_disk != !source.disk_id.empty()
            ) {
                throw std::runtime_error("invalid canonical temp source");
            }
            if (!temp_paths.insert(source.temp_path).second) {
                throw std::runtime_error(
                    "canonical temp source path is repeated");
            }
            if (source.has_disk) {
                const std::map<std::string, uint64_t>::const_iterator named =
                    disks_by_name.find(source.disk_id);
                const std::map<uint64_t, std::string>::const_iterator numbered =
                    names_by_disk.find(source.numeric_disk_id);
                if (
                    (named != disks_by_name.end() &&
                     named->second != source.numeric_disk_id) ||
                    (numbered != names_by_disk.end() &&
                     numbered->second != source.disk_id)
                ) {
                    throw std::runtime_error(
                        "canonical disk-id mapping is not one-to-one");
                }
                disks_by_name[source.disk_id] = source.numeric_disk_id;
                names_by_disk[source.numeric_disk_id] = source.disk_id;
            }
        }
        readers_.reserve(sources_.size());
        for (size_t index = 0; index < sources_.size(); ++index) {
            readers_.push_back(std::unique_ptr<TempReader>(new TempReader(
                sources_[index], index, time_start_us, time_end_us)));
            CanonicalTempRecord record;
            if (readers_.back()->next(record)) {
                heap_.push(record);
            }
        }
    }

    bool next(CanonicalTempRecord& output) {
        if (heap_.empty()) {
            return false;
        }
        const CanonicalTempRecord current = heap_.top();
        heap_.pop();
        CanonicalTempRecord next_record;
        if (readers_[current.source_index]->next(next_record)) {
            heap_.push(next_record);
        }
        output = current;
        return true;
    }

private:
    std::vector<CanonicalTempSource> sources_;
    std::vector<std::unique_ptr<TempReader> > readers_;
    std::priority_queue<
        CanonicalTempRecord,
        std::vector<CanonicalTempRecord>,
        RecordGreater
    > heap_;
};

CanonicalTempMerger::CanonicalTempMerger(
    const std::vector<CanonicalTempSource>& sources,
    int64_t time_start_us,
    int64_t time_end_us)
    : impl_(new Impl(sources, time_start_us, time_end_us)) {}

CanonicalTempMerger::~CanonicalTempMerger() {}

bool CanonicalTempMerger::next(CanonicalTempRecord& output) {
    return impl_->next(output);
}

}  // namespace wasp_trace
