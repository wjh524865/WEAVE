#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace wasp { namespace trace {
// WASPSEV2 identifies a volume, not a destination SSD. The file association
// supplies the destination; the address is always measured in 4 KiB pages.
struct SSDEvent {
    uint8_t kind = 0;
    uint32_t volume_id = 0;
    uint64_t lba_4k = 0, length_4k = 0;
    uint64_t global_vba() const { return (uint64_t(volume_id) << 40) | lba_4k; }
};
class SSDEventReader {
public:
    explicit SSDEventReader(const std::string& path) : input_(path.c_str(), std::ios::binary) {
        char header[8];
        if (!input_ || !input_.read(header, sizeof(header)) || std::memcmp(header, "WASPSEV2", 8))
            throw std::runtime_error("invalid or unreadable SSD event header: " + path);
    }
    bool next(SSDEvent& event) {
        unsigned char bytes[24];
        input_.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
        if (input_.gcount() == 0 && input_.eof()) return false;
        if (input_.gcount() != sizeof(bytes)) throw std::runtime_error("truncated SSD event record");
        if (bytes[1] || bytes[2] || bytes[3]) throw std::runtime_error("invalid SSD event padding");
        event.kind = bytes[0];
        event.volume_id = static_cast<uint32_t>(decode(bytes + 4, 4));
        event.lba_4k = decode(bytes + 8, 8);
        event.length_4k = decode(bytes + 16, 8);
        const uint64_t limit = uint64_t(1) << 40;
        if (event.kind < 1 || event.kind > 3 || event.volume_id >= (uint32_t(1) << 24) - 1 ||
            !event.length_4k || event.lba_4k >= limit || event.length_4k > limit - event.lba_4k)
            throw std::runtime_error("invalid SSD event kind, volume, or extent");
        return true;
    }
private:
    static uint64_t decode(const unsigned char* bytes, unsigned count) {
        uint64_t value = 0;
        for (unsigned i = 0; i < count; ++i) value |= uint64_t(bytes[i]) << (8 * i);
        return value;
    }
    std::ifstream input_;
};
} }
