#ifndef WASP_TRACE_PAGE_BITMAP_HPP
#define WASP_TRACE_PAGE_BITMAP_HPP

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace wasp_trace {
// Exact touched-page membership shared by frozen-trace filtering and summaries.
class SparseBitmap {
public:
    SparseBitmap(const std::string& path, std::uint64_t bits)
        : fd_(-1), words_(nullptr), word_count_(bits / 64 + (bits % 64 != 0)), byte_count_(0) {
        if (!word_count_ || word_count_ > std::numeric_limits<std::size_t>::max() / 8 ||
            word_count_ > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) / 8)
            throw std::runtime_error("bitmap size is invalid");
        byte_count_ = static_cast<std::size_t>(word_count_ * 8);
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd_ < 0) throw std::runtime_error("cannot create bitmap: " + std::string(std::strerror(errno)));
        if (::ftruncate(fd_, static_cast<off_t>(byte_count_))) {
            ::close(fd_); throw std::runtime_error("cannot size bitmap");
        }
        void* address = ::mmap(nullptr, byte_count_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (address == MAP_FAILED) { ::close(fd_); throw std::runtime_error("cannot mmap bitmap"); }
        words_ = static_cast<std::uint64_t*>(address);
    }
    SparseBitmap(const SparseBitmap&) = delete;
    SparseBitmap& operator=(const SparseBitmap&) = delete;
    ~SparseBitmap() { if (words_) ::munmap(words_, byte_count_); if (fd_ >= 0) ::close(fd_); }
    std::uint64_t bytes() const { return byte_count_; }
    bool test(std::uint64_t bit) const {
        if (bit / 64 >= word_count_) throw std::runtime_error("bitmap bit is out of range");
        return (words_[bit / 64] & (std::uint64_t(1) << (bit % 64))) != 0;
    }
    std::uint64_t mark_range(std::uint64_t first, std::uint64_t last) {
        return range(first, last, true);
    }
    std::uint64_t count_range(std::uint64_t first, std::uint64_t last) const {
        return range(first, last, false);
    }
    template <typename Visitor>
    void for_each_run(std::uint64_t first, std::uint64_t last, Visitor visitor) const {
        if (first > last || last / 64 >= word_count_)
            throw std::runtime_error("bitmap run query is out of range");
        std::uint64_t cursor = first;
        while (cursor <= last) {
            const std::uint64_t word = words_[cursor / 64] & (~std::uint64_t(0) << (cursor % 64));
            if (!word) { cursor = (cursor / 64 + 1) * 64; continue; }
            cursor = (cursor / 64) * 64 + __builtin_ctzll(word);
            if (cursor > last) break;
            const std::uint64_t start = cursor;
            while (cursor <= last) {
                const unsigned shift = static_cast<unsigned>(cursor % 64);
                const std::uint64_t inverted = (~words_[cursor / 64]) >> shift;
                const unsigned length = inverted ? __builtin_ctzll(inverted) : 64 - shift;
                if (!length) break;
                cursor += std::min<std::uint64_t>(length, last - cursor + 1);
            }
            visitor(start, cursor - start);
        }
    }
private:
    std::uint64_t range(std::uint64_t first, std::uint64_t last, bool mark) const {
        if (first > last || last / 64 >= word_count_)
            throw std::runtime_error("bitmap range is out of bounds");
        std::uint64_t count = 0;
        for (std::uint64_t index = first / 64; index <= last / 64; ++index) {
            const unsigned low = index == first / 64 ? first % 64 : 0;
            const unsigned high = index == last / 64 ? last % 64 : 63;
            const std::uint64_t mask = (~std::uint64_t(0) << low) &
                (high == 63 ? ~std::uint64_t(0) : (std::uint64_t(1) << (high + 1)) - 1);
            count += __builtin_popcountll(mask & (mark ? ~words_[index] : words_[index]));
            if (mark) words_[index] |= mask;
        }
        return count;
    }
    int fd_;
    std::uint64_t* words_;
    std::uint64_t word_count_;
    std::size_t byte_count_;
};
} // namespace wasp_trace
#endif
