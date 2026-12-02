#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace wasp { namespace ru {
const uint64_t UNKNOWN = std::numeric_limits<uint64_t>::max();
const unsigned HEADER_BYTES = 64, SAMPLE_BYTES = 48;
inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
// One uniform address per aligned stratum, all business versions of that
// address. Selection is independent of the destination SSD and GC outcome.
inline bool selected(uint64_t vba, uint64_t stride, uint64_t seed) {
    const uint64_t lba = vba & ((uint64_t(1) << 40) - 1);
    return lba % stride == mix((vba >> 40) ^ mix(lba / stride) ^ seed) % stride;
}
inline void put(std::ostream& out, uint64_t x) {
    unsigned char b[8];
    for (unsigned i=0; i<8; ++i) b[i] = static_cast<unsigned char>(x >> (8*i));
    out.write(reinterpret_cast<char*>(b), 8);
    if (!out) throw std::runtime_error("RU diagnostic write failed");
}
inline uint64_t get(std::istream& in) {
    unsigned char b[8]; in.read(reinterpret_cast<char*>(b), 8);
    if (!in) throw std::runtime_error("truncated RU diagnostic input");
    uint64_t x=0; for(unsigned i=0;i<8;++i) x |= uint64_t(b[i]) << (8*i);
    return x;
}
inline void magic(std::istream& in, const char* expected) {
    char b[8]; in.read(b, 8);
    if (!in || std::memcmp(b, expected, 8)) throw std::runtime_error("invalid RU diagnostic schema");
}
struct TimedEvent { uint64_t wall, volume, lba, length; };
inline bool next_time(std::istream& in, TimedEvent& e) {
    if(in.peek() == std::char_traits<char>::eof()) return false;
    e.wall=get(in); e.volume=get(in); e.lba=get(in); e.length=get(in);
    if(e.wall==UNKNOWN || e.volume >= (uint64_t(1)<<24)-1 || !e.length ||
       e.lba >= (uint64_t(1)<<40) || e.length > (uint64_t(1)<<40)-e.lba)
        throw std::runtime_error("invalid timed event");
    return true;
}
struct Sample {
    uint64_t host, vba, version, birth_wall, death_wall, death_host;
};
inline void write_sample(std::ostream& out, const Sample& s) {
    put(out,s.host); put(out,s.vba); put(out,s.version);
    put(out,s.birth_wall); put(out,s.death_wall); put(out,s.death_host);
}
inline bool next_sample(std::istream& in, Sample& s) {
    if(in.peek()==std::char_traits<char>::eof()) return false;
    s.host=get(in); s.vba=get(in); s.version=get(in);
    s.birth_wall=get(in); s.death_wall=get(in); s.death_host=get(in);
    return true;
}
struct Header {
    uint64_t stride, seed, replay_end, observation_end, replay_host, observation_host, records;
};
inline Header read_header(std::istream& in) {
    magic(in,"WASPRUF1"); Header h;
    h.stride=get(in); h.seed=get(in); h.replay_end=get(in); h.observation_end=get(in);
    h.replay_host=get(in); h.observation_host=get(in); h.records=get(in);
    if(!h.stride || h.stride > (uint64_t(1)<<30) || h.replay_end>h.observation_end ||
       h.replay_host>h.observation_host) throw std::runtime_error("invalid RU future header");
    return h;
}
inline void write_header(std::ostream& out, const Header& h) {
    out.write("WASPRUF1",8); put(out,h.stride); put(out,h.seed); put(out,h.replay_end);
    put(out,h.observation_end); put(out,h.replay_host); put(out,h.observation_host); put(out,h.records);
}
} }
