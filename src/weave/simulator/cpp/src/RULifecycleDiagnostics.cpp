#include "RULifecycleDiagnostics.hpp"
#include <cmath>
#include <iomanip>

namespace wasp {
using namespace ru;
RULifecycleDiagnostics::RULifecycleDiagnostics(
    const std::string& clock, const std::string& labels,
    const std::string& prefix, uint32_t units)
    : prefix_(prefix), clocks_(clock,std::ios::binary), births_(labels,std::ios::binary),
      units_(units) {
    magic(clocks_,"WASPRUT1"); header_=read_header(births_);
    // Validate the entire compact input before opening any output. The only
    // retained labels are selected logical addresses, not a full shadow FTL.
    Sample s; uint64_t records=0, previous=0;
    while(next_sample(births_,s)) {
        ++records;
        if(!selected(s.vba,header_.stride,header_.seed) ||
           (s.death_wall==UNKNOWN)!=(s.death_host==UNKNOWN) ||
           (s.death_host!=UNKNOWN && (s.death_host<=s.host ||
             s.death_host>header_.observation_host || s.death_wall>=header_.observation_end)))
            throw std::runtime_error("invalid RU version label");
        if(!s.host) {
            if(s.version || s.birth_wall!=UNKNOWN || s.death_host==UNKNOWN ||
               !versions_.emplace(s.vba,Version{s,0}).second)
                throw std::runtime_error("invalid/duplicate prefill label");
            ++prefill_expected_;
        } else {
            if(!s.version || s.host<=previous || s.host>header_.replay_host ||
               s.birth_wall>=header_.replay_end ||
               (s.death_wall!=UNKNOWN && s.death_wall<s.birth_wall))
                throw std::runtime_error("invalid RU birth ordering");
            previous=s.host;
        }
    }
    if(records!=header_.records) throw std::runtime_error("RU label record count mismatch");
    births_.clear(); births_.seekg(HEADER_BYTES);
    const char* suffixes[]={".ru.tsv",".samples.tsv",".summary.json"};
    for(auto suffix:suffixes) if(std::ifstream(prefix+suffix).good())
        throw std::runtime_error("RU diagnostic output already exists");
    lifecycle_.open(prefix+".ru.tsv"); samples_.open(prefix+".samples.tsv");
    lifecycle_<<"event\tru\tgeneration\tclass\tmeasurement\tfirst_wall\tseal_wall\tevent_wall\tfirst_logical\tseal_logical\tevent_logical\tfirst_host\tseal_host\tevent_host\tused\tlive\ttheta\n";
    samples_<<"ru\tgeneration\tstate\tvba\tversion\tbirth_wall\tdeath_wall\tdeath_host\tappend_wall\tappend_logical\tappend_host\tcopy_index\n";
    check_outputs();
}
void RULifecycleDiagnostics::check_outputs() {
    if(!lifecycle_ || !samples_) throw std::runtime_error("RU diagnostic output write failed");
}
bool RULifecycleDiagnostics::next_birth(Sample& s) {
    while(next_sample(births_,s)) if(s.host) return true;
    return false;
}
void RULifecycleDiagnostics::event(unsigned kind,uint64_t volume,uint64_t lba,uint64_t length) {
    TimedEvent e;
    if(kind!=1 || !next_time(clocks_,e) || e.volume!=volume || e.lba!=lba ||
       e.length!=length || e.wall<previous_wall_ || e.wall>=header_.replay_end)
        throw std::runtime_error("RU clock/event alignment mismatch (host-only replay required)");
    wall_=previous_wall_=e.wall;
    if(length>header_.replay_host-clock_pages_) throw std::runtime_error("RU clock host overflow");
    clock_pages_+=length;
}
void RULifecycleDiagnostics::append(uint32_t id,uint32_t cls,uint64_t vba,
    bool prefill,bool host,uint64_t logical,uint64_t host_clock) {
    (void)cls;
    if(host) {
        if(prefill || wall_==UNKNOWN || host_clock!=observed_host_)
            throw std::runtime_error("RU host clock mismatch");
        if(native_offset_==UNKNOWN) native_offset_=logical-host_clock;
        if(logical!=native_offset_+host_clock) throw std::runtime_error("RU native clock drift");
        ++observed_host_;
    } else if(!prefill) ++observed_gc_;
    Unit& u=units_.at(id);
    if(!u.active) {
        u.active=true; u.first_wall=prefill?UNKNOWN:wall_;
        u.first_logical=logical; u.first_host=host_clock;
    }
    if(!selected(vba,header_.stride,header_.seed)) return;
    auto it=versions_.find(vba);
    if(it==versions_.end()) throw std::runtime_error("sampled address absent from RU labels");
    if(prefill) {
        if(it->second.label.host) throw std::runtime_error("prefill after business birth");
        ++prefill_seen_;
    } else if(host) {
        Sample s;
        if(!next_birth(s) || s.host!=observed_host_ || s.vba!=vba ||
           s.birth_wall!=wall_ || s.version!=it->second.label.version+1 ||
           it->second.label.death_host!=s.host || it->second.label.death_wall!=wall_)
            throw std::runtime_error("RU sampled business version mismatch");
        it->second=Version{s,0};
    } else ++it->second.copies;
    const Version& v=it->second;
    u.samples.push_back(Append{v.label,prefill?UNKNOWN:wall_,logical,
                              host?observed_host_:host_clock,v.copies});
    ++sample_appends_;
}
void RULifecycleDiagnostics::flush_samples(uint32_t id,const char* state) {
    Unit& u=units_.at(id);
    for(const Append& a:u.samples) {
        const Sample& s=a.label;
        samples_<<id<<'\t'<<u.generation<<'\t'<<state<<'\t'<<s.vba<<'\t'<<s.version
            <<'\t'<<s.birth_wall<<'\t'<<s.death_wall<<'\t'<<s.death_host
            <<'\t'<<a.wall<<'\t'<<a.logical<<'\t'<<a.host<<'\t'<<a.copies<<'\n';
    }
    std::vector<Append>().swap(u.samples); check_outputs();
}
void RULifecycleDiagnostics::seal(uint32_t id,uint32_t cls,uint32_t used,
    uint32_t live,uint64_t logical,uint64_t host,double theta) {
    Unit& u=units_.at(id);
    if(!u.active || u.sealed) throw std::runtime_error("RU seal lifecycle mismatch");
    u.sealed=true; u.seal_wall=wall_; u.seal_logical=logical; u.seal_host=host;
    ++seals_; snapshot("seal",id,cls,used,live,logical,host,theta);
    flush_samples(id,"sealed");
}
void RULifecycleDiagnostics::snapshot(const char* event,uint32_t id,uint32_t cls,
    uint32_t used,uint32_t live,uint64_t logical,uint64_t host,double theta) {
    const Unit& u=units_.at(id);
    if(std::string(event)=="gc") {
        if(!u.sealed) throw std::runtime_error("RU victim was not sealed");
        ++victims_;
    }
    const uint64_t event_wall=std::string(event).find("end_")==0?header_.replay_end:wall_;
    lifecycle_<<event<<'\t'<<id<<'\t'<<u.generation<<'\t'<<cls<<'\t'<<measurement_
        <<'\t'<<u.first_wall<<'\t'<<u.seal_wall<<'\t'<<event_wall
        <<'\t'<<u.first_logical<<'\t'<<u.seal_logical<<'\t'<<logical
        <<'\t'<<u.first_host<<'\t'<<u.seal_host<<'\t'<<host
        <<'\t'<<used<<'\t'<<live<<'\t';
    if(std::isfinite(theta)) lifecycle_<<std::setprecision(17)<<theta;
    else lifecycle_<<"unknown";
    lifecycle_<<'\n'; check_outputs();
}
void RULifecycleDiagnostics::release(uint32_t id) {
    Unit& u=units_.at(id);
    if(!u.sealed || !u.samples.empty()) throw std::runtime_error("RU release lifecycle mismatch");
    uint64_t generation=u.generation+1; u=Unit(); u.generation=generation;
}
void RULifecycleDiagnostics::finish(uint64_t host,uint64_t gc,uint64_t victims,uint64_t logical) {
    Sample extra; TimedEvent next;
    if(host!=header_.replay_host || host!=clock_pages_ || host!=observed_host_ ||
       gc!=observed_gc_ || victims!=victims_ || prefill_seen_!=prefill_expected_ || next_birth(extra) ||
       (next_time(clocks_,next) && next.wall<header_.replay_end))
        throw std::runtime_error("RU diagnostic conservation/alignment check failed");
    for(uint32_t id=0;id<units_.size();++id) if(units_[id].active && !units_[id].sealed)
        flush_samples(id,"open");
    lifecycle_.flush(); samples_.flush(); check_outputs();
    std::ofstream out(prefix_+".summary.json");
    out<<"{\"schema\":\"wasp.ru-lifecycle.v1\",\"status\":\"complete\",\"host_pages\":"<<host
       <<",\"gc_pages\":"<<gc<<",\"victims\":"<<victims<<",\"seals\":"<<seals_
       <<",\"sample_appends\":"<<sample_appends_<<",\"prefill_sample_addresses\":"<<prefill_seen_
       <<",\"stride\":"<<header_.stride<<",\"seed\":"<<header_.seed
       <<",\"replay_end\":"<<header_.replay_end<<",\"observation_end\":"<<header_.observation_end
       <<",\"observation_host_pages\":"<<header_.observation_host
       <<",\"native_prefill_offset\":"<<(native_offset_==UNKNOWN?logical:native_offset_)<<"}\n";
    out.close(); if(!out) throw std::runtime_error("RU diagnostic summary write failed");
}
}
