#pragma once
#include <array>
#include <cstdint>
#include <algorithm>

// Fixed-capacity metadata. A layer has 256 experts. The caller serializes
// access and drains the preceding dispatch before changing any slot.
struct ExpertSlru {
    struct Entry {
        unsigned expert=256;
        uint64_t used=0;
        bool hot=false;
    };
    std::array<Entry,256> slots{};
    uint64_t clock=0, hits=0;
    unsigned protectedCount=0;

    // Pin the whole union before admitting the first miss. Otherwise a
    // miss early in the route order could evict a later hit.
    template<class Load>
    bool prepare(unsigned capacity, const bool (&needed)[256], unsigned (&map)[256], Load load) {
        if (!capacity || capacity>256 || std::count(needed,needed+256,true)>capacity)
            return false;
        std::fill_n(map,256,256u);
        for (unsigned s=0;s<capacity;++s) {
            auto &entry=slots[s];
            if (entry.expert==256 || !needed[entry.expert]) continue;
            map[entry.expert]=s;
            entry.used=++clock;
            ++hits;
            if (!entry.hot) {
                entry.hot=true;
                ++protectedCount;
            }
        }
        while (protectedCount>capacity*3/4) {
            unsigned oldest=256;
            for (unsigned s=0;s<capacity;++s)
                if (slots[s].hot && (oldest==256 || slots[s].used<slots[oldest].used))
                    oldest=s;
            slots[oldest].hot=false;
            --protectedCount;
        }
        for (unsigned e=0;e<256;++e) {
            if (!needed[e] || map[e]!=256) continue;
            unsigned victim=256;
            for (unsigned s=0;s<capacity;++s) {
                auto &v=slots[s];
                if (v.expert==256) { victim=s; break; }
                if (needed[v.expert]) continue;
                if (victim==256 || v.hot<slots[victim].hot ||
                    (v.hot==slots[victim].hot && v.used<slots[victim].used)) victim=s;
            }
            if (victim==256) return false;
            auto &entry=slots[victim];
            if (entry.hot) --protectedCount;
            load(e,victim);
            entry={e,++clock,false};
            map[e]=victim;
        }
        return true;
    }
};
