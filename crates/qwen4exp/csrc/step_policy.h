#pragma once
#include <cstdint>

constexpr bool step_async_l0(const char *value) {
    return !value || (value[0]=='1' && !value[1]);
}

inline unsigned step_split_layer(bool async, bool table, bool resident) {
    return async && !table ? 1 : resident ? 3 : 40;
}

// Match the server's first matching child rule, including duplicate IDs.
// Parents have already been validated in topological order. Only rows 0,1
// have winners. The first unscored child and its descendants need wave two.
inline uint32_t step_tail(unsigned rows, const int32_t *parents,
                          const int32_t *tokens, const int32_t *winners) {
    auto parent = [&](unsigned i) { return parents ? parents[i] : int32_t(i)-1; };
    unsigned cur=0;
    while(cur<2) {
        unsigned i=cur+1;
        while(i<rows && (parent(i)!=int32_t(cur) || tokens[i]!=winners[cur])) ++i;
        if(i==rows) return 0;
        cur=i;
    }
    uint32_t tail=1u<<cur;
    for(unsigned i=cur+1;i<rows;++i)
        if(parent(i)>=0 && (tail & (1u<<parent(i)))) tail|=1u<<i;
    return tail;
}
