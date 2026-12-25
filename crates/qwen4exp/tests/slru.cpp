// clang++ -std=c++17 slru.cpp -o slru && ./slru
#include "../csrc/slru.h"
#include <cassert>
#include <initializer_list>

int main() {
    ExpertSlru cache;
    unsigned contents[256]={}, map[256]={}, loads=0;
    auto request=[&](std::initializer_list<unsigned> ids) {
        bool needed[256]={};
        for(auto id:ids) needed[id]=true;
        bool ok=cache.prepare(4,needed,map,[&](unsigned e,unsigned slot) {
            assert(slot<4);
            contents[slot]=e;
            ++loads;
        });
        if(ok) for(auto id:ids) assert(map[id]<4 && contents[map[id]]==id);
        return ok;
    };
    assert(request({5,6,7,8}) && loads==4);
    assert(request({5,6,7}) && cache.protectedCount==3);
    assert(request({9}) && loads==5); // probationary 8 is evicted
    assert(request({9}) && cache.protectedCount==3); // demote 5
    assert(request({10}) && loads==6);
    assert(request({6,7,9}) && loads==6);
    // Even a probationary hit must be pinned before admitting a miss.
    assert(request({1,10,6,7}) && loads==7);
    assert(!request({1,2,3,4,5}) && loads==7);
    assert(request({1,10,6,7}) && loads==7);
    assert(cache.clock==loads+cache.hits);
}
