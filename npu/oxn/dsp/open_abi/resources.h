// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

typedef struct { uint64_t opaque[9]; } compute_res_vtcm_page_t;
typedef struct { uint64_t opaque[20]; } compute_res_attr_t;
int compute_resource_attr_init_v2(compute_res_attr_t *, unsigned, unsigned) __attribute__((weak));
int compute_resource_attr_init(compute_res_attr_t *);
static inline int HAP_compute_res_attr_init(compute_res_attr_t *attr) {
    if (compute_resource_attr_init_v2 && !compute_resource_attr_init_v2(attr, sizeof(*attr), 0x300))
        return 0;
    return compute_resource_attr_init(attr);
}
#define RESOURCE(ret, name, ...) ret HAP_compute_res_##name(__VA_ARGS__) __asm__("compute_resource_" #name)
RESOURCE(int, query_VTCM, unsigned, unsigned *, compute_res_vtcm_page_t *, unsigned *, compute_res_vtcm_page_t *);
RESOURCE(int, attr_set_serialize, compute_res_attr_t *, int);
RESOURCE(int, attr_set_cache_mode, compute_res_attr_t *, int);
RESOURCE(int, attr_set_vtcm_param_v2, compute_res_attr_t *, unsigned, unsigned, unsigned);
RESOURCE(int, attr_set_hmx_param, compute_res_attr_t *, int);
RESOURCE(int, attr_get_vtcm_ptr_v2, compute_res_attr_t *, void **, unsigned *);
RESOURCE(unsigned, acquire, compute_res_attr_t *, unsigned);
RESOURCE(int, acquire_cached, unsigned, unsigned);
RESOURCE(int, release_cached, unsigned);
RESOURCE(int, release, unsigned);
RESOURCE(int, hmx_lock, unsigned);
RESOURCE(int, hmx_unlock, unsigned);
#undef RESOURCE

enum {
    HAP_power_set_HVX = 2, HAP_power_set_apptype = 3, HAP_power_set_DCVS_v3 = 12,
    HAP_power_set_HMX = 13, HAP_power_set_HMX_v2 = 14,
    HAP_POWER_COMPUTE_CLIENT_CLASS = 4, HAP_DCVS_VCORNER_TURBO = 6,
    HAP_DCVS_VCORNER_TURBO_PLUS = 7, HAP_DCVS_VCORNER_MAX = 255,
    HAP_DCVS_EXP_VCORNER_MAX = 65535, HAP_CLK_PERF_HIGH = 0
};
typedef struct { uint8_t target_corner, min_corner, max_corner; } oxn_corners;
typedef struct {
    uint64_t type;
    union {
        uint8_t apptype;
        struct { uint8_t power_up; } hvx, hmx;
        struct {
            uint8_t set_power, power_up, set_clock, reserved;
            uint16_t target_corner, min_corner, max_corner, perf_mode;
        } hmx_v2;
        struct {
            uint8_t set_dcvs_enable, dcvs_enable, reserved0[6];
            uint8_t set_bus_params, reserved1[3];
            oxn_corners bus_params;
            uint8_t reserved2[13], set_core_params, reserved3[3];
            oxn_corners core_params;
            uint8_t reserved4[41], set_sleep_disable, sleep_disable;
        } dcvs_v3;
        uint8_t storage[112];
    };
} HAP_power_request_t;
_Static_assert(sizeof(HAP_power_request_t) == 120, "v73 power vote");
int HAP_power_set(void *, HAP_power_request_t *);
_Static_assert(__builtin_offsetof(HAP_power_request_t, dcvs_v3.bus_params) == 20, "bus vote");
_Static_assert(__builtin_offsetof(HAP_power_request_t, dcvs_v3.core_params) == 40, "core vote");
_Static_assert(__builtin_offsetof(HAP_power_request_t, dcvs_v3.set_sleep_disable) == 84, "sleep vote");
