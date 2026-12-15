#include <stddef.h>
#include <sys/types.h>
#include <sys/sysctl.h>

// Initialized once before main, with a safe zero default for earlier calls.
__attribute__((visibility("hidden"))) unsigned char CPU_FLAG;

static int feature(const char *name) {
    int value = 0;
    size_t len = sizeof(value);
    return sysctlbyname(name, &value, &len, NULL, 0) == 0 && len == sizeof(value) && value == 1;
}

__attribute__((constructor)) static void select_cpu(void) {
    CPU_FLAG = feature("hw.optional.arm.FEAT_I8MM") && feature("hw.optional.arm.FEAT_BF16");
}
