static bool oxe_cpu_implementer(unsigned want) {
#if defined(__linux__) && defined(__aarch64__)
    auto *info = std::fopen("/proc/cpuinfo", "r");
    if (!info) return false;
    char line[256];
    unsigned id;
    bool found = false;
    while (std::fgets(line, sizeof line, info)) {
        if (std::sscanf(line, "CPU implementer : %x", &id) != 1) continue;
        found = id == want;
        if (!found) break;
    }
    std::fclose(info);
    return found;
#else
    (void) want;
    return false;
#endif
}
