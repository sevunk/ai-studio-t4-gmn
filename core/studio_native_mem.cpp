// -*- coding: utf-8 -*-
// Unified Multi-Engine AI Studio (T4 Edition)
// Native C++ Linux Memory & Page-Cache Manager (`core/studio_native_mem.cpp`)
// Compiled automatically via: g++ -O3 -shared -fPIC studio_native_mem.cpp -o libstudio_mem.so

#include <climits>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <malloc.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

extern "C" {

// glibc settings apply only to the calling process.
int studio_init_allocator(int mmap_threshold_kb, int trim_threshold_kb, int arena_max) {
    if (mmap_threshold_kb > INT_MAX / 1024 || trim_threshold_kb > INT_MAX / 1024) {
        return 0;
    }
    int ok = 1;
    if (mmap_threshold_kb > 0) {
        ok &= mallopt(M_MMAP_THRESHOLD, mmap_threshold_kb * 1024);
    }
    if (trim_threshold_kb >= 0) {
        ok &= mallopt(M_TRIM_THRESHOLD, trim_threshold_kb * 1024);
    }
    if (arena_max > 0) {
        ok &= mallopt(M_ARENA_MAX, arena_max);
    }
    return ok;
}

// 1: caller released memory, 0: no release.
int studio_aggressive_trim(size_t pad_bytes) {
    return malloc_trim(pad_bytes);
}

// Negative: validation failure. Otherwise return posix_fadvise's code unchanged.
// Zero means advice was accepted. The kernel decides what to reclaim.
int studio_evict_file_cache(const char* filepath) {
    if (!filepath || filepath[0] == '\0') {
        return -1;
    }
    int fd = open(filepath, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) {
        return -2;
    }
    struct stat st;
    int res = -3;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
        res = posix_fadvise(fd, 0, st.st_size, POSIX_FADV_DONTNEED);
    }
    close(fd);
    return res;
}

// 4. Pembacaan cepat MemTotal & MemAvailable ( dalam KiB ) langsung dari /proc/meminfo
// menggunakan parser C++ tanpa overhead regex Python.
int studio_read_meminfo_kib(long* out_total_kib, long* out_avail_kib) {
    if (!out_total_kib || !out_avail_kib) {
        return -1;
    }
    *out_total_kib = 0;
    *out_avail_kib = 0;

    FILE* fp = fopen("/proc/meminfo", "r");
    if (!fp) {
        return -2;
    }

    char line[256];
    int found = 0;
    while (fgets(line, sizeof(line), fp)) {
        if (strncmp(line, "MemTotal:", 9) == 0) {
            *out_total_kib = strtol(line + 9, nullptr, 10);
            found |= 1;
        } else if (strncmp(line, "MemAvailable:", 13) == 0) {
            *out_avail_kib = strtol(line + 13, nullptr, 10);
            found |= 2;
        }
        if (found == 3) {
            break;
        }
    }
    fclose(fp);
    return (found == 3) ? 0 : -3;
}

} // extern "C"
