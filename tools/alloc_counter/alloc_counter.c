// SPDX-License-Identifier: BSL-1.0
// Counting allocator for the matched-cost harness (docs/matched-cost-harness-design.md 5.5): loaded with LD_PRELOAD
// into the measured process, identical for every engine. It wraps malloc, free, calloc, realloc and the aligned
// allocators, and keeps the current and peak number of live bytes (malloc_usable_size of every live block). C++
// operator new/delete reach it through libstdc++; Python objects reach it under PYTHONMALLOC=malloc (the harness sets
// it), NumPy buffers always. Exported for ctypes:
//   long long negamix_alloc_current(void)     live bytes now
//   long long negamix_alloc_peak(void)        highest live bytes since the last reset
//   void      negamix_alloc_reset_peak(void)  peak := current
// Build: cc -shared -fPIC -O2 -o alloc_counter.so alloc_counter.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <malloc.h>
#include <stdatomic.h>
#include <stddef.h>
#include <string.h>

static void* (*real_malloc)(size_t);
static void (*real_free)(void*);
static void* (*real_calloc)(size_t, size_t);
static void* (*real_realloc)(void*, size_t);
static int (*real_posix_memalign)(void**, size_t, size_t);
static void* (*real_aligned_alloc)(size_t, size_t);
static void* (*real_memalign)(size_t, size_t);

static _Atomic long long current_bytes, peak_bytes;
static _Atomic int initializing;

// dlsym may allocate before the real allocator is known: serve those requests from a static buffer, never freed.
static _Alignas(16) char boot[1 << 16];
static size_t boot_used;

static int is_boot(void* p) { return (char*)p >= boot && (char*)p < boot + sizeof boot; }

static void* boot_alloc(size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (boot_used + n > sizeof boot) return NULL;
    void* p = boot + boot_used;
    boot_used += n;
    return p;
}

static void init(void) {
    if (real_malloc) return;
    atomic_store(&initializing, 1);
    real_malloc = dlsym(RTLD_NEXT, "malloc");
    real_free = dlsym(RTLD_NEXT, "free");
    real_calloc = dlsym(RTLD_NEXT, "calloc");
    real_realloc = dlsym(RTLD_NEXT, "realloc");
    real_posix_memalign = dlsym(RTLD_NEXT, "posix_memalign");
    real_aligned_alloc = dlsym(RTLD_NEXT, "aligned_alloc");
    real_memalign = dlsym(RTLD_NEXT, "memalign");
    atomic_store(&initializing, 0);
}

static void bump(long long delta) {
    long long now = atomic_fetch_add(&current_bytes, delta) + delta;
    long long top = atomic_load(&peak_bytes);
    while (now > top && !atomic_compare_exchange_weak(&peak_bytes, &top, now)) {
    }
}

static void* counted(void* p) {
    if (p) bump((long long)malloc_usable_size(p));
    return p;
}

void* malloc(size_t n) {
    if (!real_malloc) {
        if (atomic_load(&initializing)) return boot_alloc(n);
        init();
    }
    return counted(real_malloc(n));
}

void free(void* p) {
    if (!p || is_boot(p)) return;
    if (!real_free) init();
    bump(-(long long)malloc_usable_size(p));
    real_free(p);
}

void* calloc(size_t a, size_t b) {
    if (!real_calloc) {
        if (atomic_load(&initializing)) {
            void* p = boot_alloc(a * b);
            if (p) memset(p, 0, a * b);
            return p;
        }
        init();
    }
    return counted(real_calloc(a, b));
}

void* realloc(void* p, size_t n) {
    if (is_boot(p)) {
        void* q = malloc(n);
        size_t room = (size_t)(boot + sizeof boot - (char*)p);
        if (q) memcpy(q, p, n < room ? n : room);
        return q;
    }
    if (!real_realloc) init();
    long long before = p ? (long long)malloc_usable_size(p) : 0;
    void* q = real_realloc(p, n);
    if (q) bump((long long)malloc_usable_size(q) - before);
    else if (n == 0 && p) bump(-before);
    return q;
}

int posix_memalign(void** out, size_t alignment, size_t n) {
    if (!real_posix_memalign) init();
    int rc = real_posix_memalign(out, alignment, n);
    if (rc == 0) counted(*out);
    return rc;
}

void* aligned_alloc(size_t alignment, size_t n) {
    if (!real_aligned_alloc) init();
    return counted(real_aligned_alloc(alignment, n));
}

void* memalign(size_t alignment, size_t n) {
    if (!real_memalign) init();
    return counted(real_memalign(alignment, n));
}

long long negamix_alloc_current(void) { return atomic_load(&current_bytes); }
long long negamix_alloc_peak(void) { return atomic_load(&peak_bytes); }
void negamix_alloc_reset_peak(void) { atomic_store(&peak_bytes, atomic_load(&current_bytes)); }
