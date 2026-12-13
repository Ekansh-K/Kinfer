// NInfer opens model weights with O_DIRECT. Use the shared page cache
// for the read-only dataset model being verified by Kinfer.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <errno.h>

static int matches(int fd, const char *variable) {
    const char *path = getenv(variable);
    struct stat actual, expected;
    return path && !fstat(fd, &actual) && !stat(path, &expected) &&
           actual.st_dev == expected.st_dev && actual.st_ino == expected.st_ino;
}

static void publish_cursor(off_t end_offset) {
    const char *cursor_path = getenv("KINFER_MODEL_CURSOR");
    if (!cursor_path || end_offset <= 0) return;
    int cfd = openat(AT_FDCWD, cursor_path, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
    if (cfd < 0) return;
    uint64_t val = (uint64_t)end_offset;
    ssize_t ignored = syscall(SYS_pwrite64, cfd, &val, sizeof(val), (off_t)0);
    (void)ignored;
    close(cfd);
}

static int model_open(const char *path, int flags, va_list args) {
    mode_t mode = 0;
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE)
        mode = va_arg(args, mode_t);
    if ((flags & (O_DIRECT | O_ACCMODE)) == (O_DIRECT | O_RDONLY)) {
        const char *model = getenv("KINFER_MOUNTED_MODEL");
        if (model && strcmp(path, model) == 0) {
            flags &= ~O_DIRECT;
        }
    }
    return openat(AT_FDCWD, path, flags, mode);
}

int open(const char *path, int flags, ...) {
    va_list args;
    va_start(args, flags);
    int fd = model_open(path, flags, args);
    va_end(args);
    return fd;
}
extern __typeof(open) open64 __attribute__((alias("open")));

// The RAM loader reads the entire table in parallel 4 MiB pieces. Its random
// access hint disables Linux readahead and turns a cold mount into 4 KiB reads.
int posix_fadvise(int fd, off_t offset, off_t length, int advice) {
    if (advice == POSIX_FADV_RANDOM && matches(fd, "KINFER_MOUNTED_ENGRAM"))
    {
        const char *ready = getenv("KINFER_ENGRAM_START");
        if (ready) {
            int mark = openat(AT_FDCWD, ready, O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC, 0600);
            if (mark >= 0) close(mark);
        }
        advice = POSIX_FADV_SEQUENTIAL;
    }
    return syscall(SYS_fadvise64, fd, offset, length, advice) == 0 ? 0 : errno;
}
extern __typeof(posix_fadvise) posix_fadvise64 __attribute__((alias("posix_fadvise")));

// Give each reader its own readahead state on the read-only Kaggle mount.
static ssize_t read_piece(const char *path, void *buf, size_t n, off_t offset) {
    int file = openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
    if (file < 0) return -1;
    ssize_t got = syscall(SYS_pread64, file, buf, n, offset);
    close(file);
    return got;
}

// NInfer rotates 64 MiB pinned staging slots and submits each to its transfer
// stream. Fill all 16 x 4 MiB stripes in one wave, publish the read cursor for
// paced prefetching, and optionally drop already-uploaded pages so large models
// (e.g. 25 GiB quality + 11 GiB Engram) never thrash Kaggle's 31 GiB host RAM.
ssize_t pread(int fd, void *buf, size_t bytes, off_t offset) {
    const size_t stripe = 4U << 20;
    if (bytes >= (1U << 20) && bytes <= stripe && matches(fd, "KINFER_MOUNTED_ENGRAM")) {
        ssize_t got = read_piece(getenv("KINFER_MOUNTED_ENGRAM"), buf, bytes, offset);
        if (got >= 0) return got;
    }
    if (bytes >= 2 * stripe && bytes <= 64U << 20 && offset >= 0 &&
        matches(fd, "KINFER_MOUNTED_MODEL")) {
        const char *model = getenv("KINFER_MOUNTED_MODEL");
        int incomplete = 0;
        #pragma omp parallel for num_threads(16) reduction(|:incomplete)
        for (size_t i = 0; i < bytes; i += stripe) {
            size_t n = bytes - i < stripe ? bytes - i : stripe;
            long got = read_piece(model, (char *)buf + i, n, offset + i);
            incomplete |= got != (long)n;
        }
        if (!incomplete) {
            publish_cursor(offset + (off_t)bytes);
            const char *drop = getenv("KINFER_DROP_MODEL_CACHE");
            if (drop && drop[0] == '1' && offset > 0) {
                syscall(SYS_fadvise64, fd, (off_t)0, offset, POSIX_FADV_DONTNEED);
            }
            return bytes;
        }
    }
    return syscall(SYS_pread64, fd, buf, bytes, offset);
}
extern __typeof(pread) pread64 __attribute__((alias("pread")));
