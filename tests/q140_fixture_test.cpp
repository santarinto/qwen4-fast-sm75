#include "q140_fixture.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unistd.h>

static void write_file(const char* path, const std::string& body) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("open failed");
    out.write(body.data(), std::streamsize(body.size()));
}

int main() {
    char path[] = "/tmp/q140-fixture-test-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) return 2;
    close(fd);
    int bad = 0;
    try {
        // 16-byte fixture with magic and ncases=0 must be rejected.
        std::string empty("Q140FIX1", 8);
        empty.append(8, '\0');
        if (empty.size() != 16) return 2;
        write_file(path, empty);
        try {
            (void)load_q140_fixture(path);
            std::fprintf(stderr, "zero-case fixture was accepted\n");
            ++bad;
        } catch (const std::runtime_error&) {
        }

        // Nonempty zero-filled case is valid and yields one record.
        std::string one = empty;
        one[8] = 1;  // ncases = 1
        one.append(size_t(16 + 4096 * 4 + 288 * 4 + 288 * 4 + 8 * 4 + 8 * 4), '\0');
        write_file(path, one);
        const auto cases = load_q140_fixture(path);
        if (cases.size() != 1) ++bad;

        // Truncated nonempty fixture must still fail on record length.
        write_file(path, one.substr(0, one.size() - 1));
        try {
            (void)load_q140_fixture(path);
            std::fprintf(stderr, "truncated fixture was accepted\n");
            ++bad;
        } catch (const std::runtime_error&) {
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fixture test error: %s\n", e.what());
        ++bad;
    }
    std::remove(path);
    std::printf("Q140_FIXTURE_TEST bad=%d\n", bad);
    return bad != 0;
}
