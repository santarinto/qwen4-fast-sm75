// Host-only tests for the PLE O_DIRECT reader/cache. The fixture uses an
// intentionally unaligned tensor offset and a non-sector-sized tail.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread tests/ple_direct_io_test.cpp -o /tmp/ple-direct-test

#include "../csrc/ple_direct_io.hpp"
#include "ple_reference.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

static int checks = 0;
static int failures = 0;
#define CHECK(x) do { ++checks; if (!(x)) { ++failures; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

#if defined(__linux__)
static std::string fixture_path() {
    char path[] = "/tmp/q4sm-ple-direct-XXXXXX";
    int fd = ::mkstemp(path);
    if (fd < 0) return {};
    ::close(fd);
    return path;
}

static void write_all(int fd, const uint8_t* p, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t got = ::pwrite(fd, p + done, n - done, off_t(off + done));
        if (got <= 0) std::abort();
        done += size_t(got);
    }
}

static void test_unaligned_tail_cache_and_eviction() {
    const std::string path = fixture_path();
    CHECK(!path.empty());
    constexpr uint64_t data_off = 4101;
    constexpr uint32_t row_bytes = 72;
    constexpr uint64_t rows = 300;
    std::vector<uint8_t> table(size_t(rows) * row_bytes);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < row_bytes; ++b)
            table[size_t(r) * row_bytes + b] = uint8_t((r * 37 + b * 19) & 0xff);
    int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
    CHECK(fd >= 0);
    std::vector<uint8_t> prefix(size_t(data_off), 0xa5);
    write_all(fd, prefix.data(), prefix.size(), 0);
    write_all(fd, table.data(), table.size(), data_off);
    // A short final GGUF pad intentionally makes the last aligned direct read
    // return a short block while still containing the complete final row.
    const uint64_t file_size = data_off + table.size() + 17;
    CHECK(::ftruncate(fd, off_t(file_size)) == 0);
    ::close(fd);

    q4iq::PleDesc d{};
    d.data_off = data_off;
    d.bytes = table.size();
    d.rows = rows;
    d.row_bytes = row_bytes;
    q4iq::PleDirectReader reader;
    std::string error;
    CHECK(reader.open(path, d, 1, 4, error, 4));
    CHECK(reader.cache_bytes() == 4 * row_bytes);

    // A miss colliding with a later hit in the same batch must not overwrite
    // the hit's cache slot before its bytes have been staged.
    int64_t warm = 0;
    uint8_t warm_row[row_bytes]{};
    CHECK(reader.read_rows(&warm, 1, warm_row, error));
    auto cache_slot = [](int64_t row) {
        uint64_t h = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        return size_t(h % 4);
    };
    int64_t collision = 1;
    while (collision < int64_t(rows) && cache_slot(collision) != cache_slot(warm)) ++collision;
    CHECK(collision < int64_t(rows));
    const int64_t colliding_batch[] = {collision, warm};
    uint8_t collision_output[2 * row_bytes]{};
    CHECK(reader.read_rows(colliding_batch, 2, collision_output, error));
    CHECK(std::memcmp(collision_output, table.data() + size_t(collision) * row_bytes, row_bytes) == 0);
    CHECK(std::memcmp(collision_output + row_bytes, table.data(), row_bytes) == 0);

    const int64_t first[] = {0, 1, 0, 299, 257, 1};
    std::vector<uint8_t> got(sizeof(first) / sizeof(first[0]) * row_bytes);
    CHECK(reader.read_rows(first, sizeof(first) / sizeof(first[0]), got.data(), error));
    for (size_t i = 0; i < sizeof(first) / sizeof(first[0]); ++i)
        CHECK(std::memcmp(got.data() + i * row_bytes,
                          table.data() + size_t(first[i]) * row_bytes, row_bytes) == 0);

    // Force direct-mapped slot collisions in successive batches, then prove
    // eviction reloads exact bytes. Oversized batches bypass cache safely.
    std::vector<int64_t> scan(rows);
    for (uint64_t i = 0; i < rows; ++i) scan[size_t(i)] = int64_t(i);
    std::vector<uint8_t> all(table.size());
    CHECK(reader.read_rows(scan.data(), scan.size(), all.data(), error));
    CHECK(all == table);
    std::vector<int64_t> later;
    for (uint64_t i = 4; i < rows; ++i) later.push_back(int64_t(i));
    std::vector<uint8_t> later_bytes(later.size() * row_bytes);
    CHECK(reader.read_rows(later.data(), later.size(), later_bytes.data(), error));
    for (size_t i = 0; i < later.size(); ++i)
        CHECK(std::memcmp(later_bytes.data() + i * row_bytes,
                          table.data() + size_t(later[i]) * row_bytes, row_bytes) == 0);
    const int64_t evicted = 0;
    uint8_t again[row_bytes]{};
    const auto misses_before = reader.stats().misses;
    CHECK(reader.read_rows(&evicted, 1, again, error));
    CHECK(std::memcmp(again, table.data(), row_bytes) == 0);
    CHECK(reader.stats().misses > misses_before);
    CHECK(reader.stats().io_bytes > 0);
    ::unlink(path.c_str());
}

static void test_all_formats_byte_and_bf16_parity() {
    const uint32_t types[] = {q4iq::GGML_TYPE_IQ4_NL, q4iq::GGML_TYPE_Q8_0,
                              q4iq::GGML_TYPE_BF16, q4iq::GGML_TYPE_F16};
    constexpr uint64_t data_off = 4103;
    for (uint32_t type : types) {
        const std::vector<uint8_t> table = ple_test::fixture_table(type);
        const uint32_t row_bytes = ple_test::fixture_row_bytes(type);
        const std::string path = fixture_path();
        CHECK(!path.empty());
        int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
        CHECK(fd >= 0);
        std::vector<uint8_t> prefix(size_t(data_off), 0x3c);
        write_all(fd, prefix.data(), prefix.size(), 0);
        write_all(fd, table.data(), table.size(), data_off);
        CHECK(::ftruncate(fd, off_t(data_off + table.size() + 13)) == 0);
        ::close(fd);

        q4iq::PleDesc d{};
        d.type = static_cast<q4iq::GgmlType>(type);
        d.data_off = data_off;
        d.row_bytes = row_bytes;
        d.rows = ple_test::kFixtureRows;
        d.bytes = uint64_t(row_bytes) * d.rows;
        q4iq::PleDirectReader reader;
        std::string error;
        CHECK(reader.open(path, d, 1, 3, error));
        const int64_t ids[] = {0, 137, ple_test::kFixtureRows - 1};
        std::vector<uint8_t> fetched(sizeof(ids) / sizeof(ids[0]) * row_bytes);
        CHECK(reader.read_rows(ids, sizeof(ids) / sizeof(ids[0]), fetched.data(), error));
        for (size_t i = 0; i < sizeof(ids) / sizeof(ids[0]); ++i) {
            const uint8_t* source = table.data() + size_t(ids[i]) * row_bytes;
            const uint8_t* readback = fetched.data() + i * row_bytes;
            CHECK(std::memcmp(source, readback, row_bytes) == 0);
            uint16_t expected[128], actual[128];
            ple_test::decode_row(source, type, expected);
            ple_test::decode_row(readback, type, actual);
            CHECK(std::memcmp(expected, actual, sizeof(expected)) == 0);
        }
        ::unlink(path.c_str());
    }
}

static void test_cache_budget_includes_slot_markers() {
    const std::string path = fixture_path();
    CHECK(!path.empty());
    constexpr uint64_t data_off = 4097;
    constexpr uint32_t row_bytes = 72;
    constexpr uint64_t rows = 300;
    std::vector<uint8_t> table(size_t(rows) * row_bytes, 0x3c);
    int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
    CHECK(fd >= 0);
    write_all(fd, table.data(), table.size(), data_off);
    ::close(fd);
    q4iq::PleDesc d{};
    d.data_off = data_off;
    d.row_bytes = row_bytes;
    d.rows = rows;
    d.bytes = uint64_t(row_bytes) * rows;
    const size_t budgets[] = {1u, 256u};
    for (size_t mb : budgets) {
        q4iq::PleDirectReader reader;
        std::string error;
        CHECK(reader.open(path, d, mb, 1, error));
        const size_t budget_bytes = mb * 1024u * 1024u;
        CHECK(reader.cache_allocated_bytes() <= budget_bytes);
        CHECK(reader.cache_allocated_bytes() > reader.cache_bytes());
        CHECK(reader.cache_bytes() > 0);
    }
    ::unlink(path.c_str());
}

static void test_file_identity_binding() {
    const std::string path = fixture_path();
    const std::string replacement = fixture_path();
    CHECK(!path.empty());
    CHECK(!replacement.empty());
    constexpr uint64_t data_off = 4097;
    constexpr uint32_t row_bytes = 72;
    constexpr uint64_t rows = 16;
    std::vector<uint8_t> table(size_t(rows) * row_bytes, 0x5a);
    auto write_fixture = [&](const std::string& target) {
        int fd = ::open(target.c_str(), O_WRONLY | O_TRUNC);
        CHECK(fd >= 0);
        std::vector<uint8_t> prefix(size_t(data_off), 0xa5);
        write_all(fd, prefix.data(), prefix.size(), 0);
        write_all(fd, table.data(), table.size(), data_off);
        ::close(fd);
    };
    write_fixture(path);
    q4iq::PleDesc d{};
    d.data_off = data_off;
    d.row_bytes = row_bytes;
    d.rows = rows;
    d.bytes = uint64_t(row_bytes) * rows;
    FILE* validated = std::fopen(path.c_str(), "rb");
    CHECK(validated != nullptr);
    q4iq::PleDirectReader::FileIdentity identity{};
    CHECK(q4iq::PleDirectReader::file_identity(validated, identity));
    std::fclose(validated);

    q4iq::PleDirectReader reader;
    std::string error;
    CHECK(reader.open(path, d, 1, 2, error, 0, &identity));

    // Replacing the pathname with a same-size file must not satisfy the
    // identity check captured from the validated handle.
    write_fixture(replacement);
    CHECK(::rename(replacement.c_str(), path.c_str()) == 0);
    q4iq::PleDirectReader replaced;
    CHECK(!replaced.open(path, d, 1, 2, error, 0, &identity));
    CHECK(error.find("identity") != std::string::npos);
    ::unlink(path.c_str());
}

static void test_invalid_row_and_short_read() {
    const std::string path = fixture_path();
    CHECK(!path.empty());
    int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
    CHECK(fd >= 0);
    std::vector<uint8_t> bytes(12288, 0x5a);
    write_all(fd, bytes.data(), bytes.size(), 0);
    ::close(fd);

    q4iq::PleDesc d{};
    d.data_off = 4096;
    d.row_bytes = 256;
    d.rows = 20;
    d.bytes = uint64_t(d.row_bytes) * d.rows;
    q4iq::PleDirectReader reader;
    std::string error;
    CHECK(reader.open(path, d, 1, 2, error));
    fd = ::open(path.c_str(), O_WRONLY);
    CHECK(fd >= 0);
    CHECK(::ftruncate(fd, 8192) == 0);
    ::close(fd);
    uint8_t out[256]{};
    int64_t bad = 20;
    CHECK(!reader.read_rows(&bad, 1, out, error));
    CHECK(error.find("outside") != std::string::npos);
    int64_t truncated = 19; // logical interval exceeds the physical file
    CHECK(!reader.read_rows(&truncated, 1, out, error));
    CHECK(error.find("short/error") != std::string::npos);
    ::unlink(path.c_str());
}
#endif

int main() {
#if defined(__linux__)
    test_unaligned_tail_cache_and_eviction();
    test_all_formats_byte_and_bf16_parity();
    test_cache_budget_includes_slot_markers();
    test_file_identity_binding();
    test_invalid_row_and_short_read();
#else
    std::puts("ple_direct_io_test: skipped (Linux O_DIRECT test)");
#endif
    std::printf("ple_direct_io_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
