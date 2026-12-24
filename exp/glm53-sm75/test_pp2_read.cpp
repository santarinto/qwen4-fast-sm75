// CPU-only tests for ExpertMatrix direct and vector expert reads.
#include "glm_s24_moe.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>

using q4iq::glm_s24::ExpertMatrix;

namespace {

struct TempFile {
    FILE* file;
    explicit TempFile(const std::vector<uint8_t>& bytes) {
        file = std::tmpfile();
        assert(file != nullptr);
        if (!bytes.empty())
            assert(std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size());
        assert(std::fflush(file) == 0);
        assert(std::fseek(file, 0, SEEK_SET) == 0);
    }
    ~TempFile() {
        if (file) std::fclose(file);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

template <typename Fn>
void expect_failure(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::runtime_error& error) {
        threw = true;
        assert(std::string(error.what()) == message);
    }
    assert(threw);
}

std::vector<uint8_t> pattern(std::size_t size, uint32_t seed) {
    std::vector<uint8_t> data(size);
    for (std::size_t i = 0; i < size; ++i)
        data[i] = static_cast<uint8_t>((i * 29u + seed + (i >> 3)) & 0xffu);
    return data;
}

void check_guards(const std::vector<uint8_t>& buffer, std::size_t guard,
                  std::size_t body, uint8_t sentinel) {
    for (std::size_t i = 0; i < guard; ++i)
        assert(buffer[i] == sentinel);
    for (std::size_t i = guard + body; i < buffer.size(); ++i)
        assert(buffer[i] == sentinel);
}

} // namespace

int main() {
    // Two PP2 ranks may seek different expert slices inside one open shard.
    {
        constexpr std::size_t stride = 1031;
        auto data = pattern(288*stride, 13);
        TempFile shard(data);
        ExpertMatrix bank{shard.file,0,stride};
        auto read = [&](int parity) {
            std::vector<uint8_t> dst(stride);
            for (int i=0; i<4096; ++i) {
                int id = (i*74 + parity) % 288;
                if (parity) bank.read(id,dst);
                else bank.read_into(id,dst.data(),dst.size());
                assert(!std::memcmp(dst.data(),data.data()+id*stride,stride));
            }
        };
        std::thread other(read,1);
        read(0);
        other.join();
    }
    // Valid nonzero file offset and boundary IDs: vector/direct parity and guards.
    {
        constexpr std::size_t stride = 37;
        constexpr std::size_t offset = 53;
        constexpr std::size_t guard = 11;
        const uint8_t sentinel = 0xA5;
        const auto content = pattern(offset + 288 * stride + 19, 7);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};

        for (int id : {0, 1, 17, 143, 287}) {
            const std::size_t start = offset + static_cast<std::size_t>(id) * stride;
            std::vector<uint8_t> expected(content.begin() + static_cast<std::ptrdiff_t>(start),
                                          content.begin() + static_cast<std::ptrdiff_t>(start + stride));

            std::vector<uint8_t> bytes(3, 0xCC);
            matrix.read(id, bytes);
            assert(bytes.size() == stride);
            assert(bytes == expected);

            std::vector<uint8_t> destination(guard + stride + guard, sentinel);
            matrix.read_into(id, destination.data() + guard, stride);
            assert(std::memcmp(destination.data() + guard, expected.data(), stride) == 0);
            check_guards(destination, guard, stride, sentinel);

            // Larger destination capacity must not write beyond stride bytes.
            std::vector<uint8_t> larger(guard + stride + 23, sentinel);
            matrix.read_into(id, larger.data() + guard, stride + 13);
            assert(std::memcmp(larger.data() + guard, expected.data(), stride) == 0);
            check_guards(larger, guard, stride, sentinel);
        }

        // Existing vector read keeps resize behavior when shrinking or growing.
        std::vector<uint8_t> large(stride + 9, 0xEE);
        matrix.read(287, large);
        assert(large.size() == stride);
        std::vector<uint8_t> direct(stride);
        matrix.read_into(287, direct.data(), direct.size());
        assert(large == direct);

        for (int bad : {-1, 288, 1000}) {
            std::vector<uint8_t> bytes(5, 0x77);
            expect_failure([&] { matrix.read(bad, bytes); }, "invalid expert slice");
            assert(bytes.size() == 5);
            for (uint8_t byte : bytes) assert(byte == 0x77);

            std::vector<uint8_t> destination(guard + stride + guard, sentinel);
            expect_failure([&] {
                matrix.read_into(bad, destination.data() + guard, stride);
            }, "invalid expert slice");
            for (uint8_t byte : destination) assert(byte == sentinel);
        }

        expect_failure([&] {
            matrix.read_into(0, nullptr, stride);
        }, "invalid expert destination");
        for (std::size_t capacity : {std::size_t(0), std::size_t(1), stride - 1}) {
            std::vector<uint8_t> destination(guard + stride + guard, sentinel);
            expect_failure([&] {
                matrix.read_into(0, destination.data() + guard, capacity);
            }, "invalid expert destination");
            for (uint8_t byte : destination) assert(byte == sentinel);
        }
    }

    // All 288 valid IDs match the existing vector reader byte-for-byte.
    {
        constexpr std::size_t stride = 13;
        constexpr std::size_t offset = 29;
        const auto content = pattern(offset + 288 * stride + 5, 31);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};
        std::vector<uint8_t> direct(stride);
        for (int id = 0; id < 288; ++id) {
            std::vector<uint8_t> bytes;
            matrix.read(id, bytes);
            matrix.read_into(id, direct.data(), direct.size());
            assert(bytes.size() == stride && bytes == direct);
            const std::size_t start = offset + static_cast<std::size_t>(id) * stride;
            assert(std::memcmp(bytes.data(), content.data() + start, stride) == 0);
        }
    }

    // Null file and zero stride are rejected by both interfaces.
    {
        const auto content = pattern(128, 3);
        TempFile source(content);
        constexpr std::size_t stride = 22;
        constexpr std::size_t guard = 5;
        const uint8_t sentinel = 0x5A;

        ExpertMatrix no_file{nullptr, 7, stride};
        std::vector<uint8_t> bytes(4, 0x33);
        expect_failure([&] { no_file.read(0, bytes); }, "invalid expert slice");
        assert(bytes.size() == 4);
        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        expect_failure([&] {
            no_file.read_into(0, destination.data() + guard, stride);
        }, "invalid expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);

        ExpertMatrix zero_stride{source.file, 7, 0};
        expect_failure([&] { zero_stride.read(0, bytes); }, "invalid expert slice");
        assert(bytes.size() == 4);
        expect_failure([&] {
            zero_stride.read_into(0, destination.data() + guard, stride);
        }, "invalid expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);
    }

    // Short/truncated files fail without touching guard bytes.
    {
        constexpr std::size_t stride = 16;
        constexpr std::size_t offset = 5;
        constexpr std::size_t guard = 7;
        const uint8_t sentinel = 0xC3;
        const auto content = pattern(offset + stride + 7, 11);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};

        std::vector<uint8_t> first(stride);
        matrix.read_into(0, first.data(), first.size());
        assert(std::memcmp(first.data(), content.data() + offset, stride) == 0);

        std::vector<uint8_t> bytes(2, 0x44);
        expect_failure([&] { matrix.read(1, bytes); }, "incomplete expert slice");
        assert(bytes.size() == stride);  // Existing vector behavior resizes first.
        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.read_into(1, destination.data() + guard, stride);
        }, "incomplete expert slice");
        for (std::size_t i = 0; i < guard; ++i) assert(destination[i] == sentinel);
        for (std::size_t i = guard + stride; i < destination.size(); ++i)
            assert(destination[i] == sentinel);
        for (std::size_t i = 0; i < 7; ++i)
            assert(destination[guard + i] == content[offset + stride + i]);

        // Seek beyond EOF also fails incomplete for both interfaces.
        std::vector<uint8_t> far(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.read_into(287, far.data() + guard, stride);
        }, "incomplete expert slice");
        for (std::size_t i = 0; i < guard; ++i) assert(far[i] == sentinel);
        for (std::size_t i = guard + stride; i < far.size(); ++i)
            assert(far[i] == sentinel);
    }

    // A short first slice can write only its available prefix.
    {
        constexpr std::size_t stride = 12;
        constexpr std::size_t offset = 9;
        constexpr std::size_t guard = 4;
        const uint8_t sentinel = 0x96;
        const auto content = pattern(offset + stride / 2, 23);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};
        std::vector<uint8_t> bytes(1, 0x22);
        expect_failure([&] { matrix.read(0, bytes); }, "incomplete expert slice");
        assert(bytes.size() == stride);
        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.read_into(0, destination.data() + guard, stride);
        }, "incomplete expert slice");
        for (std::size_t i = 0; i < guard; ++i) assert(destination[i] == sentinel);
        for (std::size_t i = guard + stride; i < destination.size(); ++i)
            assert(destination[i] == sentinel);
        for (std::size_t i = 0; i < stride / 2; ++i)
            assert(destination[guard + i] == content[offset + i]);
        for (std::size_t i = stride / 2; i < stride; ++i)
            assert(destination[guard + i] == sentinel);
    }

    // pread_into is positional, guard-safe, and concurrent-safe on one FILE.
    {
        constexpr std::size_t stride = 1031;
        constexpr std::size_t offset = 17;
        constexpr std::size_t guard = 9;
        const uint8_t sentinel = 0xA5;
        const auto data = pattern(offset + 288 * stride + 13, 41);
        TempFile shard(data);
        ExpertMatrix bank{shard.file, offset, stride};

        assert(std::fseek(shard.file, 23, SEEK_SET) == 0);
        const long position = std::ftell(shard.file);
        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        bank.pread_into(143, destination.data() + guard, stride + 7);
        const std::size_t start = offset + 143 * stride;
        assert(std::memcmp(destination.data() + guard, data.data() + start,
                           stride) == 0);
        check_guards(destination, guard, stride, sentinel);
        assert(std::ftell(shard.file) == position);

        auto worker = [&](int parity) {
            std::vector<uint8_t> dst(stride);
            for (int i = 0; i < 4096; ++i) {
                const int id = (i * 74 + parity) % 288;
                bank.pread_into(id, dst.data(), dst.size());
                assert(std::memcmp(dst.data(), data.data() + offset + id * stride,
                                   stride) == 0);
            }
        };
        std::thread other(worker, 1);
        worker(0);
        other.join();

        // pread_into coexists with stdio read_into on the same FILE.
        std::vector<uint8_t> direct(stride);
        std::thread mixed([&] {
            for (int id = 0; id < 288; ++id) {
                std::vector<uint8_t> bytes;
                bank.read(id, bytes);
                assert(std::memcmp(bytes.data(), data.data() + offset + id * stride,
                                   stride) == 0);
            }
        });
        for (int id = 0; id < 288; ++id) {
            bank.pread_into(id, direct.data(), direct.size());
            assert(std::memcmp(direct.data(), data.data() + offset + id * stride,
                               stride) == 0);
        }
        mixed.join();
    }

    // pread_into validates destination, matrix/file bounds, and I/O errors.
    {
        constexpr std::size_t stride = 19;
        constexpr std::size_t offset = 11;
        constexpr std::size_t guard = 5;
        const uint8_t sentinel = 0x5A;
        const auto content = pattern(offset + 288 * stride + 3, 17);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};

        std::vector<uint8_t> larger(guard + stride + 23, sentinel);
        matrix.pread_into(287, larger.data() + guard, stride + 13);
        const std::size_t start = offset + 287 * stride;
        assert(std::memcmp(larger.data() + guard, content.data() + start,
                           stride) == 0);
        check_guards(larger, guard, stride, sentinel);

        for (int bad : {-1, 288, 1000}) {
            std::vector<uint8_t> destination(guard + stride + guard, sentinel);
            expect_failure([&] {
                matrix.pread_into(bad, destination.data() + guard, stride);
            }, "invalid expert slice");
            for (uint8_t byte : destination) assert(byte == sentinel);
        }
        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.pread_into(0, nullptr, stride);
        }, "invalid expert destination");
        for (std::size_t capacity : {std::size_t(0), std::size_t(1), stride - 1}) {
            destination.assign(destination.size(), sentinel);
            expect_failure([&] {
                matrix.pread_into(0, destination.data() + guard, capacity);
            }, "invalid expert destination");
            for (uint8_t byte : destination) assert(byte == sentinel);
        }

        ExpertMatrix no_file{nullptr, 7, stride};
        destination.assign(destination.size(), sentinel);
        expect_failure([&] {
            no_file.pread_into(0, destination.data() + guard, stride);
        }, "invalid expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);
        ExpertMatrix zero_stride{source.file, 7, 0};
        expect_failure([&] {
            zero_stride.pread_into(0, destination.data() + guard, stride);
        }, "invalid expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);

        ExpertMatrix overflow{source.file,
                              std::numeric_limits<uint64_t>::max() - 4, stride};
        expect_failure([&] {
            overflow.pread_into(1, destination.data() + guard, stride);
        }, "invalid expert slice");
        ExpertMatrix off_limit{source.file,
                               static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - 4,
                               stride};
        expect_failure([&] {
            off_limit.pread_into(1, destination.data() + guard, stride);
        }, "invalid expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);

        FILE* write_only = std::fopen("/dev/null", "w");
        assert(write_only != nullptr);
        ExpertMatrix unreadable{write_only, 0, stride};
        destination.assign(destination.size(), sentinel);
        expect_failure([&] {
            unreadable.pread_into(0, destination.data() + guard, stride);
        }, "incomplete expert slice");
        for (uint8_t byte : destination) assert(byte == sentinel);
        assert(std::fclose(write_only) == 0);
    }

    // pread_into short/truncated reads write the available prefix and stop safely.
    {
        constexpr std::size_t stride = 16;
        constexpr std::size_t offset = 5;
        constexpr std::size_t guard = 7;
        const uint8_t sentinel = 0xC3;
        const auto content = pattern(offset + stride + 7, 11);
        TempFile source(content);
        ExpertMatrix matrix{source.file, offset, stride};

        std::vector<uint8_t> first(stride);
        matrix.pread_into(0, first.data(), first.size());
        assert(std::memcmp(first.data(), content.data() + offset, stride) == 0);

        std::vector<uint8_t> destination(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.pread_into(1, destination.data() + guard, stride);
        }, "incomplete expert slice");
        for (std::size_t i = 0; i < guard; ++i) assert(destination[i] == sentinel);
        for (std::size_t i = guard + stride; i < destination.size(); ++i)
            assert(destination[i] == sentinel);
        for (std::size_t i = 0; i < 7; ++i)
            assert(destination[guard + i] == content[offset + stride + i]);

        std::vector<uint8_t> far(guard + stride + guard, sentinel);
        expect_failure([&] {
            matrix.pread_into(287, far.data() + guard, stride);
        }, "incomplete expert slice");
        for (uint8_t byte : far) assert(byte == sentinel);

        constexpr std::size_t short_stride = 12;
        constexpr std::size_t short_offset = 9;
        constexpr std::size_t short_guard = 4;
        const auto short_content = pattern(short_offset + short_stride / 2, 23);
        TempFile short_source(short_content);
        ExpertMatrix short_matrix{short_source.file, short_offset, short_stride};
        std::vector<uint8_t> short_dst(short_guard + short_stride + short_guard,
                                       sentinel);
        expect_failure([&] {
            short_matrix.pread_into(0, short_dst.data() + short_guard,
                                    short_stride);
        }, "incomplete expert slice");
        for (std::size_t i = 0; i < short_guard; ++i)
            assert(short_dst[i] == sentinel);
        for (std::size_t i = short_guard + short_stride; i < short_dst.size(); ++i)
            assert(short_dst[i] == sentinel);
        for (std::size_t i = 0; i < short_stride / 2; ++i)
            assert(short_dst[short_guard + i] == short_content[short_offset + i]);
        for (std::size_t i = short_stride / 2; i < short_stride; ++i)
            assert(short_dst[short_guard + i] == sentinel);
    }

    return 0;
}
