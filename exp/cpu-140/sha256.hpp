#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace cpu137 {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        len_ = 0;
        buf_.clear();
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        len_ += n;
        if (!buf_.empty()) {
            size_t take = std::min(n, size_t(64) - buf_.size());
            buf_.insert(buf_.end(), p, p + take);
            p += take; n -= take;
            if (buf_.size() == 64) { block(buf_.data()); buf_.clear(); }
        }
        while (n >= 64) { block(p); p += 64; n -= 64; }
        if (n) buf_.assign(p, p + n);
    }
    void update(const std::vector<uint8_t>& v) { update(v.data(), v.size()); }
    std::array<uint8_t,32> finish() {
        uint64_t bits = len_ * 8u;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_.size() != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[7-i] = uint8_t(bits >> (8*i));
        // buffer is 56 bytes; append length bytes directly without altering len_ semantics
        buf_.insert(buf_.end(), len_be, len_be + 8);
        block(buf_.data());
        buf_.clear();
        std::array<uint8_t,32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j)
                out[4*i+j] = uint8_t(h_[i] >> (24 - 8*j));
        return out;
    }
    std::string hex() {
        auto d = finish();
        static const char* k = "0123456789abcdef";
        std::string s(64, '0');
        for (size_t i = 0; i < 32; ++i) {
            s[2*i] = k[d[i] >> 4];
            s[2*i+1] = k[d[i] & 15];
        }
        return s;
    }
private:
    int gi = 0;
    std::array<uint32_t,8> h_{};
    uint64_t len_ = 0;
    std::vector<uint8_t> buf_;

    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32-n)); }
    void block(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4*i])<<24) | (uint32_t(p[4*i+1])<<16) |
                   (uint32_t(p[4*i+2])<<8) | uint32_t(p[4*i+3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15]>>3);
            uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2]>>10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0],b=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],hh=h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e,6)^rotr(e,11)^rotr(e,25);
            uint32_t ch = (e&f)^((~e)&g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a,2)^rotr(a,13)^rotr(a,22);
            uint32_t maj = (a&b)^(a&c)^(b&c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d;
        h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=hh;
    }
};

inline std::string sha256_hex(const void* data, size_t n) {
    Sha256 s; s.update(data, n); return s.hex();
}
inline std::string sha256_hex(const std::vector<uint8_t>& v) {
    return sha256_hex(v.data(), v.size());
}
template<typename T>
inline std::string sha256_hex(const std::vector<T>& v) {
    return sha256_hex(v.data(), v.size() * sizeof(T));
}
template<typename T, size_t N>
inline std::string sha256_hex(const std::array<T,N>& v) {
    return sha256_hex(v.data(), v.size() * sizeof(T));
}

} // namespace cpu137
