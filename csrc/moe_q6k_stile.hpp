#pragma once

// Host-only, byte-exact lane-packed Q6_K TP2 tile contract.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace q4iq {
struct q6k_block_wire { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
static_assert(sizeof(q6k_block_wire)==210, "canonical Q6_K block is 210 bytes");
constexpr size_t Q6K_STILE_TILE_BYTES=3360;
static_assert(Q6K_STILE_TILE_BYTES==16u*210u,"Q6_K tile is 16 rows x one K=256 superblock");

// Tile byte offsets: q payload [8 groups][16 rows][24 bytes], then
// scales [8 groups][16 rows][2 bytes], then d [16 rows][2 bytes].
constexpr size_t Q6K_STILE_Q_BYTES=3072;
constexpr size_t Q6K_STILE_SCALE_OFFSET=3072;
constexpr size_t Q6K_STILE_D_OFFSET=3328;

inline bool q6k_matrix_bytes(int rows,int k_blocks,size_t& bytes) {
    if(rows<=0||k_blocks<=0||(rows&15)!=0) return false;
    const size_t r=static_cast<size_t>(rows), k=static_cast<size_t>(k_blocks);
    if(r>std::numeric_limits<size_t>::max()/k/210u) return false;
    bytes=r*k*210u; return true;
}

inline int q6k_group(int sub8) { return sub8; }
inline size_t q6k_qgroup_offset(int group,int row) {
    return (static_cast<size_t>(group)*16u+static_cast<size_t>(row))*24u;
}
inline size_t q6k_scale_offset(int group,int row) {
    return Q6K_STILE_SCALE_OFFSET+(static_cast<size_t>(group)*16u+static_cast<size_t>(row))*2u;
}
inline size_t q6k_d_offset(int row) { return Q6K_STILE_D_OFFSET+static_cast<size_t>(row)*2u; }

// Row-major canonical source [row][K-superblock] to [row-band][K-superblock]
// compact tiles. In-place use is safe because each complete source tile is
// buffered before destination bytes in its row band are written.
inline bool repack_q6k_to_stile(const uint8_t* raw,size_t raw_bytes,uint8_t* dst,int rows,int k_blocks) {
    size_t need=0;
    if(!raw||!dst||!q6k_matrix_bytes(rows,k_blocks,need)||raw_bytes!=need) return false;
    std::vector<uint8_t> band(static_cast<size_t>(k_blocks)*Q6K_STILE_TILE_BYTES);
    for(int rb=0;rb<rows;rb+=16) {
        // Source row-major and destination tile-major differ within a band.
        // Stage the whole band before writing, making exact in-place use safe.
        for(int kb=0;kb<k_blocks;++kb) {
            uint8_t* tile=band.data()+static_cast<size_t>(kb)*Q6K_STILE_TILE_BYTES;
            std::memset(tile,0,Q6K_STILE_TILE_BYTES);
            for(int r=0;r<16;++r) {
                const size_t ro=(static_cast<size_t>(rb+r)*k_blocks+kb)*210u;
                q6k_block_wire b{}; std::memcpy(&b,raw+ro,210u);
                for(int g=0;g<8;++g) {
                    const int ip=g>>2,qg=g&3,qo=64*ip+32*(qg&1),qs=qg>=2?4:0,qho=32*ip,qhs=2*qg;
                    const size_t qoff=q6k_qgroup_offset(g,r),so=q6k_scale_offset(g,r);
                    for(int j=0;j<32;++j) {
                        const unsigned lo=(b.ql[qo+j]>>qs)&15u, hi=(b.qh[qho+j]>>qhs)&3u;
                        tile[qoff+j/2]|=static_cast<uint8_t>(lo<<(4*(j&1)));
                        tile[qoff+16+j/4]|=static_cast<uint8_t>(hi<<(2*(j&3)));
                    }
                    tile[so]=static_cast<uint8_t>(b.scales[2*g]);
                    tile[so+1]=static_cast<uint8_t>(b.scales[2*g+1]);
                }
                std::memcpy(tile+q6k_d_offset(r),&b.d,2);
            }
        }
        std::memcpy(dst+static_cast<size_t>(rb)*k_blocks*210u,band.data(),band.size());
    }
    return true;
}
inline bool unpack_q6k_from_stile(const uint8_t* src,size_t src_bytes,uint8_t* raw,int rows,int k_blocks) {
    size_t need=0;
    if(!src||!raw||!q6k_matrix_bytes(rows,k_blocks,need)||src_bytes!=need) return false;
    std::vector<uint8_t> band(static_cast<size_t>(k_blocks)*Q6K_STILE_TILE_BYTES);
    for(int rb=0;rb<rows;rb+=16) {
        const size_t band_off=static_cast<size_t>(rb)*k_blocks*210u;
        std::memcpy(band.data(),src+band_off,band.size());
        for(int kb=0;kb<k_blocks;++kb) {
            const size_t in=static_cast<size_t>(kb)*Q6K_STILE_TILE_BYTES;
            for(int r=0;r<16;++r) {
                q6k_block_wire b{};
                for(int g=0;g<8;++g) {
                    const int ip=g>>2,qg=g&3,qo=64*ip+32*(qg&1),qs=qg>=2?4:0,qho=32*ip,qhs=2*qg;
                    const size_t qoff=q6k_qgroup_offset(g,r),so=q6k_scale_offset(g,r);
                    for(int j=0;j<32;++j) {
                        const uint8_t lb=band[in+qoff+j/2],hb=band[in+qoff+16+j/4];
                        const unsigned lo=(j&1)?lb>>4:lb&15u,hi=(hb>>(2*(j&3)))&3u;
                        uint8_t& ql=b.ql[qo+j];
                        ql=qs?static_cast<uint8_t>((ql&15u)|(lo<<4)):static_cast<uint8_t>((ql&240u)|lo);
                        b.qh[qho+j]=static_cast<uint8_t>(b.qh[qho+j]|(hi<<qhs));
                    }
                    b.scales[2*g]=static_cast<int8_t>(band[in+so]);
                    b.scales[2*g+1]=static_cast<int8_t>(band[in+so+1]);
                }
                std::memcpy(&b.d,band.data()+in+q6k_d_offset(r),2);
                const size_t out=(static_cast<size_t>(r)*k_blocks+kb)*210u;
                std::memcpy(raw+band_off+out,&b,210u);
            }
        }
    }
    return true;
}
inline int q6k_code(const q6k_block_wire& b,int i) {
    if(i<0||i>=256) return 0;
    const int g=i>>5,j=i&31,ip=g>>2,qg=g&3,qo=64*ip+32*(qg&1),qs=qg>=2?4:0,qho=32*ip,qhs=2*qg;
    return static_cast<int>(((b.ql[qo+j]>>qs)&15u)|(((b.qh[qho+j]>>qhs)&3u)<<4))-32;
}
inline int8_t q6k_scale(const q6k_block_wire& b,int i) {
    if(i<0||i>=256) return 0;
    const int g=i>>5, local=i&31;
    return b.scales[2*g+(local>>4)];
}
} // namespace q4iq
