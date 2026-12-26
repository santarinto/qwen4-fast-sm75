#include "host_bank140.hpp"

#include <cstdio>
#include <string>
#include <vector>

static bool check_valid() {
    std::vector<int> pages = {0, 0, 1, 1, 0, 0, 1, 1};
    q4sm140::PlacementCount c;
    std::string err;
    if (!q4sm140::verify_split_page_nodes(pages, 2, 4, c, err)) return false;
    return c.node0_pages == 4 && c.node1_pages == 4 && c.other_pages == 0 && c.regions == 2;
}

int main() {
    int bad = 0;
    if (!check_valid()) {
        std::fprintf(stderr, "valid per-half placement rejected\n");
        ++bad;
    }
    // Same aggregate totals (4 pages on each node) but interleaved halves.
    {
        std::vector<int> pages = {0, 1, 0, 1, 0, 1, 0, 1};
        q4sm140::PlacementCount c;
        std::string err;
        if (q4sm140::verify_split_page_nodes(pages, 2, 4, c, err)) {
            std::fprintf(stderr, "interleaved placement accepted\n");
            ++bad;
        }
        if (err.find("expert=0 page=1") == std::string::npos) {
            std::fprintf(stderr, "unexpected interleaved error: %s\n", err.c_str());
            ++bad;
        }
    }
    // Wrong half, foreign node, geometry/count mismatches.
    {
        std::vector<int> pages = {0, 0, 0, 1, 0, 0, 1, 1};
        q4sm140::PlacementCount c;
        std::string err;
        if (q4sm140::verify_split_page_nodes(pages, 2, 4, c, err)) ++bad;
    }
    {
        std::vector<int> pages = {0, 2, 1, 1};
        q4sm140::PlacementCount c;
        std::string err;
        if (q4sm140::verify_split_page_nodes(pages, 1, 4, c, err)) ++bad;
        if (c.other_pages != 1) ++bad;
    }
    {
        q4sm140::PlacementCount c;
        std::string err;
        std::vector<int> pages = {0, 1};
        if (q4sm140::verify_split_page_nodes(pages, 1, 4, c, err)) ++bad;
        if (q4sm140::verify_split_page_nodes(pages, 1, 3, c, err)) ++bad;
        if (q4sm140::verify_split_page_nodes({}, 1, 2, c, err)) ++bad;
    }
    std::printf("HOST_BANK140_TEST bad=%d\n", bad);
    return bad != 0;
}
