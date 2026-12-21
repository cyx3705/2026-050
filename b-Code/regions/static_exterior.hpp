#pragma once
#include "source_cursor.hpp"

namespace nomos::region {
struct Exterior {
    using Block=CoastBlock;
    std::vector<Pt> points;
    std::vector<Block> blocks;
    std::unordered_map<int,std::vector<std::size_t>> bands;
    static int band(double y){return coastBand(y);}
    explicit Exterior(const std::filesystem::path& root);
};

inline Exterior::Exterior(const std::filesystem::path& root) {
    const auto bytes = readFileExact(root / L"边界场" / "exterior.bin");
    BinCursor cursor(bytes);
    const auto count = cursor.count(4);
    static_assert(sizeof(Pt) == 2 * sizeof(double));
    points.reserve(bytes.size() / sizeof(Pt));
    for (unsigned r = 0; r < count; ++r) {
        const auto n = cursor.count(sizeof(Pt));
        const auto raw = cursor.take(n * sizeof(Pt));
        if (n < 4) continue;
        const auto start = points.size();
        points.resize(start + n);
        std::memcpy(points.data() + start, raw.data(), raw.size());
        for (auto first = start; first + 1 < points.size(); first += 64) {
            const auto last = std::min(first + 64, points.size() - 1);
            Block block{first, last, {}};
            for (auto j = first; j <= last; ++j) block.box.include(points[j].x, points[j].y);
            for (int y = band(block.box.y0); y <= band(block.box.y1); ++y) bands[y].push_back(blocks.size());
            blocks.push_back(block);
        }
    }
    if (cursor.remaining()) throw std::runtime_error("Trailing exterior data");
}

} // namespace nomos::region
