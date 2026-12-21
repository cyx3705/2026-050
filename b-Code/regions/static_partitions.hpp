#pragma once
#include "topology_reader.hpp"
#include "nomos/json_reader.hpp"
#include <tuple>
#include <queue>

namespace nomos::vectors {
inline Vec3 capFromBounds(double westDeg, double southDeg, double eastDeg, double northDeg, double& outRadius) noexcept {
    const double west = westDeg * kRad, south = southDeg * kRad, east = eastDeg * kRad, north = northDeg * kRad;
    outRadius = std::min(kPi, (east - west + north - south) * 0.5 + 1e-4);
    return unitVec((west + east) * 0.5, (south + north) * 0.5);
}

struct RegionPeriod {
    int fromYear = 2000;
    int toYear = 2000;
    std::string fromDate, untilDate;

};

struct RegionSlice {
    std::string code;
    RegionPeriod period;
};

struct RegionChunkMeta {
    std::uint32_t sliceIdx = 0;
    int level = 0;
    int lod = 0;
    bool early = false;
    std::uint64_t offset = 0;
    std::uint32_t count = 0;
    Vec3 center;
    double radius = 0.0;
    double minLonDeg = 180.0, minLatDeg = 90.0, maxLonDeg = -180.0, maxLatDeg = -90.0;
};

struct RegionGroup {
    std::vector<std::uint32_t> chunkIndices;
    std::uint8_t lodMaskAll = 0;
    std::uint8_t lodMaskEarly = 0;
    std::uint8_t lodMaskRegular = 0;
};

struct CountryCap {
    Vec3 center;
    double radius = -1.0;
};

struct RegionDataset {
    std::unique_ptr<topology::File> data;
    const double* coords(const RegionChunkMeta& ch) const {
        return data->read<double>({ch.offset,4ULL*ch.count}).ptr;
    }
    std::vector<RegionSlice> slices;
    std::vector<RegionChunkMeta> chunks;
    std::vector<RegionGroup> groups;
    std::vector<CountryCap> countryCaps;
};

inline int bestLodInMask(std::uint8_t mask, int maxLod) noexcept {
    for (int l = std::min(maxLod, 7); l >= 0; --l) {
        if ((mask & (1U << l)) != 0U) return l;
    }
    return maxLod;
}

RegionDataset loadRegionDataset(const std::filesystem::path& jsonPath, bool isRegionsFile) {
    const std::string src = readFileExact(jsonPath);
    JsonReader sc(src);
    RegionDataset ds;
    std::uint64_t schemaVersion = 0;
    std::string segmentsFile;
    std::map<std::tuple<std::string, int, int, std::string, std::string>, std::uint32_t> sliceLookup;
    auto internSlice = [&](const std::string& code, const RegionPeriod& period) -> std::uint32_t {
        auto [it, inserted] = sliceLookup.emplace(
            std::make_tuple(code, period.fromYear, period.toYear, period.fromDate, period.untilDate),
            static_cast<std::uint32_t>(ds.slices.size()));
        if (inserted) ds.slices.push_back({code, period});
        return it->second;
    };

    sc.object([&](const std::string& key) {
        if (key == "schemaVersion") {
            schemaVersion = sc.parseUint();
        } else if (key == "segments") {
            segmentsFile = sc.parseString();
        } else if (key == "chunks") {
            sc.array([&] {
                RegionChunkMeta meta;
                RegionPeriod period;
                std::string code;
                double w = 0.0, s = 0.0, e = 0.0, n = 0.0;
                bool hasBounds = false;
                sc.object([&](const std::string& ck) {
                    if (ck == "iso") {
                        code = sc.parseString();
                    } else if (ck == "fromYear") {
                        period.fromYear = static_cast<int>(sc.parseUint());
                    } else if (ck == "toYear") {
                        period.toYear = static_cast<int>(sc.parseUint());
                    } else if (ck == "fromDate") {
                        period.fromDate = sc.parseString();
                    } else if (ck == "untilDate") {
                        period.untilDate = sc.parseString();
                    } else if (ck == "level") {
                        meta.level = static_cast<int>(sc.parseUint());
                    } else if (ck == "lod") {
                        meta.lod = static_cast<int>(sc.parseUint());
                    } else if (ck == "early") {
                        meta.early = sc.parseBool();
                    } else if (ck == "offset") {
                        meta.offset = sc.parseUint();
                    } else if (ck == "count") {
                        meta.count = sc.parseInteger<std::uint32_t>();
                    } else if (ck == "bounds") {
                        sc.expect('[');
                        w = sc.parseDouble(); sc.expect(',');
                        s = sc.parseDouble(); sc.expect(',');
                        e = sc.parseDouble(); sc.expect(',');
                        n = sc.parseDouble();
                        sc.expect(']');
                        hasBounds = true;
                    } else {
                        sc.skipValue();
                    }
                });
                if (code.empty()) throw std::runtime_error("Region chunk missing polity code");
                meta.sliceIdx = internSlice(code, period);
                if (!hasBounds) throw std::runtime_error("Chunk missing bounds");
                meta.minLonDeg = w; meta.minLatDeg = s; meta.maxLonDeg = e; meta.maxLatDeg = n;
                const double west = w * kRad, south = s * kRad, east = e * kRad, north = n * kRad;
                meta.center = unitVec((west + east) * 0.5, (south + north) * 0.5);
                meta.radius = (east - west + north - south) * 0.5;
                ds.chunks.push_back(meta);
            });
        } else {
            sc.skipValue();
        }
    });
    if (!sc.atEnd()) throw std::runtime_error("Trailing index data");

    const char* expected = isRegionsFile ? "region-segments.bin" : "region-perimeters.bin";
    if (schemaVersion != 2 || segmentsFile != expected) {
        throw std::runtime_error("Invalid point partition index");
    }
    if (isRegionsFile) {
        ds.groups.assign(ds.slices.size() * 3ULL, {});
        struct BBoxDeg { double w = 180.0, s = 90.0, e = -180.0, n = -90.0; };
        std::vector<BBoxDeg> cbox(ds.slices.size());
        for (std::size_t i = 0; i < ds.chunks.size(); ++i) {
            const auto& ch = ds.chunks[i];
            if (ch.sliceIdx < ds.slices.size() && ch.level >= 0 && ch.level <= 2) {
                auto& g = ds.groups[static_cast<std::size_t>(ch.sliceIdx) * 3ULL + static_cast<std::size_t>(ch.level)];
                g.chunkIndices.push_back(static_cast<std::uint32_t>(i));
                const auto bit = static_cast<std::uint8_t>(1U << std::clamp(ch.lod, 0, 7));
                g.lodMaskAll |= bit;
                if (ch.early) g.lodMaskEarly |= bit;
                else g.lodMaskRegular |= bit;
                auto& bb = cbox[ch.sliceIdx];
                bb.w = std::min(bb.w, ch.minLonDeg);
                bb.s = std::min(bb.s, ch.minLatDeg);
                bb.e = std::max(bb.e, ch.maxLonDeg);
                bb.n = std::max(bb.n, ch.maxLatDeg);
            }
        }
        ds.countryCaps.resize(ds.slices.size());
        for (std::size_t idx = 0; idx < ds.slices.size(); ++idx) {
            const auto& bb = cbox[idx];
            if (bb.e < bb.w) continue;
            if (bb.e - bb.w > 180.0) {
                ds.countryCaps[idx] = {unitVec(0.0, 0.0), kPi};
            } else {
                double rad = 0.0;
                const Vec3 ctr = capFromBounds(bb.w, bb.s, bb.e, bb.n, rad);
                ds.countryCaps[idx] = {ctr, rad};
            }
        }
    }
    ds.data = std::make_unique<topology::File>(jsonPath.parent_path() / segmentsFile);
    return ds;
}
} // namespace nomos::vectors
