#include "nomos/spatial_keys.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include "nomos/line_index.hpp"

namespace nomos {

namespace {
constexpr double kEarthRadius=6378137., kPi=3.14159265358979323846;

inline double hydroCosLat(double mercY) {
    return std::max(0.08, std::cos(2.0 * std::atan(std::exp(mercY / kEarthRadius)) - kPi * 0.5));
}

inline std::size_t nextPow2Hydro(std::size_t v) {
    std::size_t p = 64;
    while (p < v) p <<= 1;
    return p;
}

inline std::uint64_t packHydroKey(double gx, double gy) {
    const auto kx = static_cast<std::int32_t>(std::llround(gx * 0.25));
    const auto ky = static_cast<std::int32_t>(std::llround(gy * 0.25));
    return cellKey(kx, ky);
}

struct HydroGlobalHash {
    std::size_t cap = 0;
    std::size_t mask = 0;
    std::vector<std::uint64_t> keys;
    std::vector<std::int32_t> vals;

    void init(std::size_t expectedVerts) {
        cap = nextPow2Hydro(std::max<std::size_t>(64, expectedVerts * 2ULL));
        mask = cap - 1;
        keys.assign(cap, 0ULL);
        vals.assign(cap, -1);
    }

    void rehash() {
        const std::size_t newCap = cap * 2ULL;
        const std::size_t newMask = newCap - 1;
        std::vector<std::uint64_t> nKeys(newCap, 0ULL);
        std::vector<std::int32_t> nVals(newCap, -1);
        for (std::size_t i = 0; i < cap; ++i) {
            if (vals[i] < 0) continue;
            std::size_t h = CellHash{}(keys[i]) & newMask;
            while (nVals[h] >= 0) h = (h + 1) & newMask;
            nKeys[h] = keys[i];
            nVals[h] = vals[i];
        }
        cap = newCap;
        mask = newMask;
        keys = std::move(nKeys);
        vals = std::move(nVals);
    }

    template <typename OnNew>
    std::int32_t intern(double gx, double gy, std::int32_t& nV, OnNew&& onNew) {
        if (static_cast<std::size_t>(nV) * 4ULL >= cap * 3ULL) rehash();
        const std::uint64_t key = packHydroKey(gx, gy);
        std::size_t h = CellHash{}(key) & mask;
        for (;;) {
            const std::int32_t cur = vals[h];
            if (cur < 0) {
                const std::int32_t id = nV++;
                keys[h] = key;
                vals[h] = id;
                onNew(id);
                return id;
            }
            if (keys[h] == key) return cur;
            h = (h + 1) & mask;
        }
    }

    void release() {
        std::vector<std::uint64_t>().swap(keys);
        std::vector<std::int32_t>().swap(vals);
        cap = 0;
        mask = 0;
    }
};

// River, shoreline and lake connectivity use separate vertex sets with identical bounds.
class HydroComponents {
    struct Bounds { float minX, maxX, minY, maxY; };
    HydroGlobalHash hash;
    std::int32_t count = 0;
    std::vector<std::int32_t> parent;
    std::vector<Bounds> bounds;

    std::int32_t find(std::int32_t v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    }
public:
    explicit HydroComponents(std::size_t expected) {
        hash.init(expected);
        parent.reserve(expected);
        bounds.reserve(expected);
    }
    std::int32_t vertex(double x, double y) {
        return hash.intern(x, y, count, [&](std::int32_t id) {
            parent.push_back(id);
            const float fx = static_cast<float>(x), fy = static_cast<float>(y);
            bounds.push_back({fx, fx, fy, fy});
        });
    }
    std::int32_t join(std::int32_t u, std::int32_t v) {
        const auto a = find(u), b = find(v);
        if (a != b) {
            parent[b] = a;
            auto& dst = bounds[a];
            const auto& src = bounds[b];
            dst.minX = std::min(dst.minX, src.minX);
            dst.maxX = std::max(dst.maxX, src.maxX);
            dst.minY = std::min(dst.minY, src.minY);
            dst.maxY = std::max(dst.maxY, src.maxY);
        }
        return a;
    }
    std::int32_t finishIndex() {
        hash.release();
        return count;
    }
    double span(std::int32_t v) {
        const auto& b = bounds[find(v)];
        return std::hypot(double(b.maxX) - b.minX, double(b.maxY) - b.minY)
             * hydroCosLat(0.5 * (double(b.minY) + b.maxY));
    }
};

void readHydroTile(std::ifstream& in, const TiledLineBucket& tile, std::vector<float>& buf) {
    constexpr std::size_t stride = 6;
    buf.resize(static_cast<std::size_t>(tile.count) * stride);
    in.seekg(static_cast<std::streamoff>(tile.offset * stride * sizeof(float)));
    if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float))))
        throw std::runtime_error("Truncated water tile");
}

void writeRankLayer(
    std::ofstream& out,
    std::uint64_t& writtenSegs,
    const std::vector<TiledLineBucket>& tiles,
    std::uint64_t baseOffset,
    const std::vector<float>& layerRanks
) {
    if (tiles.empty()) return;
    static constexpr std::array<float, 4096> zeros{};
    for (const auto& t : tiles) {
        while (writtenSegs < t.offset) {
            const auto count = std::min<std::uint64_t>(t.offset - writtenSegs, zeros.size());
            out.write(reinterpret_cast<const char*>(zeros.data()), count * sizeof(float));
            if (!out) throw std::runtime_error("Cannot pad water ranks");
            writtenSegs += count;
        }
        const std::size_t localOff = static_cast<std::size_t>(t.offset - baseOffset);
        out.write(reinterpret_cast<const char*>(layerRanks.data() + localOff),
                  static_cast<std::streamsize>(static_cast<std::size_t>(t.count) * sizeof(float)));
        writtenSegs += t.count;
    }
}

void rankGlobalHydroLayer(
    const std::filesystem::path& srcBin,
    std::vector<TiledLineBucket> tiles,
    std::ofstream& out,
    std::uint64_t& writtenSegs
) {
    if (tiles.empty()) return;
    std::sort(tiles.begin(), tiles.end(), [](const TiledLineBucket& a, const TiledLineBucket& b) {
        return a.offset < b.offset;
    });
    const std::uint64_t baseOffset = tiles.front().offset;
    const std::uint64_t totalSegsU64 = tiles.back().offset + tiles.back().count - baseOffset;
    if (totalSegsU64 == 0ULL) return;
    const std::size_t totalSegs = static_cast<std::size_t>(totalSegsU64);

    std::ifstream in(srcBin, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open water lines binary");

    std::size_t nRiv = 0;
    std::vector<float> buf;
    std::vector<float> layerRanks(totalSegs, 0.0f);

    // Count rivers during the shore pass so the two graphs never coexist.
    {
        const auto initial = std::min<std::size_t>(totalSegs, 1u << 20);
        HydroComponents shores(initial);
        std::vector<std::uint32_t> sSeg;
        std::vector<std::int32_t> sVert;
        sSeg.reserve(initial);
        sVert.reserve(initial);

        for (const auto& t : tiles) {
            readHydroTile(in, t, buf);
            const std::size_t tileLocalBase = static_cast<std::size_t>(t.offset - baseOffset);
            for (std::uint32_t i = 0; i < t.count; ++i) {
                const float* r = buf.data() + static_cast<std::size_t>(i) * 6ULL;
                if (std::max(r[4], r[5]) > 0.0f) { ++nRiv; continue; }
                const double ax = t.ox + static_cast<double>(r[0]);
                const double ay = t.oy + static_cast<double>(r[1]);
                const double bx = t.ox + static_cast<double>(r[2]);
                const double by = t.oy + static_cast<double>(r[3]);
                const auto u = shores.vertex(ax, ay);
                const auto v = shores.vertex(bx, by);
                const auto ru = shores.join(u, v);
                sSeg.push_back(static_cast<std::uint32_t>(tileLocalBase + i));
                sVert.push_back(ru);
            }
        }
        shores.finishIndex();
        for (std::size_t k = 0; k < sSeg.size(); ++k)
            layerRanks[sSeg[k]] = static_cast<float>(std::max(300.0, shores.span(sVert[k])));
    }

    if (nRiv > 0) {
        std::vector<float> vWideBoost;
        vWideBoost.reserve(nRiv);
        std::int32_t nV;
        std::vector<std::int32_t> eU, eV;
        std::vector<std::uint32_t> eSeg;
        std::vector<float> eLen, eWide;
        eU.reserve(nRiv); eV.reserve(nRiv); eSeg.reserve(nRiv);
        eLen.reserve(nRiv); eWide.reserve(nRiv);

        {
            HydroComponents rivers(nRiv);
            for (const auto& t : tiles) {
                readHydroTile(in, t, buf);
                const std::size_t tileLocalBase = static_cast<std::size_t>(t.offset - baseOffset);
                for (std::uint32_t i = 0; i < t.count; ++i) {
                    const float* r = buf.data() + static_cast<std::size_t>(i) * 6ULL;
                    const float rawMaxW = std::max(r[4], r[5]);
                    if (rawMaxW <= 0.0f) continue;
                    const double ax = t.ox + static_cast<double>(r[0]);
                    const double ay = t.oy + static_cast<double>(r[1]);
                    const double bx = t.ox + static_cast<double>(r[2]);
                    const double by = t.oy + static_cast<double>(r[3]);
                    const auto u = rivers.vertex(ax, ay);
                    const auto v = rivers.vertex(bx, by);
                    if (static_cast<std::size_t>(std::max(u, v)) >= vWideBoost.size())
                        vWideBoost.resize(static_cast<std::size_t>(std::max(u, v)) + 1);
                    const std::uint32_t gIdx = static_cast<std::uint32_t>(tileLocalBase + i);
                    if (u == v) {
                        layerRanks[gIdx] = 300.0f;
                        continue;
                    }
                    rivers.join(u, v);
                    const double cLat = hydroCosLat(0.5 * (ay + by));
                    const float segLen = static_cast<float>(std::hypot(bx - ax, by - ay) * cLat);
                    const double wGround = static_cast<double>(rawMaxW) * cLat;
                    const float wb = wGround > 45.0 ? static_cast<float>(std::min(500000.0, (wGround - 45.0) * 6000.0)) : 0.0f;
                    eU.push_back(u);
                    eV.push_back(v);
                    eSeg.push_back(gIdx);
                    eLen.push_back(segLen);
                    eWide.push_back(wb);
                    if (wb > vWideBoost[u]) vWideBoost[u] = wb;
                    if (wb > vWideBoost[v]) vWideBoost[v] = wb;
                }
            }
            nV = rivers.finishIndex();
            for (std::int32_t v = 0; v < nV; ++v) {
                if (vWideBoost[v] > 0.0f && rivers.span(v) < 30000.0) vWideBoost[v] = 0.0f;
            }
        }

        const std::size_t nE = eU.size();
        if (nE > 0) {
            std::vector<std::int32_t> inDeg(nV, 0), outDeg(nV, 0);
            for (std::size_t e = 0; e < nE; ++e) {
                ++outDeg[eU[e]];
                ++inDeg[eV[e]];
            }
            std::vector<std::int32_t> outHead(nV + 1, 0), inHead(nV + 1, 0);
            for (std::int32_t v = 0; v < nV; ++v) {
                outHead[v + 1] = outHead[v] + outDeg[v];
                inHead[v + 1] = inHead[v] + inDeg[v];
            }
            auto outCur = outHead, inCur = inHead;
            std::vector<std::int32_t> outEdge(nE), inEdge(nE);
            for (std::size_t e = 0; e < nE; ++e) {
                outEdge[outCur[eU[e]]++] = static_cast<std::int32_t>(e);
                inEdge[inCur[eV[e]]++] = static_cast<std::int32_t>(e);
            }
            std::vector<std::int32_t>().swap(outCur);
            std::vector<std::int32_t>().swap(inCur);
            std::vector<std::int32_t>().swap(outDeg);

            auto remIn = std::move(inDeg);
            std::vector<double> upDist(nV, 0.0);
            std::vector<std::int32_t> mainIn(nV, -1);
            std::vector<std::int32_t> q(nV);
            std::size_t qTail = 0, qHead = 0;
            for (std::int32_t v = 0; v < nV; ++v) {
                if (remIn[v] == 0) q[qTail++] = v;
            }
            std::vector<std::int32_t> topo(nV);
            std::size_t tLen = 0;
            auto drain = [&]() {
                while (qHead < qTail) {
                    const std::int32_t u = q[qHead++];
                    topo[tLen++] = u;
                    for (std::int32_t k = outHead[u]; k < outHead[u + 1]; ++k) {
                        const std::int32_t e = outEdge[k];
                        const std::int32_t v = eV[e];
                        const double cand = upDist[u] + static_cast<double>(eLen[e]);
                        if (cand > upDist[v]) { upDist[v] = cand; mainIn[v] = e; }
                        if (--remIn[v] == 0) q[qTail++] = v;
                    }
                }
            };
            drain();
            if (tLen < static_cast<std::size_t>(nV)) {
                for (std::int32_t v = 0; v < nV; ++v) {
                    if (remIn[v] > 0) {
                        remIn[v] = 0;
                        q[qTail++] = v;
                        drain();
                    }
                }
            }
            std::vector<std::int32_t>().swap(q);
            std::vector<std::int32_t>().swap(remIn);
            std::vector<std::int32_t>().swap(outHead);
            std::vector<std::int32_t>().swap(outEdge);

            std::vector<double> branch(nV);
            for (std::int32_t v = 0; v < nV; ++v) {
                branch[v] = upDist[v] + static_cast<double>(vWideBoost[v]);
            }
            std::vector<float>().swap(vWideBoost);

            for (std::size_t idx = tLen; idx > 0; --idx) {
                const std::int32_t v = topo[idx - 1];
                const std::int32_t h0 = inHead[v], h1 = inHead[v + 1];
                if (h0 == h1) continue;
                const double bv = std::max(branch[v], upDist[v]);
                const std::int32_t win = mainIn[v];
                for (std::int32_t k = h0; k < h1; ++k) {
                    const std::int32_t e = inEdge[k];
                    const std::int32_t u = eU[e];
                    const double baseScore = (e == win) ? bv : (upDist[u] + static_cast<double>(eLen[e]));
                    const double sc = std::max(baseScore, static_cast<double>(eWide[e]));
                    layerRanks[eSeg[e]] = static_cast<float>(sc);
                    if (sc > branch[u]) branch[u] = sc;
                }
            }
        }
    }

    writeRankLayer(out, writtenSegs, tiles, baseOffset, layerRanks);
}

void rankGlobalLakeLayer(
    const std::filesystem::path& srcBin,
    std::vector<TiledLineBucket> tiles,
    std::ofstream& out,
    std::uint64_t& writtenSegs
) {
    if (tiles.empty()) return;
    std::sort(tiles.begin(), tiles.end(), [](const TiledLineBucket& a, const TiledLineBucket& b) {
        return a.offset < b.offset;
    });
    const std::uint64_t baseOffset = tiles.front().offset;
    const std::uint64_t totalTrisU64 = tiles.back().offset + tiles.back().count - baseOffset;
    if (totalTrisU64 == 0ULL) return;
    const std::size_t totalTris = static_cast<std::size_t>(totalTrisU64);

    std::ifstream in(srcBin, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open water lakes binary");

    HydroComponents lakes(totalTris);
    std::vector<std::int32_t> tVert(totalTris, 0);
    std::vector<float> buf;
    for (const auto& t : tiles) {
        readHydroTile(in, t, buf);
        const std::size_t tileLocalBase = static_cast<std::size_t>(t.offset - baseOffset);
        for (std::uint32_t i = 0; i < t.count; ++i) {
            const float* r = buf.data() + static_cast<std::size_t>(i) * 6ULL;
            const double x0 = t.ox + static_cast<double>(r[0]), y0 = t.oy + static_cast<double>(r[1]);
            const double x1 = t.ox + static_cast<double>(r[2]), y1 = t.oy + static_cast<double>(r[3]);
            const double x2 = t.ox + static_cast<double>(r[4]), y2 = t.oy + static_cast<double>(r[5]);
            const auto v0 = lakes.vertex(x0, y0);
            const auto v1 = lakes.vertex(x1, y1);
            const auto v2 = lakes.vertex(x2, y2);
            lakes.join(v0, v1);
            tVert[tileLocalBase + i] = lakes.join(v0, v2);
        }
    }
    lakes.finishIndex();

    std::vector<float> layerRanks(totalTris, 0.0f);
    for (std::size_t i = 0; i < totalTris; ++i)
        layerRanks[i] = static_cast<float>(std::max(300.0, lakes.span(tVert[i])));

    writeRankLayer(out, writtenSegs, tiles, baseOffset, layerRanks);
}

} // namespace

std::size_t generateWaterRanks(const std::filesystem::path& dataRoot) {
    const auto waterDir = dataRoot / L"内水场";
    const auto jsonPath = waterDir / "water-lines.json";
    const auto binPath = waterDir / "water-lines.bin";
    const auto outPath = waterDir / "water-ranks.bin";
    const auto tmpPath = waterDir / "water-ranks.bin.tmp";
    const auto lakeBinPath = waterDir / "water-lakes.bin";
    const auto lakeOutPath = waterDir / "water-lake-ranks.bin";
    const auto lakeTmpPath = waterDir / "water-lake-ranks.bin.tmp";

    std::ifstream index(jsonPath);
    if (!index) throw std::runtime_error("Missing water-lines.json");
    const std::string src((std::istreambuf_iterator<char>(index)), {});
    JsonReader sc(src);
    std::vector<TiledLineBucket> detailTiles;
    std::vector<TiledLineBucket> overviewTiles;
    std::vector<TiledLineBucket> detailLakeTiles;
    std::vector<TiledLineBucket> overviewLakeTiles;

    sc.object([&](const std::string& key) {
        if (key == "tiles") readLineTiles(sc, detailTiles);
        else if (key == "overviewTiles") readLineTiles(sc, overviewTiles);
        else if (key == "lakeTiles") readLineTiles(sc, detailLakeTiles);
        else if (key == "overviewLakeTiles") readLineTiles(sc, overviewLakeTiles);
        else sc.skipValue();
    });
    if (!sc.atEnd()) throw std::runtime_error("Trailing index data");

    auto finalizeTemp = [](const std::filesystem::path& tmp, const std::filesystem::path& dst) {
        std::error_code ec;
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(dst, ec);
            std::filesystem::rename(tmp, dst);
        }
    };

    std::size_t rankedTotal = 0;
    if ((!detailTiles.empty() || !overviewTiles.empty()) && std::filesystem::exists(binPath)) {
        std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot open rank temp file for writing");
        std::uint64_t writtenSegs = 0;
        // Detail and overview layers live at disjoint byte ranges; rank both globally across all tiles.
        rankGlobalHydroLayer(binPath, detailTiles, out, writtenSegs);
        rankGlobalHydroLayer(binPath, overviewTiles, out, writtenSegs);
        out.flush();
        if (!out) throw std::runtime_error("Failed writing rank temp file");
        out.close();
        finalizeTemp(tmpPath, outPath);
        rankedTotal += static_cast<std::size_t>(writtenSegs);
    }

    if ((!detailLakeTiles.empty() || !overviewLakeTiles.empty()) && std::filesystem::exists(lakeBinPath)) {
        std::ofstream out(lakeTmpPath, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot open lake rank temp file for writing");
        std::uint64_t writtenTris = 0;
        rankGlobalLakeLayer(lakeBinPath, detailLakeTiles, out, writtenTris);
        rankGlobalLakeLayer(lakeBinPath, overviewLakeTiles, out, writtenTris);
        out.flush();
        if (!out) throw std::runtime_error("Failed writing lake rank temp file");
        out.close();
        finalizeTemp(lakeTmpPath, lakeOutPath);
        rankedTotal += static_cast<std::size_t>(writtenTris);
    }

    return rankedTotal;
}

} // namespace nomos

int wmain(int argc, wchar_t** argv) {
    if (argc != 2) return 2;
    try {
        const auto root = std::filesystem::canonical(argv[1]);
        if (_wcsicmp(root.root_name().c_str(), L"F:") ||
            std::filesystem::canonical(root / L"内水场") != root / L"内水场")
            throw std::runtime_error("Expected F-drive staging directory");
        const auto count = nomos::generateWaterRanks(root);
        std::cerr << "Ranked hydrology segments: " << count << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
