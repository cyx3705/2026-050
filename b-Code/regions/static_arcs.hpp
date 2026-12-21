#include "static_partitions.hpp"
#pragma once
#include "vector_internal.hpp"

namespace nomos::vectors {
inline std::uint64_t packSpanCell(double x, double y) noexcept {
    const auto gx = static_cast<std::int32_t>(std::floor(x / 500.0));
    const auto gy = static_cast<std::int32_t>(std::floor(y / 500.0));
    return cellKey(gx, gy);
}

struct ArcInfo {
    std::uint32_t u = 0, v = 0;
    std::uint32_t visSpan = 0;   // hierarchical visibility threshold (metres)
    std::uint32_t blockSpan = 0; // local adjacent block span (metres, for line width)
    std::uint32_t arcSpan = 0;
    int level = 2;
    std::uint8_t early = 0;
    double len = 0.0;
    Vec3 center;
    double radius = 0.0;
    std::array<ArcRange, kArcLevels> geometry{};
};

struct CellSample {
    float mx = 0.0f, my = 0.0f;
    std::uint32_t arcId = 0;
};

struct CellRange {
    std::uint64_t key = 0;
    std::uint32_t start = 0;
    std::uint32_t count = 0;
    bool operator<(const CellRange& o) const noexcept { return key < o.key; }
};

struct CountrySpanCache {
    std::vector<ArcInfo> arcs;
    std::array<std::vector<CoarseSeg>, kArcLevels> geometry;
    std::vector<CellSample> samples;
    std::vector<CellRange> cellRanges;
};

struct SnapPt {
    std::int64_t x = 0, y = 0;
    bool operator<(const SnapPt& o) const noexcept { return x < o.x || (x == o.x && y < o.y); }
    bool operator==(const SnapPt& o) const noexcept { return x == o.x && y == o.y; }
};

struct RawEdge {
    std::int64_t ax = 0, ay = 0, bx = 0, by = 0;
    int level = 2;
    std::uint8_t early = 0;
    bool operator<(const RawEdge& o) const noexcept {
        if (ax != o.ax) return ax < o.ax;
        if (ay != o.ay) return ay < o.ay;
        if (bx != o.bx) return bx < o.bx;
        if (by != o.by) return by < o.by;
        return level < o.level;
    }
};

struct IndexedEdge {
    std::uint32_t u = 0, v = 0;
    int level = 2;
    std::uint8_t early = 0;
};

struct AdjEntry {
    std::uint32_t to = 0, edge = 0;
};

inline const CellRange* findCellRange(const CountrySpanCache& cc, std::uint64_t key) noexcept {
    const auto it = std::lower_bound(cc.cellRanges.begin(), cc.cellRanges.end(), CellRange{key, 0, 0});
    if (it == cc.cellRanges.end() || it->key != key) return nullptr;
    return &(*it);
}

inline std::uint32_t lookupSegmentArc(
    const CountrySpanCache& cc, int level, double ax, double ay, double bx, double by) noexcept {
    if (cc.cellRanges.empty()) return UINT32_MAX;
    const double mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
    std::uint32_t bestArc = UINT32_MAX;
    double bestDist2 = 1e30;
    auto probeCell = [&](std::uint64_t key, double px, double py) {
        const CellRange* cr = findCellRange(cc, key);
        if (!cr) return;
        for (std::uint32_t k = 0; k < cr->count; ++k) {
            const auto& s = cc.samples[cr->start + k];
            if (cc.arcs[s.arcId].level != level) continue;
            const double dx = static_cast<double>(s.mx) - px;
            const double dy = static_cast<double>(s.my) - py;
            const double d2 = dx * dx + dy * dy;
            if (d2 < bestDist2) {
                bestDist2 = d2;
                bestArc = s.arcId;
            }
        }
    };

    probeCell(packSpanCell(mx, my), mx, my);
    if (bestArc != UINT32_MAX) return bestArc;

    const auto gx = static_cast<std::int32_t>(std::floor(mx / 500.0));
    const auto gy = static_cast<std::int32_t>(std::floor(my / 500.0));
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            probeCell(cellKey(gx + dx, gy + dy), mx, my);
        }
    }
    if (bestArc != UINT32_MAX) return bestArc;

    const double probes[4][2] = {
        {0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by},
        {0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by},
        {ax, ay}, {bx, by}
    };
    for (const auto& p : probes) {
        probeCell(packSpanCell(p[0], p[1]), p[0], p[1]);
        if (bestArc != UINT32_MAX) return bestArc;
    }
    return UINT32_MAX;
}

struct PerimChainChunk {
    std::vector<PerimChainVertex> vertices;
    std::vector<ArcRange> chains;
};


void appendSimplifiedArc(
    const std::vector<SnapPt>& pts,
    const std::vector<std::uint32_t>& chainVerts,
    double tolMerc,
    std::vector<CoarseSeg>& outSegs,
    std::uint32_t& outStart,
    std::uint32_t& outCount) {
    outStart = static_cast<std::uint32_t>(outSegs.size());
    const std::size_t m = chainVerts.size();
    if (m < 2) { outCount = 0; return; }
    if (m == 2 || tolMerc <= 0.0) {
        for (std::size_t k = 0; k + 1 < m; ++k) {
            const auto& p = pts[chainVerts[k]];
            const auto& q = pts[chainVerts[k + 1]];
            outSegs.push_back({static_cast<std::int32_t>(p.x), static_cast<std::int32_t>(p.y), static_cast<std::int32_t>(q.x), static_cast<std::int32_t>(q.y)});
        }
        outCount = static_cast<std::uint32_t>(outSegs.size()) - outStart;
        return;
    }

    // Orient polyline deterministically so shared edges simplify identically regardless of trace direction.
    const bool reversed = (pts[chainVerts.back()] < pts[chainVerts.front()]);
    auto ptAt = [&](std::size_t idx) -> const SnapPt& {
        return pts[chainVerts[reversed ? (m - 1 - idx) : idx]];
    };

    const double tolSq = tolMerc * tolMerc;
    std::vector<std::uint8_t> keepPt(m, 0);
    keepPt[0] = 1;
    keepPt[m - 1] = 1;

    std::vector<std::pair<std::size_t, std::size_t>> stack;
    stack.reserve(std::min<std::size_t>(m, 64));
    if (chainVerts.front() == chainVerts.back() && m >= 4) {
        std::size_t farIdx = 1;
        double farDistSq = -1.0;
        const auto& p0 = ptAt(0);
        for (std::size_t k = 1; k + 1 < m; ++k) {
            const auto& pk = ptAt(k);
            const double dx = static_cast<double>(pk.x - p0.x);
            const double dy = static_cast<double>(pk.y - p0.y);
            const double d2 = dx * dx + dy * dy;
            if (d2 > farDistSq) { farDistSq = d2; farIdx = k; }
        }
        keepPt[farIdx] = 1;
        stack.emplace_back(0, farIdx);
        stack.emplace_back(farIdx, m - 1);
    } else {
        stack.emplace_back(0, m - 1);
    }

    while (!stack.empty()) {
        const auto [i0, i1] = stack.back();
        stack.pop_back();
        if (i1 <= i0 + 1) continue;
        const auto& a = ptAt(i0);
        const auto& b = ptAt(i1);
        const double abx = static_cast<double>(b.x - a.x);
        const double aby = static_cast<double>(b.y - a.y);
        const double len2 = abx * abx + aby * aby;
        double bestD2 = -1.0;
        std::size_t bestIdx = i0;
        for (std::size_t k = i0 + 1; k < i1; ++k) {
            const auto& c = ptAt(k);
            const double acx = static_cast<double>(c.x - a.x);
            const double acy = static_cast<double>(c.y - a.y);
            double d2 = 0.0;
            if (len2 > 1e-6) {
                const double cross = acx * aby - acy * abx;
                d2 = (cross * cross) / len2;
            } else {
                d2 = acx * acx + acy * acy;
            }
            if (d2 > bestD2) {
                bestD2 = d2;
                bestIdx = k;
            }
        }
        if (bestD2 > tolSq) {
            keepPt[bestIdx] = 1;
            stack.emplace_back(i0, bestIdx);
            stack.emplace_back(bestIdx, i1);
        }
    }

    std::size_t keptCount = 0;
    for (std::uint8_t k : keepPt) keptCount += k;
    if (chainVerts.front() == chainVerts.back() && m >= 4 && keptCount < 4) {
        // Preserve a third distinct vertex even when the farthest is index 1.
        std::size_t pivot = 1;
        while (!keepPt[pivot]) ++pivot;
        const auto& a = ptAt(0);
        const auto& b = ptAt(pivot);
        double best = -1;
        std::size_t third = 1;
        for (std::size_t k = 1; k + 1 < m; ++k) {
            if (keepPt[k]) continue;
            const auto& p = ptAt(k);
            const double area = std::abs(double(b.x - a.x) * (p.y - a.y) - double(b.y - a.y) * (p.x - a.x));
            if (area > best) { best = area; third = k; }
        }
        keepPt[third] = 1;
    }

    std::size_t prev = 0;
    for (std::size_t k = 1; k < m; ++k) {
        if (!keepPt[k]) continue;
        const auto& p = ptAt(prev);
        const auto& q = ptAt(k);
        if (p.x != q.x || p.y != q.y) {
            outSegs.push_back({static_cast<std::int32_t>(p.x), static_cast<std::int32_t>(p.y), static_cast<std::int32_t>(q.x), static_cast<std::int32_t>(q.y)});
        }
        prev = k;
    }
    outCount = static_cast<std::uint32_t>(outSegs.size()) - outStart;
}

std::unique_ptr<CountrySpanCache> buildCountrySpan(
    const RegionDataset& ds, const std::vector<std::uint32_t>& slices) {

    auto out = std::make_unique<CountrySpanCache>();

    std::vector<RawEdge> edges;
    for (const auto sliceIdx : slices) for (const int lvl : {1, 2}) {
        const std::size_t gIdx = static_cast<std::size_t>(sliceIdx) * 3ULL + static_cast<std::size_t>(lvl);
        if (gIdx >= ds.groups.size()) continue;
        const auto& group = ds.groups[gIdx];
        const int srcLod = (group.lodMaskAll & 2U) != 0U ? 1 : ((group.lodMaskAll & 1U) != 0U ? 0 : -1);
        if (srcLod < 0) continue;
        for (const std::uint32_t ci : group.chunkIndices) {

            const auto& ch = ds.chunks[ci];
            if (ch.lod != srcLod) continue;
            const auto coords = ds.coords(ch);
            const std::size_t nSegs = (size_t(ch.count)*4) / 4;
            const double* d = coords;
            const std::uint8_t eb = ch.early ? 1 : 0;
            if (edges.size() + nSegs > edges.capacity())
                edges.reserve(std::max(edges.size() + nSegs, edges.capacity() * 2));
            for (std::size_t s = 0; s < nSegs; ++s) {
                std::int64_t ax = std::llround(d[s * 4 + 0]);
                std::int64_t ay = std::llround(d[s * 4 + 1]);
                std::int64_t bx = std::llround(d[s * 4 + 2]);
                std::int64_t by = std::llround(d[s * 4 + 3]);
                if (ax == bx && ay == by) continue;
                if (bx < ax || (bx == ax && by < ay)) {
                    std::swap(ax, bx);
                    std::swap(ay, by);
                }
                edges.push_back({ax, ay, bx, by, ch.level, eb});
            }
        }
    }
    if (edges.empty()) return out;

    std::sort(edges.begin(), edges.end());
    std::size_t writeIdx = 0;
    for (std::size_t i = 0; i < edges.size(); ++i) {

        if (writeIdx > 0 && edges[i].ax == edges[writeIdx - 1].ax && edges[i].ay == edges[writeIdx - 1].ay &&
            edges[i].bx == edges[writeIdx - 1].bx && edges[i].by == edges[writeIdx - 1].by) {
            if (edges[i].level < edges[writeIdx - 1].level) {
                edges[writeIdx - 1].level = edges[i].level;
                edges[writeIdx - 1].early = edges[i].early;
            }
        } else {
            edges[writeIdx++] = edges[i];
        }
    }
    edges.resize(writeIdx);

    std::vector<SnapPt> pts;
    pts.reserve(edges.size() * 2);
    for (const auto& e : edges) {
        pts.push_back({e.ax, e.ay});
        pts.push_back({e.bx, e.by});
    }

    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    const std::size_t nVerts = pts.size();
    const std::size_t nEdges = edges.size();
    std::vector<IndexedEdge> iedges(nEdges);
    std::vector<std::uint32_t> deg(nVerts, 0);
    for (std::size_t i = 0; i < nEdges; ++i) {

        const auto u = static_cast<std::uint32_t>(std::lower_bound(pts.begin(), pts.end(), SnapPt{edges[i].ax, edges[i].ay}) - pts.begin());
        const auto v = static_cast<std::uint32_t>(std::lower_bound(pts.begin(), pts.end(), SnapPt{edges[i].bx, edges[i].by}) - pts.begin());
        iedges[i] = {u, v, edges[i].level, edges[i].early};
        ++deg[u];
        ++deg[v];
    }

    std::vector<std::uint32_t> head(nVerts + 1, 0);
    for (std::size_t i = 0; i < nVerts; ++i) head[i + 1] = head[i] + deg[i];
    std::vector<std::uint32_t> cursor = head;
    std::vector<AdjEntry> adj(nEdges * 2);
    for (std::size_t i = 0; i < nEdges; ++i) {

        const std::uint32_t u = iedges[i].u, v = iedges[i].v;
        adj[cursor[u]++] = {v, static_cast<std::uint32_t>(i)};
        adj[cursor[v]++] = {u, static_cast<std::uint32_t>(i)};
    }

    std::vector<std::uint32_t> juncId(nVerts, UINT32_MAX);
    std::uint32_t nJuncs = 0;
    for (std::size_t v = 0; v < nVerts; ++v) {

        if (deg[v] != 2) juncId[v] = nJuncs++;
    }

    struct ArcGeom {
        double fwdAngle = 0.0, revAngle = 0.0;
        double shoelace = 0.0;
        std::int64_t minX = 0, maxX = 0, minY = 0, maxY = 0;
    };
    std::vector<ArcGeom> arcGeoms;
    std::vector<std::uint8_t> visited(nEdges, 0);
    std::vector<std::uint32_t> chainVerts;
    std::vector<std::uint32_t> chainEdges;
    const double ox = static_cast<double>(pts[0].x), oy = static_cast<double>(pts[0].y);
    // The cell key is only needed while sorting. Keep it once per cell
    // in the published graph, preserving sample order and tie breaking.
    struct KeyedSample { std::uint64_t cellKey; float mx, my; std::uint32_t arcId; };
    std::vector<KeyedSample> samples;
    samples.reserve(nEdges * 2);

    auto traceFrom = [&](std::uint32_t startV, std::uint32_t firstAdjIdx) {
        const auto firstEdge = adj[firstAdjIdx].edge;
        if (visited[firstEdge]) return;
        if (juncId[startV] == UINT32_MAX) juncId[startV] = nJuncs++;
        visited[firstEdge] = 1;

        chainEdges.clear();
        chainVerts.clear();
        chainEdges.push_back(firstEdge);
        chainVerts.push_back(startV);

        std::int64_t minX = pts[startV].x, maxX = minX;
        std::int64_t minY = pts[startV].y, maxY = minY;
        auto expand = [&](std::uint32_t vid) {
            minX = std::min(minX, pts[vid].x);
            maxX = std::max(maxX, pts[vid].x);
            minY = std::min(minY, pts[vid].y);
            maxY = std::max(maxY, pts[vid].y);
        };

        std::uint32_t cur = adj[firstAdjIdx].to;
        std::uint32_t lastEdge = firstEdge;
        chainVerts.push_back(cur);
        expand(cur);

        while (juncId[cur] == UINT32_MAX && deg[cur] == 2) {
            const std::uint32_t a0 = head[cur], a1 = head[cur + 1];
            bool found = false;
            std::uint32_t pickedAdj = a0;
            for (std::uint32_t ai = a0; ai < a1; ++ai) {
                if (adj[ai].edge != lastEdge && !visited[adj[ai].edge]) {
                    pickedAdj = ai;
                    found = true;
                    break;
                }
            }
            if (!found || iedges[adj[pickedAdj].edge].level != iedges[firstEdge].level) break;
            lastEdge = adj[pickedAdj].edge;
            visited[lastEdge] = 1;
            chainEdges.push_back(lastEdge);
            cur = adj[pickedAdj].to;
            chainVerts.push_back(cur);
            expand(cur);
        }
        if (juncId[cur] == UINT32_MAX) juncId[cur] = nJuncs++;

        double arcLen = 0.0;
        double shoelace = 0.0;
        const int arcLevel = iedges[firstEdge].level;
        const auto arcId = static_cast<std::uint32_t>(out->arcs.size());

        for (std::size_t k = 0; k < chainEdges.size(); ++k) {
            const std::uint32_t va = chainVerts[k], vb = chainVerts[k + 1];
            const double x0 = static_cast<double>(pts[va].x), y0 = static_cast<double>(pts[va].y);
            const double x1 = static_cast<double>(pts[vb].x), y1 = static_cast<double>(pts[vb].y);
            const double segLen = std::hypot(x1 - x0, y1 - y0);
            arcLen += segLen;
            shoelace += ((x0 - ox) * (y1 - oy) - (x1 - ox) * (y0 - oy)) * 0.5;

            const int steps = std::max(1, static_cast<int>(std::ceil(segLen / 400.0)));
            for (int s = 0; s < steps; ++s) {
                const double t = (static_cast<double>(s) + 0.5) / static_cast<double>(steps);
                const double sx = x0 + (x1 - x0) * t;
                const double sy = y0 + (y1 - y0) * t;
                samples.push_back({packSpanCell(sx, sy), static_cast<float>(sx), static_cast<float>(sy), arcId});
            }
        }

        const double midLat = mercatorLatitude(0.5 * static_cast<double>(minY + maxY));
        const double cosMid = std::max(0.05, std::cos(midLat));
        const double spanD = std::hypot(static_cast<double>(maxX - minX), static_cast<double>(maxY - minY))
                           * cosMid;
        const auto span = static_cast<std::uint32_t>(std::clamp(std::llround(spanD), 1LL, 40000000LL));

        const double arcMidLon = 0.5 * static_cast<double>(minX + maxX) / kEarthRadius;
        const double arcRad = std::min(kPi, std::hypot(
            static_cast<double>(maxX - minX) / kEarthRadius,
            mercatorLatitude(static_cast<double>(maxY)) - mercatorLatitude(static_cast<double>(minY))) * 0.55 + 0.002);
        const Vec3 arcCenter = unitVec(arcMidLon, midLat);

        // Every display LOD uses the same junctions and county groups.
        constexpr std::array<double, kArcLevels> tolerance{0., 150., 450., 1500.};
        std::array<ArcRange, kArcLevels> geometry{};
        for (std::size_t i = 0; i < geometry.size(); ++i)
            appendSimplifiedArc(pts, chainVerts, tolerance[i] / cosMid, out->geometry[i],
                                geometry[i].start, geometry[i].count);

        const auto p0 = pts[chainVerts[0]], p1 = pts[chainVerts[1]];
        const auto pn1 = pts[chainVerts[chainVerts.size() - 2]], pn = pts[chainVerts.back()];
        const double fwdAngle = std::atan2(static_cast<double>(p1.y - p0.y), static_cast<double>(p1.x - p0.x));
        const double revAngle = std::atan2(static_cast<double>(pn1.y - pn.y), static_cast<double>(pn1.x - pn.x));

        out->arcs.push_back({juncId[startV], juncId[cur], 0U, 0U, span, arcLevel, iedges[firstEdge].early, arcLen, arcCenter, arcRad, geometry});
        arcGeoms.push_back({fwdAngle, revAngle, shoelace, minX, maxX, minY, maxY});
    };

    for (std::size_t v = 0; v < nVerts; ++v) {

        if (deg[v] == 2) continue;
        for (std::uint32_t ai = head[v]; ai < head[v + 1]; ++ai) {
            if (!visited[adj[ai].edge]) traceFrom(static_cast<std::uint32_t>(v), ai);
        }
    }
    for (std::size_t v = 0; v < nVerts; ++v) {

        for (std::uint32_t ai = head[v]; ai < head[v + 1]; ++ai) {
            if (!visited[adj[ai].edge]) traceFrom(static_cast<std::uint32_t>(v), ai);
        }
    }

    const std::size_t nArcs = out->arcs.size();
    std::vector<std::vector<std::uint32_t>> juncArcs(nJuncs);

    struct OutHE {
        std::uint32_t he = 0;
        double angle = 0.0;
    };
    std::vector<std::vector<OutHE>> juncOut(nJuncs);
    for (std::size_t a = 0; a < nArcs; ++a) {
        const auto& arc = out->arcs[a];
        juncArcs[arc.u].push_back(static_cast<std::uint32_t>(a));
        if (arc.v != arc.u) juncArcs[arc.v].push_back(static_cast<std::uint32_t>(a));
        juncOut[arc.u].push_back({static_cast<std::uint32_t>(a * 2), arcGeoms[a].fwdAngle});
        juncOut[arc.v].push_back({static_cast<std::uint32_t>(a * 2 + 1), arcGeoms[a].revAngle});
    }

    for (std::uint32_t j = 0; j < nJuncs; ++j) {
        auto& list = juncOut[j];
        std::sort(list.begin(), list.end(), [](const OutHE& x, const OutHE& y) {
            return x.angle < y.angle;
        });
    }

    auto computeBlockSpan = [](std::int64_t minX, std::int64_t maxX, std::int64_t minY, std::int64_t maxY, double shoelaceArea) -> std::uint32_t {
        const double midLat = mercatorLatitude(0.5 * static_cast<double>(minY + maxY));
        const double c = std::max(0.05, std::cos(midLat));
        const double bboxSpan = std::hypot(static_cast<double>(maxX - minX), static_cast<double>(maxY - minY)) * c;
        const double areaSpan = std::sqrt(std::max(0.0, shoelaceArea) * c * c) * 1.25;
        return static_cast<std::uint32_t>(std::clamp(std::llround(std::max(areaSpan, bboxSpan * 0.72)), 1LL, 40000000LL));
    };

    struct FaceMeta {
        std::int64_t minX = 0, maxX = 0, minY = 0, maxY = 0;
        double area = 0.0;
        std::uint32_t span = 0;
        std::uint32_t par = 0;
    };

    auto traceAndDissolve = [&](int onlyLevel, std::vector<std::int32_t>& outHeFace, std::vector<FaceMeta>& outFaces) {
        outHeFace.assign(nArcs * 2, -1);
        outFaces.clear();
        std::vector<std::vector<OutHE>> subOut(nJuncs);
        std::vector<std::uint32_t> subSlot(nArcs * 2, 0);
        for (std::uint32_t j = 0; j < nJuncs; ++j) {
            for (const auto& oh : juncOut[j]) {
                if (onlyLevel == 0 || out->arcs[oh.he >> 1].level == onlyLevel) {
                    subSlot[oh.he] = static_cast<std::uint32_t>(subOut[j].size());
                    subOut[j].push_back(oh);
                }
            }
        }
        std::vector<std::uint8_t> heVisited(nArcs * 2, 0);
        std::vector<std::uint32_t> cycle;
        for (std::size_t h0 = 0; h0 < nArcs * 2; ++h0) {
            if (heVisited[h0]) continue;
            if (onlyLevel != 0 && out->arcs[h0 >> 1].level != onlyLevel) continue;
            cycle.clear();
            std::uint32_t cur = static_cast<std::uint32_t>(h0);
            double totalArea = 0.0;
            std::int64_t fMinX = INT64_MAX, fMaxX = INT64_MIN, fMinY = INT64_MAX, fMaxY = INT64_MIN;
            bool closed = false;

            for (std::size_t step = 0; step <= nArcs * 2; ++step) {
                if (heVisited[cur]) {
                    closed = (cur == h0);
                    break;
                }
                heVisited[cur] = 1;
                cycle.push_back(cur);
                const std::uint32_t a = cur >> 1;
                const auto& g = arcGeoms[a];
                totalArea += ((cur & 1U) == 0U) ? g.shoelace : -g.shoelace;
                fMinX = std::min(fMinX, g.minX);
                fMaxX = std::max(fMaxX, g.maxX);
                fMinY = std::min(fMinY, g.minY);
                fMaxY = std::max(fMaxY, g.maxY);

                const std::uint32_t toJ = ((cur & 1U) == 0U) ? out->arcs[a].v : out->arcs[a].u;
                const auto& outList = subOut[toJ];
                const std::size_t degJ = outList.size();
                if (degJ == 0) break;
                const std::uint32_t twin = cur ^ 1U;
                const std::uint32_t slot = subSlot[twin];
                cur = outList[(slot + degJ - 1) % degJ].he;
                if (cur == h0) {
                    closed = true;
                    break;
                }
            }

            if (closed && totalArea > 1e-2) {
                const auto span = computeBlockSpan(fMinX, fMaxX, fMinY, fMaxY, totalArea);
                const auto fid = static_cast<std::int32_t>(outFaces.size());
                outFaces.push_back({fMinX, fMaxX, fMinY, fMaxY, totalArea, span, static_cast<std::uint32_t>(fid)});
                for (const std::uint32_t chHe : cycle) outHeFace[chHe] = fid;
            }
        }
    };

    // Step A: Solve level=1 province block spans independently and compute country max province span.
    std::uint32_t maxCountryLvl1Span = 0U;
    {
        std::vector<std::int32_t> lvl1HeFace;
        std::vector<FaceMeta> lvl1Faces;
        traceAndDissolve(1, lvl1HeFace, lvl1Faces);

        if (!lvl1Faces.empty()) {
            std::vector<std::uint32_t> origSpan(lvl1Faces.size());
            for (std::size_t f = 0; f < lvl1Faces.size(); ++f) {
                origSpan[f] = lvl1Faces[f].span;
                maxCountryLvl1Span = std::max(maxCountryLvl1Span, lvl1Faces[f].span);
            }
            for (std::size_t a = 0; a < nArcs; ++a) {
                if (out->arcs[a].level != 1) continue;
                const std::int32_t fL = lvl1HeFace[a * 2], fR = lvl1HeFace[a * 2 + 1];
                if (fL >= 0 && fR >= 0) {
                    out->arcs[a].blockSpan = (fL == fR) ? origSpan[fL] : std::max(origSpan[fL], origSpan[fR]);
                } else if (fL >= 0) {
                    out->arcs[a].blockSpan = origSpan[fL];
                } else if (fR >= 0) {
                    out->arcs[a].blockSpan = origSpan[fR];
                }
            }
        }

        // Frontier / coastal level=1 province dividers inherit max adjacent level=1 province span.
        for (int pass = 0; pass < 32; ++pass) {

            std::vector<std::uint32_t> prop(nArcs, 0U);
            bool anyChange = false;
            for (std::size_t a = 0; a < nArcs; ++a) {
                if (out->arcs[a].level != 1 || out->arcs[a].blockSpan > 0U) continue;
                std::uint32_t best = 0U;
                for (const std::uint32_t endJ : {out->arcs[a].u, out->arcs[a].v}) {
                    for (const std::uint32_t na : juncArcs[endJ]) {
                        if (out->arcs[na].level == 1 && out->arcs[na].blockSpan > 0U) {
                            best = std::max(best, out->arcs[na].blockSpan);
                        }
                    }
                }
                if (best > 0U) {
                    prop[a] = std::max(out->arcs[a].arcSpan, best);
                    anyChange = true;
                }
            }
            for (std::size_t a = 0; a < nArcs; ++a) {
                if (prop[a] > 0U) out->arcs[a].blockSpan = prop[a];
            }
            if (!anyChange) break;
        }
        for (std::size_t a = 0; a < nArcs; ++a) {
            if (out->arcs[a].level != 1) continue;
            if (out->arcs[a].blockSpan == 0U) {
                out->arcs[a].blockSpan = static_cast<std::uint32_t>(std::min<std::uint64_t>(40000000ULL, std::llround(out->arcs[a].arcSpan * 1.6)));
            }
            maxCountryLvl1Span = std::max(maxCountryLvl1Span, out->arcs[a].blockSpan);
        }
    }

    // Step B: Walk combined (level=1 + level=2) faces and group level=2 arcs by parent level=1 container.
    {
        std::vector<std::int32_t> heFace;
        std::vector<FaceMeta> faces;
        traceAndDissolve(0, heFace, faces);

        std::vector<std::uint32_t> dsu(nArcs);
        for (std::size_t a = 0; a < nArcs; ++a) dsu[a] = static_cast<std::uint32_t>(a);
        auto findArc = [&](std::uint32_t x) {
            while (dsu[x] != x) {
                dsu[x] = dsu[dsu[x]];
                x = dsu[x];
            }
            return x;
        };
        auto unionArcs = [&](std::uint32_t a, std::uint32_t b) {
            const std::uint32_t ra = findArc(a), rb = findArc(b);
            if (ra != rb) dsu[rb] = ra;
        };

        // Union all level=2 arcs bounding the same combined face.
        std::vector<std::uint32_t> faceFirstArc(faces.size(), UINT32_MAX);
        for (std::size_t a = 0; a < nArcs; ++a) {
            if (out->arcs[a].level != 2) continue;
            for (const std::int32_t fid : {heFace[a * 2], heFace[a * 2 + 1]}) {
                if (fid < 0) continue;
                const auto uf = static_cast<std::size_t>(fid);
                if (faceFirstArc[uf] == UINT32_MAX) faceFirstArc[uf] = static_cast<std::uint32_t>(a);
                else unionArcs(faceFirstArc[uf], static_cast<std::uint32_t>(a));
            }
        }

        // Union level=2 arcs meeting in the same angular sector between level=1 barriers at every junction.
        for (std::uint32_t j = 0; j < nJuncs; ++j) {
            const auto& outList = juncOut[j];
            if (outList.empty()) continue;
            std::size_t firstLvl1 = outList.size();
            for (std::size_t k = 0; k < outList.size(); ++k) {
                if (out->arcs[outList[k].he >> 1].level == 1) {
                    firstLvl1 = k;
                    break;
                }
            }
            if (firstLvl1 == outList.size()) {
                std::uint32_t anchorA = UINT32_MAX;
                for (const auto& oh : outList) {
                    const std::uint32_t a = oh.he >> 1;
                    if (out->arcs[a].level != 2) continue;
                    if (anchorA == UINT32_MAX) anchorA = a;
                    else unionArcs(anchorA, a);
                }
            } else {
                std::uint32_t anchorA = UINT32_MAX;
                for (std::size_t step = 1; step <= outList.size(); ++step) {
                    const auto& oh = outList[(firstLvl1 + step) % outList.size()];
                    const std::uint32_t a = oh.he >> 1;
                    if (out->arcs[a].level == 1) {
                        anchorA = UINT32_MAX;
                    } else if (out->arcs[a].level == 2) {
                        if (anchorA == UINT32_MAX) anchorA = a;
                        else unionArcs(anchorA, a);
                    }
                }
            }
        }

        // Threshold for every level=2 county in a parent province = largest child district span in that province.
        // Also accumulate full province bbox/area per group so outer border provinces contribute to maxCountryLvl1Span.
        std::vector<std::uint32_t> groupMaxSpan(nArcs, 0U);
        std::vector<std::uint32_t> groupMaxArcSpan(nArcs, 0U);
        std::vector<std::int64_t> gMinX(nArcs, INT64_MAX), gMaxX(nArcs, INT64_MIN), gMinY(nArcs, INT64_MAX), gMaxY(nArcs, INT64_MIN);
        std::vector<double> gArea(nArcs, 0.0);
        for (std::size_t f = 0; f < faces.size(); ++f) {
            if (faceFirstArc[f] == UINT32_MAX) continue;
            const std::uint32_t g = findArc(faceFirstArc[f]);
            groupMaxSpan[g] = std::max(groupMaxSpan[g], faces[f].span);
            gMinX[g] = std::min(gMinX[g], faces[f].minX);
            gMaxX[g] = std::max(gMaxX[g], faces[f].maxX);
            gMinY[g] = std::min(gMinY[g], faces[f].minY);
            gMaxY[g] = std::max(gMaxY[g], faces[f].maxY);
            gArea[g] += faces[f].area;
        }
        for (std::size_t a = 0; a < nArcs; ++a) {
            if (out->arcs[a].level != 2) continue;
            const std::uint32_t g = findArc(static_cast<std::uint32_t>(a));
            groupMaxArcSpan[g] = std::max(groupMaxArcSpan[g], out->arcs[a].arcSpan);
            gMinX[g] = std::min(gMinX[g], arcGeoms[a].minX);
            gMaxX[g] = std::max(gMaxX[g], arcGeoms[a].maxX);
            gMinY[g] = std::min(gMinY[g], arcGeoms[a].minY);
            gMaxY[g] = std::max(gMaxY[g], arcGeoms[a].maxY);
        }
        bool hasLvl1 = false;
        for (std::size_t a = 0; a < nArcs; ++a) {
            if (out->arcs[a].level == 1) { hasLvl1 = true; break; }
        }
        if (hasLvl1) {
            for (std::size_t g = 0; g < nArcs; ++g) {
                if (dsu[g] != g || out->arcs[g].level != 2 || gMaxX[g] < gMinX[g]) continue;
                const std::uint32_t provSpan = computeBlockSpan(gMinX[g], gMaxX[g], gMinY[g], gMaxY[g], gArea[g]);
                maxCountryLvl1Span = std::max(maxCountryLvl1Span, provSpan);
            }
        }

        for (std::size_t a = 0; a < nArcs; ++a) {
            if (out->arcs[a].level == 1) {
                out->arcs[a].visSpan = std::max(maxCountryLvl1Span, 1U);
                continue;
            }
            const std::uint32_t g = findArc(static_cast<std::uint32_t>(a));
            const std::uint32_t maxChild = groupMaxSpan[g] > 0U
                ? groupMaxSpan[g]
                : static_cast<std::uint32_t>(std::min<std::uint64_t>(40000000ULL, std::llround(groupMaxArcSpan[g] * 1.6)));
            out->arcs[a].visSpan = std::max(maxChild, 1U);

            const std::int32_t fL = heFace[a * 2], fR = heFace[a * 2 + 1];
            if (fL >= 0 && fR >= 0) out->arcs[a].blockSpan = std::max(faces[fL].span, faces[fR].span);
            else if (fL >= 0) out->arcs[a].blockSpan = faces[fL].span;
            else if (fR >= 0) out->arcs[a].blockSpan = faces[fR].span;
            else out->arcs[a].blockSpan = std::max<std::uint32_t>(out->arcs[a].arcSpan, static_cast<std::uint32_t>(std::llround(maxChild * 0.75)));
        }
    }

    std::sort(samples.begin(), samples.end(), [](const KeyedSample& x, const KeyedSample& y) {
        return x.cellKey < y.cellKey;
    });

    out->samples.reserve(samples.size());
    for (std::size_t i = 0; i < samples.size();) {

        std::size_t j = i;
        do {
            const auto& s = samples[j++];
            out->samples.push_back({s.mx, s.my, s.arcId});
        } while (j < samples.size() && samples[j].cellKey == samples[i].cellKey);
        out->cellRanges.push_back({samples[i].cellKey, static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j - i)});
        i = j;
    }
    out->cellRanges.shrink_to_fit();
    for (auto& pool : out->geometry) pool.shrink_to_fit();
    return out;
}

std::shared_ptr<const PerimChainChunk> buildPerimChainChunk(const double* coords, std::uint32_t count) {
    auto out = std::make_shared<PerimChainChunk>();
    if (count == 0) return out;

    struct PointXY { double x, y; PtKey key; };
    std::vector<PointXY> pts;
    pts.reserve(count);
    std::unordered_map<PtKey, std::uint32_t, KeyHash> ptIndex;
    ptIndex.reserve(count);
    auto internPt = [&](double x, double y) -> std::uint32_t {
        const PtKey k{dblBits(x), dblBits(y)};
        auto [it, ins] = ptIndex.emplace(k, static_cast<std::uint32_t>(pts.size()));
        if (ins) pts.push_back({x, y, k});
        return it->second;
    };

    struct Edge { std::uint32_t u, v; };
    std::vector<Edge> edges;
    edges.reserve(count);
    std::unordered_set<std::uint64_t> edgeSeen;
    edgeSeen.reserve(count);
    for (std::uint32_t s = 0; s < count; ++s) {
        const double ax = coords[s * 4 + 0], ay = coords[s * 4 + 1];
        const double bx = coords[s * 4 + 2], by = coords[s * 4 + 3];
        const std::uint32_t u = internPt(ax, ay);
        const std::uint32_t v = internPt(bx, by);
        if (u == v) continue;
        const std::uint32_t lo = std::min(u, v), hi = std::max(u, v);
        const std::uint64_t ek = packEdgeKey(lo, hi);
        if (!edgeSeen.insert(ek).second) continue;
        edges.push_back({lo, hi});
    }

    const std::size_t nV = pts.size();
    std::vector<std::uint32_t> deg(nV, 0);
    for (const auto& e : edges) { deg[e.u]++; deg[e.v]++; }
    std::vector<std::uint32_t> head(nV + 1, 0);
    for (std::size_t i = 0; i < nV; ++i) head[i + 1] = head[i] + deg[i];
    std::vector<std::uint32_t> cur = head;
    struct Adj { std::uint32_t to, edge; };
    std::vector<Adj> adj(edges.size() * 2);
    for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
        const auto& e = edges[ei];
        adj[cur[e.u]++] = {e.v, ei};
        adj[cur[e.v]++] = {e.u, ei};
    }

    std::vector<std::uint8_t> used(edges.size(), 0);
    std::vector<std::uint32_t> path;
    constexpr double kInf = std::numeric_limits<double>::infinity();

    auto emitChain = [&](std::vector<std::uint32_t>& seq, bool closed) {
        const std::uint32_t m = static_cast<std::uint32_t>(seq.size());
        if (m < 2) return;
        if (!closed && pts[seq.back()].key < pts[seq.front()].key) {
            std::reverse(seq.begin(), seq.end());
        }
        const std::uint32_t start = static_cast<std::uint32_t>(out->vertices.size());
        out->vertices.resize(start + m);
        for (std::uint32_t i = 0; i < m; ++i) {
            out->vertices[start + i] = {pts[seq[i]].x, pts[seq[i]].y, 0.0};
        }
        auto* v = out->vertices.data() + start;
        v[0].err = kInf;
        v[m - 1].err = kInf;

        struct Range { std::uint32_t lo, hi; double parentTol; };
        std::vector<Range> stack;
        if (closed && m >= 5) {
            const std::uint32_t a = m / 3;
            const std::uint32_t b = (2 * m) / 3;
            v[a].err = kInf;
            v[b].err = kInf;
            if (a > 1) stack.push_back({0, a, kInf});
            if (b > a + 1) stack.push_back({a, b, kInf});
            if (m - 1 > b + 1) stack.push_back({b, m - 1, kInf});
        } else if (m > 2) {
            stack.push_back({0, m - 1, kInf});
        }

        while (!stack.empty()) {
            const Range r = stack.back();
            stack.pop_back();
            const double ax = v[r.lo].x, ay = v[r.lo].y;
            const double dx = v[r.hi].x - ax, dy = v[r.hi].y - ay;
            const double len2 = dx * dx + dy * dy;
            const double invLen = len2 > 0.0 ? 1.0 / std::sqrt(len2) : 0.0;
            std::uint32_t bestK = r.lo + 1;
            double bestD = -1.0;
            for (std::uint32_t k = r.lo + 1; k < r.hi; ++k) {
                const double px = v[k].x - ax, py = v[k].y - ay;
                const double d = invLen > 0.0 ? std::abs(px * dy - py * dx) * invLen : std::hypot(px, py);
                if (d > bestD) { bestD = d; bestK = k; }
            }
            const double eff = std::min(r.parentTol, bestD);
            v[bestK].err = eff;
            if (bestK > r.lo + 1) stack.push_back({r.lo, bestK, eff});
            if (r.hi > bestK + 1) stack.push_back({bestK, r.hi, eff});
        }
        out->chains.push_back({start, m});
    };

    for (std::uint32_t u = 0; u < nV; ++u) {
        if (deg[u] == 2) continue;
        for (std::uint32_t ai = head[u]; ai < head[u + 1]; ++ai) {
            const std::uint32_t startEdge = adj[ai].edge;
            if (used[startEdge]) continue;
            used[startEdge] = 1;
            path.clear();
            path.push_back(u);
            std::uint32_t curV = adj[ai].to;
            while (deg[curV] == 2) {
                path.push_back(curV);
                std::uint32_t nextV = curV, nextE = UINT32_MAX;
                for (std::uint32_t bi = head[curV]; bi < head[curV + 1]; ++bi) {
                    if (!used[adj[bi].edge]) { nextE = adj[bi].edge; nextV = adj[bi].to; break; }
                }
                if (nextE == UINT32_MAX) break;
                used[nextE] = 1;
                curV = nextV;
                if (curV == u) break;
            }
            path.push_back(curV);
            emitChain(path, curV == u);
        }
    }

    for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
        if (used[ei]) continue;
        used[ei] = 1;
        path.clear();
        const std::uint32_t startU = edges[ei].u;
        path.push_back(startU);
        std::uint32_t curV = edges[ei].v;
        while (curV != startU) {
            path.push_back(curV);
            std::uint32_t nextV = curV, nextE = UINT32_MAX;
            for (std::uint32_t bi = head[curV]; bi < head[curV + 1]; ++bi) {
                if (!used[adj[bi].edge]) { nextE = adj[bi].edge; nextV = adj[bi].to; break; }
            }
            if (nextE == UINT32_MAX) break;
            used[nextE] = 1;
            curV = nextV;
        }
        if (curV == startU && path.size() >= 3) {
            std::size_t bestIdx = 0;
            for (std::size_t i = 1; i < path.size(); ++i) {
                if (pts[path[i]].key < pts[path[bestIdx]].key) bestIdx = i;
            }
            std::rotate(path.begin(), path.begin() + static_cast<std::ptrdiff_t>(bestIdx), path.end());
            if (pts[path.back()].key < pts[path[1]].key) {
                std::reverse(path.begin() + 1, path.end());
            }
            path.push_back(path.front());
            emitChain(path, true);
        } else {
            emitChain(path, false);
        }
    }
    return out;
}
} // namespace nomos::vectors
