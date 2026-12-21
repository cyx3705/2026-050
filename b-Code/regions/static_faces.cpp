#include "static_partitions.hpp"
#include "static_units.hpp"
#include "topology_writer.hpp"
#include <cassert>
#include "region_topology.hpp"
#include "static_exterior.hpp"

namespace nomos::region {
QKey quantizeScale(double x, double y, double scale) noexcept {
    return {static_cast<std::int64_t>(std::llround(x * scale)),
            static_cast<std::int64_t>(std::llround(y * scale))};
}

bool pointInRing(double px, double py, const std::vector<Pt>& ring) noexcept {
    bool inside = false;
    // Stored unit rings omit the closing point. Traced faces repeat it.
    if (ring.empty()) return false;
    for (std::size_t i = 0, j = ring.size()-1; i < ring.size(); j = i++) {
        if (crossesEastRay(px, py, ring[j], ring[i])) inside = !inside;
    }
    return inside;
}

double ringSignedArea(const std::vector<Pt>& ring) noexcept {
    double a = 0.0;
    const std::size_t n = ring.size();
    for (std::size_t i = 0; i + 1 < n; ++i) {
        a += ring[i].x * ring[i + 1].y - ring[i + 1].x * ring[i].y;
    }
    return 0.5 * a;
}

bool interiorPointScanlineWithHoles(const std::vector<Pt>& ring,
                                    const std::vector<std::vector<Pt>>& holes,
                                    const BBox& bb,
                                    double& ox,
                                    double& oy) {
    static constexpr double kFracs[9] = {0.5, 0.37, 0.63, 0.25, 0.75, 0.13, 0.87, 0.05, 0.95};
    std::vector<double> hits;
    auto collectHits = [&](const std::vector<Pt>& loop, double y) {
        for (std::size_t i = 0; i + 1 < loop.size(); ++i) {
            const double ax = loop[i].x, ay = loop[i].y;
            const double bx = loop[i + 1].x, by = loop[i + 1].y;
            if ((ay > y) != (by > y)) {
                hits.push_back(ax + (y - ay) * (bx - ax) / (by - ay));
            }
        }
    };
    double bestW = -1.0;
    double bestX = 0.0, bestY = 0.0;
    for (double frac : kFracs) {
        const double y = bb.y0 + frac * (bb.y1 - bb.y0);
        hits.clear();
        collectHits(ring, y);
        for (const auto& h : holes) collectHits(h, y);
        if (hits.size() >= 2) {
            std::sort(hits.begin(), hits.end());
            // Even-odd scanline intervals already exclude holes and exterior gaps.
            for (std::size_t j = 0; j + 1 < hits.size(); j+=2) {
                const double w = hits[j+1]-hits[j];
                if(w>bestW && w>1e-6){bestW=w;bestX=(hits[j]+hits[j+1])*0.5;bestY=y;}
            }
        }
    }
    if (bestW > 0.0) {
        ox = bestX;
        oy = bestY;
        return true;
    }
    if (!ring.empty() && holes.empty()) {
        ox = ring[0].x;
        oy = ring[0].y;
        return true;
    }
    return false;
}

bool interiorPointScanline(const std::vector<Pt>& ring, const BBox& bb, double& ox, double& oy) {
    static const std::vector<std::vector<Pt>> kNoHoles;
    return interiorPointScanlineWithHoles(ring, kNoHoles, bb, ox, oy);
}

bool clipSegToBox(double ax, double ay, double bx, double by,
                  double x0, double y0, double x1, double y1,
                  double& ox0, double& oy0, double& ox1, double& oy1) noexcept {
    double t0 = 0.0, t1 = 1.0;
    const double dx = bx - ax, dy = by - ay;
    auto clipTest = [&](double p, double q) noexcept -> bool {
        if (std::abs(p) < 1e-12) return q >= 0.0;
        const double r = q / p;
        if (p < 0.0) {
            if (r > t1) return false;
            if (r > t0) t0 = r;
        } else {
            if (r < t0) return false;
            if (r < t1) t1 = r;
        }
        return true;
    };
    if (!clipTest(-dx, ax - x0) || !clipTest(dx, x1 - ax) ||
        !clipTest(-dy, ay - y0) || !clipTest(dy, y1 - ay)) {
        return false;
    }
    if (t1 <= t0) return false;
    ox0 = ax + t0 * dx;
    oy0 = ay + t0 * dy;
    ox1 = ax + t1 * dx;
    oy1 = ay + t1 * dy;
    return true;
}

} // namespace nomos::region


namespace nomos {
using namespace region;

static CountryFaces compileCell(const CountryDirectory& labels,const std::vector<CountryGeometry>& countries, const vectors::RegionDataset& perimeters, const Exterior& exterior, const std::vector<RingIndex>& ownership, double reqX0, double reqY0,
                                              double reqX1, double reqY1) {
    const double bx0 = std::min(reqX0, reqX1);
    const double bx1 = std::max(reqX0, reqX1);
    const double by0 = std::max(-kHalfWorld, std::min(reqY0, reqY1));
    const double by1 = std::min(kHalfWorld, std::max(reqY0, reqY1));
    if (bx1 - bx0 < 10.0 || by1 - by0 < 10.0) throw std::invalid_argument("Empty detail bbox");
    if (bx1 - bx0 > 4.5e6 || by1 - by0 > 4.5e6) throw std::invalid_argument("Detail bbox exceeds budget");

    constexpr double kDetailQuant = 100.0;  // 1 cm precision inside zoomed viewport box
    const BBox viewBox{bx0, by0, bx1, by1};
    const double boxArea = (bx1 - bx0) * (by1 - by0);

    std::vector<Pt> nodes;
    std::unordered_map<QKey, std::uint32_t, QKeyHash> keyToNode;
    nodes.reserve(2048);
    keyToNode.reserve(2048);

    auto snapToBox = [&](double& x, double& y) noexcept -> int {
        constexpr double eps = 1e-4;
        int mask = 0;
        if (std::abs(x - bx0) <= eps) { x = bx0; mask |= 8; }
        else if (std::abs(x - bx1) <= eps) { x = bx1; mask |= 2; }
        if (std::abs(y - by0) <= eps) { y = by0; mask |= 1; }
        else if (std::abs(y - by1) <= eps) { y = by1; mask |= 4; }
        return mask;
    };

    auto getNode = [&](double x, double y) -> std::uint32_t {
        (void)snapToBox(x, y);
        const QKey k = quantizeScale(x, y, kDetailQuant);
        auto it = keyToNode.find(k);
        if (it != keyToNode.end()) return it->second;
        const auto id = static_cast<std::uint32_t>(nodes.size());
        keyToNode.emplace(k, id);
        nodes.push_back({x, y});
        return id;
    };

    struct DEdge {
        std::uint32_t u = 0;
        std::uint32_t v = 0;
        bool isBorder = false;
        bool alive = true;
    };
    std::vector<DEdge> edges;
    std::unordered_map<std::uint64_t, std::uint32_t, CellHash> edgeLookup;
    edges.reserve(2048);
    edgeLookup.reserve(2048);

    auto addEdge = [&](std::uint32_t a, std::uint32_t b, bool isBorder) {
        if (a == b) return;
        if (a > b) std::swap(a, b);
        const auto ek = packEdgeKey(a, b);
        auto it = edgeLookup.find(ek);
        if (it != edgeLookup.end()) {
            auto& e = edges[it->second];
            e.isBorder |= isBorder;
            return;
        }
        const auto idx = static_cast<std::uint32_t>(edges.size());
        edgeLookup.emplace(ek, idx);
        edges.push_back({a, b, isBorder, true});
    };

    struct FrameSplit { double coord; std::uint32_t node; };
    std::vector<FrameSplit> frameSplits[4];
    std::unordered_set<std::uint32_t> anchoredNodes;

    auto recordFramePoint = [&](double x, double y, std::uint32_t node) {
        const int mask = snapToBox(x, y);
        if (!mask) return;
        anchoredNodes.insert(node);
        if (mask & 1) frameSplits[0].push_back({x, node});
        if (mask & 2) frameSplits[1].push_back({y, node});
        if (mask & 4) frameSplits[2].push_back({x, node});
        if (mask & 8) frameSplits[3].push_back({y, node});
    };

    recordFramePoint(bx0, by0, getNode(bx0, by0));
    recordFramePoint(bx1, by0, getNode(bx1, by0));
    recordFramePoint(bx1, by1, getNode(bx1, by1));
    recordFramePoint(bx0, by1, getNode(bx0, by1));

    const int copyLo = static_cast<int>(std::floor((bx0 + kHalfWorld) / kWorldWidth));
    const int copyHi = static_cast<int>(std::floor((bx1 + kHalfWorld) / kWorldWidth));

    auto insert = [&](double ax, double ay, double bx, double by, bool border) {
        if (std::abs(ax - bx) > kHalfWorld || (ax == bx && ay == by)) return;
        double x0, y0, x1, y1;
        if (!clipSegToBox(ax, ay, bx, by, bx0, by0, bx1, by1, x0, y0, x1, y1)) return;
        const auto u = getNode(x0, y0);
        const auto v = getNode(x1, y1);
        if (u == v) return;
        recordFramePoint(x0, y0, u);
        recordFramePoint(x1, y1, v);
        addEdge(u, v, border);
    };
    for (int copy = copyLo; copy <= copyHi; ++copy) {
        const double shift = copy * kWorldWidth;
        const BBox box{bx0-shift, by0, bx1-shift, by1};
        for (const auto& ch : perimeters.chunks) {
            const auto& period = perimeters.slices[ch.sliceIdx].period;
            if (ch.lod || !ch.count || period.fromYear > 2000 || period.toYear < 2000) continue;
            const BBox bounds{kEarthRadius * (ch.minLonDeg*kRad), mercatorY(ch.minLatDeg*kRad),
                              kEarthRadius * (ch.maxLonDeg*kRad), mercatorY(ch.maxLatDeg*kRad)};
            if (!bounds.overlaps(box)) continue;
            const auto coords = perimeters.coords(ch);
            for (std::size_t j = 0; j < (size_t(ch.count)*4); j += 4) {
                const auto* xy = coords+j;
                insert(xy[0]+shift, xy[1], xy[2]+shift, xy[3], true);
            }
        }
    }
    for (int copy = copyLo; copy <= copyHi; ++copy) {
        const double shift = copy * kWorldWidth;
        const BBox box{bx0-shift, by0, bx1-shift, by1};
        for (int band = Exterior::band(box.y0); band <= Exterior::band(box.y1); ++band) {
          const auto found = exterior.bands.find(band);
          if (found == exterior.bands.end()) continue;
          for (auto index : found->second) {
            const auto& block = exterior.blocks[index];
            if (band != std::max(Exterior::band(box.y0), Exterior::band(block.box.y0)) || !block.box.overlaps(box)) continue;
            for (auto j = block.first; j < block.last; ++j) {
                const auto a = exterior.points[j], b = exterior.points[j+1];
                insert(a.x+shift, a.y, b.x+shift, b.y, false);
            }
        }
    }

    }

    constexpr double kDetailCell = 10000.0;
    auto splitCrossings = [&] {
        constexpr double crossCell = 300.0;
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>, CellHash> eGrid;
        eGrid.reserve(edges.size() * 2);
        for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
            if (!edges[ei].alive) continue;
            const auto& pA = nodes[edges[ei].u];
            const auto& pB = nodes[edges[ei].v];
            const int gx0 = static_cast<int>(std::floor(std::min(pA.x, pB.x) / crossCell));
            const int gx1 = static_cast<int>(std::floor(std::max(pA.x, pB.x) / crossCell));
            const int gy0 = static_cast<int>(std::floor(std::min(pA.y, pB.y) / crossCell));
            const int gy1 = static_cast<int>(std::floor(std::max(pA.y, pB.y) / crossCell));
            for (int gx = gx0; gx <= gx1; ++gx) {
                for (int gy = gy0; gy <= gy1; ++gy) eGrid[cellKey(gx, gy)].push_back(ei);
            }
        }
        std::unordered_map<std::uint32_t, std::vector<EdgeSplit>> splits;
        std::vector<std::uint32_t> candSeen(edges.size(), 0);
        std::uint32_t stamp = 0;
        for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
            if (!edges[ei].alive) continue;
            const auto& e1 = edges[ei];
            const auto pA = nodes[e1.u];
            const auto pB = nodes[e1.v];
            const double ax0 = std::min(pA.x, pB.x), ax1 = std::max(pA.x, pB.x);
            const double ay0 = std::min(pA.y, pB.y), ay1 = std::max(pA.y, pB.y);
            const int gx0 = static_cast<int>(std::floor(ax0 / crossCell));
            const int gx1 = static_cast<int>(std::floor(ax1 / crossCell));
            const int gy0 = static_cast<int>(std::floor(ay0 / crossCell));
            const int gy1 = static_cast<int>(std::floor(ay1 / crossCell));
            ++stamp;
            for (int gx = gx0; gx <= gx1; ++gx) {
                for (int gy = gy0; gy <= gy1; ++gy) {
                    auto it = eGrid.find(cellKey(gx, gy));
                    if (it == eGrid.end()) continue;
                    for (std::uint32_t ej : it->second) {
                        if (ej <= ei || !edges[ej].alive) continue;
                        if (ej < candSeen.size()) {
                            if (candSeen[ej] == stamp) continue;
                            candSeen[ej] = stamp;
                        }
                        const auto& e2 = edges[ej];
                        if (e1.u == e2.u || e1.u == e2.v || e1.v == e2.u || e1.v == e2.v) continue;
                        const auto& cA = nodes[e2.u];
                        const auto& cB = nodes[e2.v];
                        if (std::max(cA.x, cB.x) < ax0 - 0.05 || std::min(cA.x, cB.x) > ax1 + 0.05 ||
                            std::max(cA.y, cB.y) < ay0 - 0.05 || std::min(cA.y, cB.y) > ay1 + 0.05) continue;
                        const double r1x = pB.x - pA.x, r1y = pB.y - pA.y;
                        const double r2x = cB.x - cA.x, r2y = cB.y - cA.y;
                        const double denom = r1x * r2y - r1y * r2x;
                        if (std::abs(denom) > 1e-9) {
                            const double qpx = cA.x - pA.x, qpy = cA.y - pA.y;
                            const double t = (qpx * r2y - qpy * r2x) / denom;
                            const double uPar = (qpx * r1y - qpy * r1x) / denom;
                            if (t > 1e-6 && t < 1.0 - 1e-6 && uPar > 1e-6 && uPar < 1.0 - 1e-6) {
                                const auto mid = getNode(pA.x + t * r1x, pA.y + t * r1y);
                                splits[ei].push_back({t, mid});
                                splits[ej].push_back({uPar, mid});
                                continue;
                            }
                        }
                        // Also check T-junctions (< 2.5 cm from endpoint of one edge onto interior of the other)
                        auto checkEndpointOnSeg = [&](std::uint32_t ptNode, std::uint32_t segId,
                                                      const Pt& sa, const Pt& sb) {
                            const double vx = sb.x - sa.x, vy = sb.y - sa.y;
                            const double l2 = vx * vx + vy * vy;
                            if (l2 <= 1e-6) return;
                            const auto& q = nodes[ptNode];
                            const double tv = ((q.x - sa.x) * vx + (q.y - sa.y) * vy) / l2;
                            if (tv <= 1e-5 || tv >= 1.0 - 1e-5) return;
                            const double dx = (sa.x + tv * vx) - q.x, dy = (sa.y + tv * vy) - q.y;
                            if (dx * dx + dy * dy <= 0.025 * 0.025) {
                                splits[segId].push_back({tv, ptNode});
                            }
                        };
                        checkEndpointOnSeg(e1.u, ej, cA, cB);
                        checkEndpointOnSeg(e1.v, ej, cA, cB);
                        checkEndpointOnSeg(e2.u, ei, pA, pB);
                        checkEndpointOnSeg(e2.v, ei, pA, pB);
                    }
                }
            }
        }
        for (const auto& [ei, sp] : splits) {
            if (!edges[ei].alive) continue;
            const auto origU = edges[ei].u, origV = edges[ei].v;
            const bool isB = edges[ei].isBorder;
            edges[ei].alive = false;
            emitSplitEdges(origU, origV, sp, [&](auto a, auto b) {
                addEdge(a, b, isB);
            });
        }
    };

    splitCrossings();

    // Step 2: Trim tiny deg-1 border overshoot tails (< 1.5 km) attached to a coast intersection node,
    // then snap remaining interior deg-1 border endpoints within 60 km to live coast edges
    std::vector<std::uint32_t> borderEdgeIds;
    std::vector<std::uint32_t> coastEdgeIds;
    for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
        if (!edges[ei].alive) continue;
        if (edges[ei].isBorder) borderEdgeIds.push_back(ei);
        else coastEdgeIds.push_back(ei);
    }
    if (!borderEdgeIds.empty() && !coastEdgeIds.empty()) {
        std::vector<std::uint8_t> onCoastNode(nodes.size(), 0);
        for (std::uint32_t ci : coastEdgeIds) {
            onCoastNode[edges[ci].u] = 1;
            onCoastNode[edges[ci].v] = 1;
        }
        std::vector<std::uint32_t> bDeg(nodes.size(), 0);
        std::vector<std::uint32_t> bInc(nodes.size(), UINT32_MAX);
        for (std::uint32_t ei : borderEdgeIds) {
            ++bDeg[edges[ei].u]; bInc[edges[ei].u] = ei;
            ++bDeg[edges[ei].v]; bInc[edges[ei].v] = ei;
        }
        // Any deg-1 border edge shorter than 1.5 km whose other vertex already lies on a coast node is an overshoot stub
        for (std::uint32_t u = 0; u < nodes.size(); ++u) {
            if (bDeg[u] != 1 || anchoredNodes.count(u) || onCoastNode[u]) continue;
            const std::uint32_t ei = bInc[u];
            if (ei == UINT32_MAX || !edges[ei].alive) continue;
            const std::uint32_t v = (edges[ei].u == u) ? edges[ei].v : edges[ei].u;
            if (onCoastNode[v]) {
                const double dx = nodes[u].x - nodes[v].x, dy = nodes[u].y - nodes[v].y;
                if (dx * dx + dy * dy <= 1500.0 * 1500.0) {
                    edges[ei].alive = false;
                    --bDeg[u];
                    if (bDeg[v] > 0) --bDeg[v];
                }
            }
        }

        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>, CellHash> cGrid;
        for (std::uint32_t ci : coastEdgeIds) {
            if (!edges[ci].alive) continue;
            const auto& pA = nodes[edges[ci].u];
            const auto& pB = nodes[edges[ci].v];
            const int gx0 = static_cast<int>(std::floor(std::min(pA.x, pB.x) / kDetailCell));
            const int gx1 = static_cast<int>(std::floor(std::max(pA.x, pB.x) / kDetailCell));
            const int gy0 = static_cast<int>(std::floor(std::min(pA.y, pB.y) / kDetailCell));
            const int gy1 = static_cast<int>(std::floor(std::max(pA.y, pB.y) / kDetailCell));
            for (int gx = gx0; gx <= gx1; ++gx) {
                for (int gy = gy0; gy <= gy1; ++gy) cGrid[cellKey(gx, gy)].push_back(ci);
            }
        }
        std::unordered_map<std::uint32_t, std::vector<EdgeSplit>> snapSplits;
        const std::size_t preBridgeCount = edges.size();
        for (std::uint32_t u = 0; u < bDeg.size(); ++u) {
            if (bDeg[u] != 1 || anchoredNodes.count(u) || onCoastNode[u]) continue;
            const std::uint32_t srcEi = bInc[u];
            if (srcEi == UINT32_MAX || !edges[srcEi].alive) continue;
            const double ux = nodes[u].x, uy = nodes[u].y;
            const int cgx = static_cast<int>(std::floor(ux / kDetailCell));
            const int cgy = static_cast<int>(std::floor(uy / kDetailCell));
            double bestD2 = 60000.0 * 60000.0;
            std::uint32_t bestCi = UINT32_MAX;
            double bestT = 0.0;
            Pt bestPt{};
            for (int r = 0; r <= 6; ++r) {
                for (int gx = cgx - r; gx <= cgx + r; ++gx) {
                    for (int gy = cgy - r; gy <= cgy + r; ++gy) {
                        if (std::abs(gx - cgx) != r && std::abs(gy - cgy) != r) continue;
                        auto it = cGrid.find(cellKey(gx, gy));
                        if (it == cGrid.end()) continue;
                        for (std::uint32_t ci : it->second) {
                            const auto& pA = nodes[edges[ci].u];
                            const auto& pB = nodes[edges[ci].v];
                            const double vx = pB.x - pA.x, vy = pB.y - pA.y;
                            const double t = segmentParameter(ux - pA.x, uy - pA.y, vx, vy);
                            const double px = pA.x + t * vx, py = pA.y + t * vy;
                            const double d2 = (ux - px) * (ux - px) + (uy - py) * (uy - py);
                            if (d2 < bestD2) { bestD2 = d2; bestCi = ci; bestT = t; bestPt = {px, py}; }
                        }
                    }
                }
                if (bestCi != UINT32_MAX && r >= 1) break;
            }
            if (bestCi != UINT32_MAX) {
                const auto mid = getNode(bestPt.x, bestPt.y);
                anchoredNodes.insert(mid);
                addEdge(u, mid, true);
                snapSplits[bestCi].push_back({bestT, mid});
            }
        }
        for (const auto& [ci, sp] : snapSplits) {
            const auto origU = edges[ci].u, origV = edges[ci].v;
            edges[ci].alive = false;
            emitSplitEdges(origU, origV, sp, [&](auto a, auto b) {
                addEdge(a, b, false);
            });
        }
        // Also split any intersections caused by newly added bridge edges against live edges
        if (edges.size() > preBridgeCount) splitCrossings();
    }

    // Add perimeter rectangle frame edges split in exact CCW boundary order
    for (int side = 0; side < 4; ++side) {
        auto& vec = frameSplits[side];
        if (side == 0 || side == 1) {
            std::sort(vec.begin(), vec.end(), [](const FrameSplit& a, const FrameSplit& b) { return a.coord < b.coord; });
        } else {
            std::sort(vec.begin(), vec.end(), [](const FrameSplit& a, const FrameSplit& b) { return a.coord > b.coord; });
        }
        for (std::size_t i = 0; i + 1 < vec.size(); ++i) {
            addEdge(vec[i].node, vec[i + 1].node, false);
        }
    }

    pruneLeaves(nodes.size(), edges, anchoredNodes);

    // Compact live edges and extract DCEL cycles inside viewBox
    std::vector<DEdge> liveEdges;
    liveEdges.reserve(edges.size());
    for (const auto& e : edges) if (e.alive && e.u != e.v) liveEdges.push_back(e);

    struct LocalFace {
        double area = 0.0;
        BBox bbox;
        std::vector<Pt> outer;
        std::vector<std::vector<Pt>> holes;
        std::string ownerIso;
    };
    std::vector<LocalFace> posFaces;
    auto [halfEdges, nextHe] = traceFaces(nodes, liveEdges, posFaces, 10.0, 0.99 * boxArea);

    // Label each cropped face in parallel:
    // Step 1: Exact full-res boundary exterior.bin even-odd parity (0 = Ocean, odd = Land)
    // Step 2: Keep unmatched faces unassigned.
    {
        globalThreadPool().parallelFor(posFaces.size(), 8, [&](std::size_t fi) {
            auto& pf = posFaces[fi];
            double px = 0.0, py = 0.0;
            if (!interiorPointScanlineWithHoles(pf.outer, pf.holes, pf.bbox, px, py)) return;
            // Wrap X into base [-kHalfWorld, kHalfWorld] for global checks
            const double pxw = px - std::round(px / kWorldWidth) * kWorldWidth;

            // Full-res coastline PIP parity check: even = Sea (skip!), odd = Land!
            bool land=false;
            const auto band=exterior.bands.find(Exterior::band(py));
            if(band==exterior.bands.end())return;
            for(auto id:band->second) {
                const auto& block=exterior.blocks[id];
                if(block.box.x1<pxw || py<block.box.y0 || py>=block.box.y1)continue;
                // A block entirely east contributes its endpoint parity.
                if(block.box.x0>pxw) {
                    land^=(exterior.points[block.first].y>py)!=(exterior.points[block.last].y>py);
                } else for(auto i=block.first;i<block.last;++i)
                    land^=crossesEastRay(pxw,py,exterior.points[i],exterior.points[i+1]);
            }
            if(!land)return;
            // Containment inside global countries (even-odd over country's rings respects holes!)
            std::string found;
            for(size_t i=0;i<countries.size();++i){
                const auto& gc=countries[i];
                if(pxw>=gc.bbox.x0 && pxw<=gc.bbox.x1 && py>=gc.bbox.y0 && py<=gc.bbox.y1 &&
                   ownership[i].contains(pxw,py)) {
                    found=gc.iso;
                    break;
                }
            }
            pf.ownerIso = std::move(found);
        });
    }

    // Dissolve shared Serbia/Kosovo edges at detailed zoom as well.
    const auto isSerbia = [](const LocalFace& face) { return face.ownerIso == "SRB"; };
    if (std::count_if(posFaces.begin(), posFaces.end(), isSerbia) > 1) {
        auto dissolved = dissolveCountryFaces(nodes, halfEdges, nextHe,
            [&](std::size_t face) { return isSerbia(posFaces[face]); });
        if (!dissolved.empty()) {
            posFaces.erase(std::remove_if(posFaces.begin(), posFaces.end(), isSerbia), posFaces.end());
            for (auto& face : dissolved) {
                posFaces.push_back({face.area, face.bbox, std::move(face.outer), std::move(face.holes), "SRB"});
            }
        }
    }

    std::map<std::string, CountryGeometry> buckets;
    for (auto& pf : posFaces) {
        if (pf.ownerIso.empty() || pf.outer.size() < 4) continue;
        pf.ownerIso = labels.territories.owner(pf.ownerIso, pf.bbox);
        auto& oc = buckets[labels.codes.at(pf.ownerIso)];
        oc.iso = pf.ownerIso;
        oc.addFace(pf.bbox, std::move(pf.outer), std::move(pf.holes));
    }
    CountryFaces faces;
    faces.bounds = viewBox;
    faces.countries.reserve(buckets.size());
    for (auto& item : buckets) faces.countries.push_back(std::move(item.second));
    return faces;
}

} // namespace nomos

namespace nomos::topology {
void validateRings() {
    using namespace region;
    struct Edge { unsigned u, v; bool alive = true, isBorder = true; };
    std::vector<Edge> edges{{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,8},{8,9}};
    pruneLeaves(10, edges, {9});
    assert(edges[8].alive && edges[9].alive);
    pruneLeaves(10, edges, {});
    assert(!edges[8].alive && !edges[9].alive && edges[0].alive);
    edges.resize(8);
    std::vector<Pt> points{{0,0},{10,0},{10,10},{0,10},{2,2},{4,2},{4,4},{2,4}};
    std::vector<DissolvedFace> faces;
    const auto topology = traceFaces(points, edges, faces, 1, 1000);
    assert(faces.size() == 2 && faces[0].holes.size() == 1 && faces[1].holes.empty());
    assert(topology.halfEdges[8].faceId == 1 && topology.halfEdges[9].faceId == 0);
    std::vector<unsigned> chain;
    emitSplitEdges(0, 3, {{0.8,2},{0.2,1}}, [&](unsigned a, unsigned b) {
        assert(a == chain.size());
        chain.push_back(b);
    });
    assert((chain == std::vector<unsigned>{1,2,3}));
    const std::vector<Pt> open={{0,0},{10,0},{10,10},{0,10}};
    if(!pointInRing(5,5,open) || pointInRing(-1,5,open) || pointInRing(11,5,open) ||
            ringSignedArea({{0,0},{10,0},{10,10},{0,10},{0,0}})!=100)
        throw std::runtime_error("Invalid polygon orientation or open ring");
}
Range compileFaces(Writer& file, const std::filesystem::path& root) {
    using namespace region;
    validateRings();
    SourceWorld world(root,false);
    const Exterior exterior(root);
    const auto& units=world.countries();
    std::vector<RingIndex> ownership(units.size());
    for(size_t i=0;i<units.size();++i)
        for(const auto& ring:units[i].rings)ownership[i].add(ring);
    const auto perimeters=vectors::loadRegionDataset(pointLineDirectory(root)/"region-perimeters.json",false);
    std::vector<Face> index;
    constexpr int side=128, batch=64;
    auto axis=[=](int n){return (n*2.0/side-1)*kHalfWorld;};
    for(int base=0;base<side*side;base+=batch) {
        std::array<CountryFaces,batch> tiles;
        globalThreadPool().parallelFor(batch,1,[&](size_t i){
            const int x=(base+int(i))%side, y=(base+int(i))/side;
            tiles[i]=compileCell(world.labels,units,perimeters,exterior,ownership,axis(x),axis(y),axis(x+1),axis(y+1));
        });
        for(const auto& tile:tiles) for(const auto& unit:tile.countries) for(const auto& c:unit.components) {
            const auto& b=c.bbox;
            std::vector<U32> sizes;
            std::vector<Pt> points;
            for(auto j=c.first;j<c.first+c.count;++j) {
                const auto& ring=unit.rings.at(j);
                if(ring.size()<4 || ring.front().x!=ring.back().x || ring.front().y!=ring.back().y)
                    throw std::runtime_error("Unclosed face ring");
                sizes.push_back(U32(ring.size()));
                points.insert(points.end(),ring.begin(),ring.end());
            }
            Face f{b.x0,b.y0,b.x1,b.y1,file.append(sizes),file.append(points),{}};
            if(unit.iso.size()!=3) throw std::runtime_error("Invalid owner");
            std::memcpy(f.iso,unit.iso.data(),3);
            index.push_back(f);
        }
        if((base+batch)%side==0) std::cerr<<(base+batch)/side<<"/"<<side<<": "<<index.size()<<" faces\n";
    }
    if(index.empty())throw std::runtime_error("No country faces");
    return file.append(index);
}
} // namespace nomos::topology

int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Faces,compileFaces);
}
