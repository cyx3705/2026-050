#pragma once
#include "nomos/geo_common.hpp"
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <utility>

namespace nomos::region {
struct QKey {
    std::int64_t qx = 0;
    std::int64_t qy = 0;
    bool operator==(const QKey& o) const noexcept { return qx == o.qx && qy == o.qy; }
    bool operator<(const QKey& o) const noexcept { return qx != o.qx ? qx < o.qx : qy < o.qy; }
};

struct QKeyHash {
    std::size_t operator()(const QKey& k) const noexcept {
        std::uint64_t a = static_cast<std::uint64_t>(k.qx) * 0x9e3779b97f4a7c15ULL;
        std::uint64_t b = static_cast<std::uint64_t>(k.qy) * 0xc2b2ae3d27d4eb4fULL;
        return static_cast<std::size_t>(a ^ (b >> 17) ^ (b << 19));
    }
};

QKey quantizeScale(double x, double y, double scale) noexcept;

bool pointInRing(double px, double py, const std::vector<Pt>& ring) noexcept;

double ringSignedArea(const std::vector<Pt>& ring) noexcept;

bool interiorPointScanlineWithHoles(const std::vector<Pt>& ring,
                                    const std::vector<std::vector<Pt>>& holes,
                                    const BBox& bb,
                                    double& ox,
                                    double& oy);

bool interiorPointScanline(const std::vector<Pt>& ring, const BBox& bb, double& ox, double& oy);

struct DissolvedFace {
    double area = 0.0;
    BBox bbox;
    std::vector<Pt> outer;
    std::vector<std::vector<Pt>> holes;
};

// Walk the exterior of adjacent faces and cross over edges with the same owner on both sides.
template<class HalfEdge, class OwnsFace>
std::vector<DissolvedFace> dissolveCountryFaces(const std::vector<Pt>& nodes,
    const std::vector<HalfEdge>& edges, const std::vector<std::uint32_t>& next, OwnsFace ownsFace) {
    const auto owned = [&](std::uint32_t edge) {
        return edges[edge].faceId >= 0 && ownsFace(static_cast<std::size_t>(edges[edge].faceId));
    };
    std::vector<std::uint8_t> used(edges.size());
    std::vector<DissolvedFace> shells, holes;
    for (std::uint32_t start = 0; start < edges.size(); ++start) {
        if (used[start] || !owned(start) || owned(start ^ 1u)) continue;
        DissolvedFace ring;
        std::uint32_t current = start;
        do {
            used[current] = 1;
            const auto& point = nodes[edges[current].u];
            ring.outer.push_back(point);
            ring.bbox.include(point.x, point.y);
            current = next[current];
            for (std::size_t skipped = 0; current != UINT32_MAX && owned(current ^ 1u); ++skipped) {
                if (skipped == edges.size()) return {};
                current = next[current ^ 1u];
            }
        } while (current != UINT32_MAX && !used[current] && owned(current));
        if (current != start || ring.outer.size() < 3) return {};
        ring.outer.push_back(ring.outer.front());
        ring.area = ringSignedArea(ring.outer);
        if (ring.area > 1.0) shells.push_back(std::move(ring));
        else if (ring.area < -1.0) holes.push_back(std::move(ring));
    }
    for (auto& hole : holes) {
        double x = 0.0, y = 0.0;
        if (!interiorPointScanline(hole.outer, hole.bbox, x, y)) continue;
        DissolvedFace* enclosing = nullptr;
        for (auto& shell : shells) {
            if (shell.area <= -hole.area || (enclosing && enclosing->area <= shell.area) ||
                !shell.bbox.overlaps(hole.bbox) || !pointInRing(x, y, shell.outer)) continue;
            enclosing = &shell;
        }
        if (enclosing) enclosing->holes.push_back(std::move(hole.outer));
    }
    return shells;
}

// Horizontal ray queries only touch edges straddling the query latitude.
struct RingIndex {
    struct Edge { const Pt* a; const Pt* b; };
    std::unordered_map<int,std::vector<Edge>> rows;
    static int row(double y) { return int(std::floor(y/512)); }
    void add(const std::vector<Pt>& ring) {
        if(ring.empty())return;
        const Pt* prev=&ring.back();
        for(const auto& p:ring) {
            const auto [lo,hi]=std::minmax(prev->y,p.y);
            if(lo<hi)for(int j=row(lo);j<=row(hi);++j)rows[j].push_back({prev,&p});
            prev=&p;
        }
    }
    bool contains(double x,double y) const {
        bool inside=false;
        const auto it=rows.find(row(y));
        if(it!=rows.end()) for(auto edge:it->second)
            if(crossesEastRay(x,y,*edge.a,*edge.b))inside=!inside;
        return inside;
    }
};

using EdgeSplit = std::pair<double, std::uint32_t>;

template<class Emit>
void emitSplitEdges(std::uint32_t u, std::uint32_t v, const std::vector<EdgeSplit>& splits, Emit emit) {
    std::vector<EdgeSplit> chain;
    chain.reserve(splits.size() + 2);
    chain.emplace_back(0.0, u);
    chain.insert(chain.end(), splits.begin(), splits.end());
    chain.emplace_back(1.0, v);
    std::sort(chain.begin(), chain.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (std::size_t i = 1; i < chain.size(); ++i) emit(chain[i - 1].second, chain[i].second);
}

template<class Edge>
auto liveAdjacency(std::size_t nodeCount, const std::vector<Edge>& edges) {
    std::vector<std::vector<std::uint32_t>> adj(nodeCount);
    for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
        if (!edges[ei].alive) continue;
        adj[edges[ei].u].push_back(ei);
        adj[edges[ei].v].push_back(ei);
    }
    return adj;
}

template<class Edge>
void pruneLeaves(std::size_t nodeCount, std::vector<Edge>& edges,
                 const std::unordered_set<std::uint32_t>& anchored) {
    const auto adj = liveAdjacency(nodeCount, edges);
    std::vector<std::uint32_t> deg(nodeCount, 0);
    std::queue<std::uint32_t> q;
    for (std::uint32_t i = 0; i < nodeCount; ++i) {
        deg[i] = static_cast<std::uint32_t>(adj[i].size());
        if (deg[i] == 1 && !anchored.count(i)) q.push(i);
    }
    while (!q.empty()) {
        const auto u = q.front();
        q.pop();
        if (deg[u] != 1 || anchored.count(u)) continue;
        for (std::uint32_t ei : adj[u]) {
            if (!edges[ei].alive) continue;
            edges[ei].alive = false;
            const auto v = (edges[ei].u == u) ? edges[ei].v : edges[ei].u;
            if (deg[v] > 0) --deg[v];
            --deg[u];
            if (deg[v] == 1 && !anchored.count(v)) q.push(v);
        }
    }
}

struct HalfEdge {
    std::uint32_t u = 0;
    std::uint32_t v = 0;
    std::int32_t faceId = -1;
};
struct FaceTopology {
    std::vector<HalfEdge> halfEdges;
    std::vector<std::uint32_t> nextHe;
};

// Walk the predecessor of the reverse edge in angular order.
template<class Edge, class Face>
FaceTopology traceFaces(const std::vector<Pt>& nodes, const std::vector<Edge>& edges,
                        std::vector<Face>& posFaces, double minHoleArea, double maxHoleArea) {
    std::vector<HalfEdge> halfEdges(edges.size() * 2);
    std::vector<std::vector<std::uint32_t>> outEdges(nodes.size());
    for (std::uint32_t ei = 0; ei < edges.size(); ++ei) {
        const auto& ge = edges[ei];
        const std::uint32_t h0 = ei * 2;
        const std::uint32_t h1 = ei * 2 + 1;
        halfEdges[h0] = {ge.u, ge.v, -1};
        halfEdges[h1] = {ge.v, ge.u, -1};
        outEdges[ge.u].push_back(h0);
        outEdges[ge.v].push_back(h1);
    }
    std::vector<std::uint32_t> nextHe(halfEdges.size(), UINT32_MAX);
    for (std::uint32_t u = 0; u < outEdges.size(); ++u) {
        auto& vec = outEdges[u];
        if (vec.empty()) continue;
        const double ux = nodes[u].x, uy = nodes[u].y;
        std::sort(vec.begin(), vec.end(), [&](std::uint32_t a, std::uint32_t b) {
            const auto& va = nodes[halfEdges[a].v];
            const auto& vb = nodes[halfEdges[b].v];
            return std::atan2(va.y - uy, va.x - ux) < std::atan2(vb.y - uy, vb.x - ux);
        });
        const std::size_t n = vec.size();
        for (std::size_t idx = 0; idx < n; ++idx) {
            const std::uint32_t hid = vec[idx];
            const std::uint32_t prev = vec[(idx + n - 1) % n];
            nextHe[hid ^ 1u] = prev;
        }
    }

    struct NegFace {
        double area = 0.0;
        BBox bbox;
        std::vector<Pt> pts;
        std::vector<std::uint32_t> cycleHe;
    };
    std::vector<NegFace> negFaces;
    std::vector<std::uint8_t> visited(halfEdges.size(), 0);
    std::vector<std::uint32_t> cycleHe;
    for (std::uint32_t startId = 0; startId < halfEdges.size(); ++startId) {
        if (visited[startId]) continue;
        cycleHe.clear();
        std::uint32_t cur = startId;
        bool ok = true;
        while (!visited[cur]) {
            visited[cur] = 1;
            cycleHe.push_back(cur);
            cur = nextHe[cur];
            if (cur == UINT32_MAX) { ok = false; break; }
        }
        if (!ok || cur != startId || cycleHe.size() < 3) continue;
        std::vector<Pt> pts;
        pts.reserve(cycleHe.size() + 1);
        BBox bb;
        for (std::uint32_t hid : cycleHe) {
            const auto& p = nodes[halfEdges[hid].u];
            pts.push_back(p);
            bb.include(p.x, p.y);
        }
        pts.push_back(pts.front());
        const double area = ringSignedArea(pts);
        if (area > 1.0) {
            const auto fid = static_cast<std::int32_t>(posFaces.size());
            Face f;
            f.area = area;
            f.bbox = bb;
            f.outer = std::move(pts);
            for (std::uint32_t hid : cycleHe) {
                halfEdges[hid].faceId = fid;
            }
            posFaces.push_back(std::move(f));
        } else if (area < -minHoleArea && area > -maxHoleArea) {
            negFaces.push_back({area, bb, std::move(pts), cycleHe});
        }
    }

    // Punch enclave negFaces into smallest enclosing posFace (Lesotho inside ZAF, etc.)
    std::unordered_map<int,std::vector<std::uint32_t>> byRow;
    std::unordered_map<std::uint32_t,RingIndex> large;
    for(std::uint32_t fi=0;fi<posFaces.size();++fi){
        const auto& pf=posFaces[fi];
        for(int j=RingIndex::row(pf.bbox.y0);j<=RingIndex::row(pf.bbox.y1);++j)byRow[j].push_back(fi);
        if(pf.outer.size()>4096)large[fi].add(pf.outer);
    }
    for (auto& nf : negFaces) {
        double px = 0.0, py = 0.0;
        if (!interiorPointScanline(nf.pts, nf.bbox, px, py)) continue;
        std::int32_t bestFi = -1;
        double bestArea = 1e30;
        for (const auto fi : byRow[RingIndex::row(py)]) {
            const auto& pf = posFaces[fi];
            if (std::abs(nf.area) >= pf.area || pf.area >= bestArea) continue;
            if (!pf.bbox.overlaps(nf.bbox)) continue;
            if (pf.outer.size()>4096 ? large.at(fi).contains(px,py) : pointInRing(px, py, pf.outer)) {
                bestArea = pf.area;
                bestFi = static_cast<std::int32_t>(fi);
            }
        }
        if (bestFi >= 0) {
            for (std::uint32_t hid : nf.cycleHe) halfEdges[hid].faceId = bestFi;
            posFaces[static_cast<std::size_t>(bestFi)].holes.push_back(std::move(nf.pts));
        }
    }

    return {std::move(halfEdges), std::move(nextHe)};
}
} // namespace nomos::region
