#include "topology_writer.hpp"
#include "static_arcs.hpp"
#include <cassert>

namespace nomos::topology {
using Slices=std::vector<U32>;
std::vector<Slices> versions(const RegionDataset& ds) {
    // Each slice is the intersection of inclusive years and half-open civil dates.
    // Sweep events per country, including simultaneous additions/removals.
    std::map<std::string,std::map<std::string,std::vector<std::pair<U32,bool>>>> events;
    auto jan=[](int year){return std::to_string(10000+year).substr(1)+"-01-01";};
    for(U32 i=0;i<ds.slices.size();++i) {
        const auto& slice=ds.slices[i];
        const auto& p=slice.period;
        auto start=std::max(jan(p.fromYear),p.fromDate), end=jan(std::min(p.toYear,2000)+1);
        if(!p.untilDate.empty()) end=std::min(end,p.untilDate);
        if(start>=end) continue;
        auto& row=events[slice.code];
        row[start].emplace_back(i,true);
        row[end].emplace_back(i,false);
    }
    std::set<Slices> unique;
    for(auto& country:events) {
        std::set<U32> live;
        for(auto& day:country.second) {
            for(auto [slice,add]:day.second) {
                if(add) live.insert(slice);
                else live.erase(slice);
            }
            if(!live.empty()) unique.emplace(live.begin(),live.end());
        }
    }
    return {unique.begin(),unique.end()};
}

struct Compiled {
    std::vector<Arc> arcs;
    std::array<std::vector<CoarseSeg>,kArcLevels> geometry;
    std::map<U32,std::vector<Stroke>> fine;
    void build(const RegionDataset& ds, const Slices& group) {
        const auto graph=buildCountrySpan(ds,group);
        geometry=std::move(graph->geometry);
        arcs.reserve(graph->arcs.size());
        for(const auto& a:graph->arcs)
            arcs.push_back({a.center,a.radius,a.geometry,U32(a.level),a.early,a.blockSpan,a.visSpan});
        for(auto slice:group) for(auto level:{1,2}) {
            const auto& bucket=ds.groups.at(slice*3+level);
            for(auto ci:bucket.chunkIndices) {
                const auto& ch=ds.chunks.at(ci);
                if(ch.lod!=0) continue;
                auto coords=ds.coords(ch);
                auto& dst=fine[ci];
                dst.reserve(ch.count);
                const auto fallback=U32(std::clamp(std::llround(ch.radius*kEarthRadius*2),1LL,40000000LL));
                for(size_t j=0;j<(size_t(ch.count)*4);j+=4) {
                    const double* p=coords+j;
                    const auto id=lookupSegmentArc(*graph,level,p[0],p[1],p[2],p[3]);
                    dst.push_back(id<arcs.size()?Stroke{arcs[id].blockSpan,arcs[id].visSpan}:Stroke{fallback,fallback});
                }
            }
        }
    }
    Graph save(Writer& file,const Slices& group) const {
        Graph out{};
        out.slices=file.append(group);
        out.arcs=file.append(arcs);
        for(size_t l=0;l<kArcLevels;++l)out.geometry[l]=file.append(geometry[l]);
        std::vector<Fine> refs;
        for(const auto& [id,strokes]:fine)refs.push_back({id,file.append(strokes)});
        out.fine=file.append(refs);
        return out;
    }
};

Range compileLines(Writer& file,const std::filesystem::path& root) {
    const auto dir=pointLineDirectory(root);
    const auto ds=loadRegionDataset(dir/"region-field.json",true);
    const auto perimeters=loadRegionDataset(dir/"region-perimeters.json",false);
    std::vector<CoarseSeg> triangle;
    std::uint32_t start = 0, count = 0;
    appendSimplifiedArc({{0,0},{5,0},{1,2}}, {0,1,2,0}, 1500, triangle, start, count);
    assert(count == 3 && triangle.front().ax == triangle.back().bx && triangle.front().ay == triangle.back().by);

    const double edges[]={0,0,100,0,100,0,200,0};
    const auto chain=buildPerimChainChunk(edges,2);
    if(chain->chains.size()!=1 || chain->vertices.size()!=3)
        throw std::runtime_error("Invalid perimeter chain");
    const auto groups=versions(ds);
    std::vector<Graph> graphs;
    std::cerr<<groups.size()<<" distinct country graphs\n";
    for(size_t base=0;base<groups.size();) {
        // Bound peak memory when neighbouring versions contain a continent.
        size_t n=0, weight=0;
        while(n<6 && base+n<groups.size()){
            size_t next=0;
            for(auto slice:groups[base+n]) for(auto level:{1,2})
                for(auto ci:ds.groups[slice*3+level].chunkIndices)next+=ds.chunks[ci].count;
            if(n && weight+next>4000000)break;
            weight+=next;
            ++n;
        }
        std::vector<Compiled> batch(n);
        globalThreadPool().parallelFor(n,1,[&](size_t i){batch[i].build(ds,groups[base+i]);});
        for(size_t i=0;i<n;++i)graphs.push_back(batch[i].save(file,groups[base+i]));
        if(base/50!=(base+n)/50 || weight>2000000)
            std::cerr<<base+n<<"/"<<groups.size()<<" "<<ds.slices[groups[base].front()].code<<"\n";
        base+=n;
    }
    std::vector<Chains> chains;
    for(const auto& ch:perimeters.chunks) {
        if(ch.level || ch.lod){chains.push_back({});continue;}
        auto coords=perimeters.coords(ch);
        const auto path=buildPerimChainChunk(coords,ch.count);
        chains.push_back({file.append(path->vertices),file.append(path->chains)});
    }
    Lines index{file.append(graphs),file.append(chains)};
    return file.append(&index,1);
}
} // namespace nomos::topology

int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Lines,compileLines);
}
