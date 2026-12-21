#include "static_partitions.hpp"
#include "topology_writer.hpp"

namespace nomos::topology {
// Intersect the inclusive year span with half-open calendar dates once.
U32 day(const std::string& iso) {
    if(iso.size()!=10 || iso[4]!='-' || iso[7]!='-')throw std::runtime_error("Invalid slice date");
    return std::stoul(iso.substr(0,4)+iso.substr(5,2)+iso.substr(8,2));
}

Partition partition(Writer& file,const RegionDataset& ds,bool boundaries) {
    std::vector<Slice> slices;
    for(const auto& s:ds.slices){
        Slice row{};
        if(s.code.size()>=sizeof row.code)throw std::runtime_error("Invalid polity code");
        std::memcpy(row.code,s.code.data(),s.code.size());
        const auto& p=s.period;
        row.start=p.fromYear*10000+101;
        row.end=(std::min(p.toYear,2000)+1)*10000+101;
        if(!p.fromDate.empty())row.start=std::max(row.start,day(p.fromDate));
        if(!p.untilDate.empty())row.end=std::min(row.end,day(p.untilDate));
        if(!boundaries){
            const auto& cap=ds.countryCaps.at(slices.size());
            row.center=cap.center;
            row.radius=cap.radius;
        }
        slices.push_back(row);
    }
    std::vector<Chunk> chunks;
    for(const auto& c:ds.chunks){
        ds.coords(c); // Validate the original 64-bit range without copying its data.
        U32 mask=0;
        if(boundaries){
            if(!c.level && c.lod<=1)mask=1u<<c.lod;
        } else if(c.level==1 || c.level==2){
            const auto& g=ds.groups.at(3ULL*c.sliceIdx+c.level);
            for(int lod=0;lod<3;++lod)
                if(bestLodInMask(c.early?g.lodMaskEarly:g.lodMaskRegular,lod)==c.lod)mask|=1u<<lod;
        }
        chunks.push_back({c.center,c.radius,{c.offset,c.count},c.sliceIdx,U32(c.level),c.early,mask});
    }
    return {file.append(slices),file.append(chunks)};
}
Range compileIndex(Writer& file,const std::filesystem::path& root){
    const auto dir=pointLineDirectory(root);
    Atlas out{partition(file,loadRegionDataset(dir/"region-field.json",true),false),
              partition(file,loadRegionDataset(dir/"region-perimeters.json",false),true)};
    return file.append(&out,1);
}
}
int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Index,compileIndex);
}
