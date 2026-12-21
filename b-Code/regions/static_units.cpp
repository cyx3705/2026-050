#include "static_units.hpp"
#include "topology_writer.hpp"

namespace nomos::topology {
Range compileUnits(Writer& file,const std::filesystem::path& root){
    try {
        region::BinCursor("").u32();
        throw std::logic_error("Accepted truncated point record");
    } catch(const std::runtime_error&) {}
    const region::SourceWorld source(root,true);
    std::vector<Unit> index;
    for(const auto& u:source.entries){
        Unit item{};
        std::memcpy(item.iso,u.iso.data(),3);
        item.bounds=u.box;
        const auto& id=source.labels.codes.at(u.iso);
        const auto& name=source.labels.names.at(id);
        item.id=file.append(id.data(),id.size());
        item.name=file.append(name.data(),name.size());
        for(size_t tier=0;tier<3;++tier){
            std::vector<Part> parts;
            for(const auto& p:u.levels[tier])parts.push_back({p.box,file.append(p.rings)});
            item.levels[tier]=file.append(parts);
        }
        index.push_back(item);
    }
    return file.append(index);
}
}
int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Units,compileUnits);
}
