#include "topology_writer.hpp"
#include "static_exterior.hpp"

namespace nomos::topology {
Range compileCoast(Writer& file,const std::filesystem::path& root) {
    const region::Exterior source(root);
    std::vector<Band> rows;
    static_assert(sizeof(size_t)==sizeof(U64));
    std::vector<int> keys;
    for(const auto& row:source.bands)keys.push_back(row.first);
    std::sort(keys.begin(),keys.end());
    for(auto key:keys)rows.push_back({key,file.append(source.bands.at(key))});
    Coast index{file.append(source.points),file.append(source.blocks),file.append(rows)};
    return file.append(&index,1);
}
} // namespace nomos::topology

int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Coast,compileCoast);
}
