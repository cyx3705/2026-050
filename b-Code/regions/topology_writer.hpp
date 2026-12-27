#pragma once
// NOMOS-KERNEL-002. Only NomosData runs this writer. The inherited output
// belongs to a private cache.publication directory, never to the source packs.
#include "nomos/topology_format.hpp"
#include <map>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <fcntl.h>
#include <io.h>
#include <set>
#include <iostream>

namespace nomos::topology {
class Writer {
    U64 cursor=0;
public:
    template<class T> Range append(const T* p, size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        const Range result{cursor,count};
        if(count && std::fwrite(p,sizeof(T),count,stdout)!=count) throw std::runtime_error("Topology write failed");
        cursor+=sizeof(T)*count;
        const U64 zero=0;
        const auto pad=(8-cursor%8)%8;
        if(pad && std::fwrite(&zero,1,pad,stdout)!=pad) throw std::runtime_error("Padding failed");
        cursor+=pad;
        return result;
    }
    template<class T> Range append(const std::vector<T>& rows) { return append(rows.data(),rows.size()); }
    void finish(const std::string& key, Range index) {
        Footer footer{{},cursor+sizeof(Footer),index};
        std::memcpy(footer.revision,key.data(),64);
        append(&footer,1);
        if(std::fflush(stdout)) throw std::runtime_error("Incomplete topology product");
        std::cerr<<"Wrote "<<cursor<<" bytes\n";
    }
};

} // namespace nomos::topology

template<class Compile> int writeProduct(int argc,wchar_t** argv, nomos::topology::Kind kind, Compile compile) {
    using namespace nomos::topology;
    try {
        if(argc!=3 || _setmode(_fileno(stdout),_O_BINARY)==-1 || _isatty(_fileno(stdout)))
            throw std::runtime_error("Run NomosData buildRegionTopology");
        const std::filesystem::path root=argv[1];
        auto key=revision(root,kind);
        if(std::wstring(key.begin(),key.end())!=argv[2]) throw std::runtime_error("Topology input revision changed");
        Writer file;
        file.finish(key,compile(file,root));
        return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
