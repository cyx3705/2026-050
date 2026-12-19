// DATA-065. Partition closed footprints by native tile, retaining holes.
// Only temporary local scratch files contain coordinates. No geometry is published.
#include <osmium/area/assembler.hpp>
#include <osmium/area/multipolygon_manager.hpp>
#include <osmium/io/pbf_input.hpp>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <vector>
#include <cmath>

using namespace std;
using Location = osmium::Location;
static_assert(sizeof(Location)==8);

bool building(const osmium::TagList& tags) {
    const auto* value = tags["building"];
    return value && *value && strcmp(value,"no") && !tags.has_tag("area","no");
}

// File records consist of #rings, then (#points, XY pairs) for each ring.
// Coordinates use the original 1e-7 degree integers, without repeated closure.
struct Tiles {
    vector<int32_t> buffer[8192], record;
    int64_t west, east, origin;
    int32_t north, south;
    uint64_t written = 0, rejected = 0;

    void begin(Location p) {
        origin = west = east = p.x();
        north = south = p.y();
        record.assign(1,0);
    }
    template<class Ring> void ring(const Ring& nodes) {
        ++record[0];
        record.push_back(nodes.size()-1);
        for (size_t i=0; i+1<nodes.size(); ++i) {
            auto p = nodes[i].location();
            int64_t x = p.x();
            if (x-origin > 1800000000) x -= 3600000000LL;
            if (x-origin < -1800000000) x += 3600000000LL;
            west = min(west,x); east = max(east,x);
            south = min(south,p.y()); north = max(north,p.y());
            record.push_back(p.x()); record.push_back(p.y());
        }
    }
    void flush(int id) {
        auto& b = buffer[id];
        if (b.empty()) return;
        ofstream out;
        out.exceptions(ios::failbit|ios::badbit);
        out.open("tiles/"+to_string(id),ios::app|ios::binary);
        out.write(reinterpret_cast<const char*>(b.data()),b.size()*4);
        out.close();
        b.clear();
    }
    void save() {
        if (west==east || south==north || east-west>28125000 || north-south>28125000) {
            ++rejected;
            return;
        }
        ++written;
        for (int y=(900000000-north)/28125000;y<=min(63,(900000000-south)/28125000);++y) {
            for (int x=floor((west+1800000000)/28125000.); x<=floor((east+1800000000)/28125000.);++x) {
                int id = 128*y + (x+128)%128;
                auto& b = buffer[id];
                b.insert(b.end(),record.begin(),record.end());
                if (b.size()>=16384) flush(id);
            }
        }
    }
};

int main(int argc,char** argv) try {
    if (argc!=3) throw runtime_error("expected nodes index and relations.osm.pbf");
    const size_t bytes = filesystem::file_size(argv[1]);
    int fd = open(argv[1],O_RDONLY);
    auto* coords = static_cast<Location*>(mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0));
    if (coords==MAP_FAILED) throw runtime_error("cannot map node index");
    madvise(coords,bytes,MADV_RANDOM);
    // Recent OSM imports tend to allocate nearby node ids. Read heavily used
    // ranges sequentially instead of taking a disk fault for every 4 KiB page.
    constexpr size_t page=1<<20;
    vector<int> hits(bytes/page+1), last(hits.size(),-16);
    int round=0;
    if (!filesystem::create_directory("tiles")) throw runtime_error("tiles already exist");
    Tiles tiles;
    osmium::area::Assembler::config_type config;
    config.create_empty_areas = false;
    config.create_way_polygons = false;
    osmium::area::MultipolygonManager<osmium::area::Assembler> manager{config};
    vector<bool> members, outer;
    uint64_t relations=0, assembled=0, ways=0, selected=0, missing=0;
    osmium::io::Reader rels{argv[2],osmium::osm_entity_bits::relation,osmium::io::read_meta::no};
    while (auto b=rels.read()) for (const auto& r:b.select<osmium::Relation>()) {
        if (!building(r.tags()) || !r.tags().has_tag("type","multipolygon")) continue;
        manager.relation(r);
        ++relations;
        for (const auto& m:r.members()) if (m.type()==osmium::item_type::way) {
            auto id = m.positive_ref();
            if (id>=members.size()) {
                members.resize(id+1000000);
                outer.resize(members.size());
            }
            members[id]=true;
            if (strcmp(m.role(),"inner")) outer[id]=true;
        }
    }
    rels.close();
    manager.prepare_for_lookup();
    cerr<<"building relations "<<relations<<endl;
    auto& handler=manager.handler([&](osmium::memory::Buffer&& b) {
        for (const auto& area:b.select<osmium::Area>()) if (!area.from_way()) {
            ++assembled;
            for (const auto& shell:area.outer_rings()) {
                tiles.begin(shell.front().location());
                tiles.ring(shell);
                for (const auto& hole:area.inner_rings(shell)) tiles.ring(hole);
                tiles.save();
            }
        }
    });
    osmium::io::Reader reader{osmium::io::File{"-","pbf"},osmium::osm_entity_bits::way,osmium::io::read_meta::no};
    while (!reader.eof()) {
        // Resolve scattered references concurrently, preserving OSM order for the assembler.
        vector<osmium::memory::Buffer> batch;
        while (batch.size()<24) {
            auto block=reader.read();
            if (!block) break;
            batch.push_back(move(block));
        }
        if (batch.empty()) break;
        ++round;
        fill(hits.begin(),hits.end(),0);
        vector<size_t> warm;
        for (auto& b:batch) {
            size_t sample=0;
            for (auto& w:b.select<osmium::Way>()) {
                if (++sample%16 || w.nodes().empty()) continue;
                auto i=w.nodes().front().positive_ref()/(page/sizeof(Location));
                if (i<hits.size() && ++hits[i]==8 && round-last[i]>8) {
                    warm.push_back(i);
                    last[i]=round;
                }
            }
        }
        sort(warm.begin(),warm.end());
        #pragma omp parallel for schedule(dynamic)
        for (size_t i=0;i<warm.size();++i) {
            static thread_local vector<char> read_ahead(page);
            (void)!pread(fd,read_ahead.data(),page,warm[i]*page);
        }
        vector<vector<osmium::Way*>> keep(batch.size());
        #pragma omp parallel for schedule(dynamic) reduction(+:ways,missing)
        for (size_t i=0;i<batch.size();++i) {
            for (auto& w:batch[i].select<osmium::Way>()) {
                ++ways;
                const auto id=w.positive_id();
                if (!(id<members.size() && members[id]) &&
                    !(building(w.tags()) && w.nodes().size()>=4 && w.is_closed())) continue;
                bool valid=true;
                for (auto& n:w.nodes()) {
                    auto ref=n.positive_ref();
                    if (ref>=bytes/sizeof(Location) || !coords[ref].valid()) {valid=false; break;}
                    n.set_location(coords[ref]);
                }
                if (valid) keep[i].push_back(&w);
                else ++missing;
            }
        }
        for (const auto& block:keep) for (auto* w:block) {
            auto id=w->positive_id();
            if (id<members.size() && members[id]) {
                handler.way(*w);
                if (outer[id] || !building(w->tags()) || w->nodes().size()<4 || !w->is_closed()) continue;
            }
            tiles.begin(w->nodes().front().location());
            tiles.ring(w->nodes());
            tiles.save();
            if (++selected%10000000==0) cerr<<"ways "<<ways<<" footprints "<<selected<<" missing "<<missing<<endl;
        }
    }
    reader.close();
    close(fd);
    manager.flush_output();
    for (int id=0;id<8192;++id) tiles.flush(id);
    cout<<"{\"ways\":"<<ways<<",\"simple\":"<<selected<<",\"multipolygons\":"<<relations
        <<",\"assembled\":"<<assembled<<",\"missingNodes\":"<<missing<<",\"rejected\":"<<tiles.rejected
        <<",\"footprints\":"<<tiles.written<<"}"<<endl;
    if (missing || !tiles.written) throw runtime_error("missing node references or empty input");
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
