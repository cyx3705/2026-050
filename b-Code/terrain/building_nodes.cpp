// DATA-065. Build a disk-backed, node-id-addressed coordinate array for Planet.
// Input is a current snapshot sorted by type and id. Missing ids remain invalid.
#include <osmium/io/pbf_input.hpp>
#include <osmium/osm/node.hpp>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("expected snapshot.osm.pbf and index path");
    osmium::io::Reader reader{osmium::io::File{argv[1], "pbf"}, osmium::osm_entity_bits::node | osmium::osm_entity_bits::way,
                              osmium::io::read_meta::no};
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[2], std::ios::binary);
    std::vector<osmium::Location> buffer(1 << 20);
    uint64_t next = 0, count = 0;
    auto flush = [&](size_t n) {
        out.write(reinterpret_cast<const char*>(buffer.data()), n * sizeof(buffer[0]));
    };
    bool done = false;
    while (!done) {
        auto block = reader.read();
        if (!block) break;
        for (const auto& item : block) {
            if (item.type() == osmium::item_type::way) { done = true; break; }
            const auto& node = static_cast<const osmium::Node&>(item);
            if (node.id() < 1 || node.positive_id() < next || !node.location().valid())
                throw std::runtime_error("invalid node or unsorted input");
            do {
                buffer[next % buffer.size()] = next == node.positive_id() ? node.location() : osmium::Location{};
                if (++next % buffer.size() == 0) flush(buffer.size());
            } while (next <= node.positive_id());
            if (++count % 100000000 == 0) std::cerr << "nodes " << count << " id " << next-1 << '\n';
        }
    }
    reader.close();
    if (!count || !done) throw std::runtime_error("snapshot requires nodes and ways");
    flush(next % buffer.size());
    out.close();
    std::cout << "indexed " << count << " nodes through " << next-1 << std::endl;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
