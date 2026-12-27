#pragma once
#include "nomos/topology_reader.hpp"
#include <unordered_map>
#include <unordered_set>
#include "source_cursor.hpp"
#include "nomos/json_reader.hpp"
#include <sstream>

namespace nomos::region {
// DATA-020. Match a whole disconnected component, never crop a polygon or its holes.
struct TerritoryCatalog {
    struct Part { std::string code; BBox box; };
    std::unordered_map<std::string, std::vector<Part>> splits;

    explicit TerritoryCatalog(const std::filesystem::path& root) {
        const auto path = pointLineDirectory(root) / "overseas.tsv";
        std::istringstream file(readFileExact(path));
        if (!file) throw std::runtime_error("Cannot read territory catalog");
        auto x = [](double lon) { return kEarthRadius * lon * kPi / 180; };
        auto y = [](double lat) { return mercatorY(lat * kRad); };
        std::string line, source, code, parent, name;
        while (std::getline(file, line)) {
            if (line.empty() || line.front() == '#') continue;
            double w, s, e, n;
            std::istringstream record(line);
            if (!(record >> source >> code >> parent >> w >> s >> e >> n >> name)
                || code.size() != 3 || !(w < e && s < n)) throw std::runtime_error("Invalid territory record");
            BBox box{x(w),y(s),x(e),y(n)};
            double lon, lat;
            if (!(record >> lon >> lat) && source != code) splits[source].push_back({code,box});
        }
    }
    const std::string& owner(const std::string& iso, const BBox& box) const {
        const auto it = splits.find(iso);
        if (it != splits.end()) for (const auto& part : it->second) {
            const auto& b = part.box;
            if (box.x0 >= b.x0 - 1 && box.x1 <= b.x1 + 1 && box.y0 >= b.y0 - 1 && box.y1 <= b.y1 + 1)
                return part.code;
        }
        return iso;
    }
};

struct CountryDirectory {
    TerritoryCatalog territories;
    std::map<std::string,std::string> codes, names;
    explicit CountryDirectory(const std::filesystem::path& root);
};

CountryDirectory::CountryDirectory(const std::filesystem::path& root) : territories(root) {
    const auto bytes = readFileExact(root / L"政权归属场" / "points.json");
    JsonReader reader(bytes);
    reader.object([&](const std::string& key) {
        if (key == "codes") reader.object([&](const std::string& iso) {
            codes.emplace(iso, reader.parseString());
        });
        else if (key == "polities") reader.array([&] {
            std::string id, name;
            reader.object([&](const std::string& field) {
                if (field == "id") id = reader.parseString();
                else if (field == "modernName") name = reader.parseString();
                else reader.skipValue();
            });
            if (!name.empty()) names.emplace(id, name);
        });
        else reader.skipValue();
    });
    if (!reader.atEnd() || codes.empty() || names.empty()) throw std::runtime_error("Missing modern polity names");
}


struct SourcePart { BBox box; std::vector<topology::Range> rings; };
struct SourceUnit {
    std::string iso;
    BBox box;
    std::array<std::vector<SourcePart>,3> levels;
};

struct SourceWorld {
    using U32=topology::U32;
    CountryDirectory labels;
    topology::File raw;
    std::vector<SourceUnit> entries;
    std::map<std::string,size_t> ids;

    explicit SourceWorld(const std::filesystem::path& root,bool allLevels)
        :labels(root),raw(pointLineDirectory(root)/"units.bin") {
        std::istringstream rows(readFileExact(pointLineDirectory(root)/"units.idx"));
        int tier;
        std::string iso;
        uint64_t pos;
        U32 size;
        while(rows>>tier>>iso>>pos>>size){
            if(tier<0 || tier>2 || iso.size()!=3)throw std::runtime_error("Invalid unit identity");
            if(tier && !allLevels)continue;
            if(size<44 || size>256u*1024*1024)throw std::runtime_error("Invalid point unit range");
            BinCursor cur(raw.text({pos,size}));
            const BBox box{cur.f64(),cur.f64(),cur.f64(),cur.f64()};
            if(!tier){
                if(!ids.emplace(iso,entries.size()).second)throw std::runtime_error("Duplicate country");
                entries.push_back({iso,box,{}});
            }
            auto& parts=entries.at(ids.at(iso)).levels[tier];
            struct SourceComponent { BBox bbox; std::uint32_t first, count; };
            std::vector<SourceComponent> components(cur.count(24));
            for(auto& c:components){
                c.bbox={cur.f32(),cur.f32(),cur.f32(),cur.f32()};
                c.first=cur.u32();c.count=cur.u32();
            }
            const auto count=cur.count(4),total=cur.u32();
            if(cur.remaining()!=size_t(count)*4+size_t(total)*8)throw std::runtime_error("Invalid point layout");
            std::vector<topology::Range> rings;
            auto offset=pos+size-8ULL*total;
            for(U32 i=0;i<count;++i){
                const auto n=cur.u32();
                if(n<3 || 8ULL*n>pos+size-offset)throw std::runtime_error("Invalid ring length");
                rings.push_back({offset,n});
                offset+=8ULL*n;
            }
            if(offset!=pos+size)throw std::runtime_error("Truncated point rings");
            size_t next=0;
            for(const auto& c:components){
                if(!c.count || (!tier && c.first!=next) || size_t(c.first)+c.count>count)
                    throw std::runtime_error("Invalid component");
                auto begin=rings.begin()+c.first;
                parts.push_back({c.bbox,{begin,begin+c.count}});
                next+=c.count;
            }
            if(!tier && next!=count)throw std::runtime_error("Incomplete country");
        }
        if(!rows.eof() || entries.empty())throw std::runtime_error("Malformed point index");
        // Remove all split sources first. An island can only be transferred once.
        const auto& rules=labels.territories;
        std::vector<std::pair<std::string,std::vector<SourcePart>>> split;
        for(auto& unit:entries){
            auto& parts=unit.levels[0];
            if(!rules.splits.count(unit.iso) || std::none_of(parts.begin(),parts.end(),
                [&](const auto& p){return rules.owner(unit.iso,p.box)!=unit.iso;}))continue;
            split.emplace_back(unit.iso,std::move(parts));
            parts.clear();
            unit.box={};
        }
        for(auto& [source,parts]:split)for(auto& p:parts){
            auto& dst=entries.at(ids.at(rules.owner(source,p.box)));
            dst.box.includeBox(p.box);
            dst.levels[0].push_back(std::move(p));
        }
        for(const auto& u:entries)if(u.levels[0].empty())throw std::runtime_error("Empty country");
    }

    std::vector<CountryGeometry> countries() const {
        std::vector<CountryGeometry> result;
        for(const auto& entry:entries){
            auto& unit=result.emplace_back();
            unit.iso=entry.iso;
            unit.bbox=entry.box;
            for(const auto& p:entry.levels[0]){
                unit.components.push_back({p.box,U32(unit.rings.size()),U32(p.rings.size())});
                for(auto r:p.rings){
                    auto& ring=unit.rings.emplace_back();
                    ring.reserve(r.count);
                    for(auto xy:raw.read<topology::XY>(r))ring.push_back({xy.x,xy.y});
                }
            }
        }
        return result;
    }
};
} // namespace nomos::region
