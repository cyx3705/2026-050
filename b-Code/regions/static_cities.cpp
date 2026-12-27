#include "topology_writer.hpp"
#include "nomos/json_reader.hpp"
#include "nomos/serialization.hpp"

namespace nomos::topology {
struct Bucket { Vec3 center; double radius; std::vector<U32> ids; };

Cities compileCities(Writer& file,const std::filesystem::path& path,bool minor){
    const auto src=readFileExact(path);
    std::vector<City> rows;
    std::map<U64,Bucket> cells;
    const auto add=[&](double lon,double lat,std::string_view raw){
        if(!std::isfinite(lon)||!std::isfinite(lat)||std::abs(lon)>180 || std::abs(lat)>90)
            throw std::runtime_error("Invalid city position");
        const double a=lon*kRad,b=lat*kRad;
        const int gx=int(std::floor((a+kPi)/(10*kRad))),gy=int(std::floor((b+kPi/2)/(10*kRad)));
        auto& bucket=cells[cellKey(gx,gy)];
        bucket.center=unitVec((gx*10.-175)*kRad,(gy*10.-85)*kRad);
        const auto dir=unitVec(a,b);
        auto angle=[](double dot){return std::acos(std::clamp(dot,-1.,1.));};
        bucket.radius=std::max(bucket.radius,angle(dotVec(bucket.center,dir))+angle(dotVec(dir,dir)));
        bucket.ids.push_back(U32(rows.size()));
        rows.push_back({dir,lon,lat,std::max(.25,std::cos(b)),file.append(raw.data(),raw.size())});
    };
    if(minor){
        std::string_view bytes=src;
        auto take=[&](auto& v){
            if(bytes.size()<sizeof(v))throw std::runtime_error("Truncated minor city");
            std::memcpy(&v,bytes.data(),sizeof(v));
            bytes.remove_prefix(sizeof(v));
        };
        U32 magic,version,count;
        take(magic);take(version);take(count);
        if(magic!=0x54434d4e || version!=1)throw std::runtime_error("Invalid NMCT");
        while(count--){
            float x,y;
            U32 pop;
            std::uint8_t flags,len;
            take(x);take(y);take(pop);take(flags);take(len);
            if(bytes.size()<len)throw std::runtime_error("Truncated city name");
            const double lon=x,lat=std::clamp(double(y),-kMaxLatDeg,kMaxLatDeg);
            std::string json="{\"name\":";
            appendJsonString(json,bytes.substr(0,len));
            bytes.remove_prefix(len);
            char buf[192];
            const int n=std::snprintf(buf,sizeof buf,
                ",\"lon\":%.4f,\"lat\":%.4f,\"x\":%.2f,\"y\":%.2f,\"pop\":%u,\"minor\":true}",
                lon,lat,kEarthRadius*(lon*kRad),mercatorY(lat*kRad),pop);
            if(n<0 || size_t(n)>=sizeof buf)throw std::runtime_error("Invalid city");
            add(lon,lat,json+buf);
        }
        if(!bytes.empty())throw std::runtime_error("Trailing NMCT data");
    }else{
        JsonReader sc(src);
        sc.object([&](const std::string& key){
            if(key!="cities"){sc.skipValue();return;}
            sc.array([&]{
                const char* start=sc.ptr();
                double lon=NAN,lat=NAN;
                sc.object([&](const std::string& k){
                    if(k=="lon")lon=sc.parseDouble();
                    else if(k=="lat")lat=sc.parseDouble();
                    else sc.skipValue();
                });
                add(lon,lat,{start,size_t(sc.ptr()-start)});
            });
        });
        if(!sc.atEnd())throw std::runtime_error("Trailing city data");
    }
    std::vector<Cell> index;
    for(const auto& [key,b]:cells)index.push_back({b.center,b.radius,file.append(b.ids)});
    return {file.append(rows),file.append(index)};
}
Range cityIndex(Writer& file,const std::filesystem::path& root){
    const auto dir=root/L"城市场";
    CityIndex idx{compileCities(file,dir/"global-cities.json",false),
                  compileCities(file,dir/"minor-cities.bin",true)};
    return file.append(&idx,1);
}
}
int wmain(int argc,wchar_t** argv) {
    using namespace nomos::topology;
    return writeProduct(argc,argv,Kind::Cities,cityIndex);
}
