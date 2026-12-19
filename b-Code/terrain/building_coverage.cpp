// DATA-065. Intersect the union of footprints with each cell. Positive winding
// combines overlaps once while subtracting only a courtyard's own building.
#include <polyclipping/clipper.hpp>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <array>
#include <memory>
#include <zlib.h>

using namespace std;
using namespace ClipperLib;
namespace fs = std::filesystem;
// 12 x 12 native samples per public grid cell. Keep the clip lattice integral.
constexpr int N=12, SIDE=256*N;
constexpr int64_t SCALE=1024, TILE=28125000*SCALE, CELL=TILE/SIDE, WORLD=128*TILE;
static_assert(CELL*SIDE==TILE);
constexpr double STEP=M_PI/(16384*N);
using Record = const int32_t*;

// Allocate only populated pages. One linked list per cell avoids millions of
// tiny heap allocations when a city spans most of an input tile.
struct Page {
    struct Ref {Record p; uint32_t next;};
    array<uint32_t,65536> head{};
    vector<Ref> refs;
    void add(int cell,Record record) {
        refs.push_back({record,head[cell]});
        head[cell]=refs.size();
    }
};

struct Tile {
    int64_t west, north;
    array<unique_ptr<Page>,N*N> pages;
    explicit Tile(int id):west((id%128-64)*TILE),north((32-id/128)*TILE) {}

    IntPoint point(Record p) const {
        int64_t x=p[0]*SCALE-west;
        if (x<-WORLD/2) x+=WORLD;
        if (x>WORLD/2) x-=WORLD;
        return {x,north-p[1]*SCALE};
    }

    void partition(Record p,Record end) {
        while (p<end) {
            auto record=p;
            int rings=*p++;
            if (rings<1) throw runtime_error("invalid ring count");
            int64_t x0=TILE,y0=TILE,x1=0,y1=0;
            for (int r=0;r<rings;++r) {
                if (p>=end || *p<3 || *p>(end-p-1)/2) throw runtime_error("invalid ring size");
                int n=*p++;
                for (int i=0;i<n;++i,p+=2) {
                    auto q=point(p);
                    x0=min<int64_t>(x0,q.X); x1=max<int64_t>(x1,q.X);
                    y0=min<int64_t>(y0,q.Y); y1=max<int64_t>(y1,q.Y);
                }
            }
            for (int y=max<int64_t>(0,y0/CELL);y<=min<int64_t>(SIDE-1,y1/CELL);++y)
                for (int x=max<int64_t>(0,x0/CELL);x<=min<int64_t>(SIDE-1,x1/CELL);++x) {
                    auto& page=pages[(y/256)*N+x/256];
                    if (!page) page=make_unique<Page>();
                    page->add((y%256)*256+x%256,record);
                }
        }
    }

    double coverage(const Page& page,uint32_t ref,int x,int y) const {
        if (!ref) return 0;
        Clipper c;
        Path ring;
        while (ref) {
            auto p=page.refs[ref-1].p;
            ref=page.refs[ref-1].next;
            int rings=*p++;
            for (int r=0;r<rings;++r) {
                ring.resize(*p++);
                for (auto& q:ring) {
                    q=point(p);
                    q.X-=x*CELL; q.Y-=y*CELL;
                    p+=2;
                }
                if (Orientation(ring)!=(r==0)) reverse(ring.begin(),ring.end());
                c.AddPath(ring,ptSubject,true);
            }
        }
        c.AddPath({{0,0},{CELL,0},{CELL,CELL},{0,CELL}},ptClip,true);
        Paths clipped;
        if (!c.Execute(ctIntersection,clipped,pftPositive,pftNonZero))
            throw runtime_error("polygon intersection failed");
        // Equal-area ordinate, normalised by this row's spherical area.
        double top=(north/CELL-y)*STEP;
        double span=2*sin(STEP/2)*cos(top-STEP/2);
        auto ordinate=[&](const IntPoint& p) {
            double a=p.Y*(STEP/(2*CELL));
            return 2*sin(a)*cos(top-a)/span;
        };
        double area=0;
        for (const auto& path:clipped) {
            auto prev=path.back();
            double a=ordinate(prev);
            for (const auto& q:path) {
                double b=ordinate(q);
                area+=(prev.X-q.X)*(a+b);
                prev=q; a=b;
            }
        }
        area/=2*CELL;
        if (!(area>=-1e-6 && area<=1.000001)) throw runtime_error("invalid coverage");
        return clamp(area,0.,1.);
    }
};

void raster(int id) {
    string src="tiles/"+to_string(id), dst="coverage/"+to_string(id);
    size_t bytes=fs::file_size(src);
    if (!bytes || bytes%4) throw runtime_error("invalid tile size");
    int fd=open(src.c_str(),O_RDONLY);
    auto data=static_cast<Record>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0));
    if (data==MAP_FAILED) throw runtime_error("cannot map tile");
    close(fd);
    Tile tile(id);
    tile.partition(data,data+bytes/4);
    vector<float> values(65536);
    vector<double> sums(65536);
    vector<unsigned char> compressed(compressBound(65536*sizeof(float)));
    string detail="detail/"+to_string(id);
    ofstream fine;
    fine.exceptions(ios::failbit|ios::badbit);
    fine.open(detail+".tmp",ios::binary);
    array<uint32_t,N*N> sizes{};
    fine.write(reinterpret_cast<const char*>(sizes.data()),sizeof(sizes));
    for (int k=0;k<N*N;++k) {
        if (!tile.pages[k]) continue;
        const auto& page=*tile.pages[k];
        bool nonzero=false;
        for (int j=0;j<256;++j) {
            const int y=k/N*256+j;
            const double north=tile.north/CELL;
            const double weight=sin(STEP/2)*cos((north-y-.5)*STEP)/
                (N*sin(N*STEP/2)*cos((north-(y/N+.5)*N)*STEP));
            for (int i=0;i<256;++i) {
                const int x=k%N*256+i,cell=j*256+i;
                const float v=tile.coverage(page,page.head[cell],x,y);
                values[cell]=v;
                if (v>0) {
                    nonzero=true;
                    sums[y/N*256+x/N]+=v*weight;
                }
            }
        }
        if (!nonzero) continue;
        uLongf length=compressed.size();
        if (compress2(compressed.data(),&length,reinterpret_cast<const Bytef*>(values.data()),
                      values.size()*sizeof(float),1)!=Z_OK) throw runtime_error("compression failed");
        sizes[k]=length;
        fine.write(reinterpret_cast<const char*>(compressed.data()),length);
    }
    fine.seekp(0);
    fine.write(reinterpret_cast<const char*>(sizes.data()),sizeof(sizes));
    fine.close();
    fs::rename(detail+".tmp",detail);
    copy(sums.begin(),sums.end(),values.begin());
    munmap(const_cast<int32_t*>(data),bytes);
    ofstream out;
    out.exceptions(ios::failbit|ios::badbit);
    out.open(dst+".tmp",ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
    out.close();
    fs::rename(dst+".tmp",dst);
}

int main() {
    fs::create_directory("coverage");
    fs::create_directory("detail");
    vector<pair<uintmax_t,int>> jobs;
    for (int i=0;i<8192;++i) {
        auto path="tiles/"+to_string(i);
        if (fs::exists(path) && (!fs::exists("coverage/"+to_string(i)) || !fs::exists("detail/"+to_string(i)))) jobs.emplace_back(fs::file_size(path),i);
    }
    sort(jobs.rbegin(),jobs.rend());
    atomic<int> failed{0},done{0};
    #pragma omp parallel for schedule(dynamic)
    for (size_t i=0;i<jobs.size();++i) {
        try {
            raster(jobs[i].second);
            if (++done%50==0) cerr<<"coverage "<<done<<"/"<<jobs.size()<<endl;
        } catch (const exception& e) {
            cerr<<"tile "<<jobs[i].second<<": "<<e.what()<<endl;
            ++failed;
        }
    }
    return failed ? 1 : 0;
}
