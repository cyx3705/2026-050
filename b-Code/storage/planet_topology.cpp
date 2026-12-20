// DATA-080: streaming filter for the pinned, type-sorted OSM Planet PBF.
// Python supplies verified frame boundaries and zlib decompression.  Keep
// node IDs until all coastline/administrative junctions have been found.
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <string_view>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using U=uint64_t;
using I=int64_t;
struct Buf {
    const unsigned char *p=nullptr,*end=nullptr;
    bool more()const{return p!=end;}
    U value(){
        U r=0;
        for(int s=0;s<64 && p!=end;s+=7){
            unsigned char c=*p++; r|=U(c&127)<<s;
            if(c<128)return r;
        }
        throw std::runtime_error("varint");
    }
    I delta(){U v=value();return I(v>>1)^-I(v&1);}
    Buf take(U n){
        if(n>U(end-p))throw std::runtime_error("size");
        auto a=p;p+=n;return {a,p};
    }
    Buf bytes(){return take(value());}
    void skip(U tag){
        switch(tag&7){
        case 0:value();break;
        case 1:take(8);break;
        case 2:bytes();break;
        case 5:take(4);break;
        default:throw std::runtime_error("wire type");
        }
    }
};
struct Bits {
    std::vector<U> bit;
    void add(U n){
        if(n>U(1)<<35)throw std::runtime_error("id");
        if((n>>6)>=bit.size())bit.resize((n>>6)+1);
        bit[n>>6]|=U(1)<<(n&63);
    }
    bool has(U n)const{return n/64<bit.size()&&((bit[n>>6]>>(n&63))&1);}
};
Bits ways,nodes;
API int mark(const U* ids,size_t n,int mode){
    try{
        auto& bits=mode?nodes:ways;
        if(n)bits.bit.reserve((*std::max_element(ids,ids+n)>>6)+1);
        for(size_t i=0;i<n;i++)bits.add(ids[i]);
        return 0;
    }catch(...){return -1;}
}
struct Table {
    U coast=UINT64_MAX,natural=UINT64_MAX;
    void load(Buf b){
        U i=0;
        while(b.more()){
            if(b.value()!=10)throw std::runtime_error("table");
            auto str=b.bytes();
            std::string_view v(reinterpret_cast<const char*>(str.p),str.end-str.p);
            if(v=="coastline")coast=i;
            else if(v=="natural")natural=i;
            ++i;
        }
    }
};
using Output=std::vector<U>;
void way(Buf b,const Table& t,Output& out){
    U id=0;
    Buf keys,vals,refs;
    while(b.more()){
        U f=b.value();
        if(f==8){
            id=b.value();
            if(t.coast==UINT64_MAX&&!ways.has(id))return;
        }else if(f==18)keys=b.bytes();
        else if(f==26)vals=b.bytes();
        else if(f==66)refs=b.bytes();
        else b.skip(f);
    }
    bool coast=false;
    if(t.coast!=UINT64_MAX)while(keys.more()){
        U k=keys.value(),v=vals.value();
        if(k==t.natural&&v==t.coast){coast=true;break;}
    }
    if(!coast&&!ways.has(id))return;
    const size_t start=out.size();
    out.push_back(id);out.push_back(0);
    I cur=0;
    while(refs.more())out.push_back(cur+=refs.delta());
    out[start+1]=(out.size()-start-2)*2+coast;
}
void dense(Buf b,Output& out){
    Buf ids,ys,xs;
    while(b.more()){
        U f=b.value();
        if(f==10)ids=b.bytes();
        else if(f==66)ys=b.bytes();
        else if(f==74)xs=b.bytes();
        else b.skip(f);
    }
    I n=0,x=0,y=0;
    while(ids.more()){
        n+=ids.delta();x+=xs.delta();y+=ys.delta();
        if(nodes.has(n)){
            out.push_back(n);
            out.push_back(U(uint32_t(x))|(U(uint32_t(y))<<32));
        }
    }
    if(xs.more()||ys.more())throw std::runtime_error("nodes");
}
thread_local Output result;
API I extract(const unsigned char* data,size_t n,const U** output,int wantNodes){
    try{
        result.clear();
        Buf b{data,data+n};
        Table t;
        while(b.more()){
            U f=b.value();
            if(f==10){auto tbl=b.bytes();if(!wantNodes)t.load(tbl);}
            else if(f==18){
                auto group=b.bytes();
                while(group.more()){
                    U g=group.value();
                    if(g==26&&!wantNodes)way(group.bytes(),t,result);
                    else if(g==18&&wantNodes)dense(group.bytes(),result);
                    else throw std::runtime_error("unexpected primitive");
                }
            }else if(f==152||f==160){
                if(b.value()!=0)throw std::runtime_error("offset");
            }else if(f==136){
                if(b.value()!=100)throw std::runtime_error("granularity");
            }else b.skip(f);
        }
        *output=result.data();
        return I(result.size()*8);
    }catch(...){return -1;}
}

#include <unordered_map>
#include <cmath>

// Offline vector geometry only. A bucket indexes the unmodified directed
// edges overlapping its box. Its parity is evaluated at a single anchor.
namespace {
struct Edge {double x,y,u,v;};
constexpr double step=5000.0;
int cell(double v){return int(std::floor(v/step));}
U key(int x,int y){return U(uint32_t(y))<<32 | uint32_t(x);}
struct Network {
    const Edge* edges;
    std::unordered_map<U,std::vector<uint32_t>> boxes;
    std::unordered_map<int,std::vector<double>> rows;
    explicit Network(const Edge* p,size_t n):edges(p){
        for(size_t i=0;i<n;i++){
            auto [x,y,u,v]=p[i];
            for(int r=cell(std::min(y,v));r<=cell(std::max(y,v));r++){
                double h=(r+.613)*step;
                if((y>h)!=(v>h))rows[r].push_back(x+(u-x)*(h-y)/(v-y));
                for(int c=cell(std::min(x,u));c<=cell(std::max(x,u));c++)
                    boxes[key(c,r)].push_back(uint32_t(i));
            }
        }
        for(auto& kv:rows)std::sort(kv.second.begin(),kv.second.end());
    }
    bool inside(double x,double y)const{
        int c=cell(x),r=cell(y);
        double ax=(c+.371)*step,ay=(r+.613)*step;
        auto row=rows.find(r);
        bool in=false;
        if(row!=rows.end()){
            auto& xs=row->second;
            in=(std::lower_bound(xs.begin(),xs.end(),ax)-xs.begin())%2;
        }
        auto found=boxes.find(key(c,r));
        if(found==boxes.end())return in;
        // Ray from anchor to point. Half-open endpoint convention.
        double dx=x-ax,dy=y-ay;
        for(auto id:found->second){
            auto [a,b,d,f]=edges[id];
            a-=ax;b-=ay;d-=ax;f-=ay;
            double l=dx*b-dy*a,h=dx*f-dy*d;
            if((l>0)!=(h>0)){
                double t=(a*f-b*d)/(h-l);
                if(t>0 && t<=1)in=!in;
            }
        }
        return in;
    }
    template<class F> bool visit(const Edge& q,double margin,F hit)const{
        double x=std::min(q.x,q.u)-margin,u=std::max(q.x,q.u)+margin;
        double y=std::min(q.y,q.v)-margin,v=std::max(q.y,q.v)+margin;
        for(int r=cell(y);r<=cell(v);r++)for(int c=cell(x);c<=cell(u);c++){
            auto found=boxes.find(key(c,r));
            if(found==boxes.end())continue;
            for(auto id:found->second){
                auto [a,b,d,f]=edges[id];
                if(std::max(a,d)>=x && std::min(a,d)<=u && std::max(b,f)>=y && std::min(b,f)<=v && hit(id))
                    return true;
            }
        }
        return false;
    }
};
}
API Network* network(const Edge* edges,size_t n){
    try{return new Network(edges,n);}catch(...){return nullptr;}
}
API void release_network(Network* net){delete net;}
API void classify(const Network* net,const Edge* lines,size_t n,unsigned char* flags){
    for(size_t i=0;i<n;i++){
        auto p=lines[i];
        bool wet=!net->inside((p.x+p.u)*.5,(p.y+p.v)*.5);
        flags[i]=wet?3:net->visit(p,4500.,[](uint32_t){return true;})?1:0;
    }
}
API void select_shores(const Network* net,const Edge* lines,size_t n,double reach,unsigned char* flags){
    for(size_t i=0;i<n;i++)net->visit(lines[i],reach,[=](uint32_t id){flags[id]=1;return false;});
}

// DATA-083. Distance is measured against the original segments, never a
// vertex-only approximation. Stop as soon as a whole search radius suffices.
static double shoreDistance(const Network& net,double x,double y,double band){
    for(double radius:{400.,2000.,band}){
        double best=radius*radius;
        net.visit({x,y,x,y},radius,[&](uint32_t id){
            auto [a,b,c,d]=net.edges[id];
            double dx=c-a,dy=d-b,l2=dx*dx+dy*dy;
            double t=l2?std::clamp(((x-a)*dx+(y-b)*dy)/l2,0.,1.):0.;
            double u=x-a-t*dx,v=y-b-t*dy;
            best=std::min(best,u*u+v*v);
            return best<1e-14;
        });
        if(best<radius*radius)return std::sqrt(best);
    }
    return band+1.;
}

// Return only dry intervals of each source edge. Contacts are endpoints of
// the historical line, so the OSM exterior and modern pages remain immutable.
API size_t historic_parts(const Network* net,const Edge* lines,size_t n,double band,
                          double* dst,size_t capacity){
    size_t count=0;
    std::vector<double> cuts;
    for(size_t i=0;i<n;i++){
        auto p=lines[i];
        const double dx=p.u-p.x,dy=p.v-p.y,len=std::hypot(dx,dy);
        if(!len)continue;
        cuts={0.,1.};
        auto hit=[&](uint32_t id){
            auto [a,b,c,d]=net->edges[id];
            double ex=c-a,ey=d-b,det=dx*ey-dy*ex;
            if(det){
                double t=((a-p.x)*ey-(b-p.y)*ex)/det;
                double u=((a-p.x)*dy-(b-p.y)*dx)/det;
                if(t>0. && t<1. && u>=0. && u<=1.)cuts.push_back(t);
            }
            return false;
        };
        int chunks=1+int(len/25000.);
        for(int k=0;k<chunks;k++){
            double a=double(k)/chunks,b=double(k+1)/chunks;
            net->visit({p.x+a*dx,p.y+a*dy,p.x+b*dx,p.y+b*dy},1.e-8,hit);
        }
        std::sort(cuts.begin(),cuts.end());
        for(size_t k=1;k<cuts.size();k++){
            double a=cuts[k-1],b=cuts[k],mid=(a+b)*.5;
            if((b-a)*len<1.e-6||!net->inside(p.x+mid*dx,p.y+mid*dy))continue;
            double l=a==0?shoreDistance(*net,p.x,p.y,band):0.;
            double r=b==1?shoreDistance(*net,p.u,p.v,band):0.;
            bool deep=std::max(l,r)>band;
            if(!deep && (b-a)*len+std::min(l,band)+std::min(r,band)>2*band){
                int steps=1+int((b-a)*len/(band*.4));
                for(int j=1;j<steps && !deep;j++){
                    double t=a+(b-a)*j/steps;
                    deep=shoreDistance(*net,p.x+t*dx,p.y+t*dy,band)>band;
                }
            }
            if(count<capacity){
                double* out=dst+count*8;
                out[0]=p.x+a*dx;out[1]=p.y+a*dy;
                out[2]=b==1?p.u:p.x+b*dx;out[3]=b==1?p.v:p.y+b*dy;
                out[4]=double(i);out[5]=l;out[6]=r;out[7]=deep;
            }
            count++;
        }
    }
    return count;
}

// DATA-084. Historical joins use an existing vertex of the exterior.
// A nearest point across water is ineligible even when it is closer.
static bool clearApproach(const Network& net,Edge q){
    double dx=q.u-q.x,dy=q.v-q.y;
    if(!net.inside(q.x+.5*dx,q.y+.5*dy))return false;
    return !net.visit(q,0.,[&](uint32_t id){
        auto [a,b,c,d]=net.edges[id];
        double ex=c-a,ey=d-b,det=dx*ey-dy*ex;
        if(!det)return false;
        double t=((a-q.x)*ey-(b-q.y)*ex)/det;
        double u=((a-q.x)*dy-(b-q.y)*dx)/det;
        return t>1.e-8 && t<1.-1.e-8 && u>=0 && u<=1;
    });
}
API void shore_targets(const Network* net,const Edge* lines,size_t n,double reach,double* out){
    for(size_t i=0;i<n;i++,out+=4){
        auto [ax,ay,x,y]=lines[i];
        double dx=x-ax,dy=y-ay,len=std::hypot(dx,dy);
        out[0]=x;out[1]=y;out[2]=out[3]=reach+1.;
        if(!len)continue;
        double best=reach*4.;
        auto point=[&](double a,double b){
            double u=a-x,v=b-y,d=std::hypot(u,v);
            if(d>reach || d>=best)return;
            if(d<1.e-6){best=0.;out[0]=a;out[1]=b;out[2]=0.;return;}
            double cos=(dx*u+dy*v)/(len*d);
            double score=d*(2.-cos);
            if(score>=best)return;
            if(d<500. && std::hypot(a-ax,b-ay)>1.e-4){
                if(!clearApproach(*net,{ax,ay,a,b}))return;
            }else if(cos<-.15 || (d>3000. && cos<.30) || !clearApproach(*net,{x,y,a,b}))return;
            best=score;out[0]=a;out[1]=b;out[2]=d;
        };
        for(double radius:{200.,1500.,reach}){
            net->visit({x,y,x,y},radius,[&](uint32_t id){
                auto [a,b,c,d]=net->edges[id];
                double ex=c-a,ey=d-b,l2=ex*ex+ey*ey;
                double t=l2?std::clamp(((x-a)*ex+(y-b)*ey)/l2,0.,1.):0.;
                out[3]=std::min(out[3],std::hypot(x-a-t*ex,y-b-t*ey));
                point(a,b);point(c,d);
                return !best;
            });
            if(best<=radius)break;
        }
    }
}
API void visible_paths(const Network* net,const Edge* lines,size_t n,unsigned char* result){
    for(size_t i=0;i<n;i++)result[i]=clearApproach(*net,lines[i]);
}

API size_t crossing_pairs(const Network* net,uint32_t* pairs,size_t capacity){
    size_t count=0;
    for(auto& kv:net->boxes){
        auto ids=kv.second;
        auto left=[&](uint32_t i){auto e=net->edges[i];return std::min(e.x,e.u);};
        std::sort(ids.begin(),ids.end(),[&](auto a,auto b){return left(a)<left(b);});
        auto side=[](Edge a,double x,double y){return (a.u-a.x)*(y-a.y)-(a.v-a.y)*(x-a.x);};
        for(size_t i=0;i<ids.size();++i){
            auto a=net->edges[ids[i]];
            for(size_t j=i+1;j<ids.size()&&left(ids[j])<=std::max(a.x,a.u);j++){
                auto b=net->edges[ids[j]];
                if(std::max(b.y,b.v)<std::min(a.y,a.v)||std::min(b.y,b.v)>std::max(a.y,a.v))continue;
                if(side(a,b.x,b.y)*side(a,b.u,b.v)>=0||side(b,a.x,a.y)*side(b,a.u,a.v)>=0)continue;
                if(count<capacity){
                    pairs[2*count]=std::min(ids[i],ids[j]);
                    pairs[2*count+1]=std::max(ids[i],ids[j]);
                }
                count++;
            }
        }
    }
    return count;
}
