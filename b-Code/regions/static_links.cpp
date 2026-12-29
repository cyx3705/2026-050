// DATA-DISPLAY-001. Match incidence once, on full precision source pages.
// This compiler never chooses an owner, date or tier.
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <unordered_map>
#include <fcntl.h>
#include <io.h>
using U32=uint32_t;
using U64=uint64_t;
struct Line {double x,y,u,v;};
struct XY {float x,y;};
template<typename T> void read(T* p,size_t n){
    if(fread(p,sizeof(T),n,stdin)!=n)throw std::runtime_error("Truncated links input");
}
U32 word(){U32 n;read(&n,1);return n;}
struct Index {
    std::vector<Line> rows;
    std::vector<U32> refs,next;
    // Store each source row once. Collision candidates are checked using the
    // original doubles. Append references in batches without per-edge heaps.
    struct Extra { U32 tag,prev; };
    std::vector<U32> heads,more;
    std::vector<Extra> extra;
    U32 mask=0;
    static constexpr int width=512;
    static int cell(double x){return int(std::floor(x/width));}
    U32 key(int x,int y)const{return (U32(x)*73856093u ^ U32(y)*19349663u)&mask;}
    void add(U32 i,U32 tag){
        if(refs[i]==UINT32_MAX){refs[i]=tag;return;}
        if(refs[i]==tag||(more[i]&&extra[more[i]-1].tag==tag))return;
        extra.push_back({tag,more[i]});
        more[i]=U32(extra.size());
    }
    void face(U32 n,bool shape){
        std::vector<U32> data(n);
        read(data.data(),n);
        const size_t h=9+6ULL*data.at(8);
        const U32 count=data.at(h),size=data.at(h+1);
        if(h+2+count+2ULL*size!=n)throw std::runtime_error("Invalid rings");
        auto lengths=data.data()+h+2;
        auto xy=reinterpret_cast<const XY*>(lengths+count);
        if(shape){
            const U32 tag=word();
            U32 start=0;
            for(U32 i=0;i<count;++i){
                const U32 end=start+lengths[i];
                if(end<=start||end>size)throw std::runtime_error("Invalid point projection");
                XY a=xy[end-1];
                for(U32 j=start;j<end;++j){
                    XY b=xy[j];
                    const double eps=std::max({1.f,std::abs(a.x),std::abs(a.y),std::abs(b.x),std::abs(b.y)})*FLT_EPSILON;
                    mark({a.x,a.y,b.x,b.y},tag,eps);
                    a=b;
                }
                start=end;
            }
            if(start!=size)throw std::runtime_error("Incomplete point projection");
            return;
        }
        for(U32 m=word();m;--m){
            const U32 tag=word(),at=word(),len=word();
            U32 base=0,j=0;
            while(j<count&&at-base>=lengths[j])base+=lengths[j++];
            if(j==count||lengths[j]<3||base+lengths[j]>size)throw std::runtime_error("Invalid ring");
            const auto ring=xy+base;
            U32 length=lengths[j];
            if(ring[0].x==ring[length-1].x&&ring[0].y==ring[length-1].y)--length;
            U32 v=at-base;
            if(!len||len>length||v>=length)throw std::runtime_error("Invalid arc");
            auto prev=ring[v];
            for(U32 t=0;t<len;++t){
                if(++v==length)v=0;
                auto q=ring[v];
                double eps=std::max({1.f,std::abs(prev.x),std::abs(prev.y),std::abs(q.x),std::abs(q.y)})*FLT_EPSILON;
                mark({prev.x,prev.y,q.x,q.y},tag,eps);
                prev=q;
            }
        }
    }
    void run(){
        std::vector<U32> ends(word());
        read(ends.data(),ends.size());
        const U32 total=ends.back();
        rows.resize(total);refs.resize(total,UINT32_MAX);next.resize(total);
        read(rows.data(),total);
        U32 buckets=1024;
        while(buckets<total&&buckets<(1u<<26))buckets*=2;
        heads.resize(buckets);mask=buckets-1;more.resize(total);
        for(U32 i=0;i<total;++i){
            const auto& a=rows[i];
            auto& h=heads[key(cell((a.x+a.u)*.5),cell((a.y+a.v)*.5))];
            next[i]=h;h=i+1;
        }
        for(U32 n=word();n;n=word())face(n,true);
        for(U32 n=word();n;n=word())face(n,false);
        U32 start=0;
        for(auto end:ends){
            std::vector<U32> out;
            size_t run=0;
            for(U32 i=start;i<end;++i){
                if(i>start&&refs[i]==refs[i-1]&&!more[i]&&out[run+1]<2){
                    out[run]=i-start+1;continue;
                }
                run=out.size();
                out.push_back(i-start+1);
                out.push_back(refs[i]!=UINT32_MAX);
                if(refs[i]!=UINT32_MAX)out.push_back(refs[i]);
                for(U32 k=more[i];k;k=extra[k-1].prev)out.push_back(extra[k-1].tag);
                out[run+1]=U32(out.size()-run-2);
                if(more[i])std::reverse(out.begin()+run+3,out.end());
            }
            U32 size=U32(out.size());
            fwrite(&size,4,1,stdout);
            fwrite(out.data(),4,size,stdout);
            start=end;
        }
    }
    void mark(Line b,U32 tag,double tolerance){
        const double dx=b.u-b.x,dy=b.v-b.y,len2=dx*dx+dy*dy;
        if(!len2)return;
        const int left=cell(std::min(b.x,b.u)-tolerance),right=cell(std::max(b.x,b.u)+tolerance);
        const int low=cell(std::min(b.y,b.v)-tolerance),high=cell(std::max(b.y,b.v)+tolerance);
        // Bound the cell walk even for long diagonal references.
        const double len=std::sqrt(len2);
        for(int x=left;x<=right;++x){
            int first=low,last=high;
            if(dx&&high-low>2){
                double a=b.y+(double(width)*x-tolerance-b.x)*dy/dx,c=b.y+(double(width)*(x+1)+tolerance-b.x)*dy/dx;
                first=std::max(first,cell(std::min(a,c)-tolerance));
                last=std::min(last,cell(std::max(a,c)+tolerance));
            }
            for(int y=first;y<=last;++y){
                for(U32 h=heads[key(x,y)];h;h=next[h-1]){
                    const auto& a=rows[h-1];

                    if(refs[h-1]==tag)continue;
                    // Incidence addresses use the ring writer's Float32 grid.
                    // A short oblique edge may rotate substantially on that
                    // grid, so test identical vertices before interval overlap.
                    if(
                       ((float(a.x)==b.x&&float(a.y)==b.y&&float(a.u)==b.u&&float(a.v)==b.v)||
                        (float(a.x)==b.u&&float(a.y)==b.v&&float(a.u)==b.x&&float(a.v)==b.y))){
                        add(h-1,tag);
                        continue;
                    }
                    const double mx=(a.x+a.u)*.5-b.x,my=(a.y+a.v)*.5-b.y;
                    const double along=dx*mx+dy*my;
                    if(along< -len*tolerance||along>len2+len*tolerance||
                       std::abs(mx*dy-my*dx)>len*tolerance)continue;
                    // A crossing or an end contact carries no side information.
                    const double ux=a.u-a.x,uy=a.v-a.y;
                    const double dot=std::abs(ux*dx+uy*dy);
                    if(!dot||std::abs(ux*dy-uy*dx)>std::min(dot*.1,2*tolerance*(len+std::sqrt(ux*ux+uy*uy))))continue;
                    if(along+dot*.5<=0||along-dot*.5>=len2)continue;
                    add(h-1,tag);
                }
            }
        }
    }
};


int main(){
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
    try{Index{}.run();return fflush(stdout);}
    catch(const std::exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
}
