// DATA-078 offline planar topology. Coordinates are never snapped to a grid.
// The Python driver supplies checked unpacked pages and GEOS intersection points.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
using namespace std;
using Id=uint32_t;
constexpr Id none=UINT32_MAX;
struct Point {
    double x,y;
    bool operator==(Point b)const{return x==b.x && y==b.y;}
    bool operator<(Point b)const{return x<b.x || (x==b.x && y<b.y);}
};
struct Line {Point a,b;};
struct Pair {Id a,b;};
template<class T> vector<T> readFile(const char* name){
    ifstream in(name,ios::binary|ios::ate);
    auto len=static_cast<streamoff>(in.tellg());
    if(len<0 || len%sizeof(T))throw runtime_error(name);
    vector<T> result(len/sizeof(T));
    in.seekg(0);
    if(len && !in.read(reinterpret_cast<char*>(result.data()),len))throw runtime_error(name);
    return result;
}
template<class T> void save(const char* name,const vector<T>& v){
    ofstream out(name,ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    out.close();if(!out)throw runtime_error(name);
}
template<class T> void clearMemory(vector<T>& v){vector<T>().swap(v);}

struct Box {double l,d,r,u;};
Box box(Line s){
    return {min(s.a.x,s.b.x),min(s.a.y,s.b.y),max(s.a.x,s.b.x),max(s.a.y,s.b.y)};
}
// The all-period arrangement also nodes near-collinear contacts between
// archival lines. Keep the legacy coast intersection tolerance unchanged.
bool arrangement=false;
double roundoff=1e-8; // metres, 2-3 ulps at the Mercator world edge
bool separated(Box p,Box q){
    return p.l>q.r+roundoff || p.r+roundoff<q.l || p.d>q.u+roundoff || p.u+roundoff<q.d;
}
bool onCoast(Point p,Line shore){
    if(p==shore.a||p==shore.b)return false;
    double x=shore.b.x-shore.a.x,y=shore.b.y-shore.a.y;
    double len=x*x+y*y;
    if(!len)return false;
    double t=((p.x-shore.a.x)*x+(p.y-shore.a.y)*y)/len;
    if(t<=0||t>=1)return false;
    double dx=p.x-(shore.a.x+t*x),dy=p.y-(shore.a.y+t*y);
    return dx*dx+dy*dy<=roundoff*roundoff;
}
// A sign outside the floating point error bound can reject disjoint boxes.
// Uncertain, collinear and overlapping pairs go to GEOS for the actual test.
int side(Line a,Point p){
    double det1=(a.b.x-a.a.x)*(p.y-a.a.y),det2=(a.b.y-a.a.y)*(p.x-a.a.x);
    double eps=(abs(det1)+abs(det2))*1.e-14;
    return det1-det2>eps?1:(det2-det1>eps?-1:0);
}
bool candidate(Line a,Line b){
    if(separated(box(a),box(b)))return false;
    if(a.a==b.a||a.a==b.b||a.b==b.a||a.b==b.b){
        // A shared endpoint already exists. Only a shared subsegment needs noding.
        if(a.b==b.a||a.b==b.b)swap(a.a,a.b);
        if(a.a==b.b)swap(b.a,b.b);
        return !side(a,b.b)&&((a.b.x-a.a.x)*(b.b.x-a.a.x)+(a.b.y-a.a.y)*(b.b.y-a.a.y)>0);
    }
    return side(a,b.a)*side(a,b.b)<=0 && side(b,a.a)*side(b,a.b)<=0;
}

struct Tree {
    struct Node {Box bounds;Id first,last,child;};
    vector<Line> lines;
    vector<Id> order;
    vector<Node> tree;
    Id shore;
    ofstream out{"pairs.bin",ios::binary};
    void build(Id pos,Id first,Id last){
        Box b=box(lines[order[first]]);
        for(Id i=first+1;i<last;i++){
            auto v=box(lines[order[i]]);
            b={min(b.l,v.l),min(b.d,v.d),max(b.r,v.r),max(b.u,v.u)};
        }
        tree[pos]={b,first,last,none};
        if(last-first<=16)return;
        const bool useX=b.r-b.l>b.u-b.d;
        auto key=[&](Id i){auto& v=lines[i];return useX?v.a.x+v.b.x:v.a.y+v.b.y;};
        Id mid=first+(last-first)/2;
        Id child=Id(tree.size());
        tree[pos].child=child;
        tree.resize(child+2);
        nth_element(order.begin()+first,order.begin()+mid,order.begin()+last,
                    [&](Id i,Id j){return key(i)<key(j);});
        build(child,first,mid);build(child+1,mid,last);
    }
    void visit(Id x,Id y){
        auto &a=tree[x],&b=tree[y];
        if(separated(a.bounds,b.bounds))return;
        if(a.child!=none && x==y){
            visit(a.child,a.child);visit(a.child,a.child+1);visit(a.child+1,a.child+1);
        }else if(a.child!=none && (b.child==none||a.last-a.first>=b.last-b.first)){
            visit(a.child,y);visit(a.child+1,y);
        }else if(b.child!=none){
            visit(x,b.child);visit(x,b.child+1);
        }else{
            for(Id i=a.first;i<a.last;i++)for(Id j=x==y?i+1:b.first;j<b.last;j++){
                Id p=order[i],q=order[j];
                if(!arrangement&&p>=shore&&q>=shore)continue;
                if(p>q)swap(p,q);
                if(candidate(lines[p],lines[q]) || (arrangement && !separated(box(lines[p]),box(lines[q])) && (
                   onCoast(lines[p].a,lines[q])||onCoast(lines[p].b,lines[q])||
                   onCoast(lines[q].a,lines[p])||onCoast(lines[q].b,lines[p]))) || (q>=shore &&
                   (onCoast(lines[p].a,lines[q])||onCoast(lines[p].b,lines[q])))){
                    Pair v{min(p,q),max(p,q)};
                    out.write(reinterpret_cast<const char*>(&v),sizeof(v));
                }
            }
        }
    }
    void run(){
        lines=readFile<Line>("xy.bin");
        shore=Id(lines.size());
        auto coast=readFile<Line>("coast.bin");
        lines.insert(lines.end(),coast.begin(),coast.end());
        order.resize(lines.size());
        iota(order.begin(),order.end(),0u);
        tree.reserve(lines.size()/4+1);tree.resize(1);
        build(0,0,Id(lines.size()));
        cout<<"Indexed "<<lines.size()<<" segments"<<endl;
        visit(0,0);
        cout<<"Candidate pairs "<<out.tellp()/8<<endl;
        out.close();
        if(!out)throw runtime_error("pairs.bin");
    }
};

struct Cut {uint64_t line;Point pt;};
struct Indexed {Point p;Id at;};
struct Span {int lo,hi;};
struct Edge {Id a,b,source;int lo,hi;};
struct Link {Id a,b,edge;};
struct Gap {Id edge;int lo,hi;};
static_assert(sizeof(Line)==32&&sizeof(Cut)==24&&sizeof(Span)==8&&sizeof(Edge)==20);
constexpr int shoreStart=INT32_MIN,shoreEnd=INT32_MAX;

void nodeLines(bool preserve=false){
    auto lines=readFile<Line>("xy.bin");
    auto coast=readFile<Line>("coast.bin");
    const Id land=Id(lines.size());
    lines.insert(lines.end(),coast.begin(),coast.end());
    clearMemory(coast);
    auto cuts=readFile<Cut>("cuts.bin");
    sort(cuts.begin(),cuts.end(),[](const Cut& u,const Cut& v){
        return u.line!=v.line?u.line<v.line:u.pt<v.pt;
    });
    // Edge directions have no meaning. Include exact shared endpoints,
    // T contacts and both ends of every overlap in a single numbering.
    vector<Indexed> points;
    points.reserve(lines.size()*2+cuts.size());
    vector<Id> offsets;
    offsets.reserve(lines.size()+1);
    size_t k=0;
    for(Id i=0;i<lines.size();i++){
        auto l=lines[i];
        if(l.b<l.a)swap(l.a,l.b);
        offsets.push_back(Id(points.size()));
        points.push_back({l.a,Id(points.size())});
        while(k<cuts.size()&&cuts[k].line==i){
            auto p=cuts[k++].pt;
            if(l.a<p&&p<l.b&&!(p==points.back().p))points.push_back({p,Id(points.size())});
        }
        points.push_back({l.b,Id(points.size())});
    }
    if(k!=cuts.size()||points.size()>=none)throw runtime_error("Invalid vertex stream");
    offsets.push_back(Id(points.size()));
    clearMemory(cuts);clearMemory(lines);
    cout<<"Sorting "<<points.size()<<" endpoints"<<endl;
    sort(points.begin(),points.end(),[](const Indexed& u,const Indexed& v){return u.p<v.p;});
    vector<Id> ids(points.size());
    vector<Point> vertices;
    vertices.reserve(points.size()/2+1000000);
    for(auto& x:points){
        if(vertices.empty()||!(x.p==vertices.back()))vertices.push_back(x.p);
        ids[x.at]=Id(vertices.size()-1);
    }
    clearMemory(points);
    save("ids.bin",ids);
    save("offsets.bin",offsets);
    cout<<"Vertices "<<vertices.size()<<endl;
    save("vertices.bin",vertices);
    clearMemory(vertices);
    auto times=readFile<Span>("t.bin");
    auto ends=readFile<Id>("ends.bin");
    if(ends.size()!=land||ends.back()!=times.size())throw runtime_error("Bad source periods");
    vector<Edge> edges;
    edges.reserve(ids.size()-offsets.size()+times.size()-land+2000000);
    for(Id i=0;i+1<offsets.size();i++){
        for(Id j=offsets[i];j+1<offsets[i+1];j++){
            auto a=ids[j],b=ids[j+1];
            if(a==b)continue;
            if(i>=land)edges.push_back({a,b,none,shoreStart,shoreEnd});
            else for(Id t=i?ends[i-1]:0;t<ends[i];t++)
                edges.push_back({a,b,i,times[t].lo,times[t].hi});
        }
    }
    clearMemory(times);clearMemory(ends);clearMemory(ids);clearMemory(offsets);
    cout<<"Atomic intervals "<<edges.size()<<endl;
    sort(edges.begin(),edges.end(),[](const Edge& u,const Edge& v){
        return tie(u.a,u.b,u.lo,u.source)<tie(v.a,v.b,v.lo,v.source);
    });
    if(preserve){
        // The point compiler needs provenance and the parity of coincident
        // coast traversals. Never discard a source before assigning its sides.
        save("edges.raw",edges);
        return;
    }
    size_t n=0;
    for(const auto& e:edges){
        if(n&&edges[n-1].a==e.a&&edges[n-1].b==e.b&&e.lo<=edges[n-1].hi)
            edges[n-1].hi=max(edges[n-1].hi,e.hi);
        else edges[n++]=e;
    }
    edges.resize(n);
    cout<<"Unique intervals "<<n<<endl;
    save("edges.raw",edges);
}

// Iterative low-link traversal. Assign one component per bridge-free block.
// Keep the incoming edge ID: distinct paths can become parallel after contraction.
vector<Id> blocks(const vector<Link>& graph,Id vertices){
    vector<Id> head(vertices,none),next(2*graph.size());
    for(Id i=0;i<graph.size();i++){
        auto e=graph[i];
        next[2*i]=head[e.a];head[e.a]=2*i;
        next[2*i+1]=head[e.b];head[e.b]=2*i+1;
    }
    vector<Id> visit(vertices),low(vertices),parent(vertices,none),group(vertices),stack;
    Id clock=0,count=0;
    for(Id root=0;root<vertices;root++){
        if(visit[root])continue;
        Id x=root;
        while(true){
            if(!visit[x]){
                visit[x]=low[x]=++clock;
                stack.push_back(x);
            }
            auto& h=head[x];
            if(h!=none){
                Id arc=h;
                h=next[h];
                if((arc^1)==parent[x])continue;
                const auto& e=graph[arc/2];
                Id y=arc%2?e.a:e.b;
                if(visit[y])low[x]=min(low[x],visit[y]);
                else {parent[y]=arc;x=y;}
                continue;
            }
            if(low[x]==visit[x]){
                while(true){
                    Id y=stack.back();stack.pop_back();
                    group[y]=count;
                    if(y==x)break;
                }
                count++;
            }
            if(x==root)break;
            auto arc=parent[x];
            const auto& e=graph[arc/2];
            Id y=arc%2?e.b:e.a;
            low[y]=min(low[y],low[x]);
            x=y;
        }
    }
    return group;
}

struct Solver {
    vector<Edge> records;
    vector<Gap> gaps;
    size_t calls=0;
    void reject(Id i,int l,int r){
        auto& e=records[i];
        if(e.source!=none)gaps.push_back({i,max(l,e.lo),min(r,e.hi)});
    }
    void solve(vector<Link> g,Id vertices,int lo,int hi){
        if(g.empty())return;
        calls++;
        // Exact offline dynamic bridge search. An edge in a cycle present
        // throughout this interval is safe. Contract that cycle in both
        // children. A bridge even in the union cannot close on any day.
        auto permanent=[&](const Link& e){
            auto& rec=records[e.edge];return rec.lo<=lo&&rec.hi>=hi;
        };
        auto mid=partition(g.begin(),g.end(),permanent);
        if(mid==g.end()){
            auto fixed=blocks(g,vertices);
            for(auto& e:g)if(fixed[e.a]!=fixed[e.b])reject(e.edge,lo,hi);
            return;
        }
        if(mid-g.begin()>=ptrdiff_t(g.size()/8)&&mid!=g.begin()){
            auto fixed=blocks(vector<Link>(g.begin(),mid),vertices);
            size_t n=0;
            for(auto e:g){
                e.a=fixed[e.a];e.b=fixed[e.b];
                if(e.a!=e.b)g[n++]=e;
            }
            g.resize(n);
            if(g.empty())return;
            vertices=*max_element(fixed.begin(),fixed.end())+1;
        }
        if(g.capacity()>2*g.size())g.shrink_to_fit();
        auto renumber=[&](){
            vector<Id> index(vertices,none);
            Id count=0;
            for(auto& e:g){
                if(index[e.a]==none)index[e.a]=count++;
                if(index[e.b]==none)index[e.b]=count++;
                e.a=index[e.a];e.b=index[e.b];
            }
            vertices=count;
        };
        renumber();
        {
            auto possible=blocks(g,vertices);
            size_t n=0;
            for(auto e:g){
                if(possible[e.a]!=possible[e.b])reject(e.edge,lo,hi);
                else g[n++]=e;
            }
            if(n==g.size()&&all_of(g.begin(),g.end(),permanent))return;
            g.resize(n);
        }
        if(g.empty())return;
        // Only actual changes of the remaining subgraph can affect its cycles.
        vector<int> dates;
        for(auto e:g){
            auto& rec=records[e.edge];
            if(lo<rec.lo&&rec.lo<hi)dates.push_back(rec.lo);
            if(lo<rec.hi&&rec.hi<hi)dates.push_back(rec.hi);
        }
        if(dates.empty())return;
        auto pivot=dates.begin()+dates.size()/2;
        nth_element(dates.begin(),pivot,dates.end());
        int split=*pivot;
        clearMemory(dates);
        renumber();
        vector<Link> left;
        left.reserve(g.size());
        size_t n=0;
        for(auto e:g){
            if(records[e.edge].lo<split)left.push_back(e);
            if(records[e.edge].hi>split)g[n++]=e;
        }
        g.resize(n);
        solve(move(left),vertices,lo,split);
        solve(move(g),vertices,split,hi);
    }
    void run(){
        records=readFile<Edge>("edges.raw");
        if(records.size()>=none/2)throw runtime_error("Too many intervals");
        Id vertices=0;
        int start=INT32_MAX,stop=INT32_MIN;
        for(auto& r:records){
            vertices=max(vertices,max(r.a,r.b)+1);
            if(r.source!=none){start=min(start,r.lo);stop=max(stop,r.hi);}
        }
        // Partition at the dominant input epoch before recursive contraction.
        vector<int> changes;
        for(auto& r:records)if(r.source!=none)changes.push_back(r.lo);
        if(changes.empty())throw runtime_error("No boundary intervals");
        nth_element(changes.begin(),changes.begin()+changes.size()/2,changes.end());
        int l=changes[changes.size()/2];
        changes.clear();
        for(auto& r:records)if(r.lo==l)changes.push_back(r.hi);
        nth_element(changes.begin(),changes.begin()+changes.size()/2,changes.end());
        int r=changes[changes.size()/2];
        clearMemory(changes);
        for(auto span:{Span{l,r},Span{start,l},Span{r,stop}}){
            if(span.lo>=span.hi)continue;
            vector<Link> g;
            g.reserve(records.size());
            for(Id i=0;i<records.size();i++){
                auto& v=records[i];
                if(v.lo<span.hi&&v.hi>span.lo)g.push_back({v.a,v.b,i});
            }
            cout<<"Epoch "<<span.lo<<" "<<span.hi<<" records "<<g.size()<<endl;
            g.shrink_to_fit();
            solve(move(g),vertices,span.lo,span.hi);
            cout<<"Rejections "<<gaps.size()<<" visits "<<calls<<endl;
        }
        sort(gaps.begin(),gaps.end(),[](Gap a,Gap b){return tie(a.edge,a.lo)<tie(b.edge,b.lo);});
        size_t n=0;
        for(auto e:gaps){
            if(n&&gaps[n-1].edge==e.edge&&gaps[n-1].hi==e.lo)gaps[n-1].hi=e.hi;
            else gaps[n++]=e;
        }
        gaps.resize(n);
        cout<<"Excluded intervals "<<n<<endl;
        save("gaps.bin",gaps);
    }
};

// Replay the subtraction on each original schedule, including repeated periods.
// Rejoin contiguous pieces of the same source for each surviving period.
// A crossing that did not affect closure must not fragment the stored geometry.
#pragma pack(push,1)
struct Raw {Point a,b;int lo,hi;};
#pragma pack(pop)
static_assert(sizeof(Raw)==40);
void emit(){
    auto records=readFile<Edge>("edges.raw");
    auto gaps=readFile<Gap>("gaps.bin");
    vector<Edge> excluded;
    size_t k=0;
    for(Id i=0;i<records.size();i++){
        auto& r=records[i];
        if(r.source==none)excluded.push_back(r);
        while(k<gaps.size()&&gaps[k].edge==i){
            auto g=gaps[k++];
            excluded.push_back({r.a,r.b,r.source,g.lo,g.hi});
        }
    }
    if(k!=gaps.size())throw runtime_error("Unmatched excluded interval");
    clearMemory(gaps);clearMemory(records);
    auto vertices=readFile<Point>("vertices.bin");
    // When a tail is cut at a crossing the through-line MUST keep that
    // same computed double as a vertex. Re-intersecting a rounded tip with
    // an unsplit line can otherwise open an entire loop on the next read.
    vector<unsigned char> junction(vertices.size());
    for(auto& e:excluded)if(e.source!=none)junction[e.a]=junction[e.b]=1;
    vector<Id> index(vertices.size()+1);
    k=0;
    for(Id i=0;i<index.size();i++){
        index[i]=Id(k);
        while(k<excluded.size()&&excluded[k].a==i)k++;
    }
    auto ids=readFile<Id>("ids.bin"),offsets=readFile<Id>("offsets.bin");
    auto times=readFile<Span>("t.bin");
    auto ends=readFile<Id>("ends.bin");
    vector<Id> counts(ends.size());
    vector<Raw> buffer;
    vector<Edge> parts;
    ofstream out("kept.raw",ios::binary);
    auto flush=[&](){
        out.write(reinterpret_cast<char*>(buffer.data()),buffer.size()*sizeof(Raw));
        if(!out)throw runtime_error("kept.raw");
        buffer.clear();
    };
    uint64_t total=0,removed=0,trimmed=0;
    for(Id i=0;i<ends.size();i++){
        bool changed=false;
        parts.clear();
        for(Id t=i?ends[i-1]:0;t<ends[i];t++){
            auto [lo,hi]=times[t];
            for(Id j=offsets[i];j+1<offsets[i+1];j++){
                Id a=ids[j],b=ids[j+1];
                int start=lo;
                for(Id m=index[a];m<index[a+1];m++){
                    auto& r=excluded[m];
                    if(r.b!=b||r.hi<=start||r.lo>=hi)continue;
                    changed=true;
                    if(start<r.lo)parts.push_back({a,b,t,start,r.lo});
                    start=max(start,r.hi);
                }
                if(start<hi)parts.push_back({a,b,t,start,hi});
            }
        }
        if(parts.empty())removed++;
        else if(changed)trimmed++;
        if(parts.size()>1&&offsets[i+1]-offsets[i]>2){
            sort(parts.begin(),parts.end(),[](Edge x,Edge y){
                return tie(x.lo,x.hi,x.a)<tie(y.lo,y.hi,y.a);
            });
            size_t n=0;
            for(auto p:parts){
                if(n&&!junction[p.a]&&parts[n-1].b==p.a&&parts[n-1].lo==p.lo&&parts[n-1].hi==p.hi)
                    parts[n-1].b=p.b;
                else parts[n++]=p;
            }
            parts.resize(n);
            sort(parts.begin(),parts.end(),[](Edge x,Edge y){
                return tie(x.a,x.b,x.lo)<tie(y.a,y.b,y.lo);
            });
        }
        for(auto p:parts){
            buffer.push_back({vertices[p.a],vertices[p.b],p.lo,p.hi});
            if(buffer.size()>=16384)flush();
        }
        total+=parts.size();
        if(total>=none)throw runtime_error("Too many output intervals");
        counts[i]=Id(total);
    }
    flush();out.close();
    if(!out)throw runtime_error("kept.raw");
    save("counts.bin",counts);
    save("stats.bin",vector<uint64_t>{removed,trimmed});
    cout<<"Removed "<<removed<<" trimmed "<<trimmed<<" remaining periods "<<total<<endl;
}

int main(int argc,char** argv){
    try{
        if(argc!=2)return 1;
        if(string(argv[1])=="pairs")Tree().run();
        else if(string(argv[1])=="contacts"){arrangement=true;roundoff=1.e-7;Tree().run();}
        else if(string(argv[1])=="node-all")nodeLines(true);
        else if(string(argv[1])=="node")nodeLines();
        else if(string(argv[1])=="solve")Solver().run();
        else if(string(argv[1])=="emit")emit();
        else throw runtime_error("Unknown topology pass");
        return 0;
    }catch(const exception& ex){cerr<<ex.what()<<endl;return 2;}
}
