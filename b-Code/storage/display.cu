// Each warp processes two 16x16 regions, matching the source's float reduction tree.
// Keep partial sums in registers. Height alone excludes missing cells from its divisor.
template<bool Height>
__device__ float reduceRegion(const float* src, int stride, int lane) {
    int valid = 0;
    float sum = 0;
    for (int row=0; row<16; ++row) {
        float v = src[(row*256+lane)*stride];
        valid += isfinite(v);
        v = isfinite(v) ? v : 0.f;
        for (int i=0; i<4; ++i) v += __shfl_xor_sync(0xffffffffu,v,i==0 ? 8 : 1<<(i-1),16);
        sum += v;
    }
    if (Height) {
        for (int offset=8; offset; offset/=2) valid += __shfl_xor_sync(0xffffffffu,valid,offset,16);
        return valid ? sum/valid : __int_as_float(0x7fc00000);
    }
    return sum/256.f;
}


// Each work group stays inside a 256 x 256 source tile. Level 4 uses the
// original warp reduction tree so overview and cropped windows agree bitwise.
extern "C" __global__ void scale(const float* input, float* output, int level, int channel) {
    constexpr int stride = 1;
    const int side = 256 >> level;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (level==4) i /= 16;
    if (i >= side*side) return;
    const int k = ((i/side)*256+i%side) << level;
    const float* src = input + (blockIdx.y*65536+k);
    float value;
    if (level==4) {
        int lane=threadIdx.x%16;
        value = channel==0 ? reduceRegion<true>(src,stride,lane) : reduceRegion<false>(src,stride,lane);
        if(lane) return;
    } else {
        double sum=0;
        int valid=0;
        for(int dy=0;dy<(1<<level);++dy) for(int dx=0;dx<(1<<level);++dx) {
            float v=src[(dy*256+dx)*stride];
            if(isfinite(v)){sum+=v; ++valid;}
            else if(channel==3) ++valid;
        }
        value=valid ? float(sum/valid) : (channel==0 ? __int_as_float(0x7fc00000) : 0.f);
    }
    output[blockIdx.y*side*side+i]=value;
}

// DATA-082. Intersect the actual projected edges with latitude rows at
// pixel centres. Warp-wide and inter-block parity is resolved by the GPU scan.
extern "C" __global__ void crossings(const double* edges, int n, unsigned int* bits) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    constexpr double R=6378137., pi=3.14159265358979323846;
    const double *line=edges+4*i;
    double x=line[0],y=line[1],u=line[2],v=line[3];
    if(y==v)return;
    double a=(.5-atan(sinh(fmax(y,v)/R))/pi)*16384.-.5;
    double b=(.5-atan(sinh(fmin(y,v)/R))/pi)*16384.-.5;
    for(int r=max(0,(int)ceil(a));r<16384 && r<b;r++){
        double h=R*asinh(tan(pi*(.5-(r+.5)/16384.)));
        double mx=x+(h-y)*(u-x)/(v-y);
        int col=max(0,(int)ceil((.5+mx/(2*pi*R))*32768.-.5));
        if(col<32768)atomicXor(bits+r*1024+col/32,1u<<(col&31));
    }
}
extern "C" __global__ void scanLand(const unsigned int* bits,unsigned char* land){
    int row=blockIdx.x,c=threadIdx.x;
    __shared__ unsigned int flag[1024];
    unsigned word=bits[row*1024+c];
    flag[c]=__popc(word)&1;
    __syncthreads();
    for(int k=1;k<1024;k*=2){
        unsigned src=c>=k?flag[c-k]:0;
        __syncthreads();
        flag[c]^=src;
        __syncthreads();
    }
    unsigned value=c?flag[c-1]:0;
    for(int i=0;i<32;i++){
        value^=(word>>i)&1;
        land[row*32768+c*32+i]=(unsigned char)value;
    }
}
extern "C" __global__ void verticalDistance(const unsigned char* mask,unsigned char* vertical){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    for(int pass=0;pass<2;pass++){
        int step=pass?-32768:32768,pos=x+(pass?16383*32768:0);
        int d=65;
        unsigned last=mask[pos];
        for(int y=0;y<16384;y++,pos+=step){
            unsigned side=mask[pos];
            d=last==side?min(65,d+1):1;
            vertical[pos]=pass?min(d,(int)vertical[pos]):d;
            last=side;
        }
    }
}
extern "C" __global__ void distanceBand(const unsigned char* mask,const unsigned char* vertical,int row,float* band){
    int x=blockIdx.x*256+threadIdx.x,y=blockIdx.y;
    int base=(row*256+y)*32768, i=base+x;
    int side=mask[i],best=65*65;
    for(int dx=-64;dx<=64;dx++){
        int p=base+((x+dx+32768)&32767);
        int dy=mask[p]==side?vertical[p]:0;
        best=min(best,dx*dx+dy*dy);
    }
    float km=fminf(64.f,sqrtf(float(best))-.5f)*(40075.016686f/32768.f);
    band[(x>>8)*65536+y*256+(x&255)]=side?km:-km;
}
