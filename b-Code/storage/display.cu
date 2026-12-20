// Offline display encoding. Code 0 means unavailable, 1 means measured zero.
extern "C" __global__ void detail(const float* tiles, const double* north, double step,
                                  int size, int building, unsigned char* bytes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size * size) return;
    int j = blockIdx.y * size * size + i;
    double value = fmax(0., (double)tiles[j]);
    double area = 6371.0088 * 6371.0088 * step * 2. * sin(step*.5)
                  * cos(north[blockIdx.y] - (i/size+.5)*step);
    double d = building ? sqrt(value) : log1p(value/fmax(area, 1e-15))/log(100001.);
    bytes[j] = 1 + (int)floor(254.*fmin(d, 1.)+.5);
}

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
    const int stride = channel==2 || channel==4 ? 2 : 1;
    const int side = 256 >> level;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (level==4) i /= 16;
    if (i >= side*side) return;
    const int k = ((i/side)*256+i%side) << level;
    const float* src = input + (blockIdx.y*65536+k)*stride + (channel==4);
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

extern "C" __global__ void density(const float* input, int first, int Building, unsigned char* output) {
    constexpr double pi=3.14159265358979323846;
    const int tile=first+blockIdx.y;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=tile/128*64+i/64;
    const int dst=row*8192+tile%128*64+i%64;
    const int stride=Building ? 1 : 2;
    const float* base=input + blockIdx.y * 65536 * stride+((i/64)*4*256+(i%64)*4)*stride;
    const double norm=sin(pi/2-(pi/4096)*row)-sin(pi/2-(pi/4096)*(row+1));
    double sum=0;
    for(int y=0;y<4;++y) {
        double weight=1;
        if(Building) {
            int j=row*4+y;
            weight=(sin(pi/2-(pi/16384)*j)-sin(pi/2-(pi/16384)*(j+1)))/(4*norm);
        }
        for(int x=0;x<4;++x) {
            float v=base[(y*256+x)*stride];
            if(isfinite(v)) sum+=v*weight;
        }
    }
    const double area=6371.0088*6371.0088*(2*pi/8192)*norm;
    const double encoded=255*(Building?sqrt(sum):log1p(sum/area)/log(100001.));
    output[dst]=static_cast<unsigned char>(fmin(255.,fmax(0.,nearbyint(encoded))));
}
