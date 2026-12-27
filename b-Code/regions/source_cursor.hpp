#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace nomos::region {
struct BinCursor {
    const char* p = nullptr;
    const char* end = nullptr;
    explicit BinCursor(std::string_view bin) : p(bin.data()), end(bin.data() + bin.size()) {}
    std::size_t remaining() const noexcept { return static_cast<std::size_t>(end - p); }
    template<class T>T read(){
        T v;
        std::memcpy(&v,take(sizeof(T)).data(),sizeof(T));
        return v;
    }
    std::uint32_t u32(){return read<std::uint32_t>();}
    double f64(){return read<double>();}
    double f32(){return read<float>();}
    std::string_view take(std::size_t bytes) {
        const char* start = p;
        if(bytes>remaining())throw std::runtime_error("Truncated point binary");
        p+=bytes;
        return {start, bytes};
    }
    std::uint32_t count(std::size_t minimumRecordBytes) {
        const auto n = u32();
        if (n > remaining() / minimumRecordBytes) throw std::runtime_error("Invalid source count");
        return n;
    }
};

} // namespace nomos::region
