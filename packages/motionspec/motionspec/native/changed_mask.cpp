// Color change for packed uint8 frames with signed row strides. The adapter validates layout.
#include <cstddef>
#include <cstdint>
#include <cstdlib>

template<int Channels>
static void compare_rows(const std::uint8_t* prev, const std::uint8_t* cur,
                         std::ptrdiff_t prev_stride, std::ptrdiff_t cur_stride,
                         int height, int width, int threshold, std::uint8_t* mask) {
    for (int y = 0; y < height; ++y) {
        const auto* a = prev + y * prev_stride;
        const auto* b = cur + y * cur_stride;
        for (int x = 0; x < width; ++x) {
            const int i = x * Channels;
            bool changed = std::abs(int(a[i]) - int(b[i])) > threshold;
            if constexpr (Channels >= 3) {
                changed |= std::abs(int(a[i + 1]) - int(b[i + 1])) > threshold;
                changed |= std::abs(int(a[i + 2]) - int(b[i + 2])) > threshold;
            }
            mask[x] = static_cast<std::uint8_t>(changed);
        }
        mask += width;
    }
}

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT void motionspec_changed_mask_u8_v1(const std::uint8_t* prev, const std::uint8_t* cur,
                                       std::ptrdiff_t prev_stride, std::ptrdiff_t cur_stride,
                                       int height, int width, int channels, int threshold,
                                       std::uint8_t* mask) {
    switch (channels) {
        case 1: return compare_rows<1>(prev, cur, prev_stride, cur_stride, height, width, threshold, mask);
        case 3: return compare_rows<3>(prev, cur, prev_stride, cur_stride, height, width, threshold, mask);
        case 4: return compare_rows<4>(prev, cur, prev_stride, cur_stride, height, width, threshold, mask);
    }
}
