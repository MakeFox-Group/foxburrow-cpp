// Included after the bundled decoder: its JPEG header parser defines the exact
// sampling layout. PNG preflight walks IDAT bytes without concatenating payload.
namespace {
[[noreturn]] void invalid_codec_plan() {
    throw foxburrow::RequestInvalid("image_io: corrupt or unsupported image allocation layout");
}
std::size_t codec_add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a) invalid_codec_plan();
    return a + b;
}
std::size_t codec_mul(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) invalid_codec_plan();
    return a * b;
}
std::size_t codec_align(std::size_t a) { return HostWeightSlab::aligned_bytes(a); }
std::uint32_t codec_be32(const std::uint8_t* p) {
    return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}
// Fixed-size parser metadata; even a file with millions of empty chunks does
// not create an unbounded vector of fragment descriptors.
struct IdatBits {
    const std::uint8_t* data;
    std::size_t length, next_chunk = 8, cursor = 0, end = 0;
    std::uint64_t value = 0;
    unsigned available = 0;
    unsigned byte() {
        while (cursor == end) {
            if (next_chunk > length || length - next_chunk < 12) invalid_codec_plan();
            const auto size = codec_be32(data + next_chunk);
            const auto type = codec_be32(data + next_chunk + 4);
            const auto start = next_chunk + 8;
            if (size > length - start - 4) invalid_codec_plan();
            next_chunk = start + size + 4;
            if (type == STBI__PNG_TYPE('I','E','N','D')) invalid_codec_plan();
            if (type == STBI__PNG_TYPE('I','D','A','T')) { cursor = start; end = start + size; }
        }
        return data[cursor++];
    }
    unsigned bits(unsigned count) {
        while (available < count) { value |= std::uint64_t(byte()) << available; available += 8; }
        const auto result = static_cast<unsigned>(value & ((std::uint64_t(1) << count) - 1));
        value >>= count; available -= count; return result;
    }
    void align() { value = 0; available = 0; }
};
struct CountHuffman {
    std::array<unsigned, 16> counts{};
    std::array<unsigned, 288> symbols{};
    void build(const unsigned* lengths, unsigned size) {
        counts.fill(0);
        for (unsigned i = 0; i < size; ++i) { if (lengths[i] > 15) invalid_codec_plan(); ++counts[lengths[i]]; }
        int left = 1;
        for (unsigned i = 1; i <= 15; ++i) { left = (left << 1) - counts[i]; if (left < 0) invalid_codec_plan(); }
        std::array<unsigned, 16> offset{};
        for (unsigned i = 1; i < 15; ++i) offset[i + 1] = offset[i] + counts[i];
        for (unsigned i = 0; i < size; ++i) if (lengths[i]) symbols[offset[lengths[i]]++] = i;
    }
    unsigned decode(IdatBits& input) const {
        unsigned code = 0, first = 0, index = 0;
        for (unsigned size = 1; size <= 15; ++size) {
            code |= input.bits(1);
            if (code >= first && code - first < counts[size]) return symbols[index + code - first];
            index += counts[size]; first = (first + counts[size]) << 1; code <<= 1;
        }
        invalid_codec_plan();
    }
};
// Return actual inflated buffer capacity and the peak simultaneous old/new
// capacity of reallocations. Literal and match append sizes mirror stb exactly.
std::pair<std::size_t, std::size_t> count_png_inflation(IdatBits input, bool header, std::size_t initial) {
    if (!initial || initial > INT_MAX) invalid_codec_plan();
    if (header) {
        const auto cmf = input.byte(), flg = input.byte();
        if (((cmf << 8) + flg) % 31 || (flg & 32) || (cmf & 15) != 8) invalid_codec_plan();
    }
    std::size_t produced = 0, capacity = initial, peak = codec_align(initial);
    auto append = [&](std::size_t n) {
        const auto needed = codec_add(produced, n);
        if (needed > INT_MAX) invalid_codec_plan();
        if (needed > capacity) {
            const auto old = capacity;
            while (capacity < needed) { if (capacity > UINT_MAX / 2) invalid_codec_plan(); capacity *= 2; }
            peak = std::max(peak, codec_add(codec_align(old), codec_align(capacity)));
        }
        produced = needed;
    };
    bool final = false;
    do {
        final = input.bits(1); const auto type = input.bits(2);
        if (type == 0) {
            input.align();
            const auto lo = input.byte(), hi = input.byte();
            const auto n = lo | (hi << 8);
            const auto inv_lo = input.byte(), inv_hi = input.byte();
            const auto inverted = inv_lo | (inv_hi << 8);
            if ((n ^ 65535u) != inverted) invalid_codec_plan();
            append(n);
            for (unsigned i = 0; i < n; ++i) input.byte();
            continue;
        }
        if (type == 3) invalid_codec_plan();
        CountHuffman literal, distance;
        std::array<unsigned, 320> lengths{};
        if (type == 1) {
            for (unsigned i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            literal.build(lengths.data(), 288);
            lengths.fill(5); distance.build(lengths.data(), 32);
        } else {
            const auto nl = input.bits(5) + 257, nd = input.bits(5) + 1, nc = input.bits(4) + 4;
            if (nl > 286) invalid_codec_plan();
            constexpr unsigned order[] = {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
            for (unsigned i = 0; i < nc; ++i) lengths[order[i]] = input.bits(3);
            CountHuffman codes; codes.build(lengths.data(), 19);
            lengths.fill(0); unsigned i = 0;
            while (i < nl + nd) {
                const auto symbol = codes.decode(input);
                if (symbol < 16) lengths[i++] = symbol;
                else {
                    unsigned count, value = 0;
                    if (symbol == 16) { if (!i) invalid_codec_plan(); value = lengths[i - 1]; count = input.bits(2) + 3; }
                    else if (symbol == 17) count = input.bits(3) + 3;
                    else if (symbol == 18) count = input.bits(7) + 11;
                    else invalid_codec_plan();
                    if (count > nl + nd - i) invalid_codec_plan();
                    while (count--) lengths[i++] = value;
                }
            }
            if (!lengths[256]) invalid_codec_plan();
            literal.build(lengths.data(), nl); distance.build(lengths.data() + nl, nd);
        }
        for (;;) {
            const auto symbol = literal.decode(input);
            if (symbol < 256) { append(1); continue; }
            if (symbol == 256) break;
            if (symbol >= 286) invalid_codec_plan();
            const auto index = symbol - 257;
            const auto n = stbi__zlength_base[index] + input.bits(stbi__zlength_extra[index]);
            const auto d = distance.decode(input);
            if (d >= 30) invalid_codec_plan();
            const auto back = stbi__zdist_base[d] + input.bits(stbi__zdist_extra[d]);
            if (back > produced) invalid_codec_plan();
            append(n);
        }
    } while (!final);
    return {capacity, peak};
}
ImageDecodePlan plan_png(const std::uint8_t* data, std::size_t len, bool rgba) {
    stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
    int width = 0, height = 0, channels = 0;
    if (!stbi__png_info(&context, &width, &height, &channels)) invalid_codec_plan();
    if (const auto limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
        throw foxburrow::RequestInvalid("image_io: source exceeds configured max_input_edge");
    int depth = 0, color = 0, interlace = 0; bool iphone = false, transparency = false, end = false;
    std::size_t capacity = 0, encoded = 0, peak = 0;
    for (std::size_t offset = 8; !end;) {
        if (offset > len || len - offset < 12) invalid_codec_plan();
        const auto size = codec_be32(data + offset), type = codec_be32(data + offset + 4);
        const auto begin = offset + 8;
        if (size > len - begin - 4) invalid_codec_plan();
        if (type == STBI__PNG_TYPE('I','H','D','R')) {
            if (size != 13 || depth) invalid_codec_plan();
            depth = data[begin + 8]; color = data[begin + 9]; interlace = data[begin + 12];
        } else if (type == STBI__PNG_TYPE('C','g','B','I')) iphone = true;
        else if (type == STBI__PNG_TYPE('t','R','N','S')) transparency = true;
        else if (type == STBI__PNG_TYPE('I','D','A','T')) {
            if (size > (1u << 30)) invalid_codec_plan();
            encoded = codec_add(encoded, size); if (encoded > INT_MAX) invalid_codec_plan();
            if (encoded > capacity) {
                const auto old = capacity;
                if (!capacity) capacity = std::max<std::size_t>(size, 4096);
                while (capacity < encoded) { if (capacity > UINT_MAX / 2) invalid_codec_plan(); capacity *= 2; }
                peak = std::max(peak, codec_add(codec_align(old), codec_align(capacity)));
            }
        } else if (type == STBI__PNG_TYPE('I','E','N','D')) end = true;
        offset = begin + size + 4;
    }
    if (!capacity || !depth) invalid_codec_plan();
    const bool palette = color == 3;
    const auto native = palette ? 1 : ((color & 2) ? 3 : 1) + ((color & 4) ? 1 : 0);
    const auto out = (!palette && ((rgba && native == 3) || transparency)) ? native + 1 : native;
    const auto initial = codec_add(codec_mul(codec_mul((codec_mul(width, depth) + 7) / 8, height), native), height);
    const auto [expanded, inflation_peak] = count_png_inflation({data, len}, !iphone, initial);
    peak = std::max(peak, codec_add(codec_align(capacity), inflation_peak));
    const auto pixel_bytes = depth == 16 ? 2 : 1;
    const auto pixels = codec_mul(width, height);
    std::size_t output = codec_mul(codec_mul(pixels, out), pixel_bytes);
    auto pass_peak = [&](std::size_t w, std::size_t h) {
        return codec_add(codec_align(codec_mul(codec_mul(w, h), out * pixel_bytes)),
                         codec_align(2 * ((codec_mul(codec_mul(native, w), depth) + 7) / 8)));
    };
    if (!interlace) peak = std::max(peak, codec_add(codec_align(expanded), pass_peak(width, height)));
    else {
        constexpr unsigned xorig[] = {0,4,0,2,0,1,0}, yorig[] = {0,0,4,0,2,0,1};
        constexpr unsigned xstep[] = {8,8,4,4,2,2,1}, ystep[] = {8,8,8,4,4,2,2};
        for (unsigned i = 0; i < 7; ++i) {
            const auto w = width > int(xorig[i]) ? (width - xorig[i] + xstep[i] - 1) / xstep[i] : 0;
            const auto h = height > int(yorig[i]) ? (height - yorig[i] + ystep[i] - 1) / ystep[i] : 0;
            if (w && h) peak = std::max(peak, codec_add(codec_add(codec_align(expanded), codec_align(output)), pass_peak(w,h)));
        }
    }
    int physical_channels = out;
    if (palette) {
        physical_channels = rgba ? 4 : channels;
        const auto next = codec_mul(pixels, physical_channels);
        peak = std::max(peak, codec_add(codec_add(codec_align(expanded), codec_align(output)), codec_align(next)));
        output = next;
    }
    if (rgba && physical_channels != 4) {
        const auto next = codec_mul(pixels, 4 * pixel_bytes);
        peak = std::max(peak, codec_add(codec_align(output), codec_align(next))); output = next;
    }
    if (depth == 16) {
        const auto next = output / 2;
        peak = std::max(peak, codec_add(codec_align(output), codec_align(next))); output = next;
    }
    return {ImageDecodePlan::Codec::Png, width, height, rgba ? 4 : channels, rgba, peak, codec_align(output)};
}
ImageDecodePlan plan_jpeg(const std::uint8_t* data, std::size_t len, bool rgba) {
    stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
    stbi__jpeg jpeg{}; jpeg.s = &context; stbi__setup_jpeg(&jpeg);
    if (!stbi__decode_jpeg_header(&jpeg, STBI__SCAN_header)) invalid_codec_plan();
    unsigned hm = 1, vm = 1;
    for (int i = 0; i < context.img_n; ++i) { hm = std::max<unsigned>(hm,jpeg.img_comp[i].h); vm = std::max<unsigned>(vm,jpeg.img_comp[i].v); }
    std::size_t peak = codec_align(sizeof(stbi__jpeg));
    for (int i = 0; i < context.img_n; ++i) {
        const auto& c = jpeg.img_comp[i]; if (hm % c.h || vm % c.v) invalid_codec_plan();
        const auto w = codec_mul((context.img_x + hm * 8 - 1) / (hm * 8), c.h * 8);
        const auto h = codec_mul((context.img_y + vm * 8 - 1) / (vm * 8), c.v * 8);
        const auto plane = codec_mul(w,h);
        peak = codec_add(peak, codec_align(codec_add(plane,15)));
        if (jpeg.progressive) peak = codec_add(peak, codec_align(codec_add(codec_mul(plane,sizeof(short)),15)));
        peak = codec_add(peak, codec_align(context.img_x + 3));
    }
    const auto channels = rgba ? 4 : context.img_n >= 3 ? 3 : 1;
    const auto output = codec_align(codec_add(codec_mul(codec_mul(context.img_x,context.img_y),channels),1));
    return {ImageDecodePlan::Codec::Jpeg, int(context.img_x), int(context.img_y), channels, rgba, codec_add(peak,output), output};
}
ImageDecodePlan plan_simple_codec(const std::uint8_t* data, std::size_t len,
                                 bool rgba, ImageDecodePlan::Codec codec) {
    stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
    int width = 0, height = 0, channels = 0, bits = 8;
    std::size_t palette = 0;
    if (codec == ImageDecodePlan::Codec::Bmp) {
        stbi__bmp_data header{}; header.all_a = 255;
        if (!stbi__bmp_parse_header(&context, &header)) invalid_codec_plan();
        const auto signed_height = static_cast<std::int32_t>(context.img_y);
        if (signed_height == INT_MIN || context.img_x > INT_MAX) invalid_codec_plan();
        width = static_cast<int>(context.img_x);
        height = signed_height < 0 ? -signed_height : signed_height;
        channels = header.bpp == 24 && header.ma == 0xff000000 ? 3 : header.ma ? 4 : 3;
    } else if (codec == ImageDecodePlan::Codec::Tga) {
        if (len < 18 || !stbi__tga_info(&context, &width, &height, &channels)) invalid_codec_plan();
        if (data[1]) {
            const auto entries = unsigned(data[5]) | (unsigned(data[6]) << 8);
            if (!entries) invalid_codec_plan();
            palette = codec_align(codec_mul(entries, channels));
        }
    } else {
        bits = stbi__pnm_info(&context, &width, &height, &channels);
        if (bits != 8 && bits != 16) invalid_codec_plan();
    }
    if (width <= 0 || height <= 0 || width > STBI_MAX_DIMENSIONS || height > STBI_MAX_DIMENSIONS)
        invalid_codec_plan();
    if (const auto limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
        throw foxburrow::RequestInvalid("image_io: source exceeds configured max_input_edge");
    const auto pixels = codec_mul(width, height);
    // BMP decodes directly to the requested RGB/RGBA width and keeps its
    // palette on the stack. TGA's heap palette is freed before conversion.
    if (codec == ImageDecodePlan::Codec::Tga && !data[1] && data[2] < 8) {
        // The bundled raw-row path does not check getn's return value. Reject
        // truncation before it could publish unwritten output bytes.
        const auto required = codec_add(codec_add(18, data[0]),
            codec_mul(pixels, (unsigned(data[16]) + 7) / 8));
        if (required > len) invalid_codec_plan();
    }
    const auto native_channels = codec == ImageDecodePlan::Codec::Bmp && rgba ? 4 : channels;
    std::size_t raw = codec_mul(codec_mul(pixels, native_channels), bits / 8);
    if (raw > INT_MAX) invalid_codec_plan();
    std::size_t output = codec_align(raw);
    std::size_t peak = codec_add(output, palette);
    if (rgba && native_channels != 4) {
        raw = codec_mul(codec_mul(pixels, 4), bits / 8);
        if (raw > INT_MAX) invalid_codec_plan();
        const auto next = codec_align(raw);
        peak = std::max(peak, codec_add(output, next)); output = next;
    }
    if (bits == 16) {
        const auto next = codec_align(raw / 2);
        peak = std::max(peak, codec_add(output, next)); output = next;
    }
    return {codec, width, height, rgba ? 4 : channels, rgba, peak, output};
}
ImageDecodePlan plan_remaining_codec(const std::uint8_t* data, std::size_t len,
                                     bool rgba, ImageDecodePlan::Codec codec) {
    stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
    int width = 0, height = 0, channels = 0;
    if (codec == ImageDecodePlan::Codec::Gif) {
        // The public info helper allocates this state; the decoder itself uses
        // stack state. Metadata inspection must not mint unreserved payload.
        stbi__gif header{};
        if (!stbi__gif_header(&context, &header, &channels, 1)) invalid_codec_plan();
        width = header.w; height = header.h;
    } else if (codec == ImageDecodePlan::Codec::Psd) {
        if (len < 26) invalid_codec_plan();
        // Native skip accepts signed lengths; validate all variable metadata
        // sections before its loader can turn a corrupt uint32 into a rewind.
        std::size_t cursor = 26;
        for (int section = 0; section < 3; ++section) {
            if (cursor > len || len - cursor < 4) invalid_codec_plan();
            const auto bytes = codec_be32(data + cursor); cursor += 4;
            if (bytes > len - cursor) invalid_codec_plan();
            cursor += bytes;
        }
        if (len - cursor < 2) invalid_codec_plan();
        const auto compression = unsigned(data[cursor]) * 256 + data[cursor + 1];
        cursor += 2;
        if (compression > 1) invalid_codec_plan();
        const auto source_channels = unsigned(data[12]) * 256 + data[13];
        const auto source_depth = unsigned(data[22]) * 256 + data[23];
        const auto source_height = codec_be32(data + 14), source_width = codec_be32(data + 18);
        const auto minimum = compression
            ? codec_mul(codec_mul(source_height, source_channels), 2)
            : codec_mul(codec_mul(codec_mul(source_height, source_width), std::min(source_channels, 4u)), source_depth / 8);
        if (minimum > len - cursor) invalid_codec_plan();
        if (!stbi__psd_info(&context, &width, &height, &channels)) invalid_codec_plan();
    } else if (codec == ImageDecodePlan::Codec::Pic) {
        if (len < 108 || std::memcmp(data + 88, "PICT", 4) != 0) invalid_codec_plan();
        if (!stbi__pic_info(&context, &width, &height, &channels)) invalid_codec_plan();
    } else {
        if (!stbi__hdr_info(&context, &width, &height, &channels)) invalid_codec_plan();
    }
    if (width <= 0 || height <= 0 || width > STBI_MAX_DIMENSIONS || height > STBI_MAX_DIMENSIONS)
        invalid_codec_plan();
    if (const auto limit = max_input_edge_limit(); limit > 0 && (width > limit || height > limit))
        throw foxburrow::RequestInvalid("image_io: source exceeds configured max_input_edge");
    const auto pixels = codec_mul(width, height);
    const auto target_channels = rgba ? 4 : channels;
    const auto output = codec_align(codec_mul(pixels, target_channels));
    std::size_t peak = output;
    if (codec == ImageDecodePlan::Codec::Gif) {
        // First-frame API retains RGBA output, RGBA background and one-byte
        // history concurrently. No animation-frame concatenation is involved.
        peak = codec_add(codec_mul(codec_align(codec_mul(pixels, 4)), 2), codec_align(pixels));
    } else if (codec == ImageDecodePlan::Codec::Pic) {
        const auto intermediate = codec_align(codec_mul(pixels, 4));
        peak = target_channels == 4 ? intermediate : codec_add(intermediate, output);
    } else if (codec == ImageDecodePlan::Codec::Hdr) {
        const auto floats = codec_align(codec_mul(codec_mul(pixels, target_channels), sizeof(float)));
        std::size_t scanline = 0;
        const auto remaining = static_cast<std::size_t>(context.img_buffer_end - context.img_buffer);
        const auto* first = context.img_buffer;
        // Only the RLE branch allocates the scanline. A later flat fallback
        // frees that scanline before decoding the rest of the image.
        if (width >= 8 && width < 32768 && remaining >= 4 && first[0] == 2 &&
            first[1] == 2 && !(first[2] & 128)) {
            if ((unsigned(first[2]) << 8 | unsigned(first[3])) != unsigned(width)) invalid_codec_plan();
            scanline = codec_align(codec_mul(width, 4));
        } else if (remaining < codec_mul(pixels, 4)) {
            // Native flat HDR getn ignores truncation; never publish unwritten
            // stack RGBE bytes as a successfully funded image.
            invalid_codec_plan();
        }
        peak = codec_add(floats, std::max(output, scanline));
    }
    // Native stb allocation arithmetic is signed-int bounded too.
    if (codec_mul(pixels, codec == ImageDecodePlan::Codec::Hdr ? target_channels * sizeof(float) : 4) > INT_MAX)
        invalid_codec_plan();
    return {codec, width, height, target_channels, rgba, peak, output};
}
}
ImageDecodePlan plan_image_decode(const std::uint8_t* data, std::size_t len, bool rgba) {
    if (!data || len < 2 || len > INT_MAX) invalid_codec_plan();
    ImageDecodePlan plan;
    if (len >= 8 && std::memcmp(data, "\211PNG\r\n\032\n", 8) == 0) plan = plan_png(data,len,rgba);
    else if (data[0] == 0xff && data[1] == 0xd8) plan = plan_jpeg(data,len,rgba);
    else if (len >= 6 && (std::memcmp(data, "GIF87a", 6) == 0 || std::memcmp(data, "GIF89a", 6) == 0)) plan = plan_remaining_codec(data,len,rgba,ImageDecodePlan::Codec::Gif);
    else if (len >= 4 && std::memcmp(data, "8BPS", 4) == 0) plan = plan_remaining_codec(data,len,rgba,ImageDecodePlan::Codec::Psd);
    else if (len >= 4 && std::memcmp(data, "\x53\x80\xf6\x34", 4) == 0) plan = plan_remaining_codec(data,len,rgba,ImageDecodePlan::Codec::Pic);
    else if ((len >= 10 && std::memcmp(data, "#?RADIANCE", 10) == 0) ||
             (len >= 6 && std::memcmp(data, "#?RGBE", 6) == 0)) plan = plan_remaining_codec(data,len,rgba,ImageDecodePlan::Codec::Hdr);
    else if (data[0] == 'B' && data[1] == 'M') plan = plan_simple_codec(data,len,rgba,ImageDecodePlan::Codec::Bmp);
    else if (data[0] == 'P' && (data[1] == '5' || data[1] == '6')) plan = plan_simple_codec(data,len,rgba,ImageDecodePlan::Codec::Pnm);
    else {
        stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
        if (len >= 18 && stbi__tga_test(&context)) plan = plan_simple_codec(data,len,rgba,ImageDecodePlan::Codec::Tga);
        else throw foxburrow::RequestInvalid("image_io: no funded allocation plan for this image format");
    }
    if (const auto limit = max_input_edge_limit(); limit > 0 && (plan.width > limit || plan.height > limit))
        throw foxburrow::RequestInvalid("image_io: source exceeds configured max_input_edge");
    return plan;
}
torch::Tensor decode_image_bytes(const std::uint8_t* data, std::size_t len,
                                const ImageDecodePlan& plan, const ImageStorageAllocator& allocate) {
    if (!allocate || codec_allocations || !data || len > INT_MAX) throw std::logic_error("image_io: invalid funded decoder scope");
    CodecAllocationScope scope{allocate, {}, {}, 0, plan.peak_bytes};
    struct Active { explicit Active(CodecAllocationScope& s) { codec_allocations = &s; } ~Active() { codec_allocations = nullptr; } } active(scope);
    stbi__context context; stbi__start_mem(&context, data, static_cast<int>(len));
    int width = 0, height = 0, channels = 0; stbi__result_info info{}; info.bits_per_channel = 8;
    void* raw = nullptr;
    const int desired = plan.prefer_rgba ? 4 : 0;
    switch (plan.codec) {
        case ImageDecodePlan::Codec::Png: raw = stbi__png_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Jpeg: raw = stbi__jpeg_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Bmp: raw = stbi__bmp_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Tga: raw = stbi__tga_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Pnm: raw = stbi__pnm_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Gif: raw = stbi__gif_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Psd: raw = stbi__psd_load(&context,&width,&height,&channels,desired,&info,8); break;
        case ImageDecodePlan::Codec::Pic: raw = stbi__pic_load(&context,&width,&height,&channels,desired,&info); break;
        case ImageDecodePlan::Codec::Hdr: {
            auto* floats = stbi__hdr_load(&context,&width,&height,&channels,desired,&info);
            raw = stbi__hdr_to_ldr(floats, width, height, desired ? desired : channels);
            break;
        }
    }
    if (raw && info.bits_per_channel == 16)
        raw = stbi__convert_16_to_8(static_cast<stbi__uint16*>(raw), width, height, plan.prefer_rgba ? 4 : channels);
    if (scope.failure) std::rethrow_exception(scope.failure);
    if (!raw) throw foxburrow::RequestInvalid(std::string("image_io: decode failed: ") + stbi_failure_reason());
    const auto found = scope.live.find(raw);
    if (width != plan.width || height != plan.height || (plan.prefer_rgba ? 4 : channels) != plan.channels ||
        found == scope.live.end() || found->second->capacity() != plan.output_bytes || scope.live.size() != 1)
        throw std::logic_error("image_io: decoder allocation plan/output mismatch");
    auto owner = found->second;
    return torch::from_blob(raw, {height,width,plan.channels}, [owner = std::move(owner)](void*) {},
                            torch::TensorOptions().dtype(torch::kUInt8));
}
