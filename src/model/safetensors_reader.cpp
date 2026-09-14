#include "safetensors_reader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kMaxSafetensors = 512;

struct JsonCursor {
    const char *p;
    const char *end;
};

static void skip_ws(JsonCursor *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) {
        ++c->p;
    }
}

static int expect_char(JsonCursor *c, char ch) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != ch) {
        return -1;
    }
    ++c->p;
    return 0;
}

static int parse_string(JsonCursor *c, std::string *out) {
    skip_ws(c);
    if (c->p >= c->end || *c->p != '"') {
        return -1;
    }
    ++c->p;
    out->clear();
    while (c->p < c->end) {
        const char ch = *c->p++;
        if (ch == '"') {
            return 0;
        }
        if (ch == '\\') {
            if (c->p >= c->end) {
                return -1;
            }
            out->push_back(*c->p++);
            continue;
        }
        out->push_back(ch);
    }
    return -1;
}

static int parse_int64(JsonCursor *c, int64_t *out) {
    skip_ws(c);
    if (c->p >= c->end || (*c->p != '-' && (*c->p < '0' || *c->p > '9'))) {
        return -1;
    }
    char *end_ptr = nullptr;
    const long long value = std::strtoll(c->p, &end_ptr, 10);
    if (end_ptr == c->p) {
        return -1;
    }
    c->p = end_ptr;
    *out = static_cast<int64_t>(value);
    return 0;
}

static int skip_json_value(JsonCursor *c);

static int skip_json_object(JsonCursor *c) {
    if (expect_char(c, '{') != 0) {
        return -1;
    }
    skip_ws(c);
    if (c->p < c->end && *c->p == '}') {
        ++c->p;
        return 0;
    }
    while (c->p < c->end) {
        std::string key;
        if (parse_string(c, &key) != 0) {
            return -1;
        }
        if (expect_char(c, ':') != 0) {
            return -1;
        }
        if (skip_json_value(c) != 0) {
            return -1;
        }
        skip_ws(c);
        if (c->p >= c->end) {
            return -1;
        }
        if (*c->p == '}') {
            ++c->p;
            return 0;
        }
        if (*c->p != ',') {
            return -1;
        }
        ++c->p;
    }
    return -1;
}

static int skip_json_array(JsonCursor *c) {
    if (expect_char(c, '[') != 0) {
        return -1;
    }
    skip_ws(c);
    if (c->p < c->end && *c->p == ']') {
        ++c->p;
        return 0;
    }
    while (c->p < c->end) {
        if (skip_json_value(c) != 0) {
            return -1;
        }
        skip_ws(c);
        if (c->p >= c->end) {
            return -1;
        }
        if (*c->p == ']') {
            ++c->p;
            return 0;
        }
        if (*c->p != ',') {
            return -1;
        }
        ++c->p;
    }
    return -1;
}

static int skip_json_value(JsonCursor *c) {
    skip_ws(c);
    if (c->p >= c->end) {
        return -1;
    }
    const char ch = *c->p;
    if (ch == '{') {
        return skip_json_object(c);
    }
    if (ch == '[') {
        return skip_json_array(c);
    }
    if (ch == '"') {
        std::string dummy;
        return parse_string(c, &dummy);
    }
    if (ch == 't' || ch == 'f' || ch == 'n' || ch == '-' || (ch >= '0' && ch <= '9')) {
        while (c->p < c->end) {
            const char v = *c->p;
            if (v == ',' || v == '}' || v == ']' || v == ' ' || v == '\t' || v == '\n' ||
                v == '\r') {
                break;
            }
            ++c->p;
        }
        return 0;
    }
    return -1;
}

static int parse_int64_array(JsonCursor *c, std::vector<int64_t> *out) {
    out->clear();
    if (expect_char(c, '[') != 0) {
        return -1;
    }
    skip_ws(c);
    if (c->p < c->end && *c->p == ']') {
        ++c->p;
        return 0;
    }
    while (c->p < c->end) {
        int64_t value = 0;
        if (parse_int64(c, &value) != 0) {
            return -1;
        }
        out->push_back(value);
        skip_ws(c);
        if (c->p >= c->end) {
            return -1;
        }
        if (*c->p == ']') {
            ++c->p;
            return 0;
        }
        if (*c->p != ',') {
            return -1;
        }
        ++c->p;
    }
    return -1;
}

struct SafetensorsMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;
};

static int parse_tensor_entry(JsonCursor *c, SafetensorsMeta *meta) {
    if (expect_char(c, '{') != 0) {
        return -1;
    }
    meta->dtype.clear();
    meta->shape.clear();
    meta->data_begin = 0;
    meta->data_end = 0;

    skip_ws(c);
    if (c->p < c->end && *c->p == '}') {
        ++c->p;
        return -1;
    }

    while (c->p < c->end) {
        std::string key;
        if (parse_string(c, &key) != 0) {
            return -1;
        }
        if (expect_char(c, ':') != 0) {
            return -1;
        }
        if (key == "dtype") {
            if (parse_string(c, &meta->dtype) != 0) {
                return -1;
            }
        } else if (key == "shape") {
            if (parse_int64_array(c, &meta->shape) != 0) {
                return -1;
            }
        } else if (key == "data_offsets") {
            std::vector<int64_t> offsets;
            if (parse_int64_array(c, &offsets) != 0 || offsets.size() != 2) {
                return -1;
            }
            if (offsets[0] < 0 || offsets[1] < offsets[0]) {
                return -1;
            }
            meta->data_begin = static_cast<uint64_t>(offsets[0]);
            meta->data_end = static_cast<uint64_t>(offsets[1]);
        } else {
            if (skip_json_value(c) != 0) {
                return -1;
            }
        }
        skip_ws(c);
        if (c->p >= c->end) {
            return -1;
        }
        if (*c->p == '}') {
            ++c->p;
            break;
        }
        if (*c->p != ',') {
            return -1;
        }
        ++c->p;
    }

    if (meta->dtype.empty() || meta->shape.empty() || meta->data_end <= meta->data_begin) {
        return -1;
    }
    return 0;
}

static int parse_header_tensors(const char *json, size_t json_len,
                                std::vector<SafetensorsMeta> *out) {
    out->clear();
    JsonCursor cursor{json, json + json_len};
    if (expect_char(&cursor, '{') != 0) {
        return -1;
    }
    skip_ws(&cursor);
    if (cursor.p < cursor.end && *cursor.p == '}') {
        return -1;
    }

    while (cursor.p < cursor.end) {
        std::string name;
        if (parse_string(&cursor, &name) != 0) {
            return -1;
        }
        if (expect_char(&cursor, ':') != 0) {
            return -1;
        }
        if (name.rfind("__", 0) == 0) {
            if (skip_json_value(&cursor) != 0) {
                return -1;
            }
        } else {
            if (static_cast<int>(out->size()) >= kMaxSafetensors) {
                return -1;
            }
            SafetensorsMeta meta;
            meta.name = name;
            if (parse_tensor_entry(&cursor, &meta) != 0) {
                return -1;
            }
            out->push_back(std::move(meta));
        }
        skip_ws(&cursor);
        if (cursor.p >= cursor.end) {
            return -1;
        }
        if (*cursor.p == '}') {
            ++cursor.p;
            return out->empty() ? -1 : 0;
        }
        if (*cursor.p != ',') {
            return -1;
        }
        ++cursor.p;
    }
    return -1;
}

static char *duplicate_c_string(const std::string &text) {
    char *copy = static_cast<char *>(std::malloc(text.size() + 1));
    if (copy == nullptr) {
        return nullptr;
    }
    std::memcpy(copy, text.c_str(), text.size() + 1);
    return copy;
}

static int64_t shape_numel(const std::vector<int64_t> &shape) {
    int64_t numel = 1;
    for (int64_t dim : shape) {
        if (dim <= 0) {
            return -1;
        }
        numel *= dim;
    }
    return numel;
}

// 磁盘 safetensors dtype -> 每元素字节。F32=4，F16/BF16=2；其它返回 -1。
static int disk_dtype_elem_bytes(const std::string &dtype) {
    if (dtype == "F32") {
        return 4;
    }
    if (dtype == "F16" || dtype == "BF16") {
        return 2;
    }
    return -1;
}

// IEEE float32 bits -> IEEE float16 bits（round-to-nearest-even）。
// 给 BF16 转 F16 用：先把 BF16 左移 16 位当成 f32，再走这里。
// 例：f32 1.0 的 bits 是 0x3F800000，输出 half bits 0x3C00（仍是 1.0）。
static uint16_t float_bits_to_fp16_bits(uint32_t f) {
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t abs_bits = f & 0x7fffffffu;

    // NaN / Inf
    if (abs_bits >= 0x7f800000u) {
        if (abs_bits > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u);
        }
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    // 溢出到 half Inf（>= 65536）
    if (abs_bits >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    // 正规数：half 最小正规 2^-14 对应 f32 exp 偏置后 0x38800000
    if (abs_bits >= 0x38800000u) {
        uint32_t rounded = abs_bits + 0x00001000u;
        if ((abs_bits & 0x00002fffu) == 0x00001000u) {
            // tie：已经是偶数尾数则不进位（round-to-nearest-even）
            rounded = abs_bits;
        }
        const uint16_t half = static_cast<uint16_t>(((rounded - 0x38000000u) >> 13) & 0x7fffu);
        return static_cast<uint16_t>(sign | half);
    }
    // 当前这个数的绝对值已经小于 F16 正规数能表示的最小值，大约是 6.1e-5。
    // 因为这里转的是模型权重，所以我们把这样的数存成 0。
    //
    // 举例：layer0 里有一项磁盘上的 BF16 值是 -2.6e-5，它的 bits 是 0xB7DB。
    // 正确结果应该是带符号的 0。旧的 denormal 分支把 23 位尾数 0xDB0000 只右移
    // 2 位，得到 0x36C000，再截成 16 位后变成 0xC000。0xC000 在 F16 里表示
    // -2.0，并不是一个很小的数。另一些权重截完低 16 位之后碰巧等于 Inf
    // 的编码 0x7C00。GPU 上那一项变成无穷，Linear 再一乘，22 层 prefill 的
    // logits 就全部变成 NaN。
    //
    // 因此这里不再试图收成 F16 非正规数。
    return sign;
}

// 例：BF16 0x3F80 是 1.0；左移 16 位得到 f32 1.0，再转成 half 0x3C00。
static uint16_t bf16_bits_to_fp16_bits(uint16_t bf16) {
    const uint32_t f32_bits = static_cast<uint32_t>(bf16) << 16;
    return float_bits_to_fp16_bits(f32_bits);
}

static int meta_to_host_tensor(const SafetensorsMeta &meta, const uint8_t *data_blob,
                               size_t data_blob_size, HostTensor *tensor) {
    const int disk_elem = disk_dtype_elem_bytes(meta.dtype);
    if (disk_elem < 0) {
        std::fprintf(stderr, "safetensors_read_file: unsupported dtype %s for tensor %s\n",
                     meta.dtype.c_str(), meta.name.c_str());
        return -1;
    }
    if (meta.data_end > data_blob_size) {
        return -1;
    }
    const int64_t numel = shape_numel(meta.shape);
    if (numel < 0) {
        return -1;
    }
    const size_t disk_bytes = static_cast<size_t>(meta.data_end - meta.data_begin);
    if (disk_bytes != static_cast<size_t>(numel) * static_cast<size_t>(disk_elem)) {
        return -1;
    }

    const WeightDtype stored_dtype = (meta.dtype == "F32") ? WEIGHT_DTYPE_F32 : WEIGHT_DTYPE_F16;
    const int stored_elem = weight_dtype_elem_bytes(stored_dtype);
    const size_t stored_bytes = static_cast<size_t>(numel) * static_cast<size_t>(stored_elem);

    std::memset(tensor, 0, sizeof(*tensor));
    tensor->name = duplicate_c_string(meta.name);
    if (tensor->name == nullptr) {
        return -1;
    }
    tensor->ndim = static_cast<int>(meta.shape.size());
    if (tensor->ndim <= 0 || tensor->ndim > 8) {
        free(tensor->name);
        return -1;
    }
    tensor->dims =
        static_cast<int64_t *>(std::malloc(static_cast<size_t>(tensor->ndim) * sizeof(int64_t)));
    if (tensor->dims == nullptr) {
        free(tensor->name);
        return -1;
    }
    for (int i = 0; i < tensor->ndim; ++i) {
        tensor->dims[i] = meta.shape[static_cast<size_t>(i)];
    }
    tensor->data = std::malloc(stored_bytes);
    if (tensor->data == nullptr) {
        free(tensor->name);
        free(tensor->dims);
        return -1;
    }
    tensor->dtype = stored_dtype;

    const uint8_t *src = data_blob + meta.data_begin;
    if (meta.dtype == "BF16") {
        // 磁盘 2 字节 BF16 -> host 2 字节 IEEE half。例：0x3F80 (1.0) -> 0x3C00 (1.0)。
        // 用 memcpy 取 src，避免 data_offsets 未对齐时 ARM 上 uint16_t* 别名 UB。
        uint16_t *fp16_dst = static_cast<uint16_t *>(tensor->data);
        for (int64_t i = 0; i < numel; ++i) {
            uint16_t bf16 = 0;
            std::memcpy(&bf16, src + static_cast<size_t>(i) * 2, sizeof(bf16));
            fp16_dst[i] = bf16_bits_to_fp16_bits(bf16);
        }
    } else {
        std::memcpy(tensor->data, src, stored_bytes);
    }
    return 0;
}

} // namespace

// 读 .safetensors 二进制，解析 header + data blob，产出 HostTensor 表（名称原样，无 HF 映射）。
//
// Big picture 里它在哪？
//   weight_loader_load_safetensors() -> [本函数] -> HostTensor[] -> weight_load_result_destroy 释放
//   本函数 own：calloc 出的 HostTensor 数组及其 name/dims/data；不 own ModelConfig（由 loader 另读
//   config.txt） 与 weight_loader_load_fixture 对照：fixture 走 manifest.txt + 分散
//   .f32；本函数走单文件 safetensors 格式 图纸：doc/design/phase2_lifecycle.md §6.1
//
// 函数内部顺序（逐步）：
//   例：文件含 embed shape [2,2]（F32 16B 或 F16 8B），layer0.w_q shape [4]
//   step 1. 打开 path，读前 8 字节 LE uint64 -> header_size；校验 file_size >= 8 + header_size
//   step 2. 读 header_size 字节 JSON -> parse_header_tensors（跳过 __metadata__，收集
//   dtype/shape/data_offsets） step 3. 读剩余字节 -> data_blob（与 header 里 offsets 相对） step 4.
//   calloc(metas.size()) HostTensor；逐条 meta_to_host_tensor
//   （F32/F16 memcpy；BF16 转成 F16；其它 dtype 失败）
//   step 5. *out_tensors / *out_num_tensors 交给调用方；失败时释放已分配项并返回 -1
//
// 调用契约：out_tensors 由调用方 free（经 weight_load_result_destroy）；path/out 指针非空；0 成功 /
// -1 失败
extern "C" int safetensors_read_file(const char *path, HostTensor **out_tensors,
                                     int *out_num_tensors) {
    // step 0：参数与输出初值
    if (path == nullptr || out_tensors == nullptr || out_num_tensors == nullptr) {
        return -1;
    }
    *out_tensors = nullptr;
    *out_num_tensors = 0;

    // step 1：打开文件，读 header 长度
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return -1;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    if (file_size < 8) {
        return -1;
    }
    in.seekg(0, std::ios::beg);

    uint64_t header_size = 0;
    if (!in.read(reinterpret_cast<char *>(&header_size), sizeof(header_size))) {
        return -1;
    }
    if (header_size == 0 || static_cast<std::streamoff>(8 + header_size) > file_size) {
        return -1;
    }

    // step 2：读 JSON header 并解析 tensor 元数据
    std::string header_json(static_cast<size_t>(header_size), '\0');
    if (!in.read(header_json.data(), static_cast<std::streamsize>(header_size))) {
        return -1;
    }

    // step 3：读 data blob（offsets 相对 blob 起点）
    const std::streamoff data_size = file_size - static_cast<std::streamoff>(8 + header_size);
    if (data_size < 0) {
        return -1;
    }
    std::vector<uint8_t> data_blob(static_cast<size_t>(data_size));
    if (data_size > 0) {
        if (!in.read(reinterpret_cast<char *>(data_blob.data()),
                     static_cast<std::streamsize>(data_size))) {
            return -1;
        }
    }

    std::vector<SafetensorsMeta> metas;
    if (parse_header_tensors(header_json.data(), header_json.size(), &metas) != 0) {
        return -1;
    }

    // step 4：逐 tensor 拷贝到 HostTensor
    HostTensor *tensors = static_cast<HostTensor *>(std::calloc(metas.size(), sizeof(HostTensor)));
    if (tensors == nullptr) {
        return -1;
    }

    for (size_t i = 0; i < metas.size(); ++i) {
        if (meta_to_host_tensor(metas[i], data_blob.data(), data_blob.size(), &tensors[i]) != 0) {
            for (size_t j = 0; j < i; ++j) {
                free(tensors[j].name);
                free(tensors[j].data);
                free(tensors[j].dims);
            }
            free(tensors);
            return -1;
        }
    }

    // step 5：输出所有权交给调用方
    *out_tensors = tensors;
    *out_num_tensors = static_cast<int>(metas.size());
    return 0;
}

static void safetensors_free_host_tensor_fields(HostTensor *tensor) {
    if (tensor == nullptr) {
        return;
    }
    free(tensor->name);
    free(tensor->data);
    free(tensor->dims);
    std::memset(tensor, 0, sizeof(*tensor));
}

static int meta_to_host_tensor_from_disk(const SafetensorsMeta &meta, const uint8_t *disk_data,
                                         size_t disk_bytes, HostTensor *tensor) {
    const int disk_elem = disk_dtype_elem_bytes(meta.dtype);
    if (disk_elem < 0) {
        std::fprintf(stderr, "safetensors_stream_file: unsupported dtype %s for tensor %s\n",
                     meta.dtype.c_str(), meta.name.c_str());
        return -1;
    }
    const int64_t numel = shape_numel(meta.shape);
    if (numel < 0) {
        return -1;
    }
    const size_t expected_disk_bytes = static_cast<size_t>(numel) * static_cast<size_t>(disk_elem);
    if (disk_bytes != expected_disk_bytes) {
        return -1;
    }

    const WeightDtype stored_dtype = (meta.dtype == "F32") ? WEIGHT_DTYPE_F32 : WEIGHT_DTYPE_F16;
    const int stored_elem = weight_dtype_elem_bytes(stored_dtype);
    const size_t stored_bytes = static_cast<size_t>(numel) * static_cast<size_t>(stored_elem);

    std::memset(tensor, 0, sizeof(*tensor));
    tensor->name = duplicate_c_string(meta.name.c_str());
    if (tensor->name == nullptr) {
        return -1;
    }
    tensor->ndim = static_cast<int>(meta.shape.size());
    if (tensor->ndim <= 0 || tensor->ndim > 8) {
        safetensors_free_host_tensor_fields(tensor);
        return -1;
    }
    tensor->dims =
        static_cast<int64_t *>(std::malloc(static_cast<size_t>(tensor->ndim) * sizeof(int64_t)));
    if (tensor->dims == nullptr) {
        safetensors_free_host_tensor_fields(tensor);
        return -1;
    }
    for (int i = 0; i < tensor->ndim; ++i) {
        tensor->dims[i] = meta.shape[static_cast<size_t>(i)];
    }
    tensor->data = std::malloc(stored_bytes);
    if (tensor->data == nullptr) {
        safetensors_free_host_tensor_fields(tensor);
        return -1;
    }
    tensor->dtype = stored_dtype;

    if (meta.dtype == "BF16") {
        uint16_t *fp16_dst = static_cast<uint16_t *>(tensor->data);
        for (int64_t i = 0; i < numel; ++i) {
            uint16_t bf16 = 0;
            std::memcpy(&bf16, disk_data + static_cast<size_t>(i) * 2, sizeof(bf16));
            fp16_dst[i] = bf16_bits_to_fp16_bits(bf16);
        }
    } else {
        std::memcpy(tensor->data, disk_data, stored_bytes);
    }
    return 0;
}

// 流式读 safetensors：循环里每次只持有当前这一张表。
//
// 它和 safetensors_read_file 读的是同一种文件，差别只在峰值。read_file 会把
// 整份 data blob 留在 host。create_model 此时已经 cudaMalloc 了约 2.1GB 权重槽。
// 若再保留一份 2.2GB 的文件副本，统一内存过不去。本函数读完一张之后，调用
// 参数 callback 指向的那个函数，等它返回就把这张表的 host 内存释放掉。
// 峰值大约是 GPU 权重加上当前最大的一张表，例如 embed 大约 125MB。
//
// 注意：它不决定 session 池有多大。max_seq_len 仍然由 create_model 的配置决定。
extern "C" int safetensors_stream_file(const char *path, SafetensorsStreamCallback callback,
                                       void *user_data) {
    if (path == nullptr || callback == nullptr) {
        return -1;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return -1;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    if (file_size < 8) {
        return -1;
    }
    in.seekg(0, std::ios::beg);

    uint64_t header_size = 0;
    if (!in.read(reinterpret_cast<char *>(&header_size), sizeof(header_size))) {
        return -1;
    }
    if (header_size == 0 || static_cast<std::streamoff>(8 + header_size) > file_size) {
        return -1;
    }

    std::string header_json(static_cast<size_t>(header_size), '\0');
    if (!in.read(header_json.data(), static_cast<std::streamsize>(header_size))) {
        return -1;
    }

    std::vector<SafetensorsMeta> metas;
    if (parse_header_tensors(header_json.data(), header_json.size(), &metas) != 0) {
        return -1;
    }

    const int64_t data_base = static_cast<int64_t>(8 + header_size);
    for (const SafetensorsMeta &meta : metas) {
        const size_t disk_bytes = static_cast<size_t>(meta.data_end - meta.data_begin);
        std::vector<uint8_t> disk_buf(disk_bytes);
        in.seekg(data_base + static_cast<std::streamoff>(meta.data_begin), std::ios::beg);
        if (disk_bytes > 0 && !in.read(reinterpret_cast<char *>(disk_buf.data()),
                                       static_cast<std::streamsize>(disk_bytes))) {
            return -1;
        }

        HostTensor hf_tensor{};
        if (meta_to_host_tensor_from_disk(meta, disk_buf.data(), disk_bytes, &hf_tensor) != 0) {
            safetensors_free_host_tensor_fields(&hf_tensor);
            return -1;
        }

        // 这里就是把当前这张表交给调用方。callback 是函数指针，不是对象。
        // 整模路径里它指向 hf_stream_load_callback；user_data 指向那个函数要用的
        // HfStreamLoadCtx。调用返回后下一行立刻释放 hf_tensor，所以被调用的函数
        // 必须在返回前把需要留下的数据拷走。
        const int cb_rc = callback(&hf_tensor, user_data);
        safetensors_free_host_tensor_fields(&hf_tensor);
        if (cb_rc != 0) {
            return cb_rc < 0 ? -1 : 0;
        }
    }
    return 0;
}
