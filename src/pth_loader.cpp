#include "foxburrow/pth_loader.hpp"
#include "foxburrow/model_file_unreadable.hpp"

#include <ATen/ATen.h>
#include <caffe2/serialize/inline_container.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace foxburrow {

namespace {

// Keep the ZIP reader on the exact descriptor whose version authorized the
// cache key. Reopening a path after a loader-gate wait can read another model.
class VersionedPthReader final : public caffe2::serialize::ReadAdapterInterface {
public:
    VersionedPthReader(const std::filesystem::path& path,
                       std::optional<FileVersion> expected)
        : path_(path) {
        fd_ = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw_model_file_error(errno, path_, "open");
        try {
            const auto version = descriptor_version_now(fd_, path_);
            if (!std::in_range<std::size_t>(version.size))
                throw JobFailure(ErrorReason::ModelUnusable, "pth source size out of range: " + path_.string());
            if (expected && version != *expected)
                throw_model_file_changed(path_, "pth source differs from resolved content: " + path_.string());
            version_ = version;
        } catch (...) {
            ::close(fd_);
            fd_ = -1;
            throw;
        }
    }
    ~VersionedPthReader() override { if (fd_ >= 0) ::close(fd_); }
    VersionedPthReader(const VersionedPthReader&) = delete;
    VersionedPthReader& operator=(const VersionedPthReader&) = delete;

    std::size_t size() const override { return static_cast<std::size_t>(version_.size); }
    std::size_t read(std::uint64_t position, void* buffer, std::size_t bytes,
                     const char*) const override {
        if (position > size() || bytes > size() - static_cast<std::size_t>(position))
            throw std::runtime_error("pth read exceeds source size: " + path_.string());
        auto* output = static_cast<char*>(buffer);
        std::size_t done = 0;
        while (done < bytes) {
            const auto chunk = std::min<std::size_t>(bytes - done, 1U << 20);
            const auto count = ::pread(fd_, output + done, chunk,
                                       static_cast<off_t>(position + done));
            if (count < 0) {
                if (errno == EINTR) continue;
                throw_model_file_error(errno, path_, "pread");
            }
            if (count == 0)
                throw_model_file_changed(path_, "pth source truncated while reading: " + path_.string());
            done += static_cast<std::size_t>(count);
        }
        return done;
    }
    void require_unchanged() const {
        const auto now = model_file_version_now(path_);   // (gone from its path while read: typed)
        if (descriptor_version_now(fd_, path_) != version_ || *now != version_)
            throw_model_file_changed(path_, "pth source changed while reading: " + path_.string());
    }

private:
    std::filesystem::path path_;
    FileVersion version_{};
    int fd_ = -1;
};

// ---------------------------------------------------------------------------
// Mini pickle interpreter for `torch.save(state_dict, ...)` files.
//
// libtorch ships `torch::jit::readArchiveAndTensors` and `pickle_load`, but
// both special-case `collections.OrderedDict` REDUCE to replace it with None
// (unpickler.cpp:798-807). That makes them unusable for Python state-dict
// .pth files, which wrap the actual tensors in an OrderedDict.
//
// This interpreter walks the pickle opcodes ourselves, mirroring what
// `torch.load` does in Python: REDUCE on OrderedDict returns an empty dict;
// REDUCE on `_rebuild_tensor_v2` builds an at::Tensor from a storage ref +
// offset/size/stride; BINPERSID resolves to storage bytes via a callback that
// reads the corresponding `archive/data/{idx}` record from the ZIP.
//
// Scope: only the opcodes that actually appear in protocol-2 state-dict
// pickles are implemented. If a new field shows up (e.g. quantized tensors,
// sparse, parameters), extend the GLOBAL handler and add the opcode.
// ---------------------------------------------------------------------------

enum class Op : uint8_t {
    MARK            = '(',
    EMPTY_TUPLE     = ')',
    STOP            = '.',
    BININT          = 'J',
    BININT1         = 'K',
    BININT2         = 'M',
    NONE            = 'N',
    BINPERSID       = 'Q',
    REDUCE          = 'R',
    BINUNICODE      = 'X',
    EMPTY_LIST      = ']',
    EMPTY_DICT      = '}',
    BINPUT          = 'q',
    LONG_BINPUT     = 'r',
    SETITEMS        = 'u',
    BINGET          = 'h',
    LONG_BINGET     = 'j',
    SETITEM         = 's',
    TUPLE           = 't',
    GLOBAL          = 'c',
    LONG1           = 0x8a,
    LONG4           = 0x8b,
    SHORT_BINUNICODE = 0x8c,
    BINUNICODE8     = 0x8d,
    PROTO           = 0x80,
    NEWOBJ          = 0x81,
    EMPTY_SET       = 0x8f,
    TUPLE1          = 0x85,
    TUPLE2          = 0x86,
    TUPLE3          = 0x87,
    NEWTRUE         = 0x88,
    NEWFALSE        = 0x89,
    BUILD           = 'b',
    APPEND          = 'a',
    APPENDS         = 'e',
    BINFLOAT        = 'G',
    LIST            = 'l',
    DICT            = 'd',
};

// "Globally pushed function reference" — what a GLOBAL opcode produces. We
// stash a tag describing what to do when REDUCE pops its tuple-arg.
enum class GlobalKind {
    Unknown,
    OrderedDict,              // → returns empty GenericDict on REDUCE
    RebuildTensorV2,          // → builds an at::Tensor from (storage, offset, size, stride, requires_grad, backward_hooks)
    RebuildParameter,         // → unwraps to the underlying tensor on REDUCE
    Storage,                  // a torch.{Float,Half,BFloat16,Double,...}Storage class — used in BINPERSID
    Device,                   // → returns a c10::Device string
    Builtin,                  // unused tag; placeholder for known no-ops
};

struct GlobalRef {
    GlobalKind kind = GlobalKind::Unknown;
    // For Storage globals only: the ScalarType the storage represents.
    c10::ScalarType storage_dtype = c10::kFloat;
    // For unrecognized globals, keep the qualified name for error messages.
    std::string module;
    std::string klass;
};

// Map a python storage class name (e.g. "FloatStorage", "BFloat16Storage")
// to a c10::ScalarType. Returns std::nullopt for unknown names.
std::optional<c10::ScalarType> storage_class_to_dtype(const std::string& name) {
    if (name == "FloatStorage")      return c10::kFloat;
    if (name == "DoubleStorage")     return c10::kDouble;
    if (name == "HalfStorage")       return c10::kHalf;
    if (name == "BFloat16Storage")   return c10::kBFloat16;
    if (name == "ByteStorage")       return c10::kByte;
    if (name == "CharStorage")       return c10::kChar;
    if (name == "ShortStorage")      return c10::kShort;
    if (name == "IntStorage")        return c10::kInt;
    if (name == "LongStorage")       return c10::kLong;
    if (name == "BoolStorage")       return c10::kBool;
    return std::nullopt;
}

// The value type on our pickle stack. We use libtorch's IValue for most
// things and tack on GlobalRef as a separate carrier (not representable as
// an IValue). The pickle protocol uses TUPLE/EMPTY_TUPLE around a function
// reference and its args before REDUCE, so a GlobalRef needs to live on the
// stack just like any other value.
using PickleValue = std::variant<c10::IValue, GlobalRef>;

struct Interpreter {
    const std::uint8_t* p_;
    const std::uint8_t* end_;
    std::vector<PickleValue> stack_;
    std::vector<size_t> marks_;
    std::vector<PickleValue> memo_;  // BINPUT slot → value
    std::function<at::Tensor(const std::string& key,
                             c10::ScalarType dtype,
                             int64_t nelems)> read_storage_;

    explicit Interpreter(const std::uint8_t* data, size_t sz,
                         decltype(read_storage_) f)
        : p_(data), end_(data + sz), read_storage_(std::move(f)) {}

    [[noreturn]] void die(const std::string& msg) {
        throw std::runtime_error("pth pickle interpreter: " + msg);
    }

    void need(size_t n) {
        if (size_t(end_ - p_) < n) die("unexpected EOF");
    }

    template <typename T> T read_le() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }

    std::string read_line() {
        const auto* nl = static_cast<const std::uint8_t*>(std::memchr(p_, '\n', end_ - p_));
        if (!nl) die("missing newline");
        std::string s(reinterpret_cast<const char*>(p_), nl - p_);
        p_ = nl + 1;
        return s;
    }

    std::string read_bytes(size_t n) {
        need(n);
        std::string s(reinterpret_cast<const char*>(p_), n);
        p_ += n;
        return s;
    }

    void push(PickleValue v) { stack_.push_back(std::move(v)); }
    PickleValue pop() {
        if (stack_.empty()) die("stack underflow");
        auto v = std::move(stack_.back());
        stack_.pop_back();
        return v;
    }
    PickleValue& top() {
        if (stack_.empty()) die("stack underflow");
        return stack_.back();
    }

    void put_memo(size_t slot) {
        if (memo_.size() <= slot) memo_.resize(slot + 1);
        if (stack_.empty()) die("BINPUT with empty stack");
        memo_[slot] = stack_.back();
    }
    void get_memo(size_t slot) {
        if (slot >= memo_.size()) die("BINGET out of range");
        push(memo_[slot]);
    }

    // ---- IValue helpers ----
    c10::IValue& ivalue(PickleValue& v) {
        if (!std::holds_alternative<c10::IValue>(v)) die("expected IValue");
        return std::get<c10::IValue>(v);
    }

    // Convert what's on the pickle stack into an IValue tuple (consumes back
    // marker). `arg` is for diagnostics.
    std::vector<c10::IValue> pop_tuple_args(const c10::IValue& tuple_arg, const char* arg) {
        if (!tuple_arg.isTuple())
            die(std::string(arg) + " REDUCE arg not a tuple");
        auto t = tuple_arg.toTuple();
        return std::vector<c10::IValue>(t->elements().begin(), t->elements().end());
    }

    // Handle a GLOBAL whose name we recognize: when REDUCE pops its arg
    // tuple, dispatch by the tag we stashed.
    PickleValue resolve_global(const std::string& mod, const std::string& klass) {
        GlobalRef g;
        g.module = mod;
        g.klass  = klass;
        if (mod == "collections" && klass == "OrderedDict") {
            g.kind = GlobalKind::OrderedDict;
        } else if (mod == "torch._utils" && klass == "_rebuild_tensor_v2") {
            g.kind = GlobalKind::RebuildTensorV2;
        } else if (mod == "torch._utils" && klass == "_rebuild_parameter") {
            g.kind = GlobalKind::RebuildParameter;
        } else if (mod == "torch" && klass == "device") {
            g.kind = GlobalKind::Device;
        } else if (mod == "torch") {
            if (auto dt = storage_class_to_dtype(klass)) {
                g.kind = GlobalKind::Storage;
                g.storage_dtype = *dt;
            }
        }
        return PickleValue(g);
    }

    // REDUCE handler: dispatch on the global's tag.
    void do_reduce(GlobalRef& g, c10::IValue arg) {
        switch (g.kind) {
            case GlobalKind::OrderedDict: {
                // Python: OrderedDict() — arg is empty tuple. Return empty dict.
                push(c10::IValue(c10::impl::GenericDict(
                    c10::AnyType::get(), c10::AnyType::get())));
                return;
            }
            case GlobalKind::RebuildTensorV2: {
                // arg = (storage_tensor, storage_offset, size, stride,
                //        requires_grad, backward_hooks, metadata?)
                auto args = pop_tuple_args(arg, "_rebuild_tensor_v2");
                if (args.size() < 4) die("_rebuild_tensor_v2: too few args");
                if (!args[0].isTensor()) die("_rebuild_tensor_v2: storage arg not a Tensor (got from BINPERSID)");
                auto storage_tensor = args[0].toTensor();
                int64_t offset = args[1].toInt();

                auto to_ints = [&](const c10::IValue& v) {
                    std::vector<int64_t> out;
                    if (v.isTuple()) {
                        for (const auto& e : v.toTupleRef().elements())
                            out.push_back(e.toInt());
                    } else if (v.isList()) {
                        for (const auto& e : v.toListRef()) out.push_back(e.toInt());
                    } else {
                        die("_rebuild_tensor_v2: size/stride neither tuple nor list");
                    }
                    return out;
                };
                auto size   = to_ints(args[2]);
                auto stride = to_ints(args[3]);
                if (size.size() != stride.size()) die("_rebuild_tensor_v2: size/stride rank mismatch");
                // BOUNDS: offset + the maximal linear index must fit the storage,
                // or a malformed .pth reads past the buffer instead of failing.
                {
                    int64_t maxidx = offset;
                    int64_t numel = 1;
                    const int64_t cap = storage_tensor.numel();
                    for (std::size_t i = 0; i < size.size(); ++i) {
                        if (size[i] < 0 || stride[i] < 0) die("_rebuild_tensor_v2: negative size/stride");
                        if (size[i] > cap) die("_rebuild_tensor_v2: dimension exceeds storage");
                        int64_t term = 0;
                        if (__builtin_mul_overflow(numel, size[i], &numel)
                            || (size[i] > 0 && (__builtin_mul_overflow(size[i] - 1, stride[i], &term)
                                                || __builtin_add_overflow(maxidx, term, &maxidx))))
                            die("_rebuild_tensor_v2: size/stride arithmetic overflows int64");
                    }
                    if (offset < 0 || (numel > 0 && maxidx + 1 > storage_tensor.numel()))
                        die("_rebuild_tensor_v2: view exceeds storage (" + std::to_string(maxidx + 1)
                            + " > " + std::to_string(storage_tensor.numel()) + " elements)");
                }
                auto opts = storage_tensor.options();
                auto t = at::empty({0}, opts).set_(
                    storage_tensor.storage(),
                    /*storage_offset=*/offset,
                    /*sizes=*/size,
                    /*strides=*/stride);
                push(c10::IValue(t));
                return;
            }
            case GlobalKind::RebuildParameter: {
                // arg = (tensor, requires_grad, backward_hooks)
                auto args = pop_tuple_args(arg, "_rebuild_parameter");
                if (args.empty() || !args[0].isTensor())
                    die("_rebuild_parameter: missing tensor arg");
                push(c10::IValue(args[0].toTensor()));
                return;
            }
            case GlobalKind::Device: {
                // arg = (device_string,) — unused for state dicts but keep
                // a roundtrip so unrelated REDUCEs don't crash.
                auto args = pop_tuple_args(arg, "torch.device");
                std::string ds = args.empty() ? "cpu" : args[0].toStringRef();
                push(c10::IValue(ds));
                return;
            }
            case GlobalKind::Storage:
            case GlobalKind::Builtin:
            case GlobalKind::Unknown:
            default:
                die("REDUCE on unsupported global " + g.module + "." + g.klass);
        }
    }

    // BINPERSID handler. The arg is on the stack as a TUPLE that looks like:
    //   ("storage", <StorageGlobal>, "<archive_key>", <torch.device>, <num_elements>)
    // Resolve the storage record from the ZIP via the callback and push a
    // 1-D Tensor wrapping the bytes.
    void do_binpersid() {
        auto pv = pop();
        if (!std::holds_alternative<c10::IValue>(pv))
            die("BINPERSID with non-IValue tuple");
        auto& iv = std::get<c10::IValue>(pv);
        if (!iv.isTuple()) die("BINPERSID arg not a tuple");
        auto tup = iv.toTuple();
        const auto& el = tup->elements();
        if (el.size() < 5) die("BINPERSID tuple too short");
        // el[0] = "storage", el[1] = <GlobalRef to FloatStorage etc.>,
        // el[2] = archive key, el[3] = device (string after our patch),
        // el[4] = num elements.
        if (!el[0].isString() || el[0].toStringRef() != "storage")
            die("BINPERSID first arg != \"storage\"");
        // el[1] should have been a GlobalRef when it landed on the stack — but
        // tuples store IValues. We routed Storage globals through the
        // resolve_global path which produces a GlobalRef, NOT an IValue. We
        // need a way to carry it through a tuple… so storage globals are
        // serialized as a String IValue "torch::<dtype>" instead, on the GLOBAL
        // handler. See encode_global_as_ivalue below.
        if (!el[1].isString()) die("BINPERSID storage class slot not string-encoded");
        const std::string sclass = el[1].toStringRef();
        std::optional<c10::ScalarType> dtype;
        if (sclass.rfind("torch::", 0) == 0) {
            dtype = storage_class_to_dtype(sclass.substr(7));
        }
        if (!dtype) die("BINPERSID unknown storage class " + sclass);
        const std::string& key = el[2].toStringRef();
        int64_t n = el[4].toInt();

        auto t = read_storage_(key, *dtype, n);
        push(c10::IValue(t));
    }

    // Trick: when a GLOBAL points to a torch.{...}Storage class, we never need
    // it as a "real" callable. It only ever appears inside the BINPERSID
    // tuple as the storage's dtype. So we encode it as a string IValue
    // "torch::FloatStorage" etc., letting it ride through tuples cleanly.
    PickleValue encode_global_as_ivalue(const std::string& mod, const std::string& klass) {
        if (mod == "torch") {
            if (auto dt = storage_class_to_dtype(klass)) {
                (void)dt;
                return c10::IValue(std::string("torch::") + klass);
            }
        }
        return resolve_global(mod, klass);
    }

    void run() {
        while (p_ < end_) {
            auto op = static_cast<Op>(*p_++);
            switch (op) {
                case Op::PROTO: need(1); ++p_; break;
                case Op::STOP: return;
                case Op::NONE: push(c10::IValue()); break;
                case Op::NEWTRUE: push(c10::IValue(true)); break;
                case Op::NEWFALSE: push(c10::IValue(false)); break;

                case Op::EMPTY_DICT:
                    push(c10::IValue(c10::impl::GenericDict(
                        c10::AnyType::get(), c10::AnyType::get())));
                    break;
                case Op::EMPTY_LIST:
                    push(c10::IValue(c10::impl::GenericList(c10::AnyType::get())));
                    break;
                case Op::EMPTY_TUPLE:
                    push(c10::IValue(c10::ivalue::Tuple::create({})));
                    break;
                case Op::EMPTY_SET:
                    push(c10::IValue());  // sets unused in state_dicts
                    break;

                case Op::MARK:
                    marks_.push_back(stack_.size());
                    break;

                case Op::BININT1:  need(1); push(c10::IValue(int64_t(*p_++))); break;
                case Op::BININT2: {
                    need(2);
                    uint16_t v;
                    std::memcpy(&v, p_, 2); p_ += 2;
                    push(c10::IValue(int64_t(v)));
                    break;
                }
                case Op::BININT: {
                    need(4);
                    int32_t v;
                    std::memcpy(&v, p_, 4); p_ += 4;
                    push(c10::IValue(int64_t(v)));
                    break;
                }
                case Op::LONG1: {
                    need(1);
                    int len = *p_++;
                    need(len);
                    if (len > 8) die("LONG1: integer length " + std::to_string(len) + " > 8 (out of int64 range)");  // audit
                    // little-endian signed
                    int64_t v = 0;
                    for (int i = len - 1; i >= 0; --i) v = (v << 8) | p_[i];
                    if (len > 0 && (p_[len - 1] & 0x80)) {
                        // sign-extend
                        for (int i = len; i < 8; ++i) v |= int64_t(0xFF) << (i * 8);
                    }
                    p_ += len;
                    push(c10::IValue(v));
                    break;
                }
                case Op::LONG4: {
                    need(4);
                    uint32_t len;
                    std::memcpy(&len, p_, 4); p_ += 4;
                    need(len);
                    if (len > 8) die("LONG4: integer length " + std::to_string(len) + " > 8 (out of int64 range)");  // audit: was silent v=0
                    int64_t v = 0;
                    for (int i = int(len) - 1; i >= 0; --i) v = (v << 8) | p_[i];
                    if (len > 0 && (p_[len - 1] & 0x80)) {
                        // sign-extend, as LONG1 does: a negative long via LONG4
                        // decoded as a large positive otherwise
                        for (int i = int(len); i < 8; ++i) v |= int64_t(0xFF) << (i * 8);
                    }
                    p_ += len;
                    push(c10::IValue(v));
                    break;
                }
                case Op::BINFLOAT: {
                    need(8);
                    // BINFLOAT is BIG-endian.
                    uint8_t buf[8];
                    for (int i = 0; i < 8; ++i) buf[i] = p_[7 - i];
                    p_ += 8;
                    double d;
                    std::memcpy(&d, buf, 8);
                    push(c10::IValue(d));
                    break;
                }

                case Op::BINUNICODE: {
                    need(4);
                    uint32_t len;
                    std::memcpy(&len, p_, 4); p_ += 4;
                    push(c10::IValue(read_bytes(len)));
                    break;
                }
                case Op::SHORT_BINUNICODE: {
                    need(1);
                    uint8_t len = *p_++;
                    push(c10::IValue(read_bytes(len)));
                    break;
                }
                case Op::BINUNICODE8: {
                    need(8);
                    uint64_t len;
                    std::memcpy(&len, p_, 8); p_ += 8;
                    push(c10::IValue(read_bytes(len)));
                    break;
                }

                case Op::GLOBAL: {
                    auto mod   = read_line();
                    auto klass = read_line();
                    push(encode_global_as_ivalue(mod, klass));
                    break;
                }

                case Op::BINPUT:     need(1); put_memo(*p_++); break;
                case Op::LONG_BINPUT: {
                    need(4);
                    uint32_t slot;
                    std::memcpy(&slot, p_, 4); p_ += 4;
                    put_memo(slot);
                    break;
                }
                case Op::BINGET:     need(1); get_memo(*p_++); break;
                case Op::LONG_BINGET: {
                    need(4);
                    uint32_t slot;
                    std::memcpy(&slot, p_, 4); p_ += 4;
                    get_memo(slot);
                    break;
                }

                case Op::TUPLE1: {
                    auto a = pop();
                    if (!std::holds_alternative<c10::IValue>(a))
                        die("TUPLE1 with non-IValue element");
                    push(c10::IValue(c10::ivalue::Tuple::create(
                        {std::get<c10::IValue>(a)})));
                    break;
                }
                case Op::TUPLE2: {
                    auto b = pop(); auto a = pop();
                    push(c10::IValue(c10::ivalue::Tuple::create(
                        {std::get<c10::IValue>(a), std::get<c10::IValue>(b)})));
                    break;
                }
                case Op::TUPLE3: {
                    auto c = pop(); auto b = pop(); auto a = pop();
                    push(c10::IValue(c10::ivalue::Tuple::create(
                        {std::get<c10::IValue>(a), std::get<c10::IValue>(b),
                         std::get<c10::IValue>(c)})));
                    break;
                }
                case Op::TUPLE: {
                    if (marks_.empty()) die("TUPLE without MARK");
                    size_t mark = marks_.back();
                    marks_.pop_back();
                    if (mark > stack_.size()) die("TUPLE with invalid mark");
                    std::vector<c10::IValue> elems;
                    elems.reserve(stack_.size() - mark);
                    for (size_t i = mark; i < stack_.size(); ++i) {
                        if (!std::holds_alternative<c10::IValue>(stack_[i]))
                            die("TUPLE contains non-IValue element");
                        elems.push_back(std::move(std::get<c10::IValue>(stack_[i])));
                    }
                    stack_.resize(mark);
                    push(c10::IValue(c10::ivalue::Tuple::create(std::move(elems))));
                    break;
                }

                case Op::LIST: {
                    if (marks_.empty()) die("LIST without MARK");
                    size_t mark = marks_.back();
                    marks_.pop_back();
                    if (mark > stack_.size()) die("LIST with invalid mark");
                    auto lst = c10::impl::GenericList(c10::AnyType::get());
                    for (size_t i = mark; i < stack_.size(); ++i) {
                        if (!std::holds_alternative<c10::IValue>(stack_[i]))
                            die("LIST non-IValue");
                        lst.push_back(std::move(std::get<c10::IValue>(stack_[i])));
                    }
                    stack_.resize(mark);
                    push(c10::IValue(lst));
                    break;
                }
                case Op::DICT: {
                    if (marks_.empty()) die("DICT without MARK");
                    size_t mark = marks_.back();
                    marks_.pop_back();
                    if (mark > stack_.size()) die("DICT with invalid mark");
                    auto d = c10::impl::GenericDict(c10::AnyType::get(), c10::AnyType::get());
                    if ((stack_.size() - mark) % 2) die("DICT odd item count");
                    for (size_t i = mark; i < stack_.size(); i += 2) {
                        d.insert(std::get<c10::IValue>(stack_[i]),
                                 std::get<c10::IValue>(stack_[i + 1]));
                    }
                    stack_.resize(mark);
                    push(c10::IValue(d));
                    break;
                }

                case Op::SETITEM: {
                    auto val = pop(); auto key = pop();
                    auto& dict = top();
                    if (!std::holds_alternative<c10::IValue>(dict))
                        die("SETITEM target not an IValue");
                    auto& iv = std::get<c10::IValue>(dict);
                    if (!iv.isGenericDict()) die("SETITEM target not a dict");
                    iv.toGenericDict().insert(std::get<c10::IValue>(key),
                                              std::get<c10::IValue>(val));
                    break;
                }
                case Op::SETITEMS: {
                    if (marks_.empty()) die("SETITEMS without MARK");
                    size_t mark = marks_.back();
                    marks_.pop_back();
                    // Guard both the low side (mark==0 → mark-1 wraps to
                    // SIZE_MAX → wild OOB read) and the high side (a stale
                    // mark left above the current stack depth by an
                    // intervening pop).
                    if (mark < 1 || mark > stack_.size())
                        die("SETITEMS with invalid mark");
                    auto& dict = stack_[mark - 1];
                    if (!std::holds_alternative<c10::IValue>(dict))
                        die("SETITEMS target not an IValue");
                    auto& iv = std::get<c10::IValue>(dict);
                    if (!iv.isGenericDict()) die("SETITEMS target not a dict");
                    auto d = iv.toGenericDict();
                    for (size_t i = mark; i + 1 < stack_.size(); i += 2) {
                        d.insert(std::get<c10::IValue>(stack_[i]),
                                 std::get<c10::IValue>(stack_[i + 1]));
                    }
                    stack_.resize(mark);
                    break;
                }
                case Op::APPEND: {
                    auto val = pop();
                    auto& lst = top();
                    if (!std::holds_alternative<c10::IValue>(lst))
                        die("APPEND target not IValue");
                    auto& iv = std::get<c10::IValue>(lst);
                    if (!iv.isList()) die("APPEND target not list");
                    iv.toList().push_back(std::get<c10::IValue>(val));
                    break;
                }
                case Op::APPENDS: {
                    if (marks_.empty()) die("APPENDS without MARK");
                    size_t mark = marks_.back();
                    marks_.pop_back();
                    // Guard both the low side (mark==0 → mark-1 wraps to
                    // SIZE_MAX → wild OOB read) and the high side (a stale
                    // mark left above the current stack depth by an
                    // intervening pop).
                    if (mark < 1 || mark > stack_.size())
                        die("APPENDS with invalid mark");
                    auto& lst = stack_[mark - 1];
                    if (!std::holds_alternative<c10::IValue>(lst))
                        die("APPENDS target not IValue");
                    auto& iv = std::get<c10::IValue>(lst);
                    if (!iv.isList()) die("APPENDS target not list");
                    auto l = iv.toList();
                    for (size_t i = mark; i < stack_.size(); ++i) {
                        l.push_back(std::get<c10::IValue>(stack_[i]));
                    }
                    stack_.resize(mark);
                    break;
                }

                case Op::REDUCE: {
                    auto arg = pop();
                    auto callable = pop();
                    if (!std::holds_alternative<GlobalRef>(callable))
                        die("REDUCE: callable not a GlobalRef");
                    if (!std::holds_alternative<c10::IValue>(arg))
                        die("REDUCE: arg not an IValue");
                    auto g = std::get<GlobalRef>(callable);
                    auto iv = std::get<c10::IValue>(arg);
                    do_reduce(g, std::move(iv));
                    break;
                }
                case Op::BUILD: {
                    // Pop state, leave underlying object as-is. For tensor
                    // objects (post _rebuild_tensor_v2) PyTorch may BUILD an
                    // attribute dict onto them — we ignore.
                    pop();
                    break;
                }
                case Op::NEWOBJ: {
                    // NEWOBJ pops (cls, args) → cls.__new__(cls, *args). For
                    // state dict pickles, NEWOBJ is rare; treat by ignoring
                    // both and pushing None.
                    pop(); pop();
                    push(c10::IValue());
                    break;
                }

                case Op::BINPERSID:
                    do_binpersid();
                    break;

                default:
                    die("unimplemented opcode 0x" +
                        std::to_string(static_cast<int>(op)));
            }
        }
        die("hit end of stream without STOP");
    }

    c10::IValue final_value() {
        if (stack_.empty()) die("empty stack at end");
        if (!std::holds_alternative<c10::IValue>(stack_.back()))
            die("final value not an IValue");
        return std::get<c10::IValue>(stack_.back());
    }
};

// Extract one record's bytes from the PyTorchStreamReader. Records hold raw
// little-endian numeric storage data for the named archive entry
// (e.g. "data/94766516466256").
std::vector<char> read_record_bytes(caffe2::serialize::PyTorchStreamReader& r,
                                    const std::string& name)
{
    auto [ptr, sz] = r.getRecord(name);
    std::vector<char> out(sz);
    std::memcpy(out.data(), ptr.get(), sz);
    return out;
}

// One ZIP storage becomes one physical slab; pickle tensor views keep the slab
// and its capacity claim alive without intermediate record/vector/tensor copies.
at::Tensor read_storage_as_tensor(caffe2::serialize::PyTorchStreamReader& reader,
    const std::string& key, c10::ScalarType dtype, int64_t nelems,
    const Weights::StorageAllocator& allocator, bool metadata, std::size_t& planned_bytes)
{
    const auto element_bytes = static_cast<std::size_t>(c10::elementSize(dtype));
    if (nelems < 0 || static_cast<std::uint64_t>(nelems) > SIZE_MAX / element_bytes)
        throw std::overflow_error("pth storage dimensions overflow: " + key);
    const auto expected = static_cast<std::size_t>(nelems) * element_bytes;
    const auto record = "data/" + key;
    if (reader.getRecordSize(record) != expected)
        throw std::runtime_error("pth storage size mismatch: " + key);
    const auto aligned = HostWeightSlab::aligned_bytes(expected);
    if (aligned > SIZE_MAX - planned_bytes)
        throw std::overflow_error("pth storage plan overflow");
    planned_bytes += aligned;
    const auto options = at::TensorOptions().dtype(dtype);
    if (metadata || expected == 0)
        return at::empty({nelems}, options.device(metadata ? c10::kMeta : c10::kCPU));
    if (!allocator) throw std::logic_error("pth source has no host storage funding");
    auto storage = HostWeightSlab::make(aligned, allocator(aligned));
    if (!storage) throw std::runtime_error("pth source allocation failed: " + key);
    auto* destination = storage->take(expected);
    if (reader.getRecord(record, destination, expected) != expected)
        throw std::runtime_error("pth source read was incomplete: " + key);
    return at::from_blob(destination, {nelems}, [storage](void*) {}, options.device(c10::kCPU));
}

// Walk an IValue dict, flattening into a string->Tensor map. Drops non-Tensor
// values silently (state dicts only carry tensors at the leaves, but a few
// .pth files have stray scalar metadata).
void collect_tensors(const c10::IValue& v,
                     std::unordered_map<std::string, torch::Tensor>& out)
{
    if (!v.isGenericDict()) return;
    auto dict = v.toGenericDict();
    for (auto it = dict.begin(); it != dict.end(); ++it) {
        if (!it->key().isString()) continue;
        const std::string& k = it->key().toStringRef();
        if (it->value().isTensor()) {
            out.emplace(k, it->value().toTensor());
        }
    }
}

PthStatePlan read_pth_state_dict(const std::filesystem::path& path,
    std::optional<FileVersion> expected_version,
    const Weights::StorageAllocator& allocator, bool metadata)
{
    const auto source = std::make_shared<VersionedPthReader>(path, expected_version);
    caffe2::serialize::PyTorchStreamReader reader(source);

    // Pull data.pkl. PyTorchStreamReader auto-strips the top-level archive
    // prefix (e.g. "archive/") so we ask for the bare "data.pkl" record.
    auto pkl = read_record_bytes(reader, "data.pkl");

    PthStatePlan plan;
    std::unordered_map<std::string, at::Tensor> storages;
    auto read_cb = [&](const std::string& key, c10::ScalarType dt,
                       int64_t nelems) -> at::Tensor {
        if (const auto found = storages.find(key); found != storages.end()) {
            if (found->second.scalar_type() != dt || found->second.numel() != nelems)
                throw std::runtime_error("pth storage alias has inconsistent geometry: " + key);
            return found->second;
        }
        auto tensor = read_storage_as_tensor(reader, key, dt, nelems, allocator,
                                             metadata, plan.storage_bytes);
        storages.emplace(key, tensor);
        return tensor;
    };

    Interpreter interp(reinterpret_cast<const std::uint8_t*>(pkl.data()),
                       pkl.size(), std::move(read_cb));
    interp.run();
    auto root = interp.final_value();
    source->require_unchanged();

    auto& out = plan.tensors;
    if (root.isGenericDict()) {
        auto outer = root.toGenericDict();
        // Try the top-level first.
        collect_tensors(root, out);
        if (!out.empty()) return plan;

        // Otherwise descend into params_ema / params.
        for (const char* preferred : {"params_ema", "params"}) {
            auto it = outer.find(c10::IValue(preferred));
            if (it == outer.end()) continue;
            collect_tensors(it->value(), out);
            if (!out.empty()) return plan;
        }
    }
    throw std::runtime_error("pth_loader: " + path.string() +
        " — no tensor dict at top level or under params_ema/params");
}

}  // namespace

PthStatePlan inspect_pth_state_dict(const std::filesystem::path& path,
                                  std::optional<FileVersion> expected_version) {
    return read_pth_state_dict(path, expected_version, {}, true);
}

std::unordered_map<std::string, torch::Tensor>
load_pth_state_dict(const std::filesystem::path& path,
                   std::optional<FileVersion> expected_version,
                   const Weights::StorageAllocator& allocator) {
    return read_pth_state_dict(path, expected_version, allocator, false).tensors;
}

}  // namespace foxburrow
