#include "foxburrow/plan_store.hpp"

#include "foxburrow/content_digest.hpp"
#include "foxburrow/file_publish.hpp"
#include "foxburrow/varint.hpp"

#include <array>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <spdlog/spdlog.h>

#include <elf.h>
#include <link.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace foxburrow::plan::store {

namespace {

// (4: once-a-stage work, design B17; 6: count classes 4-8, one a settle period that may skip, 16-bit seen sets)
// (10: each variant's serving proof, 9f (B), and its run misses, E38 -- the store is the build's, so a field added
//  in a build is never read by another)
constexpr std::uint32_t kFormat = 10;

// ---- fields: varints (signed ones zigzag), doubles as 8 little-endian bytes ---------------------------------
// (fixed 8-byte integers made the store 5.45 times larger: nearly every field is a small index)

void put_fixed64(std::string& out, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xff));
}
std::uint64_t get_fixed64(std::string_view in, std::size_t at) {
    if (in.size() < 8 || at > in.size() - 8) throw std::runtime_error("plan store: truncated");
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(static_cast<unsigned char>(in[at + i])) << (8 * i);
    return v;
}

class Writer {
public:
    void u64(std::uint64_t v) { put_varint(out_, v); }
    void i64(std::int64_t v) { put_zigzag(out_, v); }
    void f64(double v) { put_fixed64(out_, std::bit_cast<std::uint64_t>(v)); }
    void str(std::string_view s) {
        u64(s.size());
        out_.append(s);
    }
    template <class T, class F>
    void list(const std::vector<T>& v, F&& each) {
        u64(v.size());
        for (const auto& x : v) each(x);
    }
    std::string& bytes() { return out_; }
private:
    std::string out_;
};

class Reader {
public:
    explicit Reader(std::string_view in) : in_(in) {}
    std::uint64_t u64() {
        try {
            return get_varint(in_, at_);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(std::string("plan store: ") + e.what());
        }
    }
    std::int64_t i64() {
        try {
            return get_zigzag(in_, at_);
        } catch (const std::runtime_error& e) {
            throw std::runtime_error(std::string("plan store: ") + e.what());
        }
    }
    double f64() {
        const auto v = get_fixed64(in_, at_);
        at_ += 8;
        return std::bit_cast<double>(v);
    }
    std::uint32_t u32() {
        const auto v = u64();
        if (v > 0xffffffffu) throw std::runtime_error("plan store: a 32-bit field out of range");
        return static_cast<std::uint32_t>(v);
    }
    std::size_t remaining() const { return in_.size() - at_; }
    // (an element is a byte at least, so a count past the bytes left is no count)
    std::size_t count() {
        const auto n = u64();
        if (n > in_.size() - at_) throw std::runtime_error("plan store: a count beyond the payload");
        return static_cast<std::size_t>(n);
    }
    std::string str() {
        const auto n = count();
        std::string s(in_.substr(at_, n));
        at_ += n;
        return s;
    }
    template <class F>
    void list(F&& each) {
        const auto n = count();
        for (std::size_t i = 0; i < n; ++i) each();
    }
    bool done() const { return at_ == in_.size(); }
private:
    std::string_view in_;
    std::size_t at_ = 0;
};

// ---- plans ---------------------------------------------------------------------------------------------------

void write_run_when(Writer& w, const RunWhen& when) {
    w.list(when, [&](const std::pair<std::uint32_t, std::int64_t>& need) { w.u64(need.first); w.i64(need.second); });
}
RunWhen read_run_when(Reader& r) {
    RunWhen when;
    r.list([&] {
        const auto node = r.u32();
        when.emplace_back(node, r.i64());
    });
    return when;
}

void write_plan(Writer& w, const StageResourcePlan& p) {
    // (E40's simulated pool is not part of the format: a plan that carries one is a training plan, never stored)
    // (a training segment's plan: its simulated pool, its workspaces in its graph pool (E61) -- neither a stored
    //  field: training plans are untemplated, so one here is a defect)
    if (!p.simulated_pool.empty())
        throw std::logic_error("plan store: a training segment's plan (a simulated pool) is not stored");
    if (p.workspaces_in_graph_pool)
        throw std::logic_error("plan store: a training segment's plan (workspaces in its graph pool) is not stored");
    w.str(p.representation);
    w.str(p.compute_reference);
    w.list(p.compute_floors, [&](const std::string& s) { w.str(s); });
    w.list(p.required_absent_subkinds, [&](const std::string& s) { w.str(s); });
    w.list(p.resident_load_layouts, [&](const ResidentLoadLayoutPlan& l) { w.str(l.name); w.u64(l.layout_hash); w.u64(l.bytes); });
    w.list(p.streaming_layouts, [&](const StreamingLayoutPlan& l) { w.str(l.name); w.u64(l.layout_hash); w.u64(l.entry_bytes); });
    w.list(p.workspace_prewarm, [&](std::size_t b) { w.u64(b); });
    for (std::uint8_t f = 0; f < static_cast<std::uint8_t>(PlanField::count_); ++f)
        w.i64(get_plan_field(p, static_cast<PlanField>(f)));
    w.u64(p.streamed); w.u64(p.stream_when_best); w.u64(p.complete);
    w.f64(p.compute_ms); w.f64(p.compute_operations); w.u64(p.operator_invocations);
    w.f64(p.once_compute_operations); w.u64(p.once_operator_invocations);
}

StageResourcePlan read_plan(Reader& r) {
    StageResourcePlan p;
    p.representation = r.str();
    p.compute_reference = r.str();
    r.list([&] { p.compute_floors.push_back(r.str()); });
    r.list([&] { p.required_absent_subkinds.push_back(r.str()); });
    r.list([&] { ResidentLoadLayoutPlan l; l.name = r.str(); l.layout_hash = r.u64(); l.bytes = r.u64(); p.resident_load_layouts.push_back(l); });
    r.list([&] { StreamingLayoutPlan l; l.name = r.str(); l.layout_hash = r.u64(); l.entry_bytes = r.u64(); p.streaming_layouts.push_back(l); });
    r.list([&] { p.workspace_prewarm.push_back(r.u64()); });
    for (std::uint8_t f = 0; f < static_cast<std::uint8_t>(PlanField::count_); ++f)
        set_plan_field(p, static_cast<PlanField>(f), r.i64());
    p.streamed = r.u64(); p.stream_when_best = r.u64(); p.complete = r.u64();
    p.compute_ms = r.f64(); p.compute_operations = r.f64(); p.operator_invocations = r.u64();
    p.once_compute_operations = r.f64(); p.once_operator_invocations = r.u64();
    return p;
}

// ---- files -----------------------------------------------------------------------------------------------------

constexpr std::string_view kKeyMagic = "FBPK", kBodyMagic = "FBPV";
constexpr std::string_view kTag = "plan-store";

// (never destroyed, like writer_state: the detached writer reads them while statics are torn down)
std::mutex& mu = *new std::mutex;
std::filesystem::path& directory = *new std::filesystem::path;   // empty: memory only
std::uintmax_t budget_bytes = 0;                                 // 0: no limit (under mu)
std::optional<FileLock>& build_lock = *new std::optional<FileLock>;   // this build's directory, shared, for the process's life

std::string sha256(std::string_view bytes) {
    ContentDigest d;
    d.bytes(bytes.data(), bytes.size());
    return d.finish();
}

std::filesystem::path store_directory() {
    std::lock_guard lock(mu);
    return directory;
}
std::filesystem::path key_path(const std::filesystem::path& dir, const std::string& key) {
    return dir / "k" / (sha256(key) + ".key");
}
std::filesystem::path body_path(const std::filesystem::path& dir, const std::string& digest) {
    return dir / "v" / (digest + ".var");
}

// gc.lock (a FileLock), held for the object's life: shared by a writer around a body-and-key pair and by a
// load, exclusive by a sweep, so a sweep sees every body either named by a published key file or orphaned, and
// no load reads a key whose bodies are being removed.
FileLock gc_lock(const std::filesystem::path& dir, int operation) { return FileLock(dir / "gc.lock", operation); }

std::string read_whole(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot be read");
    std::stringstream buffer;
    buffer << in.rdbuf();
    return std::move(buffer).str();
}

// ---- the build id ------------------------------------------------------------------------------------------------

// An ELF file's NT_GNU_BUILD_ID note (the linker's hash of the file's contents), read from its program
// headers with plain reads. nullopt: not an ELF file. An empty string: an ELF file with no such note.
std::optional<std::string> elf_build_id(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    Elf64_Ehdr header{};
    if (!in.read(reinterpret_cast<char*>(&header), sizeof(header)) || std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0)
        return std::nullopt;
    if (header.e_ident[EI_CLASS] != ELFCLASS64 || header.e_phentsize != sizeof(Elf64_Phdr)) return std::string{};
    for (std::uint32_t i = 0; i < header.e_phnum; ++i) {
        Elf64_Phdr segment{};
        in.clear();
        in.seekg(static_cast<std::streamoff>(header.e_phoff + std::uint64_t{i} * sizeof(Elf64_Phdr)));
        if (!in.read(reinterpret_cast<char*>(&segment), sizeof(segment))) return std::string{};
        if (segment.p_type != PT_NOTE || segment.p_filesz > (std::uint64_t{1} << 20)) continue;
        std::string notes(segment.p_filesz, '\0');
        in.seekg(static_cast<std::streamoff>(segment.p_offset));
        if (!in.read(notes.data(), static_cast<std::streamsize>(notes.size()))) continue;
        const auto align = [&](std::size_t n) { return (n + 3) & ~std::size_t{3}; };
        for (std::size_t at = 0; at + sizeof(Elf64_Nhdr) <= notes.size();) {
            Elf64_Nhdr note{};
            std::memcpy(&note, notes.data() + at, sizeof(note));
            const auto name_at = at + sizeof(note);
            const auto desc_at = name_at + align(note.n_namesz);
            if (desc_at > notes.size() || note.n_descsz > notes.size() - desc_at) break;
            if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 && std::memcmp(notes.data() + name_at, "GNU", 4) == 0)
                return notes.substr(desc_at, note.n_descsz);
            at = desc_at + align(note.n_descsz);
        }
    }
    return std::string{};
}

// One loaded object's own account of itself: its path, the name others ask for it by, the names it asks for.
struct LinkedObject {
    std::string path, soname;
    std::vector<std::string> needed;
};

int note_linked_object(struct dl_phdr_info* info, std::size_t, void* data) {
    LinkedObject object;
    object.path = info->dlpi_name ? info->dlpi_name : "";
    const ElfW(Dyn)* dynamic = nullptr;
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i)
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC)
            dynamic = reinterpret_cast<const ElfW(Dyn)*>(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
    if (dynamic) {
        ElfW(Addr) strings = 0;
        for (auto d = dynamic; d->d_tag != DT_NULL; ++d)
            if (d->d_tag == DT_STRTAB) strings = d->d_un.d_ptr;
        // (the loader rewrites the table's address in place, except in the vDSO, where it stays an offset)
        if (strings != 0 && strings < info->dlpi_addr) strings += info->dlpi_addr;
        if (strings != 0)
            for (auto d = dynamic; d->d_tag != DT_NULL; ++d) {
                const auto text = reinterpret_cast<const char*>(strings + d->d_un.d_val);
                if (d->d_tag == DT_NEEDED) object.needed.emplace_back(text);
                if (d->d_tag == DT_SONAME) object.soname = text;
            }
    }
    static_cast<std::vector<LinkedObject>*>(data)->push_back(std::move(object));
    return 0;
}

// The executable and every library it was linked with, however deep (each one's DT_NEEDED): the same set at
// every start of one build. What a library opens for itself later (a cuDNN engine, a codec) is loaded at a
// moment that differs from start to start, and listing whatever is mapped made the id differ with it: the
// same build then found none of its own templates. Those come with the libraries that open them, whose
// versions are in the id below.
std::set<std::string> linked_files() {
    std::vector<LinkedObject> objects;
    ::dl_iterate_phdr(note_linked_object, &objects);
    // (the executable through the process's own link to it: read whole even where its path has since been
    // given to a newer build, and the same name wherever the build is installed)
    std::set<std::string> files{"/proc/self/exe"};
    if (objects.empty()) return files;
    // (the first is the executable, which the loader lists with no name)
    std::vector<std::size_t> reach{0};
    std::vector<std::uint8_t> reached(objects.size(), 0);
    reached[0] = 1;
    while (!reach.empty()) {
        const auto at = reach.back();
        reach.pop_back();
        if (at != 0 && !objects[at].path.empty()) files.insert(objects[at].path);
        for (const auto& name : objects[at].needed) {
            // (asked for by its name, or, rarely, by a path: then by that path's file name)
            const auto file = std::filesystem::path(name).filename();
            for (std::size_t o = 0; o < objects.size(); ++o) {
                if (reached[o]) continue;
                if (objects[o].soname != name && std::filesystem::path(objects[o].path).filename() != file) continue;
                reached[o] = 1;
                reach.push_back(o);
            }
        }
    }
    return files;
}

std::string compute_build_id() {
    ContentDigest d;
    d.field("foxburrow-plan-build-v3");
    const auto files = linked_files();
    // Each by its build id note (the linker's digest of what it linked).
    std::size_t counted = 0, without = 0;
    for (const auto& path : files) {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        const auto id = elf_build_id(path);
        if (!id) continue;
        d.field(path);
        ++counted;
        if (!id->empty()) {
            d.field(*id);
            continue;
        }
        // (no build id note: the file's bytes are its identity)
        ++without;
        std::ifstream in(path, std::ios::binary);
        std::string block(1 << 20, '\0');
        while (in.read(block.data(), static_cast<std::streamsize>(block.size())) || in.gcount() > 0)
            d.bytes(block.data(), static_cast<std::size_t>(in.gcount()));
        spdlog::info("[plan-store] {} has no build id: its contents are hashed into the build id", path);
    }
    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);
    d.integer(static_cast<std::uint64_t>(runtime));
    d.integer(static_cast<std::uint64_t>(driver));
    d.integer(static_cast<std::uint64_t>(cudnnGetVersion()));
    d.integer(static_cast<std::uint64_t>(cublasLtGetVersion()));
    // (the kernel driver's full version: an update inside one CUDA API version is another build)
    std::string kernel_driver;
    {
        std::ifstream version("/proc/driver/nvidia/version");
        std::getline(version, kernel_driver);
    }
    d.field(kernel_driver);
    auto id = d.finish();
    spdlog::info("[plan-store] build id {} ({} files, {} without a build id)", id.substr(0, 16), counted, without);
    return id;
}

// ---- a key file's payload ------------------------------------------------------------------------------------

struct VariantRecord {
    std::string digest;   // the body's name (hex)
    std::vector<std::uint8_t> division_seen;
    std::vector<std::uint16_t> class_seen;
    std::string created_by;
    std::vector<std::set<std::int64_t>> verified;
    VariantProof proof = {};
};
struct KeyRecord {
    std::string key;
    bool exact_only = false;
    std::string reason;
    std::vector<VariantRecord> variants;
};

std::string encode_key(const KeyRecord& k) {
    Writer w;
    w.str(k.key);
    w.u64(k.exact_only);
    w.str(k.reason);
    w.list(k.variants, [&](const VariantRecord& v) {
        w.str(v.digest);
        w.list(v.division_seen, [&](std::uint8_t b) { w.u64(b); });
        w.list(v.class_seen, [&](std::uint16_t b) { w.u64(b); });
        w.str(v.created_by);
        // (each set ascending: its first value, then the gaps)
        w.list(v.verified, [&](const std::set<std::int64_t>& s) {
            w.u64(s.size());
            std::int64_t last = 0;
            bool first = true;
            for (const auto x : s) {
                if (first) w.i64(x);
                else w.u64(static_cast<std::uint64_t>(x) - static_cast<std::uint64_t>(last));
                first = false;
                last = x;
            }
        });
        w.u64(v.proof.runs);
        w.u64(v.proof.defective);
        w.u64(v.proof.residual_max);
        w.u64(v.proof.revoked);
        w.u64(v.proof.run_misses);
    });
    return std::move(w.bytes());
}

KeyRecord decode_key(std::string_view payload) {
    Reader r(payload);
    KeyRecord k;
    k.key = r.str();
    k.exact_only = r.u64() != 0;
    k.reason = r.str();
    r.list([&] {
        VariantRecord v;
        v.digest = r.str();
        if (v.digest.size() != 64 || v.digest.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw std::runtime_error("a variant's name is not a digest");
        // (five classes a division node, a bit a count class: a bit past them is no state this build wrote)
        r.list([&] {
            const auto seen = r.u64();
            if (seen > 31) throw std::runtime_error("verification state holds a division class that does not exist");
            v.division_seen.push_back(static_cast<std::uint8_t>(seen));
        });
        r.list([&] {
            const auto seen = r.u64();
            if (seen > 0xFFFF) throw std::runtime_error("verification state holds a count class that does not exist");
            v.class_seen.push_back(static_cast<std::uint16_t>(seen));
        });
        v.created_by = r.str();
        r.list([&] {
            std::set<std::int64_t> s;
            const auto n = r.count();
            std::int64_t last = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const auto value = i == 0 ? r.i64() : static_cast<std::int64_t>(static_cast<std::uint64_t>(last) + r.u64());
                if (i > 0 && value <= last) throw std::runtime_error("a verified set is not ascending");
                s.insert(s.end(), value);
                last = value;
            }
            v.verified.push_back(std::move(s));
        });
        v.proof.runs = r.u64();
        v.proof.defective = r.u64();
        v.proof.residual_max = r.u64();
        const auto revoked = r.u64();
        if (revoked > 1) throw std::runtime_error("a proof's revoked flag is not a flag");
        v.proof.revoked = revoked != 0;
        v.proof.run_misses = r.u64();
        if (v.proof.defective > v.proof.runs) throw std::runtime_error("a proof with more defective runs than runs");
        if (v.proof.run_misses > v.proof.runs) throw std::runtime_error("a proof with more run misses than runs");
        if (v.proof.runs == 0 && (v.proof.revoked || v.proof.residual_max != 0))
            throw std::runtime_error("a proof with no runs holds a verdict");
        k.variants.push_back(std::move(v));
    });
    if (!r.done()) throw std::runtime_error("trailing bytes");
    return k;
}

KeyRecord read_key_record(const std::filesystem::path& path) { return decode_key(unframe(kKeyMagic, read_whole(path))); }

}  // namespace

VariantProof proof_round_trip(const VariantProof& proof) {
    KeyRecord record;
    record.key = "proof";
    record.variants.push_back(VariantRecord{std::string(64, '0'), {}, {}, "", {}, proof});
    return decode_key(encode_key(record)).variants.at(0).proof;
}

namespace {

// A body by its name, checked (frame, checksum, name, decode) and given its digest.
std::shared_ptr<PlanVariant> read_body(const std::filesystem::path& dir, const std::string& digest) {
    std::string contents;   // (the payload's digest, as the frame's check computed it)
    const auto payload = unframe(kBodyMagic, read_whole(body_path(dir, digest)), &contents);
    if (contents != digest) throw std::runtime_error("its name is not its contents' digest");
    auto variant = decode_variant(payload);
    variant->set_stored_digest(digest);
    return variant;
}

StoredVariant stored_variant(VariantRecord&& record, std::shared_ptr<PlanVariant> variant) {
    if (record.division_seen.size() != variant->division_nodes().size() ||
        record.class_seen.size() != variant->program().loops.size() ||
        record.verified.size() != variant->pool().symbols().size())
        throw std::runtime_error("verification state does not fit its variant");
    StoredVariant v;
    v.variant = std::move(variant);
    v.division_seen = std::move(record.division_seen);
    v.class_seen = std::move(record.class_seen);
    v.verified = std::move(record.verified);
    v.created_by = std::move(record.created_by);
    v.proof = record.proof;
    return v;
}

// ---- the writer, the budget and the sweep ---------------------------------------------------------------------

// The background writer: the latest state per key. (Never destroyed: the detached writer may still be
// waiting on them while static objects are torn down at exit.)
// (runs queued for a stored variant, coalesced: its runs, defective runs and largest clean residual since queued)
void merge_runs(VariantProof& proof, const VariantProof& queued) {
    proof.runs += queued.runs;
    proof.defective += queued.defective;
    proof.residual_max = std::max(proof.residual_max, queued.residual_max);
    proof.revoked = proof.revoked || queued.revoked;
    proof.run_misses += queued.run_misses;
}
using QueuedRuns = std::map<std::string, VariantProof>;   // body digest -> its runs since queued
// (held by load from its read of a key file to its fold of that key's queued runs, and by the writer from taking a
//  key's queued runs to writing them into its file: neither sees the other half done -- a load that read the file
//  without runs the writer had taken but not yet written would have saved a state without them over the writer's;
//  taken before the writer state's lock wherever both are held)
// (striped by the key: one key's load and writer serialise, other keys' never wait on them; leaked as the writer's
//  state is, the writer thread being detached)
std::mutex& proof_file_mu(const std::string& key) {
    static constexpr std::size_t kStripes = 64;
    static auto* stripes = new std::array<std::mutex, kStripes>;
    return (*stripes)[std::hash<std::string>{}(key) % kStripes];
}
struct WriterState {
    std::mutex mu;
    std::condition_variable cv;
    std::map<std::string, StoredKey> pending;
    std::map<std::string, QueuedRuns> proof_runs;   // (add_proof_run: keys with no queued state)
    bool boot_sweep = false;   // configure asks for one: the first thing the writer does
    bool started = false;
};
WriterState& writer_state() {
    static auto* state = new WriterState;
    return *state;
}
// (the writer thread's own: the store's apparent bytes, from a scan at its start and each write since)
std::uintmax_t store_bytes = 0;

std::uintmax_t size_of(const std::filesystem::path& path) {
    std::error_code ec;
    const auto n = std::filesystem::file_size(path, ec);
    return ec ? 0 : n;
}

struct Listing {
    std::vector<UsedFile> keys;
    std::map<std::string, std::uintmax_t> bodies;   // digest -> bytes
    std::uintmax_t bytes = 0;
};
// (throws where a directory cannot be listed: half a listing is no count of the store)
Listing list_store(const std::filesystem::path& dir) {
    Listing l;
    for (const auto& entry : std::filesystem::directory_iterator(dir / "k")) {
        if (entry.path().extension() != ".key") continue;
        std::error_code e2;
        const auto used = std::filesystem::last_write_time(entry.path(), e2);
        if (e2) continue;
        l.keys.push_back({entry.path(), size_of(entry.path()), used});
        l.bytes += l.keys.back().bytes;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir / "v")) {
        if (entry.path().extension() != ".var") continue;
        const auto bytes = size_of(entry.path());
        l.bodies.emplace(entry.path().stem().string(), bytes);
        l.bytes += bytes;
    }
    return l;
}

// The store's bytes counted again from its directory; a directory that cannot be listed leaves the tally.
void tally_store() {
    const auto dir = store_directory();
    if (dir.empty()) return;
    try {
        store_bytes = list_store(dir).bytes;
    } catch (const std::exception& e) {
        spdlog::warn("[plan-store] cannot list {} ({}): the budget goes by the last count that succeeded (none yet: an empty store)", dir.string(), e.what());
    }
}

// The store brought under `cap` (0: no limit), then every body no key names removed. Under gc.lock
// exclusive; `wait`: whether to wait for it (the boot sweep does not: another process using the directory
// leaves the sweep to whoever next passes the cap).
void sweep(const std::filesystem::path& dir, std::uintmax_t cap, bool wait) {
    const auto lock = gc_lock(dir, wait ? LOCK_EX : LOCK_EX | LOCK_NB);
    if (!lock.held()) {
        if (wait) spdlog::warn("[plan-store] cannot lock {} for a sweep: nothing is removed", (dir / "gc.lock").string());
        store_bytes = list_store(dir).bytes;
        return;
    }
    for (;;) {
        auto listing = list_store(dir);
        // Each key file's bodies. One that does not read is removed with a line (its bodies then count as
        // unnamed): a load would have removed it the same way.
        std::map<std::string, std::vector<std::string>> named;   // key file -> its bodies
        std::map<std::string, std::size_t> references;
        for (auto it = listing.keys.begin(); it != listing.keys.end();) {
            try {
                auto& bodies = named[it->path.string()];
                for (const auto& v : read_key_record(it->path).variants) bodies.push_back(v.digest);
                for (const auto& digest : bodies) ++references[digest];
                ++it;
            } catch (const std::exception& e) {
                spdlog::warn("[plan-store] {} ignored ({}): removed; its key is traced again when next asked",
                             it->path.string(), e.what());
                std::error_code rm;
                std::filesystem::remove(it->path, rm);
                named.erase(it->path.string());
                listing.bytes -= it->bytes;
                it = listing.keys.erase(it);
            }
        }
        // Bodies no key names: written before a crash cut their key's write, or left by a removed key.
        std::size_t orphans = 0;
        std::uintmax_t orphan_bytes = 0;
        for (const auto& [digest, bytes] : listing.bodies) {
            if (references.count(digest)) continue;
            std::error_code rm;
            if (!std::filesystem::remove(body_path(dir, digest), rm) || rm) continue;
            ++orphans;
            orphan_bytes += bytes;
        }
        if (orphans)
            spdlog::info("[plan-store] removed {} variant bod{} no key names ({} MiB)", orphans, orphans == 1 ? "y" : "ies",
                         orphan_bytes >> 20);
        listing.bytes -= orphan_bytes;
        store_bytes = listing.bytes;
        if (cap == 0 || listing.bytes <= cap) return;
        // Past the cap: the least recently used keys go, each counted with its share of the bodies it names
        // (a body two keys name is half each's), so the shares sum to the store. Removing a key frees its
        // share only when the body's other keys go too: so again, until the store fits.
        for (auto& key : listing.keys)
            for (const auto& digest : named[key.path.string()])
                if (const auto body = listing.bodies.find(digest); body != listing.bodies.end())
                    key.bytes += body->second / references[digest];
        if (reap_oldest_used(std::move(listing.keys), cap, kTag).empty()) {
            spdlog::warn("[plan-store] {} is {} MiB, over its {} MiB budget, and no key file could be removed",
                         dir.string(), listing.bytes >> 20, cap >> 20);
            return;
        }
    }
}

void write_now(const std::string& key, const StoredKey& state) {
    std::filesystem::path dir;
    std::uintmax_t cap = 0;
    {
        std::lock_guard lock(mu);
        dir = directory;
        cap = budget_bytes;
    }
    if (dir.empty()) return;
    const auto target = key_path(dir, key);
    try {
        const auto lock = gc_lock(dir, LOCK_SH);
        if (!lock.held()) throw std::runtime_error("cannot lock " + (dir / "gc.lock").string());
        KeyRecord record;
        record.key = key;
        record.exact_only = state.exact_only;
        record.reason = state.reason;
        for (const auto& v : state.variants) {
            // The body, once: a variant never changes after it is compiled, so its encoding is made, named
            // and written the first time its key is saved, and dropped (a key is saved again at every
            // verification it gains; keeping every encoding for that was 1.75 GB of host memory).
            std::optional<std::string> payload;
            if (!v.variant->stored_digest()) {
                payload = encode_variant(*v.variant);
                v.variant->set_stored_digest(sha256(*payload));
            }
            const auto& digest = *v.variant->stored_digest();
            const auto body = body_path(dir, digest);
            std::error_code missing;
            if (!std::filesystem::exists(body, missing)) {
                // (a variant read from the store whose body a sweep has since removed is encoded again: the
                // same bytes, the same name)
                if (!payload) payload = encode_variant(*v.variant);
                // (its name is its payload's digest: not computed a second time for the frame)
                const auto bytes = frame(kBodyMagic, *payload, &digest);
                publish_file(body, [&](std::ostream& out) { out.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); },
                             false);
                store_bytes += bytes.size();
            }
            record.variants.push_back(VariantRecord{digest, v.division_seen, v.class_seen, v.created_by, v.verified,
                                                    v.proof});
        }
        const auto bytes = frame(kKeyMagic, encode_key(record));
        const auto before = size_of(target);
        // (not forced to disk: a crash leaves the old file or one whose checksum fails, and either costs a
        // trace, never a wrong plan; every payload byte is under the checksum, a body under its name too)
        publish_file(target, [&](std::ostream& out) { out.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); }, false);
        store_bytes += bytes.size();
        store_bytes -= std::min(store_bytes, before);
        spdlog::debug("[plan-store] wrote {} ({} bytes, {} variants)", target.filename().string(), bytes.size(),
                      record.variants.size());
    } catch (const std::exception& e) {
        spdlog::warn("[plan-store] writing {} failed ({}): the template stays in memory and is written again at "
                     "its next change", target.string(), e.what());
        return;
    }
    if (cap != 0 && store_bytes > cap) sweep(dir, cap, true);
}

// (the writer's: runs added to a key file's own variant records -- the file read and written alone, its bodies
//  never decoded; a key no longer stored, or a variant it no longer names, takes none)
void add_proof_runs_to_file(const std::string& key, const QueuedRuns& runs) {
    std::filesystem::path dir;
    {
        std::lock_guard lock(mu);
        dir = directory;
    }
    if (dir.empty()) return;
    const auto target = key_path(dir, key);
    const auto lock = gc_lock(dir, LOCK_SH);
    if (!lock.held()) throw std::runtime_error("cannot lock " + (dir / "gc.lock").string());
    std::error_code missing;
    if (!std::filesystem::exists(target, missing)) {
        spdlog::debug("[plan-store] {}: proof runs for a key no longer stored were dropped",
                      target.filename().string());
        return;
    }
    auto record = read_key_record(target);
    if (record.key != key) throw std::runtime_error("the key file holds another key");
    bool changed = false;
    for (auto& v : record.variants)
        if (const auto queued = runs.find(v.digest); queued != runs.end()) {
            merge_runs(v.proof, queued->second);
            changed = true;
        }
    if (!changed) return;
    const auto bytes = frame(kKeyMagic, encode_key(record));
    const auto before = size_of(target);
    const auto write = [&](std::ostream& out) { out.write(bytes.data(), static_cast<std::streamsize>(bytes.size())); };
    publish_file(target, write, false);
    store_bytes += bytes.size();
    store_bytes -= std::min(store_bytes, before);
}

void writer() {
    auto& w = writer_state();
    for (;;) {
        std::pair<std::string, StoredKey> job;
        bool boot = false;
        {
            std::unique_lock lock(w.mu);
            w.cv.wait(lock, [&] { return w.boot_sweep || !w.pending.empty() || !w.proof_runs.empty(); });
            if (w.boot_sweep) {
                boot = true;
                w.boot_sweep = false;
            } else if (w.pending.empty()) {
                // (the key's file mutex first, then this lock again: the runs taken and written as one step)
                const auto key = w.proof_runs.begin()->first;
                lock.unlock();
                std::lock_guard file_lock(proof_file_mu(key));
                lock.lock();
                const auto it = w.proof_runs.find(key);
                if (it == w.proof_runs.end()) continue;   // (a load took them meanwhile)
                auto runs = std::move(it->second);
                w.proof_runs.erase(it);
                lock.unlock();
                try {
                    add_proof_runs_to_file(key, runs);
                } catch (const std::exception& e) {
                    spdlog::warn("[plan-store] a proof's runs for a stored key were not written: {}", e.what());
                }
                continue;
            } else {
                auto it = w.pending.begin();
                job = {it->first, std::move(it->second)};
                w.pending.erase(it);
            }
        }
        try {
            if (boot) {
                std::filesystem::path dir;
                std::uintmax_t cap = 0;
                {
                    std::lock_guard lock(mu);
                    dir = directory;
                    cap = budget_bytes;
                }
                if (!dir.empty()) sweep(dir, cap, false);
            } else {
                write_now(job.first, job.second);
            }
        } catch (const std::exception& e) {
            spdlog::warn("[plan-store] {} failed: {}", boot ? "the startup sweep" : "saving a template", e.what());
            // (the tally is what the budget is held against, and a sweep cut short leaves it at what it
            // listed before it removed anything: counted again)
            tally_store();
        }
    }
}

void wake_writer(WriterState& w) {
    if (!w.started) {
        w.started = true;
        std::thread(writer).detach();
    }
    w.cv.notify_one();
}

}  // namespace

std::string frame(std::string_view magic, const std::string& payload, const std::string* digest) {
    if (magic.size() != 4) throw std::logic_error("plan store: a frame's magic is 4 characters");
    std::string out(magic);
    put_fixed64(out, kFormat);
    put_fixed64(out, payload.size());
    out += payload;
    out += digest ? *digest : sha256(payload);
    return out;
}

std::string unframe(std::string_view magic, const std::string& file, std::string* digest) {
    constexpr std::size_t kHead = 4 + 16, kDigest = 64;
    if (file.size() < kHead + kDigest) throw std::runtime_error("shorter than a frame");
    if (file.compare(0, 4, magic) != 0) throw std::runtime_error("not a " + std::string(magic) + " file");
    if (const auto format = get_fixed64(file, 4); format != kFormat)
        throw std::runtime_error("format " + std::to_string(format) + ", this build reads " + std::to_string(kFormat));
    const auto length = get_fixed64(file, 12);
    if (length != file.size() - kHead - kDigest) throw std::runtime_error("its length field is not its length");
    std::string payload = file.substr(kHead, length);
    auto contents = sha256(payload);
    if (contents != std::string_view(file).substr(kHead + length)) throw std::runtime_error("checksum");
    if (digest) *digest = std::move(contents);
    return payload;
}

// ---- variants ----------------------------------------------------------------------------------------------------

std::string encode_variant(const PlanVariant& v) {
    Writer w;
    const auto& pool = v.pool();
    w.list(pool.symbols(), [&](const SymbolInfo& s) { w.str(s.name); w.i64(s.lo); w.i64(s.hi); w.i64(s.modulus); w.i64(s.residue); });
    w.list(pool.atoms(), [&](const AtomRef& a) { w.u64(static_cast<std::uint64_t>(a.kind)); w.u64(a.body); w.u64(a.index); });
    w.list(pool.raw_nodes(), [&](const ExprPool::Node& n) {
        w.u64(static_cast<std::uint64_t>(n.op)); w.u64(n.has_atom); w.u64(n.first); w.u64(n.count); w.i64(n.k);
    });
    w.list(pool.raw_args(), [&](ExprId a) { w.u64(a); });
    const auto& p = v.program();
    w.list(p.bodies, [&](const std::vector<ProgramOp>& body) {
        w.list(body, [&](const ProgramOp& op) { w.u64(static_cast<std::uint64_t>(op.kind)); w.u64(op.a); });
    });
    w.list(p.sites, [&](const ProgramSite& s) { w.u64(s.bytes); w.u64(s.sim); w.u64(s.use); w.u64(s.workspace);
                                                 w.u64(s.input ? (s.prepared ? 2 : 1) : 0); });
    w.list(p.refs, [&](const ProgramRef& r) {
        w.u64(r.shared);
        w.u64(r.ordinal);
        w.list(r.levels, [&](const LevelRef& l) { w.u64(static_cast<std::uint64_t>(l.kind)); w.i64(l.k); w.i64(l.k2); w.u64(l.loop); });
    });
    w.list(p.loops, [&](const ProgramLoop& l) {
        w.u64(l.count); w.i64(l.traced_count); w.u64(l.head); w.u64(l.tail); w.u64(l.has_middle);
        w.i64(l.count_lo); w.i64(l.count_hi); w.str(l.name);
        w.list(l.bodies, [&](std::uint32_t b) { w.u64(b); });
        w.list(l.kept, [&](bool k) { w.u64(k); });
        write_run_when(w, l.runs_when);
    });
    w.list(p.uses, [&](const ProgramUse& u) {
        w.str(u.kind);
        w.list(u.geometry, [&](ExprId e) { w.u64(e); });
        w.list(u.flags, [&](std::int64_t f) { w.i64(f); });
        w.list(u.drafts, [&](std::uint32_t k) { w.u64(k); });
        w.u64(u.workspace_count);
        w.i64(u.choice);
        w.u64(u.once);
    });
    w.list(p.trace_use_site, [&](std::uint32_t s) { w.u64(s); });
    w.list(p.sims, [&](const TraceBody& b) { w.u64(b.serial); w.u64(b.alignment); w.u64(b.capture); });
    w.list(v.guards(), [&](const Guard& g) { w.u64(g.lhs); w.u64(g.rhs); w.u64(static_cast<std::uint64_t>(g.rel)); });
    w.list(v.guards(), [&](const Guard& g) { w.str(v.guard_where(static_cast<std::size_t>(&g - v.guards().data()))); });
    w.list(v.guard_scope_, [&](const std::vector<RunWhen>& alternatives) {
        w.list(alternatives, [&](const RunWhen& when) { write_run_when(w, when); });
    });
    w.list(v.drafts(), [&](const PlanDraft& d) {
        write_plan(w, d.plan);
        w.list(d.fields, [&](const std::pair<PlanField, ExprId>& f) { w.u64(static_cast<std::uint64_t>(f.first)); w.u64(f.second); });
        w.u64(d.traced_use_invocations);
        w.f64(d.traced_use_compute);
        w.u64(d.traced_once_use_invocations);
        w.f64(d.traced_once_use_compute);
        // (the planned outputs: the traced numbers, each with its formula; compile and evaluate hold the two
        //  lists to one length and each output's ranks to its formulas')
        if (d.outputs.size() != d.plan.outputs.size()) throw std::logic_error("plan store: a draft's output formulas");
        // (a formula or none: 0 for a constant of the trace, else the node's index + 1)
        const auto formula = [&](ExprId e) { w.u64(e == kNoExpr ? 0 : std::uint64_t{e} + 1); };
        w.u64(d.outputs.size());
        for (std::size_t o = 0; o < d.outputs.size(); ++o) {
            const auto& out = d.plan.outputs[o];
            const auto& from = d.outputs[o];
            if (from.sizes.size() != out.sizes.size() || from.strides.size() != out.strides.size() ||
                out.sizes.size() != out.strides.size())
                throw std::logic_error("plan store: a planned output's rank");
            w.i64(out.slot);
            w.i64(out.dtype);
            w.u64(out.sizes.size());
            for (std::size_t k = 0; k < out.sizes.size(); ++k) {
                w.i64(out.sizes[k]); formula(from.sizes[k]);
                w.i64(out.strides[k]); formula(from.strides[k]);
            }
            w.i64(out.storage_offset); formula(from.storage_offset);
            w.i64(out.storage_bytes); formula(from.storage_bytes);
        }
    });
    w.list(v.division_nodes(), [&](ExprId e) { w.u64(e); });
    w.u64(v.traced_nonzero_allocations());
    return std::move(w.bytes());
}

std::shared_ptr<PlanVariant> decode_variant(const std::string& bytes) {
    Reader r(bytes);
    auto v = std::make_shared<PlanVariant>();
    std::vector<SymbolInfo> symbols;
    r.list([&] { SymbolInfo s; s.name = r.str(); s.lo = r.i64(); s.hi = r.i64(); s.modulus = r.i64(); s.residue = r.i64(); symbols.push_back(s); });
    std::vector<AtomRef> atoms;
    r.list([&] {
        AtomRef a{};
        const auto kind = r.u64();
        if (kind > static_cast<std::uint64_t>(AtomKind::Funding)) throw std::runtime_error("plan store: atom kind");
        a.kind = static_cast<AtomKind>(kind); a.body = r.u32(); a.index = r.u32();
        atoms.push_back(a);
    });
    std::vector<ExprPool::Node> nodes;
    r.list([&] {
        ExprPool::Node n{};
        const auto op = r.u64();
        if (op > static_cast<std::uint64_t>(ExprOp::Atom)) throw std::runtime_error("plan store: node op");
        n.op = static_cast<ExprOp>(op); n.has_atom = r.u64(); n.first = r.u32(); n.count = r.u32(); n.k = r.i64();
        nodes.push_back(n);
    });
    std::vector<ExprId> args;
    r.list([&] { args.push_back(r.u32()); });
    v->pool_.restore(std::move(symbols), std::move(atoms), std::move(nodes), std::move(args));
    const auto node_count = v->pool_.size();
    const auto expr = [&] {
        const auto e = r.u32();
        if (e >= node_count) throw std::runtime_error("plan store: an expression beyond the pool");
        return e;
    };
    auto& p = v->program_;
    r.list([&] {
        std::vector<ProgramOp> body;
        r.list([&] {
            const auto kind = r.u64();
            if (kind > static_cast<std::uint64_t>(ProgramOp::Kind::Use)) throw std::runtime_error("plan store: op kind");
            body.push_back({static_cast<ProgramOp::Kind>(kind), r.u32()});
        });
        p.bodies.push_back(std::move(body));
    });
    r.list([&] {
        ProgramSite s;
        s.bytes = r.u32(); s.sim = r.u32(); s.use = r.u32(); s.workspace = r.u32();
        const auto input = r.u64();
        // (a stage input's storage is an allocation, never an operator's workspace; 2: a CPU-prepared one, E41)
        if (input > 2 || (input && s.use != kNoIndex)) throw std::runtime_error("plan store: a site's input flag");
        s.input = input != 0;
        s.prepared = input == 2;
        p.sites.push_back(s);
    });
    r.list([&] {
        ProgramRef ref;
        ref.shared = r.u32();
        ref.ordinal = r.u32();
        r.list([&] {
            LevelRef l;
            const auto kind = r.u64();
            if (kind > static_cast<std::uint64_t>(LevelRef::Kind::RangeDesc)) throw std::runtime_error("plan store: level kind");
            l.kind = static_cast<LevelRef::Kind>(kind); l.k = r.i64(); l.k2 = r.i64(); l.loop = r.u32();
            ref.levels.push_back(l);
        });
        p.refs.push_back(std::move(ref));
    });
    r.list([&] {
        ProgramLoop l;
        l.count = expr(); l.traced_count = r.i64(); l.head = r.u32(); l.tail = r.u32(); l.has_middle = r.u64();
        l.count_lo = r.i64(); l.count_hi = r.i64(); l.name = r.str();
        r.list([&] { l.bodies.push_back(r.u32()); });
        r.list([&] { l.kept.push_back(r.u64() != 0); });
        l.runs_when = read_run_when(r);
        p.loops.push_back(std::move(l));
    });
    r.list([&] {
        ProgramUse u;
        u.kind = r.str();
        r.list([&] { u.geometry.push_back(expr()); });
        r.list([&] { u.flags.push_back(r.i64()); });
        r.list([&] { u.drafts.push_back(r.u32()); });
        u.workspace_count = r.u32();
        u.choice = r.i64();
        u.once = r.u64() != 0;
        p.uses.push_back(std::move(u));
    });
    r.list([&] { p.trace_use_site.push_back(r.u32()); });
    r.list([&] { TraceBody b; b.serial = r.u64(); b.alignment = r.u64(); b.capture = r.u64(); p.sims.push_back(b); });
    r.list([&] {
        Guard g;
        g.lhs = expr(); g.rhs = expr();
        const auto rel = r.u64();
        if (rel > static_cast<std::uint64_t>(Relation::GE)) throw std::runtime_error("plan store: relation");
        g.rel = static_cast<Relation>(rel);
        v->guards_.push_back(g);
    });
    r.list([&] { v->guard_where_.push_back(r.str()); });
    if (v->guard_where_.size() != v->guards_.size()) throw std::runtime_error("plan store: guard locations");
    r.list([&] {
        std::vector<RunWhen> alternatives;
        r.list([&] { alternatives.push_back(read_run_when(r)); });
        v->guard_scope_.push_back(std::move(alternatives));
    });
    if (v->guard_scope_.size() != v->guards_.size()) throw std::runtime_error("plan store: guard scopes");
    r.list([&] {
        PlanDraft d;
        d.plan = read_plan(r);
        r.list([&] {
            const auto f = r.u64();
            if (f >= static_cast<std::uint64_t>(PlanField::count_)) throw std::runtime_error("plan store: field");
            d.fields.emplace_back(static_cast<PlanField>(f), expr());
        });
        d.traced_use_invocations = r.u64();
        d.traced_use_compute = r.f64();
        d.traced_once_use_invocations = r.u64();
        d.traced_once_use_compute = r.f64();
        const auto formula = [&]() -> ExprId {
            const auto e = r.u64();
            if (e > node_count) throw std::runtime_error("plan store: an output formula beyond the pool");
            return e ? static_cast<ExprId>(e - 1) : kNoExpr;
        };
        const auto outputs = r.u64();
        // (each output is at least six bytes: a count the file cannot hold is refused before anything is reserved)
        if (outputs > r.remaining() / 6) throw std::runtime_error("plan store: planned outputs");
        for (std::uint64_t o = 0; o < outputs; ++o) {
            PlannedOutput out;
            DraftOutput from;
            out.slot = static_cast<int>(r.i64());
            out.dtype = static_cast<int>(r.i64());
            const auto rank = r.u64();
            if (rank > r.remaining() / 4) throw std::runtime_error("plan store: a planned output's rank");
            for (std::uint64_t k = 0; k < rank; ++k) {
                out.sizes.push_back(r.i64()); from.sizes.push_back(formula());
                out.strides.push_back(r.i64()); from.strides.push_back(formula());
            }
            out.storage_offset = r.i64(); from.storage_offset = formula();
            out.storage_bytes = r.i64(); from.storage_bytes = formula();
            d.plan.outputs.push_back(std::move(out));
            d.outputs.push_back(std::move(from));
        }
        v->drafts_.push_back(std::move(d));
    });
    r.list([&] { v->divisions_.push_back(expr()); });
    v->traced_nonzero_ = r.u64();
    if (!r.done()) throw std::runtime_error("plan store: trailing bytes");
    // (every index into the program checked once, so a corrupt file cannot index out of range at evaluation)
    const auto check = [](bool ok) { if (!ok) throw std::runtime_error("plan store: an index out of range"); };
    for (const auto& body : p.bodies)
        for (const auto& op : body) {
            switch (op.kind) {
                case ProgramOp::Kind::Alloc: check(op.a < p.sites.size()); break;
                case ProgramOp::Kind::Free: case ProgramOp::Kind::FreeRange: check(op.a < p.refs.size()); break;
                case ProgramOp::Kind::Loop: check(op.a < p.loops.size()); break;
                case ProgramOp::Kind::Use: check(op.a < p.uses.size()); break;
            }
        }
    for (const auto& s : p.sites) {
        check(s.sim < p.sims.size());
        check(s.use == kNoIndex ? s.bytes < node_count && s.bytes != kNoExpr : s.use < p.uses.size());
    }
    for (const auto& l : p.loops) for (const auto b : l.bodies) check(b < p.bodies.size());
    for (const auto s : p.trace_use_site) check(s == kNoIndex || s < p.uses.size());
    // (a use's drafts ascending and distinct, as compiled: the plans phase adds a use once to each)
    for (const auto& u : p.uses)
        for (std::size_t i = 0; i < u.drafts.size(); ++i)
            check(u.drafts[i] < v->drafts_.size() && (i == 0 || u.drafts[i - 1] < u.drafts[i]));
    check(!p.bodies.empty());
    // The structure the replay walks without further checks.
    for (const auto& b : p.sims) check(b.alignment > 0);
    for (const auto& site : p.sites)
        if (site.use != kNoIndex) check(site.workspace < p.uses[site.use].workspace_count);
    for (const auto& ref : p.refs) {
        check(ref.shared <= ref.levels.size());
        for (std::size_t i = 0; i < ref.levels.size(); ++i) {
            const auto kind = ref.levels[i].kind;
            if (i < ref.shared)
                check(kind == LevelRef::Kind::Same || (kind == LevelRef::Kind::Rel && i + 1 == ref.shared));
            else
                check(kind != LevelRef::Kind::Same && kind != LevelRef::Kind::Rel);
        }
    }
    for (const auto& body : p.bodies)
        for (const auto& op : body) {
            if (op.kind != ProgramOp::Kind::FreeRange) continue;
            const auto& levels = p.refs[op.a].levels;
            check(std::any_of(levels.begin(), levels.end(), [](const LevelRef& l) {
                return l.kind == LevelRef::Kind::RangeAsc || l.kind == LevelRef::Kind::RangeDesc;
            }));
        }
    const auto check_run_when = [&](const RunWhen& when) {
        for (const auto& [node, least] : when) check(node < p.loops.size() && least >= 1);
    };
    for (const auto& alternatives : v->guard_scope_) {
        for (const auto& when : alternatives) {
            check(!when.empty());   // (an alternative that asks nothing is "always": no alternatives at all)
            check_run_when(when);
        }
    }
    for (const auto& l : p.loops) {
        check_run_when(l.runs_when);
        check(l.count < node_count);
        check(l.bodies.size() == l.head + (l.has_middle ? 1u + l.tail : 0u));
        check(l.count_lo <= l.count_hi && l.count_lo <= l.traced_count && l.traced_count <= l.count_hi);
        if (l.has_middle) {
            std::size_t allocs = 0;
            for (const auto& op : p.bodies[l.bodies[l.head]]) allocs += op.kind == ProgramOp::Kind::Alloc ? 1 : 0;
            check(l.kept.size() == allocs);
        }
    }
    // (no body reaches itself through its loops: the replay would recurse without end)
    std::vector<std::uint8_t> state(p.bodies.size(), 0);   // 0 unvisited, 1 on the path, 2 done
    const std::function<void(std::uint32_t)> visit = [&](std::uint32_t b) {
        check(state[b] != 1);
        if (state[b] == 2) return;
        state[b] = 1;
        for (const auto& op : p.bodies[b])
            if (op.kind == ProgramOp::Kind::Loop)
                for (const auto inner : p.loops[op.a].bodies) visit(inner);
        state[b] = 2;
    };
    visit(0);
    for (const auto d : v->divisions_) {
        const auto& node = v->pool_.node(d);
        check((node.op == ExprOp::FloorDiv || node.op == ExprOp::Mod) && v->pool_.operands(d).size() == 2);
    }
    v->index();
    return v;
}

// ---- configuration, load and save ----------------------------------------------------------------------------------

void configure(const std::filesystem::path& cache_directory, int budget_gib) {
    if (cache_directory.empty() || budget_gib < 0) {
        spdlog::info("[plan-store] DISABLED ({}): templates are kept in memory only and traced again after a restart",
                     cache_directory.empty() ? "[dirs] cache unset" : "[caches] plan_disk_cache_gib = -1");
        return;
    }
    const auto root = cache_directory / "plans";
    const auto dir = root / compute_build_id();
    const auto off = [&](const std::string& why) {
        spdlog::warn("[plan-store] DISABLED ({}): templates are kept in memory only and traced again after a restart", why);
    };
    std::error_code ec;
    std::lock_guard lock(mu);
    // Lock, then verify: another build's process removes this directory under its lock exclusive, so a lock
    // taken on a file it then removed guards nothing (FileLock::current); the directory is made again and
    // locked again. A lock still current is never removed under us (the remover needs it exclusive).
    for (int attempt = 0;; ++attempt) {
        std::filesystem::create_directories(dir / "k", ec);
        if (!ec) std::filesystem::create_directories(dir / "v", ec);
        if (ec) return off("cannot create " + dir.string() + ": " + ec.message());
        build_lock.emplace(dir / "lock", LOCK_SH);
        if (build_lock->held() && build_lock->current()) break;
        const int err = build_lock->held() ? ESTALE : build_lock->error();
        build_lock.reset();
        if (attempt == 7 || (err != ENOENT && err != ESTALE))
            return off("cannot lock " + (dir / "lock").string() + ": " + std::strerror(err));
    }
    // Every other build's directory whose lock can be taken (no process holds it) is removed.
    for (const auto& other : std::filesystem::directory_iterator(root, ec)) {
        std::error_code type;
        if (!other.is_directory(type) || other.path() == dir) continue;
        // (held across the removal: a process of that build starting now waits for it, then finds its lock
        // file gone and makes the directory again)
        const FileLock other_lock(other.path() / "lock", LOCK_EX | LOCK_NB);
        if (other_lock.held()) {
            std::error_code rm;
            std::filesystem::remove_all(other.path(), rm);
            spdlog::info("[plan-store] removed the templates of another build: {}", other.path().string());
        }
    }
    // Writes a crash cut short (publish_file's temps), unless their writer lives.
    remove_stale_temps(dir / "k", "", kTag);
    remove_stale_temps(dir / "v", "", kTag);
    directory = dir;
    budget_bytes = static_cast<std::uintmax_t>(budget_gib) << 30;
    spdlog::info("[plan-store] templates kept in {} ({})", dir.string(),
                 budget_gib == 0 ? std::string("no limit") : "up to " + std::to_string(budget_gib) + " GiB, least recently used removed");
    // The startup sweep (the store's size, bodies no key names, the budget), on the writer thread: startup
    // does not wait for it.
    auto& w = writer_state();
    std::lock_guard writer_lock(w.mu);
    w.boot_sweep = true;
    wake_writer(w);
}

std::optional<StoredKey> load(const std::string& key) {
    const auto dir = store_directory();
    if (dir.empty()) return std::nullopt;
    // (the file read and the fold of its queued proof runs as one step against the writer's: the key's
    //  proof_file_mu)
    std::unique_lock file_lock(proof_file_mu(key));
    // (a state of this key still waiting to be written is newer than its file: that state is the key's)
    {
        auto& w = writer_state();
        std::lock_guard lock(w.mu);
        if (const auto queued = w.pending.find(key); queued != w.pending.end()) return queued->second;
    }
    const auto path = key_path(dir, key);
    StoredKey state;
    bool dropped = false;
    {
        // (waits for a sweep that holds the store, under the caller's entry: a sweep is a directory listing
        // and some removals, far shorter than the trace a miss would cost. Not held, where the lock cannot
        // be taken at all: the read goes on, and a file a sweep removes under it reads as missing or fails
        // its checksum)
        const auto lock = gc_lock(dir, LOCK_SH);
        std::error_code missing;
        if (!std::filesystem::exists(path, missing)) return std::nullopt;   // (an error here reads as no file, as the open did)
        KeyRecord record;
        try {
            record = read_key_record(path);
            if (record.key != key) throw std::runtime_error("another key with the same digest");
        } catch (const std::exception& e) {
            spdlog::warn("[plan-store] {} ignored ({}): removed; its key is traced again", path.string(), e.what());
            std::error_code rm;
            std::filesystem::remove(path, rm);
            return std::nullopt;
        }
        state.exact_only = record.exact_only;
        state.reason = std::move(record.reason);
        for (auto& v : record.variants) {
            const auto digest = v.digest;
            std::shared_ptr<PlanVariant> body;
            try {
                body = read_body(dir, digest);
            } catch (const std::exception& e) {
                // (the file itself does not read: no key can use it)
                spdlog::warn("[plan-store] variant {} of {} ignored ({}): removed; that variant is traced again",
                             digest.substr(0, 16), path.string(), e.what());
                std::error_code rm;
                std::filesystem::remove(body_path(dir, digest), rm);
                dropped = true;
                continue;
            }
            try {
                state.variants.push_back(stored_variant(std::move(v), std::move(body)));
            } catch (const std::exception& e) {
                // (this key's record of it is wrong; the body is whole, and another key may name it)
                spdlog::warn("[plan-store] variant {} of {} ignored ({}): dropped from this key; that variant is traced again",
                             digest.substr(0, 16), path.string(), e.what());
                dropped = true;
            }
        }
        // (a use: the budget removes the least recently used keys)
        std::error_code touched;
        std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), touched);
    }
    // (runs queued for this key that the file does not hold yet: taken into the state read, and the state written
    //  again at once -- a loaded entry that later saved a state read before them would have overwritten them)
    bool folded = false;
    {
        auto& w = writer_state();
        std::lock_guard lock(w.mu);
        if (const auto runs = w.proof_runs.find(key); runs != w.proof_runs.end()) {
            for (auto& v : state.variants)
                if (const auto* name = v.variant ? v.variant->stored_digest() : nullptr)
                    if (const auto queued = runs->second.find(*name); queued != runs->second.end()) {
                        merge_runs(v.proof, queued->second);
                        folded = true;
                    }
            w.proof_runs.erase(runs);
        }
    }
    // The key file written again at once without what was dropped, so it names only bodies that exist.
    if (dropped || folded) save(key, state);
    return state;
}

std::pair<std::string, StoredKey> read_file(const std::filesystem::path& path) {
    auto record = read_key_record(path);
    const auto dir = path.parent_path().parent_path();
    StoredKey state;
    state.exact_only = record.exact_only;
    state.reason = std::move(record.reason);
    for (auto& v : record.variants) {
        const auto digest = v.digest;
        try {
            state.variants.push_back(stored_variant(std::move(v), read_body(dir, digest)));
        } catch (const std::exception& e) {
            throw std::runtime_error("variant " + digest.substr(0, 16) + ": " + e.what());
        }
    }
    return {std::move(record.key), std::move(state)};
}

void save(const std::string& key, StoredKey state) {
    if (store_directory().empty()) return;
    auto& w = writer_state();
    std::lock_guard lock(w.mu);
    // (runs queued for a key read from its file while it waited: carried into the state that replaces it)
    if (const auto runs = w.proof_runs.find(key); runs != w.proof_runs.end()) {
        for (auto& v : state.variants)
            if (const auto* name = v.variant ? v.variant->stored_digest() : nullptr)
                if (const auto queued = runs->second.find(*name); queued != runs->second.end())
                    merge_runs(v.proof, queued->second);
        w.proof_runs.erase(runs);
    }
    w.pending.insert_or_assign(key, std::move(state));
    wake_writer(w);
}

std::unique_lock<std::mutex> proof_lock(const std::string& key) { return std::unique_lock(proof_file_mu(key)); }

void add_run(VariantProof& proof, bool defective, std::uint64_t residual, bool revoke) {
    ++proof.runs;
    if (defective) ++proof.defective;
    else proof.residual_max = std::max(proof.residual_max, residual);
    proof.revoked = proof.revoked || revoke;
}

void add_proof_run(const std::string& key, const std::string& digest, bool defective, std::uint64_t residual,
                   bool revoke) {
    if (store_directory().empty()) return;
    auto& w = writer_state();
    std::lock_guard lock(w.mu);
    if (const auto queued = w.pending.find(key); queued != w.pending.end()) {
        for (auto& v : queued->second.variants)
            if (const auto* name = v.variant ? v.variant->stored_digest() : nullptr; name && *name == digest) {
                add_run(v.proof, defective, residual, revoke);
                return;
            }
        return;   // (not in the state that will be written: a variant since discarded)
    }
    add_run(w.proof_runs[key][digest], defective, residual, revoke);
    wake_writer(w);
}

}  // namespace foxburrow::plan::store
