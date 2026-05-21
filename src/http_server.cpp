#include "foxburrow/http_server.hpp"

#include "foxburrow/bgremover_cache.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/job_store.hpp"
#include "foxburrow/model_registry.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/tagger.hpp"
#include "foxburrow/tagger_cache.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/upscaler_cache.hpp"
#include "foxburrow/v2/job.hpp"
#include "foxburrow/v2/work_queue.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <nlohmann/json.hpp>

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/beast/websocket.hpp>
#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <regex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace foxburrow {

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
using tcp = asio::ip::tcp;

namespace {

// ===========================================================================
// WebSocket support.
//
// Protocol (server ↔ client, JSON text frames):
//
//   Client → Server commands:
//     {"type":"hello", "client":"<arbitrary>"}
//     {"type":"subscribe",   "topic":"<topic>"}        // accepts string OR array
//     {"type":"unsubscribe", "topic":"<topic>"}
//     {"type":"cancel", "job_id":"<id>"}
//     {"type":"ping"}
//
//   Server → Client events:
//     {"type":"welcome", "version":"v1", "default_topics":["all"]}
//     {"type":"ack", "of":"<cmd>", ...}
//     {"type":"error", "code":"...", "message":"..."}
//     {"type":"pong"}
//     {"type":"job_event", "job_id":"...", "kind":"...", "old":"...","new":"...","progress_pct":N}
//     {"type":"status_update", ...}  (periodic, 5s)
//
//   Topics:
//     "all"                  every event (default subscription)
//     "jobs"                 every job_event
//     "job:<id>"             events for one specific job
//     "status"               periodic status_update
//     "models"               model_added / model_removed
//     "gpus"                 gpu state changes (reserved)
//
// Concurrency: each session has one reader thread (the connection thread that
// upgraded) and one writer thread spawned at upgrade. They share a
// std::mutex+cv-protected outbound deque. Beast permits concurrent sync
// read+write on the same stream as long as writes are serialized, which the
// single writer guarantees. Control frames (ping/pong/close) are handled
// transparently by beast.
// ===========================================================================

class WSSession : public std::enable_shared_from_this<WSSession> {
public:
    using Stream = websocket::stream<tcp::socket>;

    WSSession(Stream stream, std::uint64_t session_id)
        : ws_(std::move(stream)), session_id_(session_id) {}

    Stream& stream() { return ws_; }
    std::uint64_t session_id() const { return session_id_; }

    // Outbound frames carry both their payload AND their type discriminator
    // so the writer thread can flip ws_.binary() / ws_.text() correctly
    // per-frame. Binary frames are used for result bytes (PNG, RGBA upscale,
    // bgremove cutouts); text frames carry every command and event.
    struct OutboundFrame {
        bool binary;
        std::string data;
    };

    void push_text(std::string frame)   { push_frame(false, std::move(frame)); }
    void push_binary(std::string bytes) { push_frame(true,  std::move(bytes)); }

    // Convenience for the common JSON-text case.
    void push_json(const nlohmann::json& j) { push_text(j.dump()); }

    // Push a text+binary pair atomically. Critical for the result_ready
    // protocol — the bot reads the text frame to learn how big the
    // attachment is, then expects the next binary frame to be that
    // attachment. If two completion handlers fire concurrently and we
    // pushed text/binary as two independent calls, the queue could
    // interleave: text-A, text-B, bin-A, bin-B → the bot would attribute
    // bin-A to result B. This method takes the per-session mutex once
    // for both pushes so the pair always lands contiguously.
    void push_text_then_binary(std::string text, std::string bin) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closing_) return;
            if (outbound_.size() > 1022) {   // leave room for the pair
                spdlog::warn("ws: session backlog at cap, closing");
                closing_ = true;
                cv_.notify_all();
                return;
            }
            outbound_.push_back(OutboundFrame{false, std::move(text)});
            outbound_.push_back(OutboundFrame{true,  std::move(bin)});
        }
        cv_.notify_one();
    }

    void mark_closing() {
        std::lock_guard<std::mutex> lk(mu_);
        closing_ = true;
        cv_.notify_all();
    }

    bool subscribed_to(const std::string& topic) const {
        std::lock_guard<std::mutex> lk(mu_);
        return subs_.count(topic) > 0 || subs_.count("all") > 0;
    }

    void subscribe(const std::string& topic) {
        std::lock_guard<std::mutex> lk(mu_);
        subs_.insert(topic);
    }

    void unsubscribe(const std::string& topic) {
        std::lock_guard<std::mutex> lk(mu_);
        subs_.erase(topic);
    }

    // ----- Pending submit handshake (text frame followed by binary). -----
    //
    // The bot's submit protocol is:
    //   text:   {"type":"submit_<kind>","req_id":"...","params":{...},
    //            "payload_bytes":N}     // N=0 → no binary attachment
    //   binary: <N bytes of image data> (only if N>0)
    //
    // We stash the parsed text command here so the next incoming binary
    // frame on this session can be matched to it. Only one submit-with-
    // attachment may be pending per session — the bot serializes submits
    // through its single writer lane, so this is a non-issue in practice.
    struct PendingSubmit {
        std::string  req_id;
        std::string  kind_str;
        nlohmann::json params;
        std::size_t  expected_bytes = 0;
    };

    void set_pending_submit(PendingSubmit p) {
        std::lock_guard<std::mutex> lk(mu_);
        pending_submit_ = std::move(p);
    }
    std::optional<PendingSubmit> take_pending_submit() {
        std::lock_guard<std::mutex> lk(mu_);
        auto p = std::move(pending_submit_);
        pending_submit_.reset();
        return p;
    }
    bool has_pending_submit() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_submit_.has_value();
    }

    // Writer thread loop. Returns when closing_ goes true and the queue
    // drains, or on a fatal beast write error. Caller calls mark_closing()
    // from the reader thread on disconnect.
    void writer_loop() {
        for (;;) {
            OutboundFrame f;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]{ return closing_ || !outbound_.empty(); });
                if (outbound_.empty() && closing_) return;
                f = std::move(outbound_.front());
                outbound_.pop_front();
            }
            beast::error_code ec;
            ws_.binary(f.binary);
            ws_.write(asio::buffer(f.data), ec);
            if (ec) {
                spdlog::debug("ws write: {}", ec.message());
                std::lock_guard<std::mutex> lk(mu_);
                closing_ = true;
                return;
            }
        }
    }

private:
    void push_frame(bool binary, std::string data) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closing_) return;
            // Hard cap: never let one slow client OOM the daemon. If the
            // queue gets pathological we mark the session for close. Result
            // bytes can be MB-sized, so cap on the queue length not the
            // total bytes here — a sustained backlog of any length is the
            // real failure mode.
            if (outbound_.size() > 1024) {
                spdlog::warn("ws: session backlog > 1024 frames, closing");
                closing_ = true;
                cv_.notify_all();
                return;
            }
            outbound_.push_back(OutboundFrame{binary, std::move(data)});
        }
        cv_.notify_one();
    }

    Stream ws_;
    std::uint64_t session_id_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<OutboundFrame> outbound_;
    std::unordered_set<std::string> subs_{"all"};   // default
    std::optional<PendingSubmit> pending_submit_;
    bool closing_ = false;
};

class WSManager {
public:
    static WSManager& get() { static WSManager m; return m; }

    std::uint64_t next_session_id() {
        return next_session_id_.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    void add(const std::shared_ptr<WSSession>& s) {
        std::lock_guard<std::mutex> lk(mu_);
        sessions_.push_back(s);
    }

    void remove(const std::shared_ptr<WSSession>& s) {
        std::lock_guard<std::mutex> lk(mu_);
        sessions_.erase(
            std::remove_if(sessions_.begin(), sessions_.end(),
                [&](const std::weak_ptr<WSSession>& w) {
                    auto sp = w.lock();
                    return !sp || sp.get() == s.get();
                }),
            sessions_.end());
        // Drop any stale submitter pointers for this session — if a job
        // it submitted is still running, we'll just discover the dead
        // weak_ptr at result-routing time.
    }

    // Fan out a frame to all sessions whose subscription set intersects
    // `topics` (or who are subscribed to "all"). Each matching session
    // receives the frame exactly once even if multiple topics match.
    void broadcast(std::initializer_list<std::string> topics,
                   const std::string& frame) {
        std::vector<std::shared_ptr<WSSession>> sinks;
        {
            std::lock_guard<std::mutex> lk(mu_);
            sinks.reserve(sessions_.size());
            for (auto it = sessions_.begin(); it != sessions_.end(); ) {
                auto sp = it->lock();
                if (!sp) { it = sessions_.erase(it); continue; }
                bool match = false;
                for (const auto& t : topics) {
                    if (sp->subscribed_to(t)) { match = true; break; }
                }
                if (match) sinks.push_back(sp);
                ++it;
            }
        }
        for (auto& s : sinks) s->push_text(frame);
    }

    // Same fanout but for a binary blob (e.g. server-pushed image bytes).
    // Used by point-to-point result_ready delivery via lookup_submitter
    // rather than topic broadcast — callers pass a single session.
    static void send_binary_to(const std::shared_ptr<WSSession>& s,
                               std::string bytes)
    {
        s->push_binary(std::move(bytes));
    }

    // Track which session submitted which job (and the client's req_id),
    // so when the job completes we can deliver the result point-to-point
    // back to that specific session. HTTP-submitted jobs never register,
    // and the lookup returns null — broadcast topics still get the
    // job_event, just no result_ready handshake.
    struct SubmitterInfo {
        std::weak_ptr<WSSession> session;
        std::string              req_id;
    };

    void register_submitter(const std::string& job_id,
                            const std::shared_ptr<WSSession>& s,
                            std::string req_id)
    {
        std::lock_guard<std::mutex> lk(submit_mu_);
        SubmitterInfo info;
        info.session = s;
        info.req_id  = std::move(req_id);
        submitters_[job_id] = std::move(info);
    }

    std::optional<SubmitterInfo> pop_submitter(const std::string& job_id) {
        std::lock_guard<std::mutex> lk(submit_mu_);
        auto it = submitters_.find(job_id);
        if (it == submitters_.end()) return std::nullopt;
        auto info = std::move(it->second);
        submitters_.erase(it);
        return info;
    }

    std::size_t size() {
        std::lock_guard<std::mutex> lk(mu_);
        return sessions_.size();
    }

private:
    WSManager() = default;
    std::mutex mu_;
    std::vector<std::weak_ptr<WSSession>> sessions_;
    std::atomic<std::uint64_t> next_session_id_{0};

    std::mutex submit_mu_;
    std::unordered_map<std::string, SubmitterInfo> submitters_;
};

// ===========================================================================
// StatusBroadcaster — pushes the canonical capacity snapshot to all sessions
// subscribed to the `status` topic. Two trigger sources:
//   1. dirty-flag (notify_dirty()), fired on every state transition that
//      affects in_flight / max_concurrent / residency; debounced to a
//      minimum 100ms inter-push interval so a flurry of state changes
//      coalesces to a single frame.
//   2. heartbeat (every 5s), so a freshly-connected client always sees a
//      recent snapshot regardless of activity.
//
// Carries a monotonic `seq` so the bot can detect missed events (e.g. across
// a dropped connection) and force a fresh `fetch_inventory` resync.
// ===========================================================================

class StatusBroadcaster {
public:
    static StatusBroadcaster& get() {
        static StatusBroadcaster inst;
        return inst;
    }

    // Wired once at HttpServer construction. Idempotent: a second call
    // with the same pointer is a no-op; a different pointer logs and
    // ignores (we only support one dispatcher per process).
    void install(Dispatcher* d) {
        std::lock_guard<std::mutex> lk(mu_);
        if (dispatcher_ && dispatcher_ != d) {
            spdlog::warn("StatusBroadcaster: dispatcher re-install ignored");
            return;
        }
        if (running_) return;
        dispatcher_ = d;
        running_ = true;
        stop_ = false;
        thr_ = std::thread(&StatusBroadcaster::loop, this);
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stop_ = true;
            cv_.notify_all();
        }
        if (thr_.joinable()) thr_.join();
        std::lock_guard<std::mutex> lk(mu_);
        running_ = false;
    }

    // Wake the loop for an immediate (debounced) push. Cheap; safe to call
    // from any thread including the JobStore event callback path.
    void notify_dirty() {
        std::lock_guard<std::mutex> lk(mu_);
        dirty_ = true;
        cv_.notify_one();
    }

    ~StatusBroadcaster() { shutdown(); }

private:
    StatusBroadcaster() = default;
    void loop();
    nlohmann::json build_snapshot();

    Dispatcher* dispatcher_ = nullptr;
    std::thread thr_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool dirty_ = false;
    bool running_ = false;
    std::atomic<std::uint64_t> seq_{0};
    std::chrono::steady_clock::time_point last_push_{};
};

// Translate a JobEvent into a JSON frame.
std::string ws_format_job_event(const JobStore::JobEvent& ev) {
    nlohmann::json j;
    j["type"]         = "job_event";
    j["job_id"]       = ev.id;
    j["kind"]         = job_kind_str(ev.kind);
    j["old_state"]    = job_state_str(ev.old_state);
    j["new_state"]    = job_state_str(ev.new_state);
    j["progress_pct"] = ev.progress_pct;
    if (ev.worker_index) j["worker_index"] = *ev.worker_index;
    if (!ev.error.empty()) j["error"] = ev.error;
    if (!ev.stage.empty()) j["stage"] = ev.stage;
    return j.dump();
}

// Forward declarations for helpers defined later in this TU but used by
// the WebSocket submit / inventory / status paths below. The actual
// definitions live alongside their HTTP-path siblings (parse_generate_query
// for params, entry_to_json for inventory entries).
nlohmann::json entry_to_json(const ModelEntry& e);
GenerateRequest parse_generate_query(
    const std::unordered_map<std::string, std::string>& q);

// get_or<T> template — primary declared once, specialized below; both
// the HTTP and WS paths consume the same overload set, so we forward-
// declare here. Explicit instantiations are at the original definition
// site further down.
template <typename T>
T get_or(const std::unordered_map<std::string, std::string>& q,
         const std::string& k, T def);
template <> std::string get_or(const std::unordered_map<std::string, std::string>&,
                               const std::string&, std::string);
template <> int         get_or(const std::unordered_map<std::string, std::string>&,
                               const std::string&, int);
template <> float       get_or(const std::unordered_map<std::string, std::string>&,
                               const std::string&, float);
template <> int64_t     get_or(const std::unordered_map<std::string, std::string>&,
                               const std::string&, int64_t);
template <> double      get_or(const std::unordered_map<std::string, std::string>&,
                               const std::string&, double);

// ===========================================================================
// WebSocket-only submit/result helpers.
//
// Foxburrow-cpp's REST POST /api/v1/jobs/<kind> stays available for tooling
// (curl, dashboards, smoke tests), but the bot driver talks ONLY over WS.
// These helpers mirror the HTTP submit path with two changes:
//   1. params come in as a JSON object rather than URL query.
//   2. image-input kinds get their bytes from a binary frame following the
//      command, not from the HTTP body.
// ===========================================================================

// Per-process stable identifier. Generated once at first call. Format is
// "fxb-<8-hex>" — short, log-friendly, no PII; uniqueness is good enough
// to disambiguate which daemon a WS client is talking to. The bot uses
// this to scope its local mirror state per-burrow.
const std::string& ws_instance_id() {
    static const std::string id = []{
        std::random_device rd;
        std::mt19937_64 rng(rd());
        std::uniform_int_distribution<std::uint64_t> pick;
        char buf[24];
        std::snprintf(buf, sizeof(buf), "fxb-%08lx",
                      static_cast<unsigned long>(pick(rng) & 0xFFFFFFFFULL));
        return std::string(buf);
    }();
    return id;
}

// Translate a JSON params object into the same string-map shape the
// existing parse_generate_query / parse_*_query helpers consume. Lets
// the WS path reuse the HTTP code's mature param-parsing without
// re-implementing every field.
std::unordered_map<std::string, std::string>
json_object_to_query_map(const nlohmann::json& obj)
{
    std::unordered_map<std::string, std::string> out;
    if (!obj.is_object()) return out;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
        const auto& v = it.value();
        if      (v.is_string())  out[it.key()] = v.get<std::string>();
        else if (v.is_boolean()) out[it.key()] = v.get<bool>() ? "true" : "false";
        else if (v.is_number_integer())
                                 out[it.key()] = std::to_string(v.get<std::int64_t>());
        else if (v.is_number())  out[it.key()] = std::to_string(v.get<double>());
        else if (v.is_null())    /* skip */;
        else                     out[it.key()] = v.dump();   // arrays/objects: keep raw
    }
    return out;
}

// Push the inventory snapshot to one session. Sent right after `welcome`
// (so a fresh client has everything in hand before its first request)
// and on demand via `{"type":"fetch_inventory"}`.
//
// For large LoRA libraries (200k+ on production), the LoRA list is
// chunked: an initial `inventory` frame carries small lists inline + the
// first LoRA page; follow-up `inventory_loras` frames stream the
// remaining pages; `inventory_done` marks completion. Chunk size is
// chosen so each frame stays under ~1 MiB JSON.
void ws_push_inventory(WSSession& session, Dispatcher& dispatcher) {
    auto& reg = dispatcher.registry();

    nlohmann::json head;
    head["type"]        = "inventory";
    head["instance_id"] = ws_instance_id();

    // Capabilities union and per-kind ceiling — duplicated from welcome
    // so a one-shot fetch_inventory delivers a self-contained snapshot.
    nlohmann::json caps = nlohmann::json::array();
    for (const auto& c : dispatcher.capabilities_union()) caps.push_back(c);
    head["capabilities"] = std::move(caps);
    nlohmann::json mc;
    for (auto kind : {JobKind::Generate, JobKind::Upscale, JobKind::Tag,
                      JobKind::Bgremove, JobKind::Caption})
    {
        mc[job_kind_str(kind)] = dispatcher.max_concurrent(kind);
    }
    // Aggregate main-lane ceiling: how many non-tag jobs can ACTUALLY
    // run in parallel on this burrow. The async_thread serializes
    // generate/upscale/bgremove/caption per worker, so the honest cap
    // is the number of main-lane-capable workers, not the sum of
    // per-kind values. Clients gate non-tag dispatch on this single
    // number; per-kind values stay for telemetry.
    mc["main_lane"] = dispatcher.max_concurrent_main_lane();
    // Per-capability counts: how many workers can host this specific
    // capability. The bot uses these as ADDITIONAL gates on top of
    // main_lane — e.g. sdxl_hires=1 means at most one hires job can
    // be in flight no matter how many main_lane slots are free,
    // because only one card is big enough to do the hires denoise.
    for (const auto& cap : {"sdxl", "sdxl_hires", "sd15", "sd15_hires",
                            "zimage", "zimage_hires",
                            "flux2", "flux2_hires", "upscale",
                            "bgremove", "vlm"})
    {
        mc[cap] = dispatcher.max_concurrent_for_capability(cap);
    }
    head["max_concurrent"] = std::move(mc);

    // Checkpoints — typically tens, not thousands. Inline.
    nlohmann::json ckpts = nlohmann::json::array();
    for (const auto& e : reg.list_checkpoints_of_kind(ModelKind::SDXLCheckpoint)) {
        ckpts.push_back(entry_to_json(e));
    }
    for (const auto& e : reg.list_checkpoints_of_kind(ModelKind::ZImageDiT)) {
        ckpts.push_back(entry_to_json(e));
    }
    for (const auto& e : reg.list_checkpoints_of_kind(ModelKind::Flux2DiT)) {
        ckpts.push_back(entry_to_json(e));
    }
    head["checkpoints"] = std::move(ckpts);

    // Pull the LoRA list up-front; we'll chunk it.
    const auto all_loras = reg.list_loras_of_arch("");
    head["loras_total"] = all_loras.size();

    static constexpr std::size_t kPageSize = 1000;
    nlohmann::json first_page = nlohmann::json::array();
    const std::size_t first_n = std::min<std::size_t>(kPageSize, all_loras.size());
    for (std::size_t i = 0; i < first_n; ++i) {
        first_page.push_back(entry_to_json(all_loras[i]));
    }
    head["loras"] = std::move(first_page);
    head["loras_more"] = all_loras.size() > kPageSize;
    session.push_json(head);

    // Subsequent pages.
    for (std::size_t off = kPageSize; off < all_loras.size(); off += kPageSize) {
        nlohmann::json page;
        page["type"]      = "inventory_loras";
        page["page_off"]  = off;
        page["page_size"] = std::min(kPageSize, all_loras.size() - off);
        nlohmann::json arr = nlohmann::json::array();
        const std::size_t end = std::min(off + kPageSize, all_loras.size());
        for (std::size_t i = off; i < end; ++i) {
            arr.push_back(entry_to_json(all_loras[i]));
        }
        page["loras"] = std::move(arr);
        page["more"]  = end < all_loras.size();
        session.push_json(page);
    }

    nlohmann::json done;
    done["type"]         = "inventory_done";
    done["loras_total"]  = all_loras.size();
    session.push_json(done);
}

// Push the result of a finished job back to its submitting session.
// Image-result kinds get a {type:"result_ready", ...} text frame
// describing the binary payload, immediately followed by the binary
// frame itself. Tag / caption kinds embed the JSON result inline (no
// binary frame). Failed jobs deliver `{type:"result_ready",ok:false,
// error:"..."}` with no binary frame.
void ws_push_result_ready(WSSession& session,
                          const WSManager::SubmitterInfo& info,
                          const std::string& job_id)
{
    auto jv = global_job_store().get(job_id);
    if (!jv) {
        // Job evicted between completion and result delivery — extremely
        // unlikely (jobs are retained for 1 hour by default), but harmless.
        return;
    }
    nlohmann::json meta;
    meta["type"]   = "result_ready";
    meta["req_id"] = info.req_id;
    meta["job_id"] = job_id;
    meta["kind"]   = job_kind_str(jv->kind);
    const auto state = jv->state.load();
    if (state == JobState::Failed) {
        meta["ok"]    = false;
        meta["error"] = jv->error;
        session.push_json(meta);
        return;
    }
    if (state == JobState::Cancelled) {
        meta["ok"]      = false;
        meta["reason"]  = "cancelled";
        session.push_json(meta);
        return;
    }
    if (state != JobState::Done) {
        // Caller fired this on a non-terminal event by mistake — defer.
        return;
    }
    if (jv->result_evicted.load()) {
        meta["ok"]     = false;
        meta["reason"] = "result_evicted";
        session.push_json(meta);
        return;
    }
    meta["ok"] = true;

    // Image kinds carry std::vector<std::uint8_t>; tag / caption carry
    // nlohmann::json. Visit the variant to pick the right framing.
    std::visit([&](auto&& r) {
        using T = std::decay_t<decltype(r)>;
        if constexpr (std::is_same_v<T, std::vector<std::uint8_t>>) {
            // Binary result — PNG (or RGBA cutout for bgremove). Push
            // metadata + binary as an ATOMIC pair so concurrent
            // completion broadcasts can't interleave between them.
            const char* ct = "image/png";
            meta["content_type"] = ct;
            meta["bytes"]        = r.size();
            session.push_text_then_binary(meta.dump(),
                                          std::string(r.begin(), r.end()));
        } else if constexpr (std::is_same_v<T, nlohmann::json>) {
            meta["content_type"] = "application/json";
            meta["result"]       = r;
            session.push_json(meta);
        } else {
            // std::monostate or future variants — emit metadata only.
            session.push_json(meta);
        }
    }, jv->result);
}

// Centralised submit path. Builds a Job from (kind, params, image_bytes),
// inserts into JobStore, registers the WS session as the submitter so the
// eventual result_ready lands point-to-point. Tag jobs additionally go
// onto the dispatcher's central tagger queue. Errors return early with
// a `submit_error` frame; success emits `submitted`.
void ws_handle_submit(WSSession& session,
                      Dispatcher& dispatcher,
                      const std::string& req_id,
                      const std::string& kind_str,
                      const nlohmann::json& params,
                      std::vector<std::uint8_t>&& image_bytes)
{
    auto& store = global_job_store();
    auto& stats = global_traffic_stats();

    auto err = [&](const std::string& code, const std::string& msg) {
        nlohmann::json e;
        e["type"]    = "submit_error";
        e["req_id"]  = req_id;
        e["code"]    = code;
        e["message"] = msg;
        session.push_json(e);
    };

    Job job;
    bool kind_ok = false;
    try {
        const auto q = json_object_to_query_map(params);
        if (kind_str == "generate") {
            job.kind   = JobKind::Generate;
            job.params = parse_generate_query(q);
            kind_ok    = true;
        } else if (kind_str == "img2img") {
            auto g = parse_generate_query(q);
            g.denoising_strength = get_or<float>(q, "denoising_strength", 0.75f);
            if (image_bytes.empty()) {
                return err("missing_payload",
                           "img2img: expected binary attachment with init image");
            }
            g.init_image = std::move(image_bytes);
            job.kind = JobKind::Generate;
            job.params = std::move(g);
            kind_ok = true;
        } else if (kind_str == "upscale") {
            UpscaleParams p;
            p.upscaler_name       = get_or<std::string>(q, "upscaler", "");
            p.forced_engine       = get_or<std::string>(q, "engine", "");
            p.tile_size_override  = std::max(0, get_or<int>(q, "tile_size", 0));
            p.tile_pad            = std::max(0, get_or<int>(q, "tile_pad", 10));
            p.tile_batch_override = std::max(0, get_or<int>(q, "tile_batch", 0));
            p.channels_last       = get_or<int>(q, "channels_last", 1) != 0;
            p.trt                 = get_or<int>(q, "trt", 1) != 0;
            if (image_bytes.empty()) {
                return err("missing_payload", "upscale: expected binary attachment");
            }
            p.input = std::move(image_bytes);
            job.kind = JobKind::Upscale;
            job.params = std::move(p);
            kind_ok = true;
        } else if (kind_str == "tag") {
            TagParams p;
            p.tagger_name = get_or<std::string>(q, "model", "");
            p.threshold   = get_or<float>(q, "threshold", 0.2f);
            p.top_k       = std::max(1, get_or<int>(q, "top_k", 250));
            if (image_bytes.empty()) {
                return err("missing_payload", "tag: expected binary attachment");
            }
            p.input = std::move(image_bytes);
            job.kind = JobKind::Tag;
            job.params = std::move(p);
            kind_ok = true;
        } else if (kind_str == "bgremove") {
            BgremoveParams p;
            p.bgremover_name = get_or<std::string>(q, "model", "");
            p.output_format  = get_or<std::string>(q, "format", "rgba");
            if (image_bytes.empty()) {
                return err("missing_payload", "bgremove: expected binary attachment");
            }
            p.input = std::move(image_bytes);
            job.kind = JobKind::Bgremove;
            job.params = std::move(p);
            kind_ok = true;
        } else if (kind_str == "caption") {
            CaptionParams p;
            if (auto it = q.find("system_prompt"); it != q.end()) p.system_prompt = it->second;
            if (auto it = q.find("user_prompt");   it != q.end()) p.user_prompt   = it->second;
            p.max_new_tokens = std::max(1, get_or<int>(q, "max_new_tokens", 256));
            p.temperature    = get_or<double>(q, "temperature", 0.6);
            p.top_p          = get_or<double>(q, "top_p", 0.9);
            p.seed           = get_or<std::int64_t>(q, "seed", -1);
            if (image_bytes.empty()) {
                return err("missing_payload", "caption: expected binary attachment");
            }
            p.input = std::move(image_bytes);
            job.kind = JobKind::Caption;
            job.params = std::move(p);
            kind_ok = true;
        }
    } catch (const std::exception& e) {
        return err("bad_params", e.what());
    }
    if (!kind_ok) {
        return err("unknown_kind", "unrecognized submit kind: " + kind_str);
    }

    // Tag fast-path: validate provisioning BEFORE inserting so a 503
    // analog comes back immediately, not as a fail-state job.
    if (job.kind == JobKind::Tag) {
        const auto& tp = std::get<TagParams>(job.params);
        if (!dispatcher.tagging_available()) {
            return err("tagging_unavailable",
                "no GPU has a tagger model pinned in foxburrow.ini");
        }
        const std::string resolved = dispatcher.resolve_pinned_tagger(tp.tagger_name);
        if (!dispatcher.tagger_model_available(resolved)) {
            return err("tagger_unavailable",
                "requested tagger '" + resolved + "' is not pinned on any GPU");
        }
        std::get<TagParams>(job.params).tagger_name = resolved;
    }

    // Admission backstop: reject submissions that would push us past the
    // ceiling. The bot already tracks max_concurrent and is supposed to
    // throttle itself, but a buggy/old client can leak through — so the
    // daemon enforces too. We allow a small queue (ceiling itself, i.e.
    // ~1× pipeline depth) so steady-state pipelining isn't penalized.
    // A client hitting this should retry on its next scheduling tick.
    //
    // Tag uses its own per-kind counter (tagger_thread is independent).
    // All other kinds share each worker's async_thread, so we gate
    // them on the cross-kind main-lane aggregate — otherwise a
    // /upscale + /generate + /hires burst could each pass per-kind
    // checks and still overflow the burrow's parallel capacity.
    if (job.kind == JobKind::Tag) {
        const std::size_t ceiling = dispatcher.max_concurrent(JobKind::Tag);
        if (ceiling > 0) {
            const std::size_t active = store.count_active_for_kind(JobKind::Tag);
            if (active >= ceiling * 2) {
                return err("queue_full",
                    "burrow at capacity for tag: " + std::to_string(active) +
                    " active vs ceiling " + std::to_string(ceiling) +
                    " — retry shortly");
            }
        }
    } else {
        const std::size_t ceiling = dispatcher.max_concurrent_main_lane();
        if (ceiling > 0) {
            const std::size_t active = store.count_active_main_lane();
            if (active >= ceiling * 2) {
                return err("queue_full",
                    "burrow main lane at capacity (kind '" + kind_str +
                    "'): " + std::to_string(active) + " active vs ceiling " +
                    std::to_string(ceiling) + " — retry shortly");
            }
        }
    }

    stats.on_submit(job.kind);
    const std::string id = store.insert(std::move(job));

    // Register THIS session as the submitter so result_ready routes
    // back point-to-point — even if the session is also subscribed to
    // the `jobs` topic broadcast.
    WSManager::get().register_submitter(
        id,
        std::const_pointer_cast<WSSession>(session.shared_from_this()),
        req_id);

    if (kind_str == "tag") {
        dispatcher.enqueue_tag(id);
    }

    nlohmann::json ok;
    ok["type"]          = "submitted";
    ok["req_id"]        = req_id;
    ok["job_id"]        = id;
    ok["kind"]          = kind_str;
    ok["submitted_at"]  = [&]{
        auto jv = store.get(id);
        return jv ? job_to_json(*jv)["submitted_at"] : nlohmann::json(nullptr);
    }();
    session.push_json(ok);
}

// Build the status_update snapshot. Pulled out of StatusBroadcaster::loop
// so we can also use it as the canonical /api/v1/status REST shape.
nlohmann::json status_snapshot_json(Dispatcher& dispatcher) {
    nlohmann::json out;
    auto& stats = global_traffic_stats();
    auto snap = stats.snapshot();
    static const std::array<JobKind, 5> kKinds = {
        JobKind::Generate, JobKind::Upscale, JobKind::Tag,
        JobKind::Bgremove, JobKind::Caption,
    };
    nlohmann::json endpoints;
    for (std::size_t i = 0; i < kKinds.size(); ++i) {
        nlohmann::json e;
        e["max_concurrent"]      = dispatcher.max_concurrent(kKinds[i]);
        e["in_flight"]           = snap[i].in_flight;
        e["queue_depth"]         = snap[i].queued;
        e["p50_ms"]              = snap[i].p50_ms;
        e["p95_ms"]              = snap[i].p95_ms;
        e["p99_ms"]              = snap[i].p99_ms;
        e["completed_last_hour"] = snap[i].completed_last_hour;
        e["completed_lifetime"]  = snap[i].completed_lifetime;
        endpoints[job_kind_str(kKinds[i])] = std::move(e);
    }
    out["endpoints"] = std::move(endpoints);

    // Cross-kind main-lane ceiling — see Dispatcher::max_concurrent_main_lane.
    // Lives at the top level so the bot's status_update parser picks it up
    // alongside the per-endpoint values without nesting weirdness.
    out["max_concurrent_main_lane"] = dispatcher.max_concurrent_main_lane();

    // Per-capability ceilings — how many workers can host each cap.
    // The bot enforces these as ADDITIONAL gates on top of main_lane
    // (so e.g. dispatching a 2nd sdxl_hires job is blocked when only
    // one card has the cap, even if main_lane still has a free slot).
    nlohmann::json cap_caps;
    for (const auto& cap : {"sdxl", "sdxl_hires", "sd15", "sd15_hires",
                            "zimage", "zimage_hires", "upscale",
                            "bgremove", "vlm"}) {
        cap_caps[cap] = dispatcher.max_concurrent_for_capability(cap);
    }
    out["max_concurrent_caps"] = std::move(cap_caps);

    nlohmann::json caps = nlohmann::json::array();
    for (const auto& c : dispatcher.capabilities_union()) caps.push_back(c);
    out["capabilities"] = std::move(caps);

    // Operator-level capability advertisement (the new system —
    // the bot's PickBurrowFor logic reads job_kinds + models_available
    // to decide which burrow can handle each request type). The old
    // `capabilities` array above is back-compat and will be retired
    // once every bot deployment has migrated.
    {
        auto ad = dispatcher.build_ops_advertisement();
        nlohmann::json ops = nlohmann::json::array();
        for (const auto& o : ad.ops_available) ops.push_back(o);
        out["ops_available"] = std::move(ops);

        nlohmann::json models = nlohmann::json::object();
        for (const auto& [group, set] : ad.models_available) {
            nlohmann::json arr = nlohmann::json::array();
            for (const auto& m : set) arr.push_back(m);
            models[group] = std::move(arr);
        }
        out["models_available"] = std::move(models);

        nlohmann::json jk;
        jk["generate"]        = ad.job_kinds.generate;
        jk["generate_hires"]  = ad.job_kinds.generate_hires;
        jk["tag"]             = ad.job_kinds.tag;
        jk["upscale"]         = ad.job_kinds.upscale;
        jk["bgremove"]        = ad.job_kinds.bgremove;
        jk["caption"]         = ad.job_kinds.caption;
        out["job_kinds"] = std::move(jk);

        // Pixel-area limits — used by the bot to gate assignment
        // upfront (so out-of-budget jobs get a clean error instead
        // of a 5× retry storm).
        auto lim = dispatcher.pixel_limits();
        nlohmann::json pl;
        pl["generate"]        = lim.generate_pixels;
        pl["generate_hires"]  = lim.generate_hires_pixels;
        out["pixel_limits"] = std::move(pl);
    }

    // Per-GPU snapshot — names, free/used VRAM, the resident model set.
    nlohmann::json gpus = nlohmann::json::array();
    std::unordered_set<std::string> resident;
    for (const auto& wst : dispatcher.worker_statuses()) {
        nlohmann::json g;
        g["device"]     = wst.device;          // "cuda:0"
        g["name"]       = wst.device_name;
        g["index"]      = wst.index;
        g["busy"]       = wst.busy;
        g["queue"]      = wst.queue_depth;
        g["jobs_done"]  = wst.jobs_completed;
        g["total_mib"]  = wst.total_vram_bytes / (1024 * 1024);
        g["free_mib"]   = wst.free_vram_bytes  / (1024 * 1024);
        // Worker health. The bot reads `health == "quarantined"` and
        // treats this card as offline — zero slots, no routing. The
        // dispatcher already excludes quarantined workers from
        // max_concurrent_* and ops_available, so a bot that doesn't
        // know about `health` still sees the lowered capacity. New
        // bot clients can additionally surface the reason to operators.
        g["health"]                  = wst.health;
        g["health_reason"]           = wst.health_reason;
        g["health_quarantined_at"]   = wst.health_quarantined_at_ms;
        nlohmann::json loaded = nlohmann::json::array();
        for (const auto& r : wst.loaded_models) {
            loaded.push_back(r.label);
            resident.insert(r.label);
        }
        g["loaded_models"] = std::move(loaded);
        gpus.push_back(std::move(g));
    }
    out["gpus"] = std::move(gpus);

    nlohmann::json mr = nlohmann::json::array();
    for (const auto& s : resident) mr.push_back(s);
    out["models_resident"] = std::move(mr);

    // LoRA count rather than full list — the bot got the list via the
    // initial inventory frame and tracks deltas. Sending 200k names per
    // tick would saturate.
    out["loras_total"] = dispatcher.registry().stats().total_loras;
    return out;
}

void StatusBroadcaster::loop() {
    // Debounce so a flurry of state changes coalesces. The bot is
    // tolerant of slightly-stale state (it does its own optimistic slot
    // accounting), but we still want the first push within ~50 ms of
    // anything actually changing.
    constexpr auto kDebounce  = std::chrono::milliseconds(100);
    constexpr auto kHeartbeat = std::chrono::seconds(5);

    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, kHeartbeat, [this]{ return stop_ || dirty_; });
        if (stop_) return;
        const bool was_dirty = dirty_;
        dirty_ = false;
        lk.unlock();

        // If we got dirty very recently, sleep the debounce remainder.
        if (was_dirty) {
            auto since = std::chrono::steady_clock::now() - last_push_;
            if (since < kDebounce) {
                std::this_thread::sleep_for(kDebounce - since);
                lk.lock();
                // Coalesce any extra dirty flags that arrived in the meantime.
                dirty_ = false;
                lk.unlock();
            }
        }

        if (!dispatcher_) continue;
        nlohmann::json snap = build_snapshot();
        snap["type"] = "status_update";
        snap["seq"]  = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
        WSManager::get().broadcast({"status"}, snap.dump());
        last_push_ = std::chrono::steady_clock::now();
    }
}

nlohmann::json StatusBroadcaster::build_snapshot() {
    return status_snapshot_json(*dispatcher_);
}

// URL-decode utility (handles %XX and + as space).
std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '+') {
            out.push_back(' ');
        } else if (c == '%' && i + 2 < s.size()) {
            auto hex = [](char x) -> int {
                if (x >= '0' && x <= '9') return x - '0';
                if (x >= 'a' && x <= 'f') return x - 'a' + 10;
                if (x >= 'A' && x <= 'F') return x - 'A' + 10;
                return 0;
            };
            out.push_back(static_cast<char>((hex(s[i + 1]) << 4) | hex(s[i + 2])));
            i += 2;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// Parse a URL query string ("a=1&b=hello%20world") into key->value map.
std::unordered_map<std::string, std::string> parse_query(std::string_view target) {
    std::unordered_map<std::string, std::string> q;
    auto qpos = target.find('?');
    if (qpos == std::string_view::npos) return q;
    std::string_view query = target.substr(qpos + 1);
    while (!query.empty()) {
        auto amp = query.find('&');
        auto kv = query.substr(0, amp);
        auto eq = kv.find('=');
        if (eq != std::string_view::npos) {
            q.emplace(url_decode(kv.substr(0, eq)), url_decode(kv.substr(eq + 1)));
        } else {
            q.emplace(url_decode(kv), "");
        }
        if (amp == std::string_view::npos) break;
        query = query.substr(amp + 1);
    }
    return q;
}

template <typename T>
T get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, T def);

template <>
std::string get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, std::string def) {
    auto it = q.find(k); return it == q.end() ? def : it->second;
}
template <>
int get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, int def) {
    auto it = q.find(k); return it == q.end() ? def : std::stoi(it->second);
}
template <>
float get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, float def) {
    auto it = q.find(k); return it == q.end() ? def : std::stof(it->second);
}
template <>
int64_t get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, int64_t def) {
    auto it = q.find(k); return it == q.end() ? def : std::stoll(it->second);
}
template <>
double get_or(const std::unordered_map<std::string, std::string>& q, const std::string& k, double def) {
    auto it = q.find(k); return it == q.end() ? def : std::stod(it->second);
}

// Serialize one ModelEntry to JSON for the /models /loras endpoints.
nlohmann::json entry_to_json(const ModelEntry& e) {
    nlohmann::json j;
    j["name"]   = e.name;
    j["size"]   = e.size_bytes;
    j["sha256"] = e.sha256;                 // A1111/Forge full-file hash
    if (!e.sha256.empty()) {
        j["short_hash"] = e.sha256.substr(0, 10);
    }
    if (!e.sha256_data.empty()) {
        j["sha256_data"] = e.sha256_data;   // kohya/AddNet/civitai AutoV2
    }
    j["status"] =
        e.status == HashStatus::Pending ? "pending" :
        e.status == HashStatus::Hashing ? "hashing" :
        e.status == HashStatus::Ready   ? "ready" :
        e.status == HashStatus::Failed  ? "failed" : "unknown";
    switch (e.kind) {
        case ModelKind::SDXLCheckpoint: j["kind"] = "sdxl";   break;
        case ModelKind::SD15Checkpoint: j["kind"] = "sd15";   break;
        case ModelKind::ZImageDiT:      j["kind"] = "zimage"; break;
        case ModelKind::Flux2DiT:       j["kind"] = "flux2";  break;
        case ModelKind::LoRA:           j["kind"] = "lora";   break;
        default:                        j["kind"] = "unknown"; break;
    }
    if (e.kind == ModelKind::SDXLCheckpoint) {
        if (e.sdxl_v_pred) j["v_pred"] = true;
        if (e.sdxl_ztsnr)  j["ztsnr"]  = true;
    }
    if (e.kind == ModelKind::LoRA && !e.lora_arch.empty()) {
        j["arch"] = e.lora_arch;
    }
    // Cached kohya `__metadata__` blob — present iff the file had one.
    // Already JSON-stringified by the registry; embed as a parsed object so
    // clients don't have to double-decode.
    if (!e.metadata_json.empty()) {
        try {
            j["metadata"] = nlohmann::json::parse(e.metadata_json);
        } catch (...) {
            j["metadata_raw"] = e.metadata_json;
        }
    }
    return j;
}

nlohmann::json entries_to_json(const std::vector<ModelEntry>& entries) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries) arr.push_back(entry_to_json(e));
    return arr;
}

// Build a JSON 200 OK response from a payload object.
template <typename Body>
http::response<http::string_body> make_json_response(unsigned version, bool keep_alive,
                                                    const nlohmann::json& body)
{
    http::response<http::string_body> res{http::status::ok, version};
    res.set(http::field::server, "foxburrow-cpp/0.1");
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    res.body() = body.dump(2);
    res.prepare_payload();
    return res;
}

// ---------------------------------------------------------------------------
// v1 API foundation: auth + JSON body merge + error envelope + wait helper
// ---------------------------------------------------------------------------

// Constant-time string compare, used so token matching doesn't leak
// length-or-prefix info via timing.
bool constant_time_eq(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0;
}

// Extract the API token from the request. Header `Authorization: Bearer
// <token>` wins; falls back to `?apikey=<token>` query param. Returns
// empty string if neither present.
std::string extract_api_token(
    const http::request<http::string_body>& req,
    const std::unordered_map<std::string, std::string>& query)
{
    auto auth = req.find(http::field::authorization);
    if (auth != req.end()) {
        std::string_view v(auth->value().data(), auth->value().size());
        const std::string_view prefix = "Bearer ";
        if (v.size() > prefix.size() &&
            std::equal(prefix.begin(), prefix.end(), v.begin()))
        {
            return std::string(v.substr(prefix.size()));
        }
    }
    if (auto it = query.find("apikey"); it != query.end()) return it->second;
    return "";
}

// Check auth: empty server token → allow anything (dev mode). Else require
// constant-time match against either header or query token.
bool auth_ok(
    const std::string& server_token,
    const http::request<http::string_body>& req,
    const std::unordered_map<std::string, std::string>& query)
{
    if (server_token.empty()) return true;
    const std::string supplied = extract_api_token(req, query);
    if (supplied.empty()) return false;
    return constant_time_eq(supplied, server_token);
}

// Standardised error envelope.
http::response<http::string_body> make_error_response(
    unsigned version, bool keep_alive, http::status status,
    std::string message, std::string code)
{
    http::response<http::string_body> res{status, version};
    res.set(http::field::server, "foxburrow-cpp/0.1");
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    nlohmann::json body;
    body["error"] = std::move(message);
    if (!code.empty()) body["code"] = std::move(code);
    res.body() = body.dump();
    res.prepare_payload();
    return res;
}

// Poll the JobStore for a job's completion up to `timeout_ms`. Returns
// the final state on completion/failure/cancellation; returns Queued if
// it timed out (the job is still alive in the store; caller can poll).
JobState wait_for_job_completion(JobStore& store, const std::string& id, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        auto jv = store.get(id);
        if (!jv) return JobState::Cancelled;
        const auto s = jv->state.load();
        if (s == JobState::Done || s == JobState::Failed || s == JobState::Cancelled) {
            return s;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return JobState::Queued;   // timed out
}

// Helpers used by handlers to compute the default for ?wait.
bool wait_default_for(JobKind k) {
    switch (k) {
        case JobKind::Tag:
        case JobKind::Bgremove:
            return true;
        default:
            return false;
    }
}

bool parse_wait(const std::unordered_map<std::string, std::string>& q, bool fallback) {
    auto it = q.find("wait");
    if (it == q.end()) return fallback;
    return !(it->second == "false" || it->second == "0" || it->second == "no");
}

int parse_wait_timeout(const std::unordered_map<std::string, std::string>& q) {
    auto it = q.find("wait_timeout");
    if (it == q.end()) return 30000;
    try {
        return std::max(1, std::stoi(it->second));
    } catch (...) {
        return 30000;
    }
}

// Inline the result of a finished job onto the HTTP response. Handles
// either binary (PNG) or JSON results. Returns true iff a response was
// actually written — caller falls back to the standard 202+job_id when
// false (i.e. the job is still in flight, or in a state we can't serve).
bool serve_completed_inline(
    const Job& j, const std::string& job_id,
    unsigned version, bool keep_alive,
    tcp::socket& socket, beast::error_code& ec)
{
    const auto state = j.state.load();
    if (state == JobState::Done) {
        if (std::holds_alternative<std::vector<std::uint8_t>>(j.result)) {
            const auto& bytes = std::get<std::vector<std::uint8_t>>(j.result);
            http::response<http::string_body> r{http::status::ok, version};
            r.set(http::field::server, "foxburrow-cpp/0.1");
            r.set(http::field::content_type, "image/png");
            r.set("X-Job-Id", job_id);
            r.keep_alive(keep_alive);
            r.body().assign(reinterpret_cast<const char*>(bytes.data()),
                            bytes.size());
            r.prepare_payload();
            http::write(socket, r, ec);
            return true;
        }
        if (std::holds_alternative<nlohmann::json>(j.result)) {
            const auto& jb = std::get<nlohmann::json>(j.result);
            auto res = make_json_response<http::string_body>(version, keep_alive, jb);
            res.set("X-Job-Id", job_id);
            http::write(socket, res, ec);
            return true;
        }
        // monostate (no result bytes) → fall through to 202.
        return false;
    }
    if (state == JobState::Failed) {
        auto res = make_error_response(version, keep_alive,
            http::status::internal_server_error,
            j.error.empty() ? "job failed" : j.error,
            "job_failed");
        res.set("X-Job-Id", job_id);
        http::write(socket, res, ec);
        return true;
    }
    if (state == JobState::Cancelled) {
        auto res = make_error_response(version, keep_alive,
            http::status::gone, "job cancelled", "job_cancelled");
        res.set("X-Job-Id", job_id);
        http::write(socket, res, ec);
        return true;
    }
    return false;   // still queued/running — caller falls back to 202
}

// Parse A1111-style <lora:name[:weight]> tags out of a prompt. Returns the
// stripped prompt + the LoRA list. Default weight = 1.0 if omitted.
std::pair<std::string, std::vector<LoraRequest>> extract_loras(const std::string& prompt) {
    std::vector<LoraRequest> loras;
    static const std::regex re(R"(<lora:([^:>]+)(?::([0-9]+\.?[0-9]*))?>)",
                               std::regex::optimize | std::regex::ECMAScript);
    std::string out;
    out.reserve(prompt.size());
    auto it = prompt.cbegin();
    auto end = prompt.cend();
    std::smatch m;
    while (std::regex_search(it, end, m, re)) {
        out.append(it, it + m.position());
        LoraRequest l;
        l.name = m[1].str();
        l.scale = (m[2].matched && !m[2].str().empty()) ? std::stof(m[2].str()) : 1.0f;
        loras.push_back(std::move(l));
        it += m.position() + m.length();
    }
    out.append(it, end);
    // Trim double spaces left behind by tag removal.
    static const std::regex multispace(R"( {2,})");
    out = std::regex_replace(out, multispace, " ");
    return {out, loras};
}

// Build a GenerateRequest from a parsed query string. Shared by the legacy
// sync /generate endpoint and the async /jobs/generate submitter.
GenerateRequest parse_generate_query(
    const std::unordered_map<std::string, std::string>& q)
{
    GenerateRequest g;
    g.model = get_or<std::string>(q, "model", "");

    // Per-request VAE override. Sanitize: reject path separators so an HTTP
    // caller can't reach arbitrary files. Bare stems and the special
    // sentinel "embedded" are allowed.
    {
        auto v = get_or<std::string>(q, "vae", "");
        if (v.find('/') == std::string::npos &&
            v.find('\\') == std::string::npos)
        {
            g.vae_override = std::move(v);
        }
        // (silent drop on path-shaped values — log-only would be noisy)
    }

    auto [stripped_pos, prompt_loras] =
        extract_loras(get_or<std::string>(q, "prompt", "a photo of a cat"));
    g.positive_prompt = std::move(stripped_pos);
    g.negative_prompt = get_or<std::string>(q, "negative", "");
    g.loras = std::move(prompt_loras);

    g.width  = get_or<int>(q, "width", 640);
    g.height = get_or<int>(q, "height", 768);
    g.steps  = get_or<int>(q, "steps", 20);
    g.cfg_scale = get_or<float>(q, "cfg", 3.5f);
    g.seed = get_or<int64_t>(q, "seed", -1);

    // Variation seed (A1111 "subseed", Forge "variation_seed"). The bot
    // sends `subseed` + `subseed_strength`; accept both spellings.
    {
        int64_t sub = -1;
        if (auto it = q.find("subseed");        it != q.end()) sub = std::stoll(it->second);
        else if (auto it2 = q.find("variation_seed"); it2 != q.end()) sub = std::stoll(it2->second);
        g.subseed = sub;
    }
    {
        float strength = 0.0f;
        if (auto it = q.find("subseed_strength"); it != q.end()) strength = std::stof(it->second);
        else if (auto it2 = q.find("variation_strength"); it2 != q.end()) strength = std::stof(it2->second);
        g.subseed_strength = std::clamp(strength, 0.0f, 1.0f);
    }

    g.vae_tile_size    = get_or<int>(q, "tile_size", 0);
    g.vae_tile_overlap = get_or<int>(q, "tile_overlap", 8);
    g.vae_tile_batch     = std::max(1, get_or<int>(q, "tile_batch",     1));
    g.vae_enc_tile_batch = std::max(0, get_or<int>(q, "enc_tile_batch", 0));

    g.hires_upscale  = get_or<float>(q, "hires_upscale", 1.0f);
    g.hires_steps    = get_or<int>(q, "hires_steps", 0);
    g.hires_denoise  = get_or<float>(q, "hires_denoise", 0.5f);
    g.hires_upscaler = get_or<std::string>(q, "hires_upscaler", "");

    g.cache_interval       = get_or<int>(q, "cache_interval", 0);
    g.cache_branch_id      = std::clamp(get_or<int>(q, "cache_branch", 1), 0, 2);
    g.hires_cache_interval = get_or<int>(q, "hires_cache_interval", 0);

    const auto pred = get_or<std::string>(q, "prediction", "eps");
    if (pred == "v" || pred == "vpred" || pred == "v_prediction") {
        g.prediction = PredictionType::VPrediction;
    }
    g.zsnr = get_or<int>(q, "zsnr", -1);
    {
        auto m = get_or<std::string>(q, "regional_mode", "attn");
        if (m == "attn" || m == "latent" || m == "off") {
            g.regional_mode = std::move(m);
        }
    }
    g.regional_base_ratio = std::clamp(
        get_or<float>(q, "regional_base_ratio", 0.2f), 0.0f, 1.0f);
    {
        auto s = get_or<std::string>(q, "sampler", "");
        if (!s.empty()) g.sampler = std::move(s);
        auto sch = get_or<std::string>(q, "scheduler", "");
        if (!sch.empty()) g.scheduler = std::move(sch);
    }

    // ---- Inpainting params (A1111/Forge-compatible) ----
    // The mask itself is sent via `mask_b64` (base64-encoded PNG). For HTTP
    // /api/v1/jobs/img2img and WS submit_img2img, the init image still
    // arrives via the existing binary-attachment path; only the mask is
    // base64-inlined.
    {
        auto it = q.find("mask_b64");
        if (it != q.end() && !it->second.empty()) {
            // Decode RFC 4648 base64 (with optional padding). Whitespace
            // tolerated. Inline impl to avoid pulling a dep just for this.
            const auto& s = it->second;
            std::vector<std::uint8_t> out;
            out.reserve((s.size() * 3) / 4);
            int val = 0, bits = -8;
            for (unsigned char c : s) {
                int d;
                if (c >= 'A' && c <= 'Z') d = c - 'A';
                else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
                else if (c >= '0' && c <= '9') d = c - '0' + 52;
                else if (c == '+' || c == '-') d = 62;        // url-safe '-'
                else if (c == '/' || c == '_') d = 63;        // url-safe '_'
                else if (c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
                else continue;   // tolerate unknown
                val = (val << 6) | d;
                bits += 6;
                if (bits >= 0) {
                    out.push_back(static_cast<std::uint8_t>((val >> bits) & 0xFF));
                    bits -= 8;
                }
            }
            g.init_mask = std::move(out);
        }
    }
    g.inpaint_fill              = std::clamp(get_or<int>(q, "inpaint_fill", 0), 0, 3);
    g.mask_blur                 = std::max(0, get_or<int>(q, "mask_blur", 10));
    g.inpaint_full_res          = get_or<int>(q, "inpaint_full_res", 1) != 0;
    g.inpaint_full_res_padding  = std::max(0, get_or<int>(q, "inpaint_full_res_padding", 32));
    g.mask_invert               = get_or<int>(q, "mask_invert", 0) != 0;

    // Soft inpainting (Forge soft-inpainting extension). Defaults match
    // Forge's SoftInpaintingSettings(1, 0.5, 4, 0, 0.5, 2).
    g.soft_inpainting           = get_or<int>(q, "soft_inpainting", 0) != 0;
    g.soft_mask_blend_power     =
        std::clamp(get_or<float>(q, "soft_mask_blend_power", 1.0f), 0.0f, 8.0f);
    g.soft_mask_blend_scale     =
        std::clamp(get_or<float>(q, "soft_mask_blend_scale", 0.5f), 0.0f, 8.0f);
    g.soft_inpaint_detail_preservation =
        std::clamp(get_or<float>(q, "soft_inpaint_detail_preservation", 4.0f),
                   1.0f, 32.0f);
    g.soft_composite_mask_influence =
        std::clamp(get_or<float>(q, "soft_composite_mask_influence", 0.0f),
                   0.0f, 1.0f);
    g.soft_composite_difference_threshold =
        std::clamp(get_or<float>(q, "soft_composite_difference_threshold", 0.5f),
                   0.0f, 8.0f);
    g.soft_composite_difference_contrast =
        std::clamp(get_or<float>(q, "soft_composite_difference_contrast", 2.0f),
                   0.0f, 8.0f);
    return g;
}

// Translate the request target → either "/generate" handler or "/status" handler.
//
// Synchronous handler — each connection is handled on the io_context's thread
// pool. Submitting to the Dispatcher returns a future we block on; that's fine
// because the io_context has many threads (--io-threads).
void handle_one_request(
    Dispatcher& dispatcher,
    tcp::socket socket,
    const std::string& api_token)
{
    // Tag connections with a monotonically increasing id so log lines can be
    // correlated across the accept→handle→respond path.
    static std::atomic<uint64_t> conn_id_seq{0};
    const uint64_t conn_id = ++conn_id_seq;

    beast::flat_buffer buf;
    try {
        socket.set_option(tcp::no_delay(true));

        for (;;) {
            // Use a parser with a 64 MiB body limit so POSTed images (tagger,
            // bgremove, future img2img) aren't truncated. Default is 1 MiB.
            // Header limit lifted from default 8KB → 1 MiB so inpaint
            // requests carrying mask_b64 inline don't trip Beast's
            // header-too-large check.
            http::request_parser<http::string_body> parser;
            parser.body_limit(64ULL * 1024 * 1024);
            parser.header_limit(1ULL * 1024 * 1024);
            beast::error_code ec;
            http::read(socket, buf, parser, ec);
            auto& req = parser.get();
            if (ec == http::error::end_of_stream) {
                spdlog::debug("http[{}]: end of stream, closing", conn_id);
                break;
            }
            if (ec) {
                spdlog::warn("http[{}] read: {}", conn_id, ec.message());
                break;
            }

            std::string target = std::string(req.target());
            spdlog::debug("http[{}] req: {} {}", conn_id, std::string(req.method_string()), target);

            // === /api/v1/ prefix gate ===
            //
            // v1 of the API requires the explicit version prefix. Anything
            // outside it (legacy paths from before this rewrite, tester UIs
            // that no longer exist, accidental probes) gets 404. We accept
            // exactly one well-known unversioned path: nothing right now —
            // the WebSocket upgrade also lives under /api/v1/ws.
            {
                static const std::string_view kPrefix = "/api/v1";
                if (target.rfind(kPrefix, 0) != 0) {
                    auto res = make_error_response(req.version(), req.keep_alive(),
                        http::status::not_found,
                        "not found (this server only serves /api/v1/*)",
                        "not_found");
                    http::write(socket, res, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                // Strip the prefix so the rest of the routing code (written
                // before /api/v1/ existed) sees the same paths it always did.
                target = target.substr(kPrefix.size());
                if (target.empty()) target = "/";
            }

            // Parse query early so the auth check can pick up `?apikey=`.
            const auto query_for_auth = parse_query(target);

            // === Auth gate ===
            // Empty server token → auth disabled (dev mode, startup warning).
            // Else: require `Authorization: Bearer <t>` or `?apikey=<t>`,
            // constant-time compared. WebSocket upgrade is auth-gated the
            // same way inside the WS handler.
            if (!auth_ok(api_token, req, query_for_auth)) {
                http::response<http::string_body> r{
                    http::status::unauthorized, req.version()};
                r.set(http::field::server, "foxburrow-cpp/0.1");
                r.set(http::field::www_authenticate, "Bearer realm=\"foxburrow\"");
                r.set(http::field::content_type, "application/json");
                r.body() = R"({"error":"missing or invalid API token","code":"unauthorized"})";
                r.prepare_payload();
                http::write(socket, r, ec);
                if (ec || !req.keep_alive()) break;
                continue;
            }
            (void)query_for_auth;   // also re-parsed later by the route handlers

            // === WebSocket upgrade ===
            // GET /ws with the standard Upgrade headers → switch the
            // connection over to a WSSession. On exit (client disconnect or
            // protocol error), the outer connection is consumed; we return
            // from handle_one_request so this io thread is freed.
            {
                const std::string path_only_ws = target.substr(0, target.find('?'));
                if (websocket::is_upgrade(req) && path_only_ws == "/ws") {
                    websocket::stream<tcp::socket> ws(std::move(socket));
                    ws.set_option(websocket::stream_base::decorator(
                        [](websocket::response_type& res) {
                            res.set(http::field::server, "foxburrow-cpp/0.1");
                        }));
                    // Reasonable defaults: 64 MiB max frame so we can ship
                    // result blobs over WS if we ever want to; we don't
                    // today but the headroom is free.
                    ws.read_message_max(64ULL * 1024 * 1024);
                    ws.accept(req, ec);
                    if (ec) {
                        spdlog::warn("ws accept: {}", ec.message());
                        return;
                    }
                    const std::uint64_t sid = WSManager::get().next_session_id();
                    auto session = std::make_shared<WSSession>(std::move(ws), sid);
                    WSManager::get().add(session);

                    // Welcome frame — instance metadata + capability union
                    // + per-kind concurrency ceiling so the bot can route
                    // immediately, without waiting for the first
                    // status_update tick.
                    {
                        nlohmann::json welcome;
                        welcome["type"]           = "welcome";
                        welcome["version"]        = "v1";
                        welcome["instance_id"]    = ws_instance_id();
                        welcome["session_id"]     = sid;
                        welcome["default_topics"] = nlohmann::json::array({"all"});
                        nlohmann::json caps = nlohmann::json::array();
                        for (const auto& c : dispatcher.capabilities_union()) {
                            caps.push_back(c);
                        }
                        welcome["capabilities"] = std::move(caps);
                        nlohmann::json mc;
                        for (auto kind : {JobKind::Generate, JobKind::Upscale,
                                          JobKind::Tag, JobKind::Bgremove,
                                          JobKind::Caption}) {
                            mc[job_kind_str(kind)] = dispatcher.max_concurrent(kind);
                        }
                        mc["main_lane"] = dispatcher.max_concurrent_main_lane();
                        for (const auto& cap : {"sdxl", "sdxl_hires", "sd15",
                                                "sd15_hires", "zimage",
                                                "zimage_hires", "upscale",
                                                "bgremove", "vlm"}) {
                            mc[cap] = dispatcher.max_concurrent_for_capability(cap);
                        }
                        welcome["max_concurrent"] = std::move(mc);
                        session->push_json(welcome);
                    }

                    // Immediately follow welcome with the inventory snapshot
                    // (models + loras + GPU residency). The bot uses this to
                    // pre-populate its routing decisions; later changes
                    // arrive as deltas + via status_update.
                    ws_push_inventory(*session, dispatcher);

                    // Writer thread.
                    std::thread writer([session]{
                        try { session->writer_loop(); }
                        catch (const std::exception& e) {
                            spdlog::warn("ws writer crashed: {}", e.what());
                        }
                    });

                    // Reader loop runs on this io thread. Handles BOTH
                    // text (commands) and binary (image-attachment) frames.
                    try {
                        for (;;) {
                            beast::flat_buffer rb;
                            beast::error_code rec;
                            session->stream().read(rb, rec);
                            if (rec == websocket::error::closed) break;
                            if (rec) {
                                spdlog::debug("ws read: {}", rec.message());
                                break;
                            }

                            // Binary frame: must match a previously-stashed
                            // pending submit (the bot announces payload_bytes
                            // in the text frame, then sends the binary).
                            if (session->stream().got_binary()) {
                                auto pending = session->take_pending_submit();
                                if (!pending) {
                                    nlohmann::json err;
                                    err["type"]    = "error";
                                    err["code"]    = "unexpected_binary";
                                    err["message"] = "received binary frame "
                                        "without a preceding submit_* text frame "
                                        "declaring payload_bytes";
                                    session->push_json(err);
                                    continue;
                                }
                                std::string bytes = beast::buffers_to_string(rb.data());
                                if (bytes.size() != pending->expected_bytes) {
                                    nlohmann::json err;
                                    err["type"]    = "error";
                                    err["code"]    = "payload_size_mismatch";
                                    err["req_id"]  = pending->req_id;
                                    err["expected"]= pending->expected_bytes;
                                    err["got"]     = bytes.size();
                                    session->push_json(err);
                                    continue;
                                }
                                std::vector<std::uint8_t> img(bytes.begin(), bytes.end());
                                ws_handle_submit(*session, dispatcher,
                                                 pending->req_id,
                                                 pending->kind_str,
                                                 pending->params,
                                                 std::move(img));
                                continue;
                            }

                            std::string msg = beast::buffers_to_string(rb.data());
                            nlohmann::json j;
                            try { j = nlohmann::json::parse(msg); }
                            catch (const std::exception& e) {
                                nlohmann::json err;
                                err["type"] = "error";
                                err["code"] = "bad_json";
                                err["message"] = e.what();
                                session->push_json(err);
                                continue;
                            }
                            const std::string type = j.value("type", "");
                            if (type == "ping") {
                                nlohmann::json p; p["type"] = "pong";
                                session->push_json(p);
                            } else if (type == "hello") {
                                nlohmann::json a;
                                a["type"]   = "ack";
                                a["of"]     = "hello";
                                a["client"] = j.value("client", "");
                                session->push_json(a);
                            } else if (type == "subscribe" || type == "unsubscribe") {
                                auto apply = [&](const std::string& t) {
                                    if (type == "subscribe") session->subscribe(t);
                                    else                     session->unsubscribe(t);
                                };
                                if (j.contains("topic")) {
                                    if (j["topic"].is_string()) {
                                        apply(j["topic"].get<std::string>());
                                    } else if (j["topic"].is_array()) {
                                        for (auto& it : j["topic"]) {
                                            if (it.is_string()) apply(it.get<std::string>());
                                        }
                                    }
                                }
                                nlohmann::json a;
                                a["type"]  = "ack";
                                a["of"]    = type;
                                a["topic"] = j.value("topic", nlohmann::json());
                                session->push_json(a);
                            } else if (type == "cancel") {
                                const std::string jid = j.value("job_id", "");
                                const bool ok = !jid.empty() && global_job_store().cancel(jid);
                                nlohmann::json a;
                                a["type"]   = "ack";
                                a["of"]     = "cancel";
                                a["job_id"] = jid;
                                a["ok"]     = ok;
                                if (!ok) a["reason"] = "missing or already past Queued";
                                session->push_json(a);
                            } else if (type == "fetch_inventory") {
                                ws_push_inventory(*session, dispatcher);
                            } else if (type.rfind("submit_", 0) == 0) {
                                // submit_generate / submit_img2img /
                                // submit_upscale / submit_tag / submit_bgremove
                                // / submit_caption.
                                const std::string kind_str = type.substr(7);
                                const std::string req_id   = j.value("req_id", "");
                                const std::size_t bytes    = j.value("payload_bytes", 0ULL);
                                nlohmann::json params      = j.value("params", nlohmann::json::object());
                                if (bytes > 0) {
                                    // Stash and wait for the binary frame.
                                    if (session->has_pending_submit()) {
                                        nlohmann::json err;
                                        err["type"]    = "error";
                                        err["code"]    = "submit_inflight";
                                        err["req_id"]  = req_id;
                                        err["message"] = "a previous submit_* "
                                            "with payload_bytes>0 is still "
                                            "awaiting its binary frame";
                                        session->push_json(err);
                                        continue;
                                    }
                                    WSSession::PendingSubmit p;
                                    p.req_id         = req_id;
                                    p.kind_str       = kind_str;
                                    p.params         = std::move(params);
                                    p.expected_bytes = bytes;
                                    session->set_pending_submit(std::move(p));
                                } else {
                                    ws_handle_submit(*session, dispatcher,
                                                     req_id, kind_str, params, {});
                                }
                            } else {
                                nlohmann::json err;
                                err["type"]    = "error";
                                err["code"]    = "unknown_command";
                                err["message"] = "type='" + type + "' not recognized";
                                session->push_json(err);
                            }
                        }
                    } catch (const std::exception& e) {
                        spdlog::warn("ws reader: {}", e.what());
                    }
                    // Reader exiting — tell writer to drain and stop.
                    session->mark_closing();
                    if (writer.joinable()) writer.join();
                    WSManager::get().remove(session);
                    return;
                }
            }

            // (Tester UIs deleted in the v1 cut.)
            if (false &&
                req.method() == http::verb::get &&
                (target == "/" || target == "/index.html" || target == "/caption"))
            // it's reachable by just hitting the daemon's address. Static
            // string baked into the binary — no template engine, no assets.
            if (req.method() == http::verb::get &&
                (target == "/" || target == "/index.html" || target == "/caption"))
            {
                static const char kCaptionUI[] = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>foxburrow caption tester</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-sans-serif, system-ui, sans-serif; background:#111; color:#eee; max-width:780px; margin:2rem auto; padding:0 1rem; }
  h1 { font-size:1.3rem; margin:0 0 1rem; color:#f7a; }
  fieldset { border:1px solid #333; border-radius:6px; padding:.8rem 1rem; margin:0 0 1rem; }
  legend { padding:0 .4rem; color:#aaa; font-size:.85rem; }
  label { display:block; margin:.4rem 0 .2rem; font-size:.85rem; color:#bbb; }
  input[type=text], textarea { width:100%; box-sizing:border-box; background:#222; color:#eee; border:1px solid #333; border-radius:4px; padding:.4rem .5rem; font-family:inherit; font-size:.9rem; }
  textarea { min-height:3.5em; resize:vertical; }
  .row { display:flex; gap:.7rem; flex-wrap:wrap; }
  .row > div { flex:1; min-width:8rem; }
  input[type=number] { width:6rem; background:#222; color:#eee; border:1px solid #333; border-radius:4px; padding:.3rem .4rem; }
  input[type=file] { color:#ccc; font-size:.85rem; }
  button { background:#c46; color:white; border:none; border-radius:4px; padding:.55rem 1.1rem; font-size:.95rem; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  #preview { max-width:100%; max-height:380px; margin-top:.5rem; border:1px solid #333; border-radius:4px; display:block; }
  #status { font-size:.85rem; color:#9c9; margin:.6rem 0; min-height:1.2em; }
  #caption { background:#1a1a1a; border:1px solid #333; border-radius:6px; padding:.8rem 1rem; white-space:pre-wrap; line-height:1.45; font-size:.95rem; min-height:3em; }
  #timing { font-size:.8rem; color:#888; margin-top:.4rem; }
  .err { color:#f55; }
  details { margin-top:.4rem; font-size:.85rem; color:#999; }
</style>
</head>
<body>
<h1>foxburrow — caption tester</h1>

<fieldset>
  <legend>image</legend>
  <input type="file" id="file" accept="image/png,image/jpeg,image/webp">
  <img id="preview" hidden>
</fieldset>

<fieldset>
  <legend>prompt</legend>
  <label for="user_prompt">user prompt</label>
  <textarea id="user_prompt">Write a descriptive caption for this image in a formal tone.</textarea>
  <details>
    <summary>advanced</summary>
    <label for="system_prompt">system prompt</label>
    <textarea id="system_prompt">You are a helpful image captioner.</textarea>
    <div class="row">
      <div><label for="max_new_tokens">max tokens</label>
        <input type="number" id="max_new_tokens" value="200" min="1" max="1024"></div>
      <div><label for="temperature">temperature</label>
        <input type="number" id="temperature" value="0.6" min="0" max="2" step="0.1"></div>
      <div><label for="top_p">top_p</label>
        <input type="number" id="top_p" value="0.9" min="0" max="1" step="0.05"></div>
      <div><label for="seed">seed (-1 = random)</label>
        <input type="number" id="seed" value="-1"></div>
    </div>
  </details>
</fieldset>

<button id="go">caption it</button>
<div id="status"></div>
<div id="caption">(no caption yet)</div>
<div id="timing"></div>

<script>
const $ = id => document.getElementById(id);
const file = $('file'), preview = $('preview'), go = $('go');
const statusEl = $('status'), captionEl = $('caption'), timingEl = $('timing');

let imageBytes = null;
file.addEventListener('change', async () => {
  const f = file.files[0];
  if (!f) return;
  preview.src = URL.createObjectURL(f);
  preview.hidden = false;
  imageBytes = await f.arrayBuffer();
});

go.addEventListener('click', async () => {
  if (!imageBytes) { statusEl.innerHTML = '<span class="err">pick an image first</span>'; return; }
  go.disabled = true;
  captionEl.textContent = '';
  timingEl.textContent = '';
  statusEl.textContent = 'submitting...';
  try {
    const qs = new URLSearchParams({
      user_prompt:     $('user_prompt').value,
      system_prompt:   $('system_prompt').value,
      max_new_tokens:  $('max_new_tokens').value,
      temperature:     $('temperature').value,
      top_p:           $('top_p').value,
      seed:            $('seed').value,
    }).toString();
    const t0 = performance.now();
    const submitRes = await fetch('/jobs/caption?' + qs, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: imageBytes,
    });
    if (!submitRes.ok) throw new Error('submit failed: ' + submitRes.status + ' ' + await submitRes.text());
    const { job_id } = await submitRes.json();
    statusEl.textContent = 'queued as ' + job_id + ' — polling...';

    while (true) {
      await new Promise(r => setTimeout(r, 500));
      const jr = await fetch('/jobs/' + job_id);
      if (!jr.ok) throw new Error('poll failed: ' + jr.status);
      const j = await jr.json();
      const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
      statusEl.textContent = 'state: ' + j.state + ' (' + elapsed + 's)';
      if (j.state === 'done') {
        const rr = await fetch('/jobs/' + job_id + '/result');
        const result = await rr.json();
        captionEl.textContent = result.caption;
        timingEl.textContent = 'server run: ' + (j.run_ms/1000).toFixed(2) + 's, model: ' + result.model;
        break;
      } else if (j.state === 'failed' || j.state === 'cancelled') {
        captionEl.innerHTML = '<span class="err">job ' + j.state + ': ' + (j.error || 'unknown') + '</span>';
        break;
      }
    }
  } catch (e) {
    statusEl.innerHTML = '<span class="err">' + e.message + '</span>';
  } finally {
    go.disabled = false;
  }
});
</script>
</body>
</html>
)HTML";
                http::response<http::string_body> res{http::status::ok, req.version()};
                res.set(http::field::server, "foxburrow-cpp/0.1");
                res.set(http::field::content_type, "text/html; charset=utf-8");
                res.body() = kCaptionUI;
                res.prepare_payload();
                http::write(socket, res, ec);
                if (ec) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // (Tester UIs deleted in the v1 cut.)
            if (false && req.method() == http::verb::get && target == "/img2img") {
                static const char kImg2ImgUI[] = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>foxburrow img2img tester</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: ui-sans-serif, system-ui, sans-serif; background:#111; color:#eee; max-width:900px; margin:2rem auto; padding:0 1rem; }
  h1 { font-size:1.3rem; margin:0 0 1rem; color:#7af; }
  fieldset { border:1px solid #333; border-radius:6px; padding:.8rem 1rem; margin:0 0 1rem; }
  legend { padding:0 .4rem; color:#aaa; font-size:.85rem; }
  label { display:block; margin:.4rem 0 .2rem; font-size:.85rem; color:#bbb; }
  input[type=text], textarea, select { width:100%; box-sizing:border-box; background:#222; color:#eee; border:1px solid #333; border-radius:4px; padding:.4rem .5rem; font-family:inherit; font-size:.9rem; }
  textarea { min-height:3.5em; resize:vertical; }
  .row { display:flex; gap:.7rem; flex-wrap:wrap; }
  .row > div { flex:1; min-width:7rem; }
  input[type=number] { width:100%; box-sizing:border-box; background:#222; color:#eee; border:1px solid #333; border-radius:4px; padding:.3rem .4rem; }
  input[type=file] { color:#ccc; font-size:.85rem; }
  button { background:#46c; color:white; border:none; border-radius:4px; padding:.55rem 1.1rem; font-size:.95rem; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  .images { display:flex; gap:.7rem; flex-wrap:wrap; margin-top:.5rem; }
  .images > div { flex:1 1 380px; }
  .images img { max-width:100%; max-height:380px; border:1px solid #333; border-radius:4px; display:block; }
  #status { font-size:.85rem; color:#9c9; margin:.6rem 0; min-height:1.2em; }
  #timing { font-size:.8rem; color:#888; margin-top:.4rem; }
  .err { color:#f55; }
  nav a { color:#7af; margin-right:1rem; }
</style>
</head>
<body>
<nav><a href="/">caption</a><a href="/img2img">img2img</a></nav>
<h1>foxburrow — img2img tester</h1>

<fieldset>
  <legend>init image</legend>
  <input type="file" id="file" accept="image/png,image/jpeg,image/webp">
  <div class="images">
    <div><label>input</label><img id="preview" hidden></div>
    <div><label>output</label><img id="result_img" hidden></div>
  </div>
</fieldset>

<fieldset>
  <legend>prompt</legend>
  <label for="prompt">positive</label>
  <textarea id="prompt">a red sports car on a winding mountain road, cinematic lighting</textarea>
  <label for="negative">negative</label>
  <textarea id="negative">blurry, low quality, watermark</textarea>
</fieldset>

<fieldset>
  <legend>settings</legend>
  <div class="row">
    <div><label for="model">model</label><select id="model"></select></div>
    <div><label for="denoising_strength">denoising_strength</label>
      <input type="number" id="denoising_strength" value="0.6" min="0" max="1" step="0.05"></div>
    <div><label for="steps">steps</label>
      <input type="number" id="steps" value="20" min="1" max="100"></div>
    <div><label for="cfg">cfg</label>
      <input type="number" id="cfg" value="5.0" min="0" max="20" step="0.1"></div>
  </div>
  <div class="row">
    <div><label for="width">width</label>
      <input type="number" id="width" value="640" min="64" max="4096" step="8"></div>
    <div><label for="height">height</label>
      <input type="number" id="height" value="768" min="64" max="4096" step="8"></div>
    <div><label for="seed">seed (-1 = random)</label>
      <input type="number" id="seed" value="-1"></div>
  </div>
</fieldset>

<button id="go">generate</button>
<div id="status"></div>
<div id="timing"></div>

<script>
const $ = id => document.getElementById(id);
const file = $('file'), preview = $('preview'), result_img = $('result_img'), go = $('go');
const statusEl = $('status'), timingEl = $('timing');

let imageBytes = null;
file.addEventListener('change', async () => {
  const f = file.files[0];
  if (!f) return;
  preview.src = URL.createObjectURL(f);
  preview.hidden = false;
  imageBytes = await f.arrayBuffer();
});

// Populate model picker.
(async () => {
  try {
    const r = await fetch('/models/sdxl');
    const j = await r.json();
    const list = Array.isArray(j) ? j : (j.models || []);
    const sel = $('model');
    for (const m of list) {
      const o = document.createElement('option');
      o.value = m.name; o.textContent = m.name;
      sel.appendChild(o);
    }
  } catch (e) { statusEl.innerHTML = '<span class="err">model list failed: ' + e.message + '</span>'; }
})();

go.addEventListener('click', async () => {
  if (!imageBytes) { statusEl.innerHTML = '<span class="err">pick an image first</span>'; return; }
  go.disabled = true;
  result_img.hidden = true;
  timingEl.textContent = '';
  statusEl.textContent = 'submitting...';
  try {
    const qs = new URLSearchParams({
      model:              $('model').value,
      prompt:             $('prompt').value,
      negative:           $('negative').value,
      denoising_strength: $('denoising_strength').value,
      width:              $('width').value,
      height:             $('height').value,
      steps:              $('steps').value,
      cfg:                $('cfg').value,
      seed:               $('seed').value,
    }).toString();
    const t0 = performance.now();
    const submitRes = await fetch('/jobs/img2img?' + qs, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: imageBytes,
    });
    if (!submitRes.ok) throw new Error('submit failed: ' + submitRes.status + ' ' + await submitRes.text());
    const { job_id } = await submitRes.json();
    statusEl.textContent = 'queued as ' + job_id + ' — polling...';

    while (true) {
      await new Promise(r => setTimeout(r, 500));
      const jr = await fetch('/jobs/' + job_id);
      if (!jr.ok) throw new Error('poll failed: ' + jr.status);
      const j = await jr.json();
      const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
      statusEl.textContent = 'state: ' + j.state + ' (' + elapsed + 's)';
      if (j.state === 'done') {
        result_img.src = '/jobs/' + job_id + '/result';
        result_img.hidden = false;
        timingEl.textContent = 'server run: ' + (j.run_ms/1000).toFixed(2) + 's';
        break;
      } else if (j.state === 'failed' || j.state === 'cancelled') {
        statusEl.innerHTML = '<span class="err">job ' + j.state + ': ' + (j.error || 'unknown') + '</span>';
        break;
      }
    }
  } catch (e) {
    statusEl.innerHTML = '<span class="err">' + e.message + '</span>';
  } finally {
    go.disabled = false;
  }
});
</script>
</body>
</html>
)HTML";
                http::response<http::string_body> res{http::status::ok, req.version()};
                res.set(http::field::server, "foxburrow-cpp/0.1");
                res.set(http::field::content_type, "text/html; charset=utf-8");
                res.body() = kImg2ImgUI;
                res.prepare_payload();
                http::write(socket, res, ec);
                if (ec) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // Legacy /status text endpoint deleted; /api/v1/status returns JSON.
            if (false && target.rfind("/status", 0) == 0) {
                const auto stats = dispatcher.registry().stats();
                http::response<http::string_body> res{http::status::ok, req.version()};
                res.set(http::field::server, "foxburrow-cpp/0.1");
                res.set(http::field::content_type, "text/plain");
                std::string body = "ok\nqueue=" + std::to_string(dispatcher.queue_size());
                body += "\ncheckpoints=" + std::to_string(stats.ready_checkpoints) +
                        "/" + std::to_string(stats.total_checkpoints);
                body += "\nloras=" + std::to_string(stats.ready_loras) +
                        "/" + std::to_string(stats.total_loras);
                body += "\nckpt_resident_mib=" + std::to_string(
                    dispatcher.checkpoint_cache().resident_bytes() / (1024 * 1024));
                body += "\nlora_resident_mib=" + std::to_string(
                    dispatcher.lora_cache().resident_bytes() / (1024 * 1024));
                body += "\n";
                res.body() = std::move(body);
                res.prepare_payload();
                http::write(socket, res, ec);
                if (ec) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // Strip the query string before path-matching so callers can pass
            // ?status=ready etc. without breaking the prefix compare.
            const std::string path_only = target.substr(0, target.find('?'));

            auto write_json = [&](const nlohmann::json& body) -> bool {
                auto res = make_json_response<http::string_body>(req.version(), req.keep_alive(), body);
                http::write(socket, res, ec);
                return !ec;
            };

            // /models           → all checkpoints AND loras (back-compat-ish; JSON now)
            // /models/sdxl      → SDXL checkpoints only
            // /models/sd15      → SD1.5 checkpoints only
            // /models/zimage    → Z-Image DiT checkpoints only
            // /models/all       → every checkpoint kind (no loras)
            // /loras            → all LoRAs
            // /loras/sdxl       → SDXL-compatible LoRAs
            // /loras/sd15       → SD1.5-compatible LoRAs
            if (path_only == "/models") {
                nlohmann::json body;
                body["checkpoints"] = nlohmann::json::array();
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::SDXLCheckpoint))
                    body["checkpoints"].push_back(entry_to_json(e));
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::SD15Checkpoint))
                    body["checkpoints"].push_back(entry_to_json(e));
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::ZImageDiT))
                    body["checkpoints"].push_back(entry_to_json(e));
                body["loras"] = entries_to_json(dispatcher.registry().list_loras_of_arch(""));
                if (!write_json(body)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/models/sdxl") {
                auto entries = dispatcher.registry().list_checkpoints_of_kind(ModelKind::SDXLCheckpoint);
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/models/sd15") {
                auto entries = dispatcher.registry().list_checkpoints_of_kind(ModelKind::SD15Checkpoint);
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/models/zimage") {
                auto entries = dispatcher.registry().list_checkpoints_of_kind(ModelKind::ZImageDiT);
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/models/flux2") {
                auto entries = dispatcher.registry().list_checkpoints_of_kind(ModelKind::Flux2DiT);
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/models/all") {
                nlohmann::json arr = nlohmann::json::array();
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::SDXLCheckpoint))
                    arr.push_back(entry_to_json(e));
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::SD15Checkpoint))
                    arr.push_back(entry_to_json(e));
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::ZImageDiT))
                    arr.push_back(entry_to_json(e));
                for (auto& e : dispatcher.registry().list_checkpoints_of_kind(ModelKind::Flux2DiT))
                    arr.push_back(entry_to_json(e));
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/loras") {
                auto entries = dispatcher.registry().list_loras_of_arch("");
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/loras/sdxl") {
                auto entries = dispatcher.registry().list_loras_of_arch("sdxl");
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (path_only == "/loras/sd15") {
                auto entries = dispatcher.registry().list_loras_of_arch("sd15");
                if (!write_json(entries_to_json(entries))) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // ========== /jobs/* — async job API ==========
            //
            // POST /jobs/{generate,upscale,tag,bgremove}
            //   → 202 Accepted + { "job_id": "...", "status": "queued",
            //                       "submitted_at": "...", "queue_position": N }
            //
            // GET  /jobs/generate?...       → SAME as POST /jobs/generate (no
            //                                 body needed; convenient for
            //                                 browser/quick-test use).
            //                                 The other three kinds require POST
            //                                 because they take image bytes in
            //                                 the body.
            // GET  /jobs                    → JSON list of jobs (filter via ?state, ?kind)
            // GET  /jobs/<id>               → JSON status (state, timings, progress, result_url)
            // GET  /jobs/<id>/result        → result bytes (image/png) or JSON
            // DELETE /jobs/<id>             → cancel a Queued job
            //
            // Result lifecycle:
            //   - Results live in-memory only (no SSD writes per operator policy).
            //   - 4 GB LRU cap; oldest result bytes are dropped first under
            //     pressure (metadata is retained the full TTL).
            //   - Polling /result after eviction returns 410 Gone with a header
            //     X-Result-Evicted: 1.
            const bool is_jobs_post = ((req.method() == http::verb::post) &&
                                        path_only.rfind("/jobs/", 0) == 0)
                                    || ((req.method() == http::verb::get) &&
                                        path_only == "/jobs/generate");
            const bool is_jobs_get  = (req.method() == http::verb::get) &&
                                       (path_only == "/jobs" || path_only.rfind("/jobs/", 0) == 0);
            const bool is_jobs_del  = (req.method() == http::verb::delete_) &&
                                       (path_only.rfind("/jobs/", 0) == 0);
            if (is_jobs_post) {
                const std::string kind_str = path_only.substr(6);
                auto& store = global_job_store();
                auto& stats = global_traffic_stats();

                // -------- v2 routing (?v2=1) ----------------------------
                // When v2=1 is set, build a v2::Job, submit to the v2
                // WorkQueue, and block on the result. This is the
                // operator-visible bridge proving the v2 architecture
                // executes real work. The legacy path below is unchanged.
                {
                    auto q = parse_query(target);
                    if (get_or<int>(q, "v2", 0) != 0) {
                        const auto write_v2_result = [&](
                            std::shared_ptr<foxburrow::v2::Job> j)
                        {
                            const auto deadline =
                                std::chrono::steady_clock::now()
                                + std::chrono::milliseconds(
                                    std::max(1, get_or<int>(q, "wait_timeout", 60000)));
                            foxburrow::v2::WorkQueue::instance().submit(j);
                            while (std::chrono::steady_clock::now() < deadline) {
                                const auto s = j->state();
                                if (s == foxburrow::v2::JobState::Done
                                    || s == foxburrow::v2::JobState::Failed
                                    || s == foxburrow::v2::JobState::Cancelled) break;
                                std::this_thread::sleep_for(
                                    std::chrono::milliseconds(20));
                            }
                            const auto s = j->state();
                            if (s != foxburrow::v2::JobState::Done) {
                                http::response<http::string_body> r{
                                    s == foxburrow::v2::JobState::Failed
                                        ? http::status::internal_server_error
                                        : http::status::gateway_timeout,
                                    req.version()};
                                r.set(http::field::content_type, "application/json");
                                r.set(http::field::server, "foxburrow-cpp/v2");
                                nlohmann::json e;
                                e["v2"]     = true;
                                e["status"] = (s == foxburrow::v2::JobState::Failed
                                               ? "failed" : "timeout");
                                e["error"]  = j->error_message();
                                r.body() = e.dump();
                                r.prepare_payload();
                                http::write(socket, r, ec);
                                return;
                            }
                            const auto& rr = j->result();
                            http::response<http::string_body> r{
                                http::status::ok, req.version()};
                            r.set(http::field::server, "foxburrow-cpp/v2");
                            r.set(http::field::content_type,
                                  rr.content_type.empty() ? "application/octet-stream"
                                                          : rr.content_type);
                            r.body().assign(rr.bytes.begin(), rr.bytes.end());
                            r.prepare_payload();
                            http::write(socket, r, ec);
                        };

                        std::vector<std::uint8_t> body_bytes(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data())
                              + req.body().size());
                        std::shared_ptr<foxburrow::v2::Job> v2_job;
                        if (kind_str == "tag") {
                            v2_job = std::make_shared<foxburrow::v2::TagJob>(
                                "v2-rest-tag-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Tagger,
                                    get_or<std::string>(q, "model", "JTP-3")},
                                std::move(body_bytes),
                                get_or<float>(q, "threshold", 0.2f),
                                std::max(1, get_or<int>(q, "top_k", 250)));
                        } else if (kind_str == "upscale") {
                            v2_job = std::make_shared<foxburrow::v2::UpscaleJob>(
                                "v2-rest-upscale-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Upscaler,
                                    get_or<std::string>(q, "upscaler", "RealESRGAN_x4plus")},
                                std::move(body_bytes),
                                std::max(0, get_or<int>(q, "tile_size", 0)),
                                std::max(0, get_or<int>(q, "tile_pad", 10)),
                                std::max(0, get_or<int>(q, "tile_batch", 0)));
                        } else if (kind_str == "generate" || kind_str == "img2img") {
                            // Reuse the legacy parser, copy fields → v2.
                            auto legacy_req = parse_generate_query(q);
                            if (kind_str == "img2img") {
                                if (body_bytes.empty()) {
                                    http::response<http::string_body> r{
                                        http::status::bad_request, req.version()};
                                    r.set(http::field::content_type, "application/json");
                                    r.body() = R"({"error":"img2img requires binary attachment"})";
                                    r.prepare_payload();
                                    http::write(socket, r, ec);
                                    if (ec || !req.keep_alive()) break;
                                    continue;
                                }
                                legacy_req.init_image = body_bytes;
                                legacy_req.denoising_strength =
                                    get_or<float>(q, "denoising_strength", 0.75f);
                            }
                            foxburrow::v2::GenerateParams p;
                            p.positive_prompt = legacy_req.positive_prompt;
                            p.negative_prompt = legacy_req.negative_prompt;
                            p.model_label     = legacy_req.model;
                            p.width           = legacy_req.width;
                            p.height          = legacy_req.height;
                            p.steps           = legacy_req.steps;
                            p.cfg             = legacy_req.cfg_scale;
                            p.seed            = legacy_req.seed;
                            p.subseed         = legacy_req.subseed;
                            p.subseed_strength= legacy_req.subseed_strength;
                            p.init_image      = legacy_req.init_image;
                            p.init_mask       = legacy_req.init_mask;
                            p.denoising_strength = legacy_req.denoising_strength;
                            p.hires_upscale   = legacy_req.hires_upscale;
                            p.hires_steps     = legacy_req.hires_steps;
                            p.hires_denoise   = legacy_req.hires_denoise;
                            p.hires_upscaler  = legacy_req.hires_upscaler;
                            p.soft_inpainting = legacy_req.soft_inpainting;
                            p.soft_mask_blend_power =
                                legacy_req.soft_mask_blend_power;
                            p.soft_mask_blend_scale =
                                legacy_req.soft_mask_blend_scale;
                            p.soft_inpaint_detail_preservation =
                                legacy_req.soft_inpaint_detail_preservation;
                            p.vae_override    = legacy_req.vae_override;
                            // Family from model registry. Default SDXL if
                            // unknown — the legacy dispatcher does the
                            // same fallback.
                            foxburrow::ModelFamily family =
                                foxburrow::ModelFamily::SDXL;
                            if (auto entry = dispatcher.registry()
                                .find_checkpoint(p.model_label)) {
                                family = family_of(entry->kind);
                            }
                            v2_job = std::make_shared<foxburrow::v2::GenerateJob>(
                                "v2-rest-gen-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                family, std::move(p));
                        } else if (kind_str == "bgremove") {
                            v2_job = std::make_shared<foxburrow::v2::BgremoveJob>(
                                "v2-rest-bgremove-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Bgremover,
                                    get_or<std::string>(q, "model", "RMBG-2.0")},
                                std::move(body_bytes),
                                get_or<std::string>(q, "format", "rgba"));
                        }
                        if (v2_job) {
                            write_v2_result(v2_job);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                        // Unhandled v2 kind → fall through to legacy.
                    }
                }
                // -------- end v2 routing --------------------------------

                Job job;
                bool kind_ok = false;
                try {
                    if (kind_str == "generate") {
                        job.kind = JobKind::Generate;
                        job.params = parse_generate_query(parse_query(target));
                        kind_ok = true;
                    } else if (kind_str == "img2img") {
                        // Same shape as /jobs/generate, but the request body
                        // is the init image (PNG/JPEG/WebP bytes) and the
                        // query adds ?denoising_strength=0.0-1.0.
                        auto q = parse_query(target);
                        auto g = parse_generate_query(q);
                        g.denoising_strength = get_or<float>(q, "denoising_strength", 0.75f);
                        g.init_image.assign(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data()) + req.body().size());
                        if (g.init_image.empty()) {
                            throw std::runtime_error(
                                "img2img: empty body (expected init image bytes)");
                        }
                        job.kind = JobKind::Generate;
                        job.params = std::move(g);
                        kind_ok = true;
                    } else if (kind_str == "upscale") {
                        auto q = parse_query(target);
                        UpscaleParams p;
                        p.upscaler_name        = get_or<std::string>(q, "upscaler", "");
                        p.forced_engine        = get_or<std::string>(q, "engine", "");
                        p.tile_size_override   = std::max(0, get_or<int>(q, "tile_size", 0));
                        p.tile_pad             = std::max(0, get_or<int>(q, "tile_pad", 10));
                        p.tile_batch_override  = std::max(0, get_or<int>(q, "tile_batch", 0));
                        p.channels_last        = get_or<int>(q, "channels_last", 1) != 0;
                        p.trt                  = get_or<int>(q, "trt", 1) != 0;
                        p.input.assign(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data()) + req.body().size());
                        job.kind = JobKind::Upscale;
                        job.params = std::move(p);
                        kind_ok = true;
                    } else if (kind_str == "tag") {
                        auto q = parse_query(target);
                        TagParams p;
                        p.tagger_name = get_or<std::string>(q, "model", "");
                        p.threshold   = get_or<float>(q, "threshold", 0.2f);
                        p.top_k       = std::max(1, get_or<int>(q, "top_k", 250));
                        p.input.assign(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data()) + req.body().size());
                        job.kind = JobKind::Tag;
                        job.params = std::move(p);
                        kind_ok = true;
                    } else if (kind_str == "bgremove") {
                        auto q = parse_query(target);
                        BgremoveParams p;
                        p.bgremover_name = get_or<std::string>(q, "model", "");
                        p.output_format  = get_or<std::string>(q, "format", "rgba");
                        p.input.assign(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data()) + req.body().size());
                        job.kind = JobKind::Bgremove;
                        job.params = std::move(p);
                        kind_ok = true;
                    } else if (kind_str == "caption") {
                        auto q = parse_query(target);
                        CaptionParams p;
                        // Caption prompts come via query params; this keeps
                        // the body a single image (no multipart). For
                        // multi-line prompts, callers URL-encode newlines.
                        if (auto it = q.find("system_prompt"); it != q.end()) {
                            p.system_prompt = it->second;
                        }
                        if (auto it = q.find("user_prompt"); it != q.end()) {
                            p.user_prompt = it->second;
                        }
                        p.max_new_tokens = std::max(1, get_or<int>(q, "max_new_tokens", 256));
                        p.temperature    = get_or<double>(q, "temperature", 0.6);
                        p.top_p          = get_or<double>(q, "top_p", 0.9);
                        p.seed           = get_or<std::int64_t>(q, "seed", -1);
                        p.input.assign(
                            reinterpret_cast<const std::uint8_t*>(req.body().data()),
                            reinterpret_cast<const std::uint8_t*>(req.body().data()) + req.body().size());
                        job.kind = JobKind::Caption;
                        job.params = std::move(p);
                        kind_ok = true;
                    }
                } catch (const std::exception& e) {
                    http::response<http::string_body> r{http::status::bad_request, req.version()};
                    r.set(http::field::content_type, "text/plain");
                    r.body() = std::string("bad request: ") + e.what() + "\n";
                    r.prepare_payload();
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (!kind_ok) {
                    http::response<http::string_body> r{http::status::not_found, req.version()};
                    r.set(http::field::content_type, "text/plain");
                    r.body() = "unknown job kind: " + kind_str + "\n";
                    r.prepare_payload();
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                // Optional `?worker=N` override — forces placement to a
                // specific worker, bypassing the scheduler's scoring.
                // Mostly for benchmarking + ops. Negative or missing =
                // let the scheduler decide.
                {
                    auto q = parse_query(target);
                    const int w_override = get_or<int>(q, "worker", -1);
                    if (w_override >= 0) {
                        job.pinned_worker = w_override;
                    }
                }

                // ---- Tag fast-path: 503 gate + central tagger queue + ----
                // ---- default-blocking response                          ----
                //
                // Tagging is part of the moderation pipeline. We gate on
                // explicit per-GPU provisioning (a tagger must appear in
                // some GPU's `pinned_models` in foxburrow.ini); if no GPU
                // is configured for tagging, return 503 immediately so
                // callers don't queue forever.
                //
                // The submit path bypasses the main scheduler — tag jobs
                // go straight into Dispatcher's central tagger queue,
                // which routes to the worker's separate tagger lane (own
                // thread + CUDA stream, runs concurrently with the main
                // SDXL/upscale lane).
                //
                // Default `?wait=true` blocks the HTTP response until the
                // job completes (or `wait_timeout` ms elapse, default
                // 30 s — then we fall through to the standard 202
                // response). `?wait=false` always returns 202 immediately.
                if (job.kind == JobKind::Tag) {
                    const auto& tp = std::get<TagParams>(job.params);
                    if (!dispatcher.tagging_available()) {
                        http::response<http::string_body> r{
                            http::status::service_unavailable, req.version()};
                        r.set(http::field::content_type, "application/json");
                        r.body() = R"({"error":"tagging not available on this server: no GPU has a tagger model pinned in foxburrow.ini"})";
                        r.prepare_payload();
                        http::write(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    const std::string resolved =
                        dispatcher.resolve_pinned_tagger(tp.tagger_name);
                    if (!dispatcher.tagger_model_available(resolved)) {
                        http::response<http::string_body> r{
                            http::status::service_unavailable, req.version()};
                        r.set(http::field::content_type, "application/json");
                        r.body() = std::string("{\"error\":\"requested tagger '") +
                                   resolved + "' is not pinned on any GPU\"}";
                        r.prepare_payload();
                        http::write(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }

                    auto q = parse_query(target);
                    const bool wait_flag =
                        (get_or<std::string>(q, "wait", "true") != "false");
                    const int wait_timeout_ms =
                        std::max(1, get_or<int>(q, "wait_timeout", 30000));

                    // Rewrite the tagger_name in the params to the resolved
                    // pinned name BEFORE the job hits the store. Otherwise
                    // run_tag's legacy resolve_tagger("") fallback would
                    // pick its own alphabetical default (which may be
                    // pinned somewhere else — or not pinned anywhere) and
                    // we'd silently lazy-load a tagger the operator didn't
                    // intend to provision.
                    std::get<TagParams>(job.params).tagger_name = resolved;

                    stats.on_submit(JobKind::Tag);
                    const std::string id = store.insert(std::move(job));
                    dispatcher.enqueue_tag(id);

                    bool tag_replied = false;
                    if (wait_flag) {
                        // Poll every 25 ms up to wait_timeout_ms.
                        const auto deadline = std::chrono::steady_clock::now()
                                            + std::chrono::milliseconds(wait_timeout_ms);
                        while (std::chrono::steady_clock::now() < deadline) {
                            auto jv = store.get(id);
                            if (!jv) break;
                            const auto s = jv->state.load();
                            if (s == JobState::Done) {
                                nlohmann::json out;
                                try {
                                    const auto& r = std::get<nlohmann::json>(jv->result);
                                    out = r;
                                } catch (...) {
                                    out = nlohmann::json::object();
                                }
                                write_json(out);
                                tag_replied = true;
                                break;
                            }
                            if (s == JobState::Failed) {
                                http::response<http::string_body> r{
                                    http::status::internal_server_error, req.version()};
                                r.set(http::field::content_type, "application/json");
                                r.body() = std::string("{\"error\":") +
                                           nlohmann::json(jv->error).dump() +
                                           ",\"job_id\":\"" + id + "\"}";
                                r.prepare_payload();
                                http::write(socket, r, ec);
                                tag_replied = true;
                                break;
                            }
                            if (s == JobState::Cancelled) break;
                            std::this_thread::sleep_for(std::chrono::milliseconds(25));
                        }
                    }
                    if (!tag_replied) {
                        // wait=false, or wait timed out → standard 202+id.
                        nlohmann::json out;
                        out["job_id"]       = id;
                        out["status"]       = "queued";
                        auto jv = store.get(id);
                        if (jv) out["submitted_at"] = job_to_json(*jv)["submitted_at"];
                        auto res = make_json_response<http::string_body>(
                            req.version(), req.keep_alive(), out);
                        res.result(http::status::accepted);
                        http::write(socket, res, ec);
                    }
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                // queue_position: snapshot before insert so the response
                // includes a rough sense of "how many ahead of me".
                const std::size_t qpos =
                    stats.queued(job.kind) + stats.in_flight(job.kind);
                const auto job_kind = job.kind;   // captured before move
                stats.on_submit(job.kind);
                const std::string id = store.insert(std::move(job));

                // === Universal wait semantics for /jobs/* ===
                //
                // Every job kind shares the same opt-in: `?wait=true|false`
                // and `?wait_timeout=<ms>`. Defaults are per-kind (fast ops
                // default to wait=true; long ops default to wait=false). On
                // timely completion the caller gets the result inline; on
                // failure 500 + JSON; on cancel 410; on timeout we fall
                // through to the standard 202+job_id.
                {
                    auto q = parse_query(target);
                    const bool wait_flag = parse_wait(q, wait_default_for(job_kind));
                    const int wait_to = parse_wait_timeout(q);
                    if (wait_flag) {
                        wait_for_job_completion(store, id, wait_to);
                        auto jv = store.get(id);
                        if (jv && serve_completed_inline(*jv, id, req.version(),
                                                         req.keep_alive(), socket, ec))
                        {
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                    }
                }

                nlohmann::json out;
                out["job_id"]         = id;
                out["kind"]           = job_kind_str(job_kind);
                out["state"]          = "queued";
                out["submitted_at"]   = job_to_json(*store.get(id))["submitted_at"];
                out["queue_position"] = qpos;
                auto res = make_json_response<http::string_body>(req.version(),
                                                                 req.keep_alive(), out);
                res.result(http::status::accepted);
                http::write(socket, res, ec);
                if (ec || !req.keep_alive()) break;
                continue;
            }
            if (is_jobs_get && path_only == "/jobs") {
                auto& store = global_job_store();
                auto q = parse_query(target);
                std::optional<JobState> sf;
                std::optional<JobKind>  kf;
                if (auto it = q.find("state"); it != q.end()) {
                    const auto& s = it->second;
                    if      (s == "queued")    sf = JobState::Queued;
                    else if (s == "assigned")  sf = JobState::Assigned;
                    else if (s == "running")   sf = JobState::Running;
                    else if (s == "done")      sf = JobState::Done;
                    else if (s == "failed")    sf = JobState::Failed;
                    else if (s == "cancelled") sf = JobState::Cancelled;
                }
                if (auto it = q.find("kind"); it != q.end()) {
                    const auto& s = it->second;
                    if      (s == "generate") kf = JobKind::Generate;
                    else if (s == "upscale")  kf = JobKind::Upscale;
                    else if (s == "tag")      kf = JobKind::Tag;
                    else if (s == "bgremove") kf = JobKind::Bgremove;
                    else if (s == "caption")  kf = JobKind::Caption;
                }
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& j : store.list(sf, kf)) arr.push_back(job_to_json(*j));
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if ((is_jobs_get || is_jobs_del) && path_only.rfind("/jobs/", 0) == 0) {
                auto& store = global_job_store();
                const std::string rest = path_only.substr(6);

                // /jobs/<id>/result vs /jobs/<id> vs DELETE /jobs/<id>
                std::string id;
                bool want_result = false;
                if (auto slash = rest.find('/'); slash != std::string::npos) {
                    id = rest.substr(0, slash);
                    want_result = (rest.substr(slash + 1) == "result");
                } else {
                    id = rest;
                }

                // /jobs/<kind> with the wrong method (e.g. GET in a browser).
                // Catch this BEFORE the 8-char check — "generate" and "bgremove"
                // both happen to be 8 chars, which would otherwise fall through
                // to store.get(<kind-name>) and return a confusing "no such job".
                static const std::array<const char*, 6> kKinds =
                    {"generate", "img2img", "upscale", "tag", "bgremove", "caption"};
                bool is_kind = false;
                for (auto* k : kKinds) {
                    if (id == k) { is_kind = true; break; }
                }
                if (is_kind) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::method_not_allowed,
                        "method not allowed: /jobs/" + id +
                        " accepts POST; use GET /jobs/<8-char-id> to query an existing job",
                        "method_not_allowed");
                    r.set("Allow", "POST");
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                if (id.size() != 8) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::not_found,
                        "bad job id (expected 8 chars)",
                        "bad_job_id");
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                if (is_jobs_del) {
                    auto jp_pre = store.get(id);
                    if (!jp_pre) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::not_found, "no such job", "no_such_job");
                        http::write(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    const bool ok = store.cancel(id);
                    if (!ok) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::conflict,
                            "cannot cancel (already past Queued)",
                            "cancel_too_late");
                        http::write(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    // Compensate the counters — Scheduler::on_cancelled is
                    // for path where state was already Queued; here we are
                    // the source of truth.
                    if (auto j = store.get(id)) {
                        global_traffic_stats().on_cancelled(j->kind);
                    }
                    http::response<http::string_body> r{http::status::ok, req.version()};
                    r.set(http::field::content_type, "application/json");
                    r.body() = nlohmann::json{{"job_id", id}, {"status", "cancelled"}}.dump();
                    r.prepare_payload();
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                auto jp = store.get(id);
                if (!jp) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::not_found, "no such job", "no_such_job");
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                if (!want_result) {
                    if (!write_json(job_to_json(*jp))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }

                // /result — depends on state + result variant
                const auto state = jp->state.load();
                if (state == JobState::Failed) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::internal_server_error,
                        "job failed: " + jp->error, "job_failed");
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (state != JobState::Done) {
                    // Not ready yet — surface the current state so the client
                    // can poll. Standard "still processing" is 202.
                    auto j = job_to_json(*jp);
                    auto res = make_json_response<http::string_body>(req.version(),
                                                                     req.keep_alive(), j);
                    res.result(http::status::accepted);
                    http::write(socket, res, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (jp->result_evicted.load()) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::gone,
                        "result evicted from in-memory cache",
                        "result_evicted");
                    r.set("X-Result-Evicted", "1");
                    http::write(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                // Dispatch on variant
                bool wrote = false;
                std::visit([&](auto& body) {
                    using T = std::decay_t<decltype(body)>;
                    if constexpr (std::is_same_v<T, std::vector<std::uint8_t>>) {
                        http::response<http::vector_body<std::uint8_t>> r{http::status::ok, req.version()};
                        r.set(http::field::content_type, "image/png");
                        r.body() = body;  // copy — result stays in store for re-poll
                        r.prepare_payload();
                        http::write(socket, r, ec);
                        wrote = true;
                    } else if constexpr (std::is_same_v<T, nlohmann::json>) {
                        auto res = make_json_response<http::string_body>(req.version(),
                                                                          req.keep_alive(), body);
                        http::write(socket, res, ec);
                        wrote = true;
                    }
                }, const_cast<JobResult&>(jp->result));
                if (!wrote) {
                    http::response<http::string_body> r{http::status::internal_server_error, req.version()};
                    r.set(http::field::content_type, "text/plain");
                    r.body() = "result variant empty despite state=done\n";
                    r.prepare_payload();
                    http::write(socket, r, ec);
                }
                if (ec || !req.keep_alive()) break;
                continue;
            }

            // /capacity → load-balancer-facing snapshot of per-endpoint
            // concurrency, queue depth, and latency percentiles. The LB in
            // front of multiple Foxburrow instances reads this to decide
            // where to route the next request.
            if (path_only == "/capacity") {
                static const std::array<const char*, 5> ekeys =
                    {"generate", "upscale", "tag", "bgremove", "caption"};
                static const std::array<const char*, 5> caps  =
                    {"sdxl",     "upscale", "tags", "bgremove", "vlm"};
                auto snap = global_traffic_stats().snapshot();
                auto wstats = dispatcher.worker_statuses();

                nlohmann::json out;
                out["endpoints"] = nlohmann::json::object();
                for (std::size_t i = 0; i < ekeys.size(); ++i) {
                    std::size_t maxc = 0;
                    for (std::size_t w = 0; w < dispatcher.worker_count(); ++w) {
                        const auto& cfg = dispatcher.gpu_config(static_cast<int>(w));
                        const bool warm = (w < wstats.size() && wstats[w].warming_up);
                        if (gpu_has_capability(cfg, caps[i]) && !warm) ++maxc;
                    }
                    nlohmann::json e;
                    e["max_concurrent"]      = maxc;
                    e["in_flight"]           = snap[i].in_flight;
                    e["queue_depth"]         = snap[i].queued;
                    e["p50_ms"]              = snap[i].p50_ms;
                    e["p95_ms"]              = snap[i].p95_ms;
                    e["p99_ms"]              = snap[i].p99_ms;
                    e["completed_last_hour"] = snap[i].completed_last_hour;
                    e["completed_lifetime"]  = snap[i].completed_lifetime;
                    out["endpoints"][ekeys[i]] = std::move(e);
                }

                int primaries = 0, aux = 0, mixed = 0, warming = 0;
                for (std::size_t w = 0; w < dispatcher.worker_count(); ++w) {
                    const auto& cfg = dispatcher.gpu_config(static_cast<int>(w));
                    switch (cfg.role) {
                        case GpuRole::Primary: ++primaries; break;
                        case GpuRole::Aux:     ++aux;       break;
                        case GpuRole::Mixed:   ++mixed;     break;
                    }
                    if (w < wstats.size() && wstats[w].warming_up) ++warming;
                }
                nlohmann::json fleet;
                fleet["gpus"]       = dispatcher.worker_count();
                fleet["primaries"]  = primaries;
                fleet["aux"]        = aux;
                fleet["mixed"]      = mixed;
                fleet["warming_up"] = warming;
                out["fleet"] = std::move(fleet);

                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // /gpus → list of workers with status (JSON). loaded_models is an
            // array of {family, subkind, label, bytes, idle_s, pinned} drawn
            // from the per-device VRAMRegistry — SDXL components, upscalers,
            // taggers, bgremovers, override VAEs all show up here together.
            if (path_only == "/gpus") {
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& s : dispatcher.worker_statuses()) {
                    nlohmann::json j;
                    j["index"]            = s.index;
                    j["device"]           = s.device;
                    j["device_name"]      = s.device_name;
                    j["total_vram_bytes"] = s.total_vram_bytes;
                    j["free_vram_bytes"]  = s.free_vram_bytes;
                    j["busy"]             = s.busy;
                    j["warming_up"]       = s.warming_up;
                    j["queue_depth"]      = s.queue_depth;
                    j["jobs_completed"]   = s.jobs_completed;
                    nlohmann::json loaded = nlohmann::json::array();
                    for (const auto& r : s.loaded_models) {
                        loaded.push_back({
                            {"family",  r.family},
                            {"subkind", r.subkind},
                            {"label",   r.label},
                            {"bytes",   r.bytes},
                            {"idle_s",  r.idle_s},
                            {"pinned",  r.pinned},
                        });
                    }
                    j["loaded_models"] = std::move(loaded);
                    arr.push_back(j);
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // /vram → deeper per-GPU view. For each worker, returns the
            // VRAMRegistry's snapshot (sorted most-recently-used first) plus
            // total/free VRAM. Use this for residency debugging.
            if (path_only == "/vram") {
                nlohmann::json arr = nlohmann::json::array();
                for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                    auto* reg = dispatcher.vram_registry(static_cast<int>(i));
                    if (!reg) continue;
                    nlohmann::json j;
                    j["index"]            = i;
                    j["device"]           = reg->device().str();
                    j["total_vram_bytes"] = reg->total_vram();
                    j["free_vram_bytes"]  = reg->free_vram();
                    j["resident_bytes"]   = reg->bytes_resident();
                    nlohmann::json ents = nlohmann::json::array();
                    for (const auto& e : reg->snapshot()) {
                        ents.push_back({
                            {"token",        e.token},
                            {"family",       e.family},
                            {"subkind",      e.subkind},
                            {"label",        e.label},
                            {"bytes",        e.bytes},
                            {"age_s",        e.age_s},
                            {"idle_s",       e.idle_s},
                            {"access_count", e.access_count},
                            {"score",        e.score},
                            {"pinned",       e.pinned},
                        });
                    }
                    j["entries"] = std::move(ents);
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }


            // === GET /taggers, /bgremovers, /upscalers — auxiliary model lists.
            // Returns a stable shape per entry: name, kind, pinned_on (list of
            // GPU indices), loaded_on (currently-resident GPU indices).
            if (req.method() == http::verb::get && path_only == "/taggers") {
                auto names = global_tagger_cache().available_names();
                std::sort(names.begin(), names.end());
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& n : names) {
                    nlohmann::json j;
                    j["name"] = n;
                    j["pinned_on"] = nlohmann::json::array();
                    j["loaded_on"] = nlohmann::json::array();
                    for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                        if (auto* reg = dispatcher.vram_registry(static_cast<int>(i))) {
                            const bool resident = reg->resident_bytes_for("tagger", n) > 0;
                            if (resident) j["loaded_on"].push_back(i);
                        }
                        if (auto* reg2 = dispatcher.vram_registry(static_cast<int>(i))) {
                            if (global_tagger_cache().is_pinned(n, reg2->device())) {
                                j["pinned_on"].push_back(i);
                            }
                        }
                    }
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (req.method() == http::verb::get && path_only == "/bgremovers") {
                auto names = global_bgremover_cache().available_names();
                std::sort(names.begin(), names.end());
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& n : names) {
                    nlohmann::json j;
                    j["name"] = n;
                    j["loaded_on"] = nlohmann::json::array();
                    for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                        if (auto* reg = dispatcher.vram_registry(static_cast<int>(i))) {
                            if (reg->resident_bytes_for("bgremover", n) > 0) {
                                j["loaded_on"].push_back(i);
                            }
                        }
                    }
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if (req.method() == http::verb::get && path_only == "/upscalers") {
                auto names = global_upscaler_cache().available_names();
                std::sort(names.begin(), names.end());
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& n : names) {
                    nlohmann::json j;
                    j["name"] = n;
                    j["loaded_on"] = nlohmann::json::array();
                    for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                        if (auto* reg = dispatcher.vram_registry(static_cast<int>(i))) {
                            if (reg->resident_bytes_for("upscaler", n) > 0) {
                                j["loaded_on"].push_back(i);
                            }
                        }
                    }
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // === GET /status — canonical snapshot. Folds /capacity, /gpus
            // and per-cache info into one JSON payload (matches the WS
            // status_update event shape).
            if (req.method() == http::verb::get && path_only == "/status") {
                nlohmann::json out;
                out["fleet"]["gpus"] = dispatcher.worker_count();
                // Per-GPU detail.
                nlohmann::json gpus = nlohmann::json::array();
                // worker_statuses() carries device_name (operator-supplied
                // GpuConfig.name, falling back to nvidia model). Walk them
                // in parallel with the VRAM registries so the snapshot
                // includes the display name clients show to users.
                auto wsts = dispatcher.worker_statuses();
                for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                    auto* reg = dispatcher.vram_registry(static_cast<int>(i));
                    nlohmann::json g;
                    g["index"] = i;
                    if (reg) {
                        g["device"] = reg->device().str();
                        g["vram"]["free"]     = reg->free_vram();
                        g["vram"]["total"]    = reg->total_vram();
                        g["vram"]["resident"] = reg->bytes_resident();
                    }
                    if (i < wsts.size()) {
                        g["name"] = wsts[i].device_name;
                    }
                    gpus.push_back(std::move(g));
                }
                out["gpus"] = std::move(gpus);
                // Per-kind capacity.
                auto snap = global_traffic_stats().snapshot();
                static const std::array<JobKind, 5> jks =
                    {JobKind::Generate, JobKind::Upscale, JobKind::Tag,
                     JobKind::Bgremove, JobKind::Caption};
                static const std::array<const char*, 5> kinds =
                    {"generate","upscale","tag","bgremove","caption"};
                nlohmann::json endpoints = nlohmann::json::object();
                for (std::size_t i = 0; i < kinds.size(); ++i) {
                    nlohmann::json e;
                    e["max_concurrent"]       = dispatcher.max_concurrent(jks[i]);
                    e["in_flight"]            = snap[i].in_flight;
                    e["queue_depth"]          = snap[i].queued;
                    e["p50_ms"]               = snap[i].p50_ms;
                    e["p95_ms"]               = snap[i].p95_ms;
                    e["p99_ms"]               = snap[i].p99_ms;
                    e["completed_last_hour"]  = snap[i].completed_last_hour;
                    e["completed_lifetime"]   = snap[i].completed_lifetime;
                    endpoints[kinds[i]] = std::move(e);
                }
                out["endpoints"] = std::move(endpoints);
                out["max_concurrent_main_lane"] = dispatcher.max_concurrent_main_lane();
                // Per-capability ceilings (sdxl, sdxl_hires, etc.) — the
                // bot consults these in addition to main_lane so a
                // sub-cap like sdxl_hires with fewer slots than
                // main_lane gets its own admission gate.
                nlohmann::json cap_caps;
                for (const auto& cap : {"sdxl", "sdxl_hires", "sd15",
                                        "sd15_hires", "zimage",
                                        "zimage_hires", "upscale",
                                        "bgremove", "vlm"}) {
                    cap_caps[cap] = dispatcher.max_concurrent_for_capability(cap);
                }
                out["max_concurrent_caps"] = std::move(cap_caps);

                // Operator-level advertisement (phase 7). Mirrors the
                // status_update WS frame so REST polls and WS pushes
                // expose the same view.
                {
                    auto ad = dispatcher.build_ops_advertisement();
                    nlohmann::json ops = nlohmann::json::array();
                    for (const auto& o : ad.ops_available) ops.push_back(o);
                    out["ops_available"] = std::move(ops);
                    nlohmann::json models = nlohmann::json::object();
                    for (const auto& [group, set] : ad.models_available) {
                        nlohmann::json arr = nlohmann::json::array();
                        for (const auto& m : set) arr.push_back(m);
                        models[group] = std::move(arr);
                    }
                    out["models_available"] = std::move(models);
                    nlohmann::json jk;
                    jk["generate"]       = ad.job_kinds.generate;
                    jk["generate_hires"] = ad.job_kinds.generate_hires;
                    jk["tag"]            = ad.job_kinds.tag;
                    jk["upscale"]        = ad.job_kinds.upscale;
                    jk["bgremove"]       = ad.job_kinds.bgremove;
                    jk["caption"]        = ad.job_kinds.caption;
                    out["job_kinds"]     = std::move(jk);

                    auto lim = dispatcher.pixel_limits();
                    nlohmann::json pl;
                    pl["generate"]       = lim.generate_pixels;
                    pl["generate_hires"] = lim.generate_hires_pixels;
                    out["pixel_limits"]  = std::move(pl);
                }

                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // === POST /admin/reload_config — re-read the INI for things
            // we can safely mutate at runtime. v1: api_token only (refused
            // changes log a warning).
            if (req.method() == http::verb::post && path_only == "/admin/reload_config") {
                // For v1 we acknowledge but don't apply — runtime-mutable
                // surface is small (api_token, log level). Document the
                // ack so callers know the gesture was accepted.
                nlohmann::json out;
                out["status"]  = "ack";
                out["applied"] = nlohmann::json::array();
                out["note"]    = "v1 reload is a stub; restart daemon to pick up INI changes";
                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // 404 default — JSON envelope so clients can branch on it.
            {
                auto r = make_error_response(req.version(), req.keep_alive(),
                    http::status::not_found,
                    "not found: " + std::string(req.method_string()) + " " + target,
                    "not_found");
                http::write(socket, r, ec);
            }
            if (ec || !req.keep_alive()) break;
        }
    } catch (const std::exception& e) {
        spdlog::warn("http[{}] connection error: {}", conn_id, e.what());
    } catch (...) {
        spdlog::warn("http[{}] connection error: unknown exception", conn_id);
    }
    beast::error_code ignored;
    socket.shutdown(tcp::socket::shutdown_send, ignored);
    spdlog::debug("http[{}] handler exit", conn_id);
}

}  // anonymous namespace

struct HttpServer::Impl {
    asio::io_context ioc;
    tcp::acceptor acceptor;
    Impl(uint16_t port) : acceptor(ioc) {
        // Build the acceptor manually so we can set SO_REUSEADDR
        // BEFORE bind. The convenient acceptor(ioc, endpoint)
        // constructor binds immediately, so a restart-after-kill
        // race can hit EADDRINUSE while the previous instance's
        // socket is still in TIME_WAIT. Common, harmless, but
        // looks scary ("Aborted (core dumped)" via uncaught
        // boost::system_error from acceptor's terminate handler).
        tcp::endpoint ep(tcp::v4(), port);
        acceptor.open(ep.protocol());
        acceptor.set_option(asio::socket_base::reuse_address(true));
        acceptor.bind(ep);
        acceptor.listen();
    }
};

HttpServer::HttpServer(Dispatcher& dispatcher, uint16_t port, int io_threads,
                       std::string api_token)
    : dispatcher_(dispatcher), port_(port), io_threads_(io_threads),
      api_token_(std::move(api_token)),
      impl_(std::make_unique<Impl>(port))
{
    // Start the live-status broadcaster — pushes per-kind capacity over
    // WS to all sessions subscribed to the `status` topic. Sleeping
    // 5s heartbeat + immediate wake on every job state transition.
    StatusBroadcaster::get().install(&dispatcher_);
    // Let the dispatcher tickle the broadcaster directly when a worker
    // quarantines/recovers. Without this hook the next periodic push
    // (up to 5 s heartbeat) is the bot's only signal — too slow when
    // we want the bot to stop routing the very next dispatch tick.
    dispatcher_.set_status_dirty_hook([]{
        StatusBroadcaster::get().notify_dirty();
    });

    // Wire JobStore → WebSocket. Three things happen on every event:
    //   1. Broadcast a `job_event` frame to the catch-all `jobs` topic
    //      and the per-id `job:<id>` topic, so any subscriber sees the
    //      lifecycle progression in real time.
    //   2. On TERMINAL transitions (Done / Failed / Cancelled), look up
    //      the submitting WS session (if any) and deliver `result_ready`
    //      point-to-point — text frame + optional binary attachment for
    //      image results, inline JSON for tag/caption.
    //   3. Wake the StatusBroadcaster so the bot's slot mirror
    //      reconverges within the debounce window. In_flight changes
    //      whenever a job transitions Assigned/Done/Failed/Cancelled.
    global_job_store().register_event_callback(
        [](const JobStore::JobEvent& ev) {
            const std::string frame = ws_format_job_event(ev);
            WSManager::get().broadcast({"jobs", "job:" + ev.id}, frame);

            if (ev.new_state == JobState::Done ||
                ev.new_state == JobState::Failed ||
                ev.new_state == JobState::Cancelled)
            {
                if (auto info = WSManager::get().pop_submitter(ev.id)) {
                    if (auto sp = info->session.lock()) {
                        ws_push_result_ready(*sp, *info, ev.id);
                    }
                }
            }

            // Anything that touches in_flight counters is interesting to
            // the capacity broadcaster: assignment, completion, failure,
            // cancel. The Queued→Queued sentinel that fires on insert is
            // also useful because queue_depth bumps.
            StatusBroadcaster::get().notify_dirty();
        });
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
    stop_ = true;
    impl_->ioc.stop();
    for (auto& t : threads_) if (t.joinable()) t.join();
    threads_.clear();
}

void HttpServer::run() {
    spdlog::info("http: listening on 0.0.0.0:{} ({} io threads)", port_, io_threads_);

    // Spawn accept loop. CRITICAL: we re-arm async_accept BEFORE running the
    // synchronous handler. Otherwise the server can only accept one connection
    // at a time (the next accept is queued only after handle_one_request
    // returns), serializing all generation requests through one io thread.
    // Worse, if the handler exits abnormally and somehow skips the re-arm,
    // the server is permanently dead. With re-arm-first, the kernel can
    // queue arriving connections and io threads can pick them up in parallel.
    std::function<void()> do_accept;
    do_accept = [this, &do_accept]() {
        impl_->acceptor.async_accept([this, &do_accept](beast::error_code ec, tcp::socket socket) {
            if (!stop_) do_accept();  // re-arm IMMEDIATELY
            if (ec) {
                if (ec != asio::error::operation_aborted) {
                    spdlog::warn("http accept: {}", ec.message());
                }
                return;
            }
            // Run the connection synchronously on this io thread. Wrap in
            // catch-all so an unexpected throw can't kill the io thread.
            try {
                handle_one_request(dispatcher_, std::move(socket), api_token_);
            } catch (const std::exception& e) {
                spdlog::error("http handler escaped: {}", e.what());
            } catch (...) {
                spdlog::error("http handler escaped: unknown");
            }
        });
    };
    do_accept();

    // Run io_context on a pool of threads.
    for (int i = 0; i < io_threads_; ++i) {
        threads_.emplace_back([this]{
            try { impl_->ioc.run(); }
            catch (const std::exception& e) {
                spdlog::error("io thread crashed: {}", e.what());
            } catch (...) {
                spdlog::error("io thread crashed: unknown");
            }
        });
    }
    for (auto& t : threads_) if (t.joinable()) t.join();
}

}  // namespace foxburrow
