#include "foxburrow/log_sink.hpp"   // the log object of status
#include "foxburrow/lora_structure.hpp"   // the classify answer's structure_error
#include "foxburrow/failure.hpp"
#include "foxburrow/ascii_case.hpp"
#include "foxburrow/job_wait_clock.hpp"
#include "foxburrow/plan_cache.hpp"
#include "foxburrow/gpu_runner.hpp"   // arm_test_fault (POST /admin/test_fault)
#include "foxburrow/http_server.hpp"
#include "foxburrow/cuda_allocator.hpp"   // /vram map_shadow (Tracer→Ledger A/B)
#include "foxburrow/llm_http.hpp"
#include "foxburrow/llm_service.hpp"   // the status's llm[]
#include "foxburrow/pinned_staging.hpp"

#include "foxburrow/bgremover_kind.hpp"
#include "foxburrow/embedder_kind.hpp"
#include "foxburrow/text_embedder.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/gpus.hpp"
#include "foxburrow/cpu_meter.hpp"
#include "foxburrow/gpu_class.hpp"   // /vram: per-card capability class
#include "foxburrow/family_traits.hpp"   // accepts_init_image submit gate
#include "foxburrow/model_cache.hpp"   // /host_cache: [cache-N] pool state
#include "foxburrow/host_warmer.hpp"   // cache_map / hint frames, claim-time cold gate, readiness
#include "foxburrow/sdxl_components.hpp"   // SdxlCheckpointModel (warm_baked reads its value)
#include "foxburrow/model_loader_gate.hpp"
#include "foxburrow/model_file_unreadable.hpp"
#include "foxburrow/birefnet.hpp"
#include "foxburrow/image_io.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/epochs.hpp"   // pull/credit redesign: claim attempt-epoch fence
#include "foxburrow/ws_frames.hpp"   // kWireProtocolVersion — WS hello handshake validation
#include "foxburrow/broker.hpp"   // spec perf subsystems: feasibility/AOC/value/keeper/heat/speculation
#include "foxburrow/pcie_topology.hpp"   // §7.6.1 switch_of() for the bandwidth ledger key
#include "foxburrow/model_registry.hpp"
#include "foxburrow/moss_pipeline.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/png_writer.hpp"
#include "foxburrow/realesrgan.hpp"
#include "foxburrow/sampler.hpp"   // sampler_menu() — per-family sampler advertisement
#include "foxburrow/wire_words_json.hpp"   // the typed words, written as their words
#include "foxburrow/tagger.hpp"
#include "foxburrow/tagger_kind.hpp"
#include "foxburrow/traffic_stats.hpp"
#include "foxburrow/upscaler_kind.hpp"
#include "foxburrow/job.hpp"
#include "foxburrow/work_queue.hpp"
#include "foxburrow/train_job.hpp"
#include "foxburrow/train_state.hpp"
#include "foxburrow/checksum.hpp"
#include "foxburrow/scheduler_driver.hpp"   // §S.6.2 ReadyPool resident-demand for credit

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <nlohmann/json.hpp>

#include <boost/asio.hpp>
#include <boost/beast.hpp>
#include <boost/beast/websocket.hpp>
#include "foxburrow/socket_deadline.hpp"
#include <boost/asio/executor_work_guard.hpp>
#include <sys/stat.h>   // /loras/<name>/file: fstat for the streamed length
#include "foxburrow/inbound_frame_budget.hpp"
#include "foxburrow/outbound_frame_budget.hpp"
#include "foxburrow/delivery_token.hpp"
#include <array>
#include <openssl/rand.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <map>
#include <climits>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <fstream>
#include <regex>
#include <thread>
#include <utility>
#include <unordered_map>
#include "foxburrow/config.hpp"   // gpu_allows_op (Finding 3: pin must respect deny_ops)
#include "foxburrow/content_digest.hpp"
#include "foxburrow/prompt_embeddings.hpp"
#include "foxburrow/bundle_resolve.hpp"
#include "foxburrow/ready_inventory.hpp"
#include <unordered_set>
#include <vector>

namespace foxburrow {

// nlohmann's dump() THROWS type_error.316 on any byte sequence that is not
// valid UTF-8. Model and LoRA names are raw filesystem bytes (ModelEntry::name
// is path().stem().string()), so one Latin-1 / Shift-JIS filename — routine
// for CivitAI downloads — makes serialization throw. On the WS path that throw
// escapes ws_push_inventory BEFORE the session is registered, so the bot can
// never complete a handshake: a single badly-named file deterministically
// takes the whole burrow off the fleet, and it stays off until somebody
// notices and renames the file. Substitute U+FFFD for the offending bytes
// instead; a mangled character in one name is vastly preferable to an
// unreachable daemon.
inline std::string json_dump(const nlohmann::json& j) {
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

namespace asio = boost::asio;
namespace beast = boost::beast;
namespace http = beast::http;
namespace websocket = beast::websocket;
using tcp = asio::ip::tcp;

namespace {

bool terminal_job_state(JobState state) noexcept {
    return state == JobState::Done || state == JobState::Failed
        || state == JobState::Cancelled;
}

// Serialize admission/routing with delayed delivery for the same reusable ID.
// Bounded stripes avoid retaining a mutex per historical job. No inference or
// model preparation runs under this guard.
std::mutex& job_delivery_mutex(const std::string& id) {
    static std::array<std::mutex, 256> locks;
    return locks[std::hash<std::string>{}(id) % locks.size()];
}

// THE CLAIM FENCE (plan 5.5, Kleppmann's fencing token: the bot's attempt epoch is the token, this burrow
// the resource that checks it). Per bot job id:
//  - g_claim_accepted: the live attempt's accepted claim: its epoch, the claiming session's namespace, and
//    whether that session takes durable delivery (`result_rest_v1`, the bot's);
//  - g_claim_floor: the epoch at or below which every claim of the job is refused as superseded. Either the
//    accepted attempt's, moved here at its terminal (a delayed replay of a finished attempt is never run
//    again), or one a cancel named above any claim of it seen here (the claim its bot gave up on, still being
//    handled or not yet read, is refused when it gets here; plan 5.5 §1). Beside it, `retired`: the accepted
//    attempt whose terminal was reached here, whose kept result and outbox record are its owner's.
// The fence's highest epoch is the greater of the two: a floor a cancel raised stands beside an older live
// attempt.
// Both change only with job_delivery_mutex(id) held, then g_claim_fence_mu: under that mutex "the accepted
// epoch is E" and "the queue's job of the id is the job attempt E accepted or adopted" are one fact, which
// is what lets a cancel naming E touch nothing else (plan 5.5 §0).
// In memory: what the floor fences, claim frames being handled, cannot outlive this process, and a restart
// loses the jobs with it (the bot's reconciliation owns that).
std::mutex g_claim_fence_mu;
struct AcceptedClaim {
    foxburrow::Epoch epoch{};
    std::string ns;
    bool durable = false;
};
struct ClaimFloor {
    foxburrow::Epoch through{};   // no claim at or below it is run
    // The attempt accepted here whose terminal retired it ({0,0}: none): `through` itself, or one below the floor
    // a cancel raised over it. Its kept result is listed to its namespace's clients, and its terminal is kept in
    // the outbox when its claimer takes durable delivery.
    foxburrow::Epoch retired{};
    std::string ns;
    bool durable = false;
    std::uint64_t serial = 0;
};
std::unordered_map<std::string, AcceptedClaim> g_claim_accepted;
std::unordered_map<std::string, ClaimFloor> g_claim_floor;
std::deque<std::pair<std::string, std::uint64_t>> g_claim_floor_order;   // (eviction order: oldest first)
std::uint64_t g_claim_floor_serial = 0;
// (a frame is handled within its session's life, seconds: 65,536 later floors never meet a live frame)
constexpr std::size_t kClaimFloorCap = 65536;

void set_claim_floor_locked(const std::string& job_id, ClaimFloor floor) {
    floor.serial = ++g_claim_floor_serial;
    g_claim_floor_order.emplace_back(job_id, floor.serial);
    g_claim_floor[job_id] = std::move(floor);
    const auto stale = [](const std::pair<std::string, std::uint64_t>& entry) {
        const auto it = g_claim_floor.find(entry.first);
        return it == g_claim_floor.end() || it->second.serial != entry.second;
    };
    while (g_claim_floor.size() > kClaimFloorCap && !g_claim_floor_order.empty()) {
        const auto [old_id, old_serial] = std::move(g_claim_floor_order.front());
        g_claim_floor_order.pop_front();
        const auto old = g_claim_floor.find(old_id);
        if (old != g_claim_floor.end() && old->second.serial == old_serial) g_claim_floor.erase(old);
    }
    // (one id's floor set again, or erased, leaves its older entry behind: those go before the order outgrows
    // the floors it orders)
    if (g_claim_floor_order.size() > 2 * kClaimFloorCap) std::erase_if(g_claim_floor_order, stale);
}

// The attempt's claim, accepted at `epoch` by `session`: a floor at or below it says nothing more and goes; one
// a cancel raised above it stays, and goes on refusing the claims below it.
void accept_claim_locked(const std::string& job_id, foxburrow::Epoch epoch, const std::string& ns, bool durable) {
    g_claim_accepted[job_id] = AcceptedClaim{epoch, ns, durable};
    if (const auto floor = g_claim_floor.find(job_id); floor != g_claim_floor.end() && !(floor->second.through > epoch))
        g_claim_floor.erase(floor);
}

// The job's attempt has reached its terminal here (caller holds job_delivery_mutex(job_id)): its epoch becomes
// the floor, so a delayed replay of it is refused once the queue forgets the job.
void retire_claim_fence(const std::string& job_id) {
    std::lock_guard<std::mutex> lk(g_claim_fence_mu);
    const auto active = g_claim_accepted.find(job_id);
    if (active == g_claim_accepted.end()) return;
    ClaimFloor floor{active->second.epoch, active->second.epoch, active->second.ns, active->second.durable};
    if (const auto raised = g_claim_floor.find(job_id);
        raised != g_claim_floor.end() && raised->second.through > floor.through)
        floor.through = raised->second.through;   // (a cancel fenced a newer attempt: that floor stays)
    g_claim_accepted.erase(active);
    set_claim_floor_locked(job_id, std::move(floor));
}

void release_training_files(const std::shared_ptr<foxburrow::Job>& job);

// The highest epoch the fence holds for the job: no claim at or below it is run.
std::optional<foxburrow::Epoch> highest_claim_epoch_locked(const std::string& job_id) {
    std::optional<foxburrow::Epoch> highest;
    if (const auto active = g_claim_accepted.find(job_id); active != g_claim_accepted.end())
        highest = active->second.epoch;
    if (const auto floor = g_claim_floor.find(job_id);
        floor != g_claim_floor.end() && (!highest || floor->second.through > *highest))
        highest = floor->second.through;
    return highest;
}

// What a cancel naming an attempt did (plan 5.5 §1): every case is an answer, none of them an error.
enum class CancelOutcome : std::uint8_t {
    Cancelled,    // the named attempt was the live one here; it is cancelled
    Released,     // the named attempt had finished here with its result kept; the result is released
    Fenced,       // no claim at or above this epoch was seen here; claims at or below it are refused from now on
    Superseded,   // a newer attempt of the job is live, or was accepted or fenced, here; nothing is touched
    Ended,        // the named attempt ended here (collected, failed or cancelled), or nothing is live; untouched
};
std::string_view to_wire(CancelOutcome outcome) {
    switch (outcome) {
        case CancelOutcome::Cancelled:  return "cancelled";
        case CancelOutcome::Released:   return "released";
        case CancelOutcome::Fenced:     return "fenced";
        case CancelOutcome::Superseded: return "superseded";
        case CancelOutcome::Ended:      return "ended";
    }
    return "ended";
}
// (whether the attempt is, or will be, stopped by it: the ack's `ok`)
bool cancel_took(CancelOutcome outcome) {
    return outcome == CancelOutcome::Cancelled || outcome == CancelOutcome::Released
        || outcome == CancelOutcome::Fenced;
}
std::string_view cancel_text(CancelOutcome outcome) {
    switch (outcome) {
        case CancelOutcome::Cancelled:  return "cancelled; its stages unwind at their next step boundary";
        case CancelOutcome::Released:   return "it had finished here; its kept result is released";
        case CancelOutcome::Fenced:     return "not seen here; a claim of it at or below this attempt is refused";
        case CancelOutcome::Superseded: return "a newer attempt of the job is here; nothing was touched";
        case CancelOutcome::Ended:      return "the attempt has ended here; nothing was touched";
    }
    return "";
}

// THE ONE CANCEL (WS `cancel`, REST DELETE). `epoch` names the attempt; none is the operator's "the live
// attempt, whichever it is" (scope=current), which cancels it or answers Ended (a finished job's kept result
// is left to its client). `keep_training_state`: the
// client stops this attempt but will claim again with `resume` (it restarted, or lost its connection): a
// training job's committed state and dataset stay for that claim.
CancelOutcome cancel_job_attempt(const std::string& id, const std::optional<foxburrow::Epoch>& epoch,
                                 bool keep_training_state = false) {
    std::lock_guard delivery_lock(job_delivery_mutex(id));
    auto& queue = foxburrow::WorkQueue::instance();
    // The client gave the attempt up, so nothing will resume it: unless it says it will. (A cancel the burrow
    // issues itself -- shutdown, a card going offline -- keeps a training job's committed state and dataset for
    // the claim that resumes, too.)
    const auto given_up = [&](const std::shared_ptr<foxburrow::Job>& job, CancelOutcome outcome) {
        if (!keep_training_state) release_training_files(job);
        return outcome;
    };
    // (the named attempt finished here and its result is kept: released)
    const auto release_kept = [&]() {
        const auto job = queue.get_job(id);
        if (job && job->state() == foxburrow::JobState::Done && job->result_size() > 0
            && queue.release_result(id, job->result_meta().revision))
            return given_up(job, CancelOutcome::Released);
        return CancelOutcome::Ended;
    };
    // (the named attempt is the live one: cancelled; or, should it have finished before its terminal was
    // handled, its kept result released)
    const auto stop_named = [&]() {
        const auto job = queue.get_job(id);
        if (!job) return CancelOutcome::Ended;
        if (queue.cancel(*job)) return given_up(job, CancelOutcome::Cancelled);
        return release_kept();
    };
    // The operator's current-job action names no attempt: it stops what runs, and a finished job's kept result
    // is its client's, untouched.
    if (!epoch) {
        const auto job = queue.get_job(id);
        return job && queue.cancel(*job) ? given_up(job, CancelOutcome::Cancelled) : CancelOutcome::Ended;
    }
    std::unique_lock fence_lock(g_claim_fence_mu);
    const auto accepted = g_claim_accepted.find(id);
    const auto floor = g_claim_floor.find(id);
    // (below: the fence lock is let go with the delivery lock still held; the fence cannot move, as every writer
    // holds the delivery lock)
    if (accepted != g_claim_accepted.end() && accepted->second.epoch == *epoch) {
        fence_lock.unlock();
        return stop_named();
    }
    if (floor != g_claim_floor.end() && floor->second.retired == *epoch) {
        fence_lock.unlock();
        return release_kept();
    }
    if ((accepted != g_claim_accepted.end() && accepted->second.epoch > *epoch)
        || (floor != g_claim_floor.end() && floor->second.through > *epoch))
        return CancelOutcome::Superseded;
    if (floor != g_claim_floor.end() && floor->second.through == *epoch) return CancelOutcome::Fenced;
    // Above everything seen here for the job (no record, or an older live attempt: that one has its own cancel
    // and is not touched by this one). An older attempt's retired record stays with the raised floor.
    ClaimFloor raised = floor != g_claim_floor.end() ? floor->second : ClaimFloor{};
    raised.through = *epoch;
    set_claim_floor_locked(id, std::move(raised));
    return CancelOutcome::Fenced;
}

// An attempt epoch as the wire spells it, {"gen": G, "seq": S}: none when it is not one (a real epoch is at
// or above GENESIS_EPOCH).
std::optional<foxburrow::Epoch> parse_wire_epoch(const nlohmann::json& value) {
    if (!value.is_object()) return std::nullopt;
    const auto gen = value.find("gen"), seq = value.find("seq");
    if (gen == value.end() || seq == value.end() || !gen->is_number_integer() || !seq->is_number_integer()
        || *gen < 0 || *seq < 0 || *gen > UINT32_MAX || *seq > UINT32_MAX) return std::nullopt;
    const foxburrow::Epoch epoch{gen->get<std::uint32_t>(), seq->get<std::uint32_t>()};
    if (epoch < foxburrow::GENESIS_EPOCH) return std::nullopt;
    return epoch;
}

// A CLIENT'S JOB ID, as a claim or a cancel names it: a string, or an integer written as one ("" when it is
// neither). Whether it is one a claim may carry: letters, digits and -_.: up to 64 (the bot's are numbers; a
// tool's, short words). Claims and the cancels naming their attempts are held to the same shape, so every
// claimed job can be cancelled by attempt, and the bounded fence is not filled with arbitrary strings.
std::string wire_job_id(const nlohmann::json& frame) {
    const auto it = frame.find("job_id");
    if (it == frame.end()) return {};
    if (it->is_string()) return it->get<std::string>();
    if (it->is_number_unsigned()) return std::to_string(it->get<std::uint64_t>());
    if (it->is_number_integer()) return std::to_string(it->get<std::int64_t>());
    return {};
}
bool claimable_job_id(std::string_view id) {
    if (id.empty() || id.size() > 64) return false;
    return std::all_of(id.begin(), id.end(), [](unsigned char c) {
        return std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == ':';
    });
}

// ── Terminal outbox: AT-LEAST-ONCE terminal delivery ─────────────────────────
//
// A job's terminal used to be delivered exactly once — one WS frame at one
// instant on one socket. Lost in a reconnect window, it was never said again:
// the bot kept the job PROCESSING until the 20 s reconcile guessed (2026-08-25,
// jobs 31664672/31664674 — a user-visible stall for a truth this daemon knew).
//
// Every terminal now ALSO lands here, and every status frame (5 s heartbeat)
// re-presents the unacknowledged ones as `terminal_jobs` until the bot answers
// with an `ack_terminals` WS frame. A lost frame, a reconnect, a bot restart —
// the truth re-arrives within one heartbeat of any of them, every time.
//
// NEVER TWICE (owner requirement): a stale terminal must not touch a job that
// has since been re-dispatched. Two guards, one per side:
//   here  — JobSubmitted (every admission AND re-admission) erases the job's
//           outbox entry, so a job re-running on THIS burrow can never have its
//           old terminal re-presented;
//   bot   — an entry is applied only to a job the bot still holds PROCESSING
//           on THIS burrow, and acked-without-action otherwise.
// The ack itself may be lost; that is harmless — the entry re-presents and the
// bot re-acks. Everything is idempotent. In-memory like the claim fence: a
// daemon restart drops the outbox AND the jobs, and the bot's reconcile
// (absent from active_jobs) already owns that case.
const std::string& ws_instance_id();
std::mutex g_term_outbox_mu;
std::uint64_t g_terminal_revision = 0;
// What this attempt of the job waited on this burrow, in ms (the bot's own earlier wait excluded), and how
// long it was served here.
std::int64_t waited_here_ms(const foxburrow::Job& job) {
    return job.wait_clock().waited_here(std::chrono::steady_clock::now()).count();
}
std::int64_t served_here_ms(const foxburrow::Job& job) {
    return job.wait_clock().served(std::chrono::steady_clock::now()).count();
}
// Which attempt a terminal job_event describes (the accepted claim's epoch), for the frame: a client that
// has started the job again tells an earlier attempt's terminal from the new attempt's by it. Empty when
// the job was never claimed (a REST submit, a failure before the claim).
nlohmann::json attempt_epoch_field(foxburrow::Epoch epoch) {
    nlohmann::json extra;
    if (epoch.gen != 0 || epoch.seq != 0) extra["attempt_epoch"] = {{"gen", epoch.gen}, {"seq", epoch.seq}};
    return extra;
}
// A failure on the wire, everywhere one is written (job_event, result_ready, the outbox terminal, the REST
// answers): its unchanged text, the class the bot has always switched on (the reason's, failure.hpp's table)
// and the reason itself (plan DESIGN 9.2: additive, an older bot ignores it).
void put_failure_class(nlohmann::json& out, foxburrow::ErrorReason reason) {
    out["error_class"]  = std::string(foxburrow::to_wire(foxburrow::wire_class(reason)));
    out["error_reason"] = std::string(foxburrow::to_wire(reason));
}
void put_failure(nlohmann::json& out, const foxburrow::Failure& failure) {
    out["error"] = failure.message;
    put_failure_class(out, failure.reason);
}
struct TerminalRecord {
    std::string terminal_token;
    std::string state;         // "done" / "failed" / "cancelled"
    std::optional<foxburrow::Failure> failure;   // failed only: its text, class (by the reason) and reason
    // The ACCEPTED CLAIM epoch of the attempt this terminal describes,
    // captured from the fence's accepted claim before it becomes the floor,
    // CRITICAL). The bot compares it against the epoch of the attempt it is
    // currently processing: a re-dispatch — even back to this same burrow —
    // carries a strictly greater epoch, so a stale buffered terminal can
    // never be applied to a newer attempt. {0,0} = fence already gone
    // (pre-claim failure); the bot then falls back to its ownership guards.
    std::uint32_t epoch_gen = 0;
    std::uint32_t epoch_seq = 0;
    // What this attempt waited here and how long it was served here (JobWaitClock at its freeze; the bot's
    // own earlier wait excluded). The bot takes the served time off the job's waited time should it queue
    // the job again. -1: unknown.
    std::int64_t waited_ms = -1;
    std::int64_t served_ms = -1;
};
std::map<std::string, TerminalRecord> g_term_outbox;
constexpr std::size_t kTermOutboxCap = 2048;   // runaway backstop, never near it

// Whether the attempt's claim came from a session that declared durable result delivery in its hello
// (`result_rest_v1`, which is the bot's: it acks every terminal it is presented). Only these get an
// outbox record. Any other claimer (Arden, a test client: no hello at all) is sent its result live, once,
// on its own socket, and nothing is kept for it: it never acks, so its records stayed until the cap pushed
// them out. Carbohydrate 2026-11-23: the outbox sat at its 2,048 cap of `arden-` jobs, 216,485 "at cap"
// drops in its log, and every status frame carried all 2,048 terminals. Read from the fence, live or retired.
bool claim_durable(const std::string& job_id, foxburrow::Epoch attempt) {
    std::lock_guard<std::mutex> lk(g_claim_fence_mu);
    if (const auto active = g_claim_accepted.find(job_id); active != g_claim_accepted.end())
        return active->second.epoch == attempt && active->second.durable;
    const auto floor = g_claim_floor.find(job_id);
    return floor != g_claim_floor.end() && floor->second.retired == attempt && floor->second.durable;
}

// The live attempt's accepted epoch. The terminal handlers read it before retire_claim_fence. {0,0}: none.
foxburrow::Epoch fence_epoch(const std::string& job_id) {
    std::lock_guard<std::mutex> lk(g_claim_fence_mu);
    if (auto it = g_claim_accepted.find(job_id); it != g_claim_accepted.end()) return it->second.epoch;
    return {};
}

void outbox_note_terminal(const std::string& job_id, std::string state,
                          foxburrow::Epoch attempt, std::int64_t waited_ms, std::int64_t served_ms,
                          std::optional<foxburrow::Failure> failure = std::nullopt) {
    // Only bot claims participate in reconnect reconciliation and carry a real
    // epoch. REST and direct WS submissions deliver through their own retained
    // result contract; inserting them here filled the bounded bot outbox with
    // records no bot could acknowledge.
    if (attempt < foxburrow::GENESIS_EPOCH) return;
    // (nor a claim from a session that never asked for durable delivery: see claim_durable)
    if (!claim_durable(job_id, attempt)) return;
    std::lock_guard<std::mutex> lk(g_term_outbox_mu);
    if (g_term_outbox.size() >= kTermOutboxCap &&
        g_term_outbox.find(job_id) == g_term_outbox.end()) {
        // The bot acking normally keeps this list near-empty; hitting the cap
        // means the bot is gone. Drop the NUMERICALLY smallest job id — ids
        // are monotonic, so that IS the oldest. (std::map::begin() is
        // lexicographic; "10000000" < "9999999" as strings — audit MEDIUM.)
        auto victim = g_term_outbox.begin();
        unsigned long long vmin = ULLONG_MAX;
        for (auto it = g_term_outbox.begin(); it != g_term_outbox.end(); ++it) {
            errno = 0;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(it->first.c_str(), &end, 10);
            const unsigned long long key =
                (errno == 0 && end && *end == '\0') ? v : 0;   // non-numeric sorts oldest
            if (key < vmin) { vmin = key; victim = it; }
        }
        spdlog::warn("[term-outbox] at cap {} — dropping oldest entry '{}'",
                     kTermOutboxCap, victim->first);
        g_term_outbox.erase(victim);
    }
    g_term_outbox[job_id] = TerminalRecord{
        foxburrow::delivery_token(ws_instance_id() + ":terminal", ++g_terminal_revision),
        std::move(state), std::move(failure), attempt.gen, attempt.seq, waited_ms, served_ms};
}

void outbox_clear(const std::string& job_id) {
    std::lock_guard<std::mutex> lk(g_term_outbox_mu);
    g_term_outbox.erase(job_id);
}

bool outbox_acknowledge(const std::string& job_id, const std::string& token) {
    if (token.empty()) return false;
    std::lock_guard<std::mutex> lk(g_term_outbox_mu);
    const auto it = g_term_outbox.find(job_id);
    if (it == g_term_outbox.end() || it->second.terminal_token != token) return false;
    g_term_outbox.erase(it);
    return true;
}

// WHAT THIS BURROW HOLDS (plan 5.5 §3), from one walk of its jobs, rendered for each namespace's clients.
//  - `attempts`: the bot jobs of a namespace whose claim came from a session that takes durable delivery
//    (the bot's): each live attempt ("active"; with weights_done while it is in its encode) and each finished
//    one whose result is still held ("kept"), by job id and attempt epoch. Another namespace's jobs, and jobs
//    claimed by test clients or tools, are never listed: no bot finds another's work in it.
//  - Until the fleet rollout that completes 5.5 removes them (its step 12), the lists bots without
//    `claim_attempts_v1` read, as they were: every job this burrow owns (a status frame's `active_jobs`, ids;
//    a welcome's `in_flight`, with phase and progress) and every bot claim's kept result (`kept_results`).
enum class OwnershipFrame { Status, Welcome };
class OwnershipView {
public:
    explicit OwnershipView(OwnershipFrame frame) : frame_(frame) {
        auto& queue = foxburrow::WorkQueue::instance();
        struct Live { std::string id; foxburrow::JobState state; double progress; bool weights_done; };
        std::vector<Live> live;
        for (const auto& job : queue.list_jobs()) {
            const auto state = job->state();
            if (terminal_job_state(state)) continue;
            live.push_back(Live{job->id(), state, job->progress_pct(), job->weights_done()});
        }
        // (read after the walk: a job that finished since is listed kept, and not live, in `attempts`)
        const auto kept = queue.kept_result_ids();
        const std::unordered_set<std::string> kept_ids(kept.begin(), kept.end());
        owned_ = nlohmann::json::array();
        kept_ = nlohmann::json::array();
        // (the jobs' own fields were read above: no job is asked anything with the fence's lock held)
        std::lock_guard<std::mutex> lk(g_claim_fence_mu);
        for (const auto& job : live) {
            if (frame == OwnershipFrame::Welcome) {
                nlohmann::json e{{"job_id", job.id},
                                 {"phase", job.state == foxburrow::JobState::Running    ? "running"
                                           : job.state == foxburrow::JobState::Assigned ? "assigned" : "queued"},
                                 {"progress", job.progress}};
                // (in its encode: holds no slot, as on its job_state frames)
                if (job.weights_done) e["weights_done"] = true;
                owned_.push_back(std::move(e));
            } else {
                owned_.push_back(job.id);
            }
            if (kept_ids.count(job.id)) continue;
            // (one whose terminal was handled since the walk is listed as the walk found it: its terminal is in
            // the outbox the frame carries)
            if (const auto a = g_claim_accepted.find(job.id); a != g_claim_accepted.end()) {
                if (a->second.durable)
                    attempts_.push_back(Attempt{job.id, a->second.epoch, a->second.ns, false, job.weights_done});
            } else if (const auto f = g_claim_floor.find(job.id);
                       f != g_claim_floor.end() && f->second.retired >= foxburrow::GENESIS_EPOCH && f->second.durable) {
                attempts_.push_back(Attempt{job.id, f->second.retired, f->second.ns, false, job.weights_done});
            }
        }
        for (const auto& id : kept) {
            if (const auto a = g_claim_accepted.find(id); a != g_claim_accepted.end()) {
                kept_.push_back(id);
                if (a->second.durable) attempts_.push_back(Attempt{id, a->second.epoch, a->second.ns, true, false});
            } else if (const auto f = g_claim_floor.find(id);
                       f != g_claim_floor.end() && f->second.retired >= foxburrow::GENESIS_EPOCH) {
                kept_.push_back(id);
                if (f->second.durable) attempts_.push_back(Attempt{id, f->second.retired, f->second.ns, true, false});
            }
        }
    }

    // The lists every namespace's clients get alike.
    void write_shared(nlohmann::json& out) const {
        out[frame_ == OwnershipFrame::Welcome ? "in_flight" : "active_jobs"] = owned_;
        out["kept_results"] = kept_;
    }

    // The attempts namespace `ns`'s bot owns here.
    nlohmann::json attempts(const std::string& ns) const {
        nlohmann::json out = nlohmann::json::array();
        for (const auto& a : attempts_) {
            if (a.ns != ns) continue;
            nlohmann::json e{{"job_id", a.id}, {"gen", a.epoch.gen}, {"seq", a.epoch.seq},
                             {"state", a.kept ? "kept" : "active"}};
            if (a.weights_done) e["weights_done"] = true;
            out.push_back(std::move(e));
        }
        return out;
    }

private:
    struct Attempt { std::string id; foxburrow::Epoch epoch; std::string ns; bool kept; bool weights_done; };
    OwnershipFrame frame_;
    nlohmann::json owned_;
    nlohmann::json kept_;
    std::vector<Attempt> attempts_;
};

// The terminals not yet acknowledged (`terminal_jobs`), for the status frame and REST /status.
void append_terminal_outbox(nlohmann::json& out) {
    std::lock_guard<std::mutex> lk(g_term_outbox_mu);
    if (g_term_outbox.empty()) return;
    nlohmann::json terms = nlohmann::json::array();
    for (const auto& [id, rec] : g_term_outbox) {
        nlohmann::json terminal{
            {"id", id},
            {"state", rec.state},
            {"epoch_gen", rec.epoch_gen},
            {"epoch_seq", rec.epoch_seq},
            {"terminal_token", rec.terminal_token},
        };
        if (rec.failure) {
            // (the text only when there is one, as the outbox always wrote it)
            if (!rec.failure->message.empty()) terminal["error"] = rec.failure->message;
            put_failure_class(terminal, rec.failure->reason);
        }
        if (rec.waited_ms >= 0) terminal["waited_ms"] = rec.waited_ms;
        if (rec.served_ms >= 0) terminal["served_ms"] = rec.served_ms;
        terms.push_back(std::move(terminal));
    }
    out["terminal_jobs"] = std::move(terms);
}

// Build the per-lane slot snapshot: {total, busy, free} for "main_lane" and
// each per-capability lane. total comes from the Dispatcher (healthy capable
// workers, ignoring busy state); busy is the live admission occupancy; free is
// total − busy clamped at 0. This is the authoritative slot table the bot
// mirrors — emitted in both the welcome frame and every status_update, plus
// the /api/v1/status REST snapshot. The cap set is "main_lane" + each
// family_to_string capability (+ "_hires"), and MUST stay consistent with the
// capability names the bot routes on.
// Per-family sampler menu the bot ingests (into its real-time in-memory
// inventory) for the /sampler list + sampler-aware queue routing. Emitted
// identically in the welcome frame, every status_update, and the REST status
// snapshot so the bot's mirror stays current. Static menu today (same on every
// burrow), but per-burrow by construction so a differently-configured burrow
// advertises its own set. See foxburrow::sampler_menu().
nlohmann::json build_samplers_available_json() {
    nlohmann::json out = nlohmann::json::object();
    for (const auto& [family, opts] : foxburrow::sampler_menu()) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& o : opts) {
            nlohmann::json e;
            e["sampler"]   = o.sampler;
            e["scheduler"] = o.scheduler;
            e["label"]     = o.label;
            e["nn_seed"]   = o.nn_seed;
            arr.push_back(std::move(e));
        }
        out[std::string(foxburrow::family_to_string(family))] = std::move(arr);
    }
    return out;
}

// `openings` is the frame's one openings evaluation, the same one its slots_v2
// is built from: two evaluations in one frame disagreed whenever a lane changed
// state between them (the testset's "grouped seats exceed scalar idle" frames).
nlohmann::json build_slots_json(foxburrow::Dispatcher& dispatcher,
                                const std::map<int, foxburrow::Dispatcher::Opening>& openings) {
    // `busy` comes from the WORKQUEUE's live job map. (It once came from a
    // counter that an admit call fed; when the queue moved push -> pull nothing
    // called it any more, and every family lane read busy=0 forever.) Since
    // free = min(total - busy, idle), that collapsed free
    // to min(total, idle) -- and idle reads IDLE between a running job's
    // stages, so a polling bot saw capacity mid-job and kept assigning
    // (measured: ~3 concurrent anima against a lane advertising total=1, with
    // overprovision_slots=0). See WorkQueue::live_lane_counts.
    const auto lane_busy = foxburrow::WorkQueue::instance().live_lane_counts();
    auto occupancy = [&lane_busy](foxburrow::Capability key) -> std::size_t {
        auto it = lane_busy.find(key);
        return it == lane_busy.end() ? std::size_t{0} : it->second.busy;
    };
    const bool accepting = foxburrow::WorkQueue::instance().accepting();
    // `idle` is the gate's real admission term (idle GPUs that can take work
    // now); `free` is redefined to min(total-busy, idle) so the bot's mirror
    // tracks REAL admittability, not occupancy. ovp_resident/ovp_cold are the
    // already-capped per-lane overprovision budgets the admission gate adds on
    // top of idle (resident = the job's EXPENSIVE component is loaded).
    auto entry = [&](foxburrow::Capability key, std::size_t total,
                     std::size_t idle, std::size_t ovp_resident,
                     std::size_t ovp_cold, std::size_t queued) {
        // The tag lane's `busy` is 0: a tag job runs off the tagger pool and
        // never enters the WorkQueue, and nothing counts one against a lane
        // (the taggers' own load is in the frame's `taggers`). Every other
        // lane reads the queue's live truth.
        const std::size_t busy = (key == foxburrow::kCapTag) ? std::size_t{0}
                                                             : occupancy(key);
        // QUEUED OCCUPIES THE LANE TOO. `busy` counts jobs that reached
        // placement; a job the burrow just ACCEPTED sits in JobState::Queued
        // until it places, and live_lane_counts deliberately books that as
        // `queued`, not `busy`. Subtracting only `busy` therefore advertised the
        // slot a second time during that window: on Glucose the ltx lane
        // (total=1, one card can run it) kept reporting free=1 with a video job
        // already accepted, so the bot polled and sent a SECOND one.
        //
        // This does not fight the over-provision design -- ovp is reported
        // separately as ovp_resident/ovp_cold for the bot to add ON TOP of
        // `free`, so `free` is supposed to be the honest already-committed-aware
        // number. The accept gate enforces the same sum as a hard cap; this just
        // stops the bot spending a round trip to be told no.
        if (key != foxburrow::kCapTag && !accepting) {
            idle = 0;
            ovp_resident = 0;
            ovp_cold = 0;
        }
        const std::size_t committed = busy + queued;
        const std::size_t occ_free = (total > committed) ? (total - committed)
                                                         : std::size_t{0};
        nlohmann::json e;
        e["total"]        = total;
        e["busy"]         = busy;
        e["idle"]         = idle;
        e["free"]         = std::min(occ_free, idle);
        e["ovp_resident"] = ovp_resident;
        e["ovp_cold"]     = ovp_cold;
        // The GpuRunner inbox backlog over this lane's capable cards — the Y
        // over-provision backlog the bot's free-slot math reconciles against
        // the ovp budget. Tag is off-lane → 0.
        e["queued"]       = queued;
        return e;
    };
    nlohmann::json slots;
    using foxburrow::wire_key;
    slots[wire_key(foxburrow::kLaneMain)] = entry(foxburrow::kLaneMain, dispatcher.total_main_lane(),
                               dispatcher.max_concurrent_main_lane(),
                               dispatcher.lane_overprovision_budget(foxburrow::kLaneMain, true),
                               dispatcher.lane_overprovision_budget(foxburrow::kLaneMain, false),
                               dispatcher.lane_queued(foxburrow::kLaneMain));
    // Same cap set as max_concurrent_caps/total_caps in status_snapshot_json.
    for (const auto& cap : foxburrow::slot_capabilities()) {
        if (foxburrow::conditional_capabilities().count(cap)
            && !dispatcher.capability_enabled_anywhere(cap)) continue;
        auto e = entry(cap, dispatcher.total_for_capability(cap, /*subtract_running=*/false),   // gross: entry() subtracts running itself
                       dispatcher.max_concurrent_for_capability(cap, openings),
                       dispatcher.lane_overprovision_budget(cap, true),
                       dispatcher.lane_overprovision_budget(cap, false),
                       dispatcher.lane_queued(cap));
        // `free` is already lanes-minus-(busy+queued), clamped by idle and by
        // total_for_capability's per-type cap — i.e. by how many jobs of this
        // type the card will actually take. No byte-level clamp: a stage that
        // needs more VRAM than is free waits at its OWN reserve, which is right,
        // and predicting that here only stopped jobs whose cheap head stages
        // would have run immediately.
        slots[wire_key(cap)] = std::move(e);
    }
    // Tag is its own lane: the burrow's taggers (one per tagging card, each
    // on a thread of its own beside the card's scheduler slots). An older bot
    // derives HasActiveTagger from slots["tag"], so it MUST be present or all
    // tagging silently dies there. Total = the taggers that are LOADED
    // (total_for_kind) -- never the cards that merely permit the op, which
    // would advertise a tagger before its model is on the card. A busy tagger
    // still counts: tag jobs queue on it, so idle=total and ovp_*=0.
    {
        const std::size_t tag_total = dispatcher.total_for_kind(foxburrow::TrafficKind::Tag);
        slots[wire_key(foxburrow::kCapTag)] = entry(foxburrow::kCapTag, tag_total, tag_total, 0, 0, 0);
    }
    // Text embeds hold no slot (Job::counts_toward_main_lane: never refused at
    // a cap, fused into shared forwards), so their lane only reports: `total`
    // the online cards allowed to run embeds (0 while none is: shown anyway,
    // the burrow has the embedder), `busy` the text embed jobs past Queued and
    // `queued` those not yet, and `free` = `idle` = `total` (another one is
    // always taken, never refused). A client picks the least busy burrow by
    // busy + queued among those whose total is above 0 (0: no card can run
    // one now, and it waits for one). A card counts when placement would put
    // a text embed there: the embed op allowed and some text embedder within
    // its model allow list.
    if (const auto text_embedders = foxburrow::ready_unit_names(foxburrow::ModelKind::TextEmbedder);
        !text_embedders.empty()) {
        std::set<int> text_cards;
        if (foxburrow::Gpus::initialised()) {
            auto& gpus = foxburrow::Gpus::instance();
            for (std::size_t lane = 0; lane < gpus.lane_count(); ++lane) {
                const int index = static_cast<int>(lane);
                auto& card = gpus.lane(index).card();
                if (card.power_status() == foxburrow::Gpu::Power::Online &&
                    foxburrow::gpu_op_allowed(index, "embed") &&
                    std::any_of(text_embedders.begin(), text_embedders.end(), [index](const std::string& name) {
                        return foxburrow::gpu_model_allowed(index, name);
                    }))
                    text_cards.insert(card.cuda_index());
            }
        }
        const auto text_lane = lane_busy.find(foxburrow::kCapTextEmbed);
        nlohmann::json e;
        e["total"]        = text_cards.size();
        e["busy"]         = text_lane == lane_busy.end() ? std::size_t{0} : text_lane->second.busy;
        e["idle"]         = accepting ? text_cards.size() : std::size_t{0};
        e["free"]         = e["idle"];
        e["ovp_resident"] = 0;
        e["ovp_cold"]     = 0;
        e["queued"]       = text_lane == lane_busy.end() ? std::size_t{0} : text_lane->second.queued;
        slots[wire_key(foxburrow::kCapTextEmbed)] = std::move(e);
    }
    // cpu_bake is the bounded off-GPU CPU LoRA-bake lane — a daemon-global resource, NOT a per-card
    // capability (so it's NEVER in capabilities_union / the per-cap loop / required_capability routing).
    // Its busy count is the live bake-in-flight from the SchedulerDriver, not a per-job count
    // (a job is the wrong granularity: the CPU permit frees the instant the bake finishes,
    // mid-job). The bot reads slots["cpu_bake"].free to gate SDXL-LoRA claim-ahead; absent (an
    // old daemon) → the bot leaves LoRA jobs ungated.
    if (auto* drv = foxburrow::scheduler_driver_instance()) {
        const std::size_t lim  = drv->bake_limit();
        const std::size_t busy = std::min(drv->bake_in_flight(), lim);
        nlohmann::json e;
        e["total"]        = lim;
        e["busy"]         = busy;
        e["idle"]         = lim;
        e["free"]         = (lim > busy) ? (lim - busy) : std::size_t{0};
        e["ovp_resident"] = 0;
        e["ovp_cold"]     = 0;
        e["queued"]       = 0;
        slots[wire_key(foxburrow::kLaneCpuBake)] = e;

        // cpu_load — symmetric bounded off-GPU CPU clean-checkpoint disk-load lane. Same daemon-global
        // semantics as cpu_bake; the bot reads slots["cpu_load"].free to gate COLD-checkpoint generate
        // jobs (a WARM checkpoint, seen via affinity, bypasses it). Absent on an old daemon → ungated.
        // Background host warms (the bot's cache map / hints) share the disk, so they count as busy
        // here — the bot then stops sending cold work to a saturated lane — while the Prep branch
        // keeps its own permit (SchedulerDriver::try_begin_warm never takes the last one).
        const std::size_t llim  = drv->load_limit();
        const std::size_t lbusy = std::min(drv->load_in_flight() + drv->warm_in_flight(), llim);
        nlohmann::json le;
        le["total"]        = llim;
        le["busy"]         = lbusy;
        le["idle"]         = llim;
        le["free"]         = (llim > lbusy) ? (llim - lbusy) : std::size_t{0};
        le["ovp_resident"] = 0;
        le["ovp_cold"]     = 0;
        le["queued"]       = 0;
        slots[wire_key(foxburrow::kLaneCpuLoad)] = le;
    }
    return slots;
}

// Honest Slots (wire v2): the list of admission-promise groups the burrow
// can actually back right now. Emitted ALONGSIDE the legacy `slots` object
// during the migration; once the bot consumes v2 the old object is dropped.
// A group `{count, caps}` says "count openings, each honouring one job whose
// family/kind is in caps". `tag_slots` carries the tagger lane separately.
nlohmann::json build_slots_v2_json(const std::map<int, foxburrow::Dispatcher::Opening>& openings) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& g : foxburrow::Dispatcher::aggregate_slot_groups(openings)) {
        nlohmann::json e;
        e["count"] = g.count;
        e["caps"]  = g.caps;
        arr.push_back(std::move(e));
    }
    return arr;
}
std::map<int, foxburrow::Dispatcher::Opening> admission_openings(
        foxburrow::Dispatcher& dispatcher) {
    if (!foxburrow::WorkQueue::instance().accepting()) return {};
    return dispatcher.slot_openings();
}
// THE BURROW'S TAGGERS, one row per tagging card, on welcome and on every
// status frame: what the bot chooses a tagger by. `queued` is the tag jobs on
// that tagger now (the one running and those waiting behind it); `beside` is
// the stages of other work running on the same card, which share its compute
// with the tagger. `ready` false: the card is a tagging card whose tagger is
// not loaded now (starting, or given up for a training job), and it takes no
// tag job. `gpu` is the card's index in gpus[].
nlohmann::json build_taggers_json(const foxburrow::Dispatcher& dispatcher) {
    nlohmann::json arr = nlohmann::json::array();
    const bool accepting = foxburrow::WorkQueue::instance().accepting();
    for (const auto& tagger : dispatcher.taggers()) {
        nlohmann::json e;
        e["gpu"]    = tagger.gpu;
        e["model"]  = tagger.model;
        e["ready"]  = tagger.ready && accepting;
        e["queued"] = tagger.queued;
        e["beside"] = tagger.beside;
        arr.push_back(std::move(e));
    }
    return arr;
}
// ===========================================================================
// WebSocket support.
//
// Protocol (server ↔ client, JSON text frames):
//
//   Client → Server commands:
//     {"type":"hello", "client":"<arbitrary>"}
//     {"type":"subscribe",   "topic":"<topic>"}        // accepts string OR array
//     {"type":"unsubscribe", "topic":"<topic>"}
//     {"type":"cancel", "job_id":"<id>", "attempt_epoch":{"gen":1,"seq":1}}
//     {"type":"cancel", "job_id":"<id>", "scope":"current"}  (operator action)
//     {"type":"ping"}
//
//   Server → Client events:
//     {"type":"welcome", "version":"v1", "default_topics":["all"]}
//     {"type":"ack", "of":"<cmd>", ...}
//     {"type":"error", "code":"...", "message":"..."}
//     {"type":"pong"}
//     {"type":"job_event", "job_id":"...", "kind":"...", "old":"...","new":"...","progress_pct":N}
//     {"type":"status_update", ...}  (event-driven via notify_dirty;
//                                       5 s keep-alive fallback)
//
//   Topics:
//     "all"                  every event (default subscription)
//     "jobs"                 every job_event
//     "job:<id>"             events for one specific job
//     "status"               status_update (event-driven + 5 s heartbeat)
//     "models"               (reserved; model changes travel as inventory_delta frames)
//     "gpus"                 gpu state changes (reserved)
//
// ===========================================================================
// WSSession — fully async, ONE strand per session.
//
// AUDIT FIX (prior-run HIGH — Beast auto-pong single-writer race): every Beast
// stream op (async_read AND async_write — and therefore Beast's internal
// auto-pong, which it emits while servicing async_read) is posted on ONE
// per-session strand `io_strand_`, so the auto-pong can never race an app write.
// There is NO separate reader thread and NO writer thread: a few io_context
// threads service the async I/O of every session. The (possibly blocking)
// message handlers run on a SEPARATE per-session SERIAL strand `work_strand_`
// over a dedicated handler pool, so a slow claim/decode never stalls this
// session's I/O or starves the io threads, while FIFO order on the work strand
// preserves the submit text->binary pairing.
// ===========================================================================
// THE ASKING NAMESPACE (plan Tier 3 C3; model_registry.hpp "NAMESPACES"): a request's
// X-Foxburrow-Namespace, empty when it sends none. One that is no valid name is refused (nullopt),
// never taken as the default: read here for the WebSocket upgrade and every REST request alike.
std::optional<std::string> request_namespace(const http::fields& fields) {
    const auto it = fields.find("X-Foxburrow-Namespace");
    if (it == fields.end()) return std::string{};
    std::string ns(it->value());
    if (!foxburrow::valid_namespace(ns)) return std::nullopt;
    return ns;
}
constexpr const char* kBadNamespaceText =
    "X-Foxburrow-Namespace is not a namespace (a namespace is [a-z0-9_-]{1,32}; send none for the default)";

// When a claim frame got here (for a claim with a binary part, its binary frame: the client's wait starts
// after both are sent) and how long its client waits for the answer (`reply_within_ms`; none: it set none).
// Plan 5.5 §1: the deadline is propagated, gRPC-style, so a claim its client has given up on is not started.
struct ClaimClock {
    std::chrono::steady_clock::time_point arrived;
    std::optional<std::chrono::milliseconds> reply_within;
};

static asio::thread_pool& ws_handler_pool();
static asio::strand<asio::thread_pool::executor_type>& ws_detached_strand();

class WSSession : public std::enable_shared_from_this<WSSession> {
public:
    using Stream = websocket::stream<tcp::socket>;

    WSSession(Stream stream, std::uint64_t session_id,
              Dispatcher& dispatcher, EventBus& events,
              asio::any_io_executor work_exec, std::string ns)
        : ws_(std::move(stream)),
          ns_(std::move(ns)),
          session_id_(session_id),
          dispatcher_(dispatcher),
          events_(events),
          io_strand_(asio::make_strand(ws_.get_executor())),
          work_strand_(std::move(work_exec)),
          write_timer_(io_strand_) {}

    std::uint64_t session_id() const { return session_id_; }
    // The namespace the client declared at the upgrade (empty: the default), for the session's life.
    const std::string& ns() const { return ns_; }
    foxburrow::Viewer viewer() const { return foxburrow::Viewer::of(ns_); }
    void set_result_rest_support(bool supported) {
        std::lock_guard lock(mu_);
        result_rest_supported_ = supported;
    }
    bool supports_result_rest() const {
        std::lock_guard lock(mu_);
        return result_rest_supported_;
    }

    // Kick off the async read/write lifecycle. Call ONCE, after the session is
    // registered with WSManager and the welcome/inventory frames are queued.
    void start() {
        asio::post(io_strand_, [self = shared_from_this()]{ self->do_read(); });
    }

    struct OutboundFrame { bool binary = false; std::string data; };

    void push_text(std::string frame)   { push_frame(false, std::move(frame)); }
    void push_binary(std::string bytes) { push_frame(true,  std::move(bytes)); }
    void push_json(const nlohmann::json& j) { push_text(json_dump(j)); }

    // Text+binary pushed atomically (result_ready: the bot reads the text to learn
    // the attachment size, then expects the very next binary frame). The per-session
    // mutex + the single FIFO write pump keep the pair contiguous + in order.
    void push_text_then_binary(std::string text, std::string bin) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closing_) return;
            const auto limit = foxburrow::OutboundFrameBudget::max_bytes;
            if (text.size() > limit || bin.size() > limit - text.size()
                || !outbound_budget_.acquire(2, text.size() + bin.size())) {
                spdlog::warn("ws: session {} output budget exceeded, closing", session_id_);
                closing_ = true;
            } else {
                const auto bytes = text.size() + bin.size();
                const auto before = outbound_.size();
                try {
                    outbound_.push_back(OutboundFrame{false, std::move(text)});
                    outbound_.push_back(OutboundFrame{true, std::move(bin)});
                } catch (...) {
                    while (outbound_.size() > before) outbound_.pop_back();
                    outbound_budget_.release(2, bytes);
                    closing_ = true;
                }
            }
        }
        kick_writer();
    }

    // Nothing queued and nothing being written (or the session is closing and
    // will write no more).
    bool output_drained() const {
        std::lock_guard<std::mutex> lk(mu_);
        return closing_ || (outbound_.empty() && !writing_);
    }

    // Abort pending output; retained job results remain available for recovery.
    void mark_closing() {
        { std::lock_guard<std::mutex> lk(mu_); closing_ = true; }
        kick_writer();
    }

    bool subscribed_to(const std::string& topic) const {
        std::lock_guard<std::mutex> lk(mu_);
        return subs_.count(topic) > 0 || subs_.count("all") > 0;
    }
    void subscribe(const std::string& topic)   { std::lock_guard<std::mutex> lk(mu_); subs_.insert(topic); }
    void unsubscribe(const std::string& topic) { std::lock_guard<std::mutex> lk(mu_); subs_.erase(topic); }
    // Current topic count, so the WS handler can bound peer-driven growth of
    // subs_ (see the subscribe handler's kMaxTopics).
    std::size_t topic_count() const { std::lock_guard<std::mutex> lk(mu_); return subs_.size(); }

    // ----- Pending submit handshake (text frame followed by a binary frame). -----
    struct PendingSubmit {
        std::string  req_id;
        std::string  kind_str;
        nlohmann::json params;
        std::size_t  expected_bytes = 0;
        // pull/credit redesign: a binary-bearing CLAIM (upscale/bgremove/
        // img2img) stashes here too; is_claim routes the binary frame to
        // ws_handle_claim instead of ws_handle_submit.
        bool             is_claim = false;
        // A picture of a training dataset (`train_picture`): the binary frame
        // is kept under params["sha256"], and starts no job.
        bool             is_picture = false;
        std::string      job_id;
        foxburrow::Epoch attempt_epoch{};
        std::optional<std::chrono::milliseconds> reply_within;   // (a claim's: ClaimClock)
        // Abandon deadline: a submit/claim stashes here awaiting its binary frame. If
        // the frame never arrives, the entry must not wedge every later binary-bearing
        // submit on this session — it expires and is treated as absent.
        std::chrono::steady_clock::time_point deadline{};
    };
    void set_pending_submit(PendingSubmit p) {
        std::lock_guard<std::mutex> lk(mu_);
        p.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        pending_submit_ = std::move(p);
    }
    std::optional<PendingSubmit> take_pending_submit() {
        std::lock_guard<std::mutex> lk(mu_);
        if (pending_submit_ && std::chrono::steady_clock::now() > pending_submit_->deadline)
            pending_submit_.reset();   // abandoned (binary frame never arrived)
        auto p = std::move(pending_submit_); pending_submit_.reset(); return p;
    }
    bool has_pending_submit() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (pending_submit_ && std::chrono::steady_clock::now() > pending_submit_->deadline) {
            pending_submit_.reset();   // expired → absent, so a new submit isn't wedged
            return false;
        }
        return pending_submit_.has_value();
    }

    // Run `work`, this frame's handling, OFF the session's frame order (plan 5.5 §2), on ws_detached_strand.
    // Only from inside this session's frame handling, once per frame; work a frame detached is dropped if its
    // handling then throws. The frame's inbound bytes stay counted until `work` ends, so the read pause still
    // bounds what one session has in progress. Work that starts after the session began closing is not run
    // (its answer could not be sent; its client fails it, and cancels it on the next).
    void run_detached(std::function<void()> work) {
        if (detached_) throw std::logic_error("a frame detached its handling twice");
        detached_ = std::move(work);
    }

private:
    struct InFrame {
        bool binary = false;
        std::string text;
        foxburrow::EncodedImageBytes payload;
        std::chrono::steady_clock::time_point arrived;
    };

    // ---- read pump (runs on io_strand_) ----
    void do_read() {
        if (read_pending_ || closed_ || !inbound_budget_.can_read()) return;
        { std::lock_guard<std::mutex> lk(mu_); if (closing_) return; }
        read_pending_ = true;
        ws_.async_read(*rb_, asio::bind_executor(io_strand_,
            [self = shared_from_this()](beast::error_code ec, std::size_t) { self->on_read(ec); }));
    }
    void on_read(beast::error_code ec) {
        read_pending_ = false;
        if (ec) { do_close(ec); return; }
        InFrame f;
        f.arrived = std::chrono::steady_clock::now();
        f.binary = ws_.got_binary();
        const auto bytes = rb_->size();
        if (f.binary) {
            auto storage = std::exchange(rb_, std::make_shared<beast::flat_buffer>());
            const auto region = storage->data();
            const auto allocation = storage->capacity();
            f.payload = foxburrow::EncodedImageBytes::adopt(
                std::move(storage), region.data(), region.size(), allocation);
        } else {
            f.text = beast::buffers_to_string(rb_->data());
            rb_->consume(rb_->size());
        }
        inbound_budget_.queued(bytes);
        // FIFO preserves control/binary pairing. Capacity is returned only
        // after the handler completes (a detached one's too), and reads pause at the byte/frame bound.
        asio::post(work_strand_, [self = shared_from_this(), f = std::move(f), bytes]() mutable {
            auto finished = [self, bytes] {
                asio::post(self->io_strand_, [self, bytes] {
                    self->inbound_budget_.finished(bytes);
                    self->do_read();
                });
            };
            auto detached = self->dispatch_frame(std::move(f));
            if (!detached) return finished();
            asio::post(ws_detached_strand(), [self, work = std::move(detached), finished = std::move(finished)] {
                if (!self->closing()) self->guarded(work);
                finished();
            });
        });
        do_read();
    }
    bool closing() const { std::lock_guard<std::mutex> lk(mu_); return closing_; }
    // Catch-all wrapper so a throwing handler can't kill a work-pool thread. False: it threw.
    bool guarded(const std::function<void()>& work) {
        try { work(); return true; }
        catch (const std::exception& e) {
            spdlog::warn("ws handler (session {}): {}", session_id_, e.what());
        } catch (...) {
            spdlog::warn("ws handler (session {}): unknown exception", session_id_);
        }
        return false;
    }
    // The frame, handled in order; what it detached (run_detached), to be run off the order.
    std::function<void()> dispatch_frame(InFrame f) {
        if (closing()) return {};
        detached_ = {};
        const bool handled = guarded([&] { handle_frame(std::move(f)); });
        auto detached = std::exchange(detached_, {});
        return handled ? std::move(detached) : std::function<void()>{};
    }
    // The full message dispatch (defined out-of-line). Runs on work_strand_.
    void handle_frame(InFrame f);

    // ---- write pump (runs on io_strand_) ----
    void push_frame(bool binary, std::string data) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closing_) return;
            const auto bytes = data.size();
            if (!outbound_budget_.acquire(1, bytes)) {
                spdlog::warn("ws: session {} output budget exceeded, closing", session_id_);
                closing_ = true;
            } else {
                try {
                    outbound_.push_back(OutboundFrame{binary, std::move(data)});
                } catch (...) {
                    outbound_budget_.release(1, bytes);
                    closing_ = true;
                }
            }
        }
        kick_writer();
    }
    void kick_writer() {
        asio::post(io_strand_, [self = shared_from_this()]{ self->maybe_write(); });
    }
    void maybe_write() {   // io_strand_
        if (closed_) return;
        bool have = false;
        bool close = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            close = closing_;
            if (!close && !writing_ && !outbound_.empty()) {
                writing_frame_ = std::move(outbound_.front());
                outbound_.pop_front();
                writing_ = have = true;
            }
        }
        if (close) { finish_close(); return; }
        if (have) {
            ws_.binary(writing_frame_.binary);
            writing_offset_ = 0;
            write_chunk();
        }
    }

    void release_writing_frame() {
        std::lock_guard<std::mutex> lk(mu_);
        outbound_budget_.release(1, writing_frame_.data.size());
        writing_frame_ = {};
        writing_ = false;
    }

    void write_chunk() { // io_strand_; one logical message stays contiguous
        constexpr std::size_t chunk_bytes = 64 * 1024;
        const auto remaining = writing_frame_.data.size() - writing_offset_;
        const auto bytes = std::min(remaining, chunk_bytes);
        const auto generation = ++write_generation_;
        try {
            write_timer_.expires_after(std::chrono::seconds(30));
            write_timer_.async_wait([weak = weak_from_this(), generation](beast::error_code ec) {
                if (auto self = weak.lock(); !ec && self && !self->closed_
                    && self->writing_ && self->write_generation_ == generation)
                    self->do_close(asio::error::timed_out);
            });
            ws_.async_write_some(bytes == remaining,
                asio::buffer(writing_frame_.data.data() + writing_offset_, bytes),
                asio::bind_executor(io_strand_,
                    [self = shared_from_this()](beast::error_code ec, std::size_t written) {
                        self->on_write(ec, written);
                    }));
        } catch (...) {
            ++write_generation_;
            release_writing_frame(); // initiation failed; no operation owns the buffer
            do_close(asio::error::operation_aborted);
        }
    }

    void on_write(beast::error_code ec, std::size_t written) { // io_strand_
        ++write_generation_;
        writing_offset_ += written;
        if (!ec && !closed_ && writing_offset_ < writing_frame_.data.size()) {
            write_chunk();
            return;
        }
        release_writing_frame();
        if (ec) { do_close(ec); return; }
        maybe_write();
    }

    // ---- shutdown (runs on io_strand_) ----
    void do_close(beast::error_code ec) {
        { std::lock_guard<std::mutex> lk(mu_); closing_ = true; }
        if (ec && ec != websocket::error::closed && ec != asio::error::operation_aborted)
            spdlog::debug("ws session {} closing: {}", session_id_, ec.message());
        finish_close(); // cancel stalled writes; their callbacks still own the active buffer
    }
    void finish_close();   // defined out-of-line (needs the complete WSManager)

    Stream ws_;
    const std::string ns_;   // (before session_id_: the constructor's order)
    std::uint64_t session_id_;
    Dispatcher& dispatcher_;
    EventBus&   events_;
    asio::any_io_executor io_strand_;   // holds make_strand(io-ctx exec)
    asio::any_io_executor work_strand_; // holds make_strand(handler-pool exec)
    std::function<void()> detached_;    // (work_strand_ only: what the frame being handled detached)
    asio::steady_timer write_timer_;
    std::shared_ptr<beast::flat_buffer> rb_ = std::make_shared<beast::flat_buffer>();
    mutable std::mutex mu_;
    std::deque<OutboundFrame> outbound_;
    OutboundFrame writing_frame_{};
    foxburrow::OutboundFrameBudget outbound_budget_;
    std::size_t writing_offset_ = 0;
    std::uint64_t write_generation_ = 0;
    foxburrow::InboundFrameBudget inbound_budget_;
    bool read_pending_ = false; // io_strand_-local
    bool writing_ = false;   // written on io_strand_, under mu_ (output_drained reads it from other threads)
    bool closed_  = false;   // io_strand_-local
    std::unordered_set<std::string> subs_{"all"};   // default
    mutable std::optional<PendingSubmit> pending_submit_;   // mutable: has_pending_submit() clears an expired entry
    bool closing_ = false;   // mu_-protected
    bool result_rest_supported_ = false; // negotiated by hello, mu_-protected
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
    // JSON overload — serializes via json_dump so an unpaintable name in a
    // status/inventory frame cannot throw out of the broadcaster and kill it.
    void broadcast(std::initializer_list<std::string> topics,
                   const nlohmann::json& j) {
        broadcast(topics, json_dump(j));
    }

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

    // The namespaces the status subscribers are of, the default always among them (its state is kept
    // from the start, as the welcome's).
    std::set<std::string> status_namespaces() {
        std::set<std::string> spaces{std::string{}};
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& w : sessions_)
            if (const auto sp = w.lock(); sp && sp->subscribed_to("status")) spaces.insert(sp->ns());
        return spaces;
    }

    // A frame for the status subscribers of one namespace (what each namespace sees differs: its own
    // LoRAs, private LoRAs and embeddings).
    void broadcast_namespace(const std::string& ns, const nlohmann::json& j) {
        const std::string frame = json_dump(j);
        std::vector<std::shared_ptr<WSSession>> sinks;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& w : sessions_)
                if (const auto sp = w.lock(); sp && sp->ns() == ns && sp->subscribed_to("status")) sinks.push_back(sp);
        }
        for (auto& sink : sinks) sink->push_text(frame);
    }

    // Re-send the FULL inventory snapshot (inventory + inventory_loras pages +
    // inventory_done) to every status subscriber -- the same set a session
    // gets right after `welcome`. Used when the registry settles, so a bot
    // that connected before discovery or during a reclassification pass gets
    // the whole catalogue in one message set instead of assembling it from
    // per-model deltas at the burrow's classification rate.
    std::size_t push_inventory_all(foxburrow::Dispatcher& dispatcher) {
        std::uint64_t ws_push_inventory(WSSession& session, foxburrow::Dispatcher& dispatcher);
        std::vector<std::shared_ptr<WSSession>> sinks;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto it = sessions_.begin(); it != sessions_.end(); ) {
                auto sp = it->lock();
                if (!sp) { it = sessions_.erase(it); continue; }
                if (sp->subscribed_to("status")) sinks.push_back(sp);
                ++it;
            }
        }
        for (auto& s : sinks) ws_push_inventory(*s, dispatcher);
        return sinks.size();
    }

    // Track which session submitted which job (and the client's req_id),
    // so when the job completes we can deliver the result point-to-point
    // back to that specific session. HTTP-submitted jobs never register,
    // and the lookup returns null — broadcast topics still get the
    // job_event, just no result_ready handshake.
    struct SubmitterInfo {
        std::weak_ptr<WSSession> session;
        std::string              req_id;
        foxburrow::Epoch          epoch{};
    };

    void register_submitter(const std::string& job_id,
                            const std::shared_ptr<WSSession>& s,
                            std::string req_id, foxburrow::Epoch epoch = {})
    {
        std::lock_guard<std::mutex> lk(submit_mu_);
        SubmitterInfo info;
        info.session = s;
        info.req_id  = std::move(req_id);
        info.epoch   = epoch;
        submitters_[job_id] = std::move(info);
        departed_.erase(job_id);
    }

    std::optional<SubmitterInfo> pop_submitter(const std::string& job_id) {
        std::lock_guard<std::mutex> lk(submit_mu_);
        auto it = submitters_.find(job_id);
        if (it == submitters_.end()) return std::nullopt;
        auto info = std::move(it->second);
        submitters_.erase(it);
        // (kept a while for the one frame that comes after a job's end: see
        // last_submitter)
        if (departed_.size() >= kDepartedCap) departed_.clear();
        departed_[job_id] = info;
        return info;
    }

    // Who a job that has ended was last reporting to. One frame is made after
    // a job's end and still has to reach its bot and no other: the LoRA of a
    // paused training run, saved after the run has given up its card. Taken
    // once; forgotten when the job is claimed again (register_submitter).
    std::optional<SubmitterInfo> last_submitter(const std::string& job_id) {
        std::lock_guard<std::mutex> lk(submit_mu_);
        auto it = departed_.find(job_id);
        if (it == departed_.end()) return std::nullopt;
        auto info = std::move(it->second);
        departed_.erase(it);
        return info;
    }

    // The submitter of a job that is still running (an intermediate delivery;
    // the terminal one takes the record with pop_submitter).
    std::optional<SubmitterInfo> find_submitter(const std::string& job_id) {
        std::lock_guard<std::mutex> lk(submit_mu_);
        auto it = submitters_.find(job_id);
        if (it == submitters_.end()) return std::nullopt;
        return it->second;
    }

    std::size_t size() {
        std::lock_guard<std::mutex> lk(mu_);
        return sessions_.size();
    }

    // Whether every live session has written out what was queued for it.
    bool all_output_drained() {
        std::vector<std::shared_ptr<WSSession>> live;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& weak : sessions_)
                if (auto session = weak.lock()) live.push_back(std::move(session));
        }
        return std::all_of(live.begin(), live.end(),
                           [](const auto& session) { return session->output_drained(); });
    }

private:
    WSManager() = default;
    std::mutex mu_;
    std::vector<std::weak_ptr<WSSession>> sessions_;
    std::atomic<std::uint64_t> next_session_id_{0};

    std::mutex submit_mu_;
    std::unordered_map<std::string, SubmitterInfo> submitters_;
    // (see last_submitter; emptied whole at the cap, which only a burrow that
    // ends hundreds of jobs between two pauses could reach)
    static constexpr std::size_t kDepartedCap = 1024;
    std::unordered_map<std::string, SubmitterInfo> departed_;
};

// ===========================================================================
// StatusBroadcaster — pushes the canonical capacity snapshot to all sessions
// subscribed to the `status` topic. Two trigger sources:
//   1. dirty-flag (notify_dirty()), fired on every state transition that
//      affects in_flight / max_concurrent / residency; pushed IMMEDIATELY
//      (no debounce) — the snapshot is the bot's authoritative slot table,
//      so any coalescing delay would let occupancy go stale across the WS.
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
        // Guarded entry, as a last line: an escape from a thread entry is an
        // unconditional std::terminate, and a periodic STATUS broadcast must
        // never be able to kill nine GPUs of in-flight work. (The CUDA-throw
        // rationale this comment once carried is stale — worker_statuses()
        // now checks return codes and reads the arena ledger — but bad_alloc
        // and range errors remain.) The loop ALSO guards each iteration
        // (round-6), so a single bad frame no longer silences status_update
        // for the process life.
        thr_ = std::thread([this] {
            try { loop(); }
            catch (const std::exception& e) {
                spdlog::error("status broadcaster died (status updates stop, daemon "
                              "survives): {}", e.what());
            } catch (...) {
                spdlog::error("status broadcaster died with a non-std exception");
            }
        });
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

    // Wake the loop for an immediate push. Cheap; safe to call from any
    // thread including the JobStore event callback path.
    void notify_dirty() {
        std::lock_guard<std::mutex> lk(mu_);
        dirty_ = true;
        cv_.notify_one();
    }

    ~StatusBroadcaster() { shutdown(); }

private:
    StatusBroadcaster() = default;
    void loop();
    nlohmann::json build_snapshot(const OwnershipView& ownership);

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

// Forward declarations for helpers defined later in this TU but used by
// the WebSocket submit / inventory / status paths below. The actual
// definitions live alongside their HTTP-path siblings (parse_generate_query
// for params, entry_to_json for inventory entries).
nlohmann::json entry_to_json(const ModelEntry& e);
nlohmann::json entry_to_slim_json(const ModelEntry& e);
nlohmann::json entry_to_slim_json(const ModelIdentity& e);
// Prefix of a content-addressed LoRA reference: <lora:sha256=HEX:w>.
inline constexpr std::string_view kLoraShaPrefix = "sha256=";
// Why intake refuses a job: the wire code and the text sent with it.
struct IntakeRefusal { RefusalCode code; std::string text; };
// The side unit (upscaler, background remover) a job runs on: `name` as the request gave it, or the
// burrow's default written into it when it gave none; the refusal when that unit is not ready, which
// is what an unknown name gets (a file on disk and unhashed is moved to the front of the queue).
std::optional<IntakeRefusal> resolve_side_unit(ModelRegistry& reg, foxburrow::ModelKind kind,
                                               std::string_view word, std::string& name);
std::optional<IntakeRefusal> validate_models_ready(
    Dispatcher& dispatcher, GenerateParams& p);
std::optional<std::string> resolve_prompt_embeddings(ModelRegistry& reg, GenerateParams& p);
// A request's parameters, key -> value as text: a claim's or submit's `params`
// object (json_object_to_query_map) or an HTTP query string (parse_query).
//
// IT REMEMBERS WHICH KEYS WERE ASKED FOR. A key a client sent that nothing
// looked up was dropped without a word: a misspelt `negative_prompt` (the key is
// `negative`) ran the job without its negative prompt and reported success.
// unread() names those keys, and the claim and submit paths refuse the request
// with them (ws_refuse_unread_params).
class RequestParams {
public:
    using Map = std::unordered_map<std::string, std::string>;
    using const_iterator = Map::const_iterator;

    const_iterator find(const std::string& key) const { read_.insert(key); return values_.find(key); }
    const_iterator end() const { return values_.end(); }
    std::size_t count(const std::string& key) const { read_.insert(key); return values_.count(key); }
    std::string& operator[](const std::string& key) { return values_[key]; }
    template <class Key, class Value>
    void emplace(Key&& key, Value&& value) { values_.emplace(std::forward<Key>(key), std::forward<Value>(value)); }

    // A key this kind of request takes but did not need to look at this time (an
    // alias of one that was given, a flag consulted on one path only).
    void accept(const std::string& key) const { read_.insert(key); }

    // The keys that were sent and never looked up, sorted.
    std::vector<std::string> unread() const {
        std::vector<std::string> out;
        for (const auto& [key, value] : values_)
            if (!read_.count(key)) out.push_back(key);
        std::sort(out.begin(), out.end());
        return out;
    }

private:
    Map values_;
    mutable std::unordered_set<std::string> read_;
};

GenerateParams parse_generate_query(
    const RequestParams& q);

// The generate default resolution, in ONE place.
//
// The submit-time pixel pre-check and parse_generate_query MUST agree: the
// pre-check assumed 1024x1024 while the parser defaulted to 640x768, so a burrow
// whose pixel limit fell between the two (491,520 and 1,048,576) rejected
// "wont_fit" for a request that would have run fine at the size it was actually
// going to use — and the bot re-routed it away for nothing.
inline constexpr int kDefaultGenWidth  = 640;
inline constexpr int kDefaultGenHeight = 768;

// Upper bound on `steps` / `hires_steps`. 150 is the practical A1111 ceiling and
// far beyond any useful setting; the point is that the value drives an
// uninterruptible denoise loop on a dedicated per-lane thread, so an unbounded
// one is a permanent card wedge rather than just a slow job.
inline constexpr int kMaxSteps = 150;

// Reject enhance + latent/empty upscaler at SUBMIT, before any GPU work.
//
// Must be called AFTER init_image / init_mask are populated — which is why it is
// not inside parse_generate_query, whose GenerateParams is default-constructed
// and never carries them. Mirrors SdxlStageDecomposer's own predicate exactly:
// enhance is `hires && !init_image.empty() && init_mask.empty()`, and only that
// branch emits SdxlEsrganStage with no latent alternative. Inpaint + hires DOES
// have a base latent and is served by SdxlLatentUpscaleHiresStage, so it must
// not be rejected here.
void validate_enhance_upscaler(const GenerateParams& p, ModelFamily family);
// Reject init_image/init_mask for a family with no img2img path (Z-Image,
// Flux2) instead of silently rendering txt2img. Defined beside the above.
void validate_init_image_support(const GenerateParams& p, ModelFamily family);

// get_or<T> template — primary declared once, specialized below; both
// the HTTP and WS paths consume the same overload set, so we forward-
// declare here. Explicit instantiations are at the original definition
// site further down.
template <typename T>
T get_or(const RequestParams& q,
         const std::string& k, T def);
template <> std::string get_or(const RequestParams&,
                               const std::string&, std::string);
template <> int         get_or(const RequestParams&,
                               const std::string&, int);
template <> float       get_or(const RequestParams&,
                               const std::string&, float);
template <> int64_t     get_or(const RequestParams&,
                               const std::string&, int64_t);
template <> double      get_or(const RequestParams&,
                               const std::string&, double);
template <> bool        get_or(const RequestParams&,
                               const std::string&, bool);

// The scheduling fields every claim and request carries, read in one place: the service tier (absent: the
// kind's default), the bot's forcing budget (absent or 0: this daemon's budget for the tier) and what the
// job had already waited before this claim (the bot's queued_ms_ago; absent: nothing). The force budget
// is counted against the job's total waiting time (JobWaitClock), which starts from that figure.
// The REST submits read all three too, as a claim does (one reader; before design 1.2 they read the tier
// alone): REST is the same LAN-bound door as the socket, and a test or an operator sets a budget by it.
void read_scheduling_fields(const RequestParams& q, foxburrow::Job& job, foxburrow::ServiceTier default_tier);


// The size a generate renders, per side, as the pixel pre-checks price it --
// each family's own sizing, as GenerateJob and the pipelines apply it:
//   SDXL      the base rounded to 8 (job.cpp), the hires pass to 64 of that
//             (pipeline.cpp)
//   MOSS      an explicit target exactly (hires_width/hires_height, checked by
//             parse_generate_query), else width*ratio to the nearest 16
//   others    width*ratio to the nearest 16 (Anima; Z-Image and FLUX.2, one
//             pass at that size: job.cpp)
// (each never below width*ratio itself). A model the registry cannot resolve is priced
// at the largest of all of them, a target included. All three pre-checks (REST,
// WS submit, WS claim) use this, so one request gets one price.
std::pair<long, long> priced_generate_size(const RequestParams& q,
                                           const Dispatcher& dispatcher) {
    constexpr int kMaxEdge = 8192;   // GenerateJob's own clamp
    const double up = std::max(1.0, static_cast<double>(get_or<float>(q, "hires_upscale", 1.0f)));
    const int width  = get_or<int>(q, "width",  kDefaultGenWidth);
    const int height = get_or<int>(q, "height", kDefaultGenHeight);
    GenerateParams asked;
    asked.hires_upscale = static_cast<float>(up);
    const bool hires = asked.wants_hires();
    std::optional<ModelFamily> family;
    if (auto entry = dispatcher.registry().find_checkpoint(get_or<std::string>(q, "model", std::string{})))
        family = family_of(entry->kind);
    const auto round8 = [&](int value) { return std::max(8, ((std::clamp(value, 1, kMaxEdge) + 4) / 8) * 8); };
    const auto sdxl = [&](int base) -> long {
        const int b = round8(base);
        if (!hires) return b;
        const double x = b * up;
        return std::max(std::lround(x), std::lround(x / 64.0) * 64);
    };
    const auto nearest16 = [&](int base) -> long {
        if (!hires) return base;
        const double x = base * up;
        return std::max(std::lround(x), std::lround(x / 16.0) * 16);
    };
    const auto side = [&](int base, const char* target_key) -> long {
        const int target = hires ? get_or<int>(q, target_key, 0) : 0;
        if (family == ModelFamily::SDXL) return sdxl(base);
        if (family == ModelFamily::Moss) return target > 0 ? target : nearest16(base);
        if (family) return nearest16(base);
        return std::max({sdxl(base), nearest16(base), static_cast<long>(target)});
    };
    return {side(width, "hires_width"), side(height, "hires_height")};
}

// ?tile_size: 0/absent = auto, else >= kMinExplicitTileSize. Declared here
// because the upscale entry points above precede BadParamError's definition;
// defined beside that type, with the reasoning.
int parse_tile_size(const RequestParams& q);

// An EMBED job (LLM_DESIGN §6.1) from a submit's or claim's params: the image
// bytes, `model` (a vision tower of this burrow; absent: the first) and
// `max_soft_tokens` (70/140/280/560/1120; absent: 1120). On a bad request,
// `code` and `message` say why and the result is null.
// A claim's or submit's `priority` (true, "true", or a finite number above 0,
// nothing else): Job::priority. (A JSON number arrives as its text: 1 as "1",
// 1.0 as "1.000000".)
bool is_priority_request(const RequestParams& q) {
    const auto found = q.find("priority");
    if (found == q.end() || found->second.empty()) return false;
    const auto& value = found->second;
    if (value == "true") return true;
    // (from_chars: no locale, no blanks, no hex; "nan"/"inf" parse but are
    // not finite; an underflow is a range error)
    double number = 0.0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number,
                                              std::chars_format::general);
    return error == std::errc{} && end == value.data() + value.size() && std::isfinite(number) && number > 0.0;
}

// The most PRIORITY jobs a burrow holds at once (queued or running): past it a
// priority claim is refused for a moment, so priority traffic cannot take the
// whole burrow from everything else.
// The refusal for a claim or submit whose `params` hold keys nothing read: empty
// when every key was read. Asked once the job is built, so every key its kind
// takes has been looked up by then.
std::string unread_params_refusal(const RequestParams& q, const std::string& kind) {
    // Read for a job of any kind once it is admitted (the callers, further down).
    for (const char* key : {"gpu", "priority", "tier", "queued_ms_ago", "urgency_budget_ms"}) q.accept(key);
    const auto unread = q.unread();
    if (unread.empty()) return {};
    std::string message = "unknown parameter";
    if (unread.size() > 1) message += 's';
    message += " for a '" + kind + "' request:";
    for (std::size_t index = 0; index < unread.size(); ++index) {
        // (a client's own key: bounded before it is echoed into a frame and the log)
        message += (index ? ", " : " ") + unread[index].substr(0, 64);
        if (index == 15 && unread.size() > 16) { message += ", and " + std::to_string(unread.size() - 16) + " more"; break; }
    }
    return message + " (nothing reads them; the job was not run)";
}

constexpr std::size_t kMaxPriorityInFlight = 4;

std::shared_ptr<foxburrow::Job> make_embed_job(ModelRegistry& reg, const std::string& id,
                                               const RequestParams& q,
                                               foxburrow::EncodedImageBytes image, RefusalCode& code,
                                               std::string& message) {
    // The embedder the job runs on, written into `model`. One this burrow does not HAVE (none of the kind
    // on disk, or none of that name) is a permanent miss; one on disk whose hash is not finished is the
    // refusal every unready unit gets.
    const auto embed_unit = [&](foxburrow::ModelKind kind, std::string_view word, std::string& model) {
        const auto on_disk = reg.unit_names(kind);
        if (model.empty() ? on_disk.empty() : std::find(on_disk.begin(), on_disk.end(), model) == on_disk.end()) {
            code = RefusalCode::WontFitForever;
            message = "embed: this burrow has no " + std::string(word) + (model.empty() ? std::string() : " '" + model + "'");
            return false;
        }
        if (auto why = resolve_side_unit(reg, kind, word, model)) {
            code = why->code;
            message = "embed: " + why->text;
            return false;
        }
        return true;
    };
    // A text EMBED: `text` (the text itself, UTF-8) or `texts` (an array of
    // them: one vector each, in one result), and `model` (a text embedder of
    // this burrow; absent: the first). No binary attachment.
    const auto text = q.find("text");
    const auto texts = q.find("texts");
    if (text != q.end() || texts != q.end()) {
        if (!image.empty()) {
            code = RefusalCode::BadParams;
            message = "embed: a text embed takes no binary attachment";
            return nullptr;
        }
        if (text != q.end() && texts != q.end()) {
            code = RefusalCode::BadParams;
            message = "embed: give text or texts, not both";
            return nullptr;
        }
        std::vector<std::uint8_t> bytes;
        std::vector<std::size_t> sizes;
        const auto add = [&](const std::string& one) {
            bytes.insert(bytes.end(), one.begin(), one.end());
            sizes.push_back(one.size());
        };
        if (text != q.end()) {
            add(text->second);
        } else {
            const auto list = nlohmann::json::parse(texts->second, nullptr, /*allow_exceptions=*/false);
            if (!list.is_array() || list.empty()) {
                code = RefusalCode::BadParams;
                message = "embed: texts must be a non-empty array of strings";
                return nullptr;
            }
            for (const auto& one : list) {
                if (!one.is_string()) {
                    code = RefusalCode::BadParams;
                    message = "embed: texts must be a non-empty array of strings";
                    return nullptr;
                }
                add(one.get_ref<const std::string&>());
            }
        }
        if (std::find(sizes.begin(), sizes.end(), std::size_t{0}) != sizes.end()) {
            code = RefusalCode::BadParams;
            message = text != q.end() ? "embed: text is empty" : "embed: a text of texts is empty";
            return nullptr;
        }
        auto model = get_or<std::string>(q, "model", "");
        if (!embed_unit(foxburrow::ModelKind::TextEmbedder, "text embedder", model)) return nullptr;
        // (max_soft_tokens, an image's, means nothing to a text and is not read.
        // The funded copy is the job's; the parsed param it is copied from goes
        // with the request it came in, as an image's frame does.)
        return std::make_shared<foxburrow::TextEmbedJob>(
            id, foxburrow::ModelRef{foxburrow::ModelFamily::Unknown, foxburrow::ModelSubkind::Qwen3TextEmbedder, model},
            foxburrow::EncodedImageBytes(std::move(bytes)), std::move(sizes), texts != q.end());
    }
    if (image.empty()) {
        code = RefusalCode::MissingPayload;
        message = "embed: expected binary attachment";
        return nullptr;
    }
    const int tokens = get_or<int>(q, "max_soft_tokens", foxburrow::gemma4::kMaxSoftTokens);
    if (tokens != 70 && tokens != 140 && tokens != 280 && tokens != 560 && tokens != 1120) {
        code = RefusalCode::BadParams;
        message = "embed: max_soft_tokens must be one of 70, 140, 280, 560, 1120";
        return nullptr;
    }
    auto model = get_or<std::string>(q, "model", "");
    if (!embed_unit(foxburrow::ModelKind::VisionEmbedder, "vision encoder", model)) return nullptr;
    return std::make_shared<foxburrow::EmbedJob>(
        id, foxburrow::ModelRef{foxburrow::ModelFamily::Unknown, foxburrow::ModelSubkind::Gemma4Vision, model},
        std::move(image), tokens, false);
}

// ===========================================================================
// InventoryDeltaBroadcaster — when the on-disk catalog changes at runtime
// (inotify discovery → hash → Ready, or a file removed) coalesce the churn
// into ONE `inventory_delta` frame pushed to all `status` subscribers, so the
// bot ingests hot-dropped models/loras without a reconnect. `added` entries
// carry the full serialized entry (entry_to_json — name/sha256/sha256_data/
// kind/arch); `removed` entries carry just the name. Non-user-visible
// kinds (zimage/flux2 VAE+text-encoder components) are naturally skipped: they
// aren't in the checkpoint/lora maps, so find_checkpoint/find_lora miss them.
// ===========================================================================
class InventoryDeltaBroadcaster {
public:
    static InventoryDeltaBroadcaster& get() {
        static InventoryDeltaBroadcaster inst;
        return inst;
    }

    void install(Dispatcher* d) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (running_) return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (running_) return;
            dispatcher_ = d;
            running_ = true;
            stop_ = false;
            spaces_.clear();
            spaces_[std::string{}].embeddings_sent = d->registry().embeddings().hashes;
            // (as the inventory a session is sent lists them: the frames say what changes from here)
            auto start = listing_now(*d);
            families_listed_ = std::move(start.family_listed);
            variants_sent_.clear();
            for (const auto& [variant, entry] : start.variants) variants_sent_[variant] = entry.sha256;
            // Same reasoning as StatusBroadcaster: an unguarded thread entry turns
            // any transient fault in inventory serialisation into a process kill.
            thr_ = std::thread([this] {
                try { loop(); }
                catch (const std::exception& e) {
                    spdlog::error("inventory-delta broadcaster died (deltas stop, daemon "
                                  "survives): {}", e.what());
                } catch (...) {
                    spdlog::error("inventory-delta broadcaster died with a non-std exception");
                }
            });
        }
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

    // (a name in namespace `ns`: only that namespace's sessions hear of it; one in the default
    // namespace, every session, as every session sees it)
    void on_added(const std::string& name, const std::string& ns) {
        std::lock_guard<std::mutex> lk(mu_);
        changed_[name_key(name)].insert(ns);
        dirty_ = true;
        cv_.notify_one();
    }

    void on_removed(const std::string& name, const std::string& ns) {
        on_added(name, ns);
    }

    // The registry's embedding set may have changed: the next frame carries it whole if it did.
    void on_embeddings_changed() {
        std::lock_guard<std::mutex> lk(mu_);
        dirty_ = true;
        cv_.notify_one();
    }

    // For a session registered for broadcasts after its inventory was built:
    // the embedding set as it is now, when it is not the one of stamp `sent`
    // (a delta broadcast in that gap went to every session but this one).
    // Under send_mu_, as the loop's frames are: whichever of the two reads the
    // registry later also reaches the session later, so it never ends a
    // set behind.
    void send_embeddings_if_changed(WSSession& session, std::uint64_t sent) {
        std::lock_guard<std::mutex> lk(send_mu_);
        Dispatcher* dispatcher = nullptr;
        {
            std::lock_guard<std::mutex> state(mu_);
            dispatcher = dispatcher_;
        }
        if (!dispatcher) return;
        auto now = dispatcher->registry().embeddings(session.viewer());
        if (now.stamp == sent) return;
        nlohmann::json f;
        f["type"]    = "inventory_delta";
        f["added"]   = nlohmann::json::array();
        f["removed"] = nlohmann::json::array();
        f["renamed"] = nlohmann::json::array();
        f["embeddings"] = std::move(now.hashes);
        session.push_json(f);
    }

    // Keep both names dirty. Notifications can arrive after another registry
    // transaction has promoted a contender or changed the destination owner.
    // A rename is an optimization only while its identity still holds.
    void on_renamed(const std::string& old_name, const std::string& new_name,
                    const std::string& sha256, bool is_lora, const std::string& ns) {
        std::lock_guard<std::mutex> lk(mu_);
        const auto old_key = name_key(old_name);
        const auto new_key = name_key(new_name);
        changed_[old_key].insert(ns);
        changed_[new_key].insert(ns);
        if (is_lora) renamed_[{ns, new_key}] = {old_key, sha256};
        dirty_ = true;
        cv_.notify_one();
    }

    ~InventoryDeltaBroadcaster() { shutdown(); }

private:
    InventoryDeltaBroadcaster() = default;

    // What the lists hold now, by the inventory's rules: the Ready checkpoints, whether each family's
    // parts resolve (once per family, the default ask), and the MOSS run-time variants by name.
    struct Listing {
        std::vector<ModelEntry> checkpoints;
        std::map<foxburrow::ModelFamily, bool> family_listed;
        std::map<std::string, ModelEntry> variants;
    };
    static Listing listing_now(Dispatcher& dispatcher) {
        auto& reg = dispatcher.registry();
        Listing out;
        out.checkpoints = reg.ready_checkpoints();
        const auto ask = dispatcher.default_bundle_ask();
        for (const auto& e : out.checkpoints) {
            const auto family = foxburrow::family_of(e.kind);
            if (!out.family_listed.count(family))
                out.family_listed[family] = foxburrow::resolve_bundle(reg, e, ask).missing.empty();
        }
        const auto moss = out.family_listed.find(foxburrow::ModelFamily::Moss);
        if (moss == out.family_listed.end() || !moss->second || !foxburrow::moss_distill_available()) return out;
        const std::string suffix = foxburrow::moss_settings().distill_suffix;
        for (const auto& e : out.checkpoints) {
            if (e.kind != ModelKind::MossDiT || e.moss_steps != 0) continue;
            ModelEntry variant = e;
            variant.name += suffix;
            variant.moss_steps = foxburrow::kMossDistillSteps;
            // (a real file of that name is listed as itself)
            if (reg.find_checkpoint(variant.name)) continue;
            out.variants.emplace(variant.name, std::move(variant));
        }
        return out;
    }

    static std::string name_key(const std::string& name) { return foxburrow::ascii_lower(name); }

    void loop() {
        using namespace std::chrono_literals;
        for (;;) {
            std::map<std::string, std::set<std::string>> changed;
            std::map<std::pair<std::string, std::string>, std::pair<std::string, std::string>> renamed;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return dirty_ || stop_; });
                if (stop_) return;
                // Coalesce a burst (a batch file-drop, or a discovery walk
                // announcing cache hits as it goes) into one frame. 500 ms
                // per the owner: a few hundred names per block during a walk,
                // still prompt for a single file.
                cv_.wait_for(lk, 500ms, [&] { return stop_; });
                if (stop_) return;
                changed.swap(changed_);
                renamed.swap(renamed_);
                dirty_ = false;
            }
            if (!dispatcher_) continue;
            // (see send_embeddings_if_changed)
            std::lock_guard<std::mutex> send_lock(send_mu_);
            // Per-iteration guard, same reason as StatusBroadcaster::loop
            // (round-6): one bad delta must not end inventory deltas for
            // the process life.
            try {
            auto& reg = dispatcher_->registry();

            // SHARED BY EVERY NAMESPACE (checkpoints are never namespaced): the listing, the families
            // whose parts moved, the MOSS run-time variants. A CHECKPOINT IS LISTED ONLY WITH ITS
            // FAMILY'S PARTS, here as in the full inventory (ready_inventory.hpp), by the resolver the
            // job uses (listing_now).
            auto now_listing = listing_now(*dispatcher_);
            const auto& checkpoints_now = now_listing.checkpoints;
            const auto& family_listed = now_listing.family_listed;
            const auto listed = [&](const ModelEntry& e) {
                const auto known = family_listed.find(foxburrow::family_of(e.kind));
                return known != family_listed.end() && known->second;
            };
            std::map<std::string, std::optional<ModelEntry>> checkpoint_of;
            for (const auto& [name, _] : changed) checkpoint_of.emplace(name, reg.find_checkpoint(name));
            // DEPENDANTS. A family whose parts became ready, or stopped being, since this loop last
            // looked: its checkpoints join or leave in THIS frame, so no frame lists a model whose
            // part is gone and none waits for a full inventory to list one whose part arrived. (The
            // names this frame already decides by name are not said twice. A family seen for the
            // first time is as the full inventory listed it.)
            std::vector<const ModelEntry*> dependants_added, dependants_gone;
            for (const auto& [family, now] : family_listed) {
                const auto before = families_listed_.find(family);
                if (before == families_listed_.end() || before->second == now) continue;
                for (const auto& e : checkpoints_now) {
                    if (foxburrow::family_of(e.kind) != family || checkpoint_of.count(name_key(e.name))) continue;
                    (now ? dependants_added : dependants_gone).push_back(&e);
                }
            }
            // MOSS RUN-TIME VARIANTS, by what was sent: one is listed beside every listed plain MOSS DiT
            // while the distillation's files are ready, so a variant joins or leaves with its DiT, its
            // family's parts and the distillation alike, whichever moved. (A variant whose DiT was
            // replaced under its name is said again, with the new file.)
            std::vector<const ModelEntry*> variants_added;
            for (const auto& [variant, entry] : now_listing.variants) {
                const auto sent = variants_sent_.find(variant);
                if (sent == variants_sent_.end() || sent->second != entry.sha256) variants_added.push_back(&entry);
            }
            std::vector<std::string> variants_gone;
            for (const auto& [variant, sha256] : variants_sent_)
                if (!now_listing.variants.count(variant) && !reg.find_checkpoint(variant)) variants_gone.push_back(variant);

            // ONE FRAME PER NAMESPACE that has a session: what it sees (model_registry.hpp "NAMESPACES").
            const auto spaces = WSManager::get().status_namespaces();
            for (auto it = spaces_.begin(); it != spaces_.end(); )
                it = spaces.count(it->first) ? std::next(it) : spaces_.erase(it);
            for (const auto& ns : spaces) {
            NamespaceState& space = spaces_[ns];
            const auto viewer = foxburrow::Viewer::of(ns);

            // Events invalidate names; current registry ownership determines
            // the delta. A late removal must never hide a promoted Ready owner.
            struct Owners {
                std::optional<ModelEntry> checkpoint;
                std::optional<ModelEntry> lora;
            };
            // (the names changed in the default namespace or in this one: never another's)
            std::map<std::string, Owners> current;
            for (const auto& [name, spaces_of] : changed) {
                if (!spaces_of.count(std::string{}) && !spaces_of.count(ns)) continue;
                current.emplace(name, Owners{checkpoint_of.at(name), reg.find_lora(name, ns)});
            }
            // (the default namespace's renames and this one's: new name -> {old name, sha256})
            std::map<std::string, std::pair<std::string, std::string>> renames;
            // (this namespace's own rename wins over the default's to the same new name in one frame)
            for (const auto& [key, info] : renamed)
                if (key.first == ns) renames.insert_or_assign(key.second, info);
                else if (key.first.empty()) renames.emplace(key.second, info);

            // PRIVATE LoRAs travel as hashes only (private_loras below): a name
            // that is one now, or was one when this loop last looked, is in
            // none of the three name lists. The exception is a name a rename
            // touched: a public file moved into the private directory has to
            // be reported gone, so those go through the ordinary path, where a
            // private owner counts as no owner.
            const auto private_now = reg.private_loras(viewer);
            std::set<std::string> private_keys;
            for (const auto& name : private_now.names) private_keys.insert(name_key(name));
            std::set<std::string> rename_touched;
            for (const auto& [new_name, info] : renames) {
                rename_touched.insert(new_name);
                rename_touched.insert(info.first);
            }
            const auto private_only = [&](const std::string& key) {
                return !rename_touched.count(key)
                    && (private_keys.count(key) || space.private_names.count(key));
            };

            nlohmann::json renamed_arr = nlohmann::json::array();
            std::set<std::string> rekeyed_from, rekeyed_to;
            for (const auto& [new_name, info] : renames) {
                const auto& old_owner = current.at(info.first);
                const auto& new_owner = current.at(new_name).lora;
                // Into, out of or within the private directory: not a rename
                // of anything a bot knows by name.
                if (private_keys.count(new_name) || space.private_names.count(info.first)) continue;
                if (old_owner.checkpoint || old_owner.lora
                    || !new_owner || info.second.empty()
                    || new_owner->sha256 != info.second)
                    continue;
                nlohmann::json r;
                r["old_name"] = info.first;
                r["new_name"] = new_owner->name;
                r["sha256"]   = info.second;
                r["kind"]     = "lora";
                renamed_arr.push_back(std::move(r));
                rekeyed_from.insert(info.first);
                rekeyed_to.insert(new_name);
            }

            nlohmann::json add_arr = nlohmann::json::array();
            nlohmann::json rm_arr = nlohmann::json::array();
            for (const auto& [name, owners] : current) {
                auto checkpoint = owners.checkpoint;
                // (a name is a Ready entry's; one whose family's parts are not ready is not listed)
                bool checkpoint_ready = checkpoint.has_value() && listed(*checkpoint);
                // (a MOSS DiT's run-time variant is said with the variants, below)
                if (private_only(name) && !checkpoint_ready) continue;
                // A private LoRA is never an addition by name.
                const bool lora_ready = owners.lora && !reg.is_private_lora(owners.lora->path);
                if (checkpoint_ready) add_arr.push_back(entry_to_slim_json(*checkpoint));
                if (lora_ready && !rekeyed_to.count(name))
                    add_arr.push_back(entry_to_slim_json(*owners.lora));
                // Removal is untyped on the wire; a Pending checkpoint cannot
                // erase a Ready LoRA with the same stem (or vice versa).
                if (!checkpoint_ready && !lora_ready && !rekeyed_from.count(name))
                    rm_arr.push_back(name);  // Pending owners announce again at Ready.
            }
            for (const auto* e : dependants_added) add_arr.push_back(entry_to_slim_json(*e));
            // (removal is untyped on the wire: never the name of a LoRA this namespace sees)
            for (const auto* e : dependants_gone)
                if (!reg.find_lora(e->name, ns)) rm_arr.push_back(e->name);
            for (const auto* e : variants_added) add_arr.push_back(entry_to_slim_json(*e));
            for (const auto& variant : variants_gone)
                if (!reg.find_lora(variant, ns)) rm_arr.push_back(variant);   // (nor a real file's)

            const bool private_changed = private_now.hashes != space.private_hashes_sent;
            space.private_names = std::move(private_keys);
            auto embeddings_now = reg.embeddings(viewer).hashes;
            const bool embeddings_changed = embeddings_now != space.embeddings_sent;
            if (add_arr.empty() && rm_arr.empty() && renamed_arr.empty() && !private_changed &&
                !embeddings_changed) continue;
            nlohmann::json f;
            f["type"]    = "inventory_delta";
            f["added"]   = std::move(add_arr);
            f["removed"] = std::move(rm_arr);
            f["renamed"] = std::move(renamed_arr);
            // The whole private set, every time: it is small, and a file that
            // arrived or left is one of the changes this frame reports (the
            // only one, when the name lists are empty).
            f["private_loras"] = private_now.hashes;
            space.private_hashes_sent = private_now.hashes;
            // The whole embedding set, only when it changed (absent = as before).
            if (embeddings_changed) {
                f["embeddings"] = embeddings_now;
                space.embeddings_sent = std::move(embeddings_now);
            }
            WSManager::get().broadcast_namespace(ns, f);
            }
            variants_sent_.clear();
            for (const auto& [variant, entry] : now_listing.variants) variants_sent_[variant] = entry.sha256;
            families_listed_ = std::move(now_listing.family_listed);
            } catch (const std::exception& e) {
                spdlog::error("inventory delta broadcaster: frame failed (skipped, "
                              "loop continues): {}", e.what());
            } catch (...) {
                spdlog::error("inventory delta broadcaster: frame failed with a "
                              "non-std exception (skipped, loop continues)");
            }
        }
    }

    Dispatcher* dispatcher_ = nullptr;
    std::thread thr_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool dirty_ = false;
    bool running_ = false;
    // name (lower case) → the namespaces it changed in ("" the default)
    std::map<std::string, std::set<std::string>> changed_;
    // {namespace, new_name} → {old_name, sha256}
    std::map<std::pair<std::string, std::string>, std::pair<std::string, std::string>> renamed_;
    // The loop thread's own, per namespace with a session: the private LoRA names (lower case) as it
    // last saw them, the private hashes the last frame carried, and the embedding hashes as its
    // sessions last learnt them (welcome or the last frame that carried them; the default's set at
    // install from the same registry the welcome reads; a namespace's first frame carries its set).
    struct NamespaceState {
        std::set<std::string> private_names;
        std::vector<std::string> private_hashes_sent;
        std::optional<std::vector<std::string>> embeddings_sent;
    };
    std::map<std::string, NamespaceState> spaces_;
    // Which families' parts resolved when the loop last looked (the dependants' rule above).
    std::map<foxburrow::ModelFamily, bool> families_listed_;
    std::map<std::string, std::string> variants_sent_;   // (the MOSS run-time variants listed: name -> its file's sha256)
    // Held while a frame is built and sent, by the loop and by
    // send_embeddings_if_changed: the two read the registry and send in one order.
    std::mutex send_mu_;
};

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

// Per-process stable identifier with 128 random bits. It scopes client mirror
// state and delivery revisions, whose counters restart in each new process.
const std::string& ws_instance_id() {
    static const std::string id = []{
        std::array<unsigned char, 16> bytes{};
        if (RAND_bytes(bytes.data(), static_cast<int>(bytes.size())) != 1)
            throw std::runtime_error("cannot generate daemon instance identity");
        constexpr char hex[] = "0123456789abcdef";
        std::string value = "fxb-";
        value.reserve(4 + 2 * bytes.size());
        for (const auto byte : bytes) {
            value.push_back(hex[byte >> 4]);
            value.push_back(hex[byte & 0x0f]);
        }
        return value;
    }();
    return id;
}

// Translate a JSON params object into the same string-map shape the
// existing parse_generate_query / parse_*_query helpers consume. Lets
// the WS path reuse the HTTP code's mature param-parsing without
// re-implementing every field.
RequestParams
json_object_to_query_map(const nlohmann::json& obj)
{
    RequestParams out;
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
// Returns the embedding store's generation the frames carried: a caller that
// registers the session for broadcasts only afterwards compares it then
// (send_embeddings_if_changed), so a change in between is not lost.
std::uint64_t ws_push_inventory(WSSession& session, Dispatcher& dispatcher) {
    auto& reg = dispatcher.registry();

    nlohmann::json head;
    head["type"]        = "inventory";
    head["instance_id"] = ws_instance_id();

    // Capabilities union and per-kind ceiling — duplicated from welcome
    // so a one-shot fetch_inventory delivers a self-contained snapshot.
    nlohmann::json caps = nlohmann::json::array();
    for (const auto& c : dispatcher.capabilities_union()) caps.push_back(c);
    head["capabilities"] = std::move(caps);
    // Same ceilings as `welcome`, for the same reason — a one-shot
    // fetch_inventory must be a self-contained routing snapshot.
    {
        nlohmann::json lim;
        lim["max_output_edge"] = foxburrow::max_output_edge_limit_value();
        lim["max_input_edge"]  = foxburrow::max_input_edge_limit();
        nlohmann::json sc = nlohmann::json::array();
        for (const auto& nm : foxburrow::ready_unit_names(foxburrow::ModelKind::Upscaler))
            sc.push_back(nm);
        lim["upscalers"] = std::move(sc);
        head["limits"] = std::move(lim);
    }
    nlohmann::json mc;
    // (the kinds there are and their words: kTrafficKindWords, the one list)
    for (std::size_t kind = 0; kind < foxburrow::kTrafficKindCount; ++kind)
        mc[foxburrow::kTrafficKindWords[kind]] = dispatcher.max_concurrent(static_cast<foxburrow::TrafficKind>(kind));
    // Aggregate main-lane ceiling: how many non-tag jobs can ACTUALLY
    // run in parallel on this burrow. The async_thread serializes
    // generate/upscale/bgremove per worker, so the honest cap
    // is the number of main-lane-capable workers, not the sum of
    // per-kind values. Clients gate non-tag dispatch on this single
    // number; per-kind values stay for telemetry.
    mc[foxburrow::wire_key(foxburrow::kLaneMain)] = dispatcher.max_concurrent_main_lane();
    // Per-capability counts: how many workers can host this specific
    // capability. The bot uses these as ADDITIONAL gates on top of
    // main_lane — e.g. sdxl_hires=1 means at most one hires job can
    // be in flight no matter how many main_lane slots are free,
    // because only one card is big enough to do the hires denoise.
    for (const auto& cap : foxburrow::slot_capabilities())
    {
        if (foxburrow::conditional_capabilities().count(cap)
            && !dispatcher.capability_enabled_anywhere(cap)) continue;
        mc[foxburrow::wire_key(cap)] = dispatcher.max_concurrent_for_capability(cap);
    }
    head["max_concurrent"] = std::move(mc);

    // Checkpoints — typically tens, not thousands. Inline. Slim contract:
    // identity + checksum only (see entry_to_slim_json). The inventory lists
    // Ready files only, so unhashed models never appear here.
    // (what the session's namespace sees: model_registry.hpp "NAMESPACES")
    const auto inventory = foxburrow::ready_inventory(reg, dispatcher.default_bundle_ask(), session.viewer());
    nlohmann::json ckpts = nlohmann::json::array();
    for (const auto& e : inventory.checkpoints) {
        // (The image families and LTX, as this frame has always carried: the bot names its H3 model
        // from the advertisement's h3_checkpoints, and widening this list is the bot's change to make
        // first. Omitting LTX here was once why /video silently ran the other engine: classification
        // is not advertisement.)
        if (e.kind == ModelKind::SD15Checkpoint || e.kind == ModelKind::H3DiT) continue;
        ckpts.push_back(entry_to_slim_json(e));
    }
    head["checkpoints"] = std::move(ckpts);

    // Pull the LoRA list up-front; we'll chunk it. Identity-only: the slim
    // serializer below reads nothing else.
    const auto& all_loras = inventory.loras;
    head["loras_total"] = all_loras.size();

    // Slim items are ~10× smaller than the old full form, so a larger page
    // still fits the ~1 MiB/frame target while cutting frame count.
    static constexpr std::size_t kPageSize = 4000;
    nlohmann::json first_page = nlohmann::json::array();
    const std::size_t first_n = std::min<std::size_t>(kPageSize, all_loras.size());
    for (std::size_t i = 0; i < first_n; ++i) {
        first_page.push_back(entry_to_slim_json(all_loras[i]));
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
            arr.push_back(entry_to_slim_json(all_loras[i]));
        }
        page["loras"] = std::move(arr);
        page["more"]  = end < all_loras.size();
        session.push_json(page);
    }

    nlohmann::json done;
    done["type"]         = "inventory_done";
    done["loras_total"]  = all_loras.size();
    // Private LoRAs are in no list above (a bot catalogues those); their
    // hashes go here so a job naming one can be routed to this burrow.
    done["private_loras"] = inventory.private_lora_hashes;
    // Standalone textual-inversion embeddings, by sha256 (<emb:SHA256>); a
    // change later comes whole in an inventory_delta's `embeddings`.
    done["embeddings"] = inventory.embeddings.hashes;
    session.push_json(done);
    return inventory.embeddings.stamp;
}

// Live training jobs and the pictures they read, which the retention sweep
// must not touch.
struct LiveTraining {
    std::set<std::string> jobs, pictures;
};
LiveTraining live_training(const foxburrow::Job* except = nullptr) {
    LiveTraining live;
    for (const auto& other : foxburrow::WorkQueue::instance().list_jobs()) {
        if (other.get() == except || other->kind() != foxburrow::JobKind::Train) continue;
        // A finished job keeps its files until its result is acknowledged.
        const auto state = other->state();
        if (state == foxburrow::JobState::Failed || state == foxburrow::JobState::Cancelled) continue;
        live.jobs.insert(other->id());
        if (state == foxburrow::JobState::Done) continue;
        if (const auto* train = dynamic_cast<const foxburrow::TrainJob*>(other.get())) {
            // (each picture of its list is a file of its own)
            if (const auto& run = train->run(); run && run->dataset)
                for (const auto& image : run->dataset->images) live.pictures.insert(image.sha256);
        }
    }
    return live;
}

// Release of a training job's files (owner decision 7): when its result has
// been acknowledged, when it was cancelled, or when it failed in a way no
// retry can resume. Everything the job wrote goes, and its dataset too unless
// another live training job reads the same one.
void release_training_files(const std::shared_ptr<foxburrow::Job>& job) {
    const auto train = std::dynamic_pointer_cast<foxburrow::TrainJob>(job);
    if (!train) return;
    try {
        std::vector<std::filesystem::path> files;
        {
            // The attempt's host working set goes with its files, and the
            // host pool gets its reservation back.
            auto& run = *train->run();
            std::lock_guard lock(run.mu);
            files = run.files;
            // (Tensors are dropped in place and every container keeps its
            // size: a stage of this attempt that is still unwinding finds an
            // undefined tensor, which throws, not a missing element.)
            for (auto* tensors : {&run.pixels, &run.latents, &run.latents_flipped})
                for (auto& tensor : *tensors) tensor = torch::Tensor();
            const auto drop = [](foxburrow::TrainRun::TextRow& row) { row = {}; };
            for (auto& rows : run.text)
                for (auto& row : rows) drop(row);
            drop(run.empty_text);
            for (auto& sample : run.sample_text) {
                drop(sample.positive);
                drop(sample.negative);
            }
            for (auto& row : run.anima_text_rows) row = {};
            run.state.params = run.state.m = run.state.v = run.state.ema = torch::Tensor();
            run.state.aux.clear();
            run.state.initialised = false;
            run.host_funding.reset();
        }
        foxburrow::remove_train_job_files(train->id(), files);
        // (Its pictures stay: each is kept under its own hash for the next
        // run that lists it, and goes by the retention sweep once no claim
        // has listed it for that long.)
        spdlog::info("[train] job={} released {} file(s)", train->id(), files.size());
    } catch (const std::exception& error) {
        spdlog::warn("[train] job={} file release failed: {}", job->id(), error.what());
    }
}

// Push the result of a finished job back to its submitting session.
// Image-result kinds get a {type:"result_ready", ...} text frame
// describing the binary payload, immediately followed by the binary
// frame itself. Tag kinds embed the JSON result inline (no
// binary frame). Failed jobs deliver `{type:"result_ready",ok:false,
// error:"..."}` with no binary frame.
void ws_push_result_ready(WSSession& session,
                          const WSManager::SubmitterInfo& info,
                          const std::string& job_id)
{
    auto j = foxburrow::WorkQueue::instance().get_job(job_id);
    if (!j) {
        // Job evicted between completion and result delivery — extremely
        // unlikely, but harmless.
        return;
    }
    nlohmann::json meta;
    meta["type"]   = "result_ready";
    meta["req_id"] = info.req_id;
    meta["job_id"] = job_id;
    meta["kind"]   = std::string(foxburrow::to_string(j->kind()));
    meta["epoch_gen"] = info.epoch.gen;
    meta["epoch_seq"] = info.epoch.seq;
    // (on every terminal delivery, ok or not: what this attempt waited here and how long it was served;
    // the clock froze at the terminal)
    meta["waited_ms"] = waited_here_ms(*j);
    meta["served_ms"] = served_here_ms(*j);
    const auto terminal = j->terminal_snapshot();
    const auto state = terminal.state;
    if (state == foxburrow::JobState::Failed) {
        meta["ok"] = false;
        // E#32: carry error_class on result_ready too (job_event{failed} already does). The bot's
        // GpuFault branch on the result path was otherwise dead — a result_ready-first failure (no
        // preceding job_event) would classify as retryable and never trip burrow-down. The job's own
        // reason, the one JobFailed carried, so both wires agree.
        put_failure(meta, {terminal.reason, terminal.error});
        session.push_json(meta);
        return;
    }
    if (state == foxburrow::JobState::Cancelled) {
        meta["ok"]      = false;
        meta["reason"]  = "cancelled";
        session.push_json(meta);
        return;
    }
    if (state != foxburrow::JobState::Done) {
        return;   // not terminal yet
    }
    meta["ok"] = true;

    const auto description = j->result_meta();
    // What the content type cannot say about binary bytes (EMBED: shape,
    // dtype, encoder identity), on every transport.
    if (!description.meta.empty()) {
        const auto described = nlohmann::json::parse(description.meta, nullptr, false);
        if (!described.is_discarded()) meta["meta"] = described;
    }
    // A negotiated handoff describes retained bytes without duplicating them
    // into the WS outbox. The client verifies this exact token/epoch before
    // delivery and acknowledges only the fetched revision.
    constexpr std::size_t kRestResultThreshold = 64ULL * 1024 * 1024;
    if (description.content_type != "application/json" &&
        description.size > kRestResultThreshold && session.supports_result_rest()) {
        meta["transport"] = "rest";
        meta["bytes"] = description.size;
        meta["content_type"] = description.content_type.empty()
            ? "application/octet-stream" : description.content_type;
        meta["result_token"] = foxburrow::delivery_token(
            ws_instance_id() + ":result", description.revision, description.secret);
        session.push_json(meta);
        return;
    }
    if (description.size > foxburrow::OutboundFrameBudget::max_bytes) {
        spdlog::warn("ws: job {} result exceeds the 512 MiB output budget", job_id);
        session.mark_closing();
        return;
    }
    const auto& rr = j->result();
    meta["result_token"] = foxburrow::delivery_token(ws_instance_id() + ":result", rr.revision,
                                                     rr.secret);
    if (rr.content_type == "application/json") {
        meta["content_type"] = "application/json";
        try {
            meta["result"] = nlohmann::json::parse(
                std::string(rr.bytes.begin(), rr.bytes.end()));
        } catch (...) {
            meta["result"] = nullptr;
        }
        session.push_json(meta);
    } else if (!rr.bytes.empty()) {
        meta["content_type"] = rr.content_type.empty() ? "image/png"
                                                       : rr.content_type;
        meta["bytes"]        = rr.bytes.size();
        session.push_text_then_binary(
            json_dump(meta),
            std::string(rr.bytes.begin(), rr.bytes.end()));
    } else {
        session.push_json(meta);
    }
}

// Dedicated executor for direct tagger forwards. Tagging is its own thing:
// it runs HERE, in parallel with whatever the GpuRunner is doing on the GPU
// (covered by the tagger's pinned-workspace reservation), and NEVER queues
// behind generate/upscale work. Small fixed pool — JTP-3 forwards are light
// (~1 GiB, sub-second) and serialize per-GPU on the device stream anyway; the
// pool just bounds total in-flight tag forwards so a burst can't spawn
// unbounded threads.
// Dedicated WS message-handler pool (audit: async WS rewrite): each session
// work_strand runs its (possibly blocking) handlers here, OFF the io strand.
static asio::thread_pool& ws_handler_pool() {
    static unsigned n = std::thread::hardware_concurrency();
    static asio::thread_pool p(n < 2 ? 2u : n);
    return p;
}
// WHERE DETACHED FRAME WORK RUNS (WSSession::run_detached): one strand of the handler pool, every session's in
// arrival order. That work is the claim, and a claim holds the burrow-wide admission lease for nearly all of
// its handling: claims run one at a time whatever runs them, so on one strand they hold at most one pool thread
// between them, and no burst of them, from any number of sessions, parks the threads every session's frame
// order (cancels, acks, the next frame) runs on (audit 58).
static asio::strand<asio::thread_pool::executor_type>& ws_detached_strand() {
    static auto strand = asio::make_strand(ws_handler_pool().get_executor());
    return strand;
}



// EVERY CARD THAT COULD RUN IT IS TRAINING. A card designated to a training
// job starts nothing new for other jobs until the job ends, which is minutes
// away. Work accepted now would sit in the pool for all of that: refused
// instead, as capacity, so the bot sends it to another burrow. (A job never
// waits behind training after it has been accepted.) Asked wherever a job
// comes in: a claim, a pushed submit. Not of tag jobs, which run beside
// training, nor of training jobs. Returns the refusal, or nothing.
//
// The capability is the one THIS job needs: a family names its lane more than
// one way ("sdxl", "sdxl_hires") and not every card holds both, so asking for
// all of them refused plain work that a free card could run.
// The capability a job's work is counted under and the model it names: THE one answer, for the
// training hold and for the test that any lane may run it. None for work of no capability here
// (a tag job, which runs on the card's tagger; a training job, which has its own tests).
struct JobCapability {
    std::optional<foxburrow::Capability> capability;
    std::string model;
};
JobCapability job_capability(const foxburrow::Job& job) {
    if (job.kind() == foxburrow::JobKind::Train || job.sched_class() == foxburrow::SchedulingClass::Tag)
        return {};
    std::optional<foxburrow::Capability> capability;
    std::string model;
    if (const auto* generate = dynamic_cast<const foxburrow::GenerateJob*>(&job)) {
        capability = foxburrow::Capability::of(generate->family());
        model = generate->params().model;
        if (generate->params().wants_hires()) {
            const auto hires = foxburrow::Capability::hires_of(generate->family());
            const auto* traits = foxburrow::FamilyRegistry::instance().find(generate->family());
            if (traits && std::find(traits->capabilities.begin(), traits->capabilities.end(), hires)
                    != traits->capabilities.end()) capability = hires;
        }
    } else if (job.kind() == foxburrow::JobKind::Upscale) {
        capability = foxburrow::kCapUpscale;
        model = job.primary_model().label;
    } else if (job.kind() == foxburrow::JobKind::Bgremove) {
        capability = foxburrow::kCapBgRemove;
        model = job.primary_model().label;
    } else if (job.kind() == foxburrow::JobKind::Embed) {
        capability = foxburrow::kCapEmbed;
        model = job.primary_model().label;
    }
    return {capability, std::move(model)};
}

// NO LANE OF THIS BURROW MAY RUN IT: its cards' rules deny the family (deny_capabilities, the op
// rules) or none holds it. Structural: refused at intake as work this burrow never takes, so the bot
// sends it elsewhere. (Accepted, it failed at its first stage: "lane N denies op ...".)
std::string refused_no_lane(const Dispatcher& dispatcher, const foxburrow::Job& job) {
    const auto needs = job_capability(job);
    if (!needs.capability || dispatcher.capability_runnable(*needs.capability)) return {};
    return "no card on this burrow is allowed '" + foxburrow::wire_key(*needs.capability) + "'";
}

std::string refused_for_training(const Dispatcher& dispatcher, const foxburrow::Job& job) {
    const auto [capability, model] = job_capability(job);
    // (work of no capability, a kind none of the above, is held by no training)
    if (!capability || !dispatcher.held_by_training(*capability, model, job.pinned_gpu())) return {};
    return "every card of this burrow that can run '" + foxburrow::wire_key(*capability) + "' is training a LoRA";
}

// Centralised submit path. Builds a Job from (kind, params, image_bytes),
// inserts into JobStore, registers the WS session as the submitter so the
// eventual result_ready lands point-to-point for every job type. Errors return
// early with a `submit_error` frame; success emits `submitted`.
void ws_handle_submit(WSSession& session,
                      Dispatcher& dispatcher,
                      const std::string& req_id,
                      const std::string& kind_str,
                      const nlohmann::json& params,
                      foxburrow::EncodedImageBytes image_bytes)
{
    auto err = [&](RefusalCode code, const std::string& msg) {
        // Same reason-logging as the claim path's err(): a submit refusal
        // left no trace in the daemon log at all.
        {
            static std::mutex lim_mu;
            static std::array<std::uint64_t, kRefusalCodeWords.size()> lim_n{};
            std::uint64_t k = 0;
            { std::lock_guard<std::mutex> lk(lim_mu); k = lim_n[static_cast<std::size_t>(code)]++; }
            if (k < 32 || (k & 0x3Fu) == 0)
                spdlog::warn("[submit] REFUSED code={} — {} (occurrence {})",
                             to_wire(code), msg, k + 1);
        }
        nlohmann::json e;
        e["type"]    = "submit_error";
        e["req_id"]  = req_id;
        e["code"]    = std::string(to_wire(code));
        e["message"] = msg;
        session.push_json(e);
    };

    const auto q = json_object_to_query_map(params);
    const std::string id_stem =
        "ws-" + std::to_string(::getpid()) + "-" +
        std::to_string(std::chrono::steady_clock::now()
                       .time_since_epoch().count());

    std::shared_ptr<foxburrow::Job> job;
    try {
        if (kind_str == "tag") {
            if (image_bytes.empty()) return err(RefusalCode::MissingPayload, "tag: expected binary attachment");
            // No tagger to run it here right now (its card's training job has
            // taken it): refused at once as a capacity miss, so the bot asks
            // the next burrow in the time of a round trip. Never accepted and
            // left waiting.
            if (!dispatcher.tagging_available())
                return err(RefusalCode::WontFit, "tag: no tagger is available on this burrow right now");
            const auto model = dispatcher.resolve_tagger_name(get_or<std::string>(q, "model", ""));
            job = std::make_shared<foxburrow::TagJob>(
                id_stem + "-tag",
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown, foxburrow::ModelSubkind::Tagger, model},
                std::move(image_bytes), get_or<float>(q, "threshold", 0.2f),
                std::max(1, get_or<int>(q, "top_k", 250)));
        } else if (kind_str == "upscale") {
            if (image_bytes.empty())
                return err(RefusalCode::MissingPayload, "upscale: expected binary attachment");
            std::string upscaler = get_or<std::string>(q, "upscaler", "");
            if (auto why = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::Upscaler, "upscaler", upscaler))
                return err(why->code, why->text);
            job = std::make_shared<foxburrow::UpscaleJob>(
                id_stem + "-upscale",
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                    foxburrow::ModelSubkind::Upscaler,
                    upscaler},
                std::move(image_bytes),
                parse_tile_size(q),
                std::max(0, get_or<int>(q, "tile_pad", 10)),
                std::max(0, get_or<int>(q, "tile_batch", 0)));
        } else if (kind_str == "bgremove") {
            if (image_bytes.empty())
                return err(RefusalCode::MissingPayload, "bgremove: expected binary attachment");
            std::string remover = get_or<std::string>(q, "model", "");
            if (auto why = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::BgRemover,
                                             "background remover", remover))
                return err(why->code, why->text);
            job = std::make_shared<foxburrow::BgremoveJob>(
                id_stem + "-bgremove",
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                    foxburrow::ModelSubkind::Bgremover,
                    remover},
                std::move(image_bytes),
                get_or<std::string>(q, "format", "rgba"));
        } else if (kind_str == "embed") {
            RefusalCode code{};
            std::string message;
            job = make_embed_job(dispatcher.registry(), id_stem + "-embed", q, std::move(image_bytes), code, message);
            if (!job) return err(code, message);
        } else if (kind_str == "generate" || kind_str == "img2img") {
            // parse_generate_query fills the full canonical GenerateParams;
            // submit it directly (no lossy field-by-field copy).
            auto p = parse_generate_query(q);
            q.accept("cold_ok");   // a claim's: consulted only where a cold checkpoint may be refused
            // The bot writes denoising_strength on every video request, and one
            // without an input image is a `generate`: there it has nothing to act on.
            q.accept("denoising_strength");
            if (kind_str == "img2img") {
                if (image_bytes.empty())
                    return err(RefusalCode::MissingPayload,
                               "img2img: expected binary attachment with init image");
                p.init_image = std::move(image_bytes);
                p.denoising_strength =
                    get_or<float>(q, "denoising_strength", 0.75f);
            }
            // Enhance + latent/empty upscaler is unrunnable — reject here, now
            // that init_image/init_mask are populated (they are not inside
            // parse_generate_query).
            // (Intake checks them: validate_models_ready, with the family of the model the job runs, in
            // the session's namespace.)
            // Reject work for unhashed/unknown models before queuing.
            p.ns = session.ns();
            if (auto why = validate_models_ready(dispatcher, p)) {
                return err(why->code, why->text);
            }
            foxburrow::ModelFamily family =
                foxburrow::ModelFamily::SDXL;
            if (auto entry = dispatcher.registry()
                .find_checkpoint(p.model)) {
                family = family_of(entry->kind);
            }
            // Z-Image hires = single-pass generate at the upscaled target
            // resolution (hires_upscale scales the dims in the Z-Image
            // decomposer). No separate hires denoise pass exists, so the
            // pass-only params hires_steps / hires_upscaler are ignored.
            job = std::make_shared<foxburrow::GenerateJob>(
                id_stem + "-gen",
                family, std::move(p));
        }
    } catch (const std::exception& e) {
        return err(RefusalCode::BadParams, e.what());
    }
    if (auto it = q.find("gpu"); job && it != q.end()) {
        const int lane = get_or<int>(q, "gpu", -1);
        if (lane < 0 || lane >= static_cast<int>(foxburrow::Gpus::instance().lane_count()))
            return err(RefusalCode::BadParams, "gpu lane is out of range");
        job->set_pinned_gpu(lane);
    }
    // (a training request's params are nested objects, read as JSON: train_dataset.cpp checks its own)
    if (job && kind_str != "train")
        if (const auto refusal = unread_params_refusal(q, kind_str); !refusal.empty())
            return err(RefusalCode::BadParams, refusal);
    if (!job) {
        return err(RefusalCode::UnknownKind, "unrecognized submit kind: " + kind_str);
    }

    const std::string admit_kind =
        (kind_str == "img2img") ? "generate" : kind_str;

    // Capacity hard reject — never ACCEPT a generate whose output resolution
    // exceeds what the biggest capable GPU here can host. Gate on PIXELS vs the
    // honest, pinned-aware per-card pixel limit (the SAME metric the bot routes
    // on) — NOT expected_vram_cost, which is the pessimistic activation seed the
    // runtime clamps and would falsely reject jobs that actually fit. Reject
    // "wont_fit" so the bot re-routes to a burrow with a bigger GPU.
    if (admit_kind == "generate") {
        const auto pl = dispatcher.pixel_limits();
        double up = 1.0; long w = 0, h = 0;
        try {   // a malformed numeric here was swallowed by the frame catch-all: no reply at all
            up = std::max(1.0, static_cast<double>(get_or<float>(q, "hires_upscale", 1.0f)));
            std::tie(w, h) = priced_generate_size(q, dispatcher);
        } catch (const std::exception& e) {
            return err(RefusalCode::BadParams, e.what());
        }
        const std::size_t want_px = (w > 0 && h > 0)
            ? static_cast<std::size_t>(w) * static_cast<std::size_t>(h) : 0;
        const std::size_t limit = (up > 1.0) ? pl.generate_hires_pixels
                                             : pl.generate_pixels;
        if (limit > 0 && want_px > limit) {
            // STRUCTURAL: no waiting or eviction changes a pixel ceiling. A
            // B5-aware bot excludes this burrow for the job's lifetime and
            // terminalizes honestly if every burrow says it; an older bot
            // never offers such a job here at all (it pre-filters on the same
            // advertised limit), so the new code is dormant against it.
            err(RefusalCode::WontFitForever,
                "requested " + std::to_string(want_px) + " px exceeds the "
                "largest GPU's " + std::to_string(limit) + " px generate limit "
                "— route to a burrow with a bigger GPU");
            return;
        }
    }

    // The per-lane budget admission gate that used to run here (idle + resident/cold
    // overprovision, hard-reject on a full lane) was DELETED with the pull/claim
    // redesign — the burrow drives placement now, so this path just enqueues and the
    // lane keys it minted became dead computation. Removed.
    read_scheduling_fields(q, *job, foxburrow::ServiceTier::Premium);
    // (Job::priority: first at the next stage boundary)
    job->set_priority(is_priority_request(q));
    if (const auto never = refused_no_lane(dispatcher, *job); !never.empty())
        return err(RefusalCode::WontFitForever, never);
    if (const auto held = refused_for_training(dispatcher, *job); !held.empty())
        return err(RefusalCode::WontFit, held);
    const std::string id = job->id();
    std::unique_lock<std::mutex> admission;
    try {
        admission = foxburrow::WorkQueue::instance().acquire_admission();
    } catch (const foxburrow::QueueUnavailable& e) {
        return err(RefusalCode::WontFit, e.what());
    }
    std::lock_guard delivery_lock(job_delivery_mutex(id));
    try {
        foxburrow::WorkQueue::instance().submit(job);
    } catch (const std::exception& e) {
        return err(RefusalCode::WontFit, std::string("queue admission failed: ") + e.what());
    }
    // The per-id delivery lock prevents the asynchronous submitted/terminal
    // callbacks from overtaking this ownership install.
    outbox_clear(id);
    WSManager::get().register_submitter(
        id,
        std::const_pointer_cast<WSSession>(session.shared_from_this()),
        req_id);
    admission.unlock();

    nlohmann::json ok;
    ok["type"]          = "submitted";
    ok["req_id"]        = req_id;
    ok["job_id"]        = id;
    ok["kind"]          = kind_str;
    ok["submitted_at"]  = nlohmann::json(nullptr);
    session.push_json(ok);
}

// ---- The claim handler (ws_handle_claim, below) ------------------------------
// Entered by the `claim` verb (bot -> burrow), off the session's frame order (plan 5.5 §2). The bot is the
// single assignment authority: the daemon runs no push lane-admission gate, only its own refusals (readiness,
// room, the per-family ceiling), then registers the submitter for point-to-point result delivery and submits
// to the WorkQueue. `attempt_epoch` is the fencing token: the claim fence (g_claim_accepted / g_claim_floor)
// runs no attempt at or below what it holds, so the same job never runs twice across a reclaim, and a claim
// its client cancelled is refused. Every kind, with or without a binary part, comes here.
// The LoRAs a training job here has saved, announced again, all of them, in
// order (`train_checkpoint` frames): to a bot that claims the job a second
// time (it restarted, or lost its connection) and was away when some of them
// were announced. The bot knows each by its hash and takes those it lacks.
//
// A run that is continued from the state it saved before this burrow was
// restarted knows what it had saved by then from the list kept beside that
// state (saved.json): what is still here of it is said again too, the LoRA
// written as the burrow went down included.
//
// Nothing is said of a job that is not a training job of this burrow.
void announce_saved_loras(const std::string& id) {
    const auto live = std::dynamic_pointer_cast<foxburrow::TrainJob>(
        foxburrow::WorkQueue::instance().get_job(id));
    if (!live) return;
    // (An attempt that failed or was cancelled is over and is not what a
    // claim takes up: nothing of it is said again. A finished one's is.)
    const auto job_state = live->state();
    if (job_state == foxburrow::JobState::Failed || job_state == foxburrow::JobState::Cancelled) return;
    std::vector<foxburrow::TrainRun::Saved> before;
    const auto* dispatcher = foxburrow::dispatcher_for_generate();
    // (Only when the job really goes on from that state. One that starts
    // from a LoRA at a later step has `resume_step` too, and the list beside
    // an older state here is then of another line of the run: its epochs are
    // not this one's.)
    if (live->resume_step() > 0 && !live->train().resume_job.empty()) {
        // (the list beside the state that is gone on from: the job that state
        // is of, which a claim may name apart from its own id)
        for (auto& entry : foxburrow::read_train_saved(live->train().resume_job)) {
            if (entry.step <= live->resume_step() && entry.tag != "paused" && dispatcher
                && !dispatcher->registry().private_lora_files(entry.sha256, foxburrow::Viewer::of(live->train().ns)).empty())
                before.push_back(std::move(entry));
        }
    }
    std::vector<foxburrow::TrainRun::Saved> saved;
    {
        std::lock_guard lock(live->run()->mu);
        auto& known = live->run()->saved;
        for (auto& entry : before) {
            const bool have = std::any_of(known.begin(), known.end(),
                [&](const auto& one) { return one.tag == entry.tag; });
            if (!have) known.push_back(std::move(entry));
        }
        std::stable_sort(known.begin(), known.end(),
            [](const auto& a, const auto& b) { return a.step < b.step; });
        saved = known;
    }
    for (const auto& entry : saved) {
        foxburrow::TrainCheckpoint checkpoint;
        checkpoint.job_id = id;
        checkpoint.attempt_id = live->attempt_id();
        checkpoint.tag = entry.tag;
        checkpoint.epoch = entry.epoch;
        checkpoint.step = entry.step;
        checkpoint.sha256 = entry.sha256;
        checkpoint.bytes = entry.bytes;
        foxburrow::publish_train_checkpoint(checkpoint);
    }
}

void ws_handle_claim(WSSession& session,
                     Dispatcher& dispatcher,
                     const std::string& req_id,
                     const std::string& bot_job_id,
                     const std::string& kind_str,
                     const nlohmann::json& params,
                     foxburrow::Epoch attempt_epoch,
                     foxburrow::EncodedImageBytes image_bytes,
                     ClaimClock clock)
{
    // EVERY ANSWER CARRIES ITS TIMING (plan 5.5 §1): from the frame's arrival to the start of its handling
    // (queued_ms) and the handling itself (handled_ms). Nothing measured either before, on either side.
    const auto started = std::chrono::steady_clock::now();
    const auto ms = [](std::chrono::steady_clock::duration d) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
    };
    const auto queued_ms = ms(started - clock.arrived);
    const auto past_deadline = [&] {
        return clock.reply_within && std::chrono::steady_clock::now() - clock.arrived >= *clock.reply_within;
    };
    const auto reply = [&](nlohmann::json& frame) {
        const auto now = std::chrono::steady_clock::now();
        frame["queued_ms"] = queued_ms;
        frame["handled_ms"] = ms(now - started);
        // (an answer that leaves after the client stopped waiting: its client has given the attempt up and
        // cancels it; the line says where the time went)
        if (clock.reply_within && now - clock.arrived >= *clock.reply_within && frame.value("code", "") != to_wire(RefusalCode::Expired))
            spdlog::warn("[claim] answered after its deadline job={} attempt={}.{} answer={} queued_ms={} "
                         "handled_ms={} deadline_ms={}", frame.value("job_id", bot_job_id), attempt_epoch.gen,
                         attempt_epoch.seq, frame.value("code", frame.value("type", std::string{})), queued_ms,
                         ms(now - started), clock.reply_within->count());
        session.push_json(frame);
    };
    auto err = [&](RefusalCode code, const std::string& msg,
                   int retry_after_ms = 0, const std::string& state = {}) {
        // THE REASON, IN THE LOG. This lambda pushed the code and message to
        // the bot and wrote nothing here, so a wont_fit refusal appeared in
        // the daemon's own log ONLY as the 9-card inventory dump below —
        // 360 lines that never say which of the three wont_fit gates fired
        // (broker px-fit, flat burrow cap, per-family cap) or the numbers it
        // fired on. maltose logged 2,970 such refusals in three days, up to
        // one every nine seconds, and not one carried its reason. Rate-
        // limited per code so a refusal storm cannot become a log storm.
        {
            static std::mutex lim_mu;
            static std::array<std::uint64_t, kRefusalCodeWords.size()> lim_n{};
            std::uint64_t k = 0;
            { std::lock_guard<std::mutex> lk(lim_mu); k = lim_n[static_cast<std::size_t>(code)]++; }
            if (k < 32 || (k & 0x3Fu) == 0)
                spdlog::warn("[claim] REFUSED code={} retry_after_ms={} — {} "
                             "(occurrence {})",
                             to_wire(code), retry_after_ms, msg, k + 1);
        }
        nlohmann::json e;
        e["type"]    = "claim_error";
        e["req_id"]  = req_id;
        e["code"]    = std::string(to_wire(code));
        e["message"] = msg;
        // cold_model only: the state of the read the refusal registered under
        // the job — "loading" = started, "queued" = behind the lane's accepted
        // preps, the hint ack's own vocabulary — so the refusal is an ANSWER
        // the bot's cold hold records at once, not an ask it must wait a frame
        // for. Additive; bots that predate the field ignore it.
        if (!state.empty()) e["state"] = state;
        // The refusal ETA (plan §5.6): when present, the bot sizes its backoff
        // and per-burrow cooldown from it instead of a flat default. Bots that
        // predate the field ignore it.
        if (retry_after_ms > 0) e["retry_after_ms"] = retry_after_ms;
        // THE INVENTORY (owner-requested): every capacity refusal prints what
        // each candidate card is actually holding, so the refusal's cause is
        // in the log next to the refusal. Rate-limited per device inside.
        if (capacity_refusal(code) && foxburrow::Gpus::initialised()) {
            const auto n = foxburrow::Gpus::instance().card_count();
            const std::string word(to_wire(code));
            for (std::size_t d = 0; d < n; ++d)
                foxburrow::log_vram_inventory(static_cast<int>(d), word.c_str());
        }
        reply(e);
    };

    const auto q = json_object_to_query_map(params);
    const std::string id_stem =
        "ws-" + std::to_string(::getpid()) + "-" +
        std::to_string(std::chrono::steady_clock::now()
                       .time_since_epoch().count());

    // Resolve the daemon job id to the bot's STABLE job_id when provided, so
    // result delivery, cancel, and the epoch fence all correlate across a
    // reclaim; fall back to a fresh local id for an id-less claim.
    const std::string job_id = bot_job_id.empty() ? (id_stem + "-gen") : bot_job_id;

    // PAST ITS DEADLINE: the client has stopped waiting and cancels the attempt, so nothing is started or
    // committed for it (asked at the start, before a job already here is taken up, and at the commit). Only
    // a narrowing: the client's timer is not this clock, and its cancel stays the guarantee.
    const auto refuse_expired = [&] {
        const auto now = std::chrono::steady_clock::now();
        spdlog::warn("[claim] expired job={} attempt={}.{} queued_ms={} handled_ms={} deadline_ms={}", job_id,
                     attempt_epoch.gen, attempt_epoch.seq, queued_ms, ms(now - started),
                     clock.reply_within ? clock.reply_within->count() : 0);
        nlohmann::json e{{"type", "claim_error"}, {"req_id", req_id}, {"code", std::string(to_wire(RefusalCode::Expired))}, {"job_id", job_id},
                         {"message", "the claim reached its reply_within_ms deadline before it was accepted"}};
        reply(e);
    };

    // THE EPOCH FENCE (burrow-local): a claim is run only when its epoch is above the highest the fence holds
    // for the job; otherwise it is refused as superseded. A stale retransmit, a claim superseded by a newer
    // one, or one its client cancelled (the floor) never runs. Asked three times: before anything else, when
    // taking up a job already here, and at the commit; the later two find a claim of the job accepted, or a
    // cancel's floor raised, while this one was read. The fence that refuses it (none: the claim may run) is
    // read under g_claim_fence_mu, and the refusal sent once that lock is let go.
    enum class FenceCheck { Precheck, TakeUp, Commit };
    const auto fenced_above = [&]() -> std::optional<foxburrow::Epoch> {
        std::lock_guard<std::mutex> lk(g_claim_fence_mu);
        const auto fenced = highest_claim_epoch_locked(job_id);
        if (!fenced || attempt_epoch > *fenced) return std::nullopt;
        return fenced;
    };
    const auto refuse_superseded = [&](foxburrow::Epoch fenced, FenceCheck at) {
        static std::atomic<std::uint64_t> refusals{0};
        const auto k = refusals.fetch_add(1, std::memory_order_relaxed);
        if (k < 32 || (k & 0x3Fu) == 0)
            spdlog::warn("[claim] REFUSED code=superseded job={} attempt={}.{} fence={}.{} at={} (occurrence {})",
                         job_id, attempt_epoch.gen, attempt_epoch.seq, fenced.gen, fenced.seq,
                         at == FenceCheck::Precheck ? "precheck" : at == FenceCheck::TakeUp ? "take-up" : "commit",
                         k + 1);
        nlohmann::json e{{"type", "claim_error"}, {"req_id", req_id}, {"code", std::string(to_wire(RefusalCode::Superseded))}, {"job_id", job_id},
                         {"message", "claim attempt_epoch is not above the highest epoch accepted or fenced here"}};
        reply(e);
    };

    if (past_deadline()) return refuse_expired();
    if (!bot_job_id.empty()) {
        // (the fence is COMMITTED only at the accept point, past every refusal: committed here, a refused
        // claim would fence its own epoch forever with no job to end it, and the bot's re-offer at the same
        // epoch would be refused)
        if (const auto fenced = fenced_above()) return refuse_superseded(*fenced, FenceCheck::Precheck);
    }

    // A JOB THIS BURROW ALREADY HAS, running or finished with its result
    // still held, is taken up here, before anything of the claim is looked
    // at: the claim is its bot finding it again after a restart or a lost
    // connection. The job stays as it is (or its result is said again), its
    // reports are pointed at this session, and nothing that is asked of new
    // work is asked: not its payload, not whether its model is ready or in
    // host memory now, not whether there is room (it has its room, or needs
    // none). Asked later, any of those could refuse the collection of a
    // result that costs nothing to hand over, until the result expired.
    //
    // Asked with the admission lease held; true when the claim has been
    // answered (taken up, or refused as superseded or expired). Asked twice: here, and
    // again where a claim for new work takes the lease, since another claim
    // for the same id may have been accepted while this one was being read
    // (its job would then be counted against the room it occupies itself).
    const auto take_up_existing = [&]() -> bool {
        // (Event delivery for this id waits on this lock: the frames below
        // reach the session in the order they are made here, after the
        // submitter and the fence are in place.)
        std::lock_guard delivery_lock(job_delivery_mutex(job_id));
        // (two claims for one job: the second to get here is superseded)
        if (const auto fenced = fenced_above()) { refuse_superseded(*fenced, FenceCheck::TakeUp); return true; }
        if (past_deadline()) { refuse_expired(); return true; }
        // What a training run saved is said before its result is: a bot that
        // was away for the run's end takes the epochs first, then the result.
        if (kind_str == "train") announce_saved_loras(job_id);
        auto taken = foxburrow::WorkQueue::Reclaimed::Nothing;
        try {
            taken = foxburrow::WorkQueue::instance().reclaim(job_id);
        } catch (const foxburrow::QueueUnavailable& e) {
            err(RefusalCode::WontFit, e.what());
            return true;
        }
        if (taken == foxburrow::WorkQueue::Reclaimed::Nothing) return false;
        outbox_clear(job_id);
        WSManager::get().register_submitter(
            job_id,
            std::const_pointer_cast<WSSession>(session.shared_from_this()),
            req_id, attempt_epoch);
        {
            std::lock_guard<std::mutex> lk(g_claim_fence_mu);
            accept_claim_locked(job_id, attempt_epoch, session.ns(), session.supports_result_rest());
        }
        nlohmann::json ok;
        ok["type"]          = "claim_ok";
        ok["req_id"]        = req_id;
        ok["job_id"]        = job_id;
        ok["kind"]          = kind_str;
        ok["phase"]         = "accepted";
        ok["attempt_epoch"] = nlohmann::json{{"gen", attempt_epoch.gen},
                                             {"seq", attempt_epoch.seq}};
        reply(ok);
        return true;
    };
    if (!bot_job_id.empty()) {
        std::unique_lock<std::mutex> admission;
        try {
            admission = foxburrow::WorkQueue::instance().acquire_admission();
        } catch (const foxburrow::QueueUnavailable& e) {
            return err(RefusalCode::WontFit, e.what());
        }
        if (take_up_existing()) return;
    }

    std::shared_ptr<foxburrow::Job> job;
    // Set by the SDXL claim-time host-cache gate: a readiness hint may be
    // registered under this job id here, and it is withdrawn at the ACCEPT
    // point (past every refusal), never at the probe.
    bool hint_burrow_taking_job = false;
    try {
        if (kind_str == "tag") {
            if (image_bytes.empty())
                return err(RefusalCode::MissingPayload, "tag: expected binary attachment");
            // (as on submit: no tagger here right now is a capacity miss,
            // answered at once)
            if (!dispatcher.tagging_available())
                return err(RefusalCode::WontFit, "tag: no tagger is available on this burrow right now");
            job = std::make_shared<foxburrow::TagJob>(
                job_id,
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                    foxburrow::ModelSubkind::Tagger,
                    dispatcher.resolve_tagger_name(get_or<std::string>(q, "model", ""))},
                std::move(image_bytes), get_or<float>(q, "threshold", 0.2f),
                std::max(1, get_or<int>(q, "top_k", 250)));
        } else if (kind_str == "upscale") {
            if (image_bytes.empty())
                return err(RefusalCode::MissingPayload, "upscale: expected binary attachment");
            std::string upscaler = get_or<std::string>(q, "upscaler", "");
            if (auto why = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::Upscaler, "upscaler", upscaler))
                return err(why->code, why->text);
            job = std::make_shared<foxburrow::UpscaleJob>(
                job_id,
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                    foxburrow::ModelSubkind::Upscaler,
                    upscaler},
                std::move(image_bytes),
                parse_tile_size(q),
                std::max(0, get_or<int>(q, "tile_pad", 10)),
                std::max(0, get_or<int>(q, "tile_batch", 0)));
        } else if (kind_str == "bgremove") {
            if (image_bytes.empty())
                return err(RefusalCode::MissingPayload, "bgremove: expected binary attachment");
            std::string remover = get_or<std::string>(q, "model", "");
            if (auto why = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::BgRemover,
                                             "background remover", remover))
                return err(why->code, why->text);
            job = std::make_shared<foxburrow::BgremoveJob>(
                job_id,
                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                    foxburrow::ModelSubkind::Bgremover,
                    remover},
                std::move(image_bytes),
                get_or<std::string>(q, "format", "rgba"));
        } else if (kind_str == "embed") {
            RefusalCode code{};
            std::string message;
            job = make_embed_job(dispatcher.registry(), job_id, q, std::move(image_bytes), code, message);
            if (!job) return err(code, message);
        } else if (kind_str == "generate" || kind_str == "img2img") {
            auto p = parse_generate_query(q);
            q.accept("cold_ok");   // a claim's: consulted only where a cold checkpoint may be refused
            // The bot writes denoising_strength on every video request, and one
            // without an input image is a `generate`: there it has nothing to act on.
            q.accept("denoising_strength");
            if (kind_str == "img2img") {
                if (image_bytes.empty())
                    return err(RefusalCode::MissingPayload,
                               "img2img: expected binary attachment with init image");
                p.init_image = std::move(image_bytes);
                p.denoising_strength =
                    get_or<float>(q, "denoising_strength", 0.75f);
            }
            // Every key a generate takes has been read by here: refused now,
            // before the gates below can answer cold_model and start a read for
            // a request that will be refused anyway.
            if (const auto refusal = unread_params_refusal(q, kind_str); !refusal.empty())
                return err(RefusalCode::BadParams, refusal);
            // See the sibling WS submitter: init_image/init_mask are only
            // populated here, not inside parse_generate_query. Family is
            // resolved BEFORE the enhance check — that rule is SDXL-specific.
            // (Intake first: it writes the default model into a request that named none, and the
            // family is that model's. In the session's namespace.)
            p.ns = session.ns();
            if (auto why = validate_models_ready(dispatcher, p))
                return err(why->code, why->text);
            foxburrow::ModelFamily family = foxburrow::ModelFamily::SDXL;
            if (auto entry = dispatcher.registry().find_checkpoint(p.model))
                family = family_of(entry->kind);
            // CLAIM-TIME HOST-CACHE GATE (owner directive 3: a job must NEVER
            // occupy a GPU — or a slot, an accept pin, a fence — waiting on a
            // checkpoint disk read). SDXL only: it is the one family whose bag
            // is a host-only master with a probe that costs two stats.
            //
            //   Warm            -> accept; the job HOLDS the bag from here to terminal.
            //   Cold / Loading  -> if the bot said cold_ok=false: refuse with the
            //                      ETA measured on THIS host and register the read
            //                      as a HINT under the job id (a job-origin read on
            //                      the cpu_load lane: prep-class permit, cancellable
            //                      by the bot, refreshed by its re-hints, counted as
            //                      drain demand). The bot holds the job in its queue
            //                      and re-offers when warm_models flips — or finishes
            //                      it on a burrow that is already warm first.
            //                      cold_ok absent/true (an older bot, or the bot's
            //                      force backstop): accept and prep as before.
            //   HostFull        -> ACCEPT (owner ruling 2026-09-03: a burrow never
            //                      refuses a claim it is structurally capable of).
            //                      The prep's own read drives evict_to_fit_, which
            //                      takes victims in the bot's cache-map order
            //                      (unwanted first, then least-wanted) and
            //                      over-budgets by at most this job's own bag when
            //                      everything left is held. Logged, so the pressure
            //                      stays visible — the bot relieves it with its map
            //                      and its dispatch, never by being refused.
            //   FailedRecently  -> accept: the prep fails with the REAL error and
            //                      the bot terminalizes through the class map,
            //                      instead of an ETA loop hiding a broken file.
            //
            // All refusals precede the fence commit and the accept gate by
            // construction, so nothing is poisoned and nothing is held.
            std::shared_ptr<foxburrow::ModelBase> held_master;
            if (family == foxburrow::ModelFamily::SDXL) {
                if (auto entry = dispatcher.registry().find_checkpoint(p.model)) {
                    const bool cold_ok = get_or<bool>(q, "cold_ok", true);
                    // A single-permit loader gate runs no hint reads at all
                    // (SchedulerDriver::try_begin_warm: never the gate's last
                    // permit), so refusing cold there would hold the job for a
                    // read that never starts; such a burrow does not advertise
                    // cold_model/hint either (welcome.features below).
                    const bool refuse_cold = !cold_ok && dispatcher.cold_claim_refuse()
                        && foxburrow::model_loader_gate().permits() >= 2;
                    auto& warmer = dispatcher.host_warmer();
                    auto pr = warmer.probe_sdxl(*entry, /*kick=*/false);
                    using PK = foxburrow::HostWarmer::ProbeKind;
                    // The hint registered for this job on this burrow (the
                    // bot's, or one a refused claim below registered) is
                    // dropped at the ACCEPT point — after every gate below has
                    // passed — not here: a claim that probes Warm can still be
                    // refused by feasibility, the capacity backstop or the
                    // per-family ceiling, and a hint cancelled ahead of such a
                    // refusal left the bot believing it live (no drain demand
                    // here until its lease/3 refresh re-registered it).
                    hint_burrow_taking_job = true;
                    auto note_host_full = [&]() {      // never refuses — logs only
                        spdlog::warn("[claim] job {} host_full: pool cannot admit '{}' ({} MiB) "
                                     "beside the masters live jobs hold — ACCEPTING; the prep's "
                                     "read evicts in the bot's cache-map order and the insert "
                                     "over-budgets by this job's own bag",
                                     job_id, p.model, entry->size_bytes >> 20);
                    };
                    switch (pr.kind) {
                        case PK::Warm:
                            held_master = std::move(pr.master);
                            break;
                        case PK::Cold:
                        case PK::Loading:
                            if (refuse_cold) {
                                // A HINT under the job id, not a bare kick: a bare kick
                                // was uncancellable (cancel_hint matches hints by id),
                                // so across passes one job could leave several burrows
                                // reading a file it never ran on. As a hint the bot's
                                // cancel reaches the queued read, its re-hints refresh
                                // the lease, and it counts as drain demand exactly like
                                // a bot-sent hint.
                                const auto hk = warmer.set_hint(
                                    job_id, entry->name, foxburrow::HostWarmer::kClaimHintTtlMs);
                                if (hk.state == "warm") {
                                    // Landed between the probe and the hint: take it.
                                    auto pr2 = warmer.probe_sdxl(*entry, /*kick=*/false);
                                    if (pr2.kind == PK::Warm) { held_master = std::move(pr2.master); break; }
                                }
                                // The hint's own probe can answer what the first one
                                // did not (a peer's reservation landed in between): a
                                // read that CANNOT start here. A cold_model refusal
                                // would tell the bot to wait on it and cool the pair
                                // for an ETA nothing will meet — the WARMER's read
                                // cannot begin, and no eviction order changes that.
                                // So host_full is ACCEPTED: the accepted job's own
                                // prep reads it and the pool makes room for that bag
                                // (evict_to_fit_, bot's map order). A recent failure
                                // is accepted too, so the prep fails with the real
                                // error class.
                                if (hk.state == "host_full") { note_host_full(); break; }
                                if (hk.state == "failed") break;
                                const int eta = hk.eta_ms > 0 ? hk.eta_ms : pr.eta_ms;
                                spdlog::info("[claim] job {} refused cold_model: '{}' not in host RAM "
                                             "(hint {}, eta {} ms)", job_id, p.model, hk.state, eta);
                                // The registered hint's read is now loading/pending:
                                // advertise it in the next frame, as the WS hint
                                // handler does, instead of at the heartbeat — the
                                // bot skips a burrow whose frame shows the read.
                                dispatcher.fire_status_dirty();
                                return err(RefusalCode::ColdModel,
                                    "checkpoint '" + p.model + "' is not in host RAM on this burrow ("
                                    + (pr.kind == PK::Loading ? "read in flight" : "read " + hk.state)
                                    + "); re-offer when warm",
                                    eta, hk.state);
                            }
                            break;
                        case PK::HostFull:
                            note_host_full();
                            break;
                        case PK::FailedRecently:
                        case PK::Unsupported:
                            break;
                    }
                }
            }
            // (Retention heat is recorded just before accept_gate().accept()
            // below — past EVERY refusal, not only the cold-model gate here;
            // round-6 audit.)
            job = std::make_shared<foxburrow::GenerateJob>(
                job_id, family, std::move(p));
            if (held_master) job->add_hold(std::move(held_master));
        } else if (kind_str == "train") {
            // LoRA training. The claim lists its pictures (dataset.images),
            // which were sent beforehand over this connection, each by its
            // hash; the list fixes the buckets and the whole step schedule
            // here, so the job's stage graph and every plan know their shapes
            // before anything is decoded.
            foxburrow::TrainRequestKeys request_keys(params);
            auto train = foxburrow::parse_train_params(params);
            train.ns = session.ns();   // (its init LoRA and its saves are its namespace's)
            // SDXL trains against the UNet generation keeps resident, fp8
            // where [sdxl] fp8 promotes it. Anima's base is never fp8 here.
            if (!train.allow_fp8_base && train.family == foxburrow::ModelFamily::SDXL
                && foxburrow::runtime_tuning().sdxl.fp8_enabled)
                throw JobFailure(ErrorReason::RequestInvalid,
                    "invalid training request: this burrow keeps the SDXL base in fp8 "
                                         "and the request does not allow an fp8 base");
            // The job id names a directory; refuse one that is not a plain name.
            (void)foxburrow::train_job_directory(job_id);
            // (Each picture this claim lists is marked as in use as the list
            // is read, before the sweep below.)
            std::shared_ptr<foxburrow::TrainDataset> dataset;
            try {
                dataset = std::make_shared<foxburrow::TrainDataset>(
                    foxburrow::train_dataset_from_pictures(params["dataset"]["images"], train));
            } catch (const foxburrow::TrainPicturesMissing& e) {
                // Pictures that are not here (the claim came before they
                // did, or the sweep took them since the bot asked): the
                // bot sends them and claims again. Anything else the list
                // has wrong is the request's (bad_params, below).
                return err(RefusalCode::MissingPictures, e.what());
            }
            // (the keys this handler reads from the claim itself, for a job of any kind)
            request_keys.refuse_unread({"gpu", "priority", "tier", "queued_ms_ago", "urgency_budget_ms"});
            {
                const auto live = live_training();
                auto pictures = live.pictures;
                for (const auto& image : dataset->images) pictures.insert(image.sha256);
                const auto swept = foxburrow::sweep_train_data(
                    std::chrono::hours(foxburrow::training_tuning().retention_hours), live.jobs, pictures);
                if (swept) spdlog::info("[train] retention sweep removed {} file(s)", swept);
            }
            auto entry = dispatcher.registry().find_checkpoint(train.model);
            if (!entry) {
                dispatcher.registry().prioritize_known(train.model);
                return err(RefusalCode::ModelNotReady, "checkpoint '" + train.model
                    + "' is not available (unknown or not finished hashing)");
            }
            if (!foxburrow::sha256_is_requested(train.model_sha256, entry->sha256))
                return err(RefusalCode::ModelNotReady, "checkpoint '" + train.model + "' on this burrow is file "
                    + entry->sha256 + ", not the requested " + train.model_sha256);
            if (family_of(entry->kind) != train.family)
                return err(RefusalCode::BadParams, "checkpoint '" + train.model
                    + "' does not belong to the requested training family");
            const auto capability = foxburrow::Capability::train_of(train.family);
            const auto trainers = dispatcher.total_for_capability(capability, /*subtract_running=*/false);
            if (trainers == 0)
                // (named by the family's word and "_train", as the configuration
                // file's allow_capabilities would have it, whether or not the
                // family is one that can be trained on)
                return err(RefusalCode::WontFitForever, "no card on this burrow is allowed '"
                    + std::string(foxburrow::family_to_string(train.family)) + "_train'");
            std::size_t training = 0;
            for (const auto& other : foxburrow::WorkQueue::instance().list_jobs()) {
                const auto state = other->state();
                // (Not this job itself: a claim for a job that is still
                // running here is its bot finding it again, after a restart
                // or a lost connection. WorkQueue::submit keeps the running
                // job and the claim only points its reports at this session.)
                if (other->id() == job_id) continue;
                if (other->kind() == foxburrow::JobKind::Train && state != foxburrow::JobState::Done
                    && state != foxburrow::JobState::Failed && state != foxburrow::JobState::Cancelled)
                    ++training;
            }
            if (training >= trainers)
                return err(RefusalCode::WontFit, "every training card on this burrow already has a training job",
                           /*retry_after_ms=*/60000);
            // `resume`: the run's own committed state on this burrow is gone
            // on from when there is one, and the run starts from its
            // beginning (or from the LoRA the claim names) when there is not.
            // The bot does not know whether this burrow still has the state,
            // and is not to find out by being refused. The state is the
            // claimed job's own: a run is one queue id for its whole life.
            if (!train.resume_job.empty() && train.resume_job != job_id)
                return err(RefusalCode::BadParams, "invalid training request: resume.job is the claimed job's own id");
            std::int64_t resume_step = 0;
            if (!train.resume_job.empty()) {
                try { resume_step = foxburrow::train::read_train_state_step(train); }
                catch (const std::exception& e) {
                    spdlog::info("[train] job={} has nothing to continue ({}): starting from its beginning",
                                 job_id, e.what());
                    // (the list is the state's: of the job the state is of)
                    foxburrow::forget_train_saved(train.resume_job);
                    train.resume_job.clear();
                }
            }
            // Where the run begins. A committed state of it here comes first
            // (found above); without one, a request that says where it had
            // got to elsewhere (`start`) goes on from that step, from the
            // LoRA it names.
            //
            // (A state here that is OLDER than where the request says the run
            // had got to is not gone on from: the run went elsewhere after
            // this burrow last had it, and going back to that state would do
            // again, under the same names, the epochs done since.)
            if (!train.resume_job.empty() && !train.init_lora.empty() && train.start_step > resume_step) {
                spdlog::info("[train] job={} has a committed state at step {}, and the run had got to step {} "
                             "elsewhere: going on from the LoRA of that step", job_id, resume_step, train.start_step);
                foxburrow::forget_train_saved(train.resume_job);
                train.resume_job.clear();
                resume_step = 0;
            }
            if (!train.resume_job.empty()) {
                train.start_step = 0;
            } else if (train.start_step > 0) {
                if (train.init_lora.empty())
                    return err(RefusalCode::BadParams, "invalid training request: start.step needs the init_lora it goes on from");
                if (train.start_step >= static_cast<std::int64_t>(dataset->steps.size()))
                    return err(RefusalCode::BadParams, "invalid training request: start.step is at or beyond the run's last step");
                resume_step = train.start_step;
            }
            // A LoRA to continue must be here now: found missing only at
            // preparation, the job would fail after loading the base model.
            // (One the bot has just sent is Ready when its upload is answered: adopt_written.)
            if (!train.init_lora.empty() && train.resume_job.empty()
                && dispatcher.registry().private_lora_files(train.init_lora, foxburrow::Viewer::of(train.ns)).empty())
                return err(RefusalCode::NoInitLora, "the LoRA to continue from (sha256 " + train.init_lora
                    + ") is not among this burrow's private LoRAs");
            job = std::make_shared<foxburrow::TrainJob>(job_id, std::move(train), std::move(dataset),
                                                        resume_step);
        }
    } catch (const std::exception& e) {
        return err(RefusalCode::BadParams, e.what());
    }
    if (auto it = q.find("gpu"); job && it != q.end()) {
        const int lane = get_or<int>(q, "gpu", -1);
        if (lane < 0 || lane >= static_cast<int>(foxburrow::Gpus::instance().lane_count()))
            return err(RefusalCode::BadParams, "gpu lane is out of range");
        job->set_pinned_gpu(lane);
    }
    // (a training request's params are nested objects, read as JSON: train_dataset.cpp checks its own)
    if (job && kind_str != "train")
        if (const auto refusal = unread_params_refusal(q, kind_str); !refusal.empty())
            return err(RefusalCode::BadParams, refusal);
    if (!job)
        return err(RefusalCode::UnknownKind, "claim: unsupported kind '" + kind_str + "'");

    // FEASIBILITY (§7.8 lattice) + AOC (§7.7 three-caps): admission routed through
    // the spec modules. The lattice's fleet_max check (peak > largest GPU)
    // reproduces the honest pixel gate; AOC is fed lenient (resident-bypass cap3,
    // wide deadlines) so a fresh claim — already coarse-routed by the bot — never
    // false-rejects, while the feasibility predicate stays authoritative.
    if (kind_str == "generate" || kind_str == "img2img") {
        const auto pl = dispatcher.pixel_limits();
        double up = 1.0; long w = 0, h = 0;
        try {   // a malformed numeric here was swallowed by the frame catch-all: no reply at all
            up = std::max(1.0, static_cast<double>(get_or<float>(q, "hires_upscale", 1.0f)));
            std::tie(w, h) = priced_generate_size(q, dispatcher);
        } catch (const std::exception& e) {
            return err(RefusalCode::BadParams, e.what());
        }
        const double want_px = (w > 0 && h > 0)
            ? static_cast<double>(w) * static_cast<double>(h) : 0.0;
        const double limit = (up > 1.0) ? static_cast<double>(pl.generate_hires_pixels)
                                        : static_cast<double>(pl.generate_pixels);

        foxburrow::FeasInputs fi;
        fi.peak_resident_bytes = want_px;                                  // consistent "pixel" basis
        fi.largest_gpu_capacity_bytes = limit > 0 ? limit : 1e18;
        foxburrow::GpuFitView fit; fit.free_bytes = fi.largest_gpu_capacity_bytes;
        fi.fleet_fit = {{fit}};
        foxburrow::GpuHorizonView hv; hv.evict_deadline_abs_ms = 1e18;     // fresh claim: ample horizon
        fi.fleet_horizon = {{hv}};

        // EVERY AoC cap is hardwired to pass here, and always has been: cap3 is
        // bypassed outright and cap1/cap2 get 1e18 sentinels. So the only thing
        // this call can decide is the FEASIBILITY level — whether the request
        // exceeds the largest GPU — and the "(feasibility lattice)" branch below
        // is unreachable by construction.
        //
        // Left calling Broker::admit rather than gutted: the Broker is the live
        // composition point for these modules (place / urgency / on_model_use
        // are all called for real), and removing its admission surface to make
        // one call site honest is the wrong trade. What is fixed is the LIE — a
        // rejection message that named a mechanism this call cannot exercise.
        foxburrow::AocInputs ai;
        ai.model_already_resident = true;          // cap3 bypass (coarse-routed already)
        ai.demand_weighted_share_bpms = 1e18; ai.bytes_needed_by_ms = 1e18;  // cap1 lenient
        ai.evict_deadline_abs_ms = 1e18;                                      // cap2 lenient

        const auto dec = foxburrow::broker_instance().admit(fi, ai);
        if (!dec.admit) {
            // ExceedsLargestGpu is STRUCTURAL — the card ceiling does not move.
            // Anything else is transient pressure: evictable in principle, so
            // refuse with an ETA rather than forever.
            if (dec.feas == foxburrow::FeasLevel::ExceedsLargestGpu)
                return err(RefusalCode::WontFitForever,
                    "requested " + std::to_string((long)want_px) + " px exceeds this "
                    "burrow's " + std::to_string((long)limit) + " px limit");
            return err(RefusalCode::WontFit,
                "requested " + std::to_string((long)want_px) + " px does not fit "
                "any GPU on this burrow right now",
                /*retry_after_ms=*/5000);
        }
    }

    // Capacity inspection and the eventual queue insertion are one admission
    // transaction. Without this lease, concurrent WS handlers can all observe
    // inflight==cap-1, all pass, then enqueue serially above the advertised hard
    // cap. Queue shutdown is fenced by the same lease.
    std::unique_lock<std::mutex> admission;
    try {
        admission = foxburrow::WorkQueue::instance().acquire_admission();
    } catch (const foxburrow::QueueUnavailable& e) {
        return err(RefusalCode::WontFit, e.what());
    }

    // (Another claim for this id may have been accepted while this one was
    // being read: its job is taken up as at the top, not offered a second
    // time against the room it occupies itself.)
    if (!bot_job_id.empty() && take_up_existing()) {
        if (hint_burrow_taking_job) (void)dispatcher.host_warmer().cancel_hint(job_id);
        return;
    }

    // BURROW CAPACITY BACKSTOP (hard per-burrow cap). The bot's main_lane slot gate is the primary
    // limiter, but its distributed claim-ahead accounting can transiently skew — the bot clears a job
    // from its in-flight set at result-RECEIVE, while the daemon still owns that job until it EMITS the
    // terminal, so during a claim-ahead refill a stray extra claim can slip through. The burrow is the
    // authoritative owner of its physical GPU pool, so it hard-caps accepted main-lane jobs at
    // (main-lane GPU count + overprovision_slots) — a FLAT per-burrow ceiling, never per-GPU. Tag is
    // off-lane (own tagger thread) and exempt. A transient reject: the bot backs off + re-offers (and,
    // multi-burrow, tries a less-loaded burrow first), so the job is never lost — just never
    // over-subscribed onto a full burrow. This is what makes "gpu_count + overprovision_slots" a HARD
    // invariant regardless of any bot-side timing race.
    //
    // (A job this burrow already has never gets here: it is taken up at the
    // top of this function. A text embed holds no slot either:
    // Job::counts_toward_main_lane.)
    // (Job::priority: first at the next stage boundary, admitted past the caps below)
    job->set_priority(is_priority_request(q));
    if (const auto never = refused_no_lane(dispatcher, *job); !never.empty())
        return err(RefusalCode::WontFitForever, never);
    if (const auto held = refused_for_training(dispatcher, *job); !held.empty())
        return err(RefusalCode::WontFit, held, /*retry_after_ms=*/30000);
    if (job->counts_toward_main_lane()) {
        const int ovp = dispatcher.config().overprovision_slots;
        const std::size_t cap = dispatcher.total_main_lane()
            + static_cast<std::size_t>(ovp > 0 ? ovp : 0);
        const std::size_t inflight = foxburrow::WorkQueue::instance().main_lane_in_flight();
        // A PRIORITY claim (Job::priority) is admitted past the cap and the
        // family ceilings below: it runs after the stage now running, not after
        // the queue. kMaxPriorityInFlight slot-holding ones at most, so priority
        // cannot become the whole burrow.
        if (job->priority()) {
            std::size_t priority_inflight = 0;
            for (const auto& live : foxburrow::WorkQueue::instance().list_jobs()) {
                if (!live || !live->priority() || !live->counts_toward_main_lane()) continue;
                const auto st = live->state();
                if (st != foxburrow::JobState::Done && st != foxburrow::JobState::Failed &&
                    st != foxburrow::JobState::Cancelled)
                    ++priority_inflight;
            }
            if (priority_inflight >= kMaxPriorityInFlight)
                return err(RefusalCode::WontFit,
                    "burrow at its priority capacity (" + std::to_string(priority_inflight) +
                    " priority jobs in flight, cap " + std::to_string(kMaxPriorityInFlight) + ")",
                    /*retry_after_ms=*/100);
        } else if (inflight >= cap) {
            return err(RefusalCode::WontFit,
                "burrow at capacity (" + std::to_string(inflight) + " main-lane jobs in flight, cap "
                + std::to_string(cap) + ")",
                /*retry_after_ms=*/5000);
        }

        // PER-FAMILY CEILING, on top of the flat one above.
        //
        // total_main_lane() counts every healthy card with ANY main-lane
        // capability, so the flat cap says "2 slots" on a 2-GPU burrow even when
        // only ONE of those cards can run the family being offered. Measured on
        // Glucose (4070S + 5090): every LTX stage places with cands=1 because the
        // 4070S cannot hold Gemma, yet the burrow advertised 2 and accepted TWO
        // video jobs. The second could only ever run on the same 5090, so it
        // serialised behind the first while holding a main-lane slot the whole
        // time -- and, sharing one card, gave the eviction planner a second
        // family's worth of pressure against the first job's resident set.
        //
        // total_for_capability() is the honest number: it already requires both
        // the capability AND that the card can run the family's DEFINING stage.
        // Applied per advertised capability because a family spells its lane more
        // than one way ("anima" / "anima_hires") and both name one physical slot.
        //
        // fam_total == 0 is left alone rather than refused -- a family no card can
        // serve is a config/advertisement problem that placement already reports,
        // and turning it into an accept-time reject here would change behaviour
        // for a reason unrelated to over-admission.
        // (A training job was already checked against the cards that hold its
        // own training capability; the generation family ceilings are not its.)
        if (const auto* gj = dynamic_cast<const foxburrow::GenerateJob*>(job.get());
            gj && job->kind() != foxburrow::JobKind::Train) {
            if (const auto* ft = foxburrow::FamilyRegistry::instance().find(gj->family())) {
                const auto lanes = foxburrow::WorkQueue::instance().live_lane_counts();
                for (const auto& fcap : ft->capabilities) {
                    // GROSS ceiling: the gate compares total in-flight
                    // against it, so subtracting running work here counted
                    // every running job twice (the maltose half-capacity
                    // outage, 2026-08-26).
                    const std::size_t fam_total =
                        dispatcher.total_for_capability(
                            fcap, /*subtract_running=*/false);
                    if (fam_total == 0) continue;
                    const std::size_t fam_cap = fam_total
                        + static_cast<std::size_t>(ovp > 0 ? ovp : 0);
                    auto it = lanes.find(fcap);
                    const std::size_t fam_inflight =
                        (it == lanes.end()) ? 0 : it->second.busy + it->second.queued;
                    if (fam_inflight >= fam_cap && !job->priority()) {
                        // Video stages run minutes, image stages seconds — the
                        // ETA should say so instead of inviting a 3 s re-offer
                        // against a 3-minute LTX render. Rough constants until
                        // the Planner prices ETAs from profiles.
                        const bool video = foxburrow::family_is_video(gj->family());
                        return err(RefusalCode::WontFit,
                            "burrow at capacity for '" + foxburrow::wire_key(fcap) + "' ("
                            + std::to_string(fam_inflight) + " in flight, cap "
                            + std::to_string(fam_cap) + " — "
                            + std::to_string(fam_total) + " card(s) can run it)",
                            /*retry_after_ms=*/video ? 30000 : 5000);
                    }
                }
            }
            // A video whose DiT can never fit any online card allowed to run it
            // (dit_fit_record.hpp: learned from exact plans) is refused for good
            // here, before any stage runs. An offline card might fit: not then.
            // Allowed as placement allows: the op, the model, and the job's pin.
            if (const auto shape = foxburrow::dit_shape_for(gj->params(), gj->family());
                shape && foxburrow::Gpus::initialised()) {
                auto& gpus = foxburrow::Gpus::instance();
                const auto pin = gj->pinned_gpu();
                bool allowed = false, possible = false;
                for (std::size_t lane = 0; lane < gpus.lane_count() && !possible; ++lane) {
                    if (pin && *pin != static_cast<int>(lane)) continue;
                    if (!foxburrow::gpu_op_allowed(static_cast<int>(lane), shape->op_tag)
                        || !foxburrow::gpu_model_allowed(static_cast<int>(lane), gj->params().model)) continue;
                    allowed = true;
                    auto& card = gpus.lane(static_cast<int>(lane)).card();
                    possible = card.power_status() != foxburrow::Gpu::Power::Online
                            || !foxburrow::dit_never_fits(card.cuda_index(), *shape, card.placeable_vram());
                }
                if (allowed && !possible)
                    return err(RefusalCode::WontFitForever,
                        "won't fit on any card (resolution too large for this GPU): no complete execution plan of "
                        + shape->op_tag + " at " + std::to_string(shape->tokens)
                        + " latent tokens fits any card's arena on this burrow");
            }

            // (No byte-level feasibility test here. The per-type cap above is
            // the admission policy; whether a given STAGE fits is decided by
            // that stage's own reserve when it runs, with live numbers. A
            // static estimate at claim time cannot beat that and, when it
            // tried, it refused jobs whose next step was a 1 GiB text encode
            // because their eventual denoise was 12 GiB.)
        }
    }

    // (a training job defaults to Free: it never forces placement ahead of interactive work unless the
    // bot says so)
    read_scheduling_fields(q, *job, kind_str == "train" ? foxburrow::ServiceTier::Free
                                                         : foxburrow::ServiceTier::Premium);
    const std::string id = job->id();

    std::lock_guard delivery_lock(job_delivery_mutex(id));
    // §7.2.2 ACCEPT phase ONLY. claim_ok answers the cheap provisional ACCEPT
    // (provisional pin + first-progress through the Head stages). The EXPENSIVE
    // denoise is committed LATER by a separate per-stage CLAIM CAS, fired when the
    // denoise stage becomes ready (scheduler_driver) — so a job whose provisional
    // pin loses a race never wastes the denoise.
    // Re-check the burrow-local claim fence here, past every rejection path.
    // The fence advances only after WorkQueue::submit succeeds below, so an
    // allocation/queue exception cannot poison this epoch without owning work.
    if (!bot_job_id.empty()) {
        // MONOTONE + RE-CHECKED. The check at the top of this function and this commit are separate lock
        // acquisitions: a concurrent claim of the job, or a cancel's floor, may have come in between. Whoever
        // commits second and is not strictly greater loses. (The delivery lock held here is what every
        // fence writer holds: what is read is still so at the accept below.)
        if (const auto fenced = fenced_above()) return refuse_superseded(*fenced, FenceCheck::Commit);
    }
    if (past_deadline()) return refuse_expired();

    {
        // Key the exactly-once ACCEPT fence on the FULL job_id string (not a
        // hash<string> of it) so two distinct job_ids can't hash-collide into
        // one gate entry and wrongly fence/dedupe each other.
        //
        // Spec retention-heat (§7.12.6): record the real model use so the
        // keeper-lease (§7.9) + value() warmth bias (§7.10.3) track demand.
        // Deliberately AFTER EVERY REFUSAL (wont_fit, capacity backstop,
        // per-family ceiling, superseded race): a refused claim records no
        // heat. It used to sit past the cold-model gate only, so a job
        // refused wont_fit and re-offered every 5 s pumped ~12x the heat of
        // an accepted claim into a model the burrow never ran (round-6).
        if (auto* gj = dynamic_cast<foxburrow::GenerateJob*>(job.get())) {
            foxburrow::broker_instance().on_model_use(
                gj->params().model,
                static_cast<double>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count()));
        }
    }


    try {
        // Event delivery for this id is blocked by delivery_lock until the
        // submitter and fence below are installed, so even a very short job
        // cannot outrun its ownership metadata.
        foxburrow::WorkQueue::instance().submit(job);
    } catch (const std::exception& e) {
        return err(RefusalCode::WontFit, std::string("queue admission failed: ") + e.what(), 1000);
    }
    outbox_clear(id);
    WSManager::get().register_submitter(
        id,
        std::const_pointer_cast<WSSession>(session.shared_from_this()),
        req_id, attempt_epoch);
    if (!bot_job_id.empty()) {
        std::lock_guard<std::mutex> lk(g_claim_fence_mu);
        accept_claim_locked(job_id, attempt_epoch, session.ns(), session.supports_result_rest());
    }
    admission.unlock();
    // The job is taken HERE. A readiness hint registered for it on this burrow
    // (the bot's, or the one a refused claim registered) has done its work —
    // drop it now rather than at its ttl, so it stops counting as drain demand
    // the moment the job is accepted, and its unstarted read (if any) goes
    // with it: the accepted prep reads at accepted class. Idempotent with the
    // bot's own cancel on Won. Placed past every refusal above by construction.
    if (hint_burrow_taking_job) (void)dispatcher.host_warmer().cancel_hint(job_id);

    nlohmann::json ok;
    ok["type"]          = "claim_ok";
    ok["req_id"]        = req_id;
    ok["job_id"]        = id;
    ok["kind"]          = kind_str;
    ok["phase"]         = "accepted";   // §7.2.2: claim_ok carries phase=ACCEPTED
    ok["attempt_epoch"] = nlohmann::json{{"gen", attempt_epoch.gen},
                                         {"seq", attempt_epoch.seq}};
    reply(ok);

    // A training run that is continued from the state it saved before this
    // burrow was restarted: what it had saved by then is said again (see
    // announce_saved_loras).
    if (kind_str == "train") announce_saved_loras(id);
}

// WHAT THIS BURROW CAN DO, as a status frame and a welcome both say it: the ops, the models by group,
// the job kinds, the pixel ceilings and the samplers. One writer, so the two frames cannot differ.
void write_advertisement_json(nlohmann::json& out, Dispatcher& dispatcher) {
    const auto ad = dispatcher.build_ops_advertisement();
    nlohmann::json ops = nlohmann::json::array();
    for (const auto& o : ad.ops_available) ops.push_back(o);
    out["ops_available"] = std::move(ops);

    nlohmann::json models = nlohmann::json::object();
    for (const auto& [group, set] : ad.models_available) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& m : set) arr.push_back(m);
        models[foxburrow::to_wire(group)] = std::move(arr);
    }
    out["models_available"] = std::move(models);

    nlohmann::json jk;
    for (const auto kind : foxburrow::kAdvertisedJobKinds)
        jk[std::string(foxburrow::to_wire(kind))] = ad.job_kinds.count(kind) > 0;
    out["job_kinds"] = std::move(jk);

    // Pixel-area limits: the bot gates assignment on them up front (an out-of-budget job gets a
    // clean error, not a retry storm). `generate` and `generate_hires` are SDXL's; each family's own
    // figure is under by_capability, and a bot that knows the field routes the others by theirs.
    const auto lim = dispatcher.pixel_limits();
    nlohmann::json pl;
    pl["generate"]       = lim.generate_pixels;
    pl["generate_hires"] = lim.generate_hires_pixels;
    nlohmann::json by_capability = nlohmann::json::object();
    for (const auto& [capability, pixels] : dispatcher.capability_pixel_limits())
        by_capability[foxburrow::wire_key(capability)] = pixels;
    pl["by_capability"] = std::move(by_capability);
    out["pixel_limits"] = std::move(pl);

    out["samplers_available"] = build_samplers_available_json();
}

// Per-GPU snapshot array — names, free/used VRAM, the resident model set,
// per-card caps, health, and the dedicated `idle` admittability bool.
// Factored out of status_snapshot_json so the welcome frame can carry gpus[]
// too (the bot needs model-aware residency present on (re)connect, not just on
// the next status_update).
// `pre` lets a caller that ALREADY fetched worker_statuses() pass it in: that call
// does per-GPU cudaGetDeviceProperties + two cudaMemGetInfo, and the status snapshot
// needs the same data twice (here and for models_resident). nullptr = fetch our own.
nlohmann::json build_gpus_json(Dispatcher& dispatcher,
                               const std::vector<Dispatcher::WorkerStatus>* pre = nullptr) {
    // Per-GPU snapshot — names, free/used VRAM, the resident model set.
    // Indexed loop: worker_statuses() iterates workers_ in order, so position
    // `wi` maps to gpu_config(wi)/worker_generate_pixels(wi) for the per-card
    // caps + pixel ceiling (those take a worker POSITION, not a device index).
    nlohmann::json gpus = nlohmann::json::array();
    std::vector<Dispatcher::WorkerStatus> fetched;
    if (!pre) fetched = dispatcher.worker_statuses();
    const auto& worker_status_list = pre ? *pre : fetched;
    for (int wi = 0; wi < static_cast<int>(worker_status_list.size()); ++wi) {
        const auto& wst = worker_status_list[wi];
        nlohmann::json g;
        g["device"]     = wst.device;          // "cuda:0"
        g["name"]       = wst.device_name;
        g["index"]      = wst.index;
        g["busy"]       = wst.busy;
        // Real admittability bool: a card can take work NOW only if it is not
        // warming, not quarantined, not busy, and has an empty runner inbox
        // (queue_depth == Gpu::pending_work()). The bare `busy` field above
        // omits pending_work/warming, so the bot can't derive this — hence a
        // dedicated bool. This mirrors max_concurrent_main_lane's per-card term.
        g["idle"]       = !wst.warming_up && wst.health != "quarantined"
                          && wst.online   // B3: a card taken offline locally (power=Offline) is not idle-admittable
                          && !wst.busy && wst.queue_depth == 0;
        g["online"]     = wst.online;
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
        // EXPECTATIONS §15: each loaded model is a STRUCTURED object
        // (family/subkind/label/bytes/idle_s/pinned) — identical to the
        // /api/v1/gpus REST shape. The bot reads `family` for per-GPU
        // family-affinity scoring (§6.3 #8) and `label` for LoadedSDXLSources;
        // emitting bare label strings here (the prior behaviour) both
        // violated §15 and broke the bot's family detection.
        nlohmann::json loaded = nlohmann::json::array();
        // Component-level residency hint: "subkind:label" per resident
        // component (unet/clip_l/clip_g/vae/…). foxburrow loads + evicts at the
        // COMPONENT level and VAE/CLIPs are shared across checkpoints, so the
        // bot scheduler keys UNet affinity on this rather than a single
        // "checkpoint loaded" name. Straight from the GpuLedger entries
        // (same source as loaded_models, at component granularity).
        nlohmann::json resident_components = nlohmann::json::array();
        for (const auto& r : wst.loaded_models) {
            loaded.push_back({
                {"family",  r.family},
                {"subkind", r.subkind},
                {"label",   r.label},
                {"bytes",   r.bytes},
                {"idle_s",  r.idle_s},
                {"pinned",  r.pinned},
            });
            resident_components.push_back(r.subkind + ":" + r.label);
        }
        g["loaded_models"] = std::move(loaded);
        g["resident"]      = std::move(resident_components);
        // Per-card capability set (model families + upscale/tag/bgremove)
        // and the honest per-card SDXL generate pixel ceiling — routing hints
        // (the aggregate slots[] table stays the hard admission gate). caps
        // come from this worker's derived capability set; max_pixels from the
        // same static activation-budget math pixel_limits() uses, per card.
        nlohmann::json gcaps = nlohmann::json::array();
        try {
            // (a card says it tags only while its tagger is loaded there)
            const bool no_tagger = wi < 0 || static_cast<std::size_t>(wi) >= foxburrow::Gpus::instance().lane_count()
                || !foxburrow::Gpus::instance().lane(wi).card().tagger_ready();
            for (const auto& c : dispatcher.gpu_config(wi).capabilities_derived)
                if (!(no_tagger && (c == foxburrow::kCapTag || c == foxburrow::kCapTags))) gcaps.push_back(c);
        } catch (const std::exception&) { /* index race during shutdown */ }
        g["caps"]       = std::move(gcaps);
        g["max_pixels"] = dispatcher.worker_generate_pixels(wi);
        // D14's replacement, additive: per-FAMILY ceilings from each family's
        // OWN registered coefficient + the fleet's measured feasibility.
        // max_pixels stays for compatibility (bot reads it today); a bot that
        // knows this field routes anima/zimage/flux2 by their own arithmetic
        // instead of SDXL's.
        {
            nlohmann::json fam_px = nlohmann::json::object();
            for (const auto& [cap, px] : dispatcher.worker_family_pixels(wi))
                fam_px[foxburrow::wire_key(cap)] = px;
            g["family_max_pixels"] = std::move(fam_px);
        }
        // Active-model signal: the label the GPU's current unit of work is on
        // (empty when idle) and how long it's been running. The bot reads
        // `active_model` + cross-references `loaded_models`: present-and-active
        // == warm hit, active-but-not-resident == an in-flight COLD LOAD. The
        // latter lets FoxQueueScheduler count loads actually underway (vs. its
        // dispatch-rate estimate) and bias new same-model work elsewhere.
        g["active_model"]       = wst.active_model;
        g["active_model_age_s"] = wst.active_model_age_s;
        gpus.push_back(std::move(g));
    }
    return gpus;
}

// READINESS PER (CARD, MODEL) — owner directive 5. One entry per physical card
// that has an opening right now: its free lanes, the caps that opening honours
// (post fit-filter, post trim, post drain — the same computation slot_groups
// aggregates, so an entry here IS an opening the bot may claim against), and
// the checkpoint stems whose UNet is resident on that card. "GPU ready for
// model M" on the bot = a card listing M in `resident` with lanes_free > 0 and
// the job's family in `caps`; "warm-ready" = any such card while M is in
// warm_models. A 5090 running three SDXL lanes off one resident copy reports
// one card with lanes_free up to 3 — readiness is per card, openings per lane,
// and a second copy is never warmed on a card that already holds one because
// residency is keyed by card, not lane.
//
// `openings` is the frame's ONE slot_openings() evaluation (shared with
// slots_v2 — see Dispatcher::aggregate_slot_groups). `clean_unet_payload` maps
// each host-warm CLEAN checkpoint stem to its UNet payload: a card is listed as
// holding M only when its resident UNet carries M's CLEAN payload. A baked
// variant's UNet shares the stem (its residency label is the checkpoint stem)
// but not the bytes — a non-LoRA job routed onto it as "hot" still pays the
// full H2D — and a resident UNet whose host bag is gone is not "ready" either:
// the pipeline rebuilds from the bag, so that job would need the disk read
// this whole path exists to keep off the GPU.
nlohmann::json build_readiness_json(
    const std::map<int, Dispatcher::Opening>& openings,
    const std::unordered_map<std::string, foxburrow::ComponentPayloadHash>& clean_unet_payload) {
    nlohmann::json arr = nlohmann::json::array();
    if (!foxburrow::Gpus::initialised()) return arr;
    for (const auto& [dev, op] : openings) {
        nlohmann::json e;
        e["dev"]        = dev;
        e["lanes"]      = op.lanes;
        e["lanes_free"] = op.lanes_free;
        e["caps"]       = op.caps;
        // The training opening (Dispatcher::Opening::train_caps): which
        // training a run could start on this card now, and the lane a claim
        // names (`gpu`) to have it there. Always present, empty when none.
        e["train_caps"] = op.train_caps;
        e["train_lane"] = op.train_lane;
        e["video_caps"] = op.video_caps;
        e["drain_caps"] = foxburrow::wire_array(op.drain_caps);
        nlohmann::json res = nlohmann::json::array();
        if (dev >= 0 && dev < static_cast<int>(foxburrow::Gpus::instance().card_count())) {
            auto& card = foxburrow::Gpus::instance().card(dev);
            if (card.has_residency()) {
                std::set<std::string> stems;
                for (const auto& rc : card.residency_snapshot()) {
                    if (rc.kind != foxburrow::ModelSubkind::SdxlUnet || rc.label.empty()) continue;
                    auto it = clean_unet_payload.find(rc.label);
                    if (it == clean_unet_payload.end() || !(it->second == rc.payload)) continue;
                    stems.insert(rc.label);
                }
                for (const auto& s : stems) res.push_back(s);
            }
            e["video_stages_active"] = card.video_stages_active();
        }
        e["resident"] = std::move(res);
        arr.push_back(std::move(e));
    }
    return arr;
}

// Build the status_update snapshot. Pulled out of StatusBroadcaster::loop
// so we can also use it as the canonical /api/v1/status REST shape.
nlohmann::json status_snapshot_json(Dispatcher& dispatcher) {
    nlohmann::json out;
    auto& stats = global_traffic_stats();
    auto snap = stats.snapshot();
    const auto& kKinds = kTrafficKindWords;
    nlohmann::json endpoints;
    for (std::size_t i = 0; i < kKinds.size(); ++i) {
        nlohmann::json e;
        e["max_concurrent"]      = dispatcher.max_concurrent(static_cast<foxburrow::TrafficKind>(i));
        e["in_flight"]           = snap[i].in_flight;
        e["queue_depth"]         = snap[i].queued;
        e["p50_ms"]              = snap[i].p50_ms;
        e["p95_ms"]              = snap[i].p95_ms;
        e["p99_ms"]              = snap[i].p99_ms;
        e["completed_last_hour"] = snap[i].completed_last_hour;
        e["completed_lifetime"]  = snap[i].completed_lifetime;
        endpoints[kKinds[i]]     = std::move(e);
    }
    out["endpoints"] = std::move(endpoints);

    // Cross-kind main-lane ceiling — see Dispatcher::max_concurrent_main_lane.
    // Lives at the top level so the bot's status_update parser picks it up
    // alongside the per-endpoint values without nesting weirdness.
    out["max_concurrent_main_lane"] = dispatcher.max_concurrent_main_lane();

    // The engine's log: its directory, run, live segment, kept history and any loss (log_sink.hpp).
    out["log"] = foxburrow::log::status_json();

    // TOTAL count of healthy capable workers, IGNORING busy/queued state.
    // This is what the bot uses as its dispatch ceiling for
    // BurrowFreeSlots = total - in_flight - local. max_concurrent_main_lane
    // (idle count) is for telemetry only; using it as the bot's ceiling
    // raced with status push timing and produced over-dispatch.
    out["total_main_lane"] = dispatcher.total_main_lane();

    // Per-capability ceilings — how many workers can host each cap.
    // The bot enforces these as ADDITIONAL gates on top of main_lane
    // (so e.g. dispatching a 2nd sdxl_hires job is blocked when only
    // one card has the cap, even if main_lane still has a free slot).
    nlohmann::json cap_caps;
    nlohmann::json cap_totals;
    for (const auto& cap : foxburrow::slot_capabilities()) {
        if (foxburrow::conditional_capabilities().count(cap)
            && !dispatcher.capability_enabled_anywhere(cap)) continue;
        cap_caps[foxburrow::wire_key(cap)]   = dispatcher.max_concurrent_for_capability(cap);
        cap_totals[foxburrow::wire_key(cap)] = dispatcher.total_for_capability(cap, /*subtract_running=*/false);   // static ceiling: the bot subtracts in-flight
    }
    out["max_concurrent_caps"] = std::move(cap_caps);
    out["total_caps"]          = std::move(cap_totals);

    // ONE openings evaluation per frame: slots, slots_v2 and readiness (below)
    // are views of the same answer. Evaluating twice doubled the planner and
    // drain-rule cost per frame (the drain rule logs on every evaluation, so a
    // draining card printed twice), and the views could disagree within a
    // frame when a claim landed between them.
    const auto frame_openings = admission_openings(dispatcher);
    // Authoritative per-lane slot table {total, busy, free}. busy = live
    // admission occupancy; this is the hard admission gate the bot mirrors.
    out["slots"] = build_slots_json(dispatcher, frame_openings);
    out["slots_v2"] = build_slots_v2_json(frame_openings);
    out["scheduler_healthy"] = foxburrow::WorkQueue::instance().accepting();
    out["tag_slots"] = dispatcher.total_for_kind(foxburrow::TrafficKind::Tag);
    out["taggers"] = build_taggers_json(dispatcher);
    out["llm"] = foxburrow::LlmService::status_json();   // (LLM_DESIGN §4.4)

    nlohmann::json caps = nlohmann::json::array();
    for (const auto& c : dispatcher.capabilities_union()) caps.push_back(c);
    out["capabilities"] = std::move(caps);

    // Per-stage timing histograms (PLAN.md Step 2.L) — every Stage op
    // logs its wall-clock duration via TrafficStats::on_stage_complete.
    // Exposed here so operators can answer "where is SDXL spending its
    // time?" without running an external profiler.
    {
        nlohmann::json per_op = nlohmann::json::array();
        for (const auto& s : global_traffic_stats().op_snapshot()) {
            nlohmann::json e;
            e["op_tag"]  = s.op_tag;
            e["samples"] = s.samples;
            e["p50_ms"]  = s.p50_ms;
            e["p95_ms"]  = s.p95_ms;
            e["p99_ms"]  = s.p99_ms;
            per_op.push_back(std::move(e));
        }
        out["per_op_stats"] = std::move(per_op);
        // Pinned staging ring utilisation. This is the ONLY page-locked host
        // memory in the process, and its depth had never been measured — read
        // these before touching [caches] staging_ring_count / staging_buffer_mib.
        // Read blocked_ms, NOT ev_syncs: ev_syncs tracks chunks once every buffer
        // has been used once (the sync then returns immediately). blocked_ms near
        // zero across tens of GiB staged means the ring is deeper than needed and
        // is locking host RAM the page cache / ZFS ARC could use.
        {
            nlohmann::json rings = nlohmann::json::array();
            for (const auto& r : foxburrow::PinnedStagingRing::instance().stats()) {
                rings.push_back({
                    {"device",         r.device},
                    {"numa_node",      r.numa_node},
                    {"buffers",        r.buffers},
                    {"buffer_mib",     r.buffer_bytes / (1024 * 1024)},
                    {"pinned_mib",     (r.buffers * r.buffer_bytes) / (1024 * 1024)},
                    {"chunks",         r.chunks},
                    {"transfers",      r.transfers},
                    {"gib_staged",     r.bytes_staged / (1024.0 * 1024.0 * 1024.0)},
                    {"ev_syncs",      r.ev_syncs},
                    {"blocked_ms",     r.ev_block_ms},
                    {"freelist_waits", r.freelist_waits},
                    {"h2d_cpu_copy_ms", r.h2d_cpu_copy_ms},
                    {"d2h_cpu_copy_ms", r.d2h_cpu_copy_ms},
                    {"h2d_worker_cpu_us", r.h2d_worker_cpu_us},
                    {"h2d_worker_minor_faults", r.h2d_worker_minor_faults},
                    {"h2d_worker_major_faults", r.h2d_worker_major_faults},
                    {"h2d_copy_queue_us", r.h2d_copy_queue_us},
                    {"h2d_rusage_failures", r.h2d_rusage_failures},
                    {"h2d_submit_ms", r.h2d_submit_ms},
                });
            }
            out["staging_ring"] = std::move(rings);
        }
    }

    // (A block here built a local `pools` JSON array and dropped it on the floor
    // — never assigned into `out` — under a comment naming the soak harness's
    // pinned-slot leak gate. It emitted nothing, so the gate it advertised had no
    // data. There is no separate pinned-slot pool to report: the pinned memory in
    // this process is the staging ring, published as `staging_ring` immediately
    // above. Removed rather than filled in, so /status does not carry a key that
    // duplicates the ring.)

    // Operator-level capability advertisement (the new system —
    // the bot's PickBurrowFor logic reads job_kinds + models_available
    // to decide which burrow can handle each request type). The old
    // `capabilities` array above is back-compat and will be retired
    // once every bot deployment has migrated.
    write_advertisement_json(out, dispatcher);

    // Per-GPU snapshot — names, free/used VRAM, the resident model set, the
    // per-card caps + the dedicated `idle` admittability bool. Factored into
    // build_gpus_json so the welcome frame carries the same gpus[] shape.
    // ONE worker_statuses() fetch for the whole snapshot — shared with models_resident
    // below (it was fetched twice, paying the per-GPU CUDA queries each time).
    const auto snapshot_workers = dispatcher.worker_statuses();
    out["gpus"] = build_gpus_json(dispatcher, &snapshot_workers);

    // Daemon-wide resident-checkpoint set (label union across all cards) for
    // models_resident. Re-derived from worker_statuses() here rather than
    // threaded out of build_gpus_json so that helper stays a pure gpus[] view.
    std::unordered_set<std::string> resident;
    for (const auto& wst : snapshot_workers)
        for (const auto& r : wst.loaded_models)
            resident.insert(r.label);
    nlohmann::json mr = nlohmann::json::array();
    for (const auto& s : resident) mr.push_back(s);
    out["models_resident"] = std::move(mr);

    // "warm" set — checkpoints materialised in host RAM. These reload to VRAM
    // without a disk read, so the bot scores them above cold (disk-only) but
    // below hot (already in VRAM, in loaded_models above). Warm is per-daemon
    // (host masters are shared across GPUs), hence a flat top-level list rather
    // than per-GPU. Labels match loaded_models[].label.
    //
    // The file-cache half of this list is gone with Cache<CachedSafetensors>.
    // It was reporting files that were MMAPPED, not materialised -- a "warm"
    // that still cost a full materialise on use, which is the opposite of what
    // the bot scores warm for. The pool half below is the honest one.
    nlohmann::json warm = nlohmann::json::array();
    // The checkpoint pool: resident SDXL bases feed the bot's warm-checkpoint
    // affinity,
    // and surface resident BAKED variants as warm_baked. MUST key off the value's
    // baked_lora_sig: a baked variant's cache-key stem collapses to the clean stem,
    // so resident_labels() alone can't tell a clean base from a baked one. Copy only
    // small strings out under the cache lock, then build the JSON outside it.
    std::vector<std::string> sdxl_clean_stems;
    std::vector<std::pair<std::string, std::string>> sdxl_baked;   // (clean stem, RAW canonical sig)
    // Clean stem -> its UNet payload, for the readiness advert's per-card
    // "holds M" test (build_readiness_json): a resident UNet counts only when it
    // carries the CLEAN bytes of a checkpoint that is host-warm right now.
    std::unordered_map<std::string, foxburrow::ComponentPayloadHash> clean_unet_payload;
    // Reads the pool now, but the SAME field: warm_baked comes from each
    // checkpoint's baked_lora_sig, never from the key, so the wire format is
    // unchanged by the store move. Both roles -- a baked variant is its own type.
    for (foxburrow::ModelRole role : {foxburrow::ModelRole::Checkpoint,
                                      foxburrow::ModelRole::Bake}) {
        foxburrow::ModelCache::system()
            .pool_for(foxburrow::ModelType{foxburrow::ModelFamily::SDXL, role})
            .snapshot_values([&](const std::shared_ptr<foxburrow::ModelBase>& m) {
                auto* cm = dynamic_cast<foxburrow::SdxlCheckpointModel*>(m.get());
                if (!cm) return;
                // The pool is shared (SDXL + Anima bakes); this advertise is SDXL-only.
                const auto* c =
                    dynamic_cast<const foxburrow::SDXLCheckpoint*>(cm->checkpoint().get());
                if (!c) return;
                std::string stem = c->source_path.stem().string();
                if (c->baked_lora_sig.empty()) {
                    clean_unet_payload[stem] = c->unet_payload;
                    sdxl_clean_stems.push_back(std::move(stem));
                } else {
                    sdxl_baked.emplace_back(std::move(stem), c->baked_lora_sig);
                }
            });
    }
    // ONE deduped, registry-validated list.
    //
    // Two things this has to get right, both learned by looking at the wire:
    //
    //  1. DEDUPE ACROSS EVERYTHING. A family contributes several masters under
    //     one label (DiT + VAE + text encoder; SDXL bag + unet + clip_l/g), so a
    //     naive append repeated one SDXL stem three times.
    //  2. ONLY REAL CHECKPOINT STEMS. The bot matches these against checkpoint
    //     names. LTX registers its components under LITERAL labels ("LTX-DiT",
    //     "LTX-Gemma3", "LTX-Connector") which are not stems and match nothing --
    //     advertising them is noise at best. Validating against the registry
    //     keeps whatever IS a checkpoint and drops the literals.
    //  3. SDXL WARM MEANS THE CLEAN BAG, NOTHING ELSE. The UNet/CLIP masters
    //     carved out of a bag (the SDXL CLIP/UNet kinds) and the standalone VAE are
    //     SDXL-family masters carrying the checkpoint's stem as their label —
    //     and they can outlive the bag. A stem advertised warm on their
    //     strength is a lie for the bot's purposes: the pipeline is rebuilt
    //     from the BAG, so a job routed there as "host-warm" (cold_ok=false)
    //     met the claim probe's Cold, a cold_model refusal and a kicked read —
    //     the very round trip the tier was meant to skip. SDXL contributes
    //     exactly the clean bags collected above; other families' host masters
    //     are still their own "warm".
    {
        std::set<std::string> stems(sdxl_clean_stems.begin(), sdxl_clean_stems.end());
        for (foxburrow::ModelPool* pool : foxburrow::ModelCache::system().pools()) {
            if (!pool) continue;
            pool->snapshot_values([&](const std::shared_ptr<foxburrow::ModelBase>& m) {
                if (!m || m->host_bytes() == 0) return;   // nothing resident to be warm about
                if (dynamic_cast<foxburrow::SdxlCheckpointModel*>(m.get())) return;  // above
                if (m->type().family == foxburrow::ModelFamily::SDXL) return;        // rule 3
                const auto& lbl = m->key().ref.label;
                if (!lbl.empty()) stems.insert(lbl);
            });
        }
        for (const auto& stem : stems)
            if (dispatcher.registry().find_checkpoint(stem)) warm.push_back(stem);
    }
    out["warm_models"] = std::move(warm);
    // warm_baked: the matchable descriptor is the RAW human-readable canonical sig
    // ("name:scale|...") the burrow already stores on the variant — no hash on the
    // wire; the bot reproduces the same string and does exact set-membership.
    nlohmann::json warm_baked = nlohmann::json::array();
    for (auto& wb : sdxl_baked) {
        nlohmann::json j;
        j["checkpoint"] = std::move(wb.first);
        j["sig"]        = std::move(wb.second);
        warm_baked.push_back(std::move(j));
    }
    // MOSS: the merged DiT masters in host RAM and those in the disk store (read
    // back with no merge), so the bot sends a stack where it is already baked.
    for (auto& [checkpoint, sig] : foxburrow::moss_baked_variants()) {
        nlohmann::json j;
        j["checkpoint"] = checkpoint;
        j["sig"]        = sig;
        warm_baked.push_back(std::move(j));
    }
    out["warm_baked"] = std::move(warm_baked);

    // The bot-authored host cache map's reflection (host_warmer.hpp): the SDXL
    // checkpoint pool (budget, entries with in_use/wanted), reads in flight
    // with measured ETAs, queued reads, live hints, recent failures, and the
    // last applied map seq. Old bots ignore the key. warm_models above is
    // UNCHANGED — it stays the residency tier's source.
    out["host_cache"] = dispatcher.host_warmer().snapshot_json();
    // A read that has LANDED is not loading, whatever the warmer's in-flight
    // table still says in the window between the pool insert and the warm
    // thread's unwind (the insert hook retires it first, but a frame built off
    // any other wake can land inside that window). The bot skips a burrow that
    // is "reading" a model regardless of its warm advert, so one inconsistent
    // frame costs it the very burrow the job waited for: warm_models — the
    // clean bags collected above — is authoritative here.
    if (auto lit = out["host_cache"].find("loading");
        lit != out["host_cache"].end() && lit->is_array() && !sdxl_clean_stems.empty()) {
        const std::unordered_set<std::string> clean(sdxl_clean_stems.begin(), sdxl_clean_stems.end());
        nlohmann::json kept = nlohmann::json::array();
        for (auto& e : *lit) {
            const auto m = e.find("model");
            if (m != e.end() && m->is_string() && clean.count(m->get<std::string>())) continue;
            kept.push_back(std::move(e));
        }
        *lit = std::move(kept);
    }
    // Per-(card, model) readiness — owner directive 5. See build_readiness_json.
    // Derived from the SAME openings evaluation slots_v2 used above.
    out["readiness"] = build_readiness_json(frame_openings, clean_unet_payload);

    // LoRA count rather than full list — the bot got the list via the
    // initial inventory frame and tracks deltas. Sending 200k names per
    // tick would saturate.
    out["loras_total"] = dispatcher.registry().stats().total_loras;
    return out;
}

void StatusBroadcaster::loop() {
    // The snapshot is now the authoritative real-time slot table: the bot
    // mirrors `slots` verbatim and does NO local capacity accumulation, so a
    // debounce would let occupancy go stale across the WS — exactly the
    // under-saturation / stuck-slot bug this design fixes. Each push carries
    // the complete truth, so we push IMMEDIATELY on every dirty wake (no
    // coalescing delay) and keep the 5 s heartbeat as a freshness floor for
    // newly-connected clients.
    constexpr auto kHeartbeat = std::chrono::seconds(5);

    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait_for(lk, kHeartbeat, [this]{ return stop_ || dirty_; });
        if (stop_) return;
        dirty_ = false;
        lk.unlock();

        if (!dispatcher_) continue;
        // PER-ITERATION GUARD (round-6 audit): a throw out of one snapshot
        // used to end this loop for the process life while the separate
        // 1 Hz heartbeat kept declaring the burrow alive — and the bot's
        // lease renewal rides active_jobs on every status push, so every
        // long render then lease-expired with its result discarded. One bad
        // frame is logged and skipped; the next wake tries again.
        try {
            const OwnershipView ownership(OwnershipFrame::Status);
            nlohmann::json snap = build_snapshot(ownership);
            snap["type"] = "status_update";
            snap["seq"]  = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
            // (one frame per namespace: each bot is told the attempts it owns here, and no other's)
            for (const auto& ns : WSManager::get().status_namespaces()) {
                snap["attempts"] = ownership.attempts(ns);
                WSManager::get().broadcast_namespace(ns, snap);
            }
        } catch (const std::exception& e) {
            static std::atomic<std::uint64_t> n{0};
            const auto k = n.fetch_add(1, std::memory_order_relaxed);
            if (k < 16 || (k & 0x3Fu) == 0)
                spdlog::error("status broadcaster: snapshot failed (frame skipped, "
                              "loop continues): {} (occurrence {})", e.what(), k + 1);
            continue;
        } catch (...) {
            spdlog::error("status broadcaster: snapshot failed with a non-std "
                          "exception (frame skipped, loop continues)");
            continue;
        }

        // Credit advertisement REMOVED (push-scheduler redesign): the bot makes ALL placement
        // decisions from the burrow ledger it builds out of status_update; no credit_grant frames
        // are emitted. The claim/accept path and its per-job claim fence (exactly-once) are unchanged.

        // Speculation pre-warm REMOVED (operator decision): models load on demand
        // when a job needs them and stay resident until evicted for a real need —
        // no speculative warming. Runner startup initializes only library
        // handles and scratch before the physical boot budget is sealed.

        last_push_ = std::chrono::steady_clock::now();
    }
}

nlohmann::json StatusBroadcaster::build_snapshot(const OwnershipView& ownership) {
    auto snap = status_snapshot_json(*dispatcher_);
    // §S.6.2 surface the stage-pool ReadyPool resident-demand (component groups with pending
    // pooled denoise stages) so the bot affinity router knows what this burrow is pulling.
    // Empty when the pool path is off (default), so prod snapshots are unchanged.
    if (auto* drv = foxburrow::scheduler_driver_instance()) {
        nlohmann::json demand = nlohmann::json::array();
        for (const auto& cg : drv->ready_pool().resident_demand()) demand.push_back(cg);
        if (!demand.empty()) snap["pool_demand"] = std::move(demand);
    }
    // Active ownership and unacknowledged terminals are one canonical view,
    // shared with REST /status so reconnect and administrative inspection
    // cannot disagree about work the daemon still owns.
    ownership.write_shared(snap);
    append_terminal_outbox(snap);
    return snap;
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
RequestParams parse_query(std::string_view target) {
    RequestParams q;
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

// Finding A: a malformed numeric query param (e.g. width=abc) must yield a
// clean HTTP 400, never a torn connection. The numeric get_or<T> specializations
// parse through guarded helpers that throw BadParamError on malformed input;
// the per-request loop catches it and emits a 400 with the standard JSON
// error envelope. Valid numerics parse exactly as std::stoX did before — the
// guards only intercept the throw/partial-parse cases.
struct BadParamError : std::runtime_error {
    std::string param;
    BadParamError(const std::string& key, const std::string& raw)
        : std::runtime_error("malformed numeric value for query param '" + key
                             + "': '" + raw + "'"),
          param(key) {}
    // Range / out-of-bounds variant (Findings C/D): the value parsed fine but
    // is out of the accepted range. Reuses the same 400/bad_param envelope.
    BadParamError(const std::string& key, std::string msg, int /*range_tag*/)
        : std::runtime_error(std::move(msg)), param(key) {}
};

// Finding C: hard ceiling on a single output edge. width/height (and the
// post-hires-upscale product) are validated against this BEFORE any round8/
// round16 or w*h*channels multiply, so a hostile huge size can't overflow a
// signed int. Generous enough that no legitimate request is rejected
// (1024², 1536², 4096² all pass); small enough that edge*edge*4 and a hires
// multiply stay well inside INT_MAX.
// ABSOLUTE ceiling — a sanity bound on the arithmetic, never the operator's
// policy. The operator's policy is `max_output_edge`, and until this was wired
// NOTHING in the tree read it: it is documented, parsed from [defaults] AND
// every [GPU-<uuid>] section, has eff_* resolvers, ships as 4096 in the example
// — and every request was still validated against this 8192 instead. A card
// configured `max_output_edge = 2048` got no protection whatsoever.
constexpr int kMaxOutputEdgeHard = 8192;

// How long the SYNCHRONOUS HTTP handler waits for a request to START arriving.
// Applied as a poll() timeout BEFORE each header read (see handle_one_request),
// not as a socket option and not to the body: once bytes are flowing the read is
// bounded by the client actually sending, so a slow LoRA upload is unaffected.
// Short enough that a peer which connects and says nothing cannot own a pool
// thread for long.
constexpr int kSocketIoTimeoutSeconds = 30;
constexpr int kLingerSeconds = 5;   // (the lingering close at a connection's end: what a client still sends is read and dropped this long at most)

// Smallest generate edge the geometry can express. Four sites round the working
// resolution DOWN to a multiple of 64 and must agree, so a request below this
// floors to a 0x0 target rather than erroring. Every real SDXL/Anima/Z-Image
// size is a multiple of 64 already, so this rejects nothing legitimate.
constexpr int kMinGenEdge = 64;

// Ceiling on `<lora:...>` tags in one prompt. Each entry is scanned against every
// module for every candidate key during a bake, and each at-output entry holds
// its own resident factors — so the cost is linear in a number the client picks.
// 32 is far past any real stack (the canonical heavy repro uses 8).
constexpr std::size_t kMaxLoras = 32;

// Smallest ACCEPTED explicit tile edge, in pixels. 0 stays "auto" (the selector
// picks from free VRAM); anything positive but tiny is the hazard. The ESRGAN
// tiler treats `tile_size <= 0` as untiled and otherwise walks a
// ceil(H/tile) x ceil(W/tile) grid, so ?tile_size=1 asks for one forward PER
// PIXEL -- ~1M tiles at 1024^2, each with its own pad, copy and launch. The card
// never OOMs and nothing errors; the job simply never finishes, which reads as a
// wedged burrow rather than a bad request.
//
// REJECT rather than clamp: tile size changes seam behaviour and throughput, so
// silently substituting 64 for a requested 1 would answer a question the caller
// did not ask. 64 is already below anything useful (the selector's own floor is
// far higher).
constexpr int kMinExplicitTileSize = 64;

// Parse ?tile_size: 0/absent = auto, else >= kMinExplicitTileSize. Shared so the
// three upscale entry points and the generate path cannot drift apart -- they
// previously all spelled `std::max(0, ...)`, which bounded only the sign.
int parse_tile_size(const RequestParams& q) {
    const int t = get_or<int>(q, "tile_size", 0);
    if (t <= 0) return 0;                       // auto
    if (t < kMinExplicitTileSize) {
        throw BadParamError("tile_size",
            "tile_size " + std::to_string(t) + " is below the minimum of " +
            std::to_string(kMinExplicitTileSize) +
            " px (use 0 for automatic tile selection)", 0);
    }
    return t;
}

// The configured ceiling: the LARGEST eff_max_output_edge across enabled cards,
// installed at startup. Larger than any card can produce is rejected at submit;
// the per-card value gates PLACEMENT, via Gpu::max_output_edge() in the
// scheduler's fit gate — this is the fleet-wide bound only. Defaults to the hard
// bound, and main() installs nothing without an INI, so a config-less daemon
// really does behave exactly as before.
std::atomic<int> g_max_output_edge{kMaxOutputEdgeHard};
inline int max_output_edge_limit() {
    return g_max_output_edge.load(std::memory_order_relaxed);
}
}  // namespace (reopened below)

int max_output_edge_limit_value() { return max_output_edge_limit(); }

void set_max_output_edge_limit(int edge) {
    if (edge <= 0) return;                       // unset — keep the default
    if (edge > kMaxOutputEdgeHard) edge = kMaxOutputEdgeHard;
    g_max_output_edge.store(edge, std::memory_order_relaxed);
    spdlog::info("http: request output-edge ceiling set to {} px (largest "
                 "max_output_edge across enabled cards)", edge);
}

namespace {
// Wan video frame-count ceiling. 1201 frames = 50 s @ 24 fps; well past anything
// the VAE decode can hold, but this bound exists so `frames` can never overflow
// the frames × height × width × 3 clip-byte products the cost formulas compute.
constexpr int kMaxVideoFrames = 1201;

namespace {
int    guarded_stoi (const std::string& k, const std::string& s) {
    try { size_t p = 0; int    v = std::stoi (s, &p); if (p != s.size()) throw 0; return v; }
    catch (...) { throw BadParamError(k, s); }
}
long long guarded_stoll(const std::string& k, const std::string& s) {
    try { size_t p = 0; long long v = std::stoll(s, &p); if (p != s.size()) throw 0; return v; }
    catch (...) { throw BadParamError(k, s); }
}
float  guarded_stof (const std::string& k, const std::string& s) {
    try { size_t p = 0; float  v = std::stof (s, &p); if (p != s.size() || !std::isfinite(v)) throw 0; return v; }
    catch (...) { throw BadParamError(k, s); }
}
double guarded_stod (const std::string& k, const std::string& s) {
    try { size_t p = 0; double v = std::stod (s, &p); if (p != s.size() || !std::isfinite(v)) throw 0; return v; }
    catch (...) { throw BadParamError(k, s); }
}
}  // namespace

template <typename T>
T get_or(const RequestParams& q, const std::string& k, T def);

template <>
std::string get_or(const RequestParams& q, const std::string& k, std::string def) {
    auto it = q.find(k); return it == q.end() ? def : it->second;
}

void read_scheduling_fields(const RequestParams& q, foxburrow::Job& job, foxburrow::ServiceTier default_tier) {
    const auto tier = get_or<std::string>(q, "tier", default_tier == foxburrow::ServiceTier::Free ? "free" : "premium");
    job.set_service_tier(tier == "free" ? foxburrow::ServiceTier::Free : foxburrow::ServiceTier::Premium);
    job.set_urgency_budget_ms(get_or<double>(q, "urgency_budget_ms", 0.0));
    job.wait_clock().set_waited_before(std::chrono::milliseconds(get_or<std::int64_t>(q, "queued_ms_ago", 0)));
}
template <>
int get_or(const RequestParams& q, const std::string& k, int def) {
    auto it = q.find(k); return it == q.end() ? def : guarded_stoi(k, it->second);
}
template <>
float get_or(const RequestParams& q, const std::string& k, float def) {
    auto it = q.find(k); return it == q.end() ? def : guarded_stof(k, it->second);
}
template <>
int64_t get_or(const RequestParams& q, const std::string& k, int64_t def) {
    auto it = q.find(k); return it == q.end() ? def : guarded_stoll(k, it->second);
}
template <>
double get_or(const RequestParams& q, const std::string& k, double def) {
    auto it = q.find(k); return it == q.end() ? def : guarded_stod(k, it->second);
}
// Booleans arrive as the strings json_object_to_query_map writes ("true"/"false")
// or as an HTTP query flag; anything else keeps the default rather than throwing
// — an unparseable flag must never turn a claim into bad_params.
template <>
bool get_or(const RequestParams& q, const std::string& k, bool def) {
    auto it = q.find(k);
    if (it == q.end()) return def;
    const std::string& v = it->second;
    if (v == "true" || v == "1" || v == "yes" || v == "on")  return true;
    if (v == "false" || v == "0" || v == "no" || v == "off") return false;
    return def;
}

// Serialize one ModelEntry to JSON for the /models /loras endpoints.
// Identity fields shared by the slim and full serializers: the routing-
// essential subset makefoxsrv (and the scheduler) actually consume — name,
// checksum, kind, and the cheap routing flags. The heavy bits (size, full
// status, sha256_data) are full-only.
// Templated over ModelEntry and its identity-only projection ModelIdentity —
// the two share these field names exactly, and the slim contract must stay
// byte-identical whichever one the caller snapshotted.
template <typename E>
void entry_fill_identity(nlohmann::json& j, const E& e) {
    j["name"]   = e.name;
    j["sha256"] = e.sha256;                 // A1111/Forge full-file hash
    if (!e.sha256.empty()) j["short_hash"] = e.sha256.substr(0, 10);
    j["kind"] = foxburrow::model_kind_word(e.kind);
    if (e.kind == ModelKind::SDXLCheckpoint) {
        if (e.sdxl_v_pred) j["v_pred"] = true;
        if (e.sdxl_ztsnr)  j["ztsnr"]  = true;
    }
    // A LoRA's architecture: the one a test of the current classifier found in
    // the file. Left out when no test knows the file (there is no default):
    // to a client, present means found. (A file an older classifier read is
    // Rereading and is sent to no client until this one has read it.)
    if (e.kind == ModelKind::LoRA) {
        if (e.lora_arch)
            j["arch"] = std::string(foxburrow::family_to_string(*e.lora_arch));
    }
    // A distilled MOSS DiT (a baked file, or the virtual variant) runs its own
    // step count, CFG 1 and Euler whatever is asked: the bot records those on
    // the queue row.
    if constexpr (requires { e.moss_steps; })
        if (e.kind == ModelKind::MossDiT && e.moss_steps > 0) j["steps"] = e.moss_steps;
}

// Slim serializer — the DEFAULT wire contract for the REST list endpoints and
// the WS inventory frames. Identity only; deliberately omits `size`, `status`
// (slim paths are Ready-filtered at the registry, so it's always "ready") and
// the heavy `sha256_data`/`metadata` blob. ~150–200 B/item vs ~2 KB for the
// full form. Full metadata is fetched on demand per item via /…/detail.
nlohmann::json entry_to_slim_json(const ModelEntry& e) {
    nlohmann::json j;
    entry_fill_identity(j, e);
    return j;
}

nlohmann::json entry_to_slim_json(const ModelIdentity& e) {
    nlohmann::json j;
    entry_fill_identity(j, e);
    return j;
}

// Full serializer — identity plus size, granular hash status and the
// data-section hash. Served by the `?full=1` debug escape on the list
// endpoints, and the base of the /…/detail answer.
nlohmann::json entry_to_json(const ModelEntry& e) {
    nlohmann::json j;
    entry_fill_identity(j, e);
    j["size"] = e.size_bytes;
    if (!e.sha256_data.empty()) {
        j["sha256_data"] = e.sha256_data;   // kohya/AddNet/civitai AutoV2
    }
    j["status"] =
        // (Rereading is "pending" to a client that asked for unhashed files: no new word)
        e.status == HashStatus::Pending || e.status == HashStatus::Rereading ? "pending" :
        e.status == HashStatus::Hashing ? "hashing" :
        e.status == HashStatus::Ready   ? "ready" :
        e.status == HashStatus::Failed  ? "failed" : "unknown";
    return j;
}

// The full form plus the file's kohya `__metadata__` object, read from the
// file's header for this one answer (present iff the file has one). Only the
// detail endpoint uses it: a listing would read every header on the host.
nlohmann::json entry_to_detail_json(const ModelEntry& e) {
    nlohmann::json j = entry_to_json(e);
    const std::string metadata = ModelRegistry::read_metadata_json(e.path);
    if (!metadata.empty()) {
        try {
            j["metadata"] = nlohmann::json::parse(metadata);
        } catch (...) {
            j["metadata_raw"] = metadata;
        }
    }
    return j;
}

nlohmann::json entries_to_json(const std::vector<ModelEntry>& entries) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries) arr.push_back(entry_to_json(e));
    return arr;
}

nlohmann::json entries_to_slim_json(const std::vector<ModelEntry>& entries) {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries) arr.push_back(entry_to_slim_json(e));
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
    // replace-on-bad-UTF-8: one non-UTF-8 model/LoRA filename made dump() throw
    // and the connection close with no response.
    res.body() = body.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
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
template <class Body>
std::string extract_api_token(
    const http::request<Body>& req,
    const RequestParams& query)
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
template <class Body>
bool auth_ok(
    const std::string& server_token,
    const http::request<Body>& req,
    const RequestParams& query)
{
    if (server_token.empty()) return true;
    const std::string supplied = extract_api_token(req, query);
    if (supplied.empty()) return false;
    return constant_time_eq(supplied, server_token);
}

// Standardised error envelope (`extra`: fields the refusal adds to it).
http::response<http::string_body> make_error_response(
    unsigned version, bool keep_alive, http::status status,
    std::string message, std::string code, const nlohmann::json& extra = nlohmann::json::object())
{
    http::response<http::string_body> res{status, version};
    res.set(http::field::server, "foxburrow-cpp/0.1");
    res.set(http::field::content_type, "application/json");
    res.keep_alive(keep_alive);
    nlohmann::json body;
    body["error"] = std::move(message);
    if (!code.empty()) body["code"] = std::move(code);
    body.update(extra);
    res.body() = json_dump(body);   // error text often embeds a path: never let one bad byte throw here
    res.prepare_payload();
    return res;
}

// Parse A1111-style <lora:name[:weight]> tags out of a prompt. Returns the
// stripped prompt + the LoRA list. Default weight = 1.0 if omitted.
std::pair<std::string, std::vector<LoraRequest>> extract_loras(const std::string& prompt) {
    std::vector<LoraRequest> loras;
    // Weight is any text up to '>' — std::stof below parses the leading float.
    // This matches A1111 (and the bot's own <lora:…> regex): the multiplier may
    // be NEGATIVE (e.g. slider LoRAs at -5) or decimal. The old pattern only
    // accepted [0-9]+\.?[0-9]* , so a tag like <lora:name:-5> failed to match
    // entirely → the LoRA was silently dropped and the tag leaked into the
    // prompt as literal text.
    static const std::regex re(R"(<lora:([^:>]+)(?::([^>]+))?>)",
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
        l.scale = 1.0f;
        if (m[2].matched && !m[2].str().empty()) {
            try {
                // std::stof parses the leading float, so a multi-weight form
                // like name:1.0:0.5 (te:unet) takes the first, as A1111 does.
                l.scale = std::stof(m[2].str());
            } catch (const std::exception&) {
                l.scale = 1.0f;   // non-numeric weight → default, lenient like A1111
            }
            if (!std::isfinite(l.scale))
                throw BadParamError("prompt", "LoRA scale must be finite", 0);
        }
        loras.push_back(std::move(l));
        it += m.position() + m.length();
    }
    out.append(it, end);
    // Trim double spaces left behind by tag removal.
    static const std::regex multispace(R"( {2,})");
    out = std::regex_replace(out, multispace, " ");
    return {out, loras};
}

// Reject init_image / init_mask for a family whose pipeline never reads them.
//
// Z-Image and Flux2 contain ZERO references to init_image, so img2img, inpaint
// and enhance requests to either were rendered as pure txt2img and returned
// SUCCESS -- the caller got a plausible image for their prompt and no signal
// that the thing they supplied had been discarded. Round 4 closed exactly this
// shape for samplers and schedulers; this is the same defect one parameter over.
//
// Keyed on FamilyTraits rather than a list here, so a family that gains img2img
// flips one registration field instead of needing someone to remember this site.
void validate_init_image_support(const GenerateParams& p, ModelFamily family) {
    // Reference pictures are MiniMax-H3's ref2va input and a MOSS-Image edit
    // LoRA's (MossPipeline::kMaxReferences of them, beside a source image or
    // none), and nothing else's. An H3 request is either that or a keyframe
    // (fl2va) one.
    if (!p.ref_images.empty() && family == ModelFamily::Moss) {
        if (!moss_edit_available())
            throw BadParamError("ref_images_b64", "this burrow has no MOSS-Image edit adapter and takes no "
                                "reference pictures", 0);
        if (p.ref_images.size() > MossPipeline::kMaxReferences)
            throw BadParamError("ref_images_b64", "a MOSS-Image request takes at most " +
                std::to_string(MossPipeline::kMaxReferences) + " reference pictures", 0);
        // (its header only: a picture that is not one is refused here, not after admission)
        for (std::size_t index = 0; index < p.ref_images.size(); ++index) {
            try {
                (void)plan_image_decode(p.ref_images[index].data(), p.ref_images[index].size());
            } catch (const std::exception& error) {
                throw BadParamError("ref_images_b64", "reference picture " + std::to_string(index + 1) +
                                    " is not a readable image: " + error.what(), 0);
            }
        }
    } else if (!p.ref_images.empty()) {
        if (family != ModelFamily::MinimaxH3)
            throw BadParamError("ref_images_b64",
                std::string(family_to_string(family)) + " takes no reference pictures: "
                "they are the input of a MiniMax-H3 ref2va model or a MOSS-Image edit LoRA", 0);
        if (!p.init_image.empty() || !p.end_image.empty())
            throw BadParamError("ref_images_b64",
                "reference pictures cannot be combined with a first or last frame", 0);
    }
    if (p.init_image.empty() && p.init_mask.empty()) return;
    const auto* t = FamilyRegistry::instance().find(family);
    if (!t || t->accepts_init_image) return;
    throw BadParamError("init_image",
        std::string(family_to_string(family)) + " does not implement img2img: it "
        "has no init_image path, so the supplied image would be ignored and a "
        "plain txt2img returned", 0);
}

void validate_enhance_upscaler(const GenerateParams& p, ModelFamily family) {
    // SDXL ONLY. The rule below is a property of SDXL's enhance DAG, but the
    // check ran family-agnostically at submit — so it rejected Anima enhance
    // requests whose latent path is fully implemented, making a working feature
    // unreachable from the API. Every other family either has no enhance DAG at
    // all (in which case nothing reaches here) or has one that accepts a latent
    // upscaler, so gating on SDXL is both necessary and sufficient.
    if (family != ModelFamily::SDXL) return;
    const bool enhance = p.wants_hires()
                      && !p.init_image.empty() && p.init_mask.empty();
    if (!enhance) return;
    if (!p.hires_upscaler.empty() && p.hires_upscaler != "latent") return;
    // ENHANCE has no base latent to interpolate — the supplied image IS the base,
    // and its DAG goes source -> ESRGAN -> encode with no base denoise. The latent
    // upscaler, which txt2img-hires supports and which "" selects by default, is
    // not a meaningful mode here. Rejected at submit with a named parameter,
    // rather than letting generate_hires_pre throw mid-DAG once the source decode
    // has already burned GPU time.
    throw BadParamError("hires_upscaler",
        "enhance (hires on a supplied image, no mask) requires a pixel-space "
        "upscaler; 'latent' and the empty default are only valid for txt2img hires", 0);
}

// Build a GenerateParams from a parsed query string. Shared by the legacy
// sync /generate endpoint and the async /jobs/generate submitter.
GenerateParams parse_generate_query(
    const RequestParams& q)
{
    GenerateParams g;
    g.model = get_or<std::string>(q, "model", "");
    g.model_sha256 = get_or<std::string>(q, "model_sha256", "");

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
    // Per-request TEXT ENCODER override (H3): bare filename only, same
    // sanitisation as `vae` -- no path separators, so a caller cannot reach
    // arbitrary files. Empty / absent = INI default.
    {
        auto te = get_or<std::string>(q, "text_encoder", "");
        if (!te.empty() && te.find('/') == std::string::npos &&
            te.find('\\') == std::string::npos && te.find("..") == std::string::npos)
        {
            g.text_encoder_override = std::move(te);
        }
    }
    // Per-request First-Block-Cache override: "fbcache" = true|1|on|yes or
    // false|0|off|no. Absent or unrecognised = unset (family INI default).
    {
        const std::string v = foxburrow::ascii_lower(get_or<std::string>(q, "fbcache", ""));
        if (v == "true" || v == "1" || v == "on" || v == "yes")        g.fbcache_override = 1;
        else if (v == "false" || v == "0" || v == "off" || v == "no")  g.fbcache_override = 0;
    }
    // Per-request VAE compute dtype override (benchmarking knob):
    //   ?vae_dtype=fp16|bf16|fp32   (empty = use [vae] config default)
    g.vae_dtype = get_or<std::string>(q, "vae_dtype", "");

    // No prompt-length ceiling here by owner ruling (2026-09-03): the bot owns
    // the limit (image jobs only, FoxGenerate); the burrow accepts any length.
    auto [stripped_pos, prompt_loras] =
        extract_loras(get_or<std::string>(q, "prompt", "a photo of a cat"));
    g.positive_prompt = std::move(stripped_pos);
    g.negative_prompt = get_or<std::string>(q, "negative", "");
    g.loras = std::move(prompt_loras);
    // BOUNDED, like regions / composable subprompts / prompt chunks. extract_loras
    // pushes one entry per `<lora:...>` match with no cap, and the bake then
    // iterates the WHOLE stack for every module and every candidate key — so a
    // prompt repeating one tag 500 times pays 500x the per-module scan, and an
    // at-output stack holds 500 sets of factors resident.
    //
    // Cap only, deliberately NOT dedup: a repeated name with different weights is
    // a legitimate (if odd) request whose meaning is the sum, and silently
    // collapsing it would change output rather than reject it.
    if (g.loras.size() > kMaxLoras)
        throw BadParamError("prompt",
            "prompt requests " + std::to_string(g.loras.size())
            + " <lora:...> tags, limit is " + std::to_string(kMaxLoras), 0);

    g.width  = get_or<int>(q, "width",  kDefaultGenWidth);
    g.height = get_or<int>(q, "height", kDefaultGenHeight);
    // Finding C: bound width/height BEFORE any round8/round16 or w*h*channels
    // multiply so a hostile huge value can't overflow a signed int. Reject
    // <=0 or > max_output_edge_limit(). Valid sizes (1024², 1536², 4096², …) pass
    // untouched — the round8 result for normal sizes is unchanged.
    // Lower bound is kMinGenEdge, not 1. Downstream geometry rounds DOWN to a
    // multiple of 64 in four places that must stay in lockstep (the SDXL hires
    // target, its resume check, and two decomposer sites), so anything under 64
    // floors to a 0x0 target — an empty tensor, not an error. Flooring a subset
    // of those sites would break their agreement, so the bound belongs here at
    // the boundary, where it is checked once.
    if (g.width < kMinGenEdge || g.width > max_output_edge_limit())
        throw BadParamError("width",
            "width out of range (" + std::to_string(kMinGenEdge) + ".."
            + std::to_string(max_output_edge_limit()) + ")", 0);
    if (g.height < kMinGenEdge || g.height > max_output_edge_limit())
        throw BadParamError("height",
            "height out of range (" + std::to_string(kMinGenEdge) + ".."
            + std::to_string(max_output_edge_limit()) + ")", 0);
    // BOUNDED, like width/height above and frames/fps below. `steps` becomes the
    // denoise loop trip count, and NOTHING interrupts a running stage — the stall
    // watchdog releases the lane slot while the thread keeps spinning (see
    // work_queue.cpp's own note), and GpuRunner is one synchronous thread per
    // lane over a queue inbox. So a single request with an absurd step count
    // wedges that card for the life of the process and everything placed
    // afterwards queues behind it forever. This was the one unbounded numeric in
    // the block, sitting between two checks that carry explicit "bound it BEFORE
    // any multiply" comments.
    g.steps  = get_or<int>(q, "steps", 20);
    if (g.steps <= 0 || g.steps > kMaxSteps)
        throw BadParamError("steps",
            "steps out of range (1.." + std::to_string(kMaxSteps) + ")", 0);
    g.cfg_scale = get_or<float>(q, "cfg", 3.5f);
    g.seed = get_or<int64_t>(q, "seed", -1);

    // Variation seed (A1111 "subseed", Forge "variation_seed"). The bot
    // sends `subseed` + `subseed_strength`; accept both spellings.
    {
        int64_t sub = -1;
        if (auto it = q.find("subseed");        it != q.end()) sub = guarded_stoll("subseed", it->second);
        else if (auto it2 = q.find("variation_seed"); it2 != q.end()) sub = guarded_stoll("variation_seed", it2->second);
        q.accept("variation_seed");   // the other spelling of subseed: a client may write both
        g.subseed = sub;
    }
    {
        float strength = 0.0f;
        if (auto it = q.find("subseed_strength"); it != q.end()) strength = guarded_stof("subseed_strength", it->second);
        else if (auto it2 = q.find("variation_strength"); it2 != q.end()) strength = guarded_stof("variation_strength", it2->second);
        q.accept("variation_strength");
        g.subseed_strength = std::clamp(strength, 0.0f, 1.0f);
    }

    // ---- Video (Wan) params. Ignored by every still-image family, so they are
    // parsed unconditionally rather than behind a family probe (the family is
    // not resolved until the checkpoint lookup a few frames up the stack).
    // Geometry is NOT validated to Wan's /32 + 4n+1 grid here: WanPipeline snaps
    // it (wan_snap_geometry) so an off-grid request degrades instead of 400ing.
    g.frames   = get_or<int>(q, "frames", 121);
    g.fps      = get_or<int>(q, "fps", 24);
    g.video_cq = get_or<int>(q, "cq", 23);
    g.flow_shift = get_or<float>(q, "shift", 0.0f);   // 0 = family default
    // One pass or two (pipeline.hpp): 0 = by size, 1, 2. refine_*: MiniMax-H3's
    // second pass, 0 = [minimax_h3]'s values.
    g.passes       = get_or<int>(q, "passes", 0);
    g.refine_steps = get_or<int>(q, "refine_steps", 0);
    g.refine_sigma = get_or<float>(q, "refine_sigma", 0.0f);
    if (g.passes < 0 || g.passes > 2)
        throw BadParamError("passes", "passes must be 0 (by size), 1 or 2", 0);
    if (g.refine_steps < 0 || g.refine_steps > 100)
        throw BadParamError("refine_steps", "refine_steps out of range (0..100)", 0);
    if (g.refine_sigma < 0.0f || g.refine_sigma >= 1.0f)
        throw BadParamError("refine_sigma", "refine_sigma must be 0 (the default) or below 1", 0);
    if (g.frames <= 0 || g.frames > kMaxVideoFrames)
        throw BadParamError("frames",
            "frames out of range (1.." + std::to_string(kMaxVideoFrames) + ")", 0);
    if (g.fps <= 0 || g.fps > 240)
        throw BadParamError("fps", "fps out of range (1..240)", 0);
    if (g.video_cq < 0 || g.video_cq > 51)
        throw BadParamError("cq", "cq out of range (0..51)", 0);

    g.vae_tile_size    = parse_tile_size(q);
    g.vae_tile_overlap = get_or<int>(q, "tile_overlap", 8);
    const int max_tile_overlap = max_output_edge_limit() / 8;
    if (g.vae_tile_overlap < 0 || g.vae_tile_overlap > max_tile_overlap)
        throw BadParamError("tile_overlap",
            "tile_overlap out of range (0.." + std::to_string(max_tile_overlap)
            + " latent units)", 0);
    // 0 = "client said nothing", so the configured vae_tile_batch applies.
    // This defaulted to a concrete 1 and the resolver treats `<= 1` as unset, so
    // an explicit ?tile_batch=1 was indistinguishable from absence and got
    // overwritten by the config — tile_batch=1 (no tile batching) was simply not
    // selectable. The sibling upscale_tile_batch already uses 0-as-unset; this
    // was the odd one out.
    g.vae_tile_batch     = std::max(0, get_or<int>(q, "tile_batch",     0));
    g.vae_enc_tile_batch = std::max(0, get_or<int>(q, "enc_tile_batch", 0));

    g.hires_upscale  = get_or<float>(q, "hires_upscale", 1.0f);
    // Finding C: the post-hires-upscale edge must also stay within bounds so
    // width*hires (and width*height*channels at the hires resolution) can't
    // overflow. A normal hires (e.g. 1024 * 2.0 = 2048) passes; a hostile
    // combination (huge width * large upscale) is rejected here.
    if (g.wants_hires()) {
        const double up = static_cast<double>(g.hires_upscale);
        // (the rounded size, as the pre-checks price it: a ratio of hires_width/width
        // read as a float lands a hair over an exact edge, 2048.00002)
        if (!std::isfinite(up) || up <= 0.0 || up > static_cast<double>(max_output_edge_limit()) ||
            std::lround(g.width  * up) > max_output_edge_limit() ||
            std::lround(g.height * up) > max_output_edge_limit()) {
            throw BadParamError("hires_upscale",
                "hires output edge exceeds max (" + std::to_string(max_output_edge_limit()) + ")", 0);
        }
    }
    // An explicit hires target: the end size the client wants (read by MOSS only;
    // the other families size their hires pass by the ratio). It comes with the
    // ratio (hires_upscale > 1), both sides positive multiples of 16 within the
    // output edge limit and no smaller than the base. The pixel pre-checks price
    // it as the size MOSS renders (priced_generate_size); the ratio's own edge
    // check still applies.
    g.hires_width  = get_or<int>(q, "hires_width", 0);
    g.hires_height = get_or<int>(q, "hires_height", 0);
    if (g.hires_width || g.hires_height) {
        const int lim = static_cast<int>(max_output_edge_limit());
        if (g.hires_width <= 0 || g.hires_height <= 0 || g.hires_width % 16 || g.hires_height % 16 ||
            g.hires_width > lim || g.hires_height > lim)
            throw BadParamError("hires_width",
                "hires_width/hires_height must both be positive multiples of 16 up to " + std::to_string(lim), 0);
        if (!g.wants_hires())
            throw BadParamError("hires_width", "hires_width/hires_height need hires_upscale > 1", 0);
        if (g.hires_width < g.width || g.hires_height < g.height)
            throw BadParamError("hires_width", "hires_width/hires_height may not be smaller than the base size", 0);
    }
    g.hires_steps    = get_or<int>(q, "hires_steps", 0);
    // 0 = "inherit req.steps", so only a positive value is bounded here.
    if (g.hires_steps < 0 || g.hires_steps > kMaxSteps)
        throw BadParamError("hires_steps",
            "hires_steps out of range (0.." + std::to_string(kMaxSteps) + ")", 0);
    g.hires_denoise  = get_or<float>(q, "hires_denoise", 0.5f);
    g.hires_upscaler = get_or<std::string>(q, "hires_upscaler", "");
    // (The enhance/latent-upscaler check does NOT belong here — see
    // validate_enhance_upscaler. This function default-constructs its
    // GenerateParams and never assigns init_image/init_mask; every caller fills
    // them AFTERWARDS, so a check on them here can only ever read empty and was
    // dead code.)

    g.cache_interval       = get_or<int>(q, "cache_interval", 0);
    // -1 = "client said nothing", so the [defaults] cache_branch_id can be
    // applied downstream. Defaulting to a CONCRETE 1 here made the two
    // indistinguishable, which is why that config key only ever took effect on
    // the one path that happened to overwrite it. Range-checked once it is known
    // to be a real request; the resolver clamps the configured value.
    g.cache_branch_id      = get_or<int>(q, "cache_branch", -1);
    if (g.cache_branch_id >= 0) g.cache_branch_id = std::clamp(g.cache_branch_id, 0, 2);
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
        auto sch = get_or<std::string>(q, "scheduler", "");
        // A1111 spells the schedule into the sampler name ("DPM++ 2M Karras").
        // When the whole string is not a sampler but its last word is a
        // scheduler, split it; an explicit scheduler field still wins.
        // Rejected as an invalid sampler, three Telegram jobs failed terminal
        // on 2026-09-23.
        if (!s.empty() && !parse_sampler(s)) {
            const auto space = s.find_last_of(' ');
            if (space != std::string::npos) {
                const auto head = s.substr(0, space), tail = s.substr(space + 1);
                if (parse_sampler(head) && parse_scheduler(tail)) {
                    s = head;
                    if (sch.empty()) sch = tail;
                }
            }
        }
        if (!s.empty()) g.sampler = std::move(s);
        if (!sch.empty()) {
            g.scheduler = std::move(sch);
            g.scheduler_requested = true;
        }
    }

    // ---- Inpainting params (A1111/Forge-compatible) ----
    // The mask itself is sent via `mask_b64` (base64-encoded PNG). For HTTP
    // /api/v1/jobs/img2img and WS submit_img2img, the init image still
    // arrives via the existing binary-attachment path; only the mask is
    // base64-inlined.
    // Decode RFC 4648 base64 (with optional padding). Whitespace tolerated.
    // Inline impl to avoid pulling a dep just for this.
    const auto decode_b64 = [](std::string_view s) {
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
        return out;
    };
    {
        auto it = q.find("mask_b64");
        if (it != q.end() && !it->second.empty()) g.init_mask = decode_b64(it->second);
    }
    // ---- reference pictures (MiniMax-H3 ref2va, MOSS-Image edit) ----
    // `ref_images_b64`: the encoded pictures (PNG/JPEG/WebP), base64, separated
    // by commas, in the order the prompt names them (<Picture 1>, ...).
    // (checked here, for whatever the request is: a family that reads no
    // reference pictures ignores it, and still does not take a size that is none)
    g.ref_max_edge = get_or<int>(q, "ref_max_edge", 0);
    if (g.ref_max_edge != 0 && (g.ref_max_edge < 256 || g.ref_max_edge > MossPipeline::kMaxReferenceEdge))
        throw BadParamError("ref_max_edge", "a reference picture is read at a longer edge of 256 to " +
            std::to_string(MossPipeline::kMaxReferenceEdge) + " pixels", g.ref_max_edge);
    {
        auto it = q.find("ref_images_b64");
        if (it != q.end() && !it->second.empty()) {
            const std::string_view all = it->second;
            for (std::size_t begin = 0; begin <= all.size();) {
                const auto end = std::min(all.find(',', begin), all.size());
                if (end > begin) {
                    auto bytes = decode_b64(all.substr(begin, end - begin));
                    if (bytes.empty())
                        throw BadParamError("ref_images_b64", "a reference picture did not decode from base64", 0);
                    if (g.ref_images.size() == GenerateParams::kMaxRefImages)
                        throw BadParamError("ref_images_b64", "at most " +
                            std::to_string(GenerateParams::kMaxRefImages) + " reference pictures", 0);
                    g.ref_images.emplace_back(std::move(bytes));
                }
                begin = end + 1;
            }
        }
    }
    g.inpaint_fill              = std::clamp(get_or<int>(q, "inpaint_fill", 0), 0, 3);
    g.mask_blur                 = std::max(0, get_or<int>(q, "mask_blur", 10));
    g.inpaint_full_res          = get_or<int>(q, "inpaint_full_res", 1) != 0;
    // Bounded at BOTH ends. The floor alone left the ceiling open, and this
    // value is added to a crop box in crop_region(); padding beyond the largest
    // image we accept cannot mean anything, since it clamps to W/H regardless.
    g.inpaint_full_res_padding  = std::clamp(
        get_or<int>(q, "inpaint_full_res_padding", 32), 0, kMaxOutputEdgeHard);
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

// Acceptance-time gate (plan Tier 3, E6): the burrow accepts no work for a model, LoRA or embedding that is
// not hashed and ready, and refuses it AT ONCE; nothing waits for a file after acceptance. Returns the
// refusal, or nullopt when every referenced file is Ready and of the job's family.
//
// find_checkpoint/find_lora resolve Ready entries only, so a file on disk that is still to be hashed (or
// read again by this classifier) misses exactly as a name never seen does, and is refused with the same
// code and text. The one difference is silent: such a file is moved to the front of the hash queue
// (prioritize_known), so the next ask finds it. An empty model is given the burrow's default checkpoint
// here (default_checkpoint), written into the request.
//
// Also rewrites each <lora:sha256=HEX> reference to that file's current name,
// which is why `p` is not const: every submit path calls this before queuing.
std::optional<IntakeRefusal> validate_models_ready(
    Dispatcher& dispatcher, GenerateParams& p)
{
    ModelRegistry& reg = dispatcher.registry();
    const auto unknown = [&](const std::string& key, std::string text) {
        reg.prioritize_known(key, p.ns);
        return IntakeRefusal{RefusalCode::ModelNotReady, std::move(text)};
    };
    // (the job's family, for its LoRAs: the named checkpoint's, else the default one's)
    std::optional<foxburrow::ModelFamily> family;
    std::optional<ModelEntry> default_model;
    std::optional<ModelEntry> model_entry;   // (the model the job runs: the named one, else the default)
    std::vector<std::filesystem::path> used;   // (noted as used today once every file of the job is found ready)
    if (!p.model.empty()) {
        auto c = reg.find_checkpoint(p.model);
        if (!c)
            return unknown(p.model, "checkpoint '" + p.model +
                                    "' is not available (unknown or not finished hashing)");
        // The file under the name must be the one the client chose: a file
        // replaced on disk before the bot heard of it is another model.
        if (!foxburrow::sha256_is_requested(p.model_sha256, c->sha256)) {
            return IntakeRefusal{RefusalCode::ModelNotReady, "checkpoint '" + p.model + "' on this burrow is file "
                                 + c->sha256 + ", not the requested " + p.model_sha256};
        }
        family = family_of(c->kind);
        used.push_back(c->path);
        model_entry = std::move(c);
    } else {
        // No model named: the burrow's default, chosen here and nowhere later (written into the request
        // below, once the embedding rules, which ask for a named model, have had the request as sent).
        default_model = reg.default_checkpoint();
        if (!default_model) return IntakeRefusal{RefusalCode::ModelNotReady, "no checkpoints in registry"};
        family = family_of(default_model->kind);
        used.push_back(default_model->path);
        model_entry = default_model;
    }
    // What the request asks of its family (a source image, references, an enhance pass): here, with
    // the family of the model the job RUNS, the default one's when it named none; and before anything
    // of the job is noted as used. (Both throw BadParamError, which every submitter answers.)
    validate_init_image_support(p, *family);
    validate_enhance_upscaler(p, *family);
    // The pixel upscaler of a hires pass, in the families whose hires pass runs one: a unit like the
    // rest, named by the request ("latent" and no name are the latent pass, which uses none).
    const bool upscaler_stage = (*family == foxburrow::ModelFamily::SDXL || *family == foxburrow::ModelFamily::Anima ||
                                 *family == foxburrow::ModelFamily::Moss) &&
                                p.wants_hires() && !p.hires_upscaler.empty() &&
                                p.hires_upscaler != "latent";
    if (upscaler_stage) {
        if (auto why = resolve_side_unit(reg, foxburrow::ModelKind::Upscaler, "upscaler", p.hires_upscaler))
            return why;
    }
    // The family's own files (its text encoder, VAE, adapters; the parts a LoRA or a reference picture
    // brings in): resolve_bundle, the answer the job's preparation takes its files from. One that is
    // not ready refuses the job here, and is hashed first when the burrow has it.
    {
        const auto parts = foxburrow::resolve_bundle(reg, *model_entry, dispatcher.bundle_ask_for(p));
        if (!parts.missing.empty()) {
            if (!parts.missing_file.empty()) reg.prioritize(parts.missing_file);
            return IntakeRefusal{RefusalCode::ModelNotReady, parts.missing};
        }
        for (auto& file : parts.files()) used.push_back(std::move(file));
    }
    for (auto& l : p.loras) {
        if (l.name.empty()) continue;
        std::optional<ModelEntry> lora;
        // <lora:sha256=HEX:w> addresses the file by content. Swap in the
        // entry's current name here, once, so every later stage (plans, bake
        // keys, labels, logs) sees an ordinary name and a renamed file still
        // resolves.
        if (l.name.size() > kLoraShaPrefix.size() && foxburrow::ascii_istarts_with(l.name, kLoraShaPrefix)) {
            const std::string hex(std::string_view(l.name).substr(kLoraShaPrefix.size()));
            lora = reg.find_lora_by_sha256(hex, p.ns);
            if (!lora) return unknown(hex, "lora 'sha256=" + hex + "' is not available on this burrow");
            l.name = lora->name;
        } else {
            lora = reg.find_lora(l.name, p.ns);
            if (!lora)
                return unknown(l.name, "lora '" + l.name +
                                       "' is not available (unknown or not finished hashing)");
        }
        // A LoRA of another family is refused here, at the door, not after acceptance. bad_params: the
        // code training gives a family mismatch; a hash has one family on every burrow.
        if (family)
            if (auto why = foxburrow::lora_family_refusal(*lora, l.name, *family))
                return IntakeRefusal{RefusalCode::BadParams, std::move(*why)};
        used.push_back(lora->path);
    }
    if (auto why = resolve_prompt_embeddings(reg, p)) return IntakeRefusal{RefusalCode::ModelNotReady, std::move(*why)};
    if (default_model) p.model = default_model->name;
    reg.note_used(used);
    return std::nullopt;
}

std::optional<IntakeRefusal> resolve_side_unit(ModelRegistry& reg, foxburrow::ModelKind kind,
                                               std::string_view word, std::string& name)
{
    if (name.empty()) name = foxburrow::default_unit_name(kind);
    if (name.empty()) {
        // (none ready: whichever are on disk go to the front of the hash queue)
        for (const auto& on_disk : reg.unit_names(kind)) reg.prioritize_known(on_disk);
        return IntakeRefusal{RefusalCode::ModelNotReady, "no " + std::string(word) + " is available on this burrow"};
    }
    if (reg.find_ready(kind, name)) return std::nullopt;
    reg.prioritize_known(name);
    return IntakeRefusal{RefusalCode::ModelNotReady, std::string(word) + " '" + name +
                                            "' is not available (unknown or not finished hashing)"};
}

// <emb:SHA256> names a standalone textual-inversion embedding by content.
// Each tag becomes prompt_embedding_word(hash) — with a space either side, so
// it is a word of its own whatever it touched — and the hash is listed once in
// p.embeddings. Every prompt text a job reads (schedules, AND parts, regions,
// hires) is cut from these two strings, so this one rewrite reaches them all.
// A tag that is not 64 hex digits is left as typed, the way a name nothing
// knows is text. SDXL only: the vectors are CLIP-L's and CLIP-G's.
std::optional<std::string> resolve_prompt_embeddings(ModelRegistry& reg, GenerateParams& p) {
    constexpr std::string_view kOpen = "<emb:";
    std::optional<std::string> refusal;
    const auto rewrite = [&](std::string& text) {
        if (text.find('<') == std::string::npos) return;
        std::string out;
        std::size_t from = 0;
        for (;;) {
            std::size_t at = std::string::npos;
            for (std::size_t i = text.find('<', from); i != std::string::npos; i = text.find('<', i + 1))
                if (foxburrow::ascii_istarts_with(std::string_view(text).substr(i), kOpen)) {
                    at = i;
                    break;
                }
            if (at == std::string::npos) break;
            const std::size_t hex_at = at + kOpen.size();
            const std::size_t close = hex_at + 64;
            const bool tag = close < text.size() && text[close] == '>' &&
                std::all_of(text.begin() + static_cast<std::ptrdiff_t>(hex_at),
                            text.begin() + static_cast<std::ptrdiff_t>(close),
                            [](char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; });
            if (!tag) {
                out.append(text, from, hex_at - from);
                from = hex_at;
                continue;
            }
            const std::string hash = foxburrow::ascii_lower(std::string_view(text).substr(hex_at, 64));
            if (!refusal && !reg.find_embedding(hash, p.ns))
                refusal = "embedding 'sha256=" + hash + "' is not available on this burrow";
            if (std::find(p.embeddings.begin(), p.embeddings.end(), hash) == p.embeddings.end())
                p.embeddings.push_back(hash);
            out.append(text, from, at - from);
            out += ' ';
            out += foxburrow::prompt_embedding_word(hash);
            out += ' ';
            from = close + 1;
        }
        if (from == 0) return;
        out.append(text, from, std::string::npos);
        text = std::move(out);
    };
    rewrite(p.positive_prompt);
    rewrite(p.negative_prompt);
    if (refusal) return refusal;
    if (p.embeddings.empty()) return std::nullopt;
    if (p.embeddings.size() > foxburrow::kMaxPromptEmbeddings)
        return "the prompts name " + std::to_string(p.embeddings.size()) +
               " embeddings, limit is " + std::to_string(foxburrow::kMaxPromptEmbeddings);
    // (an empty model is whichever checkpoint the dispatcher picks later, of
    // any family: a request naming embeddings names its checkpoint)
    if (p.model.empty())
        return "a request naming embeddings (<emb:...>) must name its SDXL checkpoint";
    if (const auto entry = reg.find_checkpoint(p.model); entry && family_of(entry->kind) != ModelFamily::SDXL)
        return "embeddings (<emb:...>) are for SDXL models; '" + p.model + "' is not one";
    // The vectors are read now, before the job is accepted: a file removed or
    // changed later cannot fail it.
    auto vectors = std::make_shared<std::vector<foxburrow::SdxlPromptEmbedding>>();
    for (const auto& hash : p.embeddings) {
        try {
            const auto file = reg.find_embedding(hash, p.ns);
            if (!file) return "embedding 'sha256=" + hash + "' is not available on this burrow";
            vectors->push_back(foxburrow::load_prompt_embedding(file->path, hash));
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
    }
    p.embedding_vectors = std::move(vectors);
    return std::nullopt;
}

// Each composed write gets one deadline, including partial socket writes.
template <typename Message>
void write_http(tcp::socket& socket, Message& message, beast::error_code& ec) {
    foxburrow::SocketDeadline deadline(socket, std::chrono::seconds(kSocketIoTimeoutSeconds));
    http::write(socket, message, ec);
}

// A BODY IS ASKED FOR ONLY WHEN IT WILL BE READ (RFC 9110 10.1.1): a client that sent
// "Expect: 100-continue" waits for this before it sends the body, and one answered
// with a final status instead (a LoRA already present, a refusal) sends none. Called
// by an upload handler just before it reads the body.
void continue_if_expected(tcp::socket& socket, const http::request<http::empty_body>& req, beast::error_code& ec) {
    // (an HTTP/1.0 request's Expect is ignored: RFC 9110 10.1.1)
    if (req.version() < 11 || !foxburrow::ascii_iequals(req[http::field::expect], "100-continue")) return;
    http::response<http::empty_body> r{http::status::continue_, req.version()};
    write_http(socket, r, ec);
}

// Large retained results may take longer than one ordinary response deadline.
// Bound each progress operation while retaining the existing worker-pool cap.
void write_http_result(tcp::socket& socket,
                       http::response<http::vector_body<std::uint8_t>>& message,
                       beast::error_code& ec, const std::atomic<bool>& stopping) {
    http::response_serializer<http::vector_body<std::uint8_t>> serializer(message);
    serializer.limit(64 * 1024);
    while (!serializer.is_done()) {
        if (stopping.load(std::memory_order_acquire)) {
            ec = asio::error::operation_aborted;
            return;
        }
        foxburrow::SocketDeadline deadline(socket,
            std::chrono::seconds(kSocketIoTimeoutSeconds));
        const auto bytes = http::write_some(socket, serializer, ec);
        if (ec) return;
        if (bytes == 0 && !serializer.is_done()) {
            ec = asio::error::operation_aborted;
            return;
        }
    }
}

// Stream a `PUT /api/v1/loras/<name>` body straight to a temp file in the
// primary loras dir, then atomic-rename to "<name>.safetensors" so inotify
// picks it up and hashes + advertises it. The body is pumped in chunks
// (buffer_body) — a multi-hundred-MB LoRA never sits fully in RAM, so this
// route is exempt from the 64 MiB string_body cap that protects the JSON/image
// routes. `name` is a STEM (no extension / path separators). Returns true if
// the connection may be kept alive (body fully consumed, clean response),
// false if the caller should close the socket.
bool handle_lora_upload(Dispatcher& dispatcher,
                        tcp::socket& socket,
                        beast::flat_buffer& buf,
                        http::request_parser<http::empty_body>&& hparser_in,
                        const std::string& name,
                        const std::string& ns,
                        std::uint64_t conn_id)
{
    const unsigned version  = hparser_in.get().version();
    const bool keep_alive   = hparser_in.get().keep_alive();
    beast::error_code ec;

    auto send = [&](http::status st, bool ka, const nlohmann::json& body) {
        auto r = make_json_response<http::string_body>(version, ka, body);
        r.result(st);
        r.prepare_payload();
        write_http(socket, r, ec);
    };
    auto err_json = [](const std::string& msg, const std::string& code) {
        nlohmann::json j;
        j["ok"] = false; j["error"] = msg; j["code"] = code;
        return j;
    };

    // Validate the stem.
    if (name.empty()
        || name.find('/')  != std::string::npos
        || name.find('\\') != std::string::npos
        || name.find("..") != std::string::npos
        || name.ends_with(".safetensors")) {
        send(http::status::bad_request, false, err_json("bad lora name", "bad_args"));
        return false;   // body not consumed → close
    }

    const auto& dirs = dispatcher.registry().lora_dirs();
    if (dirs.empty()) {
        send(http::status::internal_server_error, false,
             err_json("no loras dir configured", "no_dir"));
        return false;
    }
    // (a namespaced client's LoRAs go in its namespace: model_registry.hpp "NAMESPACES")
    const std::filesystem::path dir  = foxburrow::namespace_dir(dirs.front(), ns);
    const std::filesystem::path dest = dir / (name + ".safetensors");

    std::error_code fec;
    if (std::filesystem::exists(dest, fec)) {
        send(http::status::conflict, false,
             err_json("a lora with that name already exists", "dest_exists"));
        return false;   // no clobber; body not consumed → close
    }
    std::filesystem::create_directories(dir, fec);
    const std::filesystem::path tmp =
        dir / (".upload-" + std::to_string(conn_id) + ".tmp");

    // Stream the body to the temp file in chunks (no full-RAM buffering).
    continue_if_expected(socket, hparser_in.get(), ec);
    if (ec) return false;
    http::request_parser<http::buffer_body> fp(std::move(hparser_in));
    fp.body_limit(16ULL * 1024 * 1024 * 1024);   // 16 GiB ceiling (abuse guard)

    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        send(http::status::internal_server_error, false,
             err_json("cannot open temp file", "io"));
        return false;
    }
    std::vector<char> chunk(256 * 1024);
    std::uint64_t total = 0;
    bool io_failed = false;
    {
    // Large streamed uploads have a finite ten-minute operation budget.
    foxburrow::SocketDeadline deadline(socket, std::chrono::minutes(10));
    while (!fp.is_done()) {
        fp.get().body().data = chunk.data();
        fp.get().body().size = chunk.size();
        http::read_some(socket, buf, fp, ec);
        if (ec == http::error::need_buffer) ec = {};   // buffer full, more to come
        if (ec) break;
        const std::size_t got = chunk.size() - fp.get().body().size;
        out.write(chunk.data(), static_cast<std::streamsize>(got));
        if (!out) { io_failed = true; break; }
        total += got;
    }
    }
    out.flush();
    out.close();

    if (ec || io_failed || !out) {
        std::filesystem::remove(tmp, fec);
        spdlog::warn("http[{}] lora upload '{}' failed mid-stream: {}",
                     conn_id, name, ec ? ec.message() : std::string("disk write error"));
        return false;   // socket / disk desynced → close
    }

    // Both digests in one read of the bytes just written: the registry takes them (adopt_written).
    // The answer waits for this read (from the page cache, the file having just been written: about a
    // second per GiB), and says then whether the LoRA is ready, as the private upload always has.
    const auto hashes = foxburrow::compute_safetensors_hashes(tmp);
    if (!hashes) {
        std::filesystem::remove(tmp, fec);
        send(http::status::unprocessable_entity, keep_alive,
             err_json("the upload is not a safetensors file", "bad_file"));
        return keep_alive;
    }
    // Atomic publish WITHOUT clobber: link temp → <name>.safetensors, which
    // fails with EEXIST if another upload of the same name landed first (the
    // exists() check above is a race between two concurrent PUTs; rename()
    // would have silently replaced the winner's bytes). Then the temp name is dropped.
    if (::link(tmp.c_str(), dest.c_str()) != 0) {
        const int e = errno;
        std::filesystem::remove(tmp, fec);
        if (e == EEXIST) {
            send(http::status::conflict, keep_alive,
                 err_json("a lora with that name already exists", "dest_exists"));
        } else {
            send(http::status::internal_server_error, keep_alive,
                 err_json(std::string("publish failed: ") + std::strerror(e), "io"));
        }
        return keep_alive;
    }
    std::filesystem::remove(tmp, fec);
    // READY WHEN SAID TO BE STORED: registered with the hashes just computed and read at once. Still
    // being read (a hasher took it first): "hashing", as before, and the inventory says when it is
    // ready. Bytes that are no LoRA (a checkpoint, an embedding) are not kept under a LoRA's name.
    const auto adoption = foxburrow::adopt_written(dest, *hashes);
    if (adoption == foxburrow::Adoption::Refused) {   // (removed by adopt_written)
        spdlog::warn("http[{}] lora upload '{}' refused: its bytes are no LoRA", conn_id, name);
        send(http::status::unprocessable_entity, keep_alive, err_json("the upload is not a LoRA", "bad_file"));
        return keep_alive;
    }
    const bool ready = adoption == foxburrow::Adoption::Ready;
    spdlog::info("http[{}] lora upload '{}' ({:.1f} MiB) -> {} ({})",
                 conn_id, name, total / 1048576.0, dest.string(), ready ? "ready" : "not ready yet");
    nlohmann::json ok;
    ok["ok"] = true; ok["name"] = name; ok["bytes"] = total; ok["status"] = ready ? "stored" : "hashing";
    ok["ready"] = ready;
    send(ready ? http::status::created : http::status::accepted, keep_alive, ok);
    return keep_alive;
}

// Stream a `PUT /api/v1/loras/private/<sha256>` body to this burrow's private
// LoRAs: the bot sends the LoRA a training run is to go on from to a burrow
// that does not have it. The name IS the content hash: the body is verified
// against it before it is published, and an upload of a LoRA that is already
// present succeeds without rewriting it. Same streaming and return contract
// as handle_lora_upload.
bool handle_private_lora_upload(tcp::socket& socket,
                                beast::flat_buffer& buf,
                                http::request_parser<http::empty_body>&& hparser_in,
                                const std::string& sha256,
                                const std::string& ns,
                                std::uint64_t conn_id)
{
    const unsigned version  = hparser_in.get().version();
    const bool keep_alive   = hparser_in.get().keep_alive();
    beast::error_code ec;
    auto send = [&](http::status st, bool ka, const nlohmann::json& body) {
        auto r = make_json_response<http::string_body>(version, ka, body);
        r.result(st);
        r.prepare_payload();
        write_http(socket, r, ec);
    };
    auto err_json = [](const std::string& msg, const std::string& code) {
        nlohmann::json j;
        j["ok"] = false; j["error"] = msg; j["code"] = code;
        return j;
    };

    std::filesystem::path dest;
    try {
        dest = foxburrow::private_lora_destination(sha256, ns);
    }
    catch (const std::exception& e) {
        send(http::status::bad_request, false, err_json(e.what(), "bad_args"));
        return false;   // body not consumed → close
    }
    // THE ONE VERDICT of the file at the place (lora_verdict: of the bytes there now only), for the early
    // answer, a duplicate upload's answer and the readiness said alike.
    const auto verdict = [&]() { return foxburrow::lora_verdict(dest, sha256); };
    std::error_code fec;
    // (a file at the place this burrow cannot read is REPLACED by the upload: the bytes sent are the ones it
    // lacks; a copy it wrote itself and still cannot read is refused below, so a sender's wait ends)
    // (ONE LOOK: the file there and its verdict, once; every early answer is of it)
    const std::optional<foxburrow::LoraVerdict> there =
        std::filesystem::exists(dest, fec) ? std::optional(verdict()) : std::nullopt;
    const bool replace_unreadable = there == foxburrow::LoraVerdict::Unreadable;
    if (there && !replace_unreadable) {
        const auto found = *there;
        if (found == foxburrow::LoraVerdict::Never) {
            // (a file at the place that will never be this LoRA, one a refusal could not remove)
            send(http::status::unprocessable_entity, false,
                 err_json("a file that is not this LoRA is kept under this hash here", "bad_file"));
            return false;   // body not consumed → close
        }
        nlohmann::json ok;
        ok["ok"] = true; ok["sha256"] = sha256; ok["status"] = "present";
        // (whether jobs may name it yet: the inventory says so when it is, if not now)
        ok["ready"] = found == foxburrow::LoraVerdict::Ready;
        send(http::status::ok, false, ok);
        return false;   // body not consumed → close
    }
    // (the size limit of what is sent for training, [training]
    // dataset_max_mib: named for the dataset, and the LoRA's limit too)
    const auto limit = foxburrow::training_tuning().dataset_max_bytes;
    const std::string what = "LoRA";
    if (const auto declared = hparser_in.content_length(); declared && *declared > limit) {
        send(http::status::payload_too_large, false,
             err_json("the " + what + " exceeds the size limit for training uploads ([training] dataset_max_mib)",
                      "body_too_large"));
        return false;
    }
    std::filesystem::create_directories(dest.parent_path(), fec);
    const std::filesystem::path tmp =
        dest.parent_path() / (".upload-" + std::to_string(conn_id) + ".tmp");

    continue_if_expected(socket, hparser_in.get(), ec);
    if (ec) return false;
    http::request_parser<http::buffer_body> fp(std::move(hparser_in));
    fp.body_limit(limit);
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
        send(http::status::internal_server_error, false, err_json("cannot open temp file", "io"));
        return false;
    }
    std::vector<char> chunk(256 * 1024);
    std::uint64_t total = 0;
    bool io_failed = false;
    {
    foxburrow::SocketDeadline deadline(socket, std::chrono::minutes(10));
    while (!fp.is_done()) {
        fp.get().body().data = chunk.data();
        fp.get().body().size = chunk.size();
        http::read_some(socket, buf, fp, ec);
        if (ec == http::error::need_buffer) ec = {};
        if (ec) break;
        const std::size_t got = chunk.size() - fp.get().body().size;
        out.write(chunk.data(), static_cast<std::streamsize>(got));
        if (!out) { io_failed = true; break; }
        total += got;
    }
    }
    out.flush();
    out.close();
    if (ec || io_failed || !out) {
        std::filesystem::remove(tmp, fec);
        spdlog::warn("http[{}] {} upload failed mid-stream: {}",
                     conn_id, what, ec ? ec.message() : std::string("disk write error"));
        return false;
    }
    // Both digests in one read: the registry takes them as they are (adopt_written), so the file is
    // never read for its hash again.
    const auto hashes = foxburrow::compute_safetensors_hashes(tmp);
    if (!hashes || hashes->sha256_full != sha256) {
        std::filesystem::remove(tmp, fec);
        send(http::status::unprocessable_entity, keep_alive,
             err_json("the " + what + "'s bytes do not match the sha256 in the URL", "hash_mismatch"));
        return keep_alive;
    }
    // Publish without clobber. EEXIST means a concurrent upload of the same
    // content landed first, which is the same bytes by construction. (An unreadable file there is
    // replaced: by these verified bytes, over it.)
    const bool linked = replace_unreadable ? ::rename(tmp.c_str(), dest.c_str()) == 0
                                           : ::link(tmp.c_str(), dest.c_str()) == 0;
    if (!linked && (replace_unreadable || errno != EEXIST)) {
        const int e = errno;
        std::filesystem::remove(tmp, fec);
        send(http::status::internal_server_error, keep_alive,
             err_json(std::string("publish failed: ") + std::strerror(e), "io"));
        return keep_alive;
    }
    std::filesystem::remove(tmp, fec);
    // READY WHEN SAID TO BE SAVED: registered with the hashes just verified and read at once (a
    // concurrent upload's file, linked first, is the same bytes and answers by its own entry: Reading
    // until that one's adoption ends). Bytes that are no LoRA are not kept among the private LoRAs
    // (removed by adopt_written).
    const auto adoption = linked ? foxburrow::adopt_written(dest, *hashes) : foxburrow::Adoption::Reading;
    if (adoption == foxburrow::Adoption::Refused) {
        spdlog::warn("http[{}] {} upload {} refused: its bytes are no LoRA", conn_id, what, sha256);
        send(http::status::unprocessable_entity, keep_alive, err_json("the upload is not a LoRA", "bad_file"));
        return keep_alive;
    }
    // (a file another upload linked that is Ready as another kind, or that its adoption refused and removed
    // already, will never be this LoRA: the same bytes, by the name; refused as the early answer refuses it)
    // (gone: only when the stat says not found, never on another error of it)
    if (!linked && (verdict() == foxburrow::LoraVerdict::Never || (!std::filesystem::exists(dest, fec) && !fec))) {
        spdlog::warn("http[{}] {} upload {} refused: the same bytes, linked by another upload, are no LoRA",
                     conn_id, what, sha256);
        send(http::status::unprocessable_entity, keep_alive, err_json("the upload is not a LoRA", "bad_file"));
        return keep_alive;
    }
    // (a file another upload linked: ready only as a Ready LoRA of this hash, never as any Ready entry)
    const auto now_verdict = verdict();
    if (adoption != foxburrow::Adoption::Ready && now_verdict == foxburrow::LoraVerdict::Unreadable) {
        spdlog::warn("http[{}] {} upload {} refused: this burrow cannot read the file stored at {}",
                     conn_id, what, sha256, dest.string());
        send(http::status::unprocessable_entity, keep_alive,
             err_json("this burrow cannot read the " + what + " stored here", "unreadable"));
        return keep_alive;
    }
    const bool ready = adoption == foxburrow::Adoption::Ready || now_verdict == foxburrow::LoraVerdict::Ready;
    spdlog::info("http[{}] {} upload {} ({:.1f} MiB) -> {} ({})",
                 conn_id, what, sha256, total / 1048576.0, dest.string(), ready ? "ready" : "not ready yet");
    // (said stored only when ready, as the public upload: a concurrent upload's file still being read may
    // yet be refused and removed; its inventory says when it is ready)
    nlohmann::json ok;
    ok["ok"] = true; ok["sha256"] = sha256; ok["bytes"] = total; ok["status"] = ready ? "stored" : "hashing";
    ok["ready"] = ready;
    send(ready ? http::status::created : http::status::accepted, keep_alive, ok);
    return keep_alive;
}

// Translate the request target → either "/generate" handler or "/status" handler.
//
// Synchronous handler — each connection is handled on the io_context's thread
// pool. Submitting to the Dispatcher returns a future we block on; that's fine
// because the io_context has many threads (--io-threads).
// ---------------------------------------------------------------------------
// ws_dispatch_frame -- per-frame WS message handler, run on the session work_strand
// (OFF the io strand). Binary frames retain the completed Beast allocation;
// text frames alone are materialized as strings for JSON parsing.
// ---------------------------------------------------------------------------
static void ws_dispatch_frame(WSSession* session, Dispatcher& dispatcher,
                              EventBus& events, bool binary, std::string data,
                              foxburrow::EncodedImageBytes payload,
                              std::chrono::steady_clock::time_point arrived) {
    // Binary frame: must match a previously-stashed
    // pending submit (the bot announces payload_bytes
    // in the text frame, then sends the binary).
    if (binary) {
        auto pending = session->take_pending_submit();
        if (!pending) {
            nlohmann::json err;
            err["type"]    = "error";
            err["code"]    = std::string(to_wire(RefusalCode::UnexpectedBinary));
            err["message"] = "received binary frame "
                "without a preceding submit_* text frame "
                "declaring payload_bytes";
            session->push_json(err);
            return;
        }
        if (payload.size() != pending->expected_bytes) {
            nlohmann::json err;
            err["type"]    = "error";
            err["code"]    = std::string(to_wire(RefusalCode::PayloadSizeMismatch));
            err["req_id"]  = pending->req_id;
            err["expected"]= pending->expected_bytes;
            err["got"]     = payload.size();
            session->push_json(err);
            return;
        }
        if (pending->is_picture) {
            nlohmann::json a;
            a["type"]   = "train_picture_stored";
            a["req_id"] = pending->req_id;
            a["sha256"] = pending->params.value("sha256", std::string{});
            try {
                foxburrow::store_train_picture(a["sha256"].get<std::string>(), payload.data(), payload.size());
                a["ok"] = true;
            } catch (const std::exception& e) {
                a["ok"] = false;
                a["error"] = e.what();
            }
            session->push_json(a);
            return;
        }
        if (pending->is_claim) {
            session->run_detached([clock = ClaimClock{arrived, pending->reply_within}, p = std::move(*pending),
                                   self = session->shared_from_this(), &dispatcher, payload = std::move(payload)] {
                ws_handle_claim(*self, dispatcher, p.req_id, p.job_id, p.kind_str, p.params, p.attempt_epoch,
                                payload, clock);
            });
        } else {
            ws_handle_submit(*session, dispatcher,
                             pending->req_id,
                             pending->kind_str,
                             pending->params,
                             std::move(payload));
        }
        return;
    }

    const std::string msg = std::move(data);
    nlohmann::json j;
    try { j = nlohmann::json::parse(msg); }
    catch (const std::exception& e) {
        nlohmann::json err;
        err["type"] = "error";
        err["code"] = std::string(to_wire(RefusalCode::BadJson));
        err["message"] = e.what();
        session->push_json(err);
        return;
    }
    // TYPE-CHECKED READS, shared by every handler below (hoisted from the
    // cache_map handler, round-6 audit). j.value() throws nlohmann
    // type_error on a wrong-typed field, and dispatch_frame's catch-all
    // swallows that with NO reply — for a claim that is a silent claim
    // timeout on the bot. A malformed field must degrade to its default or
    // to an explicit error frame, never to silence.
    auto jnum = [](const nlohmann::json& o, const char* k, long long def) -> long long {
        auto it = o.find(k);
        return (it != o.end() && it->is_number()) ? it->get<long long>() : def;
    };
    auto jstr = [](const nlohmann::json& o, const char* k) -> std::string {
        auto it = o.find(k);
        return (it != o.end() && it->is_string()) ? it->get<std::string>() : std::string{};
    };
    // Present-but-wrong-typed: the case that must be ANSWERED, not defaulted.
    auto jbad_num = [](const nlohmann::json& o, const char* k) -> bool {
        auto it = o.find(k);
        return it != o.end() && !it->is_null() && !it->is_number();
    };
    auto jbad_str = [](const nlohmann::json& o, const char* k) -> bool {
        auto it = o.find(k);
        return it != o.end() && !it->is_null() && !it->is_string();
    };
    const std::string type = jstr(j, "type");
    if (type == "ping") {
        nlohmann::json p; p["type"] = "pong";
        session->push_json(p);
    } else if (type == "hello") {
        const auto features = j.find("features");
        session->set_result_rest_support(features != j.end() && features->is_array() &&
            std::any_of(features->begin(), features->end(), [](const auto& feature) {
                return feature.is_string() && feature == "result_rest_v1";
            }));
        // ARCHITECTURE.md §11: handshake.
        // Log the client's identity + version so
        // the operator can see which bot is
        // connected on this WS session.
        const std::string cl  = j.value("client",      "");
        const std::string bv  = j.value("bot_version", "");
        spdlog::info("ws hello: client='{}' bot_version='{}' session_id={} namespace='{}'",
                     cl, bv, session->session_id(), session->ns());
        // ws_frames.hpp doctrine: protocol_version rides hello and a mismatch is
        // refused, never silently downgraded. The field is OPTIONAL on the wire —
        // the live makefoxsrv client (bot_version 1.3.0.0) does not send it, so an
        // ABSENT version is treated as compatible (legacy peer) and passes. Only an
        // EXPLICIT mismatching value is flagged. We warn + signal via the ack rather
        // than hard-closing so a present-but-newer peer gets a clear diagnostic
        // instead of a bare socket close (and the legacy client is never broken).
        bool proto_ok = true;
        if (auto it = j.find("protocol_version");
            it != j.end() && it->is_number_integer()) {
            const int pv = it->get<int>();
            if (pv != foxburrow::kWireProtocolVersion) {
                proto_ok = false;
                spdlog::warn("ws hello: protocol_version mismatch — client='{}' "
                             "sent {} but burrow speaks {} (session_id={})",
                             cl, pv, foxburrow::kWireProtocolVersion,
                             session->session_id());
            }
        }
        nlohmann::json a;
        a["type"]             = "ack";
        a["of"]               = "hello";
        a["client"]           = cl;
        a["bot_version"]      = bv;
        a["protocol_version"] = foxburrow::kWireProtocolVersion;
        a["protocol_ok"]      = proto_ok;
        session->push_json(a);
    } else if (type == "subscribe" || type == "unsubscribe") {
        // Bound the topic set. Subscribe took arbitrary peer strings into an
        // unbounded unordered_set with no length limit and no count cap, while
        // a 64 MiB frame can carry an enormous array — peer-driven container
        // growth that outlives nothing but the socket, but which the outbound
        // path already treats as something to bound (push_frame caps at 1024
        // frames and closes past it). Deliberately a SIZE cap rather than an
        // allow-list of the known grammar ("all", "status", "jobs", "models",
        // "job:<id>"), so a future topic is not broken by this check.
        // Unsubscribe is never capped — shrinking the set is always fine.
        constexpr std::size_t kMaxTopics    = 256;
        constexpr std::size_t kMaxTopicLen  = 128;
        std::size_t rejected = 0;
        auto apply = [&](const std::string& t) {
            if (type != "subscribe") { session->unsubscribe(t); return; }
            if (t.size() > kMaxTopicLen || session->topic_count() >= kMaxTopics) {
                ++rejected;
                return;
            }
            session->subscribe(t);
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
        if (rejected)
            spdlog::warn("ws {}: {} topic(s) rejected (limit {} topics, {} bytes each) "
                         "— session_id={}", type, rejected, kMaxTopics, kMaxTopicLen,
                         session->session_id());
        nlohmann::json a;
        a["type"]     = "ack";
        a["of"]       = type;
        a["topic"]    = j.value("topic", nlohmann::json());
        // Tell the peer rather than silently dropping: a client that hit the cap
        // would otherwise wait forever for events on a topic it believes it has.
        if (rejected) a["rejected"] = rejected;
        session->push_json(a);
    } else if (type == "cancel") {
        const std::string jid = wire_job_id(j);
        std::optional<CancelOutcome> outcome;
        std::string refusal;
        const auto epoch_it = j.find("attempt_epoch");
        const auto epoch = epoch_it == j.end() ? std::nullopt : parse_wire_epoch(*epoch_it);
        const auto scope = jstr(j, "scope");
        if (jid.empty()) {
            refusal = "no usable job_id (a string, or an integer)";
        } else if (epoch && !claimable_job_id(jid)) {
            refusal = "job_id is not one a claim could carry (letters, digits and -_.: up to 64)";
        } else if (jbad_str(j, "scope") || (scope == "current" && epoch_it != j.end())
                   || (!scope.empty() && scope != "current")) {
            refusal = "cancel scope must be current without attempt_epoch, or omitted with attempt_epoch";
        } else if (scope != "current" && !epoch) {
            refusal = "cancel requires a valid attempt_epoch; operators may explicitly use scope=current";
        } else {
            const auto keep = j.find("keep_training_state");
            outcome = cancel_job_attempt(jid, epoch, keep != j.end() && keep->is_boolean() && keep->get<bool>());
        }
        // LOG THE RECEIPT, with what it did: a cancel that arrived and one that never did must not look alike
        // in the log. Every outcome is an answer (INFO); only a frame that is no cancel is a WARNING. The
        // actual stop is logged by the GpuRunner when the running stage unwinds.
        if (outcome) {
            spdlog::info("[cancel] job={} attempt={} outcome={}", jid,
                         epoch ? fmt::format("{}.{}", epoch->gen, epoch->seq) : std::string("current"),
                         to_wire(*outcome));
        } else {
            // (an id no claim could carry is not written out whole: it may be any length, with newlines)
            spdlog::warn("[cancel] received for job '{}' — refused: {}",
                         claimable_job_id(jid) ? jid : fmt::format("<not a job id, {} bytes>", jid.size()), refusal);
        }
        nlohmann::json a;
        a["type"]   = "ack";
        a["of"]     = "cancel";
        // (echoed when it is one a claim could carry, or when the cancel was handled: an operator's
        // scope=current of an existing job)
        if (outcome || claimable_job_id(jid)) a["job_id"] = jid;
        a["ok"]     = outcome && cancel_took(*outcome);
        if (epoch) a["attempt_epoch"] = {{"gen", epoch->gen}, {"seq", epoch->seq}};
        if (outcome) {
            a["outcome"] = to_wire(*outcome);
            a["reason"]  = cancel_text(*outcome);
        } else {
            a["reason"]  = refusal;
        }
        session->push_json(a);
    } else if (type == "ack_terminals") {
        // Bare IDs cannot distinguish a delayed acknowledgement from a new
        // attempt. Older clients retain entries until cleanup/reconnect rather
        // than being allowed to erase a newer delivery record.
        if (auto entries = j.find("entries"); entries != j.end() && entries->is_array()) {
            for (const auto& entry : *entries) {
                if (!entry.is_object()) continue;
                const auto id = entry.find("id");
                const auto token = entry.find("terminal_token");
                if (id != entry.end() && id->is_string()
                    && token != entry.end() && token->is_string())
                    outbox_acknowledge(id->get<std::string>(), token->get<std::string>());
            }
        }
    } else if (type == "rename_lora") {
        // Filename-only LoRA rename. The daemon owns the
        // path: it does the on-disk rename + an in-place
        // registry re-key (no re-hash) and publishes a
        // `renamed` inventory_delta. new_name is a STEM
        // (no extension, no path separators).
        const std::string old_name = j.value("old_name", "");
        const std::string new_name = j.value("new_name", "");
        const std::string corr     = j.value("corr_id", "");
        bool ok = false;
        std::string result;
        auto bad = [](const std::string& s) {
            return s.empty()
                || s.find('/') != std::string::npos
                || s.find('\\') != std::string::npos
                || s.find("..") != std::string::npos
                || s.ends_with(".safetensors");
        };
        if (bad(old_name) || bad(new_name)) {
            result = "bad_args";
        } else {
            switch (dispatcher.registry().rename_lora_by_stem(
                        old_name, new_name, /*do_disk_rename=*/true, session->ns())) {
                case RenameResult::Ok:            ok = true; result = "ok"; break;
                case RenameResult::SourceMissing: result = "source_missing"; break;
                case RenameResult::NotReady:      result = "not_ready"; break;
                case RenameResult::DestExists:    result = "dest_exists"; break;
                case RenameResult::DiskError:     result = "disk_error"; break;
            }
        }
        nlohmann::json a;
        a["type"]     = "ack";
        a["of"]       = "rename_lora";
        a["corr_id"]  = corr;
        a["old_name"] = old_name;
        a["new_name"] = new_name;
        a["ok"]       = ok;
        a["result"]   = result;
        session->push_json(a);
    } else if (type == "fetch_inventory") {
        ws_push_inventory(*session, dispatcher);
    } else if (type == "lookahead") {
        // EXPECTATIONS.md §4 + §6 + §7: bot-side
        // demand forecast lands here as a wire
        // frame; we republish on the local
        // EventBus as LookaheadUpdated for the
        // residency planner + PinnedHostCache.
        const std::string label =
            j.value("model_label", "");
        // Clamp at the wire boundary. This is a forecast, so a value beyond
        // any real queue depth carries no extra information — but it fed a
        // DemandUpdated weight and a LookaheadUpdated count with no validation
        // at all, and negatives were passed through as-is.
        constexpr int kMaxUpcoming = 1024;
        int upcoming =
            j.value("upcoming_count", 0);
        if (upcoming < 0)            upcoming = 0;
        if (upcoming > kMaxUpcoming) upcoming = kMaxUpcoming;
        if (!label.empty()) {
            foxburrow::ModelRef mr;
            mr.label = label;
            events.publish(
                foxburrow::LookaheadUpdated{
                    mr, upcoming});
            // Also drive the DemandTracker so
            // PinnedHostCache's mirror-eligibility
            // check sees the forecast as immediate
            // demand (decay-weighted).
            events.publish(
                foxburrow::DemandUpdated{
                    mr, static_cast<double>(upcoming)});
        }
        nlohmann::json a;
        a["type"]            = "ack";
        a["of"]              = "lookahead";
        a["model_label"]     = label;
        a["upcoming_count"]  = upcoming;
        session->push_json(a);
    } else if (type == "demand") {
        // Honest Slots (wire v2): per family, the jobs that wait at the bot
        // with no opening anywhere and that this burrow could run. Feeds the
        // image-family drain (SchedulerDriver::reconcile_image_family_demand).
        // Staleness-expired in the dispatcher (~5 s) so a disconnected bot
        // can't pin a drain.
        std::map<foxburrow::ModelFamily, int> depths;
        if (auto it = j.find("families"); it != j.end() && it->is_object()) {
            for (auto& [fam, d] : it->items()) {
                // (a word that names no family this daemon runs is no demand for one)
                const auto family = foxburrow::family_from_string(fam);
                if (!foxburrow::family_has_pipeline(family)) continue;
                if (d.is_number()) {
                    int v = d.get<int>();
                    if (v < 0) v = 0;
                    depths[family] = v;
                }
            }
        }
        dispatcher.set_demand(depths);
        nlohmann::json a;
        a["type"] = "ack";
        a["of"]   = "demand";
        session->push_json(a);
    } else if (type == "cache_map") {
        // BOT-AUTHORED HOST CACHE MAP (owner directive 1). A RANKED list of
        // SDXL checkpoint stems the bot wants host-warm on THIS burrow, leased
        // by ttl_ms: the daemon prefetches them in rank order on the cpu_load
        // lane (never the last permit, never evicting an in-use master or one
        // the bot ranks ABOVE the entry being prefetched — a re-ranked map
        // re-shapes a full pool least-wanted-first) and orders the host pool's
        // victims unwanted-first. Past the lease it is as if no map had been
        // sent. No pins, no reservations.
        //   {"type":"cache_map","seq":N,"ttl_ms":90000,
        //    "host":[{"model":"stem","weight":312}, ...]}
        // TYPE-CHECKED reads (the `demand` handler's pattern): j.value() throws
        // nlohmann type_error on a wrong-typed field, and dispatch_frame's
        // catch-all swallows that with NO ack — the bot then records the map as
        // delivered and does not resend until lease/3. A malformed field must
        // degrade to its default, never to silence. (jnum/jstr are defined
        // at the top of this function and shared with the claim path.)
        const std::uint64_t seq = static_cast<std::uint64_t>(std::max(0LL, jnum(j, "seq", 0)));
        const int ttl_ms = static_cast<int>(std::clamp(jnum(j, "ttl_ms", 90000), 5000LL, 600000LL));
        std::vector<foxburrow::HostWarmer::MapEntry> ranked;
        if (auto it = j.find("host"); it != j.end() && it->is_array()) {
            constexpr std::size_t kMaxEntries = 256;
            for (auto& e : *it) {
                if (ranked.size() >= kMaxEntries) break;
                foxburrow::HostWarmer::MapEntry me;
                if (e.is_string()) me.stem = e.get<std::string>();
                else if (e.is_object()) {
                    me.stem   = jstr(e, "model");
                    me.weight = static_cast<int>(std::clamp(jnum(e, "weight", 0), 0LL, 1LL << 20));
                }
                if (me.stem.empty() || me.stem.size() > 128) continue;
                ranked.push_back(std::move(me));
            }
        }
        const auto ack = dispatcher.host_warmer().set_cache_map(seq, ttl_ms, ranked);
        nlohmann::json a;
        a["type"]     = "ack";
        a["of"]       = "cache_map";
        a["seq"]      = seq;
        a["accepted"] = ack.accepted;
        a["ignored"]  = ack.ignored;
        session->push_json(a);
    } else if (type == "hint") {
        // READINESS HINT (owner addendum 2026-09-03, modelled on the slot-drain
        // path): "get a GPU ready for this job". op=ready host-warms the model
        // (claim-origin priority) and counts as drain demand for its family
        // until cancelled or expired; op=cancel drops it (a read already in
        // flight finishes — one bounded file — and lands as an ordinary warm
        // entry). Cheap, idempotent (a repeat refreshes the ttl), never a VRAM
        // pin, never the last cpu_load permit. The bot holds the job in its
        // queue until readiness/warm_models shows a ready (card, model) here
        // or elsewhere, then dispatches there and cancels the rest.
        //   {"type":"hint","op":"ready","hint_id":"<job>","model":"stem","ttl_ms":15000}
        // Type-checked like cache_map above: a wrong-typed field degrades to
        // its default instead of a swallowed throw with no ack.
        auto jstr_or = [](const nlohmann::json& o, const char* k, const char* def) -> std::string {
            auto it = o.find(k);
            return (it != o.end() && it->is_string()) ? it->get<std::string>() : std::string(def);
        };
        auto jint = [](const nlohmann::json& o, const char* k, int def) -> int {
            auto it = o.find(k);
            return (it != o.end() && it->is_number())
                ? static_cast<int>(std::clamp(it->get<long long>(), -(1LL << 30), 1LL << 30))
                : def;
        };
        const std::string op      = jstr_or(j, "op", "ready");
        const std::string hint_id = jstr_or(j, "hint_id", "");
        const std::string model   = jstr_or(j, "model", "");
        nlohmann::json a;
        a["type"]    = "ack";
        a["of"]      = "hint";
        a["op"]      = op;
        a["hint_id"] = hint_id;
        if (hint_id.empty() || hint_id.size() > 128) {
            a["state"] = "bad_args";
        } else if (op == "cancel") {
            a["state"] = dispatcher.host_warmer().cancel_hint(hint_id) ? "cancelled" : "unknown";
        } else if (model.empty() || model.size() > 128) {
            a["state"] = "bad_args";
        } else {
            const int ttl_ms = std::clamp(jint(j, "ttl_ms", 15000), 1000, 600000);
            const auto hk = dispatcher.host_warmer().set_hint(hint_id, model, ttl_ms);
            a["state"] = hk.state;
            if (hk.eta_ms > 0) a["eta_ms"] = hk.eta_ms;
        }
        session->push_json(a);
        // A hint changes the readiness advert.
        dispatcher.fire_status_dirty();
    } else if (type == "result_ack") {
        // Bot confirms it received the binary
        // result intact. Daemon frees the bytes
        // immediately; job metadata stays for
        // metadata_ttl so polling still works.
        const std::string jid =
            j.value("job_id", "");
        // The ack must carry the exact credential the result was offered
        // with: revision AND secret. This session is authenticated, but a
        // session can only legitimately release bytes it was told about.
        std::optional<foxburrow::DeliveryCredential> cred;
        if (auto token = j.find("result_token"); token != j.end() && token->is_string())
            cred = foxburrow::delivery_credential(ws_instance_id() + ":result",
                                                  token->get<std::string>());
        bool ok = false;
        if (!jid.empty() && cred) {
            if (auto jp = foxburrow::WorkQueue::instance().get_job(jid)) {
                const auto rm = jp->result_meta();
                ok = rm.revision == cred->revision &&
                     foxburrow::secret_equals(rm.secret, cred->secret) &&
                     foxburrow::WorkQueue::instance().release_result(jid, cred->revision);
                if (ok) release_training_files(jp);
            }
        }
        nlohmann::json a;
        a["type"]   = "ack";
        a["of"]     = "result_ack";
        a["job_id"] = jid;
        a["ok"]     = ok;
        session->push_json(a);
    } else if (type == "train_pause") {
        // A training run is asked to stop where it is and keep what it has
        // learned: its running segment ends at its next step, the LoRA as it
        // stands is saved and announced (`train_checkpoint`, tag "paused"),
        // and the job then ends as a cancelled one does. A job that is
        // between two segments (rendering a preview) pauses when the next
        // one begins; one that has run its last step finishes instead.
        const std::string jid = jstr(j, "job_id");
        nlohmann::json a;
        a["type"]   = "ack";
        a["of"]     = "train_pause";
        a["job_id"] = jid;
        const auto job = std::dynamic_pointer_cast<foxburrow::TrainJob>(
            foxburrow::WorkQueue::instance().get_job(jid));
        if (job && !terminal_job_state(job->state())) {
            job->run()->pause_requested.store(true, std::memory_order_release);
            spdlog::info("[train] job={} pause requested", jid);
            a["ok"] = true;
        } else {
            a["ok"] = false;
            a["reason"] = "no such training job is running";
        }
        session->push_json(a);
    } else if (type == "train_pictures_check") {
        // A training dataset's pictures are files of their own here, each
        // named by the hash of its bytes (train_picture_path). Before it
        // claims a training job the bot asks which of the dataset's pictures
        // this burrow does not hold, and sends those alone (`train_picture`).
        // Nothing is reserved by asking: the claim that follows lists the
        // same hashes and is refused (missing_pictures) if one is not there.
        const std::string req_id = jstr(j, "req_id");
        nlohmann::json a;
        a["type"]   = "train_pictures_missing";
        a["req_id"] = req_id;
        try {
            std::vector<std::string> hashes;
            const auto listed = j.find("sha256");
            if (listed == j.end() || !listed->is_array())
                throw std::runtime_error("train_pictures_check: sha256 is a list of picture hashes");
            if (listed->size() > static_cast<std::size_t>(foxburrow::training_tuning().max_images))
                throw std::runtime_error("train_pictures_check: more pictures than a dataset may have");
            for (const auto& entry : *listed) {
                if (!entry.is_string())
                    throw std::runtime_error("train_pictures_check: sha256 is a list of picture hashes");
                hashes.push_back(entry.get<std::string>());
            }
            a["missing"] = foxburrow::missing_train_pictures(hashes);
            a["ok"] = true;
        } catch (const std::exception& e) {
            a["ok"] = false;
            a["error"] = e.what();
        }
        session->push_json(a);
    } else if (type == "train_picture") {
        // One picture of a training dataset: this frame says which (its
        // sha256) and how long, the binary frame that follows is its bytes.
        // Answered by `train_picture_stored` once it is kept and verified.
        const std::string req_id = jstr(j, "req_id");
        const std::string sha256 = jstr(j, "sha256");
        const auto bytes = static_cast<std::size_t>(std::max(0LL, jnum(j, "payload_bytes", 0)));
        const auto refuse = [&](const std::string& why) {
            nlohmann::json a;
            a["type"]   = "train_picture_stored";
            a["req_id"] = req_id;
            a["sha256"] = sha256;
            a["ok"]     = false;
            a["error"]  = why;
            session->push_json(a);
        };
        if (!foxburrow::is_sha256_digest(sha256)) return refuse("train_picture: sha256 is not a sha256");
        if (!bytes) return refuse("train_picture: payload_bytes is missing");
        if (session->has_pending_submit()) return refuse("a previous frame is still awaiting its binary frame");
        WSSession::PendingSubmit p;
        p.req_id         = req_id;
        p.kind_str       = "train_picture";
        p.params         = nlohmann::json{{"sha256", sha256}};
        p.expected_bytes = bytes;
        p.is_picture     = true;
        session->set_pending_submit(std::move(p));
    } else if (type == "claim") {
        // PULL/CREDIT redesign: bot -> burrow claim.
        // Carries the same generate params payload as
        // submit_* plus the claim meta {attempt_epoch}.
        // Slice: text-frame generate/img2img (no binary).
        // The bot already won the assignment CAS, so the
        // daemon runs feasibility + submit (no lane gate).
        // Typed reads (round-6): a wrong-typed field is ANSWERED with
        // claim_error code=bad_frame instead of throwing into the
        // catch-all and letting the bot's claim time out.
        const std::string req_id = jstr(j, "req_id");
        {
            bool bad = jbad_str(j, "req_id") || jbad_str(j, "kind") ||
                       jbad_num(j, "payload_bytes") || jbad_num(j, "reply_within_ms");
            if (auto it = j.find("params"); it != j.end() && !it->is_null() && !it->is_object())
                bad = true;
            if (auto it = j.find("attempt_epoch"); it != j.end() && it->is_object())
                bad = bad || jbad_num(*it, "gen") || jbad_num(*it, "seq");
            if (bad) {
                nlohmann::json e;
                e["type"]    = "claim_error";
                e["req_id"]  = req_id;
                e["code"]    = std::string(to_wire(RefusalCode::BadFrame));
                if (const auto jid = wire_job_id(j); claimable_job_id(jid)) e["job_id"] = jid;
                e["message"] = "claim: a field has the wrong JSON type "
                               "(req_id/kind string, payload_bytes/reply_within_ms/gen/seq "
                               "number, params object)";
                session->push_json(e);
                return;
            }
        }
        std::string kind_str = jstr(j, "kind");
        if (kind_str.empty()) kind_str = "generate";
        nlohmann::json params = nlohmann::json::object();
        if (auto it = j.find("params"); it != j.end() && it->is_object()) params = *it;
        // job_id is the bot's stable id (string or number).
        const std::string job_id = wire_job_id(j);
        const auto epoch_it = j.find("attempt_epoch");
        const auto parsed_epoch = epoch_it == j.end() ? std::nullopt : parse_wire_epoch(*epoch_it);
        if (!claimable_job_id(job_id) || !parsed_epoch) {
            nlohmann::json e;
            e["type"] = "claim_error";
            e["req_id"] = req_id;
            e["code"] = std::string(to_wire(RefusalCode::BadFrame));
            // (echoed when it is one: a refused id is said by the message, not sent back whole)
            if (claimable_job_id(job_id)) e["job_id"] = job_id;
            e["message"] = "claim requires a stable job_id (letters, digits and -_.: up to 64) and a valid real "
                           "attempt_epoch (integers, at or above the genesis epoch)";
            session->push_json(e);
            return;
        }
        const foxburrow::Epoch attempt = *parsed_epoch;
        // (how long the client waits for the answer: ClaimClock. Read as a number of any spelling and held to an
        // hour: a deadline past that is no deadline a claim meets, and the clock's arithmetic stays in range)
        std::optional<std::chrono::milliseconds> reply_within;
        if (const auto it = j.find("reply_within_ms"); it != j.end() && it->is_number()) {
            const double within = it->get<double>();
            if (within >= 1)   // (under a millisecond is no deadline a claim could meet: read as none)
                reply_within = std::chrono::milliseconds(static_cast<long long>(std::min(within, 3'600'000.0)));
        }
        const std::size_t cbytes =
            static_cast<std::size_t>(std::max(0LL, jnum(j, "payload_bytes", 0)));
        if (cbytes > 0) {
            // Binary-bearing claim (upscale/bgremove/
            // img2img): stash and wait for the binary frame.
            if (session->has_pending_submit()) {
                nlohmann::json e;
                e["type"] = "error"; e["code"] = std::string(to_wire(RefusalCode::SubmitInflight));
                e["req_id"] = req_id;
                e["message"] = "a previous submit/claim with "
                    "payload_bytes>0 is still awaiting its binary frame";
                session->push_json(e);
                return;
            }
            WSSession::PendingSubmit p;
            p.req_id         = req_id;
            p.kind_str       = kind_str;
            p.params         = std::move(params);
            p.expected_bytes = cbytes;
            p.is_claim       = true;
            p.job_id         = job_id;
            p.attempt_epoch  = attempt;
            p.reply_within   = reply_within;
            session->set_pending_submit(std::move(p));
        } else {
            session->run_detached([clock = ClaimClock{arrived, reply_within}, self = session->shared_from_this(),
                                   &dispatcher, req_id, job_id, kind_str, params = std::move(params), attempt] {
                ws_handle_claim(*self, dispatcher, req_id, job_id, kind_str, params, attempt, {}, clock);
            });
        }
    } else if (type.rfind("submit_", 0) == 0) {
        // submit_generate / submit_img2img /
        // submit_upscale / submit_tag / submit_bgremove.
        const std::string kind_str = type.substr(7);
        const std::string req_id   = jstr(j, "req_id");
        {
            // Typed reads (round-6), same reason as the claim frame.
            bool bad = jbad_str(j, "req_id") || jbad_num(j, "payload_bytes");
            if (auto it = j.find("params"); it != j.end() && !it->is_null() && !it->is_object())
                bad = true;
            if (bad) {
                nlohmann::json e;
                e["type"]    = "error";
                e["code"]    = std::string(to_wire(RefusalCode::BadFrame));
                e["req_id"]  = req_id;
                e["message"] = "submit: a field has the wrong JSON type "
                               "(req_id string, payload_bytes number, params object)";
                session->push_json(e);
                return;
            }
        }
        const std::size_t bytes =
            static_cast<std::size_t>(std::max(0LL, jnum(j, "payload_bytes", 0)));
        nlohmann::json params = nlohmann::json::object();
        if (auto it = j.find("params"); it != j.end() && it->is_object()) params = *it;
        if (bytes > 0) {
            // Stash and wait for the binary frame.
            if (session->has_pending_submit()) {
                nlohmann::json err;
                err["type"]    = "error";
                err["code"]    = std::string(to_wire(RefusalCode::SubmitInflight));
                err["req_id"]  = req_id;
                err["message"] = "a previous submit_* "
                    "with payload_bytes>0 is still "
                    "awaiting its binary frame";
                session->push_json(err);
                return;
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
        err["code"]    = std::string(to_wire(RefusalCode::UnknownCommand));
        err["of"]      = type;   // so a bot can attribute the refusal to the frame it sent
        err["message"] = "type='" + type + "' not recognized";
        session->push_json(err);
    }

}

void WSSession::handle_frame(InFrame f) {
    ws_dispatch_frame(this, dispatcher_, events_, f.binary,
                      std::move(f.text), std::move(f.payload), f.arrived);
}

void WSSession::finish_close() {
    if (closed_) return;
    closed_ = true;
    ++write_generation_;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closing_ = true;
        for (const auto& frame : outbound_)
            outbound_budget_.release(1, frame.data.size());
        outbound_.clear();
        pending_submit_.reset();
    }
    beast::error_code ig;
    ws_.next_layer().close(ig);
    WSManager::get().remove(shared_from_this());
}

void handle_one_request(
    Dispatcher& dispatcher,
    EventBus&   events,
    tcp::socket socket,
    const std::string& api_token,
    const std::atomic<bool>& stopping)
{
    // Tag connections with a monotonically increasing id so log lines can be
    // correlated across the accept→handle→respond path.
    static std::atomic<uint64_t> conn_id_seq{0};
    const uint64_t conn_id = ++conn_id_seq;

    beast::flat_buffer buf;
    try {
        socket.set_option(tcp::no_delay(true));
        // Keepalive detects vanished peers; SocketDeadline bounds each composed
        // read/write independently of kernel keepalive timing.
        socket.set_option(asio::socket_base::keep_alive(true));

        while (!stopping.load(std::memory_order_acquire)) {
            // Read the HEADER first so we can pick a body strategy per route.
            // Header limit lifted from default 8KB → 1 MiB so inpaint requests
            // carrying mask_b64 inline don't trip Beast's header-too-large check.
            beast::error_code ec;
            http::request_parser<http::empty_body> hparser;
            hparser.header_limit(1ULL * 1024 * 1024);
            // read_header checks Content-Length against body_limit during header
            // parse, so the header parser must allow the largest body any route
            // accepts. A smaller route limit must check this accepted length
            // explicitly before constructing a body reader.
            hparser.body_limit(16ULL * 1024 * 1024 * 1024);
            // Bound the entire header, including a peer that stalls after one byte.
            {
                foxburrow::SocketDeadline deadline(socket,
                    std::chrono::seconds(kSocketIoTimeoutSeconds));
                http::read_header(socket, buf, hparser, ec);
            }
            if (ec == http::error::end_of_stream) {
                spdlog::debug("http[{}]: end of stream, closing", conn_id);
                break;
            }
            if (ec) {
                spdlog::warn("http[{}] read header: {}", conn_id, ec.message());
                break;
            }

            const std::string header_target(hparser.get().target());
            // The LLM routes have their own key ([llm] api_key, header only)
            // and their own computed body limit; see llm_http.hpp.
            if (is_llm_target(header_target)) {
                if (!handle_llm_request(socket, buf, std::move(hparser), conn_id)) break;
                continue;
            }

            // Reject unauthenticated requests before allocating or reading a body.
            // Parsed ONCE and kept: the LoRA handlers below read it as
            // `query_for_auth` for their own flags, and it was only ever built
            // inline for the auth call, so those handlers referenced a name
            // that did not exist and the file would not compile.
            const auto query_for_auth = parse_query(header_target);
            if (!auth_ok(api_token, hparser.get(), query_for_auth)) {
                auto r = make_error_response(hparser.get().version(), false,
                    http::status::unauthorized,
                    "missing or invalid API token", "unauthorized");
                r.set(http::field::www_authenticate, "Bearer realm=\"foxburrow\"");
                write_http(socket, r, ec);
                break; // An unread body cannot be reused as the next request.
            }
            // THE ASKING NAMESPACE (request_namespace): every route below answers in it, the WebSocket
            // upgrade's included. One that is no name is refused here, before a body is read: never
            // served as the default. (The LLM routes, answered above, have no namespace: they read no
            // file of any.)
            const auto request_ns = request_namespace(hparser.get());
            if (!request_ns) {
                auto r = make_error_response(hparser.get().version(), false, http::status::bad_request,
                                             kBadNamespaceText, "bad_namespace");
                write_http(socket, r, ec);
                break;
            }
            const auto request_viewer = foxburrow::Viewer::of(*request_ns);

            // LoRA upload (PUT /api/v1/loras/<name>): stream the body straight
            // to disk in chunks instead of buffering it in RAM. This is the ONLY
            // route exempt from the 64 MiB string_body cap below — see
            // handle_lora_upload. Auth is enforced here on the header.
            {
                const std::string& rt = header_target;
                const std::string rp = rt.substr(0, rt.find('?'));
                static const std::string kUploadPrefix = "/api/v1/loras/";
                if (hparser.get().method() == http::verb::put
                    && rp.rfind(kUploadPrefix, 0) == 0) {
                    const std::string name = rp.substr(kUploadPrefix.size());
                    // PUT /api/v1/loras/private/<sha256>: a private LoRA sent
                    // by the bot (the LoRA a training run goes on from), kept
                    // under its hash and verified against it.
                    static const std::string kPrivate = "private/";
                    if (name.rfind(kPrivate, 0) == 0) {
                        if (!handle_private_lora_upload(socket, buf, std::move(hparser),
                                                        name.substr(kPrivate.size()), *request_ns, conn_id))
                            break;
                        continue;
                    }
                    if (!handle_lora_upload(dispatcher, socket, buf,
                                            std::move(hparser), name, *request_ns, conn_id))
                        break;
                    continue;
                }
            }

            constexpr std::uint64_t ordinary_body_limit = 64ULL * 1024 * 1024;
            const auto declared_length = hparser.content_length();
            if (declared_length && *declared_length > ordinary_body_limit) {
                auto r = make_error_response(hparser.get().version(), false,
                    http::status::payload_too_large,
                    "request body exceeds 64 MiB", "body_too_large");
                write_http(socket, r, ec);
                break;
            }
            // The explicit length check protects string_body's initial reserve;
            // body_limit also bounds bodies arriving with chunked framing.
            http::request_parser<http::string_body> parser(std::move(hparser));
            parser.body_limit(ordinary_body_limit);
            {
                foxburrow::SocketDeadline deadline(socket,
                    std::chrono::seconds(kSocketIoTimeoutSeconds));
                http::read(socket, buf, parser, ec);
            }
            auto& req = parser.get();
            if (stopping.load(std::memory_order_acquire)) break;
            if (ec == http::error::end_of_stream) {
                spdlog::debug("http[{}]: end of stream, closing", conn_id);
                break;
            }
            if (ec) {
                spdlog::warn("http[{}] read: {}", conn_id, ec.message());
                break;
            }

            // Finding A: route processing may parse malformed numeric query
            // params (width=abc, seed=xyz, …). Catch BadParamError here so a
            // bad value yields a clean HTTP 400 with a JSON envelope instead of
            // escaping to the outer catch and tearing down the connection.
            try {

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
                    write_http(socket, res, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                // Strip the prefix so the rest of the routing code (written
                // before /api/v1/ existed) sees the same paths it always did.
                target = target.substr(kPrefix.size());
                if (target.empty()) target = "/";
            }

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
                    ws.read_message_max(foxburrow::InboundFrameBudget::max_frame_bytes);
                    {
                        foxburrow::SocketDeadline deadline(ws.next_layer(),
                            std::chrono::seconds(kSocketIoTimeoutSeconds));
                        ws.accept(req, ec);
                    }
                    if (ec) {
                        spdlog::warn("ws accept: {}", ec.message());
                        return;
                    }
                    const std::uint64_t sid = WSManager::get().next_session_id();
                    auto session = std::make_shared<WSSession>(std::move(ws), sid, dispatcher, events, asio::make_strand(ws_handler_pool().get_executor()), *request_ns);

                    // Welcome frame — instance metadata + capability union
                    // + per-kind concurrency ceiling so the bot can route
                    // immediately, without waiting for the first
                    // status_update tick.
                    {
                        nlohmann::json welcome;
                        welcome["type"]           = "welcome";
                        welcome["version"]        = "v1";
                        welcome["delivery_ack_version"] = 2;
                        welcome["instance_id"]    = ws_instance_id();
                        // The revision of this engine's classifier: a bot asks
                        // the burrow with the highest one what a LoRA header is
                        // (POST /loras/classify), and takes a LoRA's `arch` as
                        // found only from an engine that sends this.
                        {
                            welcome["classifier_revision"] = foxburrow::kClassifierRevision;
                        }
                        welcome["session_id"]     = sid;
                        welcome["default_topics"] = nlohmann::json::array({"all"});
                        nlohmann::json caps = nlohmann::json::array();
                        for (const auto& c : dispatcher.capabilities_union()) {
                            caps.push_back(c);
                        }
                        welcome["capabilities"] = std::move(caps);
                        nlohmann::json mc;
                        nlohmann::json tot;
                        for (std::size_t kind = 0; kind < foxburrow::kTrafficKindCount; ++kind) {
                            const auto traffic_kind = static_cast<foxburrow::TrafficKind>(kind);
                            mc[foxburrow::kTrafficKindWords[kind]]  = dispatcher.max_concurrent(traffic_kind);
                            tot[foxburrow::kTrafficKindWords[kind]] = dispatcher.total_for_kind(traffic_kind);
                        }
                        mc[foxburrow::wire_key(foxburrow::kLaneMain)]  = dispatcher.max_concurrent_main_lane();
                        tot[foxburrow::wire_key(foxburrow::kLaneMain)] = dispatcher.total_main_lane();
                        for (const auto& cap : foxburrow::slot_capabilities()) {
        if (foxburrow::conditional_capabilities().count(cap)
            && !dispatcher.capability_enabled_anywhere(cap)) continue;
                            mc[foxburrow::wire_key(cap)]  = dispatcher.max_concurrent_for_capability(cap);
                            tot[foxburrow::wire_key(cap)] = dispatcher.total_for_capability(cap, /*subtract_running=*/false);
                        }
                        // SIZE CEILINGS ON THE WIRE, so the bot can ROUTE by
                        // size instead of discovering the limit by failing.
                        //
                        // These are PER-BURROW policy (a 32 GiB card serves
                        // 8192; a busy generation burrow stays at 4096) and
                        // they were never advertised, so the error classifier had to
                        // treat an over-ceiling upscale as oom_hard and let it
                        // BOUNCE from burrow to burrow until it happened to
                        // land somewhere that allowed it. Prod, with glucose
                        // added: 2560px x2 = 5120 out, re-queued against a
                        // 4096 burrow over and over, user-visible every time.
                        // A burrow should never be offered work it cannot
                        // serve; that requires the bot to know, which requires
                        // this.
                        //
                        // max_output_edge is the largest across enabled cards
                        // (the scheduler routes an oversized upscale to the
                        // card whose own ceiling allows it), and upscale_scales
                        // lists the factors available, since the output edge
                        // the bot must check is input_edge * scale and the
                        // scale belongs to the upscaler, not the request.
                        {
                            nlohmann::json lim;
                            lim["max_output_edge"] = foxburrow::max_output_edge_limit_value();
                            lim["max_input_edge"]  = foxburrow::max_input_edge_limit();
                            // The NAMES, not the scales: the scale lives in the
                            // model file and would need it loaded to read, while
                            // the bot picks the name ("RealESRGAN_x2plus") and so
                            // already knows the factor it implies.
                            nlohmann::json sc = nlohmann::json::array();
                            for (const auto& nm : foxburrow::ready_unit_names(foxburrow::ModelKind::Upscaler))
                                sc.push_back(nm);
                            lim["upscalers"] = std::move(sc);
                            welcome["limits"] = std::move(lim);
                        }
                        welcome["max_concurrent"] = std::move(mc);
                        // Static-capacity twin of max_concurrent. The bot uses
                        // this as its dispatch ceiling so its own accounting
                        // (total - in_flight - local) doesn't race with status
                        // push timing.
                        welcome["total_capacity"] = std::move(tot);
                        // Authoritative per-lane slot table {total, busy, free}
                        // so the bot can mirror it immediately on connect,
                        // without waiting for the first status_update tick.
                        // Same shape as status_update's slots.
                        // Evaluate the live opening planner once for this frame. It is
                        // stateful (drain policy and reservation accounting), so two
                        // evaluations in one welcome can disagree when a claim lands
                        // between them and needlessly doubles reconnect-time planning.
                        const auto welcome_openings = admission_openings(dispatcher);
                        welcome["slots"] = build_slots_json(dispatcher, welcome_openings);
                        welcome["slots_v2"] = build_slots_v2_json(welcome_openings);
                        welcome["scheduler_healthy"] = foxburrow::WorkQueue::instance().accepting();
                        welcome["tag_slots"] = dispatcher.total_for_kind(foxburrow::TrafficKind::Tag);
                        welcome["taggers"] = build_taggers_json(dispatcher);
                        welcome["llm"] = foxburrow::LlmService::status_json();
                        // Per-GPU snapshot (incl. `idle` + resident model set)
                        // on connect too — the bot needs model-aware residency
                        // immediately, not just on the next status_update.
                        // Same shape as status_update's gpus[].
                        welcome["gpus"] = build_gpus_json(dispatcher);
                        // RESTART RECONCILIATION (steady-state resilience, not a
                        // one-time migration): report the jobs this burrow is
                        // currently running so a RESTARTED BOT re-attaches to live
                        // work and re-floats only genuine orphans (a job whose burrow
                        // died), instead of blindly re-queuing everything. Each entry
                        // is (job_id, phase, progress) — the bot matches it against
                        // its pool and reconciles ownership before minting new claims.
                        // (plan 5.5 §3: the attempts this session's namespace owns here; beside them the lists of
                        // bots before claim_attempts_v1. A Queued job is listed: it is daemon-owned, and leaving it
                        // out made a reconnect briefly see accepted work as orphaned and claim it a second time.)
                        {
                            const OwnershipView ownership(OwnershipFrame::Welcome);
                            ownership.write_shared(welcome);
                            welcome["attempts"] = ownership.attempts(session->ns());
                        }
                        // Error-class catalog advertisement per PLAN.md
                        // §8 Q3 — bot asserts its hand-maintained
                        // ErrorClass.cs matches this list at startup;
                        // mismatch logs a loud warning.
                        nlohmann::json ec_list = nlohmann::json::array();
                        for (const auto& row : foxburrow::kErrorClassWords) ec_list.push_back(std::string(row.word));
                        // EVERY VOCABULARY THIS DAEMON WRITES, each from its own word table (plan DESIGN 9.2 §7):
                        // the bot checks each against its own enum once per burrow. `error_classes` stays at the
                        // top level too, for bots before error_reason_v1.
                        nlohmann::json reason_list = nlohmann::json::array();
                        for (const auto& row : foxburrow::kErrorReasons) reason_list.push_back(std::string(row.word));
                        welcome["vocabularies"] = {{"error_classes", ec_list},
                                                   {"error_reasons", std::move(reason_list)}};
                        welcome["error_classes"] = std::move(ec_list);
                        // FEATURE ADVERT: the additive frames/fields this
                        // daemon speaks, so a bot gates each new behaviour on
                        // this set instead of provoking unknown_command. An
                        // older daemon has no `features`; the bot then sends
                        // no cache_map/hint and never sets cold_ok.
                        // "host_full" advertises the HINT ACK STATE, not a
                        // refusal: since 2026-09-03 no claim is ever refused
                        // host_full. It stays in the set because the ack still
                        // speaks it, and because removing a string a fielded
                        // bot may gate on buys nothing.
                        {
                            nlohmann::json feats = nlohmann::json::array(
                                {"cache_map", "host_full", "host_cache", "readiness", "result_rest_v1", "epoch_cancel_v1",
                                 // <lora:sha256=HEX:w> resolves by content (validate_models_ready).
                                 "lora_sha256",
                                 // plan 5.5: `attempts` lists (welcome, status) by job and epoch, a cancel's
                                 // typed `outcome`, the fence floor a cancel raises, a claim's `reply_within_ms`
                                 // deadline, and claims handled off the session's frame order.
                                 "claim_attempts_v1",
                                 // inventory_done / inventory_delta carry private_loras.
                                 "lora_private",
                                 // <emb:SHA256> names a standalone embedding; inventory_done
                                 // carries `embeddings`, an inventory_delta carries it when it changed.
                                 "embeddings_sha256",
                                 // A training claim may list its pictures (params.dataset.images, each
                                 // by sha256; train_pictures_check / train_picture bring them), and
                                 // readiness[] says per card which training could start now
                                 // (train_caps, train_lane).
                                 "train_pictures",
                                 // The ownership lists (welcome, status_update) carry kept_results:
                                 // the finished jobs whose result has not been acknowledged.
                                 "kept_results",
                                 // Every failure (job_event, result_ready, the outbox terminal, REST) carries
                                 // `error_reason` beside error/error_class; the welcome carries `vocabularies`.
                                 "error_reason_v1"});
                            // hint / cold_model only where a hint read can
                            // actually START: a warm never takes the loader
                            // gate's last permit (accepted work never waits
                            // behind a read for a job this burrow has not
                            // accepted), so a single-permit gate runs none —
                            // and a bot holding a job for such a burrow would
                            // wait out its whole force backstop for nothing.
                            // The cache map is still honoured as an eviction
                            // ORDER there; it just never prefetches.
                            if (foxburrow::model_loader_gate().permits() >= 2) {
                                feats.push_back("hint");
                                feats.push_back("cold_model");
                            }
                            welcome["features"] = std::move(feats);
                        }
                        // job_kinds / ops_available / models_available /
                        // pixel_limits — the bot's OnWelcomeFrame reads these
                        // to set its JobKind* flags + pixel ceilings. The
                        // welcome comment promises "route immediately without
                        // waiting for the first status_update", but CanRunJobKind
                        // gates on job_kinds, so they MUST be here too (not only
                        // in status_update). The same function as the status frame's.
                        write_advertisement_json(welcome, dispatcher);
                        session->push_json(welcome);
                    }

                    // Immediately follow welcome with the inventory snapshot
                    // (models + loras + GPU residency). The bot uses this to
                    // pre-populate its routing decisions; later changes
                    // arrive as deltas + via status_update.
                    const auto embeddings_sent = ws_push_inventory(*session, dispatcher);

                    // Register for broadcasts ONLY AFTER welcome + inventory are pushed,
                    // so a status_update / inventory_delta can never overtake the base
                    // snapshot on a freshly-connected session.
                    WSManager::get().add(session);
                    // (an embedding change broadcast between the two, such as the
                    // end of the store's first walk, went to every session but
                    // this one: it is sent here)
                    InventoryDeltaBroadcaster::get().send_embeddings_if_changed(*session, embeddings_sent);
                    // A new connection must receive the canonical ownership and
                    // terminal-outbox view immediately. Welcome carries the compact
                    // restart baseline, while status_update carries active_jobs and
                    // every unacknowledged terminal token. Waking after registration
                    // preserves welcome/inventory ordering and closes the old <=5 s
                    // reconnect window without a second bespoke snapshot format.
                    StatusBroadcaster::get().notify_dirty();

                    // Async lifecycle: every Beast stream op (read/write -- and Beast internal
                    // auto-pong, emitted while servicing async_read) runs on the session io_strand,
                    // serialized so the auto-pong can never race an app write (audit prior-run HIGH).
                    // Message handlers run on its work_strand. Kick it off + free this io thread.
                    session->start();
                    return;
                }
            }




            // Strip the query string before path-matching so callers can pass
            // ?status=ready etc. without breaking the prefix compare.
            const std::string path_only = target.substr(0, target.find('?'));

            auto write_json = [&](const nlohmann::json& body) -> bool {
                auto res = make_json_response<http::string_body>(req.version(), req.keep_alive(), body);
                write_http(socket, res, ec);
                return !ec;
            };

            // Model/LoRA listing — SLIM by default (identity + checksum only;
            // see entry_to_slim_json), Ready-only at the registry source. Two
            // opt-in debug escapes via query flags:
            //   ?full=1            emit the full per-item form (size, status,
            //                      sha256_data).
            //   ?include_unhashed=1  also include not-yet-hashed entries (implies
            //                      full, since `status` is what you're inspecting).
            // Production clients (makefoxsrv) take the slim default and fetch
            // full metadata on demand per item via /loras|/models /detail.
            //
            // /models           → all checkpoints AND loras (back-compat-ish)
            // /models/sdxl      → SDXL checkpoints only
            // /models/sd15      → SD1.5 checkpoints only
            // /models/zimage    → Z-Image DiT checkpoints only
            // /models/flux2     → Flux2 DiT checkpoints only
            // /models/anima     → Anima DiT checkpoints only
            // /models/wan       → Wan 2.2 DiT checkpoints only
            // /models/all       → every checkpoint kind (no loras)
            // /models/detail?keys=<sha256|short_hash|sha256_data|name>[,…]
            // /loras            → all LoRAs
            // /loras/sdxl       → SDXL-compatible LoRAs
            // /loras/sd15       → SD1.5-compatible LoRAs
            // /loras/detail?keys=<sha256|short_hash|sha256_data|name>[,…]
            {
                auto flag = [&](const char* k) {
                    auto it = query_for_auth.find(k);
                    return it != query_for_auth.end() && it->second != "0";
                };
                const bool want_unhashed = flag("include_unhashed");
                const bool want_full     = want_unhashed || flag("full");
                auto& reg = dispatcher.registry();

                auto ser = [&](const std::vector<ModelEntry>& v) {
                    return want_full ? entries_to_json(v) : entries_to_slim_json(v);
                };
                // The rare ?include_unhashed view is the registry's list_known
                // (every status), by kind/arch.
                // (the Ready lists are the one inventory's: a checkpoint with its family's parts,
                // MOSS with its run-time variants; built once for the request, when first asked)
                std::optional<foxburrow::ReadyInventory> listed;
                const auto inventory = [&]() -> const foxburrow::ReadyInventory& {
                    if (!listed) listed = foxburrow::ready_inventory(reg, dispatcher.default_bundle_ask(), request_viewer);
                    return *listed;
                };
                auto ckpts_of = [&](ModelKind k) -> std::vector<ModelEntry> {
                    if (!want_unhashed || k == ModelKind::MossDiT) return inventory().checkpoints_of(k);
                    return reg.list_known(k, std::nullopt, request_viewer);
                };
                auto loras_of = [&](std::optional<foxburrow::ModelFamily> arch) -> std::vector<ModelEntry> {
                    if (!want_unhashed) return reg.list_loras_of_arch(arch, request_viewer);
                    return reg.list_known(ModelKind::LoRA, arch, request_viewer);
                };
                // Serialized LoRA list. The default view (slim + Ready-only,
                // i.e. !want_full — which subsumes !want_unhashed) reads
                // nothing beyond the identity fields, so snapshot identities. Only the
                // explicit ?full=1 / ?include_unhashed views pay for entries.
                auto loras_json = [&](std::optional<foxburrow::ModelFamily> arch) -> nlohmann::json {
                    if (want_full) return ser(loras_of(arch));
                    nlohmann::json arr = nlohmann::json::array();
                    for (const auto& e : inventory().loras)
                        if (!arch || e.lora_arch == arch) arr.push_back(entry_to_slim_json(e));
                    return arr;
                };
                // On-demand FULL metadata for a handful of items, by checksum
                // or name — "all the metadata, but not all at once". Resolves
                // each key as hash (full/short/data) then checkpoint/lora name;
                // missing keys are simply absent. Always the full serializer.
                // With ?include_unhashed=1 a key names every file on disk it fits,
                // whatever its state (`status` says which): for an install, sync
                // or copy asking what is there. Nothing that routes may ask so.
                auto detail = [&]() -> nlohmann::json {
                    nlohmann::json arr = nlohmann::json::array();
                    std::size_t requested = 0;
                    std::unordered_set<std::string> seen;  // dedup by path
                    std::vector<std::string> unhashed_keys;   // (?include_unhashed=1: one pass for all)
                    auto it = query_for_auth.find("keys");
                    if (it != query_for_auth.end() && !it->second.empty()) {
                        std::string_view ks = it->second;
                        while (!ks.empty()) {
                            auto comma = ks.find(',');
                            std::string key(ks.substr(0, comma));
                            if (comma == std::string_view::npos) ks = {};
                            else ks = ks.substr(comma + 1);
                            // trim surrounding spaces
                            auto b = key.find_first_not_of(" \t");
                            auto e = key.find_last_not_of(" \t");
                            if (b == std::string::npos) continue;
                            key = key.substr(b, e - b + 1);
                            ++requested;
                            if (want_unhashed) { unhashed_keys.push_back(std::move(key)); continue; }
                            std::optional<ModelEntry> m = reg.find_by_hash(key, request_viewer.ns);
                            if (!m) m = reg.find_checkpoint(key);
                            if (!m) m = reg.find_lora(key, request_viewer.ns);
                            if (!m) continue;
                            // A private LoRA answers to jobs only: no detail, no download.
                            if (m->kind == ModelKind::LoRA && reg.is_private_lora(m->path)) continue;
                            if (!seen.insert(m->path.string()).second) continue;
                            arr.push_back(entry_to_detail_json(*m));
                        }
                    }
                    for (const auto& known : reg.find_known(unhashed_keys, request_viewer))
                        if (seen.insert(known.path.string()).second) arr.push_back(entry_to_detail_json(known));
                    nlohmann::json body;
                    body["requested"] = requested;
                    body["found"]     = arr.size();
                    body["models"]    = std::move(arr);
                    return body;
                };

                if (path_only == "/models/detail" || path_only == "/loras/detail") {
                    if (!write_json(detail())) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models") {
                    nlohmann::json body;
                    body["checkpoints"] = nlohmann::json::array();
                    for (auto& e : ckpts_of(ModelKind::SDXLCheckpoint))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    for (auto& e : ckpts_of(ModelKind::SD15Checkpoint))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    for (auto& e : ckpts_of(ModelKind::ZImageDiT))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    for (auto& e : ckpts_of(ModelKind::Flux2DiT))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    for (auto& e : ckpts_of(ModelKind::AnimaDiT))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    for (auto& e : ckpts_of(ModelKind::MossDiT))
                        body["checkpoints"].push_back(want_full ? entry_to_json(e) : entry_to_slim_json(e));
                    body["loras"] = loras_json(std::nullopt);
                    if (!write_json(body)) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/sdxl") {
                    if (!write_json(ser(ckpts_of(ModelKind::SDXLCheckpoint)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/sd15") {
                    if (!write_json(ser(ckpts_of(ModelKind::SD15Checkpoint)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/zimage") {
                    if (!write_json(ser(ckpts_of(ModelKind::ZImageDiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/flux2") {
                    if (!write_json(ser(ckpts_of(ModelKind::Flux2DiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/ltx") {
                    if (!write_json(ser(ckpts_of(ModelKind::LtxDiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/moss") {
                    if (!write_json(ser(ckpts_of(ModelKind::MossDiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/anima") {
                    if (!write_json(ser(ckpts_of(ModelKind::AnimaDiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                // H3 is a video family exactly like LTX — same GenerateJob claim
                // path, same video-class scheduling — so it MUST list identically
                // (owner: "H3/LTX need to be identical job queue APIs"). Its
                // absence here (and from /models/all) was the only REST asymmetry.
                if (path_only == "/models/h3") {
                    if (!write_json(ser(ckpts_of(ModelKind::H3DiT)))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/models/all") {
                    std::vector<ModelEntry> all;
                    for (auto& e : ckpts_of(ModelKind::SDXLCheckpoint)) all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::SD15Checkpoint)) all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::ZImageDiT))      all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::Flux2DiT))       all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::AnimaDiT))       all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::LtxDiT))         all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::H3DiT))          all.push_back(e);
                    for (auto& e : ckpts_of(ModelKind::MossDiT))        all.push_back(e);
                    if (!write_json(ser(all))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/loras") {
                    if (!write_json(loras_json(std::nullopt))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/loras/sdxl") {
                    if (!write_json(loras_json(foxburrow::ModelFamily::SDXL))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                if (path_only == "/loras/sd15") {
                    if (!write_json(loras_json(foxburrow::ModelFamily::SD15))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }
                // DELETE /loras/private/<sha256> → remove that private LoRA's
                // file(s) from this burrow. Private LoRAs only, and only by
                // their full hash: a catalogued LoRA is never removed here.
                // The registry sees the file go and the next inventory_delta
                // carries the shorter private_loras.
                if (req.method() == http::verb::delete_
                    && path_only.rfind("/loras/private/", 0) == 0) {
                    const std::string sha256 = path_only.substr(std::string("/loras/private/").size());
                    nlohmann::json body;
                    http::status status = http::status::ok;
                    if (!foxburrow::is_sha256_digest(sha256)) {
                        status = http::status::bad_request;
                        body = {{"ok", false}, {"error", "a full sha256 (64 hex characters) is required"},
                                {"code", "bad_args"}};
                    } else {
                        std::size_t removed = 0;
                        std::string failure;
                        // (its own namespace's files alone: never another's, the default's included)
                        for (const auto& path : dispatcher.registry().private_lora_files(
                                 sha256, foxburrow::Viewer::own(request_viewer.ns))) {
                            std::error_code remove_error;
                            if (std::filesystem::remove(path, remove_error)) {
                                ++removed;
                                spdlog::info("[lora] private lora sha256={} deleted on request ({})",
                                             sha256, path.string());
                            } else if (remove_error) {
                                failure = remove_error.message();
                                spdlog::error("[lora] cannot delete private lora {}: {}", path.string(), failure);
                            }
                        }
                        if (!failure.empty()) {
                            status = http::status::internal_server_error;
                            body = {{"ok", false}, {"error", failure}, {"code", "io"}, {"removed", removed}};
                        } else if (removed == 0) {
                            status = http::status::not_found;
                            body = {{"ok", false}, {"error", "no such private lora"}, {"code", "not_found"}};
                        } else {
                            body = {{"ok", true}, {"removed", removed}};
                        }
                    }
                    auto res = make_json_response<http::string_body>(req.version(), req.keep_alive(), body);
                    res.result(status);
                    res.prepare_payload();
                    write_http(socket, res, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                // /loras/<name>/file → stream the raw .safetensors bytes
                // (file_body, no full-RAM buffering). General-purpose download:
                // fleet replication + admin retrieval.
                if (req.method() == http::verb::get
                    && path_only.rfind("/loras/", 0) == 0
                    && path_only.size() > std::string("/loras//file").size()
                    && path_only.substr(path_only.size() - 5) == "/file") {
                    const std::size_t pfx = std::string("/loras/").size();
                    const std::string name =
                        path_only.substr(pfx, path_only.size() - pfx - 5);
                    std::optional<ModelEntry> entry;
                    static constexpr std::string_view kPrivate = "private/";
                    if (name.rfind(kPrivate, 0) == 0) {
                        // /loras/private/<sha256>/file: a private LoRA, to whoever
                        // names its full hash (the bot fetches a chosen epoch so).
                        const auto sha256 = name.substr(kPrivate.size());
                        if (foxburrow::is_sha256_digest(sha256)) {
                            // (a training's save is Ready when it is announced: adopt_written)
                            const auto files = dispatcher.registry().private_lora_files(sha256, request_viewer);
                            if (!files.empty()) {
                                entry.emplace();
                                entry->path = files.front();
                            }
                        }
                    } else {
                        // by name: the catalogue only
                        if (!name.empty()) entry = dispatcher.registry().find_lora(name, request_viewer.ns);
                        if (entry && dispatcher.registry().is_private_lora(entry->path)) entry.reset();
                    }
                    if (!entry) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::not_found, "no such lora", "not_found");
                        write_http(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    // Streamed in 4 MiB reads, not beast::file_body: its 4 KiB reads
                    // are pathological on the ZFS LoRA datasets once read-ahead
                    // stops near EOF — maltose served a 373 MB file in 12 s (the
                    // last 1% took 11 s) where 1 MiB reads of the same file take
                    // 0.23 s. Each chunk write gets its own socket deadline: a peer that
                    // stops reading for 30 s is cut off. (One deadline over the whole
                    // response, as write_http gives, would kill every healthy transfer
                    // of a large LoRA: 10 GB does not move in 30 s.)
                    // Owned: closed on EVERY exit, including a throw (SocketDeadline's ctor
                    // throws when it cannot dup the socket; allocation can throw) — a leak
                    // there would feed the very fd exhaustion that caused it.
                    struct FdGuard {
                        int fd;
                        ~FdGuard() { if (fd >= 0) ::close(fd); }
                    } file{::open(entry->path.c_str(), O_RDONLY | O_CLOEXEC)};
                    const int fd = file.fd;
                    struct stat st{};
                    if (fd < 0 || ::fstat(fd, &st) != 0) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::internal_server_error,
                            "cannot open lora file", "io");
                        write_http(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                    const std::uint64_t size = static_cast<std::uint64_t>(st.st_size);
                    http::response<http::empty_body> res{http::status::ok, req.version()};
                    res.set(http::field::server, "foxburrow-cpp/0.1");
                    res.set(http::field::content_type, "application/octet-stream");
                    res.set(http::field::content_disposition,
                            "attachment; filename=\"" + name + ".safetensors\"");
                    res.keep_alive(req.keep_alive());
                    res.content_length(size);
                    http::response_serializer<http::empty_body> sr{res};
                    {
                        foxburrow::SocketDeadline deadline(socket, std::chrono::seconds(kSocketIoTimeoutSeconds));
                        http::write_header(socket, sr, ec);
                    }
                    bool io_ok = !ec;
                    if (io_ok) {
                        constexpr std::size_t kChunk = 4u << 20;
                        std::vector<char> chunk(kChunk);
                        std::uint64_t off = 0;
                        while (off < size) {
                            const std::size_t want = static_cast<std::size_t>(
                                std::min<std::uint64_t>(kChunk, size - off));
                            const ssize_t got = ::pread(fd, chunk.data(), want, static_cast<off_t>(off));
                            if (got < 0 && errno == EINTR) continue;
                            if (got <= 0) { io_ok = false; break; }   // shrank or I/O error: the length is already promised, so drop the connection
                            {
                                foxburrow::SocketDeadline deadline(socket, std::chrono::seconds(kSocketIoTimeoutSeconds));
                                asio::write(socket, asio::buffer(chunk.data(), static_cast<std::size_t>(got)), ec);
                            }
                            if (ec) { io_ok = false; break; }
                            off += static_cast<std::uint64_t>(got);
                        }
                    }
                    if (!io_ok || !req.keep_alive()) break;
                    continue;
                }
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
            // Bare sync endpoints (/generate, /img2img, /upscale, /bgremove)
            // are first-class aliases for /jobs/<kind>: they build the
            // SAME typed Job and block on it through the WorkQueue + GpuRunner,
            // exactly like POST /jobs/<kind> — NO separate inline execution path.
            // The tagger is the ONLY op that runs off-queue (its pinned pool). The
            // bare endpoints were dropped in the WorkQueue rewrite; restored here so
            // the sync surface is uniformly job-based. kind_of() strips either the
            // "/jobs/" prefix or a bare leading "/".
            auto kind_of = [](const std::string& p) -> std::string {
                if (p.rfind("/jobs/", 0) == 0) return p.substr(6);
                if (!p.empty() && p.front() == '/') return p.substr(1);
                return p;
            };
            const std::string job_kind = kind_of(path_only);
            const bool is_sync_kind =
                (job_kind == "generate" || job_kind == "img2img"
                 || job_kind == "upscale" || job_kind == "bgremove");
            // A bare "/<kind>" path (NOT under /jobs/): POST for all; GET for
            // generate (mirrors GET /jobs/generate — the no-body sync case).
            const bool is_bare_sync = is_sync_kind && (path_only == "/" + job_kind)
                && (req.method() == http::verb::post
                    || (req.method() == http::verb::get && job_kind == "generate"));
            const bool is_jobs_post = ((req.method() == http::verb::post) &&
                                        path_only.rfind("/jobs/", 0) == 0)
                                    || ((req.method() == http::verb::get) &&
                                        path_only == "/jobs/generate")
                                    || is_bare_sync;
            const bool is_jobs_get  = (req.method() == http::verb::get) &&
                                       (path_only == "/jobs" || path_only.rfind("/jobs/", 0) == 0);
            const bool is_jobs_del  = (req.method() == http::verb::delete_) &&
                                       (path_only.rfind("/jobs/", 0) == 0);
            if (is_jobs_post) {
                const std::string kind_str = job_kind;

                // All POST /jobs go through the foxburrow-cpp architecture
                // (WorkQueue + SchedulerDriver + per-Gpu GpuRunner). Each
                // kind builds a typed Job subclass and submits to the
                // central queue; the response blocks on completion (or
                // wait_timeout) and streams the result bytes inline.
                {
                    auto q = parse_query(target);
                    {
                        const auto write_result = [&](
                            std::shared_ptr<foxburrow::Job> j)
                        {
                            // Honest-capacity hard reject. Per direction "Job
                            // comes in, job gets a GPU. PERIOD. If it cannot get
                            // a GPU IMMEDIATELY, it MUST BE HARD REJECTED." We
                            // do NOT enqueue work that can't run right now —
                            // the bot's `error_class` retry path re-submits
                            // when a slot frees up (and the daemon's max_
                            // concurrent push signals exactly when that is).
                            // kind="generate" / "img2img" share the generate
                            // pool; others are kind-specific.
                            const std::string admit_kind =
                                (kind_str == "img2img") ? "generate" : kind_str;
                            // Capacity hard reject (mirror of the WS submit path):
                            // reject "wont_fit" only if the generate's output
                            // resolution exceeds the biggest GPU's honest pixel
                            // limit — i.e. it cannot fit even after FULL eviction
                            // (minus pinned). Pixels vs the gate-coefficient limit,
                            // never the pessimistic activation seed.
                            if (admit_kind == "generate") {
                                const auto pl = dispatcher.pixel_limits();
                                const double up = std::max(1.0, static_cast<double>(
                                    get_or<float>(q, "hires_upscale", 1.0f)));
                                // kDefaultGenWidth/Height, NOT bare 1024 — this
                                // was the last pixel pre-check still using the
                                // literals those constants were introduced to
                                // retire. parse_generate_query defaults to
                                // 640x768 (491,520 px) while this rejected
                                // against 1,048,576, so a dimension-less REST
                                // generate on a burrow whose limit falls between
                                // the two got a 503 wont_fit while the
                                // byte-identical WS submit was accepted.
                                // (the size the job renders, as the WS paths price it; a
                                // malformed number is the client's bad_params)
                                long w = 0, h = 0;
                                try {
                                    std::tie(w, h) = priced_generate_size(q, dispatcher);
                                } catch (const std::exception& e) {
                                    http::response<http::string_body> r{http::status::bad_request, req.version()};
                                    r.set(http::field::content_type, "application/json");
                                    r.set(http::field::server, "foxburrow-cpp");
                                    nlohmann::json body;
                                    body["status"] = "rejected";
                                    put_failure(body, {foxburrow::ErrorReason::RequestInvalid, e.what()});
                                    r.body() = body.dump();
                                    r.prepare_payload();
                                    write_http(socket, r, ec);
                                    return;
                                }
                                const std::size_t want_px = (w > 0 && h > 0)
                                    ? static_cast<std::size_t>(w) * static_cast<std::size_t>(h) : 0;
                                const std::size_t limit = (up > 1.0) ? pl.generate_hires_pixels
                                                                     : pl.generate_pixels;
                                if (limit > 0 && want_px > limit) {
                                    http::response<http::string_body> r{
                                        http::status::service_unavailable, req.version()};
                                    r.set(http::field::content_type, "application/json");
                                    r.set(http::field::server, "foxburrow-cpp");
                                    r.set("X-Foxburrow-Reject", "wont-fit");
                                    nlohmann::json e;
                                    e["status"] = "rejected";
                                    put_failure(e, {foxburrow::ErrorReason::TooLargeHere,
                                                    "image too large for any GPU on this burrow"});
                                    r.body() = e.dump();
                                    r.prepare_payload();
                                    write_http(socket, r, ec);
                                    return;
                                }
                            }
                            // The "Y MODEL" GPU-truth admission gate that used to live here
                            // (per-lane idle/overprovision check, resident-vs-cold lane budget)
                            // was DELETED with the pull/claim redesign — the burrow now drives
                            // placement (credit, claim CAS), so this path just enqueues. Its
                            // leftovers (lane_keys + a `resident` scan) survived as pure dead
                            // computation on every submit and are now removed.
                            // Clamp BOTH ends: a caller-supplied wait_timeout with no
                            // upper bound pins this (blocking) io thread — which also
                            // pumps WebSocket sessions — for as long as the client asks.
                            const auto deadline =
                                std::chrono::steady_clock::now()
                                + std::chrono::milliseconds(
                                    std::clamp(get_or<int>(q, "wait_timeout", 60000), 1, 120000));
                            read_scheduling_fields(q, *j, foxburrow::ServiceTier::Premium);
                            // (the same refusal as a claim or a pushed submit gets)
                            const auto never = refused_no_lane(dispatcher, *j);
                            if (const auto held = never.empty() ? refused_for_training(dispatcher, *j) : never;
                                !held.empty()) {
                                http::response<http::string_body> r{
                                    http::status::service_unavailable, req.version()};
                                r.set(http::field::content_type, "application/json");
                                r.set(http::field::server, "foxburrow-cpp");
                                r.set("X-Foxburrow-Reject", never.empty() ? "wont-fit" : "wont-fit-forever");
                                nlohmann::json e;
                                e["status"] = "rejected";
                                // (no lane for the job at all: no card here ever runs it; a training request
                                // no card here may train now: the same accept refusal a claim gets)
                                put_failure(e, {never.empty() ? foxburrow::ErrorReason::AcceptRefused
                                                              : foxburrow::ErrorReason::WontFitForever,
                                                held});
                                r.body() = e.dump();
                                r.prepare_payload();
                                write_http(socket, r, ec);
                                return;
                            }
                            {
                                auto admission = foxburrow::WorkQueue::instance().acquire_admission();
                                std::lock_guard delivery_lock(job_delivery_mutex(j->id()));
                                outbox_clear(j->id());
                                foxburrow::WorkQueue::instance().submit(j);
                            }
                            while (std::chrono::steady_clock::now() < deadline) {
                                const auto s = j->state();
                                if (s == foxburrow::JobState::Done
                                    || s == foxburrow::JobState::Failed
                                    || s == foxburrow::JobState::Cancelled) break;
                                std::this_thread::sleep_for(
                                    std::chrono::milliseconds(20));
                            }
                            const auto terminal = j->terminal_snapshot();
                            const auto s = terminal.state;
                            if (s != foxburrow::JobState::Done) {
                                http::response<http::string_body> r{
                                    s == foxburrow::JobState::Failed
                                        ? http::status::internal_server_error
                                        : http::status::gateway_timeout,
                                    req.version()};
                                r.set(http::field::content_type, "application/json");
                                r.set(http::field::server, "foxburrow-cpp");
                                nlohmann::json e;
                                e["status"] = (s == foxburrow::JobState::Failed
                                               ? "failed" : "timeout");
                                if (s == foxburrow::JobState::Failed) put_failure(e, {terminal.reason, terminal.error});
                                else e["error"] = terminal.error;
                                e["job_id"] = j->id();
                                e["location"] = "/api/v1/jobs/" + j->id();
                                r.set(http::field::location, "/api/v1/jobs/" + j->id());
                                r.set("X-Job-Id", j->id());
                                r.body() = json_dump(e);
                                r.prepare_payload();
                                write_http(socket, r, ec);
                                return;
                            }
                            const auto& rr = j->result();
                            http::response<http::string_body> r{
                                http::status::ok, req.version()};
                            r.set(http::field::server, "foxburrow-cpp");
                            r.set(http::field::location, "/api/v1/jobs/" + j->id());
                            r.set("X-Job-Id", j->id());
                            r.set(http::field::etag, "\"" + foxburrow::delivery_token(
                                ws_instance_id() + ":result", rr.revision, rr.secret) + "\"");
                            r.set(http::field::content_type,
                                  rr.content_type.empty() ? "application/octet-stream"
                                                          : rr.content_type);
                            r.body().assign(rr.bytes.begin(), rr.bytes.end());
                            r.prepare_payload();
                            write_http(socket, r, ec);
                        };

                        auto body_bytes = foxburrow::EncodedImageBytes::take_string(
                            std::move(req.body()));
                        std::shared_ptr<foxburrow::Job> rest_job;
                        // (an upscale or bgremove names its unit, or is given the default; refused at
                        // once when that unit is not ready, as on the websocket)
                        std::string side_unit;
                        std::optional<IntakeRefusal> side_refusal;
                        if (kind_str == "upscale") {
                            side_unit = get_or<std::string>(q, "upscaler", "");
                            side_refusal = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::Upscaler,
                                                             "upscaler", side_unit);
                        } else if (kind_str == "bgremove") {
                            side_unit = get_or<std::string>(q, "model", "");
                            side_refusal = resolve_side_unit(dispatcher.registry(), foxburrow::ModelKind::BgRemover,
                                                             "background remover", side_unit);
                        }
                        if (side_refusal) {
                            http::response<http::string_body> r{http::status::bad_request, req.version()};
                            r.set(http::field::content_type, "application/json");
                            r.body() = json_dump(nlohmann::json{{"error", side_refusal->text},
                                                                {"code", std::string(to_wire(side_refusal->code))}});
                            r.prepare_payload();
                            write_http(socket, r, ec);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                        if (kind_str == "tag" && !dispatcher.tagging_available()) {
                            // (as on the websocket: no tagger here right now is
                            // a capacity miss, answered at once and in words)
                            http::response<http::string_body> r{
                                http::status::service_unavailable, req.version()};
                            r.set(http::field::content_type, "application/json");
                            r.set(http::field::server, "foxburrow-cpp");
                            r.set("X-Foxburrow-Reject", "wont-fit");
                            nlohmann::json e;
                            e["status"] = "rejected";
                            put_failure(e, {foxburrow::ErrorReason::AcceptRefused,
                                            "tag: no tagger is available on this burrow right now"});
                            r.body() = e.dump();
                            r.prepare_payload();
                            write_http(socket, r, ec);
                            return;
                        }
                        if (kind_str == "tag") {
                            rest_job = std::make_shared<foxburrow::TagJob>(
                                "rest-tag-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Tagger,
                                    dispatcher.resolve_tagger_name(get_or<std::string>(q, "model", ""))},
                                std::move(body_bytes),
                                get_or<float>(q, "threshold", 0.2f),
                                std::max(1, get_or<int>(q, "top_k", 250)));
                        } else if (kind_str == "upscale") {
                            rest_job = std::make_shared<foxburrow::UpscaleJob>(
                                "rest-upscale-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Upscaler,
                                    side_unit},
                                std::move(body_bytes),
                                parse_tile_size(q),
                                std::max(0, get_or<int>(q, "tile_pad", 10)),
                                std::max(0, get_or<int>(q, "tile_batch", 0)));
                        } else if (kind_str == "generate" || kind_str == "img2img") {
                            // parse_generate_query fills the full canonical
                            // GenerateParams; submit it directly.
                            auto p = parse_generate_query(q);
                            if (kind_str == "img2img") {
                                if (body_bytes.empty()) {
                                    http::response<http::string_body> r{
                                        http::status::bad_request, req.version()};
                                    r.set(http::field::content_type, "application/json");
                                    r.body() = R"({"error":"img2img requires binary attachment"})";
                                    r.prepare_payload();
                                    write_http(socket, r, ec);
                                    if (ec || !req.keep_alive()) break;
                                    continue;
                                }
                                p.init_image = std::move(body_bytes);
                                p.denoising_strength =
                                    get_or<float>(q, "denoising_strength", 0.75f);
                            }
                            // Enhance + latent/empty upscaler — checked here, where
                            // init_image/init_mask are finally populated. Throws
                            // BadParamError, caught by this handler's own wrapper
                            // and rendered as a 400 naming the parameter. Family
                            // first: the rule is SDXL-specific.
                            // (checked by intake, below, with the family of the model the job runs)
                            // Reject work for unhashed/unknown models before queuing (in the
                            // request's namespace).
                            p.ns = request_viewer.ns;
                            if (auto why = validate_models_ready(
                                    dispatcher, p)) {
                                http::response<http::string_body> r{
                                    http::status::bad_request, req.version()};
                                r.set(http::field::content_type, "application/json");
                                r.body() = json_dump(nlohmann::json{
                                    {"error", why->text},
                                    {"code", std::string(to_wire(why->code))}});   // (the text embeds the model/LoRA name)
                                r.prepare_payload();
                                write_http(socket, r, ec);
                                if (ec || !req.keep_alive()) break;
                                continue;
                            }
                            // Family from model registry. Default SDXL if
                            // unknown — the legacy dispatcher does the
                            // same fallback.
                            foxburrow::ModelFamily family =
                                foxburrow::ModelFamily::SDXL;
                            if (auto entry = dispatcher.registry()
                                .find_checkpoint(p.model)) {
                                family = family_of(entry->kind);
                            }
                            // Z-Image hires = single-pass generate at the
                            // upscaled target resolution (hires_upscale scales
                            // the dims in the Z-Image decomposer). No separate
                            // hires denoise pass exists, so the pass-only params
                            // hires_steps / hires_upscaler are ignored.
                            rest_job = std::make_shared<foxburrow::GenerateJob>(
                                "rest-gen-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                family, std::move(p));
                        } else if (kind_str == "bgremove") {
                            rest_job = std::make_shared<foxburrow::BgremoveJob>(
                                "rest-bgremove-" + std::to_string(::getpid()) + "-"
                                + std::to_string(std::chrono::steady_clock::now()
                                    .time_since_epoch().count()),
                                foxburrow::ModelRef{foxburrow::ModelFamily::Unknown,
                                    foxburrow::ModelSubkind::Bgremover,
                                    side_unit},
                                std::move(body_bytes),
                                get_or<std::string>(q, "format", "rgba"));
                        }
                        if (rest_job) {
                            // ?gpu=N hard-pins the job to a specific GPU
                            // index inside this daemon. Bypasses scoring;
                            // used for benchmarking and forced placement.
                            // (Per PLAN.md Q12, the legacy `?worker=N` alias
                            // was retired in favour of the single name.)
                            int gpu_pin = -1;
                            if (auto it = q.find("gpu"); it != q.end()) {
                                gpu_pin = guarded_stoi("gpu", it->second);
                            }
                            // Finding D: bound ?gpu=N to the enabled-GPU count.
                            // An out-of-range pin previously made gpu_config()
                            // throw inside the deny-op check, which was swallowed
                            // to op_denied=false — silently bypassing the gate and
                            // then pinning to a nonexistent worker. Reject up front.
                            if (gpu_pin >= 0 &&
                                gpu_pin >= static_cast<int>(dispatcher.worker_count())) {
                                auto r = make_error_response(req.version(), req.keep_alive(),
                                    http::status::bad_request,
                                    "gpu index " + std::to_string(gpu_pin) +
                                    " out of range (0.." +
                                    std::to_string(dispatcher.worker_count() == 0
                                        ? 0 : dispatcher.worker_count() - 1) + ")",
                                    "bad_param");
                                write_http(socket, r, ec);
                                if (ec || !req.keep_alive()) break;
                                continue;
                            }
                            if (gpu_pin >= 0) {
                                // Finding 3: a ?gpu=N pin must NOT override the
                                // card's deny_ops — e.g. tag pinned to a card with
                                // deny_ops=tag must REJECT (and never load JTP-3
                                // there), not silently run the denied op.
                                static const std::unordered_map<std::string, std::string> kKindOp = {
                                    {"tag", "tag"},
                                    {"upscale", "esrgan"}, {"bgremove", "bgremove"},
                                    {"generate", "unet_sample"}, {"img2img", "unet_sample"}};
                                bool op_denied = false;
                                if (auto oit = kKindOp.find(kind_str); oit != kKindOp.end()) {
                                    // Index is now validated above, so a throw here
                                    // is a genuine internal error: surface it (treat
                                    // as denied / fail closed) rather than swallowing
                                    // it into op_denied=false (fail open).
                                    try {
                                        op_denied = !foxburrow::gpu_allows_op(
                                            dispatcher.gpu_config(gpu_pin), oit->second);
                                    } catch (const std::exception&) { op_denied = true; }
                                }
                                if (op_denied) {
                                    http::response<http::string_body> r{
                                        http::status::service_unavailable, req.version()};
                                    r.set(http::field::content_type, "application/json");
                                    nlohmann::json denied{{"status", "rejected"}};
                                    put_failure(denied, {foxburrow::ErrorReason::OpDenied,
                                                         "pinned GPU denies this op (deny_ops)"});
                                    r.body() = denied.dump();
                                    r.prepare_payload();
                                    write_http(socket, r, ec);
                                    if (ec || !req.keep_alive()) break;
                                    continue;
                                }
                                rest_job->set_pinned_gpu(gpu_pin);
                            }
                            read_scheduling_fields(q, *rest_job, foxburrow::ServiceTier::Premium);
                            write_result(rest_job);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                    }
                }

                // Unknown POST /jobs/<kind>.
                {
                    http::response<http::string_body> r{
                        http::status::not_found, req.version()};
                    r.set(http::field::content_type, "text/plain");
                    r.body() = "unknown job kind: " + kind_str + "\n";
                    r.prepare_payload();
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
            }
            // Helper: foxburrow::Job → JSON shape used by /jobs endpoints.
            auto job_to_json = [](const foxburrow::Job& j) {
                nlohmann::json out;
                const auto terminal = j.terminal_snapshot();
                out["job_id"] = j.id();
                {
                    const auto rm = j.result_meta();
                    out["result_token"] = foxburrow::delivery_token(
                        ws_instance_id() + ":result", rm.revision, rm.secret);
                }
                out["kind"]   = std::string(foxburrow::to_string(j.kind()));
                switch (terminal.state) {
                    case foxburrow::JobState::Queued:    out["state"] = "queued"; break;
                    case foxburrow::JobState::Assigned:  out["state"] = "assigned"; break;
                    case foxburrow::JobState::Running:   out["state"] = "running"; break;
                    case foxburrow::JobState::Done:      out["state"] = "done"; break;
                    case foxburrow::JobState::Failed:    out["state"] = "failed"; break;
                    case foxburrow::JobState::Cancelled: out["state"] = "cancelled"; break;
                }
                out["progress"] = j.progress_pct();
                if (auto p = j.pinned_gpu()) out["pinned_gpu"] = *p;
                const auto& err = terminal.error;
                if (!err.empty()) out["error"] = err;
                if (terminal.state == foxburrow::JobState::Failed) put_failure_class(out, terminal.reason);
                // Metadata only — this runs for EVERY job in the map, so
                // copying each full payload here would be gratuitous.
                const auto rm = j.result_meta();
                if (terminal.state == foxburrow::JobState::Done
                    && !rm.content_type.empty()) {
                    out["content_type"] = rm.content_type;
                    out["content_length"] = rm.size;
                }
                return out;
            };
            if (is_jobs_get && path_only == "/jobs") {
                auto q = parse_query(target);
                std::optional<foxburrow::JobState> sf;
                std::optional<foxburrow::JobKind>  kf;
                if (auto it = q.find("state"); it != q.end()) {
                    const auto& s = it->second;
                    if      (s == "queued")    sf = foxburrow::JobState::Queued;
                    else if (s == "assigned")  sf = foxburrow::JobState::Assigned;
                    else if (s == "running")   sf = foxburrow::JobState::Running;
                    else if (s == "done")      sf = foxburrow::JobState::Done;
                    else if (s == "failed")    sf = foxburrow::JobState::Failed;
                    else if (s == "cancelled") sf = foxburrow::JobState::Cancelled;
                }
                if (auto it = q.find("kind"); it != q.end()) {
                    const auto& s = it->second;
                    if      (s == "generate") kf = foxburrow::JobKind::Generate;
                    else if (s == "upscale")  kf = foxburrow::JobKind::Upscale;
                    else if (s == "tag")      kf = foxburrow::JobKind::Tag;
                    else if (s == "bgremove") kf = foxburrow::JobKind::Bgremove;
                }
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& j :
                     foxburrow::WorkQueue::instance().list_jobs(sf, kf)) {
                    arr.push_back(job_to_json(*j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }
            if ((is_jobs_get || is_jobs_del) && path_only.rfind("/jobs/", 0) == 0) {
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
                // Catch this BEFORE the id-shape check.
                static const std::array<const char*, 5> kKinds =
                    {"generate", "img2img", "upscale", "tag", "bgremove"};
                bool is_kind = false;
                for (auto* k : kKinds) {
                    if (id == k) { is_kind = true; break; }
                }
                if (is_kind) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::method_not_allowed,
                        "method not allowed: /jobs/" + id +
                        " accepts POST; use GET /jobs/<id> to query an existing job",
                        "method_not_allowed");
                    r.set("Allow", "POST");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                // (DELETE /jobs/<id>/<anything but result>: no such resource)
                if (is_jobs_del && !want_result && rest.find('/') != std::string::npos) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::not_found, "no such resource", "not_found");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (is_jobs_del && !want_result) {
                    // Bare DELETE is the operator's current-job action. Bot
                    // fallback requests carry both epoch fields, including
                    // across reconnects, and can affect only that attempt. A cancel
                    // naming an attempt is answered whether or not the job is here:
                    // one never seen raises the floor that refuses its claim when it
                    // comes (plan 5.5 §1). A bare one of no job here is a 404.
                    const auto cancel_query = parse_query(target);
                    std::optional<foxburrow::Epoch> cancel_epoch;
                    if (cancel_query.count("epoch_gen") || cancel_query.count("epoch_seq")) {
                        const auto parse_epoch_part = [&](const char* name, std::uint32_t& part) {
                            const auto found = cancel_query.find(name);
                            if (found == cancel_query.end() || found->second.empty()) return false;
                            const auto& text = found->second;
                            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), part);
                            return error == std::errc{} && end == text.data() + text.size();
                        };
                        foxburrow::Epoch parsed;
                        if (!parse_epoch_part("epoch_gen", parsed.gen)
                            || !parse_epoch_part("epoch_seq", parsed.seq)
                            || parsed < foxburrow::GENESIS_EPOCH) {
                            auto r = make_error_response(req.version(), req.keep_alive(),
                                http::status::bad_request, "cancel requires valid epoch_gen and epoch_seq", "bad_epoch");
                            write_http(socket, r, ec);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                        if (!claimable_job_id(id)) {
                            auto r = make_error_response(req.version(), req.keep_alive(),
                                http::status::bad_request,
                                "a cancel naming an attempt names a job id a claim could carry (letters, digits and "
                                "-_.: up to 64)", "bad_job_id");
                            write_http(socket, r, ec);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                        cancel_epoch = parsed;
                    }
                    if (!cancel_epoch && !foxburrow::WorkQueue::instance().get_job(id)) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::not_found, "no such job", "no_such_job");
                        write_http(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    const auto keep_state = cancel_query.find("keep_training_state");
                    const auto outcome = cancel_job_attempt(id, cancel_epoch,
                        keep_state != cancel_query.end() && keep_state->second == "1");
                    spdlog::info("[cancel] job={} attempt={} outcome={} (REST)", id,
                                 cancel_epoch ? fmt::format("{}.{}", cancel_epoch->gen, cancel_epoch->seq)
                                              : std::string("current"), to_wire(outcome));
                    if (!cancel_took(outcome)) {
                        auto r = make_error_response(req.version(), req.keep_alive(),
                            http::status::conflict, std::string(cancel_text(outcome)), "cancel_too_late",
                            nlohmann::json{{"outcome", to_wire(outcome)}});
                        write_http(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }
                    http::response<http::string_body> r{
                        http::status::ok, req.version()};
                    r.set(http::field::content_type, "application/json");
                    r.body() = nlohmann::json{
                        {"job_id", id}, {"status", "cancelled"}, {"outcome", to_wire(outcome)}}.dump();
                    r.prepare_payload();
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                auto jp = foxburrow::WorkQueue::instance().get_job(id);
                if (!jp) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::not_found, "no such job", "no_such_job");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }

                if (is_jobs_del) {
                    // DELETE /jobs/<id>/result → release the result
                    // body (idempotent), keep metadata. 204 No Content.
                    if (want_result) {
                        // If-Match is MANDATORY here and on GET below. The
                        // burrow-wide bearer token proves the caller is a bot
                        // instance; it does not prove this instance was
                        // offered THIS result. Only the session that received
                        // result_ready holds the secret inside the token, so
                        // requiring it is what stops one instance releasing
                        // (or, below, reading) another instance's bytes by
                        // walking small sequential job ids.
                        if (req.find(http::field::if_match) == req.end()) {
                            auto r = make_error_response(req.version(), req.keep_alive(),
                                http::status::precondition_required,
                                "If-Match with the result_token is required", "precondition_required");
                            write_http(socket, r, ec);
                            if (ec || !req.keep_alive()) break;
                            continue;
                        }
                        const auto token = req[http::field::if_match];
                        std::string_view value(token.data(), token.size());
                        if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
                            value = value.substr(1, value.size() - 2);
                        const auto cred = foxburrow::delivery_credential(
                            ws_instance_id() + ":result", value);
                        bool released = false;
                        if (cred) {
                            const auto rm = jp->result_meta();
                            released = rm.revision == cred->revision &&
                                foxburrow::secret_equals(rm.secret, cred->secret) &&
                                foxburrow::WorkQueue::instance().release_result(id, cred->revision);
                        }
                        http::response<http::string_body> r{
                            released ? http::status::no_content : http::status::precondition_failed,
                            req.version()};
                        r.prepare_payload();
                        write_http(socket, r, ec);
                        if (ec || !req.keep_alive()) break;
                        continue;
                    }

                }

                if (!want_result) {
                    if (!write_json(job_to_json(*jp))) break;
                    if (!req.keep_alive()) break;
                    continue;
                }

                // /result — depends on state + result bytes.
                const auto terminal = jp->terminal_snapshot();
                const auto state = terminal.state;
                if (state == foxburrow::JobState::Failed) {
                    nlohmann::json typed;
                    put_failure_class(typed, terminal.reason);
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::internal_server_error,
                        "job failed: " + terminal.error, "job_failed", typed);
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (state != foxburrow::JobState::Done) {
                    auto j = job_to_json(*jp);
                    auto res = make_json_response<http::string_body>(
                        req.version(), req.keep_alive(), j);
                    res.result(http::status::accepted);
                    write_http(socket, res, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                // If-Match is MANDATORY (see the DELETE branch above for why):
                // a GET with no precondition used to hand back the current
                // bytes to any bearer of the burrow-wide token, which made
                // every job's result readable by id enumeration.
                if (req.find(http::field::if_match) == req.end()) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::precondition_required,
                        "If-Match with the result_token is required", "precondition_required");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                const auto requested_token = req[http::field::if_match];
                std::string_view expected_token(requested_token.data(), requested_token.size());
                if (expected_token.size() >= 2 && expected_token.front() == '"' &&
                    expected_token.back() == '"')
                    expected_token = expected_token.substr(1, expected_token.size() - 2);
                const auto expected = foxburrow::delivery_credential(
                    ws_instance_id() + ":result", expected_token);
                // Revision AND secret, in constant time. A garbage token fails
                // closed. Both checks (pre-copy and on the copied snapshot)
                // use the same predicate so a renewal racing the copy cannot
                // hand out bytes under a credential minted for older ones.
                const auto matches = [&](std::uint64_t revision, std::string_view secret) {
                    return expected && expected->revision == revision &&
                           foxburrow::secret_equals(secret, expected->secret);
                };
                {
                    const auto rm = jp->result_meta();
                    if (!matches(rm.revision, rm.secret)) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::precondition_failed, "result revision changed", "result_changed");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                    }
                }
                auto rr = jp->result();
                // The copied snapshot is authoritative if release or a renewed
                // claim raced the cheap pre-copy version check.
                if (!matches(rr.revision, rr.secret)) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::precondition_failed, "result revision changed", "result_changed");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (rr.bytes.empty()) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::internal_server_error,
                        "result bytes empty despite state=done",
                        "result_empty");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                http::response<http::vector_body<std::uint8_t>> r{
                    http::status::ok, req.version()};
                r.set(http::field::content_type,
                      rr.content_type.empty() ? "application/octet-stream"
                                              : rr.content_type);
                r.set(http::field::etag, "\"" + foxburrow::delivery_token(
                    ws_instance_id() + ":result", rr.revision, rr.secret) + "\"");
                r.body() = std::move(rr.bytes); // Move the response snapshot; job keeps its result.
                r.prepare_payload();
                write_http_result(socket, r, ec, stopping);
                if (ec || !req.keep_alive()) break;
                continue;
            }

            // POST /loras/classify → what the registry's classifier makes of a
            // safetensors HEADER (the body: the header's JSON text, as it is in
            // the file after its 8-byte length). Nothing is stored. The answer
            // is what this burrow will say of the file once it is installed:
            //   { "kind": "lora" | a family's word | "unknown",
            //     "arch": the architecture a test found in a LoRA (absent: none),
            //     "reason": why the kind is unknown: the classifier's own words,
            //               or that the file is a family's component,
            //     "structure_error": for a LoRA whose modules do not fit together,
            //                        the first reason (lora_structure.hpp; absent: they fit),
            //     "classifier_revision": N }
            // Parsed once, by the parser and under the limits a file's header
            // is (parse_safetensors_metadata), within this server's body limit.
            if (req.method() == http::verb::post && path_only == "/loras/classify") {
                nlohmann::json out;
                try {
                    std::string reason;
                    const auto header = foxburrow::parse_safetensors_header_text(req.body());
                    const auto result = foxburrow::classify_safetensors_header(header, reason);
                    out["kind"] = foxburrow::model_kind_word(result.kind);
                    if (result.kind == ModelKind::LoRA && result.lora_arch)
                        out["arch"] = std::string(foxburrow::family_to_string(*result.lora_arch));
                    if (result.kind == ModelKind::LoRA)
                        if (auto error = foxburrow::adapter_structure_error(header)) out["structure_error"] = *error;
                    if (result.kind == ModelKind::Unknown)
                        out["reason"] = reason;
                    else if (out["kind"] == "unknown")
                        out["reason"] = "a model component (a text encoder or a VAE), not a LoRA or a checkpoint";
                    out["classifier_revision"] = foxburrow::kClassifierRevision;
                } catch (const std::exception& e) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::bad_request,
                        std::string("classify: ") + e.what()
                            + " (body: the JSON text of a safetensors header)",
                        "bad_request");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // /capacity → load-balancer-facing snapshot of per-endpoint
            // concurrency, queue depth, and latency percentiles. The LB in
            // front of multiple Foxburrow instances reads this to decide
            // where to route the next request.
            if (path_only == "/capacity") {
                const auto& ekeys = foxburrow::kTrafficKindWords;
                // The capability whose cards serve each kind, in the same order.
                static constexpr auto caps = std::to_array<foxburrow::Capability>({
                    foxburrow::Capability::of(foxburrow::ModelFamily::SDXL), foxburrow::kCapUpscale,
                    foxburrow::kCapTags, foxburrow::kCapBgRemove, foxburrow::kCapEmbed});
                static_assert(caps.size() == foxburrow::kTrafficKindCount);
                auto snap = global_traffic_stats().snapshot();
                auto wstats = dispatcher.worker_statuses();

                nlohmann::json out;
                out["endpoints"] = nlohmann::json::object();
                for (std::size_t i = 0; i < ekeys.size(); ++i) {
                    // total_for_capability, NOT the open-coded loop this used to
                    // run and NOT max_concurrent(kind).
                    //
                    // The open-coded loop skipped only `warming_up`, so it
                    // counted QUARANTINED and locally-offlined cards as
                    // capacity — /status's number excludes them, and the two
                    // fields have the same name.
                    //
                    // max_concurrent(kind) is not the right source either,
                    // despite being what /status uses: it counts workers that
                    // can IMMEDIATELY accept, i.e. it already excludes busy
                    // runners. The LB reads this endpoint as
                    // `max_concurrent - in_flight`, so feeding it a
                    // busy-excluding count would subtract in-flight work twice
                    // and under-report free capacity — trading one lie for
                    // another. total_for_capability is the STATIC ceiling
                    // (warming and quarantined excluded, busy state ignored),
                    // which is what a ceiling minus in_flight should mean.
                    nlohmann::json e;
                    e["max_concurrent"]      = dispatcher.total_for_capability(caps[i], /*subtract_running=*/false);   // ceiling, not remaining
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
            // from the per-device GpuLedger — SDXL components, upscalers,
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
                    j["online"]           = s.online;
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
            // GpuLedger's snapshot (sorted most-recently-used first) plus
            // the full budget ledger. THIS IS THE ONLY READ PATH for the
            // numbers every residency decision is made from — the daemon has no
            // CLI entrypoints — so it reports the derivation, not just the
            // result: budget vs available vs cached_available, the off-pool
            // constant subtracted from both, and the allocator fence.
            //
            // Two rows may quote the same `store_id`: with parallel_stages > 1
            // several logical workers share ONE registry per physical card.
            // That is correct and load-bearing. Distinct store_ids on the same
            // `cuda_index` would mean split-brain residency — N lanes each
            // keeping a private ledger of the same memory, with the allocator
            // fenced at 1/N of the card.
            // GET /api/v1/vram/map — THE ALLOCATOR'S ACTUAL LAYOUT.
            //
            // /vram below answers "which models are resident", a residency
            // question. This answers "what does the memory look like", which is
            // what every hard diagnosis this month actually needed: a weights
            // band smaller than one CLIP-G, a 577 MiB ask evicting a 1326 MiB
            // slot because the middle had no contiguous run left, slots carved
            // at a bf16 size for fp8 tenants. All of that was reconstructed
            // from log archaeology because nothing could be asked directly.
            //
            // ONE ENTRY PER PHYSICAL CARD, not per lane: the arena is per
            // device, and /vram's per-lane shape has already misled a reader
            // into thinking a 3-lane card held three copies of its weights.
            if (path_only == "/vram/map") {
                nlohmann::json arr = nlohmann::json::array();
                std::set<int> seen_dev;
                for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                    const auto& card =
                        foxburrow::Gpus::instance().lane(static_cast<int>(i)).card();
                    const int dev = card.device().index();
                    if (!seen_dev.insert(dev).second) continue;
                    auto* a = fb::FbCudaAllocator::instance().arena(dev);
                    if (a == nullptr) continue;
                    const auto v = a->layout_view();
                    nlohmann::json j;
                    j["device"]         = dev;
                    j["name"]           = card.name();
                    j["uuid"]           = card.uuid();
                    j["arena_bytes"]    = v.arena.bytes;
                    j["admissible"]     = v.admissible;
                    // The largest SINGLE allocation the card can still serve.
                    // Lower than `admissible` for two unrelated reasons, and
                    // conflating them is how a metric misleads: the bands are
                    // DISJOINT REGIONS (no allocation spans two), and each band
                    // may be internally chopped by churn. Only the second is
                    // fragmentation.
                    j["max_contiguous"] = v.max_contiguous;
                    // COARSE fragmentation figure, and honestly labelled as
                    // such: under the unified space there is ONE view row, so
                    // this is (physical budget - va_live) minus the WORKSPACE
                    // band's largest claimable VA run. Free bytes whose reach
                    // lives in the durable band (post-eviction) therefore
                    // count as "fragmented" here even though they are one
                    // contiguous durable run — the per-band derivation this
                    // comment used to describe needs per-band rows this view
                    // no longer carries. Usually masked by the 4x VA reserve
                    // (the workspace run dwarfs physical free); feeds no
                    // admission decision; the per-band truth an operator
                    // needs is in the granule map's first three lines
                    // (bands[0].blocks).
                    std::size_t frag = 0;
                    for (const auto& b : v.bands) {
                        const std::size_t free_b = b.capacity > b.live
                                                 ? b.capacity - b.live : 0;
                        if (free_b > b.largest_free) frag += free_b - b.largest_free;
                    }
                    j["fragmented"]     = frag;
                    j["pending_free"]   = v.pending_free;
                    j["poisoned"]       = v.poisoned;
                    j["rings"]          = v.rings;
                    j["ring_bytes"]     = v.ring_bytes;
                    nlohmann::json bands = nlohmann::json::array();
                    for (const auto& b : v.bands) {
                        nlohmann::json e;
                        e["name"]         = b.name;
                        e["base"]         = b.base;
                        e["capacity"]     = b.capacity;
                        e["live"]         = b.live;
                        e["peak"]         = b.peak;
                        e["virgin"]       = b.virgin;
                        e["largest_free"] = b.largest_free;
                        if (b.low_reserve != 0) e["low_reserve"] = b.low_reserve;
                        e["blocks"] = b.blocks;
                        bands.push_back(std::move(e));
                    }
                    j["bands"] = std::move(bands);
                    nlohmann::json slots = nlohmann::json::array();
                    for (const auto& s : v.slots) {
                        nlohmann::json e;
                        e["layout_key"] = s.key;
                        e["base"]       = s.base;
                        e["capacity"]   = s.capacity;
                        e["used"]       = s.used;
                        e["tenant"]     = s.tenant;
                        e["pins"]       = s.pins;
                        e["home"]       = s.from_weights_band ? "weights" : "middle";
                        e["last_use"]   = s.last_use;
                        // The waste that made fp8 buy no residency: a slot
                        // carved for a bf16 module still holding an fp8 one.
                        e["slack"]      = s.capacity > s.used
                                        ? s.capacity - s.used : 0;
                        slots.push_back(std::move(e));
                    }
                    j["slots"] = std::move(slots);
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            if (path_only == "/vram") {
                nlohmann::json arr = nlohmann::json::array();
                for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                    const auto& card =
                        foxburrow::Gpus::instance().lane(static_cast<int>(i)).card();
                    if (!card.has_residency()) continue;
                    nlohmann::json j;
                    j["index"]            = i;              // logical worker (lane)
                    j["cuda_index"]       = card.cuda_index();       // physical card
                    j["store_id"]         = card.residency_store_id();
                    j["device"]           = card.device().str();
                    j["total_vram_bytes"] = card.placeable_vram();
                    j["tagger_reserved_bytes"] = card.tagger_reserved_bytes();
                    j["free_vram_bytes"]  = card.arena_free_vram();
                    j["resident_bytes"]   = card.resident_bytes();

                    // THE ARENA'S OWN MAP, not a ledger's account of it.
                    //
                    // The five fields that used to sit here -- budget,
                    // cached_available, reclaimable, reserved, and the
                    // offpool/card_total/fence trio -- described a bookkeeping
                    // layer that no longer exists. Several were already
                    // structurally zero and reported as such "so a dashboard
                    // need not tell a missing key from an explicit 0", which is
                    // a fair argument for keeping a zero and no argument at all
                    // for keeping a whole accessor alive on Gpu to produce it.
                    //
                    // What replaces them is the thing that actually hands out
                    // the memory: per-band live/capacity/virgin plus the slot
                    // table, which answers the question a /vram reader is
                    // really asking -- the arena had how much, and WHERE. A
                    // single "available" scalar could never answer the second
                    // half, and that is precisely the gap that let a request
                    // fall through to stock on a card reporting gigabytes free.
                    j["available_bytes"]     = card.available_bytes();
                    j["max_available_bytes"] = card.max_available_bytes();
                    if (const auto* a = card.arena(); a != nullptr) {
                        j["occupancy"]   = a->occupancy();
                        const auto physical = a->space_stats();
                        j["physical_budget_bytes"] = physical.budget;
                        j["vmm_physical_bytes"] = physical.physical;
                        j["external_claimed_bytes"] = physical.external;
                        j["external_cleanup_queued"] = a->has_deferred_releases();
                        j["failed_release_bytes"] = physical.failed_release;
                        const auto execution = a->execution_capacity();
                        j["execution_held_bytes"] = execution.held_bytes;
                        j["execution_headroom_bytes"] = execution.headroom_bytes;
                        j["execution_reservations"] = nlohmann::json::array();
                        for (const auto& claim : execution.reservations)
                            j["execution_reservations"].push_back({
                                {"stage_id", *claim.owner}, {"bytes", claim.bytes},
                                {"shared_bytes", claim.shared_bytes},
                                {"remaining_bytes", claim.remaining_bytes}});
                        j["execution_storage"] = nlohmann::json::array();
                        for (const auto& storage : execution.storage)
                            j["execution_storage"].push_back({
                                {"stage_id", storage.owner ? *storage.owner : std::string{}},
                                {"bytes", storage.bytes}});
                        j["external_allocations"] = nlohmann::json::array();
                        for (const auto& allocation : execution.external)
                            j["external_allocations"].push_back({
                                {"id", allocation.id}, {"owner", allocation.owner},
                                {"stage_id", allocation.execution},
                                {"bytes", allocation.bytes}});
                        // P6 step c endpoint: under the ledger map source the
                        // slot view IS the map's named weight extents; the
                        // arena-side textual report retires with the Tracer.
                        j["slot_report"] =
                            "(retired — slots are the map's named weight "
                            "extents under the ledger source)";
                        j["all_pinned"]  = a->all_pinned();
                        const auto ss = a->stream_stats();
                        j["stream"] = {
                            {"attempted", ss.attempted},
                            {"deferred",  ss.deferred},
                            {"immediate", ss.immediate},
                        };
                    }

                    // THE 1-D MEMORY MAP (owner-requested): VRAM left to
                    // right, every extent NAMED off its live owner object —
                    // queryable any time, same lines the OOM inventory prints.
                    j["map"] = foxburrow::vram_map_lines(card.cuda_index());

                    // Capability class. Quantization is a per-card fork of one
                    // master and the forks are large enough to flip
                    // feasibility (anima_dit 2441 MiB fp8 vs 4009 bf16;
                    // ltx_gemma 8900 packed NVFP4 vs 24576 dequantised on
                    // Ada), so "what can this card execute" belongs next to
                    // "what will fit on it".
                    if (static_cast<std::size_t>(i) <
                        foxburrow::Gpus::instance().lane_count()) {
                        const auto gc = foxburrow::GpuClass::of(
                            foxburrow::Gpus::instance().lane(static_cast<int>(i)).card());
                        j["gpu_class"] = {
                            {"cc",              gc.cc()},
                            {"fp8_tensorcores", gc.fp8_tensorcores},
                            {"fp4_tensorcores", gc.fp4_tensorcores},
                            {"h2d_gbps",        gc.h2d_gbps()},
                            {"link_gbps",       gc.link_gbps},
                            {"contention_group",gc.contention_group},
                            {"describe",        gc.describe()},
                        };
                    }

                    // Content identity per entry. Entries sharing a payload are
                    // ONE set of bytes on the card: evicting all but the last
                    // holder frees nothing, which is why a planner that sums
                    // declared bytes over a shared payload over-promises.
                    // `payload_shared_by` counts holders within this card.
                    const auto snap = card.residency_snapshot();
                    std::unordered_map<std::string, int> holders;
                    for (const auto& e : snap)
                        if (e.payload.valid()) ++holders[e.payload.digest.hex()];

                    nlohmann::json ents = nlohmann::json::array();
                    for (const auto& e : snap) {
                        const std::string pay =
                            e.payload.valid() ? e.payload.digest.hex() : std::string{};
                        // access_count and score are gone. Both fed the eviction
                        // scorer -- how often a component was used and what that
                        // made it worth keeping -- and with fixed per-layout
                        // slots there is no scored comparison left to make: the
                        // victim is the occupant of the slot being claimed.
                        nlohmann::json ent;
                        ent["token"]             = e.token;
                        ent["family"]            = e.family;
                        ent["subkind"]           = e.subkind;
                        ent["label"]             = e.label;
                        ent["bytes"]             = e.bytes;
                        ent["age_s"]             = e.age_s;
                        ent["idle_s"]            = e.idle_s;
                        ent["pinned"]            = e.pinned;
                        ent["payload"]           = pay;
                        ent["payload_shared_by"] = pay.empty() ? 1 : holders[pay];
                        ents.push_back(std::move(ent));
                    }
                    j["entries"] = std::move(ents);
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }


            // === GET /host_cache — what's currently in system RAM ===
            // Returns each model-file cache the daemon owns: the typed
            // Cache<SDXLCheckpoint> (the new SDXL hot path — entries are
            // Weights bags in pageable heap, source file already closed)
            // and the legacy FileCaches for checkpoints (Z-Image/Flux2),
            // LoRAs, and standalone VAEs (mmap-backed). Each entry is
            // listed in LRU order (lru_position 0 = MRU, last = next
            // eviction victim). Also reports the global disk-loader gate
            // (permits cap + in-flight) so operators can see whether
            // cold loads are queueing on the storage pool.
            if (req.method() == http::verb::get && path_only == "/host_cache") {
                // Every host cache is gone: materialised checkpoints are in the
                // [cache-N] pools below, and the four file caches held mmaps
                // rather than bytes. The array stays in the response so the
                // shape does not change for readers; it is simply empty now,
                // which is itself the answer to "which layer are the bytes in".
                nlohmann::json caches = nlohmann::json::array();

                // Pool retention and physical host capacity are separate facts;
                // all pools expose the same authoritative domain snapshot fields.
                nlohmann::json pools = nlohmann::json::array();
                if (foxburrow::ModelCache::initialised()) {
                    for (auto* p : foxburrow::ModelCache::system().pools()) {
                        nlohmann::json j;
                        j["id"]             = p->id();
                        j["forever"]        = p->forever();
                        const auto capacity = p->capacity_snapshot();
                        j["resident_bytes"] = capacity.pool_resident_bytes;
                        j["pending_bytes"] = capacity.pool_pending_bytes;
                        j["max_bytes"] = capacity.retention_target_bytes;
                        j["retention_target_bytes"] = capacity.retention_target_bytes;
                        j["domain_limit_bytes"] = capacity.limit_bytes;
                        j["domain_resident_bytes"] = capacity.resident_bytes;
                        j["domain_pending_bytes"] = capacity.pending_bytes;
                        j["entry_count"]    = p->entry_count();
                        {
                            // Storage charged here that no entry names, by size
                            // band: who is keeping evicted storage alive shows up
                            // as the band it lands in.
                            auto sizes = p->detached_allocation_sizes();
                            std::sort(sizes.begin(), sizes.end(), std::greater<>());
                            std::size_t total = 0;
                            std::map<std::string, std::pair<std::size_t, std::size_t>> bands;
                            for (const auto n : sizes) {
                                total += n;
                                const auto mib = n >> 20;
                                const char* band = mib < 64 ? "<64MiB" : mib < 512 ? "64-512MiB"
                                    : mib < 2048 ? "512MiB-2GiB" : mib < 8192 ? "2-8GiB" : ">=8GiB";
                                auto& b = bands[band];
                                ++b.first;
                                b.second += n;
                            }
                            nlohmann::json d;
                            d["count"] = sizes.size();
                            d["bytes"] = total;
                            for (const auto& [band, cb] : bands)
                                d["bands"][band] = {{"count", cb.first}, {"bytes", cb.second}};
                            nlohmann::json top = nlohmann::json::array();
                            for (std::size_t i = 0; i < sizes.size() && i < 12; ++i) top.push_back(sizes[i]);
                            d["largest"] = std::move(top);
                            j["detached"] = std::move(d);
                        }
                        nlohmann::json ents = nlohmann::json::array();
                        for (const auto& e : p->entries()) {
                            ents.push_back({
                                {"key",          e.key.short_hex()},
                                {"type",         e.type},
                                {"label",        e.key.ref.label},
                                {"bytes",        e.bytes},
                                {"idle_s",       e.idle_s},
                                {"lru_position", e.lru_position},
                            });
                        }
                        j["entries"] = std::move(ents);
                        pools.push_back(std::move(j));
                    }
                }

                nlohmann::json out;
                out["caches"] = std::move(caches);
                out["pools"]  = std::move(pools);
                out["loader_gate"] = {
                    {"permits",  foxburrow::model_loader_gate().permits()},
                    {"inflight", foxburrow::model_loader_gate().inflight()},
                };
                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }


            // === GET /plan — the plan cache's counts and evaluation times (design §12, Q-F).
            if (req.method() == http::verb::get && path_only == "/plan") {
                const auto stats = foxburrow::plan::plan_cache_stats();
                nlohmann::json j;
                j["keys"] = stats.keys;
                j["variants"] = stats.variants;
                j["exact_keys"] = stats.exact_keys;
                j["memo_entries"] = stats.memo_entries;
                j["traces"] = stats.traces;
                j["evaluations"] = stats.evaluations;
                j["memo_hits"] = stats.memo_hits;
                j["settle_checks"] = stats.settle_checks;
                j["settle_differences"] = stats.settle_differences;
                j["settle_refusals"] = stats.settle_refusals;
                j["settle_errors"] = stats.settle_errors;
                j["exact_hits"] = stats.exact_hits;
                j["failures"] = stats.failures;
                const auto quantiles = [](const foxburrow::plan::PlanEvaluationQuantiles& q) {
                    return nlohmann::json{{"count", q.count}, {"p50_ms", q.p50_ms}, {"p99_ms", q.p99_ms},
                                          {"max_ms", q.max_ms}};
                };
                const auto counts = [](const std::vector<std::pair<std::string, std::uint64_t>>& reasons) {
                    nlohmann::json out = nlohmann::json::object();
                    for (const auto& [reason, count] : reasons) out[reason] = count;
                    return out;
                };
                j["ops"] = nlohmann::json::array();
                for (const auto& t : stats.ops)
                    j["ops"].push_back({{"family", t.family}, {"op", t.op},
                                        {"answered", quantiles(t.answered)}, {"unanswered", quantiles(t.unanswered)},
                                        {"preparation", quantiles(t.preparation)},
                                        {"settle", quantiles(t.settle)},
                                        {"full_traces", counts(t.full_traces)}, {"discards", counts(t.discards)},
                                        {"fanout_tasks", t.fanout_tasks}, {"fanout_inline", t.fanout_inline},
                                        {"keys", t.keys}, {"variants", t.variants},
                                        {"phase_mean_ms", {{"values_guards", t.phase_mean_ms[0]},
                                                           {"uses", t.phase_mean_ms[1]},
                                                           {"replay", t.phase_mean_ms[2]},
                                                           {"plans", t.phase_mean_ms[3]}}},
                                        {"replay_mean", {{"bodies", t.replay_bodies_mean},
                                                         {"operations", t.replay_ops_mean},
                                                         {"skipped_passes", t.replay_skipped_mean},
                                                         {"reused_passes", t.replay_reused_mean},
                                                         {"cycled_passes", t.replay_cycled_mean}}}});
                // (published outputs against their plans' forecasts, per stage op: a miss is a defect of the
                //  planner's output mapping or layout formulas, never of the job)
                // (stages planned ahead of their inputs, per stage op: what became of each)
                j["ahead"] = nlohmann::json::array();
                for (const auto& a : stats.ahead) j["ahead"].push_back({{"op", a.op}, {"outcomes", counts(a.outcomes)}});
                // (coverage probes, per stage op: what became of each)
                j["probes"] = nlohmann::json::array();
                for (const auto& p : stats.probes) j["probes"].push_back({{"op", p.op}, {"outcomes", counts(p.outcomes)}});
                j["forecasts"] = nlohmann::json::array();
                for (const auto& f : stats.forecasts)
                    j["forecasts"].push_back({{"op", f.op}, {"checks", f.checks}, {"misses", f.misses}});
                if (!write_json(j)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // === GET /taggers, /bgremovers, /upscalers — auxiliary model lists.
            // Returns a stable shape per entry: name, loaded_on (the scheduler slots whose card holds a copy),
            // and for taggers pinned_on (the slots whose card's configuration pins it).
            if (req.method() == http::verb::get &&
                (path_only == "/taggers" || path_only == "/bgremovers" || path_only == "/upscalers")) {
                const bool taggers = path_only == "/taggers";
                const auto [unit_kind, row_kind] = taggers
                    ? std::pair{foxburrow::ModelKind::Tagger, foxburrow::ModelSubkind::Tagger}
                    : path_only == "/bgremovers"
                        ? std::pair{foxburrow::ModelKind::BgRemover, foxburrow::ModelSubkind::Bgremover}
                        : std::pair{foxburrow::ModelKind::Upscaler, foxburrow::ModelSubkind::Upscaler};
                auto names = foxburrow::ready_unit_names(unit_kind);
                std::sort(names.begin(), names.end());
                nlohmann::json arr = nlohmann::json::array();
                for (const auto& n : names) {
                    nlohmann::json j;
                    j["name"] = n;
                    if (taggers) j["pinned_on"] = nlohmann::json::array();
                    j["loaded_on"] = nlohmann::json::array();
                    for (std::size_t i = 0; i < dispatcher.worker_count(); ++i) {
                        const auto& card = foxburrow::Gpus::instance().lane(static_cast<int>(i)).card();
                        if (card.resident_bytes_for(row_kind, n) > 0) j["loaded_on"].push_back(i);
                        if (taggers && card.policy_pinned(row_kind, n)) j["pinned_on"].push_back(i);
                    }
                    arr.push_back(std::move(j));
                }
                if (!write_json(arr)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // GET /status is the same authoritative control-plane snapshot sent
            // over WebSocket. Keeping a second assembler here had drifted in
            // card indexing, health, slot accounting and residency fields.
            if (req.method() == http::verb::get && path_only == "/status") {
                auto out = status_snapshot_json(dispatcher);
                const OwnershipView ownership(OwnershipFrame::Status);
                ownership.write_shared(out);
                out["attempts"] = ownership.attempts(*request_ns);
                append_terminal_outbox(out);
                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            // === POST /admin/reload_config — re-read the INI and re-apply the
            // knobs that are safe to change under load: the fragmentation
            // teardown-escalation settings. NOT api_token (which this comment
            // used to claim), and NOT the admission mode or the
            // emptyCache/prefetch gates — flipping admission mid-flight would
            // account in-flight reservations under one policy and release them
            // under another. The response lists exactly what was applied.
            if (req.method() == http::verb::post && path_only == "/admin/test_fault") {
                // A failure made on purpose for ONE NAMED JOB (gpu_runner.hpp, arm_test_fault):
                //   {"job_id": "<id>", "kind": "stage_failure" | "none"}
                // "none" takes an arming back. There is no form of this without a job id.
                nlohmann::json out;
                try {
                    const auto body = nlohmann::json::parse(req.body());
                    const auto job_id = body.at("job_id").get<std::string>();
                    const auto kind = body.at("kind").get<std::string>();
                    if (job_id.empty()) throw std::invalid_argument("job_id is empty");
                    if (kind == "none") {
                        out["status"] = foxburrow::disarm_test_fault(job_id) ? "disarmed" : "not_armed";
                    } else if (kind == "stage_failure") {
                        foxburrow::arm_test_fault(job_id);
                        out["status"] = "armed";
                    } else {
                        throw std::invalid_argument("kind must be stage_failure or none");
                    }
                    out["job_id"] = job_id;
                } catch (const std::exception& e) {
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::bad_request,
                        std::string("test_fault: ") + e.what()
                            + " (body: {\"job_id\": \"<id>\", \"kind\": \"stage_failure\"|\"none\"})",
                        "bad_request");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                if (!write_json(out)) break;
                if (!req.keep_alive()) break;
                continue;
            }

            if (req.method() == http::verb::post && path_only == "/admin/reload_config") {
                // Re-read INI + apply runtime-safe knobs. main.cpp
                // registers the actual handler via register_reload_handler;
                // we invoke it and echo the applied keys.
                std::vector<std::string> applied;
                try {
                    applied = foxburrow::trigger_reload();
                } catch (const std::exception& e) {
                    // A config that fails to parse must NOT answer ok. It used
                    // to: the handler caught the parse error, logged a warning,
                    // and returned an empty applied-list that this endpoint
                    // reported as success.
                    auto r = make_error_response(req.version(), req.keep_alive(),
                        http::status::bad_request,
                        std::string("config reload failed: ") + e.what(),
                        "reload_failed");
                    write_http(socket, r, ec);
                    if (ec || !req.keep_alive()) break;
                    continue;
                }
                events.publish(ConfigReloaded{"foxburrow.ini"});
                nlohmann::json out;
                out["status"]  = "ok";
                out["applied"] = applied;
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
                write_http(socket, r, ec);
            }
            if (ec || !req.keep_alive()) break;

            }  // end Finding-A guard try
            catch (const foxburrow::QueueUnavailable& e) {
                auto r = make_error_response(req.version(), req.keep_alive(),
                    http::status::service_unavailable, e.what(), "capacity");
                write_http(socket, r, ec);
                if (ec || !req.keep_alive()) break;
                continue;
            }
            catch (const BadParamError& bpe) {
                auto r = make_error_response(req.version(), req.keep_alive(),
                    http::status::bad_request, bpe.what(), "bad_param");
                write_http(socket, r, ec);
                if (ec || !req.keep_alive()) break;
                continue;
            }
        }
    } catch (const std::exception& e) {
        spdlog::warn("http[{}] connection error: {}", conn_id, e.what());
    } catch (...) {
        spdlog::warn("http[{}] connection error: unknown exception", conn_id);
    }
    beast::error_code ignored;
    socket.shutdown(tcp::socket::shutdown_send, ignored);
    // LINGERING CLOSE (RFC 9112 9.6). A response sent before the request's body was read (a LoRA
    // already present, a refusal) leaves that body arriving: closing on unread data sends a reset,
    // and the reset can destroy the answer before the client has read it (the client sees a broken
    // pipe, not the answer). The rest is read and dropped until the client closes, for a few seconds
    // at most; a client that has read its answer closes at once.
    // (not a socket handed to a WebSocket session; not while the server is stopping, which waits for this
    // thread)
    if (socket.is_open() && !stopping.load(std::memory_order_relaxed)) {
        try {
            foxburrow::SocketDeadline linger(socket, std::chrono::seconds(kLingerSeconds));
            std::array<char, 64 * 1024> drop;
            while (!ignored) socket.read_some(asio::buffer(drop), ignored);
        } catch (const std::exception& e) {
            spdlog::debug("http[{}] closed without lingering: {}", conn_id, e.what());
        }
    }
    spdlog::debug("http[{}] handler exit", conn_id);
}

}  // anonymous namespace

struct HttpServer::Impl {
    asio::io_context ioc;
    asio::executor_work_guard<asio::io_context::executor_type> io_work{ioc.get_executor()};
    tcp::acceptor acceptor;

    // Dedicated pool for SYNCHRONOUS HTTP connection handling.
    //
    // Synchronous HTTP runs here while the io_context services connection
    // deadlines, accepts and established WebSocket sessions. A partial request
    // cannot occupy a worker past its operation deadline.
    asio::thread_pool http_pool;
    // Sockets accepted but not yet picked up by a pool thread. asio's task queue
    // is unbounded and accept() re-arms unconditionally, so this is the only
    // backpressure between the listener and the fd table.
    std::atomic<int> http_queue_depth{0};
    int              http_queue_cap = 0;   // set from the pool size below
    // What we ACTUALLY bound, for the startup line — which used to print a
    // literal "0.0.0.0" regardless of configuration.
    std::string      bound_address = "0.0.0.0";

    Impl(uint16_t port, int http_pool_threads, const std::string& address)
        : acceptor(ioc),
          http_pool(static_cast<std::size_t>(http_pool_threads > 0
                                             ? http_pool_threads : 8)) {
        // 4x the pool. Deep enough that an ordinary burst just waits, shallow
        // enough that a stall cannot hoard thousands of fds.
        http_queue_cap = (http_pool_threads > 0 ? http_pool_threads : 8) * 4;
        // Build the acceptor manually so we can set SO_REUSEADDR
        // BEFORE bind. The convenient acceptor(ioc, endpoint)
        // constructor binds immediately, so a restart-after-kill
        // race can hit EADDRINUSE while the previous instance's
        // socket is still in TIME_WAIT. Common, harmless, but
        // looks scary ("Aborted (core dumped)" via uncaught
        // boost::system_error from acceptor's terminate handler).
        // BIND THE CONFIGURED ADDRESS. This used to be an unconditional
        // tcp::v4() (INADDR_ANY) while [server] address was parsed and dropped,
        // so `address = 127.0.0.1` silently exposed an unauthenticated API on
        // every interface.
        //
        // A bad address REFUSES TO START rather than falling back to v4(): the
        // whole point of setting it is to NARROW exposure, and a silent
        // widening fallback reproduces exactly the bug being fixed.
        tcp::endpoint ep(tcp::v4(), port);
        if (!address.empty() && address != "0.0.0.0") {
            beast::error_code aec;
            const auto addr = asio::ip::make_address(address, aec);
            if (aec) {
                throw std::runtime_error(
                    "[server] address '" + address + "' is not a valid IP address: "
                    + aec.message() + " — refusing to start rather than binding "
                    "every interface");
            }
            ep = tcp::endpoint(addr, port);
        }
        bound_address = ep.address().to_string();
        acceptor.open(ep.protocol());
        acceptor.set_option(asio::socket_base::reuse_address(true));
        acceptor.bind(ep);
        acceptor.listen();
    }
};

HttpServer::HttpServer(Dispatcher& dispatcher, EventBus& bus,
                       uint16_t port, int io_threads,
                       std::string api_token, std::string address,
                       int stream_handlers)
    : dispatcher_(dispatcher), events_(bus), port_(port),
      io_threads_(io_threads), api_token_(std::move(api_token)),
      // Size the HTTP pool generously relative to io threads: these threads
      // spend their lives BLOCKED on keep-alive reads, so the pool is sized for
      // concurrent idle connections, not for CPU parallelism. A streamed LLM
      // reply holds its thread for the whole generation, so the pool also
      // grows by the burrow's LLM sequence slots.
      impl_(std::make_unique<Impl>(port, (io_threads > 0 ? io_threads * 8 : 32) + std::max(0, stream_handlers),
                                   address))
{
    // Start the live-status broadcaster — pushes per-kind capacity over
    // WS to all sessions subscribed to the `status` topic. Sleeping
    // 5s heartbeat + immediate wake on every job state transition.
    StatusBroadcaster::get().install(&dispatcher_);
    dispatcher_.set_status_dirty_hook([]{
        StatusBroadcaster::get().notify_dirty();
    });

    // Push a coalesced inventory_delta when the on-disk catalog changes at
    // runtime, so hot-dropped models/loras reach the bot without a reconnect.
    InventoryDeltaBroadcaster::get().install(&dispatcher_);

    // Wire foxburrow EventBus → WebSocket. Every Job lifecycle event
    // (submitted / assigned / done / failed) is mirrored as a
    // `job_event` frame on the catch-all `jobs` topic and the per-id
    // `job:<id>` topic; terminal transitions also push `result_ready`
    // point-to-point to the submitting session.
    // Monotonic, stage-granular progress for the bot's progress bar.
    // Maps a stage op tag to the cumulative % complete when that stage
    // STARTS. Ordering follows the canonical SDXL/Z-Image/Flux2 DAGs
    // (text_encode → init → denoise_base → [hires: esrgan → vae_encode →
    // denoise_hires →] vae_decode → finalize). Unknown ops report -1
    // (omitted from the frame). Within a sampling stage the bar moves by
    // its steps: the StageProgress subscriber below.
    auto stage_progress_pct = [](const std::string& op) -> int {
        // HIRES-TAIL STAGES FIRST. These are substring tests, and the hires op
        // tags CONTAIN the base-pass ones: `anima_dit_sample_hires` contains
        // "dit_sample", so it matched the 20 branch and reported 20% for a stage
        // that is nearly done — the bar ran 10 -> 20 -> 92 -> 70 -> 20 -> 92 -> 98
        // against the "never jumps backward" contract below. stage_kind_from_op_tag
        // already orders the hires tests first for exactly this reason; mirror it.
        const bool is_hires = op.find("_hires") != std::string::npos;
        if (is_hires) {
            if (op.find("hires_encode") != std::string::npos
                || op.find("vae_encode") != std::string::npos) return 80;
            if (op.find("dit_sample")   != std::string::npos
                || op.find("denoise")   != std::string::npos) return 88;
        }
        // base-pass stages
        if (op.find("text_encode") != std::string::npos) return 8;
        if (op.find("init_latent") != std::string::npos) return 10;
        if (op.find("dit_sample")  != std::string::npos) return 20;   // Z-Image/Flux2
        if (op.find("denoise_base") != std::string::npos) return 25;
        // A decode is scored as the BASE-pass decode, because no tag in the tree
        // distinguishes the two. Anima emits `anima_vae_decode` for both, and
        // SDXL's `sdxl_vae_decode_final` is one stage class used twice — the
        // "final" in that name is a misnomer. Scoring a decode near-done pinned
        // the high-water mark at 92% from the base decode onward on every hires
        // DAG: monotonic (see the clamp below) but useless, the bar frozen for
        // the entire hires half.
        //
        // Minting a distinct `*_vae_decode_base` tag WOULD rank them, and was
        // deliberately not done: op tags are the raw key operators write in
        // `deny_stages`, so a rename silently stops an existing deny matching the
        // stage it was written for. A conservative number on a plain job (60 then
        // finalize's 98, one stage apart) is a far smaller cost than that.
        if (op.find("esrgan") != std::string::npos || op.find("hires_pre") != std::string::npos) return 70;
        if (op.find("vae_encode") != std::string::npos) return 80;
        if (op.find("image_encode") != std::string::npos) return 12;   // Wan I2V conditioning
        if (op.find("vae_decode") != std::string::npos) return 60;
        if (op.find("encode_video") != std::string::npos) return 96;  // Wan NVENC mux
        if (op.find("finalize")   != std::string::npos) return 98;
        return -1;
    };

    // Canonical job_event schema (ARCHITECTURE.md §1.9 / EXPECTATIONS §7):
    //   job_id, kind, old_state, new_state, [gpu_index], [stage],
    //   [progress_pct], [error], [error_class].
    // `new_state` (NOT `state`) is the field the bot's state machine reads.
    // `old_state` is informational. gpu_index/stage/progress_pct are present
    // on assigned/running so the bot can show "running on GPU-N · <stage>"
    // with a monotonic progress bar.
    // Resolve the OPERATOR display name (INI [GPU-<uuid>] `name`, e.g. "5080-1") per gpu_index ONCE
    // — static config. Same device_name the gpus[] status array reports (w->gpu.name, raw fallback).
    // The job_event's USER-FACING gpu_name uses THIS; Gpu::name() (raw nvidia string) stays in logs.
    std::unordered_map<int, std::string> gpu_display_names;
    for (const auto& wst : dispatcher_.worker_statuses())
        gpu_display_names[wst.index] = wst.device_name;

    // MONOTONIC PROGRESS, enforced rather than merely asserted. The op-tag table
    // cannot always order a DAG on its own: Anima emits the SAME `anima_vae_decode`
    // tag for the base-pass decode (which runs BEFORE esrgan) and the final one,
    // so no substring rule can rank them. Remembering the high-water mark per job
    // makes the "never jumps backward" contract true for every family, including
    // any future DAG that reuses a tag. Erased on terminal so the map cannot grow.
    struct ProgressFloor {
        std::mutex mu;
        std::unordered_map<std::string, int> high;
    };
    auto progress_floor = std::make_shared<ProgressFloor>();
    // Named, so no terminal path can forget it. frame_for's own terminal branch
    // covers done/failed/cancelled frames that go THROUGH frame_for — but the
    // JobFailed subscriber builds its frame by hand (it has to: frame_for
    // returns a dumped string, so appending error/error_class would mean
    // re-parsing), and therefore never reached that branch. Every failed job
    // leaked one map entry for the life of the process, which is the opposite of
    // what the commit that added this claimed.
    auto progress_forget = [progress_floor](const std::string& id) {
        std::lock_guard<std::mutex> lk(progress_floor->mu);
        progress_floor->high.erase(id);
    };

    auto frame_for = [gpu_display_names, progress_floor, progress_forget](
                        const std::string& id, const std::string& kind,
                        const std::string& new_state,
                        const std::string& old_state = "",
                        int gpu_index = -1,
                        const std::string& stage = "",
                        int progress_pct = -1,
                        double waited_ms = -1.0,
                        double served_ms = -1.0,
                        const nlohmann::json& extra = nlohmann::json()) {
        if (progress_pct >= 0) {
            std::lock_guard<std::mutex> lk(progress_floor->mu);
            auto& hi = progress_floor->high[id];
            if (progress_pct < hi) progress_pct = hi;
            else                   hi = progress_pct;
        }
        const bool terminal = (new_state == "done" || new_state == "failed"
                               || new_state == "cancelled");
        if (terminal) progress_forget(id);
        nlohmann::json f;
        f["type"]      = "job_event";
        f["job_id"]    = id;
        // Emission timestamp (UTC epoch ms): job_event frames carried no time at all, so the bot
        // could only stamp them with its own receive time — wrong by the whole WS delivery delay.
        f["ts_ms"]     = foxburrow::now_utc_ms();
        f["kind"]      = kind;
        f["new_state"] = new_state;
        if (!old_state.empty()) f["old_state"] = old_state;
        if (gpu_index >= 0) {
            f["gpu_index"] = gpu_index;
            // feature: also emit the canonical GPU UUID + human name, so the bot/web can show
            // "running on <name>" keyed on the stable UUID without re-resolving the index. frame_for
            // is called on every JobAssigned/StageStarted event, so these refresh each time the job
            // moves cards. Guarded on Gpus init + bounds (gpu_index is the Gpus subscript index, the
            // same one the dispatcher uses as Gpus::instance()[gpu_index]).
            if (foxburrow::Gpus::initialised()
                && gpu_index < static_cast<int>(foxburrow::Gpus::instance().lane_count())) {
                const foxburrow::Gpu& g = foxburrow::Gpus::instance().lane(gpu_index).card();
                f["gpu_uuid"] = g.uuid();
                // user-facing: the INI override name (matching gpus[].name), NOT the raw Gpu::name().
                auto it = gpu_display_names.find(gpu_index);
                f["gpu_name"] = (it != gpu_display_names.end() && !it->second.empty())
                                    ? it->second : g.name();
            }
        } else {
            // CPU-lane prep stages (the off-GPU bake/load prep) run with gpu_index = -1 and
            // never touch a card — surface them as "CPU" so the UI/queue_stages show CPU
            // rather than a blank or stale GPU for work that used no card.
            f["gpu_index"] = -1;
            f["gpu_uuid"]  = "CPU";
            f["gpu_name"]  = "CPU";
        }
        if (!stage.empty())     f["stage"]     = stage;
        if (progress_pct >= 0)  f["progress_pct"] = progress_pct;
        // What this attempt waited here and how long it was served (JobWaitClock; the [rtt] line's waited=
        // and served=): on every terminal frame, and so far on a sampling stage's and a training run's
        // progress frames. Absent when not measured.
        if (waited_ms >= 0.0)   f["waited_ms"] = static_cast<std::int64_t>(waited_ms);
        if (served_ms >= 0.0)   f["served_ms"] = static_cast<std::int64_t>(served_ms);
        // Kind-specific fields (a training job's step, epoch, loss, ...).
        if (extra.is_object())  f.update(extra);
        return json_dump(f);   // replace-on-bad-UTF-8: a raw dump() threw inside the bus subscriber
    };
    bus.subscribe<JobSubmitted>([frame_for](const JobSubmitted& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id
            || j->state() != JobState::Queued) return;
        // Admission already cleared the old outbox synchronously. A delayed
        // lifecycle event must never clear this attempt's terminal record.
        const std::string kind(foxburrow::to_string(j->kind()));   // (j: checked above)
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "queued"));
        StatusBroadcaster::get().notify_dirty();
    });
    bus.subscribe<JobAssigned>([frame_for](const JobAssigned& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "assigned", "queued", ev.gpu_index));
        StatusBroadcaster::get().notify_dirty();
    });
    // StageStarted → a `running` job_event carrying the active stage label
    // and a monotonic stage-ordinal progress. Composite Generate jobs fire
    // this once per stage as the DAG advances, giving the bot live
    // "Generating → Upscaling → Refining → Decoding" transitions + a moving
    // progress bar without per-denoise-step plumbing. `stage_id` is
    // "<job_id>.<op>"; we surface the op tag as the stage label.
    bus.subscribe<StageStarted>([frame_for, stage_progress_pct](const StageStarted& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job_for_stage(ev.stage_id);
        if (!j || terminal_job_state(j->state())) return;
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        // The op TYPE rides the event (ev.op_tag) so the live label is independent of the stage_id
        // FORMAT — positional ids ("<job_id>#<index>") carry no '.'-delimited op to parse.
        const std::string& op = ev.op_tag;
        // Wire the canonical StageKind (ALL_CAPS) as the live stage label; stage_progress_pct still
        // keys off the raw op tag. The bot/web format the enum for display.
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "running", "assigned", ev.gpu_index,
                      foxburrow::to_string(foxburrow::stage_kind_from_op_tag(op)),
                      stage_progress_pct(op)));
        StatusBroadcaster::get().notify_dirty();
    });
    // JobWeightsDone -> a `running` job_event carrying only weights_done: the
    // video is in its encode and holds no slot here any more (Job::weights_done),
    // so the client stops counting it against this burrow and sends the next
    // job. No GPU, stage or progress: those are the stages' own frames'. The
    // status push that follows carries the freed slot.
    bus.subscribe<JobWeightsDone>([frame_for](const JobWeightsDone& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        nlohmann::json extra;
        extra["weights_done"] = true;
        // (which attempt, as on progress frames: a client that has started the
        // job again tells this frame from the new attempt's by it)
        extra.update(attempt_epoch_field(fence_epoch(ev.job_id)));
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, std::string(foxburrow::to_string(j->kind())), "running", "",
                      -1, "", -1, -1.0, -1.0, extra));
        StatusBroadcaster::get().notify_dirty();
    });
    // StageProgress → a `running` job_event that moves the bar WITHIN a sampling
    // stage: from the stage's own number (stage_progress_pct, what StageStarted
    // sent) toward the next stage's, by the share of steps done. The base pass
    // runs to the decode's 60, a hires pass to finalize's 98. (Only sampling
    // stages publish it: op_tag_is_sampling.)
    bus.subscribe<StageProgress>([frame_for, stage_progress_pct](const StageProgress& ev) {
        if (ev.total <= 0) return;
        const int from = stage_progress_pct(ev.op_tag);
        if (from < 0 || !foxburrow::op_tag_is_sampling(ev.op_tag)) return;
        const int to = ev.op_tag.find("_hires") != std::string::npos ? 98 : 60;
        if (to <= from) return;
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job_for_stage(ev.stage_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        const int step = std::clamp(ev.step, 0, ev.total);
        const int percent = from + static_cast<int>(static_cast<std::int64_t>(to - from) * step / ev.total);
        // WHICH ATTEMPT THE NUMBER IS OF rides the frame: the claim's epoch, the name the
        // submitter knows the attempt by. It is this attempt's (checked above), so the
        // job's accepted claim is its own. A submitter that has since started the job
        // again tells this frame from the new attempt's by it.
        // With it, what the attempt has waited here so far: a submitter that loses this burrow before the
        // job's terminal still knows how much of the attempt was waiting and how much was service.
        nlohmann::json extra;
        extra.update(attempt_epoch_field(fence_epoch(ev.job_id)));
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, std::string(foxburrow::to_string(j->kind())), "running", "running", ev.gpu_index,
                      foxburrow::to_string(foxburrow::stage_kind_from_op_tag(ev.op_tag)), percent,
                      static_cast<double>(waited_here_ms(*j)), static_cast<double>(served_here_ms(*j)), extra));
    });
    // TrainProgress → a `running` job_event carrying where the training is:
    // step, total_steps, epoch, loss, loss_ema, lr, samples_per_s. The bar is
    // the share of optimizer steps taken (monotonic through frame_for).
    bus.subscribe<TrainProgress>([frame_for](const TrainProgress& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        nlohmann::json extra;
        extra["step"]          = ev.step;
        extra["total_steps"]   = ev.total_steps;
        extra["epoch"]         = ev.epoch;
        extra["loss"]          = ev.loss;
        extra["loss_ema"]      = ev.loss_ema;
        extra["lr"]            = ev.lr;
        extra["samples_per_s"] = ev.samples_per_s;
        // (the attempt and what it has waited here so far, as on a sampling stage's progress frames)
        extra.update(attempt_epoch_field(fence_epoch(ev.job_id)));
        const int percent = ev.total_steps > 0
            ? static_cast<int>(std::min<std::int64_t>(99, ev.step * 100 / ev.total_steps)) : -1;
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, std::string(foxburrow::to_string(j->kind())), "running", "running",
                      ev.gpu_index, foxburrow::to_string(StageKind::TRAIN), percent,
                      static_cast<double>(waited_here_ms(*j)), static_cast<double>(served_here_ms(*j)), extra));
    });
    // TrainPreview → a `train_preview` frame to the submitting session,
    // immediately followed by the PNG as one binary frame (the same pairing
    // as result_ready). A preview that cannot be delivered is not retried:
    // the next one supersedes it and the job does not wait for a reader.
    // TrainCheckpoint → a `train_checkpoint` frame to the submitting session:
    // which epoch, and the hash of the LoRA saved for it. No file travels:
    // the LoRA is a private LoRA of this burrow by then, usable and
    // downloadable (GET /loras/private/<sha256>/file) by that hash.
    bus.subscribe<TrainCheckpoint>([](const TrainCheckpoint& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        // (The checkpoint of a paused run is the last thing the run does
        // before it ends itself: by the time this is delivered the job is
        // over, and it is still to be told. And what a FINISHED run saved is
        // said again to a bot that claims it after its end, ahead of its
        // result: only a failed or cancelled job's are dropped.)
        if (!j || j->attempt_id() != ev.attempt_id) return;
        const auto job_state = j->state();
        if ((job_state == foxburrow::JobState::Failed || job_state == foxburrow::JobState::Cancelled)
            && ev.tag != "paused") return;
        // (A paused run's checkpoint comes after the job's end, when the job
        // has no submitter any more: it goes to the session the job last
        // reported to, and to no other.)
        auto info = WSManager::get().find_submitter(ev.job_id);
        if (!info && ev.tag == "paused") info = WSManager::get().last_submitter(ev.job_id);
        const auto session = info ? info->session.lock() : nullptr;
        nlohmann::json f;
        f["type"]      = "train_checkpoint";
        f["ts_ms"]     = foxburrow::now_utc_ms();
        f["job_id"]    = ev.job_id;
        f["tag"]       = ev.tag;
        f["epoch"]     = ev.epoch;
        f["step"]      = ev.step;
        f["sha256"]    = ev.sha256;
        f["bytes"]     = ev.bytes;
        if (!session) {
            // Its session is gone too (the bot lost its connection in those
            // seconds): the bot that is back has another session, and the
            // run's last word goes out as the job's events do, to whoever
            // listens for them, rather than being lost.
            if (ev.tag == "paused")
                WSManager::get().broadcast({"jobs", "job:" + ev.job_id}, f);
            return;
        }
        f["req_id"]    = info->req_id;
        f["epoch_gen"] = info->epoch.gen;
        f["epoch_seq"] = info->epoch.seq;
        session->push_json(f);
    });
    // TrainValidation → a `train_validation` frame to the submitting session:
    // the loss on the job's held-out images at `step`, the mean and one
    // figure per noise level.
    bus.subscribe<TrainValidation>([](const TrainValidation& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        const auto info = WSManager::get().find_submitter(ev.job_id);
        const auto session = info ? info->session.lock() : nullptr;
        if (!session) return;
        nlohmann::json f;
        f["type"]      = "train_validation";
        f["ts_ms"]     = foxburrow::now_utc_ms();
        f["job_id"]    = ev.job_id;
        f["tag"]       = ev.tag;
        f["step"]      = ev.step;
        f["images"]    = ev.images;
        f["loss"]      = ev.loss;
        f["levels"]    = ev.levels;
        f["losses"]    = ev.losses;
        f["req_id"]    = info->req_id;
        f["epoch_gen"] = info->epoch.gen;
        f["epoch_seq"] = info->epoch.seq;
        session->push_json(f);
    });
    bus.subscribe<TrainPreview>([](const TrainPreview& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        nlohmann::json f;
        f["type"]         = "train_preview";
        f["ts_ms"]        = foxburrow::now_utc_ms();
        f["job_id"]       = ev.job_id;
        f["tag"]          = ev.tag;
        f["sample"]       = ev.sample;
        f["name"]         = ev.name;
        f["step"]         = ev.step;
        f["width"]        = ev.width;
        f["height"]       = ev.height;
        f["bytes"]        = ev.bytes;
        f["content_type"] = "image/png";
        const auto info = WSManager::get().find_submitter(ev.job_id);
        const auto session = info ? info->session.lock() : nullptr;
        if (!session) return;
        std::string png;
        try {
            std::ifstream in(foxburrow::train_job_directory(ev.job_id) / "previews" / ev.name,
                             std::ios::binary);
            png.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        } catch (const std::exception&) {
            return;
        }
        if (png.size() != ev.bytes) return;
        f["req_id"]    = info->req_id;
        f["epoch_gen"] = info->epoch.gen;
        f["epoch_seq"] = info->epoch.seq;
        session->push_text_then_binary(json_dump(f), std::move(png));
    });
    // ComponentLoadStarted → a `running` job_event with a "loading <component>" stage label, so a
    // card grinding a model in (cold checkpoint disk read ~30-60s, or a component H2D ~3-5s) shows
    // WHAT it's loading instead of a frozen stage. Fired from the stage's thread-local load context
    // (gpu_runner). Progress is omitted on purpose: loads run after the first stage's StageStarted,
    // so the bar holds at the prior stage's % (never 0, never jumps backward) — a byte-progress bar
    // would be a follow-up. The bot renders this as the live stage until the next StageStarted.
    bus.subscribe<ComponentLoadStarted>([frame_for](const ComponentLoadStarted& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id || terminal_job_state(j->state())) return;
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "running", "running",
                      ev.gpu_index, foxburrow::to_string(ev.kind)));
        StatusBroadcaster::get().notify_dirty();
    });
    // StageTimingRecord → a `stage_timing` frame the bot persists to queue_stages: one row per finished
    // stage AND per component load (LOAD_* kinds), carrying the StageKind, the per-stage model, the GPU
    // identity (uuid + operator name), and UTC start/end ms. Compute stages are PURE compute (loads
    // already subtracted). Distinct `type` so it bypasses the bot's job state machine → straight insert.
    bus.subscribe<StageTimingRecord>([gpu_display_names](const StageTimingRecord& ev) {
        nlohmann::json f;
        f["type"]      = "stage_timing";
        f["job_id"]    = ev.job_id;
        // The stage's own id was in the event but dropped from the frame — without it two same-kind
        // rows of one job (base + hires denoise, parallel loads) can't be joined back to a stage.
        f["stage_id"]  = ev.stage_id;
        f["stage"]     = foxburrow::to_string(ev.kind);
        f["gpu_index"] = ev.gpu_index;
        // Overlays + provenance, previously visible only in the [gpu-N] "billed" log line.
        // Absent (never zero-filled) when not measured, so old readers see the same frame.
        if (ev.wall_started_at_ms > 0 && ev.wall_started_at_ms != ev.started_at_ms)
            f["wall_started_at_ms"] = ev.wall_started_at_ms;
        if (ev.load_ms      >= 0) f["load_ms"]      = ev.load_ms;
        if (ev.overlap_ms   >= 0) f["overlap_ms"]   = ev.overlap_ms;
        if (ev.vram_wait_ms >= 0) f["vram_wait_ms"] = ev.vram_wait_ms;
        if (ev.alloc_ms     >= 0) f["alloc_ms"]     = ev.alloc_ms;
        if (ev.h2d_bytes    >  0) f["h2d_bytes"]    = ev.h2d_bytes;
        // ENERGY, in microjoules -- the unit the hardware counts in, so
        // nothing is rounded on the way to the row (divide by 3.6e9 for Wh).
        //
        // ONE MEANING PER COLUMN, and the names say which device: the pairs
        // are gpu_energy_uj / gpu_power_limit_w and cpu_energy_uj /
        // cpu_power_limit_w. The GPU pair is absent on a CPU-lane row; the
        // CPU pair is on every row. The first cut folded a CPU-lane row's CPU energy into
        // energy_uj and left cpu_energy_uj null, which made a job's single
        // biggest CPU consumer -- a 4 s LOAD_CHECKPOINT -- read as "CPU
        // energy: unmeasured" to anyone scanning that column. Their sum is
        // still the total, with nothing counted twice.
        //
        // The CPU figure is an ESTIMATE (see cpu_meter.hpp): the stage's
        // registered thread plus the pool work it drove, split per package
        // by on-CPU time. Absent -- NULL -- when nothing was attributed.
        // One measured share over the row's real exclusive intervals. A batch
        // and interleaved LoRA work partition the same energy using cumulative
        // fractions, so rounding cannot manufacture another full-card charge.
        const auto energy_for = [&](const auto& meter) -> std::optional<std::int64_t> {
            std::uint64_t total = 0;
            if (ev.duration_ms < 0) {
                if (const auto value = meter(ev.started_at_ms, ev.ended_at_ms)) total = *value;
                else return std::nullopt;
            } else {
                if (ev.intervals.empty()) return std::nullopt;
                for (const auto& [a, b] : ev.intervals) {
                    const auto value = meter(a, b);
                    if (!value) return std::nullopt;  // incomplete coverage is not zero consumption
                    total += *value;
                }
            }
            if (ev.share_total == 0 || ev.share_end > ev.share_total || ev.share_begin > ev.share_end)
                return std::nullopt;
            return static_cast<std::int64_t>(
                static_cast<__uint128_t>(total) * ev.share_end / ev.share_total -
                static_cast<__uint128_t>(total) * ev.share_begin / ev.share_total);
        };
        const auto& cpu_key = ev.cpu_meter_key.empty() ? ev.stage_id : ev.cpu_meter_key;
        const auto& cpu = foxburrow::CpuMeter::instance();
        if (const auto cpu_uj = energy_for([&](auto a, auto b) { return cpu.energy_uj_between(cpu_key, a, b); }))
            f["cpu_energy_uj"] = *cpu_uj;
        if (const int cpu_cap = cpu.power_cap_w(cpu_key); cpu_cap > 0)
            f["cpu_power_limit_w"] = cpu_cap;
        if (ev.gpu_index < 0) {
            // CPU-lane prep stages (off-GPU bake/load) used no card — tag the row CPU so
            // queue_stages records gpu_uuid=gpu_name="CPU" instead of a blank/stale GPU.
            f["gpu_uuid"] = "CPU";
            f["gpu_name"] = "CPU";
            // No gpu_energy_uj / gpu_power_limit_w: this row touched no card,
            // and a zero there would read as "the GPU drew nothing" rather
            // than "there was no GPU".
        } else if (foxburrow::Gpus::initialised()
            && ev.gpu_index < static_cast<int>(foxburrow::Gpus::instance().lane_count())) {
            const foxburrow::Gpu& g = foxburrow::Gpus::instance().lane(ev.gpu_index).card();
            f["gpu_uuid"] = g.uuid();
            auto it = gpu_display_names.find(ev.gpu_index);
            f["gpu_name"] = (it != gpu_display_names.end() && !it->second.empty())
                                ? it->second : g.name();
            // Energy this row's window drew on the card, in integer
            // MICROJOULES (divide by 3.6e9 for Wh) -- its share of the card's draw when other
            // runs overlapped it -- and the power cap the card was
            // configured to at the time. Both absent, and so NULL in
            // queue_stages, when the card could not be metered; never
            // zero-filled, so old rows and unmetered rows read as "not
            // measured" rather than "drew nothing".
            if (const auto uj = energy_for([&](auto a, auto b) { return g.energy_uj_between(a, b); }))
                f["gpu_energy_uj"] = *uj;
            if (const int cap = g.power_limit_watts(); cap > 0)
                f["gpu_power_limit_w"] = cap;
        }
        if (!ev.model.empty()) {
            // SPLIT the "#bake=<sig>" baked-LoRA suffix, don't just erase it: model stays the plain
            // checkpoint name (LoRA/VAE rows carry no '#'), and the stack signature — which is the
            // baked variant's identity — rides along as bake_sig instead of being discarded.
            std::string model = ev.model;
            if (auto h = model.find('#'); h != std::string::npos) {
                std::string suffix = model.substr(h + 1);
                model.erase(h);
                if (suffix.rfind("bake=", 0) == 0) suffix.erase(0, 5);
                if (!suffix.empty()) f["bake_sig"] = suffix;
            }
            f["model"] = model;
        }
        f["started_at_ms"] = ev.started_at_ms;
        f["ended_at_ms"]   = ev.ended_at_ms;
        f["duration_ms"]   = ev.duration_ms >= 0 ? ev.duration_ms : ev.ended_at_ms - ev.started_at_ms;
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id}, f);
    });
    bus.subscribe<JobDone>([frame_for](const JobDone& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id) return;
        const auto term_epoch = fence_epoch(ev.job_id);   // before active -> retired
        retire_claim_fence(ev.job_id);
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "done", /*old_state=*/"", /*gpu_index=*/-1,
                      /*stage=*/"", /*progress_pct=*/-1, ev.waited_ms, ev.served_ms,
                      attempt_epoch_field(term_epoch)));
        if (auto info = WSManager::get().pop_submitter(ev.job_id)) {
            if (auto sp = info->session.lock()) {
                // The submitter is popped before this delivery attempt. Keep
                // failure visible: retained bytes remain available for a new
                // claim or exact-version REST retrieval, while this session
                // may never receive its result_ready notification.
                try {
                    ws_push_result_ready(*sp, *info, ev.job_id);
                } catch (const std::exception& e) {
                    spdlog::error("ws: FAILED to deliver the result for job {} — it "
                                  "is lost and the submitter will re-run: {}",
                                  ev.job_id, e.what());
                } catch (...) {
                    spdlog::error("ws: FAILED to deliver the result for job {} "
                                  "(non-std exception) — it is lost", ev.job_id);
                }
            }
        }
        // AFTER the delivery attempt, not before it (audit of 4a51740, HIGH):
        // noted first, the unsynchronised 5 s heartbeat could present the
        // terminal to the bot ahead of the result frame and the bot would
        // re-queue a job whose success was already on the wire. Same-session
        // WS frames are FIFO, so any status frame built from here on
        // serialises after the result push queued above.
        outbox_note_terminal(ev.job_id, "done", term_epoch, waited_here_ms(*j), served_here_ms(*j));
        StatusBroadcaster::get().notify_dirty();
    });
    bus.subscribe<JobFailed>([progress_forget](const JobFailed& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id) return;
        const auto term_epoch = fence_epoch(ev.job_id);   // before active -> retired
        retire_claim_fence(ev.job_id);
        // This frame is built by hand rather than through frame_for, so it never
        // reached frame_for's terminal branch — every failed job leaked one
        // progress-floor entry for the life of the process.
        progress_forget(ev.job_id);
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        // EXPECTATIONS.md §8 line 332: bot decides re-queue vs terminal
        // fail-fast based on `error_class`. We always send both the
        // legacy `extra` text (back-compat) and the structured
        // `error_class` string so bot dispatch can switch on it.
        nlohmann::json f;
        f["type"]        = "job_event";
        f["ts_ms"]       = foxburrow::now_utc_ms();   // hand-built frame: mirror frame_for's stamp
        f["job_id"]      = ev.job_id;
        f["kind"]        = kind;
        f["new_state"]   = "failed";
        put_failure(f, ev.failure);
        f["waited_ms"]   = waited_here_ms(*j);
        f["served_ms"]   = served_here_ms(*j);
        if (const auto named = attempt_epoch_field(term_epoch); named.is_object()) f.update(named);
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id}, f);
        if (auto info = WSManager::get().pop_submitter(ev.job_id)) {
            if (auto sp = info->session.lock()) {
                // (caught, as JobDone's is: a push that throws must not skip the outbox record below, which
                // is how a durable claimer learns of the failure after all)
                try {
                    ws_push_result_ready(*sp, *info, ev.job_id);
                } catch (const std::exception& e) {
                    spdlog::error("ws: could not push the failure of job {} live: {}", ev.job_id, e.what());
                } catch (...) {
                    spdlog::error("ws: could not push the failure of job {} live", ev.job_id);
                }
            }
        }
        // After the live delivery — see the JobDone note (audit HIGH).
        outbox_note_terminal(ev.job_id, "failed", term_epoch, waited_here_ms(*j), served_here_ms(*j), ev.failure);
        // A failure a retry could resume keeps the dataset and the committed
        // state; one that no retry can change releases them now. (A model file
        // this burrow could not READ is no such failure: it may read again, an
        // I/O error or a permission put right, and a resumed training must still
        // find its state: model_file_unreadable.hpp.)
        const auto failed_class = foxburrow::wire_class(ev.failure.reason);
        if (failed_class == foxburrow::ErrorClass::ParamInvalid ||
            (failed_class == foxburrow::ErrorClass::ModelNotFound &&
             ev.failure.reason != foxburrow::ErrorReason::ModelFileUnreadable) ||
            failed_class == foxburrow::ErrorClass::Cancelled)
            release_training_files(j);
        StatusBroadcaster::get().notify_dirty();
    });
    bus.subscribe<JobCancelled>([frame_for](const JobCancelled& ev) {
        std::lock_guard delivery_lock(job_delivery_mutex(ev.job_id));
        auto j = foxburrow::WorkQueue::instance().get_job(ev.job_id);
        if (!j || j->attempt_id() != ev.attempt_id) return;
        const auto term_epoch = fence_epoch(ev.job_id);   // before active -> retired
        retire_claim_fence(ev.job_id);
        const std::string kind =
            j ? std::string(foxburrow::to_string(j->kind())) : "?";
        WSManager::get().broadcast({"jobs", "job:" + ev.job_id},
            frame_for(ev.job_id, kind, "cancelled", /*old_state=*/"", /*gpu_index=*/-1, /*stage=*/"",
                      /*progress_pct=*/-1, static_cast<double>(waited_here_ms(*j)),
                      static_cast<double>(served_here_ms(*j)), attempt_epoch_field(term_epoch)));
        if (auto info = WSManager::get().pop_submitter(ev.job_id)) {
            if (auto sp = info->session.lock()) {
                // (caught, as JobDone's is: see JobFailed)
                try {
                    ws_push_result_ready(*sp, *info, ev.job_id);
                } catch (const std::exception& e) {
                    spdlog::error("ws: could not push the cancellation of job {} live: {}", ev.job_id, e.what());
                } catch (...) {
                    spdlog::error("ws: could not push the cancellation of job {} live", ev.job_id);
                }
            }
        }
        // After the live delivery — see the JobDone note (audit HIGH).
        outbox_note_terminal(ev.job_id, "cancelled", term_epoch, waited_here_ms(*j), served_here_ms(*j));
        StatusBroadcaster::get().notify_dirty();
    });

    // GPU lifecycle frames use the logical lane indices exposed by the API.
    // WorkQueue owns the current stage assignments and immutable job attempts.
    // Runner busy/ready transitions change max_concurrent.main_lane
    // (honest-capacity contract: only count workers IMMEDIATELY available).
    // Without this hook the bot waits up to one 1 Hz heartbeat to learn
    // that a slot freed up, leaving it under-dispatching.
    bus.subscribe<GpuReady>([](const GpuReady&) {
        StatusBroadcaster::get().notify_dirty();
    });
    bus.subscribe<GpuBusy>([](const GpuBusy&) {
        StatusBroadcaster::get().notify_dirty();
    });

    bus.subscribe<GpuOffline>([](const GpuOffline& ev) {
        auto& queue = foxburrow::WorkQueue::instance();
        // These are immutable owners captured when the card went offline.
        // Sampling the queue here would include work admitted after recovery.
        std::vector<std::shared_ptr<foxburrow::Job>> affected;
        affected.reserve(ev.affected.size());
        for (const auto& owner : ev.affected)
            if (auto job = owner.lock()) affected.push_back(std::move(job));
        nlohmann::json ids = nlohmann::json::array();
        for (const auto& job : affected) ids.push_back(job->id());
        nlohmann::json frame{
            {"type", "gpu_offline"},
            {"gpu_index", ev.index},
            {"reason", ev.reason},
            {"in_flight", std::move(ids)},
        };
        WSManager::get().broadcast({"gpus", "status"}, frame);
        // The offline frame precedes resulting terminal frames. Revalidate
        // both owner and placement atomically: completion, migration, or a new
        // attempt between the snapshot and this call must remain untouched.
        for (const auto& job : affected) queue.cancel(*job, ev.index);
    });
    bus.subscribe<GpuOnline>([](const GpuOnline& ev) {
        nlohmann::json f;
        f["type"]      = "gpu_online";
        f["gpu_index"] = ev.index;
        WSManager::get().broadcast({"gpus", "status"}, f);
    });

    // Bilateral-pinning observability — the soak harness and ops dashboards
    // subscribe to these to gate the §4 Step 1 cross-NUMA mirror
    // acceptance test. Cache controller already records state; this
    // forwarder makes the event observable on the wire.
    bus.subscribe<PinnedMirrorAdded>([](const PinnedMirrorAdded& ev) {
        nlohmann::json f;
        f["type"]        = "pinned_mirror_added";
        f["model_label"] = ev.model_label;
        f["numa_node"]   = ev.numa_node;
        f["bytes"]       = ev.bytes;
        WSManager::get().broadcast({"gpus", "status"}, f);
    });
    bus.subscribe<PinnedMirrorEvicted>([](const PinnedMirrorEvicted& ev) {
        nlohmann::json f;
        f["type"]        = "pinned_mirror_evicted";
        f["model_label"] = ev.model_label;
        f["numa_node"]   = ev.numa_node;
        f["bytes"]       = ev.bytes;
        WSManager::get().broadcast({"gpus", "status"}, f);
    });
    bus.subscribe<GpuThrottle>([](const GpuThrottle& ev) {
        nlohmann::json f;
        f["type"]          = "gpu_throttle";
        f["gpu_index"]     = ev.index;
        f["temperature_c"] = ev.temperature_c;
        f["throttling"]    = ev.throttling;
        f["reason"]        = ev.reason;   // e.g. "hw_thermal", "sw_power_cap"
        WSManager::get().broadcast({"gpus", "status"}, f);
    });
    bus.subscribe<ConfigReloaded>([](const ConfigReloaded& ev) {
        nlohmann::json f;
        f["type"] = "config_reloaded";
        f["path"] = ev.path;
        WSManager::get().broadcast({"status"}, f);
    });
    // model_discovered is NOT broadcast per model any more. The bot ignores
    // the frame (see the note on ModelReady below), and the LoRA tier landing
    // published 35,796 of them into every session's outbound queue at once --
    // which is exactly what tripped the per-session output budget on maltose
    // at 20:39:44 and closed the bot's session mid-startup. The catalogue
    // reaches the bot through the inventory snapshot (RegistryInventorySettled)
    // and per-file inventory_delta frames instead.
    bus.subscribe<ModelDiscovered>([](const ModelDiscovered&) {});
    // Hot-drop propagation: ModelReady (post-hash) → coalesced inventory_delta
    // `added`; ModelRemoved → `removed`, each to the sessions of the namespace
    // the name is in. (The informational model_removed frame went to every
    // session whatever the name's namespace, and nothing read it: removed.)
    bus.subscribe<ModelReady>([](const ModelReady& ev) {
        InventoryDeltaBroadcaster::get().on_added(ev.name, ev.ns);
    });
    bus.subscribe<ModelRemoved>([](const ModelRemoved& ev) {
        InventoryDeltaBroadcaster::get().on_removed(ev.label, ev.ns);
    });
    bus.subscribe<EmbeddingsChanged>([](const EmbeddingsChanged&) {
        InventoryDeltaBroadcaster::get().on_embeddings_changed();
    });
    bus.subscribe<ModelRenamed>([](const ModelRenamed& ev) {
        InventoryDeltaBroadcaster::get().on_renamed(ev.old_name, ev.new_name, ev.sha256, ev.is_lora, ev.ns);
    });
    // The catalogue settled (discovery walk done, or a hashing pass drained):
    // hand every connected bot the whole thing at once. This is what makes
    // "all LoRAs known at startup" true again now that the daemon listens
    // before discovery finishes.
    bus.subscribe<RegistryInventorySettled>([this](const RegistryInventorySettled& ev) {
        const auto n = WSManager::get().push_inventory_all(dispatcher_);
        spdlog::info("ws: full inventory re-pushed to {} session(s) after {}", n, ev.reason);
    });
    bus.subscribe<TransferDone>([](const TransferDone& ev) {
        nlohmann::json f;
        f["type"]            = "transfer_done";
        f["stage_id"]        = ev.stage_id;
        f["source_stage_id"] = ev.source_stage_id;
        f["source_gpu"]      = ev.source_gpu;
        f["dest_gpu"]        = ev.dest_gpu;
        f["bytes"]           = ev.bytes;
        WSManager::get().broadcast({"gpus", "status"}, f);
    });

    // 1 Hz heartbeat. The bot detects a dead daemon by missing 3
    // consecutive ticks (≥5 s) and re-queues every in-flight job
    // assigned to this burrow. The frame body is tiny — just type +
    // server-side wall-clock timestamp in ms for log correlation.
    heartbeat_thread_ = std::thread([this]{
        using namespace std::chrono;
        while (!stop_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(seconds(1));
            if (stop_.load(std::memory_order_acquire)) break;
            const auto now_ms = duration_cast<milliseconds>(
                system_clock::now().time_since_epoch()).count();
            nlohmann::json hb;
            hb["type"] = "heartbeat";
            hb["ts_ms"] = static_cast<std::int64_t>(now_ms);
            // Broadcast on a reserved topic so subscribing is opt-in.
            WSManager::get().broadcast({"heartbeat"}, hb);
        }
    });
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::request_stop() {
    {
        std::lock_guard lock(stop_mu_);
        stop_.store(true, std::memory_order_release);
    }
    stop_cv_.notify_all();
}

void HttpServer::stop() {
    std::lock_guard teardown_lock(teardown_mu_);
    if (stopped_) return;
    request_stop();
    auto& queue = WorkQueue::instance();
    queue.set_accepting(false);
    // Said before anything is stopped: this burrow is going down on purpose,
    // and every job it has is abandoned with it. A bot that hears this waits
    // for none of them (without it, a burrow that falls silent might still
    // be working, and a bot holds a video for it for minutes).
    {
        nlohmann::json leaving;
        leaving["type"] = "shutting_down";
        leaving["ts_ms"] = foxburrow::now_utc_ms();
        WSManager::get().broadcast({"status", "jobs"}, leaving);
        // The notice is only queued by that. It is given half a second to
        // leave (the io threads are still running here) before the work
        // below starts closing things; a session with a large frame ahead of
        // it does not hold the stop up for longer than that.
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        while (!WSManager::get().all_output_drained() && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    for (const auto& job : queue.list_jobs()) queue.cancel(*job);
    asio::post(impl_->ioc, [this] {
        beast::error_code ignored;
        impl_->acceptor.cancel(ignored);
        impl_->acceptor.close(ignored);
    });
    // Stop the broadcasters FIRST. Both hold a raw Dispatcher* installed by this
    // server's ctor, and StatusBroadcaster's loop additionally reaches the global
    // scheduler_driver_instance() — both of which point at locals in main whose
    // destruction order is server, then driver, then dispatcher. Left running,
    // they were joined only during static destruction, by which point they had
    // been dereferencing freed objects on their 5 s heartbeat.
    StatusBroadcaster::get().shutdown();
    InventoryDeltaBroadcaster::get().shutdown();
    // The WS handler pool and the tagger pool are function-local STATICS
    // constructed after every main local, so they are joined only at static
    // destruction — long after `dispatcher` and `bus` are gone. Their in-flight
    // tasks hold WSSessions that reference both, and a session's work_strand_ is
    // over ws_handler_pool, NOT the io_context — so joining the io threads below
    // does not drain queued frame handlers. Same hazard as the broadcasters
    // above; this function already fixes that one and simply missed these.
    ws_handler_pool().stop();
    ws_handler_pool().join();
    // Clear the global the broadcaster reads, so nothing can re-acquire a
    // pointer to a driver that is about to unwind.
    set_scheduler_driver_instance(nullptr);
    // Active HTTP operations need the I/O executor to deliver their deadlines.
    // Stop queued work and drain active handlers BEFORE stopping that executor.
    // Their keep-alive loops see stop_ and cannot start another request.
    impl_->http_pool.stop();
    impl_->http_pool.join();
    impl_->io_work.reset();
    impl_->ioc.stop();
    for (auto& t : threads_) if (t.joinable()) t.join();
    threads_.clear();
    if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
    stopped_ = true;
}

void HttpServer::run() {
    if (stop_.load(std::memory_order_acquire)) { stop(); return; }
    // The ACTUAL bound address, not a hardcoded "0.0.0.0" — that literal is what
    // made a mis-bound daemon look correctly configured in its own startup log.
    spdlog::info("http: listening on {}:{} ({} io threads)",
                 impl_->bound_address, port_, io_threads_);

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
            // BOUND THE POST QUEUE. accept() re-arms unconditionally above, so
            // without this the pool's task queue grows without limit and every
            // queued socket holds an open fd that is never even read — a read
            // timeout does not help a connection no thread has picked up yet.
            // Left unbounded, fds accumulate to EMFILE, at which point
            // SafetensorsFile::open fails and every model cold-load in the
            // process dies. Closing immediately is the honest backpressure: the
            // peer sees a refused connection rather than an fd we are hoarding.
            const int queued = ++impl_->http_queue_depth;
            if (queued > impl_->http_queue_cap) {
                --impl_->http_queue_depth;
                // Rate-limited: under a flood this would otherwise be the
                // loudest thing in the log.
                static std::atomic<std::uint64_t> shed{0};
                if ((shed++ % 256) == 0)
                    spdlog::warn("http: connection refused — {} sockets already "
                                 "queued for the handler pool (cap {}); {} shed so far",
                                 queued - 1, impl_->http_queue_cap, shed.load());
                beast::error_code ig;
                socket.close(ig);
                return;
            }
            // Hand the connection to the dedicated HTTP pool. It is serviced
            // SYNCHRONOUSLY and blocks for the lifetime of a keep-alive
            // connection, so it must not occupy an io_context thread — those
            // also carry the bot's WebSocket strand and the acceptor. The
            // catch-all stays: an escaping throw must not kill a pool thread.
            asio::post(impl_->http_pool,
                       [this, sock = std::move(socket)]() mutable {
                --impl_->http_queue_depth;   // dequeued: this one is ours now
                try {
                    handle_one_request(dispatcher_, events_, std::move(sock), api_token_, stop_);
                } catch (const std::exception& e) {
                    spdlog::error("http handler escaped: {}", e.what());
                } catch (...) {
                    spdlog::error("http handler escaped: unknown");
                }
            });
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
            request_stop();
        });
    }
    {
        std::unique_lock lock(stop_mu_);
        stop_cv_.wait(lock, [this] { return stop_.load(std::memory_order_acquire); });
    }
    stop();
}

}  // namespace foxburrow
