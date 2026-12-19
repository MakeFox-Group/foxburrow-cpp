// Design 1.2 tests T1 and T2 (docs/plans/plan-missed-items-2026-12-18.md): the job's wait clock on a fake
// `now`, to the millisecond, and the withdrawn-failure classifier on the failure reasons (DESIGN 9.2 E4).
// No card, no daemon; under a second.
#include "foxburrow/events.hpp"
#include "foxburrow/job_wait_clock.hpp"
#include "foxburrow/stage.hpp"
#include "foxburrow/stage_failure.hpp"

#include <limits>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using foxburrow::JobWaitClock;
using foxburrow::StageState;
using foxburrow::WithdrawnFailure;
using ms = std::chrono::milliseconds;

void require(bool condition, const std::string& reason) {
    if (!condition) throw std::runtime_error(reason);
}

// A clock on a fake time line: at(ms) is that many ms after the job's submit.
struct Line {
    JobWaitClock::clock::time_point zero{std::chrono::hours(1)};
    JobWaitClock clock{zero};
    JobWaitClock::clock::time_point at(int t) const { return zero + ms(t); }
    void move(int t, StageState from, StageState to) { clock.on_transition(from, to, at(t)); }
    void expect(const std::string& name, int t, int waited_here, int served) const {
        const auto w = clock.waited_here(at(t)).count();
        const auto s = clock.served(at(t)).count();
        require(w == waited_here && s == served,
                name + ": waited " + std::to_string(w) + " served " + std::to_string(s) + ", expected "
                    + std::to_string(waited_here) + " and " + std::to_string(served));
    }
};
constexpr auto P = StageState::Pending, R = StageState::Ready, A = StageState::Assigned,
               X = StageState::Running, D = StageState::Done;

void clock_checks() {
    {   // (a) a sequential 3-stage job: Ready 2 s, Running 5 s, Ready 3 s, Running 4 s, Ready 1 s, Running 1 s
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(2000, R, A); l.move(2000, A, X); l.move(7000, X, D);
        l.move(7000, P, R); l.move(10000, R, A); l.move(10000, A, X); l.move(14000, X, D);
        l.move(14000, P, R); l.move(15000, R, A); l.move(15000, A, X); l.move(16000, X, D);
        l.clock.freeze(l.at(16000));
        l.expect("a sequential job", 16000, 6000, 10000);
    }
    {   // (b) two stages Ready together for 4 s: 4 s, not 8 s
        Line l;
        l.move(0, P, R); l.move(0, P, R); l.clock.admitted(l.at(0));
        l.expect("two ready together", 4000, 4000, 0);
    }
    {   // (c) a stage Ready while its sibling runs for 5 s, then Ready alone for 2 s
        Line l;
        l.move(0, P, R); l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(0, R, A); l.move(0, A, X);
        l.move(5000, X, D);
        l.expect("ready beside a running sibling", 7000, 2000, 5000);
    }
    {   // (d) an OOM requeue: Running -> Ready -> Assigned -> Running; the second Ready counts, the run does not
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(1000, R, A); l.move(1000, A, X);
        l.move(4000, X, R);
        l.move(6000, R, A); l.move(6000, A, X);
        l.expect("an OOM requeue", 9000, 3000, 6000);
    }
    {   // (e) a claim rolled back: Ready -> Assigned -> Ready, continuous waiting less the Assigned span
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(3000, R, A); l.move(3010, A, R);
        l.expect("a claim rolled back", 5000, 4990, 10);
    }
    {   // (f) frozen: later transitions and later readings change nothing
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(1000, R, A); l.move(1000, A, X);
        l.clock.freeze(l.at(2000));
        l.move(2500, X, R);
        l.expect("frozen", 9000, 1000, 1000);
    }
    {   // (g) the admission token: submit at 0, the root Ready and admitted() at 0.3 s; waiting counts from 0
        Line l;
        l.expect("before admission", 200, 200, 0);
        l.move(300, P, R); l.clock.admitted(l.at(300));
        l.expect("the admission token", 1000, 1000, 0);
        l.clock.admitted(l.at(1200));   // (a second call changes nothing)
        l.expect("admitted twice", 1500, 1500, 0);
    }
    {   // (h) the bot's earlier wait: in waited(), not in waited_here()
        Line l;
        l.clock.set_waited_before(ms(7000));
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.expect("already waited", 2000, 2000, 0);
        require(l.clock.waited(l.at(2000)).count() == 9000, "already waited: the total is not 7 s + 2 s");
        l.clock.set_waited_before(ms(-5));
        require(l.clock.waited(l.at(2000)).count() == 2000, "a negative earlier wait is not taken as none");
    }
    {   // (i) two threads' transitions told in the other order than they were made: a claim (Ready ->
        // Assigned) and its rollback (Assigned -> Ready), the rollback's call arriving first. Nothing is
        // refused, and the job is waiting again once both have arrived.
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(1000, A, R);
        l.move(1000, R, A);
        l.expect("a rollback told before its claim", 3000, 3000, 0);
        // a start (Assigned -> Running) and a cancel (Running -> Cancelled), the cancel's call first
        Line m;
        m.move(0, P, R); m.clock.admitted(m.at(0));
        m.move(500, R, A);
        m.move(600, X, StageState::Cancelled);
        m.move(600, A, X);
        m.expect("a cancel told before its start", 2000, 500, 100);
    }
    {   // (k) a rollback told before its claim while another stage of the job runs: the job is served
        // again once both have arrived (no time passes between the two calls)
        Line l;
        l.move(0, P, R); l.clock.admitted(l.at(0));
        l.move(100, R, A); l.move(100, A, X);
        l.move(200, P, R);
        l.move(300, A, R);
        l.move(300, R, A);
        l.expect("a rollback told before its claim beside a running stage", 1000, 100, 900);
        // (l) an earlier wait from the wire is held to a year
        Line w;
        w.clock.set_waited_before(ms(std::numeric_limits<std::int64_t>::max()));
        w.move(0, P, R); w.clock.admitted(w.at(0));
        require(w.clock.waited(w.at(0)) == std::chrono::hours(24 * 365), "an earlier wait is not held to a year");
        // (m) nothing is counted after the freeze
        Line f;
        f.move(0, P, R); f.clock.admitted(f.at(0));
        f.move(1000, R, A); f.move(1000, A, X);
        f.clock.freeze(f.at(3000));
        f.move(4000, X, D);
        f.expect("after the freeze", 9000, 1000, 2000);
    }
    {   // (j) the budget is said spent once
        Line l;
        require(l.clock.note_budget_spent() && !l.clock.note_budget_spent(), "the budget-spent note is not once");
    }
}

class TestStage final : public foxburrow::Stage {
public:
    TestStage()
        : Stage("job-under-test", foxburrow::StageOp{foxburrow::ModelFamily::SDXL, foxburrow::StageStep::Finalize},
                foxburrow::SchedulingClass::Generate, foxburrow::ModelRef{}) {}
    std::vector<foxburrow::ContentKey> keep_set(const foxburrow::Gpu&) const override { return {}; }
    void run(foxburrow::Lane&, foxburrow::StageBus&) override {}
};

void classifier_checks() {
    using foxburrow::ErrorReason;
    // A withdrawn job's failure is its cancel unless the card or a library on it reported it (device_failure).
    struct Case { ErrorReason reason; WithdrawnFailure withdrawn; };
    const Case cases[] = {
        {ErrorReason::ArenaRefusalCapacity, WithdrawnFailure::Cancel},
        {ErrorReason::ArenaRefusalByteGate, WithdrawnFailure::Cancel},
        {ErrorReason::DeviceOom, WithdrawnFailure::Cancel},   // (a cuBLAS handle's allocation too)
        {ErrorReason::CudaStickyFault, WithdrawnFailure::CardFault},
        {ErrorReason::CardContextDead, WithdrawnFailure::CardFault},
        {ErrorReason::HardwareFault, WithdrawnFailure::CardFault},
        {ErrorReason::CudaTransient, WithdrawnFailure::CardFault},
        {ErrorReason::LibraryInternal, WithdrawnFailure::CardFault},
        {ErrorReason::Invariant, WithdrawnFailure::Cancel},   // ("SDXL GPU execution preceded CPU preparation")
        {ErrorReason::RequestInvalid, WithdrawnFailure::Cancel},
        {ErrorReason::Displaced, WithdrawnFailure::Cancel},
        {ErrorReason::LibraryRefused, WithdrawnFailure::Cancel},   // (a library declining says nothing of the card)
    };
    for (const auto state : {StageState::Cancelled, StageState::Failed}) {
        for (const auto& c : cases) {
            const std::string word(foxburrow::to_wire(c.reason));
            const auto live = std::make_shared<TestStage>();
            require(foxburrow::withdrawn_failure(live.get(), c.reason) == WithdrawnFailure::NotWithdrawn,
                    "live work classed as withdrawn: " + word);
            const auto gone = std::make_shared<TestStage>();
            require(gone->set_state(state), "the test stage refused its terminal state");
            require(foxburrow::withdrawn_failure(gone.get(), c.reason) == c.withdrawn,
                    std::string("withdrawn (") + foxburrow::withdrawn_state(*gone) + ") work misclassed: " + word);
        }
    }
    require(foxburrow::withdrawn_failure(nullptr, ErrorReason::DeviceOom) == WithdrawnFailure::NotWithdrawn,
            "no work is not withdrawn");
    const std::string backtraced = "CUDA out of memory. Tried to allocate 512 MiB (reason budget)\n#0 frame";
    require(foxburrow::failure_head(backtraced) == "CUDA out of memory. Tried to allocate 512 MiB (reason budget)",
            "the failure head is not the first line");
    // The runner's offline gate and the module guard's poison ask one question.
    require(foxburrow::takes_card_offline(ErrorReason::CudaStickyFault) &&
                foxburrow::takes_card_offline(ErrorReason::HardwareFault) &&
                foxburrow::takes_card_offline(ErrorReason::LibraryDriverExec) &&
                !foxburrow::takes_card_offline(ErrorReason::CudaTransient) &&
                !foxburrow::takes_card_offline(ErrorReason::DeviceOom),
            "the offline question");
}
}  // namespace

int main() {
    try {
        clock_checks();
        classifier_checks();
        std::cout << "wait clock and withdrawn-failure checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
