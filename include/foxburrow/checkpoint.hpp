#pragma once

#include <cstddef>

namespace foxburrow {

// Polymorphic base for a host-RAM MULTI-COMPONENT BAG -- a value that owns the
// materialised weights of several components at once and is charged to a
// [cache-N] pool as one unit, via SdxlCheckpointModel.
//
// SDXLCheckpoint is the only derived type. AnimaCheckpoint used to be the other,
// holding a baked Anima DiT; it was deleted once that DiT gained a real
// ComponentModel host master, because the two were the same bytes charged twice
// -- once per FILE here and once per COMPONENT there. §6 allows a master exactly
// one pool, so a per-file bag beside a per-component master is not a second cache
// tier, it is a double-charge.
//
// A bag is therefore the LEGACY shape, kept only while SDXL still loads its six
// components as one unit (plan defect D2: "SDXL map dropped as one unit"). Every
// family converted since masters per COMPONENT, which is what lets a 5 GiB UNet
// evict without dragging its 240 MiB CLIP-L with it. Do not add a family here.
//
// Callers downcast with `std::static_pointer_cast`: the ContentKey encodes the
// family, so the cast is sound rather than a dynamic guess.
struct Checkpoint {
    virtual ~Checkpoint() = default;
    // Host-RAM bytes this value holds — the cache's byte-budget accounting term.
    virtual std::size_t bytes() const noexcept = 0;
};

}  // namespace foxburrow
