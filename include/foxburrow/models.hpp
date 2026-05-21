// Models — process-wide catalog of every Model the daemon can resolve.
//
// Per ARCHITECTURE.md §1.4 / COMPONENTS.md §B. Singleton; init at startup
// with directory roots, queries on demand. Replaces the per-cache
// singletons (VAECache, UpscalerCache, TaggerCache, BgremoverCache,
// VlmCache, ComponentManager) with one resolution surface.
//
// Step 1.B status: scaffold. resolve() dispatches to a per-subkind
// factory table that returns adapter Model subclasses wrapping the
// existing caches. Future steps replace each adapter with a native
// implementation owned by Models, then delete the wrapped cache.

#pragma once

#include "foxburrow/model.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace foxburrow {

class Models {
public:
    // Initialise the catalog. Idempotent; second init is a no-op.
    static void     init();

    // Singleton accessor. Lazy-init if needed (allows tests to skip
    // explicit init).
    static Models&  instance();

    // Test-only reset.
    static void     reset_for_tests();

    // Resolve a model by ref. Returns nullptr if no factory is
    // registered for this (family, subkind) OR the file backing it
    // isn't visible to the configured dir scan. Caches per-ref
    // shared_ptrs so repeated resolves return the same instance.
    std::shared_ptr<Model> resolve(const ModelRef& ref);

    // Registry surface: a factory builds a Model for a given ref. Each
    // concrete subclass registers its factory at startup (via static
    // initialisers in its translation unit, or explicitly from main).
    using Factory = std::function<std::shared_ptr<Model>(const ModelRef&)>;
    void register_factory(ModelSubkind subkind, Factory f);

    // For tests / status surfaces: list resident refs currently cached.
    std::vector<ModelRef> resident_refs() const;

private:
    Models() = default;

    mutable std::mutex                                    mu_;
    std::unordered_map<ModelSubkind, Factory>             factories_;
    std::unordered_map<ModelRef, std::shared_ptr<Model>,
                       ModelRefHash>                      cache_;
};

}  // namespace foxburrow
