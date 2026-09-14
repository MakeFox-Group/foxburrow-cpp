#pragma once

#include <cstddef>

namespace foxburrow {
struct VAETileChoice {
    // VAE tilers use the latent spatial grid for both encode and decode.
    int tile_size = 0;
    int tile_batch = 1;
};

// Placement compares all geometry alternatives and atomically commits one.
// Execution consumes that decision and never grows, shrinks or relocates it.
VAETileChoice selected_vae_tiles();
}
