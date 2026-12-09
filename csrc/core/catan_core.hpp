// Derived from fastCatan, Copyright (c) 2026 s1nbo, MIT License (see LICENSE in this directory).
#pragma once
// Header-only Catan engine (rules + legal-action mask + observation).
// GameState is 384 bytes, BoardLayout 47 bytes; 286 actions, 1084-float observation.
#include <cstdint>
#include "rng.hpp"
#include "state.hpp"
#include "topology.hpp"
#include "rules.hpp"
#include "mask.hpp"
#include "obs.hpp"
#include "rules.inl"
#include "obs.inl"
