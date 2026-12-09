// C ABI over the header-only Catan engine in csrc/core (a port of fastCatan, MIT; see csrc/core/LICENSE).
//
// The library is built as a Python extension module (so pip can compile it on any platform) but it is
// driven through ctypes: the PyInit stub below only exists so the import machinery accepts the file.
#include <Python.h>

#include <cstddef>
#include <cstdint>

#include "core/catan_core.hpp"

using namespace catan;

extern "C" {

int gs_sizes(int* state_bytes, int* board_bytes, int* obs_size, int* num_actions) {
    *state_bytes = (int)sizeof(GameState);
    *board_bytes = (int)sizeof(BoardLayout);
    *obs_size = (int)OBS_SIZE;
    *num_actions = (int)NUM_ACTIONS;
    return 0;
}

void gs_reset(void* s, void* b, uint64_t seed) { reset_one(*(GameState*)s, *(BoardLayout*)b, seed); }

void gs_step(void* s, const void* b, uint32_t a, float* reward, uint8_t* done) {
    step_one(*(GameState*)s, *(const BoardLayout*)b, a, *reward, *done);
}

void gs_mask(const void* s, const void* b, uint64_t* words) {
    compute_mask(*(const GameState*)s, *(const BoardLayout*)b, words);
}

void gs_obs(const void* s, const void* b, uint8_t pov, float* out) {
    write_obs(*(const GameState*)s, *(const BoardLayout*)b, pov, out);
}

// Byte offsets of GameState fields, in the order of goodsettler.engine.STATE_FIELDS.
int gs_offsets(int* out, int n) {
    const int offs[] = {
        (int)offsetof(GameState, node),
        (int)offsetof(GameState, edge),
        (int)offsetof(GameState, robber_hex),
        (int)offsetof(GameState, dice_roll),
        (int)offsetof(GameState, turn_count),
        (int)offsetof(GameState, trade_compose_count),
        (int)offsetof(GameState, phase),
        (int)offsetof(GameState, flag),
        (int)offsetof(GameState, start_player),
        (int)offsetof(GameState, player_resources),
        (int)offsetof(GameState, player_dev),
        (int)offsetof(GameState, player_dev_bought_this_turn),
        (int)offsetof(GameState, player_vp),
        (int)offsetof(GameState, player_ports),
        (int)offsetof(GameState, player_knights_played),
        (int)offsetof(GameState, player_road_length),
        (int)offsetof(GameState, player_settlement_count),
        (int)offsetof(GameState, player_city_count),
        (int)offsetof(GameState, player_road_count),
        (int)offsetof(GameState, longest_road_owner),
        (int)offsetof(GameState, largest_army_owner),
        (int)offsetof(GameState, dev_card_played),
        (int)offsetof(GameState, current_player),
        (int)offsetof(GameState, discarding_player),
        (int)offsetof(GameState, free_roads_remaining),
        (int)offsetof(GameState, player_handsize),
        (int)offsetof(GameState, player_total_dev),
        (int)offsetof(GameState, player_vp_without_dev),
        (int)offsetof(GameState, player_discard_remaining),
        (int)offsetof(GameState, bank),
        (int)offsetof(GameState, dev_deck),
        (int)offsetof(GameState, trade_give),
        (int)offsetof(GameState, trade_want),
        (int)offsetof(GameState, trade_response),
        (int)offsetof(GameState, trade_proposer),
        (int)offsetof(GameState, trade_turn_owner),
        (int)offsetof(GameState, rng),
        (int)offsetof(GameState, action_mask),
        (int)offsetof(GameState, road_node_member),
    };
    const int count = (int)(sizeof(offs) / sizeof(offs[0]));
    for (int i = 0; i < n && i < count; ++i) out[i] = offs[i];
    return count;
}

}  // extern "C"

static struct PyModuleDef gs_engine_module = {PyModuleDef_HEAD_INIT, "_engine", "Catan engine (ctypes ABI).", -1,
                                              nullptr, nullptr, nullptr, nullptr, nullptr};

PyMODINIT_FUNC PyInit__engine(void) { return PyModule_Create(&gs_engine_module); }
