# Observation (1147 floats)

The network reads 1147 floats per decision:

| range | size | what |
|---|---|---|
| 0-1083 | 1084 | engine observation, `Game.observation(seat)` (C++ `write_obs`, `csrc/core/obs.inl`) |
| 1084-1146 | 63 | structural features computed from those 1084 floats (`goodsettler.features`) |

Callers pass only the 1084-float observation; `GoodSettlerNet.forward` appends the 63 features itself. Both parts
are a pure function of what the acting seat may know: opponents' hands and unplayed development cards are hidden
(only counts are visible).

Every observation is written from one seat's point of view. "Relative seat" means `(seat - pov) mod 4`: 0 is the
observer, 1 the next player clockwise, and so on. Counts are divided by the fixed scale in brackets.

## Engine observation (1084)

### Players, 0-79

Four blocks of 16 floats, one per relative seat (0, 1, 2, 3), at offsets 0, 16, 32, 48:

| slot | field |
|---|---|
| 0 | victory points [10]: the observer's total (with hidden VP cards); opponents' public points |
| 1 | cards in hand [25] |
| 2 | development cards held, all types [10] |
| 3 | knights played [10] |
| 4 | longest road length [15] |
| 5-7 | settlements left [5], cities left [4], roads left [15] |
| 8-13 | port access: 2:1 brick, lumber, wool, grain, ore; 3:1 generic (0/1) |
| 14 | cards still to discard after a 7 [10] |
| 15 | 1 if this player is the current player |

Then the observer's private block, 64-79:

| range | field |
|---|---|
| 64-68 | resources held: brick, lumber, wool, grain, ore [19] |
| 69-73 | playable development cards: knight, victory point, road building, year of plenty, monopoly [10] |
| 74-78 | development cards bought this turn (not yet playable), same order [10] |
| 79 | 1 if a development card has been played this turn |

### Intersections, 80-511

54 intersections x 8 channels: `[settlement, city]` for relative seats 0, 1, 2, 3 (one-hot, all zero when empty).
Intersection `n` starts at `80 + 8n`.

### Roads, 512-799

72 edges x 4 channels: road owner by relative seat (one-hot, all zero when empty). Edge `e` starts at `512 + 4e`.

### Board, 800-986

| range | field |
|---|---|
| 800-913 | 19 hexes x 6: resource one-hot (brick, lumber, wool, grain, ore, desert) |
| 914-932 | 19 hexes: number token / 12 (0 for the desert) |
| 933-986 | 9 ports x 6: type one-hot (2:1 brick, lumber, wool, grain, ore; 3:1 generic) |

### Game state and trade, 987-1083

| range | size | field |
|---|---|---|
| 987-1005 | 19 | robber hex, one-hot |
| 1006-1009 | 4 | phase: first placement, second placement, main, ended |
| 1010-1017 | 8 | pending decision: none, discard, move robber, steal, year of plenty, monopoly, place free road, trade offer open (this engine resolves year of plenty and monopoly in one action, so those two are always 0) |
| 1018-1030 | 13 | dice total this turn, one-hot (index 0 = not rolled yet) |
| 1031 | 1 | turn counter / 400 |
| 1032-1036 | 5 | bank resources [19] |
| 1037-1041 | 5 | development deck by type [25] |
| 1042-1046 | 5 | longest road holder, relative seat one-hot (index 4 = nobody) |
| 1047-1051 | 5 | largest army holder, same encoding |
| 1052-1055 | 4 | start player, relative seat one-hot |
| 1056 | 1 | free roads left from road building [2] |
| 1057-1061 | 5 | player who opened the current offer, relative seat (index 4 = none) |
| 1062-1066 | 5 | offer: cards given by the proposer, per resource [19] |
| 1067-1071 | 5 | offer: cards wanted by the proposer, per resource [19] |
| 1072-1083 | 12 | response of relative seats 1, 2, 3 to the offer, one-hot each: pending, accept, decline, proposer |

The give/want slots also show the offer while the current player is still composing it.

## Structural features (63)

Defined in `goodsettler/features.py` (one implementation shared by numpy and torch). The schema is frozen: its
sha256, `86f949f482b20828a65953aa25d26efdc372a06da63410661dffdb36239893e5`, is stored in `config.json` and checked
by the tests.

| index | name | meaning |
|---|---|---|
| 0 | hand_synergy | (2 - dist_to_city - dist_to_settlement) / 2 |
| 1 | dist_to_city | cards missing for a city (2 grain, 3 ore) / 5 |
| 2 | dist_to_settlement | cards missing for a settlement / 4 |
| 3 | trade_pending | 1 when an offer is visible |
| 4-7 | post_* , delta_hand_synergy | the same quantities for the hand after the visible offer, and the change |
| 8 | offer_payable | 1 when the observer holds what the offer asks of it |
| 9 | phi_dev | development-card potential / 3 |
| 10 | discard_risk | max(0, hand - 7) / 10 |
| 11-15 | give_* | offer give bundle / 3, proposer frame |
| 16-20 | want_* | offer want bundle / 3, proposer frame |
| 21-25 | board_total_pips_* | dice pips (6 - abs(7 - number)) on the board per resource |
| 26-30 | remaining_claimable_pips_* | best pips per resource at any intersection still open under the distance rule |
| 31-35 | my_current_pips_* | the observer's production in pips per resource (cities count twice) |
| 36-40 | my_reachable_ceiling_* | best pips per resource at an open intersection on the observer's road network (any open one during setup) |
| 41-45 | port_leverage_* | my_reachable_ceiling for resources where the observer has the matching 2:1 port, else 0 |
| 46-50 | hand_exposure, exposure_before_my_turn, discard_loss_size, my_robber_attractiveness, opponents_over_seven | seven and robber exposure |
| 51 | own_3to1 | observer has a 3:1 port |
| 52-56 | own_2to1_* | observer has the 2:1 port per resource |
| 57-61 | best_bank_rate_* | best bank rate per resource |
| 62 | marginal_port_redundancy | overlap between the observer's ports |

Normalisations and the remaining formulas are in `FEATURE_SCHEMA` and `_features` in the source; the tests
check that the numpy and torch paths agree.
