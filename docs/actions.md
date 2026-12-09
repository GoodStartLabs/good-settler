# Action space (286)

One flat discrete space. `Game.legal_mask()` gives the legal actions for the seat to act (`Game.actor`); the
policy scores all 286 and the agent takes the best legal one. Resources are always ordered brick, lumber, wool,
grain, ore (0-4). Intersection, edge and hex indices are those of `goodsettler.topology`.

| ids | count | action |
|---|---|---|
| 0-53 | 54 | build a settlement on intersection `a` (also the free settlements of the placement rounds) |
| 54-107 | 54 | upgrade the settlement on intersection `a - 54` to a city |
| 108-179 | 72 | build a road on edge `a - 108` (also free roads: placement rounds and road building) |
| 180 | 1 | roll the dice |
| 181 | 1 | end the turn |
| 182-186 | 5 | discard one card of resource `a - 182` (repeated until the discard is complete) |
| 187-205 | 19 | move the robber to hex `a - 187` |
| 206-208 | 3 | steal from the player at relative seat `a - 205` (1 = next clockwise); 209 is never legal |
| 210-234 | 25 | bank or port trade: give `(a - 210) // 5`, receive `(a - 210) % 5` at the best rate available (4:1, 3:1 or 2:1); give == receive is never legal |
| 235 | 1 | buy a development card |
| 236 | 1 | play a knight |
| 237 | 1 | play road building |
| 238-262 | 25 | play year of plenty: take `(a - 238) // 5` and `(a - 238) % 5` |
| 263-267 | 5 | play monopoly on resource `a - 263` |
| 268-272 | 5 | add one card of resource `a - 268` to the offer's give side |
| 273-277 | 5 | add one card of resource `a - 273` to the offer's want side |
| 278 | 1 | open the offer to all opponents |
| 279 | 1 | accept the open offer (responder) |
| 280 | 1 | decline the open offer (responder) |
| 281-284 | 4 | trade with player `a - 281` (absolute seat), who accepted (proposer) |
| 285 | 1 | cancel: clear the offer being composed, or withdraw an open offer after the responses |

## Player-to-player trading

Trading is a short protocol inside the current player's turn, after the roll:

1. The current player composes an offer one card at a time (268-277). The give side must be held; give and want
   must differ; some opponent must hold at least as many cards as the want side asks for.
2. 278 opens it. Each opponent, clockwise from the proposer, answers 279 or 280 (279 is legal only when that
   player holds the wanted cards).
3. If nobody accepts, the offer is withdrawn automatically. Otherwise the proposer picks one accepting player
   (281-284) or cancels (285).

At most 50 compose/open actions (268-278) per turn; after that only the rest of the turn's actions remain. There
are no counter-offers.

## Who acts

`Game.actor` is the seat that must act: the current player, except during a discard (the player discarding)
and while an offer is open (each responder in turn, then the proposer). Seats in the observation are relative to
the observer; seats in actions 281-284 are absolute; steals (206-208) are relative to the actor.
