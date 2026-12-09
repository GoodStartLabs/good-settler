# Rules

## The engine

Base game, 4 players, first to 10 victory points. The C++ engine in `csrc/core` follows the standard rules with
these specifics:

- **Board.** 19 hexes (3 brick, 4 lumber, 4 wool, 4 grain, 3 ore, 1 desert) and the 18 number tokens are shuffled
  for every game, re-drawn until no 6 or 8 touch. The 9 harbours sit at fixed positions with shuffled types
  (one 2:1 per resource, four 3:1). The robber starts on the desert. The start player is random.
- **Placement.** Two rounds, snake order; the second settlement pays its adjacent resources.
- **Turn.** Before the roll a player may roll or play a development card. After the roll: build, buy, play a
  development card, trade with the bank/harbours, trade with players, end the turn.
- **Sevens.** Every player with more than 7 cards discards half (rounded down), one card per action. The current
  player then moves the robber to a different hex and steals one random card from an adjacent opponent who has
  cards.
- **Development cards.** 14 knights, 5 victory points, 2 road building, 2 year of plenty, 2 monopoly. One card
  played per turn; a card cannot be played the turn it was bought (victory points count at once). Largest army
  from 3 knights, longest road from 5 roads, 2 points each.
- **Bank.** 19 of each resource. If the bank cannot pay every player owed a resource on a roll, nobody receives
  that resource (even when only one player is owed it).
- **Player trades** follow the protocol in [actions.md](actions.md): one offer at a time, open to all opponents,
  answered in seat order; no counter-offers; at most 50 compose/open actions per turn.
- **End.** The game ends as soon as a player has 10 points. A game still running after 2000 turns ends with no
  winner (this does not happen in normal play).

Differences from the printed rules, in short: the bank-shortage rule above; trades are the structured protocol
rather than free negotiation; a win is detected immediately rather than only on the winner's turn.

## The online rules layer (`rules="online"`)

```python
agent = Agent.create(rules="online")
```

Good Settler's rated online games were played as the raw policy with trade limits that this layer reproduces in
part; the rules that depend on the online client are not included. The layer removes legal actions;
it never adds one. Without it (`rules=None`, the default) the agent plays the raw policy over all legal actions.

| rule | effect on the engine's actions |
|---|---|
| Offer limit | at most 2 offers (278) per own turn |
| No repeats | an offer whose give and want match one the same player made this turn or on its previous turn is refused |
| Leader guard | no offer while any opponent shows 8 or more public victory points |
| Closed after refusal | once an offer is refused, 268-278 and 285 (while composing) are removed for the rest of the turn |
| Knight only before the roll | before the roll, 237-267 (road building, year of plenty, monopoly) are removed; 236 (knight) stays |
| Trade partner | when opponents accept the agent's offer, the trade is made (285 removed) with an accepting player below 7 public points if there is one, otherwise any; ties go by table order from the start player |

A refused offer works like this: the agent picks its best action; if that is 278 and a rule refuses it, 278 is
removed and the agent picks again; from the next decision on, composing is closed until the turn ends.

Not in this layer, because they belong to the online client rather than to the game: counter-offers (the online
game has them, this engine does not), turn clocks and response timing, and message handling.

The layer is `goodsettler.rules.OnlineRules`; subclass `goodsettler.rules.RuleSet` to write your own (`filter`
narrows the legal mask before the choice, `admit` can refuse the chosen action, `observe` sees the final action).
