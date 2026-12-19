# Phy-Q scenarios → PDDL+ events and processes

What `agents/pddl/pddl_files/base_domain.pddl` needs, scenario by scenario, to plan every Phy-Q template.
Companion to `PHYQ_SCENARIO_CAPABILITIES.md` (that file lists abilities; this one lists domain mechanics).
Written 2026-12-13 from the domain and the imported level XMLs (`ScienceBirds/win6.6/win/Levels/phy_q/`).

**Status:** ✓ in the domain · ⚠ written but not in effect (outside `define`, or not wired up) · ✗ missing, has to be written.

> **Paren trap (verified 2026-12-13):** `explode_block_from_bird` has one `)` too many, so `(define …` now closes at
> line ~1337. Everything after it is **outside the domain**: `explode_pig_from_bird`, `explode_pig_from_egg`, the
> external-agent block and **`switch_bird`**. (CLAUDE.md bug 2 still says line 679; the line has moved.)

---

## 1. Mechanic groups (what the domain has)

| Group | Members | Status |
|---|---|---|
| **CORE** aim + flight | processes `increasing_angle`, `decreasing_force`, `flying`; actions `set_force`, `pa-twang`, `pa-twang-partial`; events `collision_ground` (learned `{SE-collision-ground-effect}`), `explode_bird`, `collision_pig_kill` | ✓ |
| **PLAT** bird on platforms | events `collision_platform`, `collision_platform_face`, `platform_slide_handoff`, `platform_slide_wall_stop`, `platform_slide_stop`, `platform_slide_end`; process `platform_sliding` (slope accel) | ✓ |
| **BHIT** bird hits box block | events `collision_block`, `collision_block_bounce_off`, `collision_block_graze`, `block_shatter_slide_hit`, `block_shatter_wedged` | ✓ |
| **BALL** bird hits ball | events `collision_round_block`, `bird_stop_after_contact`, `round_block_start_roll`, `block_block_transfer` (ball→ball only); process `contact_wait_tick` | ✓ |
| **BMOVE** block moves on a platform | event `collision_block_platform`; processes `block_platform_rolling`, `_right`, `_left`; events `block_platform_roll_handoff`, `block_platform_roll_end` | ✓ |
| **BFALL** block falls off an edge | events `block_fall_start`, `block_fall_start_left`; processes `block_falling`, `block_falling_left`; events `block_fall_land_platform`, `block_fall_hit_platform_face`, `_right`, `block_fall_land_ground` | ✓ |
| **IKILL** block kills pig | event `collision_block_pig_kill` (v_block > 10, box overlap) | ✓ |
| **SUPP** support removed | events `remove_unsupported_block`, `remove_unsupported_pig` (teleport/kill, no motion) | ✓ crude |
| **TNT** | events `explode_block`, `explode_pig` | ✓ unused (no TNT in any Phy-Q level; `block_explosive` is never set) |
| **POWER** bird abilities | actions `yellow_bird_action`, `white_bird_action`, `black_bird_action`; event `explode_block_from_bird` | ✓ partial |
| | events `explode_pig_from_bird`, `explode_pig_from_egg` | ⚠ outside domain |
| **MULTI** several birds in one plan | action `switch_bird` | ⚠ outside domain; agent plans one shot at a time anyway |
| **EXT** moving agents | `agent_movement`, `agent_*_change_direction`, `collision_agent` | ⚠ outside domain; not needed for Phy-Q |

### Missing mechanics (✗)

| ID | Mechanic | What to add | Needed by |
|---|---|---|---|
| **M1** | Bird bounces off a platform (ceiling, deflector, ramp) | event `collision_platform_bounce`: reflect v about the surface normal (`platform_slope`), learned restitution, `bounce_count`+1. Today a face/underside hit ends the shot and a landing always slides or stops. | 6 (all), 9, 1 t06 / 2 t06 (cup walls), 15 |
| **M2** | Bird bounces off a block | the bird keeps flying after `collision_block_bounce_off` (today `v_bird := 0`) | 6, 9, 11, 13 |
| **M3** | Box pushes box | box version of `block_block_transfer` (momentum share by mass); today box→box contact does nothing | 5 t02/t04, 7, 10, 12, 13 |
| **M4** | Push depends on mass | `{SE-block-push-ratio}` scaled by `m_bird / (m_bird + block_mass)` (or learned per material) so heavy and light blocks move differently | 7 (core), 5, 10 |
| **M5** | Block tips over (rotation about the bottom edge) | process `block_toppling` (angle grows under gravity torque once the push moves the centre of mass past the pivot) + event `block_topple_land` that puts the block's top end at `x_pivot ± height`; plus an `IKILL` check along the swept path | 4 t02, 8 (core), 10, 12 |
| **M6** | Pig moves/falls | process `pig_falling` + event `pig_fall_land` (fall damage > `pig_life` → dead); `remove_unsupported_pig` only handles a block directly below | 4 t08, 8 t04, 11, 12 |
| **M7** | Structural collapse | a broken/moved support starts `block_falling` on the blocks it held (not the current teleport in `remove_unsupported_block`); chain via `IKILL` | 12 (core), 11, 13 |
| **M8** | All pigs in the goal | `goal_scope != "first"` path exists in `pddl_parser.generate_pddl`; must be the default when the level has > 1 pig and one shot can kill them all | 4 t08, 8 t04, 11, 12, 15 t03/t04/t06/t08 |
| **M9** | Ice blocks | `IGNORED_BLOCK_TYPES = {'ice'}` in `pddl_objects.py`: ice is invisible to ENHSP and the sim. Needs a low-life material instead (`base_life_ice_multiplier` already declared) | every template with ice (check per level) |
| **M10** | Blue bird split | action `blue_bird_action`: 3 birds from the current state with ±angle spread; needs 2 spare bird objects in the problem | 15 t03, t04 |
| **M11** | White bird egg | fluents `x_egg/y_egg/vy_egg`, process `egg_falling`, events `egg_hit_pig` / `egg_hit_block` / `egg_hit_ground` (replaces ⚠ `explode_pig_from_egg`); `white_bird_action` must also push the bird up and away | 15 t07, t08 |
| **M12** | Black bird blast | move ⚠ `explode_pig_from_bird` inside the domain; blast pushes nearby blocks (start `BMOVE`/`BFALL`) instead of only zeroing their life | 15 t05, t06 |
| **M13** | Yellow bird boost | `yellow_bird_action` doubles v along the current heading — check the SB multiplier and that `vx/vy` and `v` stay consistent | 15 t01, t02 |
| **M14** | World state across shots | the next shot is planned from re-read vision, which is fine when the scene is at rest; a timed two-bird plan needs `switch_bird` back inside the domain and objects still moving at the second launch | 14 (core), 2, 11, 13 |

---

## 2. Matrix: scenario × mechanic group

✓ needed in every template · ◐ some templates · — not needed. **Bold ✗** = scenario is blocked until that missing mechanic exists.

| # | Scenario | Birds | Pigs | CORE | PLAT | BHIT | BALL | BMOVE | BFALL | IKILL | SUPP | POWER | Missing (M#) |
|---|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|---|
| 1 | single_force | 1 red | 1 | ✓ | ◐ | ◐ | ◐ | — | — | — | — | — | M1 ◐ (t06 cup) |
| 2 | multiple_forces | 3 red | 1 big | ✓ | ◐ | ◐ | ◐ | — | — | — | — | — | (multi-hit pig life, M14 ◐) |
| 3 | rolling | 1 red | 1 | ✓ | ✓ | ◐ | ◐ | ✓ | ◐ | ◐ | — | — | — (covered) |
| 4 | falling | 1 red | 1–2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | — | **M5** (t02), M6/M8 (t08) |
| 5 | sliding | 1 red | 1 | ✓ | ✓ | ✓ | ◐ | ✓ | ◐ | ✓ | — | — | M3 (t02, t04), M4 |
| 6 | bouncing | 1 red | 1 | ✓ | ✓ | ◐ | — | — | — | — | — | — | **M1**, M2 |
| 7 | relative_weight | 1 red | 1 | ✓ | ✓ | ✓ | ◐ | ✓ | ✓ | ✓ | — | — | **M4**, M3 |
| 8 | relative_height | 1 red | 1–3 | ✓ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ◐ | — | **M5**, M6/M8 (t04) |
| 9 | relative_width | 1 red | 1 | ✓ | ✓ | ◐ | ◐ | ◐ | ◐ | ◐ | — | — | M1, M2 (fits through the right gap) |
| 10 | shape_difference | 1 red | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | — | M5, M3, M4 |
| 11 | non_greedy | 2–3 red | 3 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | — | **M8**, M6, M7, M14 |
| 12 | structural_analysis | 1 red | 2–4 | ✓ | ✓ | ✓ | ◐ | ◐ | ✓ | ✓ | ✓ | — | **M7**, **M8**, M5, M6, M3 |
| 13 | clearing_paths | 2–3 red | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | — | M3, M7, M14 |
| 14 | adequate_timing | 2 red | 1–2 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ◐ | — | **M14**, M8 (t01) |
| 15 | manoeuvring | 1 yellow/blue/black/white | 1–2 | ✓ | ✓ | ◐ | ◐ | ◐ | ◐ | ◐ | — | ✓ | **M10–M13**, M8, M1 ◐ |

Level facts behind the Birds/Pigs columns come from the first train level of every template. No template has TNT.

---

## 3. Per scenario: processes, events, gaps

The CORE group (section 1) is needed everywhere and is not repeated below.

| # | Scenario · templates | Causal chain to the kill | Processes needed | Events needed | Gaps / notes |
|---|---|---|---|---|---|
| 1 | **single_force** · t01 t02 t04 t05 t06 | bird → pig | — (`platform_sliding` ◐) | t01: `collision_pig_kill`, `collision_ground`. t02/t05: + `collision_platform`, `collision_platform_face` (pillar, ledge). t04: + `collision_block_graze` / `collision_round_block` (roof ball must stop a lob). t06: + `collision_platform_face` on cup walls, `collision_round_block` (shelf balls) | t06: bird entering the cup off a wall needs **M1**. Pig is reachable directly in all templates |
| 2 | **multiple_forces** · t01 t02 t04 t05 t06 | bird ×N → big pig (life > one hit) | same as 1 | same as 1; `collision_pig_kill` kills only when `v_bird >= pig_life` (one-hit threshold); a big pig that needs several hits has no damage accumulation | Repeated same shot. Either a `pig_damage` event (life −= f(v)) with goal `pig_dead` reached over shots, or plan each shot as "hit the pig" (current approach). **M14** only if planning all 3 shots at once |
| 3 | **rolling** · t02 t03 t05 t06 t08 t09 | t02/t03: bird lands → slides/rolls (slope) → pig. t05/t06/t08/t09: bird → ball → ball rolls (→ ball) → pig | `platform_sliding`, `block_platform_rolling(_right/_left)`, `contact_wait_tick`; t06/t09: `block_falling` (ball off a shelf) | `collision_platform`, `platform_slide_handoff/stop/end/wall_stop`, `collision_round_block`, `bird_stop_after_contact`, `round_block_start_roll`, `block_block_transfer` (t08), `block_platform_roll_handoff`, `block_platform_roll_end`, `block_fall_start(_left)`, `block_fall_land_platform`, `collision_block_pig_kill`; `collision_pig_kill` (bird slide hits pig) | Covered by the current domain. Accuracy is in the learned effects (slope accel, `{SE-platform-friction}`, ball push) |
| 4 | **falling** · t01 t02 t03 t06 t08 | bird → ball/block on roof or shelf → block slides off edge → falls → lands on pig | `block_platform_rolling(_right/_left)`, `block_falling(_left)`, `contact_wait_tick` | `collision_round_block`, `round_block_start_roll`, `collision_block`, `collision_block_bounce_off`, `block_shatter_slide_hit`, `block_shatter_wedged`, `collision_block_platform`, `block_platform_roll_handoff/end`, `block_fall_start(_left)`, `block_fall_land_platform`, `block_fall_hit_platform_face(_right)`, `block_fall_land_ground`, `collision_block_pig_kill`, `remove_unsupported_block` (◐) | t02 "topple an object down": tall block tips over → **M5**. t08: two pigs, two balls → **M8** (both pigs in goal), one shot must start both balls |
| 5 | **sliding** · t01 t02 t03 t04 t05 | bird → box block → block slides along the platform (or down a slope / off a tier) → pig | `block_platform_rolling(_right)`, `block_falling` (t02/t04 off a tier), `platform_sliding` (bird ◐) | `collision_block`, `collision_block_bounce_off`, `collision_block_platform`, `block_platform_roll_handoff`, `block_platform_roll_end`, `block_fall_start`, `block_fall_land_platform`, `block_fall_land_ground`, `collision_block_pig_kill` | Box block pushing a second box (t02, t04) → **M3**. Slide distance depends on mass/material → **M4**. t05 sloped platform: `block_platform_rolling` already applies `gravity × platform_slide_accel` |
| 6 | **bouncing** · t01–t06 | bird → ceiling / deflector / ramp (1–3 bounces) → pig | `flying` only | `collision_platform_bounce` (**M1**, new), `collision_pig_kill`, `collision_platform_face` (end of shot when the bounce is too weak) | **Blocked on M1.** Today any hit on a platform face or underside ends the flight, and a landing always slides. Needs a reflection about the slope normal with learned restitution; t06 needs 2–3 chained bounces (`bounce_count`, `explode_bird` limit 3 may be too low) |
| 7 | **relative_weight** · t01 t02 t03 t04 t06 | bird → the **light** object (ball or box) → it rolls/slides/falls → pig; the heavy one barely moves | as 3 + 5 | as 3 + 5: `collision_round_block`, `round_block_start_roll`, `collision_block(_bounce_off)`, `collision_block_platform`, `block_platform_rolling*`, `block_fall_*`, `collision_block_pig_kill` | **Blocked on M4**: one push ratio for all blocks makes stone and wood move the same, so ENHSP can't tell which to hit. Box→box → M3 |
| 8 | **relative_height** · t01 t02 t03 t04 | bird → tall block → it topples across a gap / onto the pig (height must exceed the gap) | `block_toppling` (**M5**), `block_falling` | `collision_block`, `block_topple_land` (**M5**), `collision_block_pig_kill` along the swept arc, `remove_unsupported_block`, `remove_unsupported_pig` | **Blocked on M5.** t04 has 3 pigs → **M8**, and pigs knocked off ledges → **M6** |
| 9 | **relative_width** · t01 t02 t03 t04 | bird through the opening that fits it (or bounce through it) → pig | `flying`, `platform_sliding` ◐ | `collision_platform_face`, `collision_platform`, `collision_block_graze`, `collision_round_block`, `collision_pig_kill`; `collision_platform_bounce` (**M1**) where the path banks | Mostly geometry: bird radius vs gap width must be exact (face reach 2r). Openings bounded by blocks need **M2** if the bird should glance off |
| 10 | **shape_difference** · t01 t02 t03 t04 | bird → the object whose shape rolls (ball vs box) or tips (tall vs wide) → pig | as 3 + 4 + `block_toppling` (M5) | as 3 + 4: `collision_round_block`, `round_block_start_roll`, `block_block_transfer`, `collision_block`, `collision_block_platform`, `block_fall_*`, `collision_block_pig_kill` | Ball vs box already differ (`block_round`). Box tipping → **M5**; box→box → **M3**; mass → **M4** |
| 11 | **non_greedy** · t01–t05 | 2–3 shots; the first must not destroy the object needed later (or must kill pigs in the order that keeps the rest reachable) | all motion processes (3, 4, 5) | all of 3, 4, 5 + `remove_unsupported_block/pig` | **M8** (3 pigs; goal must be all pigs, or a per-shot sub-goal chosen by the agent). Multi-shot ordering lives in the agent, or in one plan with **M14**. Pig falls → M6, collapse → M7 |
| 12 | **structural_analysis** · t01 t03 t04 t05 t06 t07 | bird → key support block → structure collapses → pigs crushed / fall | `block_falling(_left)`, `block_toppling` (M5), `pig_falling` (M6) | `collision_block`, `block_shatter_*`, `remove_unsupported_block` (as a motion start, **M7**), `remove_unsupported_pig`, `block_fall_*`, `collision_block_pig_kill` | **Blocked on M7 + M8** (2–4 pigs, collapse must reach them all). Current `remove_unsupported_block` teleports the top block to the ground with no path, so it can't kill a pig beside the tower |
| 13 | **clearing_paths** · t01–t05 | shot 1 clears/moves an obstacle; shot 2 sends the bird or a ball through the opened path → pig | all motion processes | shot 1: `collision_block`, `collision_round_block`, `block_fall_*`, `block_platform_roll_*`; shot 2: as 3 (rolling) / 4 (falling) | Per-shot planning works if shot 1 gets a non-pig goal ("block X off the path": like the existing rolling-block `x_block` goal). Box obstacles pushed into others → **M3**; chain collapse → **M7**. t05 has 23 sloped platforms: ENHSP grounding size |
| 14 | **adequate_timing** · t01 t02 | shot 1 starts a slow motion (ball rolling down a long ramp chain); shot 2 must act **while it moves** (destroy a prop / catch the pig) | all motion processes, both birds in one plan | as 3 + 4, plus `switch_bird` (⚠ outside domain) | **Blocked on M14**: the second launch time depends on where the first object is, so both shots must be in one plan (`switch_bird` back inside `define`, a second `pa-twang` after it), or the agent must wait a learned delay. t01 has 2 pigs → M8. 16–21 platforms → grounding size |
| 15 | **manoeuvring** · t01–t08 | special bird ability changes the path at a chosen time | `flying`, `platform_sliding` ◐; t07/t08: `egg_falling` (**M11**) | t01/t02 yellow: `yellow_bird_action` (**M13**). t03/t04 blue: `blue_bird_action` (**M10**). t05/t06 black: `black_bird_action`, `explode_block_from_bird`, `explode_pig_from_bird` (⚠ → **M12**). t07/t08 white: `white_bird_action`, egg events (**M11**). All: `collision_pig_kill`, `collision_platform(_face)` | Bird type comes from vision (`pddl_objects.BIRD_TYPES`). Blue and white need new objects (split birds, egg). t03/t04/t06/t08 have 2 pigs → **M8** |

---

## 4. Suggested order of work

Ranked by scenarios unblocked per mechanic (uses the matrix above):

1. **Fix the paren imbalance** (one `)` in `explode_block_from_bird`). Free; brings `switch_bird` and `explode_pig_from_bird` back into the domain.
2. **M8 all-pigs goal** when one shot can do it: 4, 8, 11, 12, 15.
3. **M1 platform bounce** (+ M2 block bounce): unblocks 6 and helps 1, 9, 15.
4. **M4 mass-aware push** + **M3 box→box**: 5, 7, 10, 13.
5. **M5 toppling**: 4 t02, 8, 10, 12.
6. **M7 collapse as motion** + **M6 pig falling**: 12, 11.
7. **M9 ice as a low-life material**: all scenarios with ice.
8. **M10–M13 bird powers**: 15.
9. **M14 timed multi-bird plans**: 14 (and optional for 2, 11, 13).
