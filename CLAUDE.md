# Strike-Eagle — project context

Angry Birds (Science Birds / AIBIRDS GPI v0.6.2) research agent. The real work is **`PDDLAgent`**: it plans
shots with **PDDL+ via ENHSP**, checks them with a Python forward sim, executes, then **learns physics
(collision/slide effects, force→velocity, angle residual) from ground-truth trajectories** and re-injects them
into the domain. Evaluated on the **Phy-Q** benchmark (15 scenarios × templates, local/broad generalization).

Generated 2026-10-17 from a full code scan. Line numbers drift — grep the symbol before trusting a line.

## Run / environment
- Windows 10, **Python 3.9 venv: `venv/Scripts/python.exe`** (bare `python` in Git Bash is broken). Java 12+ for GPI + ENHSP.
- **CWD must be repo root** (relative paths everywhere: `model`, `target_class`, `src/client/*.json`, `agents/pddl/...`, calibration JSONs).
- Game server is started **by hand**, from `ScienceBirds/win6.6/win/`:
  `java -jar game_playing_interface.jar --config-path <config.xml> [--dev]` → launches `9001.exe`, agent port 2004.
  The same config XML must be passed to `main.py --config` (Python uses it only to map level index → level path).
- Agent: `venv/Scripts/python.exe main.py --generalization local --config ScienceBirds/win6.6/win/config_phyq_<scen>_local.xml`
  - Agent class is hardcoded to `PDDLAgent` in `AgentThread.run()` (main.py). No CLI agent switch.
  - `mode` env var (`train`/`test`, default test) is read by `BaselineAgent.run()`.
  - Without `--generalization`, the **angle protocol** (`angle_protocol.py`) runs and exits after its test shots.
  - Many flags: `--max-train-attempts 5`, `--planner-only`/`--enable-sim-gate`/`--narrow-sim-gate`/`--enable-sim-override`,
    `--block-aim-override`, `--platform-aim-override`, `--world-model-load/--world-model-save`, `--enhsp-timeout 120`,
    `--event-determinism`, `--angle-residual-*`, `--test-force-clamp-*`, `--override-angle/--override-force`,
    `--visualize-pddl-board`. `--seed` is parsed but unused.
- stdout tee'd to `log/run_YYYYMMDD_HHMMSS.log` (`src/utils/tee_logger.py`). Importing `agents/__init__.py` pulls TF/Keras (slow).
- Config XMLs are **UTF-16 with BOM**. Generate with `scripts/generate_phyq_configs.py` (+ `.meta.json` sidecar holding the train/test split).
  Levels imported by `scripts/import_phyq_levels.py` into `ScienceBirds/win6.6/win/Levels/phy_q/scenario_XX_<name>/{train,test}/`.

## Layout
| Path | What |
|---|---|
| `main.py` | CLI, tee logging, builds `PDDLAgent`, single `AgentThread` |
| `src/client/agent_client.py` | TCP client: `struct "!B"+fmt` opcodes (`RequestCodes`), `GameState` enum, `shoot_and_record_ground_truth(fx,fy,t1,t2,freq,opt)` → list of GT frames |
| `src/computer_vision/GroundTruthReader.py` | GT JSON (GeoJSON-like) → `GameObject`s; linear color classifier (`model`, `target_class`) |
| `src/computer_vision/cv_utils.py` | `Rectangle` — **`width`/`height` are swapped** (callers swap for sling) |
| `src/trajectory_planner/trajectory_planner.py` | AIBIRDS `SimpleTrajectoryPlanner`; ref point `(X+0.45w, Y+0.35w)`; `find_release_point_partial_power` |
| `agents/baseline_agent/BaselineAgent.py` | Base `Thread`: connect, state loop (WON/LOST/new-set handling, retry via `_retry_current_level`) |
| `agents/{birds_in_boots,quatzel,owler}` | Old stub/experimental agents (CNN, Q-learning, KB). Not used |
| `agents/pddl/pddl_agent.py` (~7.7k lines) | **Core agent** |
| `agents/pddl/pddl_files/pddl_parser.py` (~3.8k) | problem gen, domain injection, plan parse, angle calibrator, **forward sim** |
| `agents/pddl/pddl_files/base_domain.pddl` | **Domain template** with `{SE-…}` placeholders → written to `base_domain_modified.pddl` (what ENHSP reads) |
| `agents/pddl/pddl_files/events/` | `learn_events.py` (LR/M5 effect learning), `event_conditions.py` (GT event detection), `block_pig_contact.py` (indirect kill analysis; **untracked — should be committed**) |
| `agents/pddl/pddl_files/pddl_objects.py` | vision → problem_data (`get_birds/pigs/blocks/platforms`; **ice blocks skipped**) |
| `agents/pddl/pddl_files/world_model/` | `WorldModel` (defaults g=85, v=180, `kb`) |
| `agents/pddl/{angle_residual_correction,angle_protocol,world_model_persistence,trajectory_parser,optimizer,segments}` | support modules (below) |
| `agents/pddl/{comparison_csv,phyq_metrics,phyq_generalization}.py` | Phy-Q protocol + result CSVs |
| `agents/pddl/visualiator.py` | plotting library (board PNGs → `pddl_level_viz/`) |
| `agents/pddl/tools/enhsp_vs_sim_diff.py` | ENHSP arc vs Python sim diff CLI |
| `compute_phyq_scores.py` | scores from `pddl_agent_results.csv` or a run log → `phyq_scores_report.txt` |
| `scripts/` | config gen, level import, log parsers (`analyze_enhsp_loss_tags`, `parse_launch_verdicts`, …), one-off verifiers |
| `external/phy-q` | upstream Phy-Q repo (task templates, baseline agents, `playdata/broad_generalization_all_agents.csv`) |

Junk/scratch (untracked, ignore): root `_tmp_*`, `x`, `y`, `rolling`, `notes`, `*.pkl`, `_head_pddl_agent.py.tmp`,
`pddl_files/_tmp_*.pddl`, extracted ENHSP class trees under `pddl_files/` (`com/ org/ it/ net/ junit/ ilog/ hstairs/ enhsp2/ META-INF`),
`_advisory_snapshots/` (~19k files) and `_unsolvable_snapshots/` (~10k files, grows every unsolvable).
Legacy domains `domain.pddl`, `base_domain-learnt.pddl`, `test_domain.pddl`, `DEP_*`, `problem_template.pddl` are unused.

## Per-shot flow (`PDDLAgent.solve`)
1. Read GT (`_update_reader`), find sling (swap w/h). If level already finalized in protocol → `_burn_finalized_attempt` (weak 15° shot).
2. Special modes in priority: brute-force, force-learning, mag-comparison, event-determinism, block-aim, override-angle, platform-aim.
   Otherwise → **`get_action_to_perform(world_model)`**.
3. `get_action_to_perform`: sleep 1s, re-read vision → `_gather_problem_data` → **`_run_enhsp_planner`** (multi-pass):
   - Pass A (normal), A2 (`planning_optimistic_slide`, if platforms), C (substandard-platform filter + corridor relief), B (block shelter). Each up to `enhsp_timeout_sec` (120s).
   - Each pass `_run_enhsp_planner_single`: `write_problem_file('agents/pddl/pddl_files/problem.pddl', …)` → `inject_domain_file(base_domain.pddl)` →
     `chdir pddl_files` → `java -Xmx4g -jar enhsp-20.jar -o base_domain_modified.pddl -f problem.pddl -sp solution.pddl -planner sat-hmrp -dp 2.0 -dl 400`
     → `parse_solution_to_actions` (dial = `max_angle − t·angle_rate`, force = `1.0 − t·0.1`) → grid clamp → advisory forward sim.
   - Failure detected by substring `unsolvable` / no `solution.pddl` / timeout.
4. Planner fail → sim search (`_try_sim_search_plan`, non-test) or ballistic fallbacks. Planner success → retry diversification,
   pre-sim gate, `_finalize_plan_metadata` (runs `simulate_pddl_shot_plan`), narrow gates (`_plan_is_platform_hit_short`,
   `_plan_is_block_shelter_miss`, `_plan_is_ground_bounce_miss`) that can switch to sim search.
5. Execute: gap nudge → angle-residual inversion (force ≥ 0.95) → `pddl_shot_to_release_point` → `ar.shoot_and_record_ground_truth(x,y,0,0,1,0)`.
   TEST phase: `_apply_test_force_clamp` forces force=1.0.
6. Parse GT trajectory → `getSegmentsEvents` → learn: `learn_collision_effects` (ground), `learn_platform_effects` (+friction),
   `learn_block_impulse_effects` (+push ratio), `_update_angle_residual_live`, `learn_flight_physics` → `learn_process_transitions`
   → `_create_learned_transition_world_model`, `_record_force_sample`/`_fit_force_model`.
7. Outcome WON/LOST → retry (train, up to `max_train_attempts`) or finalize: `comparison_csv.write_result`, `phyq_metrics.record`,
   `_advance_generalization_protocol_index`. World model checkpoint → `saved_models/world_model_<ts>.json`.

## PDDL+ domain (base_domain.pddl)
- Types: `bird pig block platform external_agent`. Coordinates: **PDDL y = 640 − screen y; floor at y=360**; time unit 0.01s (`#t/100`); game = 50 fps.
- Processes: `increasing_angle` (actually *decreases* angle, Taylor sin/cos), `decreasing_force`, `flying`, `platform_sliding`, `block_platform_rolling`.
- Actions: `set_force` (locks force), `pa-twang` (launch: `vx = v_bird·mult·cos`, kick x−16cos, y−12sin), bird specials, `switch_bird`.
- Events: `collision_ground` (fires at **y ≤ 0**, not 360), `explode_bird` (bounce≥3 or x≥800), `collision_pig_kill`, `collision_block(_bounce_off)`,
  `collision_platform`, `platform_slide_handoff/stop/end`, `collision_block_platform`, `block_platform_roll_*`, `collision_block_pig_kill`, …
- Placeholders filled by `inject_domain_file`: `{SE-collision-ground-effect}` (LR → M5 → placeholder), `{SE-collision-platform-effect}`
  (LR slide entry / ratio / heuristic, or hard-stop), `{SE-block-platform-roll-effect}`, `{SE-platform-friction}` (kb median), `{SE-block-push-ratio}`.
- Goal: `(pig_dead <first pig only>)`; rolling-block mode: `(>= (x_block blk) target)`.
- Key constants (`pddl_parser.py`): `FORCE_MIN/MAX/RATE = 0.6/1.0/0.1`, `PDDL_ANGLE_RATE=1.0`, `MAG_MULT=0.5`, `MODE_B_MAG_MULTIPLIER=4.0`,
  `PLAYFIELD_FLOOR_Y=360`, `PIG_HIT_EPSILON=2.0` (domain uses 4.0). Agent dial range `min_deg=5`, `max_deg=89`.

## Learning / persistence
- `kb` schema: `collision`, `platform_collision`, `block_impulse`, `trajectories`, `_platform_friction`, `_block_push`.
- `learn_events.update_model_effects`: each sample retrains dual LR (11-feature for sim, 4-feature for PDDL); M5 (`lineartree`) retrained on first sample then every 10 train levels.
- `world_model_persistence.save/load_world_model`: JSON + base64 pickle of models. `block_impulse` kb is NOT persisted.
- `angle_residual_correction.DialAngleResidualTable`: ε(dial) piecewise-linear; live file `angle_residual_calibration.json`, bootstrap `event_determinism_results.json` (both repo root).
- `AngleCalibrator` (pddl_parser) has bootstrap curves at force 1.0 / 0.85; its `record_shot` is never called by the agent.

## Results / scoring
- `pddl_agent_results.csv` (recreated each run): `level_index, level_name, scenario, template, variation, mode, result, score, plan_source, unsolvable, attempts_used, abandoned`.
  Console line `[CSV] #N …` is regex-parsed by `compute_phyq_scores.py` and scripts.
- Baselines in `baseline_comparison.csv` are **broad**-generalization per-scenario rates; our runs are **local** single-template → not like-for-like.
- Local configs: seed 123, 40 levels/template, 32 train / 8 test, one template per config.

## Known bugs / traps (from scan — verify before relying on them)
1. **Test-phase level desync (high impact):** all levels share one `game_level_set` with `attempt_limit_per_level=5`. After a test LOSS, SB replays the
   same level while the protocol index already advanced → test results get recorded under the wrong level names (logs show identical pig pos/shot for slots 33-37).
   Recent "Test 0/8" numbers are likely this artifact. Fix idea: separate test set with attempt limit 1, or burn remaining attempts after a test finalize.
2. **Domain paren imbalance (verified):** `base_domain.pddl` `define` closes at line 679 (final depth −1). Everything after
   (`explode_pig_from_bird`, `explode_pig_from_egg`, external-agent stuff, `switch_bird`) is outside the domain.
3. ~~Ground-frame mismatch~~ (fixed 2026-10-21): domain floor is now `{SE-ground-y}` = `PLAYFIELD_FLOOR_Y` (360); LR/M5 effects are trained in the y−360 frame and
   shifted to raw `y_bird` at injection (`_learned_affine_rhs`, M5 `y_split_offset`). Before the fix ENHSP never planned ground routes (0/102 plans).
4. Sim ≠ domain: pig epsilon 2 vs 4; sim block punch-through keeps flying (×0.85), domain ends flight; platform bounce only in sim; sim friction 0 vs domain learned ~7.7.
5. `-dp 2.0` makes effective dial grid 2° and force grid {1.0,0.8,0.6}; `-dl 400` may prune long lobs (VAL accepts a 75° plan ENHSP calls unsolvable).
6. v_bird EMA in `solve` is overwritten by the learned world model each train shot; `WorldModel` silently resets missing v to 180.
7. ~~Empty first GT segment → NameError (`launch`, `world_model_params` undefined).~~ (fixed 2026-11-21: both defaulted before the segment-0 branch in `solve`).
8. Force clamp applied after sim metadata → `_last_sim_result` stale; residual inversion drops gap nudge.
9. Mixed import roots (`computer_vision.*` vs `src.computer_vision.*`) → `GameObjectType` enum comparisons fail in `BaselineAgent.get_taptime`.
10. `os.chdir` around ENHSP; shared `problem.pddl`/`solution.pddl` → not thread-safe. `sys.exit(0)` inside `solve` in several places.
11. `bounce_count` written as 0-ary in problem; TNT (`block_explosive`) never set; only first pig in goal; ice ignored.
12. Docs stale: `ENHSP_PIPELINE.md` (2 passes, FORCE_MIN 0.2, 200s), `agents/pddl/README.md`, `EVENT_LEARNING_INJECTION.md`, `PDDL_AGENT_ANALYSIS.md`. `CHANGELIST.md` is the SB release changelog.

## Current research state (Oct 2026)
- rolling t05: train 28/32 (Oct 14), test numbers unreliable (bug 1).
- single_force t01: train 24/32. single_force **t04** (Oct 17, in progress): 0/5 train — ENHSP plans land bird on platform; sim says kill, game hits platform/block first.
- Recent work: sloped platforms + multi-platform slide hand-off in the domain, ENHSP grounding OOM, horizon/`-dl` issues,
  indirect block-roll kills (`collision_block_pig_kill`, block impulse not injected), Mode-B actuator resolution (`CALIBRATION_MODE_B_ACTUATOR_RESOLUTION.md`).
- Git commits use date-only messages ("14/10"); `pddl_agent.py` grew +1940 lines on Oct 14.
