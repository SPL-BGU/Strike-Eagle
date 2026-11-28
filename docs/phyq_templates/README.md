# Phy-Q templates, scenarios 1–6

Each image shows the first train level (`*_00001.xml`) of every template, drawn from our imported XMLs in
`ScienceBirds/win6.6/win/Levels/phy_q/`. Template numbers (`tNN`) follow the upstream file names
(`<cat>_<scen>_<tNN>`), so they skip some numbers (for example, there is no t03 in scenario 1).
Each template has 100 levels (80 train / 20 test in the full import; local configs use 40 → 32/8).

Colors: green = pig, dark = platform (static, indestructible), brown = wood, blue = ice, grey = stone, Y = slingshot.
**Note:** the generator also drops 3 random blocks per level (`NUM_OF_RANDOM_BLOCKS_TO_PLACE = 3`). The small
items scattered on the ground in most images are distractors, not part of the puzzle.

---

## Scenario 1: Single force (1 red bird, 1 small pig)
Rule: one direct hit kills the pig.

![s1](scenario_01_single_force.png)

| T | Layout | What the shot needs |
|---|---|---|
| t01 | Pig on the ground, open field, x varies widely | Plain direct hit |
| t02 | Pig on a small raised platform | Direct hit at a height |
| t04 | Pig on a platform with a second platform and a ball as a **roof** above | Flat shot under the roof (a lob hits the roof) |
| t05 | Pig on a low platform behind a **tall pillar** | Lob over the pillar |
| t06 | Pig in a **U-shaped cup**, with a shelf of small balls above it | Shot that gets into the cup under the shelf |

## Scenario 2: Multiple forces (3 red birds, 1 big pig)
Rule: the big pig needs several hits, so the same spot has to be hit repeatedly.

![s2](scenario_02_multiple_forces.png)

| T | Layout | What the shot needs |
|---|---|---|
| t01 | Big pig on the ground, open field (wall far right) | Repeated direct hits |
| t02 | Big pig in a bracket (platform with side lips) on a raised platform | Repeated hits at height; the lips stop it from being knocked off |
| t04 | Same bracket with a **roof** platform and a stone block above | Flat shots under the roof |
| t05 | Bracket with a **pillar** in front | Lob over the pillar, repeated |
| t06 | Big pig in a U-cup under a shelf (balls and triangle on the shelf) | Repeated hits into the cup |

## Scenario 3: Rolling (1 bird, 1 small pig)
Rule: a round object (the bird or a ball) has to roll along a surface to reach a pig that a direct shot can't hit.

![s3](scenario_03_rolling.png)

| T | Layout | What the shot needs |
|---|---|---|
| t02 | Long flat elevated platform, pig at the far end (often x > 9, out of direct reach) | Land the bird on the platform and let it roll to the pig |
| t03 | Short shelf, then a **downward ramp** to a small ledge with the pig | Land on top and roll down the ramp |
| t05 | Long low platform with a **wood ball** in front of the pig | Hit the ball so it rolls into the pig (or land and roll) |
| t06 | Stone ball on a ledge at the top of a ramp, pig at the bottom | Push the ball down the ramp |
| t08 | Two stacked platforms, balls on both and the pig on the lower one | Knock a ball so it rolls along to the pig |
| t09 | Top shelf of balls, a ramp down to a pig at the bottom | Knock a ball off and down the ramp |

## Scenario 4: Falling (1 bird, 1–2 small pigs)
Rule: the pig is sheltered inside a structure, and an object above has to be knocked so it **falls** onto the pig.

![s4](scenario_04_falling.png)

| T | Layout | What the shot needs |
|---|---|---|
| t01 | Pig in an enclosure with stone balls on the roof and a side ledge | Knock a ball off so it drops in |
| t02 | Taller enclosure with a ball and blocks on top and a stone block on a side ledge | Topple an object down onto the pig |
| t03 | Tall tower with several shelves, wood ball on top, pig at the bottom | Drop the ball through the shaft |
| t06 | Offset shelves (staircase), ball and blocks high up, pig low | Knock an object off so it falls through the stair gaps |
| t08 | **Two pigs** on one platform, two stone balls on a small perch above | Knock both balls so each lands on a pig |

## Scenario 5: Sliding (1 bird, 1 small pig)
Rule: a non-round block has to be pushed so it **slides** into the pig.

![s5](scenario_05_sliding.png)

| T | Layout | What the shot needs |
|---|---|---|
| t01 | Elevated platform with a wood square right next to the pig | Hit the block so it slides into the pig |
| t02 | Two tiers: blocks on the upper tier, block and pig on the lower tier | Push a block along or off a tier into the pig |
| t03 | Pig far right (x ≈ 10–13, out of direct reach) on a low platform, block beside it | Slide the block into the unreachable pig |
| t04 | Pig on the ground with a wood block beside it; stone block and ball on a raised platform | Push a block along the ground or off the platform into the pig |
| t05 | **Sloped** platform with the pig at the bottom and blocks at the top | Knock a block so it slides down the slope |

## Scenario 6: Bouncing (1 bird, 1 small or medium pig)
Rule: the pig can't be hit on a straight path, so the bird has to **bounce** off a surface (ceiling or angled platform) to reach it.

![s6](scenario_06_bouncing.png)

| T | Layout | What the shot needs |
|---|---|---|
| t01 | Pig in a cup under a long ceiling (with balls on top) | Bounce down off the ceiling into the cup |
| t02 | Pig in a V-shaped pocket under a ceiling | Bounce off the ceiling or the V walls |
| t03 | Pig in a tilted cup with a slanted deflector platform above | Bank off the deflector into the cup |
| t04 | Medium pig inside a box frame with a small ramp underneath | Bounce through the opening via the ramp |
| t05 | Like t04, with a different box shape and a block on top | Same idea, different bank angle |
| t06 | Pig in a cup surrounded by several angled deflector segments | Multi-surface bank shot |

---
Images regenerated by a throwaway script (matplotlib, block sizes from
`external/phy-q/tasks/task_generator/utils/constants.py`). Rotated pieces are approximate.

---

# Variation within a template (the 100 levels)

Source: `external/phy-q/tasks/task_generator/utils/generate_variations.py`, checked against all 100 of our imported levels per template.

**What changes between levels of one template:**
1. **One rigid translation of the whole structure.** The generator picks a random point and moves every
   template object (pig, platforms, blocks, balls) by the same (dx, dy). Shapes, sizes, materials, rotations and the
   relative layout stay **identical** (checked: the pig-to-nearest-platform offset is the same in all 100 levels).
2. **3 random distractor blocks on the ground.** Their type, material and x are random, they have rotation 0, and they avoid the
   structure's footprint. They can change what the bird hits after it bounces or rolls on the ground.

Nothing else changes: same bird count, same pig type, no material swaps, no rotations. The train and test splits are drawn from the same
distribution (see the red ✗ markers in the plots), so "local generalization" really means **the same puzzle, shifted**.

**How the anchor point is sampled.** Which point is sampled differs per template:
- *ground pig, x only*: x uniform in the reachable range, y fixed.
- *reachability-line*: (x, y) is sampled under the max-power reachability line (the dashed purple line), so a direct shot can still reach the anchor.
- *unreachable*: the pig is put **beyond** the reachability line (x up to about 14), so a direct hit is impossible and the bird has to roll or slide there.
  It forms two clusters: high y → nearer x, low y → farther x.
- *on the line*: the anchor (for example, the block to push) sits exactly on the reachability line, so it is just barely reachable.

| Scen | T | Generator fn | Anchor / sampling | Pig x range | Pig y range |
|---|---|---|---|---|---|
| 1 | t01 | 1_1_1 | pig on ground, x only (capped by reach line) | −9.8 … 9.0 | −3.3 (fixed) |
| 1 | t02 / t04 / t05 | 1_1_2 | structure shifted, pig under reach line, x ≥ −7 | −7.0 … 6.0 | −2.8 … 4.0 |
| 1 | t06 | 1_1_6 | narrow box under reach line | −5.0 … 1.0 | −2.4 … 0.0 |
| 2 | t01 | 1_2_1 | pig on ground, x only | −8.7 … 8.0 | −3.0 (fixed) |
| 2 | t02 / t04 | 1_2_2 | reachable box (upper half only when x is far) | −8.0 … 3.9 | −1.4 … 2.0 |
| 2 | t05 | 1_2_5 | reachable box, x ≥ −5 | −4.9 … 4.2 | −2.4 … 2.3 |
| 2 | t06 | 1_1_6 | as 1-t06 | −5.0 … 1.0 | −2.4 … 0.0 |
| 3 | t02 / t03 | 2_1_2 | **unreachable** pig, 2 clusters | 3.4 … 14.4 | −2.3 … 4.0 |
| 3 | t05 | 2_1_5 | unreachable, narrower | 4.5 … 11.4 | −2.4 … 4.0 |
| 3 | t06 | 2_1_6 | unreachable, low | 6.4 … 12.3 | −2.4 … −1.0 |
| 3 | t08 | 2_1_8 | reachable box | −4.9 … 6.3 | −2.4 … 2.0 |
| 3 | t09 | 2_1_9 | reachable box, low y | −4.9 … 9.3 | −2.4 … −1.1 |
| 4 | t01 | 2_2_1 | reach-line box | −7.5 … 2.6 | −3.0 … −1.2 |
| 4 | t02 / t03 / t06 | 2_2_2 | reachable box (taller y when x is near) | −4.9 … 2.4 | −2.4 … 1.0 |
| 4 | t08 | 2_2_8 | as 2_2_2, both pigs shifted together | −6.6 … 2.3 | −2.4 … 0.9 |
| 5 | t01 | 2_3_1 | the **block** sits exactly on the reach line | −5.8 … 10.0 | −3.7 … 6.9 |
| 5 | t02 | 2_3_2 | reference point under the reach line | −4.1 … 8.9 | −2.6 … 5.7 |
| 5 | t03 | 2_3_3 | ground, x only, **unreachable** | 10.4 … 13.0 | −3.2 (fixed) |
| 5 | t04 | 2_3_4 | ground, x only | −6.9 … 9.4 | −3.3 (fixed) |
| 5 | t05 | 2_3_5 | reference point under the reach line, y ≥ −1.4 | −2.6 … 9.3 | −2.4 … 5.2 |
| 6 | t01 / t02 | 2_4_1 | reach-line box, x ≤ 0 | −5.0 … 0.0 | −1.4 … 4.0 |
| 6 | t03 | 2_4_3 | x ≤ 0, y ≤ 2 | −4.9 … −0.1 | −1.4 … 2.0 |
| 6 | t04 / t05 | 2_4_4 | x ≤ 4.4, y ≤ 1 | −5.0 … 4.3 | −1.4 … 1.0 |
| 6 | t06 | 2_4_6 | x ≤ 0, y ≤ 0 | −4.9 … −0.1 | −1.4 … −0.1 |

(Coordinates are SB world units: ground top ≈ −3.5, sling ≈ (−12, −2.5).)

**Plots:** the pig position in all 100 levels of each template (green ● train, red ✗ test), over a faded copy of level 00001:

![s1v](scenario_01_single_force_variation.png)
![s2v](scenario_02_multiple_forces_variation.png)
![s3v](scenario_03_rolling_variation.png)
![s4v](scenario_04_falling_variation.png)
![s5v](scenario_05_sliding_variation.png)
![s6v](scenario_06_bouncing_variation.png)

**What this means for the agent:**
- Within a template, the right *strategy* never changes; only the aim point moves. Anything learned about the structure's geometry
  (for example, "land 1.2 units left of the pig on the ramp") carries over exactly once it is expressed relative to the pig.
- The pig's distance to the reachability line decides how hard a level is. Levels near the line need near-max force and the steepest
  usable angle, which is where angle and force calibration errors matter most.
- Ground distractors are the only real noise. They matter in templates where the bird or an object travels along the ground
  (1-t01, 2-t01, 5-t03 / t04, and rolling or sliding run-outs).
