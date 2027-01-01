# A measured search over the settings of V8

An outer search over 45 settings of `field-ecology-v8`, run on 2026-12-28 and 29 on an Apple Silicon Mac (Metal), one world at
a time. It never touched a running world: nothing in the model knows about the score. The rules below were written on work item
`flife-uew` before the worlds they judge were grown (commits `d8848ec`, `e312ae0`, `9534e61`).

## Procedure

- **Start:** `presets/anatomy-lamps-v8.toml`. Display, world size, the ceiling and the model's rules never move. The light per
  upkeep stays the preset's, so the lamps' amplitude follows from the other settings.
- **A round:** 16 worlds to tick 6,000 on seeds nobody has used: seven random moves of all 45 settings and their mirror images,
  the present middle, and the unchanged preset. Then the middle moves toward the better moves.
- **The score:** a fitted formula over 47 measurements of a picture window, which imitates two blind Claude judges (it agrees
  with new judges at 0.80). A world's score is the mean of its best tenth of 4,096 places at ticks 4,000 and 6,000. A second
  formula, fitted to the same graded windows, was recorded and never used to steer.
- **Names:** `rRR-Kx` is round RR, move K, direction `a` or `b`.

## What happened

| Rounds | Middles, steered formula | Middles, second formula | Presets, steered and second |
|---|---:|---:|---:|
| 0 to 3 | 7.04 | 6.92 | 6.91 and 6.97 |
| 4 to 15 | 7.47 | 7.44 | 6.90 and 6.92 |
| 16 to 31 | 7.62 | 7.03 | 6.91 and 6.90 |

Up to round 15 both formulas rose. After that the search only pleased the one that steered it: by round 30 the worlds were
coloured speckle from edge to edge with hardly a body left, and most rounds had worlds that refused births or were half one
family. The rule had named the last middle as the candidate. It was given up unseen by the judges and counts as failed.

The new candidate was the middle of round 14, the one with the highest "lower of the two formulas, averaged over three
neighbouring rounds". That criterion was chosen after seeing the scores and eight of the pictures, so only the test counts:

- **Test:** ten seeds nobody had used (3001 to 3010), whole worlds at tick 8,000, in pairs beside the preset, dust in the black
  painted out in both alike, two blind Claude judges. Each had to prefer the candidate on 8 of 10.
- **Result:** 8 of 10 and 10 of 10. Judge one called five of its pairs close. Both said that neither side matches the target
  closely.

- **Health:** under the preset's ceiling of 1,572,864 seed 3001 was full by tick 9,000 and refused births from then on: failed.
  One follow-up, its rule published first, doubled the ceiling to 3,145,728. Seeds 3001, 3002 and 3003 reached tick 24,000
  with 2.16, 2.06 and 1.91 million organisms, no birth refused, and no family above 32%; their pictures at tick 8,000 were
  the test's, byte for byte. By eye, plain domes and fog cover more of these worlds at tick 24,000 than at 8,000.
  With that ceiling the settings are the preset `presets/joined-lamps-v8.toml`.

No person has judged any of these pictures.

## What the score got wrong

Two faults showed up afterwards:

- **It paid for crowding.** The best tenth of *all* places grows with the ground a world covers. In most rounds fuller worlds
  scored higher (rank correlation about 0.5), and the search drove the count toward the ceiling.
- **It never learned from the worlds it led to.** Two new blind judges, who agreed at 0.93, graded 40 pieces of the search's
  worlds: the program's favourites of rounds 4 to 15 got 5.7, its favourites of rounds 16 to 31 got 4.1, and random pieces of
  bodies 4.1. The program had expected 8.2 and 8.3. Fitted again with these grades it foretells pieces it has not seen at
  0.80 instead of 0.24, and puts the late rounds far below the preset.

By the program fitted again, the best *pieces* of rounds 12 to 15 are no better than the preset's (6.9 and 7.1). What won the
blind test is the whole picture: larger bodies, joined together.

## A second search failed, and one of its worlds became the next preset

It started from round 14's settings (now the preset `joined-lamps-v8`) and was steered by eye instead of by a program: each
round one blind Claude judge marked 16 whole worlds at tick 6,000, two models taking turns. Its rule was to stop as failed if
over rounds 3 to 5 its settings were not marked above the unchanged start. They got 6.5, 4.1 and 4.9, the start 7.5, 6.3 and
5.9, so it stopped after 96 worlds. Each of those marks is of a single world. One of the two judges marked fuller worlds
higher in two of its three rounds (rank correlation about 0.7), the other did not; a next search should have both mark every
round.

The best-marked world of its third round (seed 4042) was then tested by itself against `joined-lamps-v8`, at tick 8,000, by two
blind Claude judges. On seeds 5401 to 5410 it failed by one pair: 7 and 8 of 10, with 8 needed from each. A second and last
test was decided on after that, its rule published before its first world (commit `c1f0443`). On seeds 5411 to 5430 it passed
with 19 and 18 of 20 whole worlds, 15 needed from each. In equally full close-ups it was preferred on 14 and 12 of 20, too few
to call its bodies better. Three of the seeds stayed below the health limits to tick 24,000, one of them narrowly: its largest
family held 49.6%, where half was the limit. The settings are the preset `presets/lace-lamps-v8.toml`.

## The three worlds kept here

`plates.toml`, `organ.toml` and `folds.toml` are the complete settings of three single worlds of the search. Their close-ups
are on the website. They are the best places of about 320 worlds, picked first by the program, then by eye, then by two blind
judges who marked ten candidates beside the website's six bodies of that day; these three were above the six's average with
both. Nothing is claimed for their settings on other seeds.

```bash
flife v8 run experiments/v8-settings-search/plates.toml --backend metal --ticks 4000 --width 1440 --height 1440 \
  --zoom 4.6 --center 472,792 --pictures plates
flife v8 run experiments/v8-settings-search/organ.toml --backend metal --ticks 6000 --width 1440 --height 1440 \
  --zoom 4.6 --center 900,160 --pictures organ
flife v8 run experiments/v8-settings-search/folds.toml --backend metal --ticks 6000 --width 1440 --height 1440 \
  --zoom 4.6 --center 888,1016 --pictures folds
```
