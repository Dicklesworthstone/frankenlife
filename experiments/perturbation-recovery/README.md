# Perturbation and recovery across seeds

[spec.toml](spec.toml) runs a small, reproducible local injury experiment using the
ordinary simulation command protocol. It defines four conditions on the same
32 × 32 world and field, with 48 initial organisms and a population ceiling of
512. Each condition runs for 512 ticks: four simulated seconds at the base
preset's timestep.

This is an executable example, with no measured results or expected winning
condition. The geometry is a fixed disk, not an automatically identified colony
boundary. It does not establish tissue repair or functional collective organization.

## Run

From the repository root, with the release CLI built:

```sh
./target/release/flife experiment experiments/perturbation-recovery/spec.toml \
  --out artifacts/perturbation-recovery --controllers cpu --cpu-workers 2
```

There are 20 jobs: four conditions on discovery seeds 1, 2 and 3, and held-out
seeds 101 and 102. Every condition runs on every seed; there is no selection rule.
Repeating the command continues the same experiment, skipping already cataloged
jobs. Use a new output directory after changing the design.

## Treatments and timing

| Condition | Boundary 128 | Boundary 129 |
|---|---|---|
| `control` | No intervention | No intervention |
| `injury` | Remove organisms within six world units of (16, 16) | No intervention |
| `injury-plus-field-energy` | The same removal | Inject 32 energy units across the same disk |
| `injury-plus-founders` | The same removal | Introduce eight founder-drawn organisms in cell (16, 16), with four energy units each |

Removal uses `disposition = "remove"`: the organisms' remaining energy leaves
the world through the declared removal flow. The local field remains present.
The field treatment's 32 units are the **total** injection across the disk.
The introduction requests the same total external endowment, 8 × 4 = 32, but
also adds organisms with new genomes and founder lineages.

A schedule's `tick` identifies the committed boundary at which the command
applies. The injury at boundary 128 appears in committed state 129; the rescue at
boundary 129 appears in state 130. The metrics record at 128 is therefore still
before the injury, and the record at 160 is after both interventions. Records
continue every 32 ticks through 512. Within one seed, the conditions have
identical scientific state before the first intervention.

Introduction is admitted as a whole batch or applies zero if population or
genome quotas prevent it. Check the actual command outcomes before treating the
two rescue arms as equal-energy interventions. An applied command with zero
energy did not add the requested founders.

## Read the results

- `report.json` contains each run's outcome and paired, seed-by-seed effects
  against `control`. The declared primary outcome is `region_live`: the live
  population inside the injured disk at the final tick. The same report gives
  local founder-lineage counts and organism, field and total energy, alongside
  the original whole-world measures. The example makes no claim of statistical
  power from five seeds.
- `runs/run-NNNNNN.ndjson` contains complete whole-world and regional observations,
  sampled spatial diagnostics, energy flows, birth/death counts and lineage summaries.
  Each metrics record's `region` gives the injured disk's population, living lineages,
  cells and energy at that exact committed tick. The final record includes the world digest.
- `experiment.sqlite` retains the canonical design, every run's result and
  manifest. A manifest's `provenance.scheduled_interventions` records the
  requested schedule; `provenance.intervention_outcomes` records the actual
  command statuses and energy moved. The admitted-command count alone does not
  establish that an introduction added organisms.

The report compares each treatment with the untouched control. To obtain a
reported direct comparison between the two rescue treatments, copy the
specification, set `control = "injury-plus-field-energy"`, and use a new output
directory. Their different configuration-independent command schedules remain
part of the experiment identity.

Distinguish reproduction from external introduction when interpreting increased
population or lineage diversity. A fixed radius can remove different numbers of
organisms in different seeds. Report failed, extinct and capacity-paused runs
alongside successful ones; the experiment machinery retains all of them.

The `[measurement_region]` is the same fixed periodic disk used by the injury.
This example enables `regional_metrics = true`, so the disk is observed every
32 ticks and at the final boundary. Read the local recovery curves without
rerunning the experiment:

```sh
./target/release/flife trajectories artifacts/perturbation-recovery \
  --measure region_live,region_lineages_alive,region_total_energy \
  > artifacts/perturbation-recovery-curves.ndjson
```

The output declares the exact disk and reports treatment-minus-control differences
for each seed split at the ticks both runs actually recorded. Missing observations
remain missing, and valid history from a run that later failed remains visible.
`region_organism_energy`, `region_field_energy`, `region_nutrient_energy` and
`region_trail_energy` can separate regional holdings; an unavailable trail is
undefined, while an enabled empty trail is a measured zero. These observations
come from the committed raw world and do not depend on render samples. Growth
elsewhere only changes `region_live` when organisms enter the declared disk.

Regional endpoints still work with `metrics_every = 0` after disabling
`regional_metrics`; that mode records no regional recovery history. Older archives
with only endpoints support their original whole-world trajectories and cannot
supply local histories that were not recorded.

Changing the disk or enabling regional recording changes the experiment identity.
Use a fresh output directory if an earlier version of this example has already
been run. `flife analyze` can pool compatible experiments with disjoint seeds only
when they declare the same region and the same measures.

## Try a chosen-genome rescue

In a copy of the specification, replace the founder introduction with:

```toml
[[conditions.interventions]]
kind = "introduce-clones"
tick = 129
donor = 7
cell = [16, 16]
count = 8
energy = 4.0
```

The donor is stable organism ID 7 in that seed's committed population at boundary
129. Each admitted clone copies its immutable genome exactly, receives fresh
mutable state, and starts its own founder lineage. This is not an inherited
recurrent-state transplant.

Donor 7 is not guaranteed to survive the earlier injury or ordinary ecology.
If absent at boundary 129, the whole command applies zero and injects no energy.
Check the saved outcome for each seed. The same numerical donor ID across
different seeds does not designate the same genotype.
