//! Gate G4 Cross-Backend CPU <-> Apple Silicon Metal Parity & Modular A/B
//! Verification Tests for `field-ecology-v3` (`V3-09`).

use flife_backend_metal::v3::{MetalV3Engine, V3MetalOrganism};
use flife_core::{CoreError, RunConfig, validate};
use flife_engine::v3_world::V3World;

fn to_metal_orgs(world: &V3World) -> Vec<V3MetalOrganism> {
    world
        .organisms()
        .iter()
        .map(|o| V3MetalOrganism {
            id: o.id.get(),
            lineage: o.lineage.get(),
            generation: o.generation.get(),
            birth_tick: o.birth_tick.get(),
            cooldown_until: o.cooldown_until.get(),
            phase: o.phase,
            held_valid: o.held_valid,
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            recent_energy_delta: o.recent_energy_delta,
            held_raw: o.held_raw,
            recurrent_state: o.recurrent_state,
            affinity: o.genome.affinity,
            epigenetic_kick_dir: o.genome.epigenetic_kick_dir,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

#[test]
fn v3_09_gate_g4_cpu_vs_apple_metal_parity_and_ab_matrix() {
    let toml_str = include_str!("../../../presets/chambers-v3.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse chambers-v3");
    raw.seed = 42;
    raw.world.grid_width = 64;
    raw.world.grid_height = 64;
    raw.world.width = 64.0;
    raw.world.height = 64.0;
    raw.population.initial_count = 512;
    raw.population.maximum_count = 2048;
    let config = validate(raw).expect("validate chambers-v3");

    let mut cpu = V3World::new(config.clone()).expect("init CPU V3World");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = (init_orgs.len() as u64) + 1;

    let mut metal = match MetalV3Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => {
            // Honest plan §18.5 refusal on non-Metal hosts (Linux/CI).
            return;
        }
        Err(e) => panic!("MetalV3Engine failed unexpectedly on Metal host: {e}"),
    };

    eprintln!(
        "[V3-09] Running Gate G4 CPU <-> Metal parity on: {}",
        metal.device_name()
    );
    let mut cpu_last = None;
    for _ in 0..30 {
        cpu_last = Some(cpu.step().expect("CPU step"));
        metal.step_one().expect("Metal step");
    }
    let cpu_rep = cpu_last.expect("30 steps ran");
    let m_sum = metal.read_summary().expect("Metal summary");
    let m_snap = metal.download_snapshot().expect("Metal snapshot");

    assert_eq!(m_snap.tick, 30);
    assert_eq!(m_sum.population, cpu_rep.population);
    assert_eq!(m_snap.organisms.len(), cpu.organisms().len());

    let fe_cpu = cpu_rep.field.energy_total;
    let oe_cpu = cpu_rep.closure.closing().organisms();
    let tot_cpu = fe_cpu + oe_cpu;
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let fe_rel = (fe_cpu - m_sum.field_energy).abs() / fe_cpu.max(1e-12);
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let vort_rel = (cpu_rep.fluid.rms_vorticity - m_sum.rms_vorticity).abs()
        / cpu_rep.fluid.rms_vorticity.max(1e-6);
    let morph_rel = (cpu_rep.total_morphogen_mass - m_sum.total_morphogen_mass).abs()
        / cpu_rep.total_morphogen_mass.max(1e-6);

    eprintln!(
        "[V3-09] Gate G4 CPU vs Metal (30 ticks): pop={}=={} fe_rel={fe_rel:.3e} tot_rel={tot_rel:.3e} vort_rel={vort_rel:.3e} morph_rel={morph_rel:.3e}",
        cpu_rep.population, m_sum.population
    );
    assert!(
        tot_rel < 1e-4,
        "total energy relative diff too high: {tot_rel}"
    );
    assert!(
        fe_rel < 1e-3,
        "field energy relative diff too high: {fe_rel}"
    );
    assert!(
        vort_rel < 1e-2,
        "vorticity relative diff too high: {vort_rel}"
    );
    assert!(
        morph_rel < 1e-2,
        "morphogen mass relative diff too high: {morph_rel}"
    );
}

#[test]
fn v3_09_metal_active_births_deaths_mutations_and_option_b_switches() {
    let toml_str = include_str!("../../../presets/biosphere-v3.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse biosphere-v3");
    raw.seed = 777;
    raw.world.grid_width = 64;
    raw.world.grid_height = 64;
    raw.world.width = 64.0;
    raw.world.height = 64.0;
    raw.population.initial_count = 256;
    raw.population.maximum_count = 2048;
    raw.population.initial_energy = 8.0;
    raw.reproduction.minimum_parent_energy_before_attempt = 6.5;
    raw.reproduction.cooldown_seconds = 0.25;
    raw.costs.basal_energy_per_second = 0.20;
    raw.chemistry.discrimination_threshold = 0.02;
    if let Some(v3) = raw.v3.as_mut() {
        v3.ambient.power_per_area = 1.4;
        v3.morphogens.secretion_cost_per_unit = 0.004;
        // Exercise Option B switches simultaneously: damped fluid, pure-recurrent, cubic EOS, isotropic-bud
        v3.fluid.projection_sweeps = 0;
        v3.control.skip_enabled = false;
        v3.pressure.eos_mode = "cubic".to_owned();
        v3.control.oriented_budding = false;
    }
    let config = validate(raw).expect("validate option-b biosphere-v3");

    let mut cpu = V3World::new(config.clone()).expect("init CPU");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = (init_orgs.len() as u64) + 1;

    let mut metal = match MetalV3Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV3Engine init failed: {e}"),
    };

    let mut cpu_births = 0_u64;
    let mut cpu_last = None;
    for _ in 0..40 {
        let rep = cpu.step().expect("cpu step");
        cpu_births += u64::from(rep.births);
        cpu_last = Some(rep);
        metal.step_one().expect("metal step");
    }
    let cpu_rep = cpu_last.expect("40 steps ran");
    let m_sum = metal.read_summary().expect("metal summary");
    let r_snap = metal
        .download_render_snapshot()
        .expect("metal render snapshot");

    assert!(
        cpu_births > 20,
        "expected active reproduction on CPU, got {cpu_births}"
    );
    assert!(
        m_sum.births_window > 20,
        "expected active reproduction on Metal, got {}",
        m_sum.births_window
    );
    assert_eq!(r_snap.organisms.len() as u32, m_sum.population);
    assert!(m_sum.distinct_lineages > 0);

    let tot_cpu = cpu_rep.field.energy_total + cpu_rep.closure.closing().organisms();
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let pop_rel = (f64::from(cpu_rep.population) - f64::from(m_sum.population)).abs()
        / f64::from(cpu_rep.population.max(1));

    eprintln!(
        "[V3-09] Active births + Option B (40 ticks): cpu_pop={} (births={}) metal_pop={} (births={}) tot_rel={tot_rel:.3e} pop_rel={pop_rel:.3e} lineages={}",
        cpu_rep.population,
        cpu_births,
        m_sum.population,
        m_sum.births_window,
        m_sum.distinct_lineages
    );
    assert!(
        tot_rel < 5e-3,
        "total energy diverged under active births: {tot_rel}"
    );
    assert!(
        pop_rel < 0.05,
        "population diverged under active births: {pop_rel}"
    );
}

#[test]
fn v3_1_metal_matches_cpu_with_weber_fechner_shading_tight_junctions_clonal_fidelity_and_strict_trophics()
 {
    let toml_str = include_str!("../../../presets/biosphere-v3.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse biosphere-v3");
    raw.seed = 2027;
    raw.world.grid_width = 64;
    raw.world.grid_height = 64;
    raw.world.width = 64.0;
    raw.world.height = 64.0;
    raw.population.initial_count = 256;
    raw.population.maximum_count = 2048;
    raw.population.initial_energy = 8.0;
    raw.reproduction.minimum_parent_energy_before_attempt = 6.5;
    raw.reproduction.cooldown_seconds = 0.25;
    raw.costs.basal_energy_per_second = 0.20;
    if let Some(v3) = raw.v3.as_mut() {
        v3.morphogens.sensing_mode = "weber-fechner".to_owned();
        v3.morphogens.secretion_cost_per_unit = 0.004;
        v3.ambient.power_per_area = 1.6;
        v3.ambient.chemical_mode = "uniform-axis".to_owned();
        v3.ambient.chemical_purity = 0.85;
        v3.ambient.canopy_shading = 0.75;
        v3.pressure.tight_junction_kappa = 1.5;
        v3.mutation.genome_mutation_probability = 0.12;
        v3.mutation.chemistry_mutation_probability = 0.04;
        v3.trophics.strict_trophics = true;
        v3.trophics.lysis_enabled = true;
        v3.trophics.lysis_mode = "symplectic".to_owned();
        v3.visual.color_mode = "species".to_owned();
    }
    let config = validate(raw).expect("validate v3.1 config");

    let mut cpu = V3World::new(config.clone()).expect("init CPU");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = (init_orgs.len() as u64) + 1;

    let mut metal = match MetalV3Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV3Engine init failed: {e}"),
    };

    let mut cpu_births = 0_u64;
    let mut cpu_last = None;
    for _ in 0..40 {
        let rep = cpu.step().expect("cpu step");
        cpu_births += u64::from(rep.births);
        cpu_last = Some(rep);
        metal.step_one().expect("metal step");
    }
    let cpu_rep = cpu_last.expect("40 steps ran");
    let m_sum = metal.read_summary().expect("metal summary");

    let tot_cpu = cpu_rep.field.energy_total + cpu_rep.closure.closing().organisms();
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let pop_rel = (f64::from(cpu_rep.population) - f64::from(m_sum.population)).abs()
        / f64::from(cpu_rep.population.max(1));

    eprintln!(
        "[V3.1 Gate G4] All V3.1 features active (40t): cpu_pop={} (births={}) metal_pop={} (births={}) tot_rel={tot_rel:.3e} pop_rel={pop_rel:.3e}",
        cpu_rep.population, cpu_births, m_sum.population, m_sum.births_window
    );
    assert!(tot_rel < 5e-3, "V3.1 total energy diverged: {tot_rel}");
    assert!(pop_rel < 0.05, "V3.1 population diverged: {pop_rel}");

    // Targeted single-organism weight inspection matches full snapshot bit-for-bit without reading field.
    let full = metal.download_snapshot().expect("v3 download_snapshot");
    if let Some(sample) = full.organisms.first() {
        let single = metal
            .inspect_organism_weights(sample.id)
            .expect("v3 inspect_organism_weights")
            .expect("living v3 org must resolve");
        assert_eq!(single.id, sample.id);
        assert_eq!(single.lineage, sample.lineage);
        assert_eq!(single.generation, sample.generation);
        assert_eq!(single.affinity, sample.affinity);
        assert_eq!(single.weights_f16, sample.weights_f16);
    }
    assert!(
        metal
            .inspect_organism_weights(u64::MAX)
            .expect("absent v3 id")
            .is_none()
    );
}
