//! Gate G4 Cross-Backend Reference CPU <-> Apple Silicon Metal Parity & Modular
//! Option A/B Verification Suite for `field-ecology-v4` (`V4-06`).

use flife_backend_metal::v4::{MetalV4Engine, V4MetalOrganism};
use flife_core::clock::Tick;
use flife_core::ids::{Generation, LineageId, OrganismId};
use flife_core::{CoreError, RunConfig, validate};
use flife_engine::v4_world::{V4Organism, V4World};
use flife_genome::v4_mutation::V4Genome;

fn to_metal_orgs(world: &V4World) -> Vec<V4MetalOrganism> {
    world
        .organisms()
        .iter()
        .map(|o| V4MetalOrganism {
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
            affinity_base: o.genome.affinity_base,
            expressed_affinity: o.expressed_affinity,
            epigenetic_kick_dir: o.genome.epigenetic_kick_dir,
            prev_anchor: o.prev_anchor,
            prev_immunity: o.prev_immunity,
            prev_tj: o.prev_tj,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

#[test]
fn v4_06_gate_g4_cpu_vs_apple_metal_full_option_a_parity() {
    let toml_str = include_str!("../../../presets/chambers-v4.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse chambers-v4");
    raw.seed = 404;
    raw.world.grid_width = 48;
    raw.world.grid_height = 48;
    raw.world.width = 48.0;
    raw.world.height = 48.0;
    raw.population.initial_count = 384;
    raw.population.maximum_count = 1536;
    raw.controller.hidden_widths = vec![32, 24];
    let config = validate(raw).expect("validate chambers-v4");

    let mut cpu = V4World::new(config.clone()).expect("init CPU V4World");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = cpu.next_organism_id_value();

    let mut metal = match MetalV4Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV4Engine failed on Metal host: {e}"),
    };

    eprintln!(
        "[V4-06] Running Gate G4 Option A CPU <-> Metal parity on: {}",
        metal.device_name()
    );
    let mut cpu_last = None;
    for _ in 0..25 {
        cpu_last = Some(cpu.step().expect("CPU V4 step"));
        metal.step_one().expect("Metal V4 step");
    }
    let cpu_rep = cpu_last.expect("25 steps ran");
    let m_sum = metal.read_summary().expect("Metal V4 summary");
    let m_snap = metal.download_snapshot().expect("Metal V4 snapshot");

    assert_eq!(m_snap.tick, 25);
    assert_eq!(m_sum.population, cpu_rep.population);
    assert_eq!(m_snap.organisms.len(), cpu.organisms().len());

    let fe_cpu = cpu_rep.field.energy_total;
    let oe_cpu = cpu_rep.closure.closing().organisms();
    let tot_cpu = fe_cpu + oe_cpu;
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let fe_rel = (fe_cpu - m_sum.field_energy).abs() / fe_cpu.max(1e-12);
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let morph_rel = (cpu_rep.total_morphogen_mass - m_sum.total_morphogen_mass).abs()
        / cpu_rep.total_morphogen_mass.max(1e-5);
    let prot_rel = (cpu_rep.total_protease_mass - m_sum.total_protease_mass).abs()
        / cpu_rep.total_protease_mass.max(1e-5);
    let epi_div_diff =
        (cpu_rep.epigenetic_chemistry_divergence - m_sum.epigenetic_chemistry_divergence).abs();
    let anc_diff = (cpu_rep.mean_anchor - m_sum.mean_anchor).abs();
    let imm_diff = (cpu_rep.mean_immunity - m_sum.mean_immunity).abs();
    let tj_diff = (cpu_rep.mean_tight_junction - m_sum.mean_tight_junction).abs();

    eprintln!(
        "[V4-06] Option A (25t): pop={}=={} fe_rel={fe_rel:.3e} tot_rel={tot_rel:.3e} \
         morph_rel={morph_rel:.3e} prot_rel={prot_rel:.3e} epi_div_diff={epi_div_diff:.3e} \
         anc_diff={anc_diff:.3e} imm_diff={imm_diff:.3e} tj_diff={tj_diff:.3e}",
        cpu_rep.population, m_sum.population
    );
    assert!(tot_rel < 2e-4, "total energy rel diff too high: {tot_rel}");
    assert!(fe_rel < 1e-3, "field energy rel diff too high: {fe_rel}");
    assert!(morph_rel < 1e-2, "morphogen mass rel diff too high: {morph_rel}");
    assert!(prot_rel < 1e-2, "protease mass rel diff too high: {prot_rel}");
    assert!(epi_div_diff < 5e-3, "epigenetic chemistry divergence diff: {epi_div_diff}");
    assert!(anc_diff < 5e-3 && imm_diff < 5e-3 && tj_diff < 5e-3);

    // Verify Metal -> Checkpoint v5 -> Reference CPU resume closes INV-03 cleanly!
    let shape = cpu.brain_shape();
    let restored_orgs: Vec<V4Organism> = m_snap
        .organisms
        .into_iter()
        .map(|o| V4Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
            generation: Generation::new(o.generation),
            birth_tick: Tick::new(o.birth_tick),
            cooldown_until: Tick::new(o.cooldown_until),
            phase: o.phase,
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            recent_energy_delta: o.recent_energy_delta,
            held_raw: o.held_raw,
            held_valid: o.held_valid,
            recurrent_state: o.recurrent_state,
            expressed_affinity: o.expressed_affinity,
            prev_anchor: o.prev_anchor,
            prev_immunity: o.prev_immunity,
            prev_tj: o.prev_tj,
            genome: V4Genome {
                shape,
                weights_f16: o.weights_f16,
                affinity_base: o.affinity_base,
                epigenetic_kick_dir: o.epigenetic_kick_dir,
            },
        })
        .collect();
    cpu.restore_from_backend_snapshot(m_snap.tick, m_snap.next_organism_id, &m_snap.field, restored_orgs)
        .expect("restore Metal snapshot into CPU V4World");
    let ckpt = cpu.encode_checkpoint_v5();
    let mut resumed = V4World::decode_checkpoint_v5(&ckpt).expect("decode Metal->v5 checkpoint");
    let rep_after = resumed.step().expect("CPU step after Metal handoff");
    assert!(
        rep_after.closure.residual().abs() < 1e-4,
        "INV-03 residual after Metal->CPU handoff too large: {}",
        rep_after.closure.residual()
    );
}

#[test]
fn v4_06_gate_g4_active_births_hard_core_and_option_b_matrix() {
    let toml_str = include_str!("../../../presets/genesis-v4.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse genesis-v4");
    raw.seed = 909;
    raw.world.grid_width = 48;
    raw.world.grid_height = 48;
    raw.world.width = 48.0;
    raw.world.height = 48.0;
    raw.population.initial_count = 256;
    raw.population.maximum_count = 1536;
    raw.population.initial_energy = 8.0;
    raw.reproduction.minimum_parent_energy_before_attempt = 6.5;
    raw.reproduction.cooldown_seconds = 0.25;
    raw.costs.basal_energy_per_second = 0.20;
    raw.controller.hidden_widths = vec![16, 16];
    if let Some(v4) = raw.v4.as_mut() {
        v4.ambient.power_per_area = 1.6;
        v4.retina.mode = "pinhole".to_owned();
        v4.mechanics.mode = "inertial".to_owned();
        v4.sterics.mode = "hard-core".to_owned();
        v4.morphogens.sculpt_mode = "secrete-only".to_owned();
        v4.trophics.lytic_release_fraction = 0.0;
        v4.trophics.protease_enabled = false;
        v4.epigenetics.metabolic_differentiation = false;
        v4.epigenetics.oriented_budding = false;
    }
    let config = validate(raw).expect("validate Option B v4 config");

    let mut cpu = V4World::new(config.clone()).expect("init CPU");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = cpu.next_organism_id_value();

    let mut metal = match MetalV4Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV4Engine Option B init failed: {e}"),
    };

    let mut cpu_births = 0_u64;
    let mut cpu_last = None;
    for _ in 0..35 {
        let rep = cpu.step().expect("cpu step");
        cpu_births += u64::from(rep.births);
        cpu_last = Some(rep);
        metal.step_one().expect("metal step");
    }
    let cpu_rep = cpu_last.expect("35 steps ran");
    let m_sum = metal.read_summary().expect("metal summary");
    let r_snap = metal.download_render_snapshot().expect("metal render snapshot");

    assert!(cpu_births > 15, "expected active births on CPU, got {cpu_births}");
    assert!(m_sum.births_window > 15, "expected active births on Metal, got {}", m_sum.births_window);
    assert_eq!(r_snap.organisms.len() as u32, m_sum.population);
    assert!(
        r_snap.organisms.windows(2).all(|w| w[0].id < w[1].id),
        "Metal render snapshot must return organisms strictly sorted by ascending id"
    );
    assert!(
        m_sum.epigenetic_chemistry_divergence < 1e-5,
        "Option B static epigenetics must keep a_eff == a_base, got {}",
        m_sum.epigenetic_chemistry_divergence
    );
    assert!(
        m_sum.total_protease_mass == 0.0,
        "Option B protease=off must keep protease plane strictly zero"
    );

    let tot_cpu = cpu_rep.field.energy_total + cpu_rep.closure.closing().organisms();
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let pop_rel = (f64::from(cpu_rep.population) - f64::from(m_sum.population)).abs()
        / f64::from(cpu_rep.population.max(1));
    eprintln!(
        "[V4-06] Option B + hard-core + active births (35t): cpu_pop={} (births={}) metal_pop={} (births={}) tot_rel={tot_rel:.3e} pop_rel={pop_rel:.3e}",
        cpu_rep.population, cpu_births, m_sum.population, m_sum.births_window
    );
    assert!(tot_rel < 5e-3, "Option B total energy diverged: {tot_rel}");
    assert!(pop_rel < 0.05, "Option B population diverged: {pop_rel}");
}

#[test]
fn v4_drifting_solar_blooms_conserve_power_and_match_cpu_metal_gate_g4() {
    let toml_str = include_str!("../../../presets/blooms-v4.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse blooms-v4");
    raw.seed = 1234;
    raw.world.grid_width = 48;
    raw.world.grid_height = 48;
    raw.world.width = 48.0;
    raw.world.height = 48.0;
    raw.population.initial_count = 256;
    raw.population.maximum_count = 1024;
    raw.controller.hidden_widths = vec![16, 16];
    if let Some(v4) = raw.v4.as_mut() {
        v4.ambient.bloom_count = 4;
        v4.ambient.bloom_radius = 6.5;
        v4.ambient.bloom_speed = 1.2;
        v4.ambient.bloom_background_fraction = 0.06;
    }
    let config = validate(raw).expect("validate blooms-v4");

    let mut cpu = V4World::new(config.clone()).expect("init CPU blooms");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().as_slice().to_vec();
    let next_id = cpu.next_organism_id_value();

    let mut metal = match MetalV4Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV4Engine blooms init failed: {e}"),
    };

    let mut cpu_last = None;
    for _ in 0..25 {
        let rep = cpu.step().expect("cpu bloom step");
        assert!(
            rep.closure.residual().abs() < 1e-4,
            "INV-03 residual with blooms too high: {}",
            rep.closure.residual()
        );
        cpu_last = Some(rep);
        metal.step_one().expect("metal bloom step");
    }
    let cpu_rep = cpu_last.expect("25 steps ran");
    let m_sum = metal.read_summary().expect("metal bloom summary");
    let fe_rel = (cpu_rep.field.energy_total - m_sum.field_energy).abs()
        / cpu_rep.field.energy_total.max(1e-12);
    let tot_cpu = cpu_rep.field.energy_total + cpu_rep.closure.closing().organisms();
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    eprintln!(
        "[V4 Blooms Gate G4] (25t): pop={}=={} fe_rel={fe_rel:.3e} tot_rel={tot_rel:.3e}",
        cpu_rep.population, m_sum.population
    );
    assert_eq!(cpu_rep.population, m_sum.population);
    assert!(fe_rel < 5e-4, "blooms field energy diverged: {fe_rel}");
    assert!(tot_rel < 2e-4, "blooms total energy diverged: {tot_rel}");
}
