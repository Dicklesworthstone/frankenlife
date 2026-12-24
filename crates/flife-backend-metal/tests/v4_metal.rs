//! Gate G4 Cross-Backend Reference CPU <-> Apple Silicon Metal Parity Suite
//! for `field-ecology-v4` multicellular biophysics.

use flife_backend_metal::v4::{MetalV4Engine, V4MetalOrganism};
use flife_core::clock::Tick;
use flife_core::ids::{LineageId, OrganismId};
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
            age_ticks: o.age_ticks,
            cooldown_until: o.cooldown_until.get(),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            base_chem: o.genome.base_chem,
            epigenetic_kick: o.genome.epigenetic_kick,
            hetero_affinity: o.genome.hetero_affinity,
            base_polarity: o.genome.base_polarity,
            base_wedge: o.genome.base_wedge,
            base_adhesion: o.genome.base_adhesion,
            adhesion: o.adhesion,
            contractile: o.contractile,
            shear_crawl: o.shear_crawl,
            armor: o.armor,
            bite: o.bite,
            polarity_strength: o.polarity_strength,
            wedge: o.wedge,
            contact_count: o.contact_count,
            weights_f16: o.genome.weights_f16.clone(),
        })
        .collect()
}

fn from_metal_orgs(orgs: Vec<V4MetalOrganism>) -> Vec<V4Organism> {
    orgs.into_iter()
        .map(|o| V4Organism {
            id: OrganismId::new(o.id),
            lineage: LineageId::new(o.lineage),
            position: o.position,
            velocity: o.velocity,
            heading: o.heading,
            energy: o.energy,
            prev_energy: o.prev_energy,
            age_ticks: o.age_ticks,
            cooldown_until: Tick::new(o.cooldown_until),
            recurrent: o.recurrent,
            expressed_chem: o.expressed_chem,
            adhesion: o.adhesion,
            contractile: o.contractile,
            shear_crawl: o.shear_crawl,
            armor: o.armor,
            bite: o.bite,
            polarity_strength: o.polarity_strength,
            wedge: o.wedge,
            contact_count: o.contact_count,
            genome: V4Genome {
                base_chem: o.base_chem,
                hetero_affinity: o.hetero_affinity,
                base_polarity: o.base_polarity,
                base_wedge: o.base_wedge,
                base_adhesion: o.base_adhesion,
                epigenetic_kick: o.epigenetic_kick,
                weights_f16: o.weights_f16,
            },
        })
        .collect()
}

#[test]
fn v4_gate_g4_cpu_vs_apple_metal_full_multicellular_parity() {
    let toml_str = include_str!("../../../presets/chambers-v4.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse chambers-v4");
    raw.seed = 404;
    raw.world.grid_width = 32;
    raw.world.grid_height = 32;
    raw.world.width = 64.0;
    raw.world.height = 64.0;
    raw.sensors.minimum_scale_world_units = 2.0;
    raw.population.initial_count = 320;
    raw.population.maximum_count = 1536;
    if let Some(v4) = raw.v4.as_mut() {
        v4.ambient.bloom_count = 6;
        v4.ambient.bloom_radius = 8.0;
    }
    let config = validate(raw).expect("validate chambers-v4");

    let mut cpu = V4World::new(config.clone()).expect("init CPU V4World");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().raw_planes().to_vec();
    let next_id = cpu.next_org_id_raw();

    let mut metal = match MetalV4Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV4Engine failed on Metal host: {e}"),
    };

    eprintln!(
        "[V4 Metal G4] Running 25-tick CPU <-> Metal parity on: {}",
        metal.device_name()
    );
    let mut cpu_last = None;
    let mut cpu_gap_sum = 0.0_f64;
    let mut cpu_pred_sum = 0.0_f64;
    for _ in 0..25 {
        let rep = cpu.step().expect("CPU V4 step");
        cpu_gap_sum += rep.gap_energy_flow;
        cpu_pred_sum += rep.predation_energy_flow;
        cpu_last = Some(rep);
        metal.step_one().expect("Metal V4 step");
    }
    let cpu_rep = cpu_last.expect("25 steps ran");
    let m_sum = metal.read_summary().expect("Metal V4 summary");
    let m_snap = metal.download_snapshot().expect("Metal V4 snapshot");
    let r_snap = metal
        .download_render_snapshot()
        .expect("Metal V4 render snapshot");

    assert_eq!(m_snap.tick, 25);
    assert_eq!(m_snap.organisms.len() as u32, m_sum.population);
    assert_eq!(r_snap.organisms.len() as u32, m_sum.population);
    assert!(
        r_snap.organisms.windows(2).all(|w| w[0].id < w[1].id),
        "render snapshot must be strictly sorted by ascending id"
    );

    let fe_cpu = cpu_rep.field_energy;
    let oe_cpu = cpu_rep.organism_energy;
    let tot_cpu = fe_cpu + oe_cpu;
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let fe_rel = (fe_cpu - m_sum.field_energy).abs() / fe_cpu.max(1e-12);
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let pop_rel = (cpu_rep.population as f64 - f64::from(m_sum.population)).abs()
        / (cpu_rep.population.max(1) as f64);
    let contact_diff = (cpu_rep.mean_contacts - m_sum.mean_contacts).abs();
    let epi_diff = (cpu_rep.epigenetic_divergence - m_sum.epigenetic_divergence).abs();
    let adh_diff = (cpu_rep.mean_adhesion - m_sum.mean_adhesion).abs();
    let arm_diff = (cpu_rep.mean_armor - m_sum.mean_armor).abs();
    let bite_diff = (cpu_rep.mean_bite - m_sum.mean_bite).abs();

    eprintln!(
        "[V4 Metal G4] chambers (25t): cpu_pop={} metal_pop={} fe_rel={fe_rel:.3e} tot_rel={tot_rel:.3e} \
         contacts=({:.3},{:.3}) epi_div=({:.4},{:.4}) gap=({:.4},{:.4}) pred=({:.4},{:.4})",
        cpu_rep.population,
        m_sum.population,
        cpu_rep.mean_contacts,
        m_sum.mean_contacts,
        cpu_rep.epigenetic_divergence,
        m_sum.epigenetic_divergence,
        cpu_gap_sum,
        m_sum.gap_energy_flow_window,
        cpu_pred_sum,
        m_sum.predation_energy_flow_window,
    );

    assert!(pop_rel <= 0.02, "population rel diff too high: {pop_rel}");
    assert!(tot_rel < 2e-3, "total energy rel diff too high: {tot_rel}");
    assert!(fe_rel < 2e-3, "field energy rel diff too high: {fe_rel}");
    assert!(
        contact_diff < 0.05,
        "mean_contacts diff too high: {contact_diff}"
    );
    assert!(
        epi_diff < 5e-3,
        "epigenetic_divergence diff too high: {epi_diff}"
    );
    assert!(adh_diff < 5e-3 && arm_diff < 5e-3 && bite_diff < 5e-3);

    // Verify Metal -> Checkpoint v6 -> CPU resume closes INV-03 cleanly!
    cpu.field_mut()
        .raw_planes_mut()
        .copy_from_slice(&m_snap.field);
    cpu.replace_state(
        Tick::new(m_snap.tick),
        m_snap.next_organism_id,
        from_metal_orgs(m_snap.organisms),
    )
    .expect("hydrate CPU V4World from Metal snapshot");
    let ckpt = cpu.encode_checkpoint_v6();
    let mut resumed = V4World::decode_checkpoint_v6(&ckpt).expect("decode Metal->v6 checkpoint");
    let rep_after = resumed.step().expect("CPU step after Metal handoff");
    assert!(
        rep_after.ledger_residual < 1e-3,
        "INV-03 residual after Metal->CPU handoff too large: {}",
        rep_after.ledger_residual
    );
}

#[test]
fn v4_gate_g4_active_mitosis_gap_predation_and_ablation_parity() {
    let toml_str = include_str!("../../../presets/predation-rings-v4.toml");
    let mut raw = RunConfig::from_toml(toml_str).expect("parse predation-rings-v4");
    raw.seed = 777;
    raw.world.grid_width = 32;
    raw.world.grid_height = 32;
    raw.world.width = 48.0;
    raw.world.height = 48.0;
    raw.sensors.minimum_scale_world_units = 1.5;
    raw.population.initial_count = 300;
    raw.population.maximum_count = 1536;
    raw.population.initial_energy = 7.5;
    raw.reproduction.minimum_parent_energy_before_attempt = 5.5;
    raw.reproduction.cooldown_seconds = 0.25;
    if let Some(v4) = raw.v4.as_mut() {
        v4.ambient.bloom_count = 4;
        v4.ambient.bloom_radius = 7.0;
    }
    let config = validate(raw).expect("validate predation-rings-v4");

    let mut cpu = V4World::new(config.clone()).expect("init CPU");
    let init_orgs = to_metal_orgs(&cpu);
    let init_field = cpu.field().raw_planes().to_vec();
    let next_id = cpu.next_org_id_raw();

    let mut metal = match MetalV4Engine::new(config, 0, next_id, &init_field, &init_orgs) {
        Ok(m) => m,
        Err(CoreError::MissingCapability { .. }) => return,
        Err(e) => panic!("MetalV4Engine init failed: {e}"),
    };

    let mut cpu_births = 0_u64;
    let mut cpu_last = None;
    for _ in 0..30 {
        let rep = cpu.step().expect("cpu step");
        cpu_births += rep.births;
        cpu_last = Some(rep);
        metal.step_one().expect("metal step");
    }
    let cpu_rep = cpu_last.expect("30 steps ran");
    let m_sum = metal.read_summary().expect("metal summary");

    assert!(
        cpu_births > 10,
        "expected active births on CPU, got {cpu_births}"
    );
    assert!(
        m_sum.births_window > 10,
        "expected active births on Metal, got {}",
        m_sum.births_window
    );
    let tot_cpu = cpu_rep.field_energy + cpu_rep.organism_energy;
    let tot_m = m_sum.field_energy + m_sum.organism_energy;
    let tot_rel = (tot_cpu - tot_m).abs() / tot_cpu.max(1e-12);
    let pop_rel = (cpu_rep.population as f64 - f64::from(m_sum.population)).abs()
        / (cpu_rep.population.max(1) as f64);
    eprintln!(
        "[V4 Metal G4] mitosis+predation (30t): cpu_pop={} (births={}) metal_pop={} (births={}) tot_rel={tot_rel:.3e} pop_rel={pop_rel:.3e}",
        cpu_rep.population, cpu_births, m_sum.population, m_sum.births_window
    );
    assert!(
        tot_rel < 5e-3,
        "total energy diverged during active mitosis: {tot_rel}"
    );
    assert!(
        pop_rel < 0.05,
        "population diverged during active mitosis: {pop_rel}"
    );

    // Targeted single-organism weight inspection matches full snapshot bit-for-bit without reading field.
    let full = metal.download_snapshot().expect("v4 download_snapshot");
    if let Some(sample) = full.organisms.first() {
        let single = metal
            .inspect_organism_weights(sample.id)
            .expect("v4 inspect_organism_weights")
            .expect("living v4 org must resolve");
        assert_eq!(single.id, sample.id);
        assert_eq!(single.lineage, sample.lineage);
        assert_eq!(single.base_chem, sample.base_chem);
        assert_eq!(single.weights_f16, sample.weights_f16);
    }
    assert!(
        metal
            .inspect_organism_weights(u64::MAX)
            .expect("absent v4 id")
            .is_none()
    );
}
