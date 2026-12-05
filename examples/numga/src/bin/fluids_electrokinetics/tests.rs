//! numga's test of the example, the oracle's numbers (three wavy channels on 6 by 5 vertices,
//! the whole grid of slits, the capillary on 8 by 5; the strip is numbered as numga numbers
//! it, edges included, so everything compares entry by entry), the Newton step's derivative
//! against gax's jets, and the checks of numga's `main`.

use super::electrokinetics::*;
use super::quantities::*;
use super::scenes::*;
use gax::ApproxEq;
use gax::field::{Field, SparseMap};
use gax_numga_examples::fixture::Fixture;
use gax_numga_examples::testing::{close, larger};

/// numga's numbers (`numga_electrokinetics.py`).
fn numga() -> Fixture {
    Fixture::parse(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/numga_electrokinetics.txt"
    )))
}

/// The readings of a point in numga's order, `x y t w v`.
fn readings(p: Point) -> [f64; 5] {
    [x() & p, y() & p, t() & p, w() & p, v() & p].map(|reading| reading.s())
}

/// The four drives of the plane swept through charge and volume, `xt yt xv yv`, and the four
/// fluxes they read: the two directions swept through time and through volume.
fn drives() -> [Drive; 4] {
    [x() ^ t(), y() ^ t(), x() ^ v(), y() ^ v()]
}

fn fluxes() -> [Flux; 4] {
    let [along, across] = directions();
    [
        along & time(),
        across & time(),
        along & volume(),
        across & volume(),
    ]
}

/// Numbers against the oracle's list, each within `tol` times the list's largest (or one).
fn numbers_are(ours: impl IntoIterator<Item = f64>, theirs: &[f64], tol: f64, what: &str) {
    let ours: Vec<f64> = ours.into_iter().collect();
    assert_eq!(ours.len(), theirs.len(), "{what}");
    let scale = theirs.iter().map(|x| x.abs()).fold(1.0, larger);
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(close(*a, *b, tol * scale), "{what} {i}: {a} against {b}");
    }
}

/// One member of a batch of the oracle's: `count` numbers from the `member`-th on.
fn member<'a>(numga: &'a Fixture, key: &str, member: usize, count: usize) -> &'a [f64] {
    &numga.numbers(key)[member * count..(member + 1) * count]
}

fn scalars_are(ours: &Field<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    numbers_are(ours.iter().map(|x| x.s()), theirs, tol, what);
}

/// A field of points against the oracle's readings `x y t w v` of each.
fn points_are(ours: &Field<Point>, theirs: &[f64], tol: f64, what: &str) {
    assert_eq!(5 * ours.len(), theirs.len(), "{what}");
    let scale = theirs.iter().map(|x| x.abs()).fold(1.0, larger);
    for (i, (a, b)) in ours.iter().zip(theirs.as_chunks::<5>().0).enumerate() {
        assert_eq!(readings(a), a.c, "a point's coefficients are its readings");
        assert!(
            a.abs_diff_eq(&Point::from_coeffs(*b), tol * scale),
            "{what} {i}: {a:?} against {b:?}"
        );
    }
}

/// A field of drives against the oracle's pairings of each with the four fluxes.
fn drives_are(ours: &Field<Drive>, theirs: &[f64], tol: f64, what: &str) {
    let fluxes = fluxes();
    let read = ours
        .iter()
        .flat_map(|drive| fluxes.map(|flux| (drive & flux).s()));
    numbers_are(read, theirs, tol, what);
}

/// A vertex form against the oracle's matrix, row after row.
fn form_is(ours: &SparseMap<Scalar>, theirs: &[f64], tol: f64, what: &str) {
    let (rows, columns) = ours.shape();
    let mut dense = vec![0.0; rows * columns];
    for (row, column, cell) in ours.couplings() {
        dense[row * columns + column] += cell.s();
    }
    numbers_are(dense, theirs, tol, what);
}

/// The oracle's lists of indices.
fn indices(numga: &Fixture, key: &str) -> Vec<usize> {
    numga.numbers(key).iter().map(|&i| i as usize).collect()
}

#[test]
fn the_named_elements_are_numgas() {
    let numga = numga();
    let [along, across] = directions();
    let named = [
        (origin(), "origin"),
        (along, "axis"),
        (across, "across"),
        (time(), "time"),
        (volume(), "volume"),
    ];
    for (point, name) in named {
        assert_eq!(readings(point), point.c, "{name}");
        assert_eq!(point.c, numga.numbers(name), "{name}");
    }
    let joined = along & across & unread();
    assert_eq!([joined.s()], numga.numbers("unread_joined"));
    // The four drives read the four fluxes one for one.
    let read = fluxes()
        .into_iter()
        .flat_map(|flux| drives().map(|drive| (drive & flux).s()));
    assert_eq!(read.collect::<Vec<_>>(), numga.numbers("fluxes_by_drives"));
    // A drive's force on a unit of charge at rest and on a unit of volume.
    for (parcel, name) in [(time(), "force_on_charge"), (volume(), "force_on_volume")] {
        let forces = drives().map(|drive| readings(drive.commutator(parcel)));
        assert_eq!(forces.as_flattened(), numga.numbers(name), "{name}");
    }
}

#[test]
fn the_strip_is_numgas() {
    let numga = numga();
    let (strip, _, charges) = channels(6, 5);
    let listed =
        |k: usize| -> Vec<usize> { strip.topology.simplices(k).flatten().copied().collect() };
    assert_eq!(listed(2), indices(&numga, "simplices"));
    assert_eq!(listed(1), indices(&numga, "edges"));
    assert_eq!(strip.topology.interior(0), indices(&numga, "interior"));
    let shifts = strip.seam_shifts.iter().map(|shift| (x() & shift).s());
    numbers_are(shifts, numga.numbers("edge_shifts"), 0.0, "seam shifts");
    for (k, charge) in charges.iter().enumerate() {
        let theirs = member(&numga, "wall_charge", k, 30);
        scalars_are(charge, theirs, 1e-15, "wall charge");
    }
    let (vertices, edges) = strip_placement(&strip);
    points_are(&vertices, numga.numbers("vertices"), 1e-15, "vertices");
    points_are(&edges, numga.numbers("edge_vectors"), 1e-15, "edges");
}

#[test]
fn the_operators_are_numgas() {
    let numga = numga();
    let (strip, _, _) = channels(6, 5);
    let channel = site(strip).channel;
    let faces = channel.areas.len();
    scalars_are(&channel.areas, numga.numbers("areas"), 1e-15, "areas");
    let dual = numga.numbers("dual_areas");
    scalars_are(&channel.dual_areas, dual, 1e-15, "dual areas");
    for (k, gradients) in channel.gradients.iter().enumerate() {
        let [along, across] = directions();
        let read = gradients
            .iter()
            .flat_map(|gradient| [gradient & along, gradient & across].map(|slope| slope.s()));
        let theirs = member(&numga, "gradients", k, 2 * faces);
        numbers_are(read, theirs, 1e-15, "gradients");
    }
    form_is(&channel.outflow, numga.numbers("outflow"), 1e-15, "outflow");
    let circulation = numga.numbers("circulation");
    form_is(&channel.circulation, circulation, 1e-15, "circulation");
}

#[test]
fn the_double_layer_is_numgas() {
    let numga = numga();
    let (strip, _, charges) = channels(6, 5);
    let channel = site(strip).channel;
    for (k, charges) in charges.iter().enumerate() {
        let layer = |steps: usize| double_layer(&channel, charges, &ELECTROLYTE, steps);
        // One Newton step from rest, and the whole iteration.
        let first = member(&numga, "first_step", k, 30);
        scalars_are(&layer(1), first, 1e-14, "first step");
        let potential = layer(N_NEWTON_STEPS);
        let theirs = member(&numga, "potentials", k, 30);
        scalars_are(&potential, theirs, 1e-13, "potentials");
        // The iteration has converged: the Poisson-Boltzmann balance holds in every cell.
        let ions = potential.zip_with(&channel.dual_areas, |p, area| {
            area * ELECTROLYTE.charge(p.s())
        });
        let residual = &(&(&channel.outflow * &potential) - &ions) - charges;
        let largest = residual.iter().map(|r| r.s().abs()).fold(0.0, larger);
        assert!(largest < 1e-12, "{largest}");
    }
}

/// numga writes the Newton step's Jacobian by hand, the outflow and `Σ z² c` on each cell;
/// the port keeps it by hand. Here gax's jets take the derivative of the ions' charge, of
/// which the susceptibility is the negative, and of the whole residual at one cell.
#[test]
fn the_susceptibility_is_the_charges_derivative() {
    use gax::jet::derivative;
    let salts = [
        ELECTROLYTE,
        Electrolyte {
            valences: [2.0, -1.0],
            bulk: [0.2, 0.4],
            ..ELECTROLYTE
        },
    ];
    for electrolyte in salts {
        for potential in [-3.0, -0.4, 0.0, 0.7, 2.5] {
            let (charge, slope) = derivative(|p| electrolyte.charge(p), potential);
            assert_eq!(charge, electrolyte.charge(potential));
            let by_hand = electrolyte.susceptibility(potential);
            assert!(close(-slope, by_hand, 1e-14 * by_hand), "{slope} {by_hand}");
        }
    }
    // The residual of one cell as a function of its own potential: the outflow's diagonal
    // and the cell's susceptibility.
    let (strip, _, charges) = channels(6, 5);
    let channel = site(strip).channel;
    let potential = double_layer(&channel, &charges[0], &ELECTROLYTE, 2);
    for cell in [0, 7, 14, 29] {
        let own = channel.outflow.couplings();
        let own = own.filter(|&(row, column, _)| row == cell && column == cell);
        let stiffness: f64 = own.map(|(_, _, coupling)| coupling.s()).sum();
        let (area, at) = (channel.dual_areas.site(cell).s(), potential.site(cell).s());
        let (_, slope) = derivative(|p| cell_residual(p, stiffness, area), at);
        let by_hand = stiffness + area * ELECTROLYTE.susceptibility(at);
        assert!(close(slope, by_hand, 1e-13 * by_hand), "{slope} {by_hand}");
    }
}

/// The Poisson-Boltzmann residual of one cell in its own potential: the outflow through its
/// own coupling less the ions' charge in it.
fn cell_residual<T: gax::Real>(potential: T, stiffness: f64, area: f64) -> T {
    potential * T::from_f64(stiffness) - ELECTROLYTE.charge(potential) * T::from_f64(area)
}

#[test]
fn the_transport_is_numgas() {
    let numga = numga();
    let flows = channel_flows(6, 5, 2);
    let channel = &flows.site.channel;
    let (vertices, faces) = (30, channel.areas.len());
    for (k, pumped) in flows.channels.iter().enumerate() {
        let theirs = |name: &str, count: usize| member(&numga, name, k, count);
        let Transport {
            stream,
            induced,
            flux,
            velocities,
            field,
        } = &pumped.transport;
        scalars_are(stream, theirs("stream", vertices), 1e-12, "stream");
        scalars_are(induced, theirs("induced", vertices), 1e-12, "induced");
        let read = drives().map(|drive| (drive & *flux).s());
        numbers_are(read, theirs("channel_fluxes", 4), 1e-12, "flux");
        let moving = theirs("velocities", 5 * faces);
        points_are(velocities, moving, 1e-12, "velocities");
        drives_are(field, theirs("field", 4 * faces), 1e-12, "field");
        let conducting = theirs("conductivity", faces);
        scalars_are(&pumped.conductivity, conducting, 1e-13, "conductivity");
        scalars_are(
            &pumped.density,
            theirs("density", vertices),
            1e-13,
            "density",
        );
        let speeds = theirs("speeds", 5 * vertices);
        points_are(&pumped.speeds, speeds, 1e-12, "speeds");
        let driving = theirs("drive_potentials", vertices);
        scalars_are(&pumped.drive_potential, driving, 1e-12, "drive potential");
        scalars_are(&pumped.heat, theirs("heat", vertices), 1e-12, "heat");
        // The two heats apart.
        let liquid = liquid(channel, &pumped.potential, &ELECTROLYTE);
        let (viscous, joule) =
            entropy_production(channel, ELECTROLYTE.viscosity, &liquid, &pumped.transport);
        scalars_are(
            &viscous,
            theirs("viscous_heat", vertices),
            1e-11,
            "viscous heat",
        );
        scalars_are(&joule, theirs("joule_heat", vertices), 1e-12, "Joule heat");
        // What the battery spends over a period is what the flow dissipates.
        let heat_power = pumped.heat.dot(&channel.dual_areas);
        let electric_power = (battery() & *flux).s() * WAVELENGTH;
        numbers_are([heat_power], theirs("heat_power", 1), 1e-12, "heat power");
        numbers_are(
            [electric_power],
            theirs("electric_power", 1),
            1e-12,
            "power",
        );
        for (frame, stripes) in pumped.stripes.iter().enumerate() {
            let theirs = member(&numga, &format!("stripes_{frame}"), k, vertices);
            scalars_are(stripes, theirs, 1e-12, "stripes");
        }
    }
    let [osmotic, electric] = &flows.forces;
    points_are(
        osmotic,
        numga.numbers("osmotic_force"),
        1e-13,
        "osmotic force",
    );
    points_are(
        electric,
        numga.numbers("electric_force"),
        1e-13,
        "electric force",
    );
}

#[test]
fn the_slits_efficiencies_are_numgas() {
    let numga = numga();
    let efficiencies = generator_efficiency(N_ACROSS);
    let theirs = numga.numbers("efficiencies");
    assert_eq!(efficiencies.len(), theirs.len());
    for (i, (ours, theirs)) in efficiencies.iter().zip(theirs).enumerate() {
        assert!(
            close(*ours, *theirs, 1e-9 * theirs),
            "{i}: {ours} against {theirs}"
        );
    }
    // numga's check: the best slit converts 6.4 % of the pump's power.
    let best = efficiencies.iter().copied().fold(0.0, larger);
    assert!(close(best, 0.064, 3e-3), "{best}");
}

#[test]
fn the_capillary_is_numgas() {
    let numga = numga();
    let capillary = capillary_transport(NECK_SWING, 8, 5, 2);
    let channel = &capillary.site.channel;
    let (vertices, faces) = (40, channel.areas.len());
    let density = numga.numbers("capillary_density");
    scalars_are(&capillary.density, density, 1e-13, "density");
    numbers_are(
        capillary.falls,
        numga.numbers("capillary_falls"),
        1e-12,
        "falls",
    );
    for i in 0..2 {
        let theirs = |name: &str, count: usize| member(&numga, name, i, count);
        let flows = theirs("capillary_flows", 5 * vertices);
        points_are(&capillary.flows[i], flows, 1e-12, "flows");
        let potentials = theirs("capillary_potentials", vertices);
        scalars_are(
            &capillary.drive_potentials[i],
            potentials,
            1e-12,
            "potentials",
        );
        let read = fluxes().map(|flux| (capillary.drives[i] & flux).s());
        numbers_are(read, theirs("capillary_drives", 4), 1e-12, "drives");
        let moving = theirs("capillary_velocities", 5 * faces);
        points_are(&capillary.velocities[i], moving, 1e-12, "velocities");
    }
    for (run, dyes) in capillary.dyes.iter().enumerate() {
        for (frame, dye) in dyes.iter().enumerate() {
            let theirs = member(&numga, &format!("dye_{frame}"), run, vertices);
            scalars_are(dye, theirs, 1e-12, "dye");
            let total = dye.dot(&channel.dual_areas);
            let theirs = member(&numga, &format!("dye_total_{frame}"), run, 1);
            numbers_are([total], theirs, 1e-13, "dye total");
        }
    }
}

/// numga's `test_minimal_channel_flows_and_rendering`: on the smallest strip, four stations of
/// three vertices, the double layers, the flows and the heat come out, the heat is the
/// battery's power, the vertices have weight one, and a frame draws.
#[test]
fn minimal_channel_flows_and_rendering() {
    let flows = channel_flows(4, 3, 1);
    let channel = &flows.site.channel;
    for pumped in &flows.channels {
        let heat_power = pumped.heat.dot(&channel.dual_areas);
        let electric_power = (battery() & pumped.transport.flux).s() * WAVELENGTH;
        assert!(
            (heat_power - electric_power).abs() < 1e-10 * electric_power,
            "{heat_power} {electric_power}"
        );
    }
    let weights = flows.site.vertices.iter().map(|vertex| (w() & vertex).s());
    assert!(weights.fold(0.0, |worst, weight| larger(worst, (weight - 1.0).abs())) < 1e-12);
    let shown = super::shown(super::Sizes::smallest());
    gax_numga_examples::app::assert_draws_with(super::draw, &shown, 0.5);
}

/// The checks of numga's `main` on the wavy channels at its size, 64 by 41 vertices: across
/// the first channel the osmotic and the electric force on the liquid at rest cancel to a
/// tenth of the osmotic force's largest; the battery pumps liquid forward where the charge
/// wave is in phase with the width's, backward where it is opposed, and hardly at all a
/// quarter wave apart; and the battery's power is the heat.
#[test]
fn the_charge_waves_phase_sets_the_pumping() {
    let flows = channel_flows(N_STATIONS, N_ACROSS, 1);
    let channel = &flows.site.channel;
    let [osmotic, electric] = &flows.forces;
    let across = |force: Point| (y() & force).s().abs();
    let unbalanced = osmotic.zip_with(electric, |a, b| Scalar::new(across(a + b)));
    let unbalanced = unbalanced.iter().map(|x| x.s()).fold(0.0, larger);
    let largest = osmotic.iter().map(across).fold(0.0, larger);
    assert!(unbalanced < 0.1 * largest, "{unbalanced} {largest}");
    let pumped: Vec<f64> = flows
        .channels
        .iter()
        .map(|channel| (pump() & channel.transport.flux).s())
        .collect();
    assert!(pumped[0] > 0.0 && pumped[2] < 0.0, "{pumped:?}");
    assert!(pumped[1].abs() < 0.05 * pumped[0], "{pumped:?}");
    for pumped in &flows.channels {
        let heat_power = pumped.heat.dot(&channel.dual_areas);
        let electric_power = (battery() & pumped.transport.flux).s() * WAVELENGTH;
        assert!(
            (heat_power - electric_power).abs() < 1e-10 * electric_power,
            "{heat_power} {electric_power}"
        );
    }
}

/// The dye of each of the capillary's four runs, first and last, summed over the dual cells.
fn dye_totals(stations: usize, across: usize) -> Vec<[f64; 2]> {
    let run = capillary_transport(NECK_SWING, stations, across, N_DYE_FRAMES);
    let areas = &run.site.channel.dual_areas;
    let totals = run.dyes.iter();
    totals
        .map(|dyes| [dyes[0].dot(areas), dyes[N_DYE_FRAMES].dot(areas)])
        .collect()
}

/// The last check of numga's `main`: the 300 Crank-Nicolson steps keep each run's dye to
/// 10⁻¹⁰ of it. Here on a quarter of numga's vertices each way (the animation's half takes
/// 4 s); the next test is numga's size.
#[test]
fn the_capillarys_dye_is_kept() {
    for [first, last] in dye_totals(48, 31) {
        assert!((last - first).abs() < 1e-10 * first, "{first} {last}");
    }
}

/// The same at numga's size, 192 by 121 vertices.
#[test]
#[ignore = "37 s: twenty Newton factorizations of 23 232 unknowns and one of the coupled 46 000"]
fn the_capillarys_dye_is_kept_at_numgas_size() {
    for [first, last] in dye_totals(N_CAPILLARY_STATIONS, N_CAPILLARY_ACROSS) {
        assert!((last - first).abs() < 1e-10 * first, "{first} {last}");
    }
}
