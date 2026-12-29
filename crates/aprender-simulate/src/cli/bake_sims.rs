//! Maps `apr sim bake --sim <name>` to a real simulation. An unknown name is refused, never baked
//! under a label it did not earn.
use crate::orbit::bake::{OrbitBake, OrbitBakeIntegrator};
use crate::orbit::render::RenderCommand;
use crate::orbit::scenarios::{KeplerConfig, LagrangeConfig, NBodyConfig, ScenarioType};
use crate::scenarios::bouncing_balls::{BouncingBallsConfig, BouncingBallsState};
use crate::scenarios::pendulum::PendulumConfig;
use aprender_simbake::blob::sha256_hex;
use aprender_simbake::repro::BakeCliRequest;
use aprender_simbake::runner::{run_bake_cli_request, run_bake_with, BakeCliOutcome};
use aprender_simbake::{Bakeable, Body, Refusal};

/// Every name `--sim` accepts.
pub(super) const NAMES: [&str; 6] = [
    "orbit",
    "kepler",
    "nbody",
    "lagrange-l4",
    "pendulum",
    "bouncing-balls",
];

const FOV: (&str, f64) = ("perspective", 45.0);
/// Orbits play one Julian year in ten seconds.
const ORBIT_TIME_SCALE: f64 = 365.25 * 86_400.0 / 10.0;

fn refuse<T>(rule: &'static str, detail: String) -> Result<T, Refusal> {
    Err(Refusal { rule, detail })
}

/// Bakes the simulation that `req.sim_id` names.
pub(super) fn run(req: &BakeCliRequest) -> Result<BakeCliOutcome, Refusal> {
    let frame_s = f64::from(req.fps_den) / f64::from(req.fps_num);
    let orbit = |scenario: ScenarioType| {
        let k = 8;
        let dt = ORBIT_TIME_SCALE * frame_s / f64::from(k);
        run_bake_with(req, k, FOV, || {
            OrbitBake::new(&scenario, OrbitBakeIntegrator::YoshidaFixed, dt, None)
                .or_else(|e| refuse("R6", e.to_string()))
        })
    };
    match req.sim_id.as_str() {
        "orbit" => run_bake_cli_request(req),
        "kepler" => orbit(ScenarioType::Kepler(KeplerConfig::earth_sun())),
        "nbody" => orbit(ScenarioType::NBody(NBodyConfig::inner_solar_system())),
        "lagrange-l4" => orbit(ScenarioType::Lagrange(LagrangeConfig::sun_earth_l4())),
        "pendulum" => run_bake_with(req, 16, FOV, || {
            Ok(PendulumBake::new(PendulumConfig::default(), frame_s / 16.0))
        }),
        "bouncing-balls" => {
            run_bake_with(req, 4, FOV, || Ok(BallsBake::new(req.seed, frame_s / 4.0)))
        }
        other => refuse(
            "SB-CLI",
            format!(
                "unknown sim '{other}'; expected one of: {}",
                NAMES.join(", ")
            ),
        ),
    }
}

fn identity(model: &str, seed: String, params: &str, units: &str) -> [String; 6] {
    let code = concat!("aprender-simulate:", env!("CARGO_PKG_VERSION"));
    [
        "aprender-simulate".into(),
        sha256_hex(code.as_bytes()),
        model.into(),
        seed,
        sha256_hex(params.as_bytes()),
        units.into(),
    ]
}

/// Undamped pendulum, integrated in its angle (kick-drift-kick), so the rod cannot stretch.
/// `PendulumForceField` has no tension term, and its bob leaves the circle.
struct PendulumBake {
    cfg: PendulumConfig,
    theta: f64,
    omega: f64,
    dt: f64,
}

impl PendulumBake {
    fn new(cfg: PendulumConfig, dt: f64) -> Self {
        let (theta, omega) = (cfg.initial_angle, cfg.initial_angular_velocity);
        Self {
            cfg,
            theta,
            omega,
            dt,
        }
    }
    fn accel(&self) -> f64 {
        -self.cfg.g / self.cfg.length * self.theta.sin()
    }
}

impl Bakeable for PendulumBake {
    fn dt(&self) -> f64 {
        self.dt
    }
    fn step(&mut self) -> Result<(), String> {
        if self.cfg.damping != 0.0 {
            return Err("a damped pendulum is not supported".into());
        }
        self.omega += self.accel() * self.dt / 2.0;
        self.theta += self.omega * self.dt;
        self.omega += self.accel() * self.dt / 2.0;
        Ok(())
    }
    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let (s, c) = self.theta.sin_cos();
        let l = self.cfg.length;
        let bob = [l * s, -l * c, 0.0];
        (
            [0.0, -0.5 * l, 2.5 * l],
            [0.0, 0.0, 0.0, 1.0],
            vec![
                (
                    "pivot".into(),
                    "sphere",
                    [0.0; 3],
                    0.03,
                    [0.6, 0.6, 0.65, 1.0],
                ),
                ("bob".into(), "sphere", bob, 0.1, [1.0, 0.6, 0.0, 1.0]),
            ],
        )
    }
    fn identity(&self) -> [String; 6] {
        let params = format!("{:?};dt={:.17e}", self.cfg, self.dt);
        identity("pendulum", "none".into(), &params, "m")
    }
}

/// Bouncing balls at 100 px to the unit, turned to +y up.
struct BallsBake {
    state: BouncingBallsState,
    seed: u64,
    dt: f64,
}

impl BallsBake {
    const PX: f64 = 100.0;
    fn new(seed: u64, dt: f64) -> Self {
        Self {
            state: BouncingBallsState::new(BouncingBallsConfig::default(), seed),
            seed,
            dt,
        }
    }
}

impl Bakeable for BallsBake {
    fn dt(&self) -> f64 {
        self.dt
    }
    fn step(&mut self) -> Result<(), String> {
        self.state.step(self.dt);
        Ok(())
    }
    fn snapshot(&self) -> ([f64; 3], [f64; 4], Vec<Body>) {
        let (w, h) = (self.state.config.width, self.state.config.height);
        let circles = self.state.render().into_iter().filter_map(|c| match c {
            RenderCommand::DrawCircle {
                x,
                y,
                radius,
                color,
                ..
            } => Some((x, y, radius, color)),
            _ => None,
        });
        let bodies = circles
            .enumerate()
            .map(|(i, (x, y, r, c))| {
                let rgba = [c.r, c.g, c.b, c.a].map(|v| f64::from(v) / 255.0);
                let pos = [x / Self::PX, (h - y) / Self::PX, 0.0];
                (format!("ball_{i}"), "sphere", pos, r / Self::PX, rgba)
            })
            .collect();
        let eye = [w / 2.0 / Self::PX, h / 2.0 / Self::PX, 14.0];
        (eye, [0.0, 0.0, 0.0, 1.0], bodies)
    }
    fn identity(&self) -> [String; 6] {
        let params = format!("{:?};dt={:.17e}", self.state.config, self.dt);
        identity("bouncing-balls", self.seed.to_string(), &params, "100px")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aprender_simbake::SimProject;

    fn bake(sim: &str, seed: u64, frames: u64) -> Result<SimProject, Refusal> {
        let req = BakeCliRequest {
            sim_id: sim.into(),
            seed,
            fps_num: 24,
            fps_den: 1,
            frames,
            repro: true,
            tape_sha256: None,
        };
        run(&req).map(|o| o.project)
    }
    /// Motion alone, without header text such as the name or the seed.
    fn motion(p: &SimProject) -> Vec<Vec<f64>> {
        p.entities.iter().flat_map(|e| e.channels.clone()).collect()
    }
    fn xyz(p: &SimProject, id: &str, f: usize) -> [f64; 3] {
        let e = p.entities.iter().find(|e| e.id == id).expect("entity");
        [e.channels[0][f], e.channels[1][f], e.channels[2][f]]
    }

    #[test]
    fn unknown_sim_is_refused() {
        for name in ["banana", "Kepler", "hohmann", "orbit "] {
            assert_eq!(bake(name, 1, 4).expect_err(name).rule, "SB-CLI");
        }
    }

    #[test]
    fn every_name_bakes_its_own_motion() {
        let all: Vec<_> = NAMES
            .iter()
            .map(|n| motion(&bake(n, 1, 12).expect(n)))
            .collect();
        for i in 0..all.len() {
            for j in 0..i {
                assert_ne!(all[i], all[j], "{} and {}", NAMES[i], NAMES[j]);
            }
        }
    }

    #[test]
    fn a_declared_seed_moves_the_bodies_and_an_unseeded_sim_says_none() {
        for name in NAMES {
            let (a, b) = (
                bake(name, 1, 12).expect(name),
                bake(name, 2, 12).expect(name),
            );
            let seeded = a.meta["seed"] != "none";
            assert_eq!(motion(&a) != motion(&b), seeded, "{name}");
        }
    }

    /// Ten seconds is one Julian year, so the Earth closes its orbit.
    #[test]
    fn kepler_closes_its_orbit_in_one_year() {
        let p = bake("kepler", 0, 241).expect("kepler");
        let rel = |f| {
            let (s, e) = (xyz(&p, "body_0", f), xyz(&p, "body_1", f));
            [e[0] - s[0], e[1] - s[1], e[2] - s[2]]
        };
        let gap = |f| {
            let (a, b) = (rel(0), rel(f));
            ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
        };
        assert!(gap(240) < 2e-3, "gap after a year: {} AU", gap(240));
        assert!(gap(120) > 1.9, "half a year away: {} AU", gap(120));
    }

    /// Quarter period from the exact large-angle formula, `T = 2 pi sqrt(L/g) / agm(1, cos(a/2))`.
    #[test]
    fn pendulum_keeps_its_rod_and_its_exact_period() {
        let cfg = PendulumConfig::default();
        let (mut a, mut g) = (1.0_f64, (cfg.initial_angle / 2.0).cos());
        for _ in 0..8 {
            (a, g) = ((a + g) / 2.0, (a * g).sqrt());
        }
        let quarter = cfg.small_angle_period() / a / 4.0;
        let p = bake("pendulum", 0, 48).expect("pendulum");
        for f in 0..48 {
            let [x, y, _] = xyz(&p, "bob", f);
            assert!((x.hypot(y) - cfg.length).abs() < 1e-12, "rod at frame {f}");
        }
        let angle = |f| {
            let [x, y, _] = xyz(&p, "bob", f);
            x.atan2(-y)
        };
        let f = (1..48)
            .find(|f| angle(*f) < 0.0)
            .expect("crosses the bottom");
        let t = ((f - 1) as f64 + angle(f - 1) / (angle(f - 1) - angle(f))) / 24.0;
        assert!((t - quarter).abs() < 1e-3, "{t} s against {quarter} s");
    }

    #[test]
    fn balls_stay_inside_the_box() {
        let p = bake("bouncing-balls", 7, 240).expect("balls");
        for e in &p.entities {
            for f in 0..240 {
                let ([x, y, _], r) = (xyz(&p, &e.id, f), e.channels[7][f]);
                // A ball-ball push can cross a wall for one step, so allow one radius.
                assert!(
                    x > 0.0 && x < 19.2 && y > 0.0 && y < 10.8,
                    "{} {f} {r}",
                    e.id
                );
            }
        }
    }
}
