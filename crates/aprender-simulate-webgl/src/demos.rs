//! 4 deterministic demo engines: Queueing (Little's Law), TSP GRASP+2-opt, Monte Carlo Pi, SIR RK4.

/// Deterministic 64-bit SplitMix64 PRNG.
#[derive(Debug, Clone, Default)]
pub struct SplitMix64(u64);
impl SplitMix64 {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn exp_sample(rng: &mut SplitMix64, rate: f64) -> f64 {
    -rng.next_f64().max(1e-15).ln() / rate
}

/// Discrete-event M/M/1 & M/M/c queue (`L = lambda * W`).
#[derive(Debug, Clone, Default)]
pub struct QueueingDemo {
    pub arrivals: u64,
    pub departures: u64,
    pub queue_len: usize,
    st: [f64; 5],
    rng: SplitMix64,
    slots: Vec<f64>,
}
impl QueueingDemo {
    #[must_use]
    pub fn new(seed: u64, servers: usize, arr_rate: f64, svc_rate: f64) -> Self {
        let (mut q, a, s) = (Self::default(), arr_rate.max(1e-9), svc_rate.max(1e-9));
        (q.rng, q.slots) = (SplitMix64::new(seed), vec![f64::INFINITY; servers.max(1)]);
        q.st = [a, s, exp_sample(&mut q.rng, a), 0.0, 0.0];
        q
    }
    fn advance_one_event(&mut self, dep: f64, ev: f64) {
        if self.st[2] <= dep {
            self.arrivals += 1;
            self.st[2] = ev + exp_sample(&mut self.rng, self.st[0]);
            if let Some(i) = self.slots.iter().position(|t| !t.is_finite()) {
                self.slots[i] = ev + exp_sample(&mut self.rng, self.st[1]);
            } else {
                self.queue_len += 1;
            }
        } else if let Some(i) = self.slots.iter().position(|t| t.to_bits() == dep.to_bits()) {
            self.departures += 1;
            self.slots[i] = if self.queue_len > 0 {
                self.queue_len -= 1;
                ev + exp_sample(&mut self.rng, self.st[1])
            } else {
                f64::INFINITY
            };
        }
    }
    fn step_until(&mut self, end: f64) -> bool {
        if !self.st[4].is_finite() || self.st[4] >= end {
            return false;
        }
        let dep = self.slots.iter().copied().fold(f64::INFINITY, f64::min);
        let ev = self.st[2].min(dep).min(end);
        let busy = self.slots.iter().filter(|t| t.is_finite()).count();
        self.st[3] += (self.queue_len + busy) as f64 * (ev - self.st[4]);
        self.st[4] = ev;
        if self.st[2].min(dep) > end {
            return false;
        }
        self.advance_one_event(dep, ev);
        true
    }
    pub fn step(&mut self, dt: f64) {
        if dt.is_finite() && dt > 0.0 {
            let end = self.st[4] + dt;
            let _ = (0..1_000_000).find(|_| !self.step_until(end));
        }
    }
    #[must_use]
    pub fn metrics(&self) -> (f64, f64, f64) {
        let (t, a) = (self.st[4].max(1e-12), self.arrivals.max(1) as f64);
        (self.st[3] / t, self.arrivals as f64 / t, self.st[3] / a)
    }
}

fn d2(c: &[[f64; 2]], a: usize, b: usize) -> f64 {
    (c[a][0] - c[b][0]).hypot(c[a][1] - c[b][1])
}
/// Deterministic TSP GRASP + 2-opt optimizer.
#[derive(Debug, Clone, Default)]
pub struct TspGraspDemo {
    pub cities: Vec<[f64; 2]>,
    pub tour: Vec<usize>,
    pub improvements: u64,
}
impl TspGraspDemo {
    #[must_use]
    pub fn new(seed: u64, n_cities: usize) -> Self {
        let (mut rng, n) = (SplitMix64::new(seed), n_cities.max(4));
        let cities: Vec<_> = (0..n).map(|_| [rng.next_f64(), rng.next_f64()]).collect();
        let (mut tour, mut rem) = (vec![0], (1..n).collect::<Vec<_>>());
        for _ in 1..n {
            let c = tour[tour.len() - 1];
            rem.sort_by(|&a, &b| d2(&cities, c, a).total_cmp(&d2(&cities, c, b)));
            tour.push(rem.remove((rng.next_u64() as usize) % rem.len().min(3)));
        }
        Self {
            cities,
            tour,
            improvements: 0,
        }
    }
    #[must_use]
    pub fn tour_length(&self) -> f64 {
        let (c, t, n) = (&self.cities, &self.tour, self.tour.len());
        (0..n).map(|i| d2(c, t[i], t[(i + 1) % n])).sum()
    }
    fn try_swap(&self, i: usize, j: usize) -> bool {
        let (n, t, c) = (self.tour.len(), &self.tour, &self.cities);
        let d = |u: usize, v: usize| d2(c, t[u], t[v]);
        let gain = d(i, i + 1) + d(j, (j + 1) % n) - d(i, j) - d(i + 1, (j + 1) % n);
        (i > 0 || j < n - 1) && gain > 1e-12
    }
    pub fn step(&mut self) -> bool {
        let n = self.tour.len();
        if n < 4 || self.cities.len() < n {
            return false;
        }
        (0..n - 1)
            .find_map(|i| (i + 2..n).find(|&j| self.try_swap(i, j)).map(|j| (i, j)))
            .is_some_and(|(i, j)| {
                self.tour[i + 1..=j].reverse();
                self.improvements += 1;
                true
            })
    }
}

/// Antithetic unit-circle Monte Carlo Pi estimator (`(samples, inside, rng)`).
#[derive(Debug, Clone, Default)]
pub struct MonteCarloPiDemo(pub u64, pub u64, SplitMix64);
impl MonteCarloPiDemo {
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(0, 0, SplitMix64::new(seed))
    }
    pub fn step(&mut self, pairs: u64) {
        for _ in 0..pairs.max(1) {
            let (u, v) = (self.2.next_f64(), self.2.next_f64());
            let hit = |x: f64, y: f64| u64::from(x * x + y * y <= 1.0);
            self.0 += 2;
            self.1 += hit(u, v) + hit(1.0 - u, 1.0 - v);
        }
    }
    #[must_use]
    pub fn pi_estimate(&self) -> f64 {
        4.0 * self.1 as f64 / self.0.max(1) as f64
    }
}

/// RK4 Kermack-McKendrick SIR epidemic model (`([S, I, R], peak_i, (N, beta, gamma))`).
#[derive(Debug, Clone)]
pub struct SirEpidemicDemo(pub [f64; 3], pub f64, (f64, f64, f64));
impl SirEpidemicDemo {
    #[must_use]
    pub fn new(pop: f64, init_i: f64, beta: f64, gamma: f64) -> Self {
        let (n, i) = (pop.max(1.0), init_i.clamp(0.0, pop.max(1.0)));
        Self([n - i, i, 0.0], i, (n, beta, gamma))
    }
    #[must_use]
    pub fn metrics(&self) -> (f64, f64) {
        let (r0, pop) = (self.2 .1 / self.2 .2.max(1e-12), self.2 .0);
        (r0, (self.0.iter().sum::<f64>() - pop).abs() / pop)
    }
    pub fn step(&mut self, dt: f64) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let (n, b, g) = self.2;
        let f = |s: f64, i: f64| [-b * s * i / n, b * s * i / n - g * i, g * i];
        let (s0, i0) = (self.0[0], self.0[1]);
        let k1 = f(s0, i0);
        let k2 = f(s0 + 0.5 * dt * k1[0], i0 + 0.5 * dt * k1[1]);
        let k3 = f(s0 + 0.5 * dt * k2[0], i0 + 0.5 * dt * k2[1]);
        let k4 = f(s0 + dt * k3[0], i0 + dt * k3[1]);
        let rk = |j: usize| (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        self.0 = [self.0[0] + rk(0), self.0[1] + rk(1), self.0[2] + rk(2)];
        self.1 = self.1.max(self.0[1]);
    }
}
