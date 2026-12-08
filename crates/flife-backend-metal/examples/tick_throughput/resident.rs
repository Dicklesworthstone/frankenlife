//! Sample process resident memory at measured tick boundaries without retaining a time series.

use std::time::{Duration, Instant};

use serde_json::{Value, json};
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

const PERIOD: Duration = Duration::from_secs(5);

pub(super) struct ResidentMemory {
    system: System,
    pid: Pid,
    origin: Instant,
    last_attempt: Instant,
    observations: Observations,
}

impl ResidentMemory {
    pub(super) fn start() -> Self {
        let now = Instant::now();
        let mut sampler = Self {
            system: System::new(),
            pid: Pid::from_u32(std::process::id()),
            origin: now,
            last_attempt: now,
            observations: Observations::default(),
        };
        sampler.sample();
        sampler
    }

    pub(super) fn sample_if_due(&mut self, now: Instant) {
        if now.duration_since(self.last_attempt) >= PERIOD {
            self.sample();
        }
    }

    fn sample(&mut self) {
        let started = Instant::now();
        let refreshed = self.system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[self.pid]),
            false,
            ProcessRefreshKind::nothing().without_tasks().with_memory(),
        );
        let bytes = self.system.process(self.pid).map(|process| process.memory());
        let end = Instant::now();
        self.last_attempt = end;
        self.observations.probe_time += end.duration_since(started);
        match bytes.filter(|&n| refreshed != 0 && n != 0) {
            Some(bytes) => self.observations.push(end.duration_since(self.origin), bytes),
            None => self.observations.unavailable += 1,
        }
    }

    pub(super) fn finish(mut self) -> Value {
        self.sample();
        self.observations.record()
    }
}

#[derive(Default)]
struct Observations {
    samples: u64,
    unavailable: u64,
    first: Option<(Duration, u64)>,
    last: Option<(Duration, u64)>,
    min: Option<u64>,
    max: Option<u64>,
    longest_gap: Duration,
    probe_time: Duration,
    mean_seconds: f64,
    mean_bytes: f64,
    time_variance: f64,
    time_bytes_covariance: f64,
}

impl Observations {
    fn push(&mut self, time: Duration, bytes: u64) {
        self.first.get_or_insert((time, bytes));
        if let Some((previous, _)) = self.last {
            self.longest_gap = self.longest_gap.max(time - previous);
        }
        self.last = Some((time, bytes));
        self.min = Some(self.min.map_or(bytes, |min| min.min(bytes)));
        self.max = Some(self.max.map_or(bytes, |max| max.max(bytes)));
        self.samples += 1;

        // Online least-squares fit to the measured bytes and actual timestamps.
        let seconds = time.as_secs_f64();
        let delta = seconds - self.mean_seconds;
        self.mean_seconds += delta / self.samples as f64;
        self.mean_bytes += (bytes as f64 - self.mean_bytes) / self.samples as f64;
        self.time_variance += delta * (seconds - self.mean_seconds);
        self.time_bytes_covariance += delta * (bytes as f64 - self.mean_bytes);
    }

    fn record(&self) -> Value {
        let span = self.first.zip(self.last).map(|(first, last)| (last.0 - first.0).as_secs_f64());
        json!({
            "source": "self process resident bytes reported by sysinfo",
            "sampling": "opening, periodic committed boundaries, and closing",
            "period_seconds": PERIOD.as_secs(),
            "samples": self.samples,
            "unavailable_samples": self.unavailable,
            "observation_span_seconds": span,
            "largest_sample_gap_seconds": (self.samples >= 2).then(|| self.longest_gap.as_secs_f64()),
            "probe_wall_seconds": self.probe_time.as_secs_f64(),
            "opening_observed_bytes": self.first.map(|(_, n)| n),
            "closing_observed_bytes": self.last.map(|(_, n)| n),
            "min_observed_bytes": self.min,
            "max_observed_bytes": self.max,
            "linear_change_bytes_per_second": (self.samples >= 3 && self.time_variance > 0.0)
                .then(|| self.time_bytes_covariance / self.time_variance),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn samples_the_resident_set_of_this_process_at_both_boundaries() {
        let observation = ResidentMemory::start().finish();
        assert_eq!(observation["samples"], 2);
        assert!(observation["min_observed_bytes"].as_u64().is_some_and(|bytes| bytes > 0));
        assert!(observation["linear_change_bytes_per_second"].is_null());
    }

    #[test]
    fn resident_trend_uses_irregular_observation_times_and_reports_the_sampled_range() {
        let mut memory = Observations::default();
        assert!(memory.record()["max_observed_bytes"].is_null());
        for (second, bytes) in [(0, 1024), (5, 1044), (17, 1092)] {
            memory.push(Duration::from_secs(second), bytes);
        }
        let record = memory.record();
        assert_eq!(record["samples"], 3);
        assert_eq!(record["opening_observed_bytes"], 1024);
        assert_eq!(record["max_observed_bytes"], 1092);
        assert_eq!(record["largest_sample_gap_seconds"], 12.0);
        let slope = record["linear_change_bytes_per_second"].as_f64();
        assert!(slope.is_some_and(|s| (s - 4.0).abs() < 1e-10));
        memory.push(Duration::from_secs(18), 1024);
        assert_eq!(memory.record()["closing_observed_bytes"], 1024);
        assert_eq!(memory.record()["max_observed_bytes"], 1092);
    }
}
