//! Mandatory maintenance (plan §5.6, A.1).
//!
//! The mandatory cost in one tick is
//! `Δt [c_basal + c_sensor (s / s_unit)^α] + c_neural P × evaluated`, where
//! `P` counts weights and biases and `evaluated` is whether the controller
//! ran this tick (including a newborn's forced evaluation). Costs come from
//! canonical model work, never from wall-clock time, cache behavior, kernel
//! padding or the backend, so every backend charges the same amount.
//!
//! A [`MaintenanceBill`] keeps the three terms apart, one per ledger flow:
//! basal `Δt c_basal` (`maintenance`), sensor `Δt c_sensor (s / s_unit)`
//! (`sensor-cost`) and controller `c_neural P` (`controller-cost`). The
//! total is `(basal + sensor) + controller` in that order. For a
//! power-of-two `Δt`, as in Appendix A, scaling by `Δt` is exact, so this is
//! bit for bit `Δt [c_basal + c_sensor (s / s_unit)] + c_neural P`.
//!
//! Maintenance is one payment of the total, paid up to what the organism
//! holds (§8.2). A partial payment covers the terms in the declared order
//! basal, then sensor, then controller. The attribution rounds down, so the
//! recorded flows never exceed the payment. Unpaid maintenance is never
//! recorded as dissipation.

use flife_core::ledger::{EnergyBudget, Ledger, Payment, sub_down};
use flife_core::numerics::pow_positive;
use flife_core::{CoreError, Flow, TimeStep, ValidatedConfig};

/// The cost coefficients of `[costs]` that maintenance uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaintenanceCosts {
    basal: f64,
    sensor: f64,
    sensor_unit_scale: f64,
    sensor_scale_exponent: f64,
    neural: f64,
}

impl MaintenanceCosts {
    /// Coefficients `c_basal`, `c_sensor` (both ecological-energy per
    /// simulation-second), `s_unit` (world-length), the sensing-scale
    /// exponent `α ≥ 0`, and `c_neural` (ecological-energy per parameter
    /// evaluation).
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a negative or nonfinite cost or
    /// exponent, or a nonpositive unit scale.
    pub fn new(
        basal: f64,
        sensor: f64,
        sensor_unit_scale: f64,
        exponent: f64,
        neural: f64,
    ) -> Result<Self, CoreError> {
        for (quantity, value, admissible) in [
            ("costs.basal_energy_per_second", basal, basal >= 0.0),
            (
                "costs.sensor_energy_per_second_at_unit_scale",
                sensor,
                sensor >= 0.0,
            ),
            (
                "costs.sensor_unit_scale_world_units",
                sensor_unit_scale,
                sensor_unit_scale > 0.0,
            ),
            (
                "costs.sensor_scale_cost_exponent",
                exponent,
                exponent >= 0.0,
            ),
            (
                "costs.neural_energy_per_parameter_evaluation",
                neural,
                neural >= 0.0,
            ),
        ] {
            if !value.is_finite() || !admissible {
                return Err(CoreError::NumericalInvalid {
                    quantity,
                    detail: format!("{value} is out of range"),
                });
            }
        }
        Ok(Self {
            basal,
            sensor,
            sensor_unit_scale,
            sensor_scale_exponent: exponent,
            neural,
        })
    }

    /// The coefficients of a validated configuration.
    ///
    /// # Errors
    /// As [`MaintenanceCosts::new`].
    pub fn from_config(config: &ValidatedConfig) -> Result<Self, CoreError> {
        let costs = &config.config().costs;
        Self::new(
            costs.basal_energy_per_second,
            costs.sensor_energy_per_second_at_unit_scale,
            costs.sensor_unit_scale_world_units,
            costs.sensor_scale_cost_exponent,
            costs.neural_energy_per_parameter_evaluation,
        )
    }

    /// `(c_basal, c_sensor, s_unit, α, c_neural)`, for a device's phase 6
    /// (FL-032).
    pub(crate) const fn coefficients(&self) -> (f64, f64, f64, f64, f64) {
        (
            self.basal,
            self.sensor,
            self.sensor_unit_scale,
            self.sensor_scale_exponent,
            self.neural,
        )
    }

    /// The mandatory cost of one tick for an organism with sensing scale
    /// `sensing_scale` (world-length) and a controller of `parameters`
    /// weights and biases, evaluated this tick or not: the
    /// [`MaintenanceBill::total`] of [`MaintenanceCosts::bill`].
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonpositive or nonfinite
    /// sensing scale, or a sensing-scale power that overflows.
    pub fn mandatory(
        &self,
        step: TimeStep,
        sensing_scale: f64,
        parameters: u32,
        evaluated: bool,
    ) -> Result<f64, CoreError> {
        Ok(self
            .bill(step, sensing_scale, parameters, evaluated)?
            .total())
    }

    /// The mandatory cost of one tick, by ledger flow.
    ///
    /// # Errors
    /// As [`MaintenanceCosts::mandatory`].
    pub fn bill(
        &self,
        step: TimeStep,
        sensing_scale: f64,
        parameters: u32,
        evaluated: bool,
    ) -> Result<MaintenanceBill, CoreError> {
        self.bill_with_basal_multiplier(step, sensing_scale, parameters, evaluated, 1.0)
    }

    /// The mandatory cost of one tick, by ledger flow, scaling the basal term
    /// by `basal_multiplier` (`1.0` on `field-ecology-v1` and whenever
    /// `v2.senescence` is disabled; `m_age >= 1.0` under `V2-03`).
    ///
    /// Computes `(Δt · c_basal) · basal_multiplier` so that `basal_multiplier ==
    /// 1.0` is bit-identical to baseline and matches `motion.metal`'s software
    /// binary64 multiplication order.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a nonpositive or nonfinite sensing
    /// scale, a negative or nonfinite `basal_multiplier`, or an overflowing
    /// basal or sensing-scale term.
    #[inline]
    pub fn bill_with_basal_multiplier(
        &self,
        step: TimeStep,
        sensing_scale: f64,
        parameters: u32,
        evaluated: bool,
        basal_multiplier: f64,
    ) -> Result<MaintenanceBill, CoreError> {
        let seconds = step.seconds_per_tick();
        let base_basal = seconds * self.basal;
        self.bill_with_seconds_and_basal_multiplier(
            seconds,
            base_basal,
            sensing_scale,
            parameters,
            evaluated,
            basal_multiplier,
        )
    }

    /// As [`Self::bill_with_basal_multiplier`], taking loop-invariant
    /// `seconds = step.seconds_per_tick()` and `base_basal = seconds * self.basal`
    /// hoisted outside per-organism loops (0-ULP bit-identical).
    ///
    /// # Errors
    /// As [`Self::bill_with_basal_multiplier`].
    #[inline]
    pub(crate) fn bill_with_seconds_and_basal_multiplier(
        &self,
        seconds: f64,
        base_basal: f64,
        sensing_scale: f64,
        parameters: u32,
        evaluated: bool,
        basal_multiplier: f64,
    ) -> Result<MaintenanceBill, CoreError> {
        if !sensing_scale.is_finite() || sensing_scale <= 0.0 {
            return Err(err_sensing_scale(sensing_scale));
        }
        if !basal_multiplier.is_finite() || basal_multiplier < 0.0 {
            return Err(err_basal_multiplier(basal_multiplier));
        }
        let factor = if self.sensor_scale_exponent.to_bits() == 1.0_f64.to_bits() {
            let ratio = if self.sensor_unit_scale.to_bits() == 1.0_f64.to_bits() {
                sensing_scale
            } else {
                sensing_scale / self.sensor_unit_scale
            };
            if !ratio.is_finite() {
                return Err(err_sensor_ratio(sensing_scale, self.sensor_unit_scale));
            }
            ratio
        } else if self.sensor_scale_exponent == 0.0 {
            1.0
        } else {
            self.sensor_scale_factor_general(sensing_scale)?
        };
        let basal = if basal_multiplier.to_bits() == 1.0_f64.to_bits() {
            base_basal
        } else {
            base_basal * basal_multiplier
        };
        if !basal.is_finite() || basal < 0.0 {
            return Err(err_nonfinite_nonneg("basal maintenance", basal));
        }
        let sensor = seconds * (self.sensor * factor);
        if !sensor.is_finite() || sensor < 0.0 {
            return Err(err_nonfinite_nonneg("sensor cost", sensor));
        }
        let controller = if evaluated {
            self.neural * f64::from(parameters)
        } else {
            0.0
        };
        if !controller.is_finite() || controller < 0.0 {
            return Err(err_nonfinite_nonneg("controller maintenance", controller));
        }
        let bill = MaintenanceBill {
            basal,
            sensor,
            controller,
        };
        if !bill.total().is_finite() {
            return Err(err_total_nonfinite(bill.total()));
        }
        Ok(bill)
    }

    #[cold]
    #[inline(never)]
    fn sensor_scale_factor_general(&self, sensing_scale: f64) -> Result<f64, CoreError> {
        let ratio = sensing_scale / self.sensor_unit_scale;
        if !ratio.is_finite() {
            return Err(CoreError::NumericalInvalid {
                quantity: "sensor cost",
                detail: format!(
                    "({sensing_scale} / {})^{} is not finite",
                    self.sensor_unit_scale, self.sensor_scale_exponent
                ),
            });
        }
        if ratio == 0.0 {
            Ok(0.0)
        } else {
            pow_positive(ratio, self.sensor_scale_exponent).ok_or_else(|| {
                CoreError::NumericalInvalid {
                    quantity: "sensor cost",
                    detail: format!(
                        "({sensing_scale} / {})^{} overflowed",
                        self.sensor_unit_scale, self.sensor_scale_exponent
                    ),
                }
            })
        }
    }
}

#[cold]
#[inline(never)]
fn err_sensing_scale(sensing_scale: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "sensing scale",
        detail: format!("{sensing_scale} is not a positive length"),
    }
}

#[cold]
#[inline(never)]
fn err_basal_multiplier(basal_multiplier: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "basal maintenance multiplier",
        detail: format!("{basal_multiplier} is not finite and nonnegative"),
    }
}

#[cold]
#[inline(never)]
fn err_sensor_ratio(sensing_scale: f64, sensor_unit_scale: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "sensor cost",
        detail: format!("({sensing_scale} / {sensor_unit_scale}) is not finite"),
    }
}

#[cold]
#[inline(never)]
fn err_nonfinite_nonneg(quantity: &'static str, value: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity,
        detail: format!("{value} is not finite and nonnegative"),
    }
}

#[cold]
#[inline(never)]
fn err_total_nonfinite(total: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity: "maintenance",
        detail: format!("total {total} is not finite"),
    }
}

#[cold]
#[inline(never)]
fn err_bill_term(quantity: &'static str, value: f64) -> CoreError {
    CoreError::NumericalInvalid {
        quantity,
        detail: format!("{value} is not a finite nonnegative energy"),
    }
}

/// Quadratic Gompertz metabolic senescence multiplier (`V2-03`):
/// `m_age = 1 + min((age_seconds / scale_seconds)^2, maximum_multiplier - 1)`.
///
/// Overflow-guarded so arbitrarily large ages clamp cleanly to
/// `maximum_multiplier` without producing `Inf` or `NaN`.
///
/// # Errors
/// [`CoreError::NumericalInvalid`] if `age_seconds` is nonfinite or negative,
/// `scale_seconds` is nonfinite or `<= 0`, or `maximum_multiplier` is
/// nonfinite or `< 1`.
pub fn senescence_multiplier(
    age_seconds: f64,
    scale_seconds: f64,
    maximum_multiplier: f64,
) -> Result<f64, CoreError> {
    if !age_seconds.is_finite() || age_seconds < 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "organism age",
            detail: format!("{age_seconds} is not finite and nonnegative"),
        });
    }
    if !scale_seconds.is_finite() || scale_seconds <= 0.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "v2.senescence.scale_seconds",
            detail: format!("{scale_seconds} is not finite and positive"),
        });
    }
    if !maximum_multiplier.is_finite() || maximum_multiplier < 1.0 {
        return Err(CoreError::NumericalInvalid {
            quantity: "v2.senescence.maximum_multiplier",
            detail: format!("{maximum_multiplier} must be finite and >= 1.0"),
        });
    }
    let cap = maximum_multiplier - 1.0;
    let ratio = age_seconds / scale_seconds;
    let quad = ratio * ratio;
    let excess = if quad.is_finite() { quad.min(cap) } else { cap };
    Ok(1.0 + excess)
}

/// One tick's mandatory cost, by ledger flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaintenanceBill {
    /// `Δt c_basal`: the `maintenance` flow.
    pub basal: f64,
    /// `Δt c_sensor (s / s_unit)`: the `sensor-cost` flow.
    pub sensor: f64,
    /// `c_neural P` when the controller ran, else zero: the `controller-cost`
    /// flow.
    pub controller: f64,
}

impl MaintenanceBill {
    /// `(basal + sensor) + controller`.
    #[inline]
    #[must_use]
    pub fn total(&self) -> f64 {
        (self.basal + self.sensor) + self.controller
    }

    /// Pay the total from `budget`, up to what it holds, and attribute the
    /// payment to basal, then sensor, then controller.
    ///
    /// # Errors
    /// [`CoreError::NumericalInvalid`] for a negative or nonfinite term.
    #[inline]
    pub fn settle(&self, budget: &mut EnergyBudget) -> Result<MaintenanceSettlement, CoreError> {
        if !(self.basal.is_finite() && self.basal >= 0.0) {
            return Err(err_bill_term("basal maintenance", self.basal));
        }
        if !(self.sensor.is_finite() && self.sensor >= 0.0) {
            return Err(err_bill_term("sensor cost", self.sensor));
        }
        if !(self.controller.is_finite() && self.controller >= 0.0) {
            return Err(err_bill_term("controller cost", self.controller));
        }
        let cost = budget.pay(self.total())?;
        let basal = cost.paid.min(self.basal);
        let rest = sub_down(cost.paid, basal);
        let sensor = rest.min(self.sensor);
        let controller = sub_down(rest, sensor);
        Ok(MaintenanceSettlement {
            cost,
            paid: Self {
                basal,
                sensor,
                controller,
            },
        })
    }
}

/// One organism's maintenance payment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaintenanceSettlement {
    /// The total, requested and paid.
    pub cost: Payment,
    /// What was paid toward each term.
    pub paid: MaintenanceBill,
}

impl MaintenanceSettlement {
    /// Record the paid terms as `maintenance`, `sensor-cost` and
    /// `controller-cost`.
    ///
    /// # Errors
    /// As [`Ledger::record`].
    #[inline]
    pub fn record(&self, ledger: &mut impl Ledger) -> Result<(), CoreError> {
        if self.paid.basal > 0.0 {
            ledger.record(Flow::Maintenance, self.paid.basal)?;
        }
        if self.paid.sensor > 0.0 {
            ledger.record(Flow::SensorCost, self.paid.sensor)?;
        }
        if self.paid.controller > 0.0 {
            ledger.record(Flow::ControllerCost, self.paid.controller)?;
        }
        Ok(())
    }
}
