//! Fidelity models fitted to bootstrap resamples of the measured candidates, each shrinking towards its own random point
//! of the prior (see [`FidelityModel::fit_perturbed`]): their mean is the prediction, their spread how unsure it is.
//! Where the data decides a weight the members agree; where it does not they differ.

use super::allocation::Allocation;
use super::error::MixedError;
use super::fidelity::{DEFAULT_BANDS, FidelityModel};
use super::priors::Priors;
use super::search_state::Measured;
use euhedral_inference_runtime::java_random::Random;

/// The prior perturbation of the members.
pub(super) const PERTURB: f64 = 0.3;

/// The fit of one member: the bootstrap resample it is fitted to, as indices into the measured candidates, and its
/// seed. Every resample and seed is drawn in member order before any member is fitted, so the members are the same
/// whichever order, or on whichever threads, the fits run in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberFit {
    resample: Vec<usize>,
    seed: i64,
}

impl MemberFit {
    /// The member fitted to its resample of `data`, which must be the data the fits were drawn for.
    pub fn fit(
        &self,
        data: &[Measured],
        ridge: f64,
        priors: &Priors,
        bands: usize,
    ) -> Result<FidelityModel, MixedError> {
        if data.len() != self.resample.len() {
            return Err(MixedError::invalid(format!(
                "the member was drawn for {} measured candidates, not {}",
                self.resample.len(),
                data.len()
            )));
        }
        let mut resample = Vec::with_capacity(self.resample.len());
        for &at in &self.resample {
            resample.push(
                data.get(at)
                    .ok_or_else(|| MixedError::invalid("the member was drawn for more measured candidates"))?
                    .clone(),
            );
        }
        FidelityModel::fit_perturbed(&resample, ridge, priors, bands, self.seed, PERTURB)
    }
}

/// The fitted members.
#[derive(Debug, Clone)]
pub struct Ensemble {
    members: Vec<FidelityModel>,
}

impl Ensemble {
    /// `members` models fitted to resamples of `data` drawn from `seed`, with the default bands.
    pub fn fit(
        data: &[Measured],
        members: usize,
        seed: i64,
        ridge: f64,
        priors: &Priors,
    ) -> Result<Ensemble, MixedError> {
        Ensemble::fit_banded(data, members, seed, ridge, priors, DEFAULT_BANDS)
    }

    /// As [`fit`](Self::fit) over `bands` bands per family.
    pub fn fit_banded(
        data: &[Measured],
        members: usize,
        seed: i64,
        ridge: f64,
        priors: &Priors,
        bands: usize,
    ) -> Result<Ensemble, MixedError> {
        let mut fitted = Vec::with_capacity(members);
        for fit in Ensemble::member_fits(data.len(), members, seed)? {
            fitted.push(fit.fit(data, ridge, priors, bands)?);
        }
        Ensemble::from_members(fitted)
    }

    /// The fit of each member to its bootstrap resample of `count` measured candidates, the resamples and seeds drawn
    /// from `seed` in member order. A caller that runs the fits as frames of its own draws them here, runs each
    /// [`MemberFit::fit`] and joins the models, in this order, with [`from_members`](Self::from_members).
    pub fn member_fits(count: usize, members: usize, seed: i64) -> Result<Vec<MemberFit>, MixedError> {
        if members < 1 {
            return Err(MixedError::invalid("an ensemble needs a member"));
        }
        let bound = i32::try_from(count).map_err(|_| MixedError::invalid("too many measured candidates"))?;
        let mut random = Random::new(seed);
        let mut fits = Vec::with_capacity(members);
        for _ in 0..members {
            let mut resample = Vec::with_capacity(count);
            for _ in 0..count {
                let at = random.next_int_bounded(bound).unwrap_or(0);
                resample.push(at as usize);
            }
            fits.push(MemberFit {
                resample,
                seed: random.next_long(),
            });
        }
        Ok(fits)
    }

    /// The ensemble of `members`, which must be fitted to the same objects and options.
    pub fn from_members(members: Vec<FidelityModel>) -> Result<Ensemble, MixedError> {
        let Some(first) = members.first() else {
            return Err(MixedError::invalid("an ensemble needs a member"));
        };
        if members
            .iter()
            .any(|member| member.objects() != first.objects() || member.options() != first.options())
        {
            return Err(MixedError::invalid("the members differ in their objects or options"));
        }
        Ok(Ensemble { members })
    }

    /// The members.
    pub fn members(&self) -> &[FidelityModel] {
        &self.members
    }

    /// A member, for the objects and options all members share.
    pub fn layout(&self) -> &FidelityModel {
        &self.members[0]
    }

    /// The mean of the members' predictions.
    pub fn mean(&self, allocation: &Allocation) -> Result<f64, MixedError> {
        let mut sum = 0.0;
        for member in &self.members {
            sum += member.predict(allocation)?;
        }
        Ok(sum / self.members.len() as f64)
    }

    /// The standard deviation of the members' predictions.
    pub fn spread(&self, allocation: &Allocation) -> Result<f64, MixedError> {
        let mean = self.mean(allocation)?;
        let mut squares = 0.0;
        for member in &self.members {
            let difference = member.predict(allocation)? - mean;
            squares += difference * difference;
        }
        Ok((squares / self.members.len() as f64).sqrt())
    }

    /// The mean of the members' predictions of the soft assignment `p`.
    pub fn mean_soft(&self, p: &[Vec<f64>]) -> Result<f64, MixedError> {
        let mut sum = 0.0;
        for member in &self.members {
            sum += member.predict_soft(p)?;
        }
        Ok(sum / self.members.len() as f64)
    }

    /// The derivative of [`mean_soft`](Self::mean_soft).
    pub fn gradient(&self, p: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, MixedError> {
        let mut sum: Option<Vec<Vec<f64>>> = None;
        for member in &self.members {
            let gradient = member.gradient(p)?;
            match &mut sum {
                None => sum = Some(gradient),
                Some(total) => {
                    for (row, add) in total.iter_mut().zip(&gradient) {
                        for (slot, value) in row.iter_mut().zip(add) {
                            *slot += value;
                        }
                    }
                }
            }
        }
        let mut total = sum.unwrap_or_default();
        for row in &mut total {
            for slot in row {
                *slot /= self.members.len() as f64;
            }
        }
        Ok(total)
    }

    /// The mean over `unseen` of the absolute difference of the log of the mean prediction and of the measured KL; 0
    /// for none.
    pub fn held_out_error(&self, unseen: &[Measured]) -> Result<f64, MixedError> {
        if unseen.is_empty() {
            return Ok(0.0);
        }
        let mut sum = 0.0;
        for measured in unseen {
            if !measured.kl.is_finite() {
                return Err(MixedError::invalid("a measured KL is not a finite number"));
            }
            sum += (self.mean(&measured.allocation)?.max(1e-9).ln() - measured.kl.max(1e-9).ln()).abs();
        }
        Ok(sum / unseen.len() as f64)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/ensemble.rs"]
mod tests;
