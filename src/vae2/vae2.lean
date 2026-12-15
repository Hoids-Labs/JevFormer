/-
  Formalization of key mathematical properties in the v2 masked VAE formulation.

  This file verifies:
1. Reconstruction weight simplification and upper bound on [eps, 1] (Section 3.1)
2. KL divergence closed form, non-negativity, and zero-characterization (Section 3.2)
3. Attention mask structure and masked exponential weights (Section 2)
4. Exponential constraint schedule properties (Section 4.1)
5. Projected multiplier update dynamics and fixed points (Section 4.2)
6. Weak Lagrangian duality and linking the KL and schedule definitions (Section 6)

  Note: Strong duality (saddle-point optimality / zero duality gap) and full
  end-to-end training convergence are not formalized here.
-/

import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Topology.Basic
import Mathlib.Data.Matrix.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Order.WithBot
import Mathlib.Order.ConditionallyCompleteLattice.Basic

open Real Filter Topology BigOperators

-- ============================================================
-- Section 3.1: Reconstruction weight and truncated bound
-- ============================================================

section ReconstructionWeight

/-!
With the linear schedule α(t) = 1 - t, the per-token weight in the
reconstruction loss satisfies:

  -α'(t) / (1 - α(t)) = 1 / t   for t > 0

Sampling t from [eps, 1] with eps > 0 keeps 1 / t bounded above by 1 / eps.
-/

/-- The linear noise schedule α(t) = 1 - t, with α(0) = 1 and α(1) = 0. -/
def linearSchedule (t : ℝ) : ℝ := 1 - t

lemma linearSchedule_zero : linearSchedule 0 = 1 := by
  unfold linearSchedule
  norm_num

lemma linearSchedule_one : linearSchedule 1 = 0 := by
  unfold linearSchedule
  norm_num

/-- The derivative of the linear schedule is -1 everywhere. -/
lemma linearSchedule_deriv (t : ℝ) : deriv linearSchedule t = -1 := by
  have h : HasDerivAt linearSchedule (0 - 1) t :=
    HasDerivAt.sub (hasDerivAt_const t (1 : ℝ)) (hasDerivAt_id t)
  simpa using h.deriv

/-- With the linear schedule, the reconstruction weight is 1 / t for t > 0. -/
theorem linear_schedule_weight (t : ℝ) (ht : 0 < t) :
    -(deriv linearSchedule t) / (1 - linearSchedule t) = 1 / t := by
  rw [linearSchedule_deriv, linearSchedule]
  field_simp [ht.ne']
  ring

/-- For 0 < eps ≤ t, the weight 1 / t is bounded above by 1 / eps. -/
theorem inv_t_le_inv_eps (eps t : ℝ) (h_eps : 0 < eps) (h_le : eps ≤ t) :
    1 / t ≤ 1 / eps := by
  exact one_div_le_one_div_of_le h_eps h_le

end ReconstructionWeight

-- ============================================================
-- Section 3.2: KL divergence and zero characterization
-- ============================================================

section KLDivergence

/-!
For a diagonal Gaussian q(z|x) = N(μ, diag(σ²)) and prior p(z) = N(0, I),
the closed-form KL divergence is:

  KL(q || p) = (1/2) Σᵢ (μᵢ² + σᵢ² - 1 - log(σᵢ²))

For σᵢ > 0, this is non-negative and equals 0 if and only if μᵢ = 0 and σᵢ = 1
for all i.
-/

variable {d : ℕ}

/-- Closed-form KL divergence between a diagonal Gaussian and the standard normal. -/
noncomputable def klDiagGaussian (mu sigma : Fin d → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i, (mu i ^ 2 + sigma i ^ 2 - 1 - log (sigma i ^ 2))

/-- The function x ↦ x - 1 - log x is non-negative for x > 0. -/
lemma log_sub_one_nonneg (x : ℝ) (hx : 0 < x) : 0 ≤ x - 1 - log x := by
  linarith [log_le_sub_one_of_pos hx]

/-- Each summand in the KL is non-negative when σ > 0. -/
lemma kl_summand_nonneg (mu sigma : ℝ) (h_sigma : 0 < sigma) :
    0 ≤ mu ^ 2 + sigma ^ 2 - 1 - log (sigma ^ 2) := by
  have h_sigma2 : 0 < sigma ^ 2 := sq_pos_of_pos h_sigma
  have := log_sub_one_nonneg (sigma ^ 2) h_sigma2
  nlinarith [sq_nonneg mu]

/-- A single summand is zero (for σ > 0) only when μ = 0 and σ = 1. -/
lemma kl_summand_eq_zero_iff (mu sigma : ℝ) (h_sigma : 0 < sigma) :
    mu ^ 2 + sigma ^ 2 - 1 - log (sigma ^ 2) = 0 ↔ mu = 0 ∧ sigma = 1 := by
  constructor
  · intro h_eq
    have h_sigma2 : 0 < sigma ^ 2 := sq_pos_of_pos h_sigma
    have h_nonneg_x : 0 ≤ sigma ^ 2 - 1 - log (sigma ^ 2) := log_sub_one_nonneg (sigma ^ 2) h_sigma2
    have h_sq_nonneg : 0 ≤ mu ^ 2 := sq_nonneg mu
    have h_mu_sq : mu ^ 2 = 0 := by linarith
    have h_x_term : sigma ^ 2 - 1 - log (sigma ^ 2) = 0 := by linarith
    have h_log_eq : log (sigma ^ 2) = sigma ^ 2 - 1 := by linarith
    have h_sq_eq_one : sigma ^ 2 = 1 := by
      by_contra h_ne
      have h_sub_ne : sigma ^ 2 - 1 ≠ 0 := sub_ne_zero.mpr h_ne
      have h_lt : sigma ^ 2 - 1 + 1 < exp (sigma ^ 2 - 1) := add_one_lt_exp h_sub_ne
      have h_exp_eq : exp (sigma ^ 2 - 1) = sigma ^ 2 := by
        rw [← h_log_eq, exp_log h_sigma2]
      linarith
    have h_mu : mu = 0 := sq_eq_zero_iff.mp h_mu_sq
    have h_sigma_eq : sigma = 1 := by
      nlinarith [sq_nonneg sigma]
    exact ⟨h_mu, h_sigma_eq⟩
  · rintro ⟨rfl, rfl⟩
    simp [log_one]

/-- The KL divergence is non-negative when σ > 0 componentwise. -/
theorem klDiagGaussian_nonneg (mu sigma : Fin d → ℝ) (h_sigma : ∀ i, 0 < sigma i) :
    0 ≤ klDiagGaussian mu sigma := by
  unfold klDiagGaussian
  refine mul_nonneg (by norm_num) (Finset.sum_nonneg ?_)
  intro i _
  exact kl_summand_nonneg (mu i) (sigma i) (h_sigma i)

/-- The KL divergence is zero when μ = 0 and σ = 1 (componentwise). -/
theorem klDiagGaussian_zero_at_standard (mu sigma : Fin d → ℝ)
    (h_mu : ∀ i, mu i = 0) (h_sigma : ∀ i, sigma i = 1) :
    klDiagGaussian mu sigma = 0 := by
  unfold klDiagGaussian
  simp [h_mu, h_sigma, log_one]

/-- For σ > 0 componentwise, KL(q || p) = 0 iff μ = 0 and σ = 1 everywhere. -/
theorem klDiagGaussian_eq_zero_iff (mu sigma : Fin d → ℝ) (h_sigma : ∀ i, 0 < sigma i) :
    klDiagGaussian mu sigma = 0 ↔ (∀ i, mu i = 0) ∧ (∀ i, sigma i = 1) := by
  unfold klDiagGaussian
  constructor
  · intro h_zero
    have h_sum_zero : ∑ i, (mu i ^ 2 + sigma i ^ 2 - 1 - log (sigma i ^ 2)) = 0 := by
      linarith
    have h_all : ∀ i ∈ Finset.univ, mu i ^ 2 + sigma i ^ 2 - 1 - log (sigma i ^ 2) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => kl_summand_nonneg (mu i) (sigma i) (h_sigma i))).mp
        h_sum_zero
    constructor
    · intro i
      exact ((kl_summand_eq_zero_iff (mu i) (sigma i) (h_sigma i)).mp (h_all i (Finset.mem_univ i))).1
    · intro i
      exact ((kl_summand_eq_zero_iff (mu i) (sigma i) (h_sigma i)).mp (h_all i (Finset.mem_univ i))).2
  · rintro ⟨h_mu, h_sigma1⟩
    simp [h_mu, h_sigma1, log_one]

end KLDivergence

-- ============================================================
-- Section 2: Attention masks and masked exponential weights
-- ============================================================

section AttentionMasks

/-!
Attention masks M ∈ {0, -∞}^{T×T} control which positions can be attended to.
Mapping a masked logit ⊥ to exponential weight 0 ensures masked positions
contribute 0 to unnormalized attention weights.
-/

variable {T : ℕ}

/-- The bidirectional attention mask: all zeros. -/
def bidirectionalMask : Matrix (Fin T) (Fin T) (WithBot ℝ) :=
  fun _ _ => 0

/-- The causal attention mask: ⊥ above the diagonal, 0 on and below. -/
def causalMask : Matrix (Fin T) (Fin T) (WithBot ℝ) :=
  fun i j => if j > i then ⊥ else 0

/-- Maps a `WithBot ℝ` logit to a real exponential weight, sending `⊥` to `0`. -/
noncomputable def maskedExpWeight : WithBot ℝ → ℝ
  | ⊥ => 0
  | some x => exp x

/-- The causal mask is ⊥ strictly above the diagonal. -/
lemma causalMask_above_diagonal (i j : Fin T) (h : j > i) :
    causalMask i j = ⊥ := by
  unfold causalMask
  simp [h]

/-- On and below the diagonal, the causal mask equals the bidirectional mask. -/
lemma causalMask_eq_bidirectional_on_lower (i j : Fin T) (h : j ≤ i) :
    causalMask i j = bidirectionalMask i j := by
  unfold causalMask bidirectionalMask
  simp [h]

/-- Positions masked with `⊥` in the causal mask have zero exponential weight. -/
lemma causalMask_expWeight_above_diagonal (i j : Fin T) (h : j > i) :
    maskedExpWeight (causalMask i j) = 0 := by
  rw [causalMask_above_diagonal i j h]
  simp [maskedExpWeight]

end AttentionMasks

-- ============================================================
-- Section 4.1: Exponential schedule
-- ============================================================

section ExponentialSchedule

/-!
The constraint target schedule is:

  C(e) = C_final + (C₀ - C_final) · exp(-e / τ)

For τ > 0, C(0) = C₀ and C(e) → C_final as e → ∞.
When C_final < C₀ and τ > 0, C is strictly decreasing.
-/

/-- The exponential schedule for the constraint target. -/
noncomputable def expSchedule (C₀ C_final tau : ℝ) (e : ℝ) : ℝ :=
  C_final + (C₀ - C_final) * exp (-e / tau)

/-- At epoch 0, the schedule equals the initial target C₀. -/
theorem expSchedule_initial (C₀ C_final tau : ℝ) (_h_tau : tau ≠ 0) :
    expSchedule C₀ C_final tau 0 = C₀ := by
  unfold expSchedule
  simp [exp_zero]

/-- When C_final < C₀ and τ > 0, the schedule is strictly decreasing. -/
theorem expSchedule_strictAnti (C₀ C_final tau : ℝ)
    (hC : C_final < C₀) (h_tau : 0 < tau) :
    StrictAnti (expSchedule C₀ C_final tau) := by
  intro e₁ e₂ h
  unfold expSchedule
  have h_diff : 0 < C₀ - C_final := by linarith
  have h_exp_diff : -e₂ / tau < -e₁ / tau :=
    div_lt_div_of_pos_right (by linarith) h_tau
  have h_exp : exp (-e₂ / tau) < exp (-e₁ / tau) :=
    exp_lt_exp.mpr h_exp_diff
  have h_mul : (C₀ - C_final) * exp (-e₂ / tau) < (C₀ - C_final) * exp (-e₁ / tau) :=
    mul_lt_mul_of_pos_left h_exp h_diff
  linarith

/-- As e → ∞, the schedule converges to C_final (for τ > 0). -/
theorem expSchedule_limit (C₀ C_final tau : ℝ) (h_tau : 0 < tau) :
    Tendsto (expSchedule C₀ C_final tau) atTop (𝓝 C_final) := by
  unfold expSchedule
  have h_arg_tendsto : Tendsto (fun e : ℝ => -e / tau) atTop atBot := by
    have h : Tendsto (Neg.neg ∘ fun e : ℝ => e / tau) atTop atBot :=
      tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_div_const h_tau)
    simpa [Function.comp_def, neg_div] using h
  have h_exp_tendsto : Tendsto (fun e : ℝ => exp (-e / tau)) atTop (𝓝 0) :=
    tendsto_exp_atBot.comp h_arg_tendsto
  have h_mul_tendsto : Tendsto (fun e : ℝ => (C₀ - C_final) * exp (-e / tau)) atTop (𝓝 0) := by
    simpa using (tendsto_const_nhds (x := C₀ - C_final)).mul h_exp_tendsto
  simpa using (tendsto_const_nhds (x := C_final)).add h_mul_tendsto

end ExponentialSchedule

-- ============================================================
-- Section 4.2: Projected multiplier update dynamics
-- ============================================================

section MultiplierDynamics

/-!
The Lagrange multiplier is updated by projected ascent:

  λ ← max(0, λ + η(R - C))

For fixed scalars R, C, η > 0, and λ ≥ 0:
- If R ≤ C, the updated multiplier is at most λ (and stays 0 if λ = 0).
- If R > C and λ > 0, the updated multiplier strictly increases.
- Any fixed point with λ ≥ 0 satisfies λ = 0 or R = C.
-/

/-- The multiplier update function. -/
def multiplierUpdate (eta : ℝ) (R C : ℝ) (lambda : ℝ) : ℝ :=
  max 0 (lambda + eta * (R - C))

/-- The multiplier is always non-negative after an update. -/
lemma multiplierUpdate_nonneg (eta R C lambda : ℝ) :
    0 ≤ multiplierUpdate eta R C lambda :=
  le_max_left 0 _

/-- At a fixed point with λ ≥ 0 and η > 0, either λ = 0 or R = C. -/
theorem multiplier_fixed_point (eta R C : ℝ) (h_eta : 0 < eta) (lambda : ℝ)
    (h_lambda : 0 ≤ lambda) (h_fixed : multiplierUpdate eta R C lambda = lambda) :
    lambda = 0 ∨ R = C := by
  unfold multiplierUpdate at h_fixed
  by_cases h_lambda0 : lambda = 0
  · exact Or.inl h_lambda0
  · have h_pos : 0 < lambda := lt_of_le_of_ne h_lambda (Ne.symm h_lambda0)
    have h_inner : lambda + eta * (R - C) = lambda := by
      by_cases h_inner_nonneg : lambda + eta * (R - C) ≥ 0
      · have : max 0 (lambda + eta * (R - C)) = lambda + eta * (R - C) :=
          max_eq_right h_inner_nonneg
        rw [this] at h_fixed; exact h_fixed
      · have : max 0 (lambda + eta * (R - C)) = 0 :=
          max_eq_left (le_of_lt (lt_of_not_ge h_inner_nonneg))
        rw [this] at h_fixed
        rw [← h_fixed] at h_pos
        exact (lt_irrefl 0 h_pos).elim
    have : eta * (R - C) = 0 := by linarith
    have : R - C = 0 := (mul_eq_zero.mp this).resolve_left (ne_of_gt h_eta)
    exact Or.inr (eq_of_sub_eq_zero this)

/-- If R < C and λ = 0, the multiplier stays at 0. -/
theorem multiplier_stays_zero (eta R C : ℝ) (h_eta : 0 < eta) (hRC : R < C) :
    multiplierUpdate eta R C 0 = 0 := by
  unfold multiplierUpdate
  have : eta * (R - C) < 0 := mul_neg_of_pos_of_neg h_eta (by linarith)
  have : (0 : ℝ) + eta * (R - C) < 0 := by linarith
  rw [max_eq_left (le_of_lt this)]

/-- When R ≤ C, η ≥ 0, and λ ≥ 0, the multiplier does not increase above λ. -/
theorem multiplier_at_most_prev_of_le (eta R C lambda : ℝ)
    (h_eta : 0 ≤ eta) (h_lambda : 0 ≤ lambda) (hRC : R ≤ C) :
    multiplierUpdate eta R C lambda ≤ lambda := by
  unfold multiplierUpdate
  have h_step : eta * (R - C) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h_eta (by linarith)
  refine max_le h_lambda ?_
  linarith

/-- If R > C, η > 0, and λ > 0, the multiplier strictly increases. -/
theorem multiplier_increases (eta R C : ℝ) (h_eta : 0 < eta) (hRC : C < R)
    (lambda : ℝ) (h_lambda : 0 < lambda) :
    lambda < multiplierUpdate eta R C lambda := by
  unfold multiplierUpdate
  have h_pos : 0 < eta * (R - C) := mul_pos h_eta (by linarith)
  have h_inner : 0 < lambda + eta * (R - C) := by linarith
  have : max 0 (lambda + eta * (R - C)) = lambda + eta * (R - C) :=
    max_eq_right (le_of_lt h_inner)
  rw [this]
  linarith

end MultiplierDynamics

-- ============================================================
-- Section 6: Weak Lagrangian duality and objective linking
-- ============================================================

section WeakDuality

/-!
For a constrained problem minimizing L_KL(θ) subject to R(θ) ≤ C,
the Lagrangian is:

  J(θ, λ) = L_KL(θ) + λ · (R(θ) - C)

For any λ ≥ 0 and feasible θ (R(θ) ≤ C), we have J(θ, λ) ≤ L_KL(θ),
and hence g(λ) = inf_θ J(θ, λ) ≤ L_KL(θ) when the infimum is well-behaved
on a nonempty parameter space.
-/

variable {Theta : Type*} {d : ℕ}

/-- The Lagrangian for a constrained objective with penalty parameter `C`. -/
def lagrangian (L_KL R : Theta → ℝ) (C : ℝ) (lambda : ℝ) (theta : Theta) : ℝ :=
  L_KL theta + lambda * (R theta - C)

/-- Links `klDiagGaussian` and `expSchedule` into a concrete Lagrangian instance
    given a parameter-to-latent map and a reconstruction metric `R`. -/
noncomputable def scheduledKlLagrangian
    (toLatent : Theta → (Fin d → ℝ) × (Fin d → ℝ))
    (R : Theta → ℝ) (C₀ C_final tau epoch lambda : ℝ) (theta : Theta) : ℝ :=
  lagrangian (fun th => klDiagGaussian (toLatent th).1 (toLatent th).2) R
    (expSchedule C₀ C_final tau epoch) lambda theta

/-- Weak duality (pointwise): for any feasible θ and any λ ≥ 0,
    J(θ, λ) ≤ L_KL(θ). -/
theorem weak_duality (L_KL R : Theta → ℝ) (C : ℝ) (lambda : ℝ) (h_lambda : 0 ≤ lambda)
    (theta : Theta) (h_feasible : R theta ≤ C) :
    lagrangian L_KL R C lambda theta ≤ L_KL theta := by
  unfold lagrangian
  have : lambda * (R theta - C) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h_lambda (by linarith)
  linarith

/-- Weak duality for the scheduled KL Lagrangian: for any `λ ≥ 0` and any `θ`
    feasible for the scheduled threshold `expSchedule C₀ C_final tau epoch`,
    the Lagrangian is bounded above by `klDiagGaussian` at `θ`. -/
theorem scheduledKl_le_kl [Nonempty Theta]
    (toLatent : Theta → (Fin d → ℝ) × (Fin d → ℝ))
    (R : Theta → ℝ) (C₀ C_final tau epoch lambda : ℝ) (h_lambda : 0 ≤ lambda)
    (θ : Theta) (hfeas : R θ ≤ expSchedule C₀ C_final tau epoch) :
    scheduledKlLagrangian toLatent R C₀ C_final tau epoch lambda θ
      ≤ klDiagGaussian (toLatent θ).1 (toLatent θ).2 :=
  weak_duality _ R _ lambda h_lambda θ hfeas

/-- The dual function: g(λ) = inf_θ J(θ, λ). -/
noncomputable def dualFunction (L_KL R : Theta → ℝ) (C : ℝ) (lambda : ℝ) : ℝ :=
  iInf (fun theta => lagrangian L_KL R C lambda theta)

/-- Weak duality (dual form): on a nonempty `Theta`, for any feasible θ,
    any λ ≥ 0, and any lower bound on `J(·, λ)`, g(λ) ≤ L_KL(θ). -/
theorem weak_duality_dual [Nonempty Theta] (L_KL R : Theta → ℝ) (C : ℝ)
    (lambda : ℝ) (h_lambda : 0 ≤ lambda) (theta : Theta) (h_feasible : R theta ≤ C)
    (h_bdd : BddBelow (Set.range (fun th => lagrangian L_KL R C lambda th))) :
    dualFunction L_KL R C lambda ≤ L_KL theta := by
  unfold dualFunction
  exact le_trans
    (ciInf_le h_bdd theta)
    (weak_duality L_KL R C lambda h_lambda theta h_feasible)

end WeakDuality