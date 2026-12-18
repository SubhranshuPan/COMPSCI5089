# IDSS final: formula sheet (read Friday morning)

Closed book, 90 min. Assume about **22 min per question and 1 min per mark**. For every part: formula → numbers → **one-line conclusion**. Don't skip the conclusion.

---

## 0. The crib sheet you get in the exam (IDSS_Crib_Sheet.pdf, 2 pages)

**Already on the crib sheet (glance, don't memorise):**
- Inner product, cosine, p-norm
- Mean, centring, covariance with 1/(N−1)
- Singular ⇔ det = 0
- Av = λv and A = VΛVᵀ
- SVD and A† = VΣ†Uᵀ
- Whitening
- Finite difference, Jacobian, gradient, Hessian, Lipschitz
- x* = A⁺y
- GD step and momentum
- Probability axioms and the sum rule
- Conditional and marginal probability, Bayes, expectation and E[g(X)]
- Odds and logit, CDF, the normal shape
- MLE for μ̂ and σ̂²
- bfr, b, and the search costs as O(·)
- The 3 index types, multilevel bfri and cost t + 1
- Nested-loop join cost
- The 7 bias sources and the 3 fairness criteria
- AI Act risk levels, Annex I/III, Arts 9–15
- UK: "5 principles" (named but not listed)

**Notation on the crib sheet that differs from this sheet:**

| Crib sheet | Means | This sheet / lectures |
|---|---|---|
| **δ** in θ ← θ − δ∇L | learning rate | α |
| **α** in v = αv + δ∇L | momentum factor | β |
| **M** in the join cost | buffer blocks | nB |
| A†, A⁺ | pseudo-inverse | A⁺ |
| Σ in the whitening line | **singular values of X_centered, not the covariance** | Λ = eigenvalues of the covariance |
| 1/Z in the normal | Z is not given: **Z = σ√(2π)** | |
| "Integration to unity" | continuous and discrete are **swapped** (a typo): Σ is for discrete, ∫ for continuous | |

**Whitening on the exam:** if they give you a covariance matrix, do what you practised:
1. Find its eigenvalues λ and eigenvectors U.
2. Form W = UΛ^(−½)Uᵀ.
3. Compute Xw = Xc·W.
4. State that this uses Λ, the eigenvalues of the covariance.

The crib sheet writes the same idea in SVD notation.

**NOT on the crib sheet, so memorise these:**
- **Linear algebra:**
  - L0 means count the non-zeros; L∞ means take the max
  - Graph flow x₁ = x₀A and the steady state
  - λ² − tr·λ + det = 0 and the 2×2 inverse
  - Variance kept = λ/Σλ
  - **σ = √eig(AᵀA)** and **uᵢ = Avᵢ/σᵢ**
  - How to build Σ⁺; A⁺ = (AᵀA)⁻¹Aᵀ; A⁺A = I but AA⁺ ≠ I
  - Rank, condition number and definiteness
  - M = [P′Q′][PQ]⁻¹
- **Optimisation:**
  - **∇‖Ax − b‖² = 2Aᵀ(Ax − b)** and the normal equations
  - α < 2/λmax(H)
  - The SGD rule with its pros, cons and fixes
  - Lagrange
  - Classifying critical points from the Hessian
  - Reading contour plots
  - All the derivative-free search methods
- **Probability:**
  - Variance, independence and entropy
  - Writing P(B) out in full with the marginal
  - MVN parameter count of 5
  - GMM parameter count and EM
  - Histogram density
  - CLT, Monte Carlo and MCMC
- **Databases:**
  - Single-level index cost ⌈log₂ ib⌉ + 1
  - Entries per index: primary b, clustering n, secondary r
  - Linear search b/2
  - The smaller relation goes outer
  - Index NLJ, merge join and hash join
  - Selection and join cardinality
  - **The whole B+ tree recipe**
  - File organisations
  - Which data store suits which job (the crib only says this vaguely)
- **Governance:**
  - The 6 lifecycle stages, 7 GDPR principles and 6 DMP sections
  - **TPR, FPR, FNR and positive rate**
  - The limits of an audit
  - The 8 Annex III areas
  - The names of the 5 UK principles
  - An example for each risk level

---

## 1. Linear algebra

| Topic | Formula / rule | NumPy |
|---|---|---|
| Norms | L0 = number of non-zeros · L1 = Σ\|xᵢ\| · L2 = √Σxᵢ² · L∞ = max\|xᵢ\| | `np.linalg.norm(x, ord)` |
| Cosine | x·y / (‖x‖‖y‖) | `x @ y / (norm(x)*norm(y))` |
| Shapes | (m×n)(n×p) → m×p · (AB)ᵀ = BᵀAᵀ · X is N×d, so XᵀX is d×d and XXᵀ is N×N | `@`, `.T` |
| Graph flow | A[i,j] = share i→j (rows sum to 1) · row vector **x₁ = x₀A** · xₙ = x₀Aⁿ · undirected: A + Aᵀ · sink = zero row | `x0 @ matrix_power(A, n)` (**not** `x0*A**n`) |
| Steady state | x = xA, Σx = 1 → solve by hand, or the eigenvector of **Aᵀ** for λ = 1, then normalise to sum 1 | `eig(A.T)` |
| 2×2 eigen | λ² − tr·λ + det = 0 · tr = Σλ, det = Πλ · v from (A − λI)v = 0, then normalise | `eig`, `eigh` (symmetric) |
| Symmetric | real λ, **orthogonal** eigenvectors (check v₁·v₂ = 0) · PD: all λ > 0 · PSD: λ ≥ 0 · indefinite: mixed | |
| Inverse 2×2 | (1/det)·[[d, −b], [−c, a]] · det = 0 → singular, use pinv | `inv`, `det`, `solve(A, b)` |
| Covariance | Xc = X − μ · Σ = XcᵀXc / (N−1) (MLE uses 1/N) · columns of Xc sum to 0 | `np.cov(X, rowvar=False)` |
| PCA | eigen of Σ, sorted by λ descending · variance kept = λᵢ / Σλ · project: Xc @ v | `eigh`, `argsort` |
| Whitening | ZCA: W = UΛ^(−½)Uᵀ → cov(XcW) = I · if U = (1/√2)[[1,1],[1,−1]]: W = [[(a+b)/2, (a−b)/2], [(a−b)/2, (a+b)/2]], a = 1/√λ₁, b = 1/√λ₂ | |
| SVD | A = UΣVᵀ · AᵀA = VΣ²Vᵀ → **σ = √eig(AᵀA)**, V from its eigenvectors · **uᵢ = Avᵢ / σᵢ (its own σ)** | `U, s, Vt = svd(A)` |
| Rank / cond | rank = number of σ > 0 · cond = σmax / σmin (large → unstable) · low rank: keep the top k σ | `matrix_rank`, `cond` |
| Pseudo-inverse | A⁺ = VΣ⁺Uᵀ, Σ⁺ = transpose with 1/σ · full column rank: A⁺ = (AᵀA)⁻¹Aᵀ · **A⁺A = I but AA⁺ ≠ I** (a projection) | `pinv`, `lstsq` |
| Find M | M·[P Q] = [P′ Q′] → **M = [P′ Q′][P Q]⁻¹** (points as columns) · then check M·P = P′ | |

## 2. Optimisation

| Topic | Formula / rule |
|---|---|
| Setup | θ* = argmin L(θ) subject to constraints. Name the **parameters, objective and constraints**. |
| Least squares | f = ‖Ax − b‖² · **∇f = 2Aᵀ(Ax − b)** · normal equations **AᵀAx = Aᵀb** · Hessian H = 2AᵀA |
| Gradient descent | x_{k+1} = x_k − α∇f(x_k) · converges if **α < 2/L**, L = λmax(H) · each direction scales by (1 − α·hᵢ); if \|1 − α·hᵢ\| > 1 it diverges |
| SGD | one row: θ ← θ − α(θᵀxᵢ − yᵢ)xᵢ · **+** O(d) per step (not O(Nd)), streams data, no full dataset in memory, noise can escape shallow minima · **−** noisy, never settles exactly, needs decaying α (α/t), tuning · **fixes:** mini-batch, decay, momentum |
| Lagrange | 𝓛 = f + λg (constraint g = 0) · set ∂𝓛/∂x = 0 and ∂𝓛/∂λ = 0 (the constraint) · solve for x in terms of λ, substitute into g · penalty method: f + c·g² |
| Critical points | ∇f = 0 · Hessian PD → min · ND → max · indefinite → **saddle** · gradient ≈ 0 over a region → plateau · convex (H PSD everywhere) → every local min is global |
| Contours | dense lines → steep · gradient ⟂ contour, points **uphill** · GD: zig-zag across a narrow valley · hill climbing: small random or axis steps · Newton: big direct jumps |
| Other | momentum v = βv − α∇f, x += v · autodiff = exact chain rule (no step h) · finite difference (f(x+h) − f(x−h)) / 2h · Jacobian J_ij = ∂fᵢ/∂xⱼ · Lipschitz \|f(x) − f(y)\| ≤ K\|x − y\| |

**Derivative-free search** (for objectives that are not differentiable, e.g. a step function like a pass rate):
- **Grid:** try every combination; dies with dimension.
- **Random:** samples anywhere; better than grid in high dimensions.
- **Hill climbing:** move to a better neighbour; gets stuck at local optima, so use **restarts**.
- **Simulated annealing:** accepts worse moves with probability e^(−Δ/T); T falls over time.
- **Genetic:** a population, with selection, crossover and mutation.
- **Ant colony:** pheromone trails act as memory.
- Their four properties: **locality, temperature, population, memory**.

## 3. Probability

| Topic | Formula / rule |
|---|---|
| Expectation | E[X] = Σ x·P(x) · E[aX + b] = aE[X] + b · E[X + Y] = E[X] + E[Y] (always) · Var = E[X²] − E[X]² |
| Conditional | P(A\|B) = P(A, B) / P(B) · independent ⇔ P(A\|B) = P(A) · always mention a **small sample** if the data are a tiny table |
| Bayes | P(H\|D) = P(D\|H)P(H) / P(D) · **P(D) = Σᵢ P(D\|Hᵢ)P(Hᵢ)** · label the **prior, likelihood, evidence and posterior** · e.g. 0.9·0.02 = 0.018; 0.05·0.98 = 0.049; P = 0.018/0.067 ≈ 0.27 |
| Entropy | H = −Σ p log₂ p (bits) · uniform over n outcomes → log₂ n · fair coin = 1 bit |
| Odds | odds = p / (1 − p) · logit = log odds |
| Log-likelihood | ℓ(θ) = **Σ** log p(xᵢ\|θ) (a sum, not a mean) · logs stop products underflowing to 0 |
| MLE (normal) | μ̂ = mean · σ̂² = (1/N)Σ(x − μ̂)² · 1D pdf (1/(σ√(2π))) · e^(−(x−μ)²/(2σ²)) |
| Multivariate normal | parameters d + d(d+1)/2 → **d = 2: 5** (μ has 2; Σ has 3 because it's symmetric) · **a density can be > 1**: it is not a probability (P = density × width/area) |
| GMM | p(x) = Σₖ πₖ N(x\|μₖ, Σₖ) · **params (K−1) + Kd + K·d(d+1)/2** → K = 2, d = 2: 11 · K = 3, d = 2: **17** · E-step: rᵢₖ = πₖNₖ / Σⱼ πⱼNⱼ (this is **Bayes**) · M-step: re-fit π, μ, Σ weighted by r · too many params for a tiny data set → overfits |
| Histogram | density = count / (N × bin width) · few bins → bias (too smooth) · many bins → variance (noisy) |
| CLT / Monte Carlo | a mean of N samples is ≈ normal with sd σ/√N · E[f(X)] ≈ (1/N)Σf(xᵢ), error ∝ 1/√N |
| MCMC (Metropolis) | propose x′, accept with probability min(1, P(x′\|D) / P(x\|D)) → **P(D) cancels** · trace plot, burn-in |
| PMF / PDF / CDF | PMF sums to 1 · PDF integrates to 1 (can be > 1) · CDF F(x) = P(X ≤ x), rises from 0 to 1 |
| Bayesian vs frequentist | parameters have distributions (prior → posterior) vs fixed unknown values (point estimates) |
| Regression, 3 ways | linear algebra: pinv / normal equations · optimisation: GD on squared error · probability: MLE with Gaussian noise = the same least squares answer |

## 4. Databases

| Topic | Formula / rule |
|---|---|
| Blocks | R = sum of field sizes · **bfr = ⌊B/R⌋** · **b = ⌈r/bfr⌉** |
| Search, no index | linear: b/2 (key, average), b (non-key) · binary on a sorted file: ⌈log₂ b⌉ |
| Primary index | one entry per **data block** · ibfr = ⌊B/(V+P)⌋ · ib = ⌈b/ibfr⌉ · cost = ⌈log₂ ib⌉ + 1 |
| Clustering / secondary | clustering: one entry per **distinct value** (n) · secondary (key): one per **record** (r) · cost ⌈log₂ ib⌉ + 1 |
| Multilevel | fan-out m = ibfr · t = smallest t with mᵗ ≥ entries · cost = **t + 1** |
| Nested-loop join | **n_out + ⌈n_out/(nB − 2)⌉ · n_in** · put the **smaller** relation outer · e.g. 63 + 4·5000 = 20,063 |
| Other joins | index NLJ: n_out + r_out·(x + 1) · sort-merge (already sorted): n_E + n_D · hash: n_E + n_D if nB > n_D + 2, else 3(n_E + n_D) |
| Selection | equality: s = r/NDV (sl = 1/NDV) · range A > v: sl = (max − v)/(max − min) |
| Join size | js = \|R⋈S\| / (\|R\|·\|S\|) · FK join (S.fk → R.pk): **jc = \|S\|, js = 1/\|R\|** |

**B+ tree** (P = tree pointer, Pr = record pointer, V = key):
- Internal node: **p ≤ (B + V)/(P + V)**.
- Leaf: **pL ≤ (B − P)/(Pr + V)**.
- B tree: p ≤ (B + V + Pr)/(P + V + Pr).
- At 69% full: q = round(0.69p), qL = round(0.69pL).
- A tree with L levels holds **q^(L−1) · qL keys**. Take the smallest L that holds r.
- **Search cost = L + 1**, and it is always L + 1 in a B+ tree because the data sits in the leaves.
- Insert into a full leaf: split it, copy the middle key up. A root split adds one level. Delete with underflow: borrow from a sibling or merge.
- B+ vs B: leaves are linked (good for range queries), and internal nodes hold keys only, so fan-out is bigger and the tree shallower.

**File organisations:**
- heap: fast insert, linear search
- sorted: binary search, slow insert
- hash: fast equality lookup, no range queries

**Index types:**
- primary: ordering key, sparse
- clustering: ordering non-key
- secondary: non-ordering field, dense
- at most one primary or clustering index per file, but many secondary

**Which data store:**

| Store | Pick it for |
|---|---|
| Relational | transactions, joins, fixed schema (banking, orders) |
| Key-value | lookup by key: sessions, cache, carts |
| Column | analytics and aggregates over a few columns (dashboards) |
| Wide-column | huge write volume, time series (Cassandra) |
| Document | JSON with a flexible schema (product catalogue) |
| Graph | relationships: "also bought", social, fraud rings |
| Vector | similarity search on embeddings · AKNN: IVF (clusters), PQ (compression), HNSW (layered graph), LSH (hashing) · recall = true neighbours found / k |

## 5. Governance (Lecture 10)

**Lifecycle (6 stages):**
1. Planning
2. Collecting
3. Processing and analysing
4. Publishing and sharing
5. Preserving
6. Reusing

**UK GDPR principles (7):**
1. Lawfulness, fairness and transparency
2. Purpose limitation
3. Data minimisation
4. Accuracy
5. Storage limitation
6. Integrity and confidentiality
7. Accountability

**DMP sections (6):**
1. Data description and collection
2. Documentation and data quality
3. Storage and backup
4. Legal and ethical requirements
5. Sharing and long-term preservation
6. Responsibilities and resources

**Bias sources (7, Suresh and Guttag):** historical, representation, measurement, aggregation, learning, evaluation, deployment.

**Fairness audit** (per group):
- TPR = TP/(TP + FN)
- FNR = 1 − TPR
- FPR = FP/(FP + TN)
- positive rate = (TP + FP)/N = TPR·p + FPR·(1 − p)

**Fairness criteria:**
- **Demographic parity:** equal positive rate.
- **Equal opportunity:** equal TPR.
- **Equalised odds:** equal TPR **and** equal FPR.

**Limits of an audit:**
- It can't detect biased labels (measurement bias).
- It only covers the groups you checked; a gap may appear only for combinations of groups.
- If base rates differ, demographic parity and equalised odds can't both hold.
- The criterion must be chosen according to the harm.
- Small groups give uncertain rates.

**EU AI Act:**
- **Unacceptable:** banned (social scoring, harmful manipulation).
- **High:** strict obligations, reached through either route:
  - Annex I: product safety component (e.g. vehicles)
  - Annex III, 8 areas: biometrics, critical infrastructure, education, employment, essential services incl. **credit scoring**, law enforcement, migration, justice
- **Limited:** transparency (chatbots, deepfakes).
- **Minimal:** no rules (spam filters, games).
- **Article 10** (data for high-risk systems): documented data governance; data relevant, representative and as error-free and complete as possible; suitable statistics per group; bias examination and mitigation (a fairness audit). GDPR compliance alone is **not** enough.

**UK:** no AI Act. Five non-statutory principles applied by existing regulators:
1. Safety, security and robustness
2. Transparency and explainability
3. Fairness
4. Accountability and governance
5. Contestability and redress

---

## Your own traps (from this week)

1. **SVD:** uᵢ = Avᵢ / **σᵢ**, using the σ that belongs to that vᵢ.
2. **Pinv:** A⁺ is a **left** inverse only, so AA⁺ ≠ I.
3. **NumPy:** `x0 * A**n` is element-wise. Use `x0 @ matrix_power(A, n)`.
4. **Density:** a density of 2.0 is **not** "200%". To get a probability, multiply by the width or area.
5. **GMM:** count all three kinds of parameter: weights (K − 1), means Kd, covariances K·d(d+1)/2.
6. **Bayes:** write the P(evidence) line out in full.
7. **B+ tree:** evaluate the capacity as a number, then state **cost = L + 1**.
8. **"Discuss" questions:** give 2 advantages, 2 drawbacks and a fix, with no repeated points.
9. **Fairness:** show each positive-rate calculation, then name which criterion fails and why.
10. **Every part:** end with a one-line conclusion ("so the file needs 5,000 blocks", "so it diverges").
