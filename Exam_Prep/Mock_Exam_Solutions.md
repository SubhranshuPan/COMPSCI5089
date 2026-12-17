# IDSS Mock Exam: Solutions and Marking Guide

Every number here was checked with NumPy.

For each part you get:
- **Idea**, in plain words
- **Working**, step by step
- **Exam answer**, typed the way you would in Moodle
- marks in [brackets]

Self-mark each part against the marks, then fill in the table at the end.

---

# Question 1: Linear Algebra [20]

## 1(a)(i) Adjacency matrix [2]

**Idea:** A[i][j] is the share that goes **from i to j**. Rows are "from", columns are "to".

**Working:** fill one row per depot.
- W sends 0.5 to X and 0.5 to Y.
- X sends 1 to Z.
- Y sends 0.4 to X and 0.6 to Z.
- Z sends 1 to W.

**Exam answer:**
```python
#              W    X    Y    Z
A = np.array([[0,  0.5, 0.5, 0  ],   # W
              [0,  0,   0,   1  ],   # X
              [0,  0.4, 0,   0.6],   # Y
              [1,  0,   0,   0  ]])  # Z
# check: every row sums to 1 (no parcels lost)
```
[1 for the structure, 1 for the weights in the correct direction]

## 1(a)(ii) Distribution at t = 1 [2]

**Idea:** the new amount at each depot is everything that flows **into** it. Read down each column. x is a row vector, so x₁ = x₀A.

**Working:**
- W: only Z sends to W, so 1·0 = **0**
- X: 0.5·40 (from W) + 0.4·20 (from Y) = 20 + 8 = **28**
- Y: 0.5·40 (from W) = **20**
- Z: 1·20 (from X) + 0.6·20 (from Y) = 20 + 12 = **32**
- Check: 0 + 28 + 20 + 32 = 80, the same total as at the start ✓

**Exam answer:**
```latex
x_1 = x_0 A = [40, 20, 20, 0]\,A = [0, 28, 20, 32]
```
[1 for the method x₀A, 1 for the values]

## 1(a)(iii) Steady state by hand [3]

**Idea:** the steady state is the distribution that **stops changing**: x = xA. Write one balance equation per depot: what's there = what flows in.

**Working:** call the shares w, x, y, z.
1. W: w = z (only Z feeds W)
2. Y: y = 0.5w
3. X: x = 0.5w + 0.4y = 0.5w + 0.2w = 0.7w
4. Z: z = x + 0.6y = 0.7w + 0.3w = w. This is consistent with step 1 ✓
5. The shares sum to 1: w + 0.7w + 0.5w + w = 3.2w = 1, so w = 1/3.2 = 0.3125

**Exam answer:**
```latex
x = xA:\ w = z,\ y = 0.5w,\ x = 0.5w + 0.4y = 0.7w,\ z = x + 0.6y = w
w(1 + 0.7 + 0.5 + 1) = 1 \Rightarrow w = \tfrac{1}{3.2}
x_{ss} = [0.3125,\ 0.21875,\ 0.15625,\ 0.3125]
```
**Check method:** power iteration. Start from any distribution, apply `x = x @ A; x = x / x.sum()` many times, and it converges to the same vector. Or take the eigenvector of `A.T` for eigenvalue 1 and normalise it to sum to 1.

[1 for the equations x = xA, 1 for the values, 1 for the check method]

## 1(b)(i) Eigenvalues and eigenvectors [3]

**Idea:** for a 2×2 matrix, use the shortcut λ² − (trace)λ + det = 0. Σ is symmetric, so its eigenvectors are perpendicular.

**Working:**
1. trace = 10 + 10 = 20, and det = 10·10 − 6·6 = 100 − 36 = 64
2. λ² − 20λ + 64 = 0. Find two numbers that multiply to 64 and add to 20: 16 and 4. So (λ − 16)(λ − 4) = 0
3. λ = 16: Σ − 16I = [[−6, 6], [6, −6]]. Row 1 gives −6x + 6y = 0, so x = y, giving v = (1, 1)/√2
4. λ = 4: Σ − 4I = [[6, 6], [6, 6]]. Row 1 gives 6x + 6y = 0, so y = −x, giving v = (1, −1)/√2
5. Check: 16 + 4 = 20 = trace ✓, 16 × 4 = 64 = det ✓, and (1, 1)·(1, −1) = 0 ✓

**Exam answer:**
```latex
\lambda^2 - 20\lambda + 64 = 0 \Rightarrow (\lambda-16)(\lambda-4) = 0 \Rightarrow \lambda_1 = 16,\ \lambda_2 = 4
v_1 = \tfrac{1}{\sqrt2}(1,1),\quad v_2 = \tfrac{1}{\sqrt2}(1,-1)
```
[1 for the eigenvalues, 1 for each eigenvector]

## 1(b)(ii) Variance kept [1]

**Idea:** each eigenvalue is the variance along its eigenvector, so the share kept is the top eigenvalue over the total.
```latex
\frac{\lambda_1}{\lambda_1 + \lambda_2} = \frac{16}{20} = 0.8 = 80\%
```

## 1(b)(iii) Whitening matrix [2]

**Idea:** whitening squeezes the "egg" of data into a round ball. U rotates onto the axes, Λ^(−1/2) shrinks each axis by its own spread, and Uᵀ rotates back.

**Working:**
1. Λ^(−1/2) = diag(1/√16, 1/√4) = diag(1/4, 1/2), so a = 1/4 and b = 1/2
2. With U = (1/√2)[[1, 1], [1, −1]]: W = [[(a+b)/2, (a−b)/2], [(a−b)/2, (a+b)/2]]
3. (a + b)/2 = (1/4 + 1/2)/2 = 3/8, and (a − b)/2 = (1/4 − 1/2)/2 = −1/8

**Exam answer:**
```latex
W = U\Lambda^{-1/2}U^\top = \begin{bmatrix} 3/8 & -1/8 \\ -1/8 & 3/8 \end{bmatrix},\qquad \mathrm{Cov}(X_w) = W^\top\Sigma W = I
```
[1 for W, 1 for "covariance = identity: unit variance, no correlation"]

## 1(c)(i) Singular values and rank [2]

**Idea:** the singular values are the square roots of the eigenvalues of AᵀA. The rank is the number of non-zero singular values.

**Working:** AᵀA = [[9, 0], [0, 16]], which is diagonal, so its eigenvalues are 16 and 9. Then σ = √16, √9 = **4, 3** (largest first). Both are non-zero, so **rank = 2**.

```latex
A^\top A = \mathrm{diag}(9, 16) \Rightarrow \sigma_1 = 4,\ \sigma_2 = 3,\ \mathrm{rank}(A) = 2
```

## 1(c)(ii) Pseudo-inverse [4]

**Idea:** A is 3×2 and not square, so there's no inverse. The pseudo-inverse "undoes A as well as possible": A⁺ = VΣ⁺Uᵀ.

**Working via the SVD:**
1. **V:** σ₁ = 4 comes from eigenvalue 16, whose eigenvector is (0, 1). σ₂ = 3 comes from (1, 0). So V = [[0, 1], [1, 0]]. **Order the columns by σ, largest first.**
2. **U:** each u = Av/σ, divided by its **own** σ.
   - u₁ = A(0, 1)/4 = (0, 0, 4)/4 = (0, 0, 1)
   - u₂ = A(1, 0)/3 = (3, 0, 0)/3 = (1, 0, 0)
   - u₃ = (0, 1, 0), the unit vector perpendicular to both
3. **Σ** = [[4, 0], [0, 3], [0, 0]] (3×2). **Σ⁺**: transpose the shape to 2×3 and invert the non-zero entries, giving [[1/4, 0, 0], [0, 1/3, 0]].
4. **U and V are orthogonal**, so their inverse is their transpose: A⁺ = VΣ⁺Uᵀ.
5. Multiply: Σ⁺Uᵀ = [[0, 0, 1/4], [1/3, 0, 0]]. Then V swaps the rows: **A⁺ = [[1/3, 0, 0], [0, 0, 1/4]]**.

**A faster check:** A has independent columns, so A⁺ = (AᵀA)⁻¹Aᵀ = diag(1/9, 1/16)·[[3, 0, 0], [0, 0, 4]] = [[1/3, 0, 0], [0, 0, 1/4]] ✓. This is the same formula as least squares.

**Exam answer:**
```latex
A^+ = V\Sigma^+U^\top,\quad \Sigma^+ = \begin{bmatrix}1/4&0&0\\0&1/3&0\end{bmatrix},\quad A^+ = \begin{bmatrix}1/3&0&0\\0&0&1/4\end{bmatrix}\ (2\times3)
```
```python
A_plus = np.linalg.pinv(A)
```
[1 for V and U, 1 for Σ⁺, 1 for the formula with the orthogonality reason, 1 for the result]

## 1(c)(iii) [1]

A⁺A = I₂, because A has full column rank, so A⁺ is a left inverse. But **AA⁺ = diag(1, 0, 1) ≠ I₃**: A's middle row is 0, so that direction is lost and can't be recovered.

---

# Question 2: Optimisation [20]

## 2(a) Normal equations [4]

**Idea:** at the minimum the slope is 0. Setting ∇f = 2Aᵀ(Ax − b) = 0 gives the normal equations AᵀAx = Aᵀb.

**Working:**
1. AᵀA = [[1, 0], [0, 9]] (A is diagonal, so square the diagonal entries)
2. Aᵀb = (1·2, 3·3) = (2, 9)
3. Solve: 1·x₁ = 2 and 9·x₂ = 9, so **x\* = (2, 1)**
4. Check: Ax\* = (2, 3) = b, so f(x\*) = 0

**Exam answer:**
```latex
A^\top A = \begin{bmatrix}1&0\\0&9\end{bmatrix},\ A^\top b = \begin{bmatrix}2\\9\end{bmatrix},\ x^* = (A^\top A)^{-1}A^\top b = \begin{bmatrix}1&0\\0&1/9\end{bmatrix}\begin{bmatrix}2\\9\end{bmatrix} = \begin{bmatrix}2\\1\end{bmatrix}
```
[1 for AᵀA, 1 for Aᵀb, 1 for setting up the equations, 1 for x\*]

## 2(b) Two gradient descent steps [5]

**Idea:** step **against** the slope: x_{k+1} = x_k − α∇f(x_k).

**Working:**

**k = 0**, x₀ = (0, 0):
- residual Ax₀ − b = (0 − 2, 0 − 3) = (−2, −3)
- Aᵀ(residual) = (1·(−2), 3·(−3)) = (−2, −9), so ∇f = 2·that = (−4, −18)
- x₁ = (0, 0) − 0.05·(−4, −18) = (0.2, 0.9)

**k = 1**, x₁ = (0.2, 0.9):
- residual Ax₁ − b = (0.2 − 2, 2.7 − 3) = (−1.8, −0.3)
- Aᵀ(residual) = (−1.8, −0.9), so ∇f = (−3.6, −1.8)
- x₂ = (0.2, 0.9) − 0.05·(−3.6, −1.8) = (0.2 + 0.18, 0.9 + 0.09) = **(0.38, 0.99)**

**Yes, it's moving towards (2, 1).**
- x₂ is nearly there: its error goes 1 → 0.1 → 0.01, multiplying by 1 − 0.05·18 = 0.1 each step.
- x₁ is slow: its error goes 2 → 1.8 → 1.62, multiplying by 1 − 0.05·2 = 0.9 each step.
- The bowl is much steeper in the x₂ direction, so x₂ gets pushed harder.

**Exam answer:**
```latex
\nabla f(x_0) = 2A^\top(Ax_0 - b) = (-4,-18)^\top,\ x_1 = x_0 - 0.05\,\nabla f(x_0) = (0.2, 0.9)^\top
\nabla f(x_1) = (-3.6,-1.8)^\top,\ x_2 = (0.38, 0.99)^\top \to x^* = (2,1)^\top
```
[1 for the update rule, 1.5 for each iteration, 1 for the "moving towards x*" comment]

## 2(c) Largest step size [2]

**Idea:** gradient descent converges only if the step isn't too big for the **steepest** direction. The curvature is given by the Hessian, 2AᵀA = diag(2, 18), so the steepest curvature is L = 18.

**Working:** convergence needs α < 2/L = 2/18 ≈ **0.111**.

**With α = 0.2:** the x₂ error is multiplied by 1 − 0.2·18 = **−2.6** at each step. Its size is greater than 1, so each step **overshoots** to the other side further than before. The iterates **oscillate and diverge**.

[1 for α < 2/18, 1 for the explanation]

## 2(d) Lagrange multiplier [5]

**Idea:** you must stay on the line x₁ + x₂ = 2, and you want the lowest point on that line. Add λ × (constraint) to the loss and set every derivative to 0.

**Working:**
1. f(x) = (x₁ − 2)² + (3x₂ − 3)², and g(x) = x₁ + x₂ − 2 = 0
2. 𝓛 = (x₁ − 2)² + (3x₂ − 3)² + λ(x₁ + x₂ − 2)
3. ∂𝓛/∂x₁ = 2(x₁ − 2) + λ = 0, so **x₁ = 2 − λ/2**
4. ∂𝓛/∂x₂ = 2·(3x₂ − 3)·3 + λ = 18x₂ − 18 + λ = 0, so **x₂ = 1 − λ/18**
5. ∂𝓛/∂λ = 0 gives back the constraint: (2 − λ/2) + (1 − λ/18) = 2, so 3 − λ(9/18 + 1/18) = 2, so λ·(10/18) = 1, so **λ = 1.8**
6. x₁ = 2 − 0.9 = **1.1**, x₂ = 1 − 0.1 = **0.9**. Check: 1.1 + 0.9 = 2 ✓

**Why it makes sense:** the unconstrained answer (2, 1) sums to 3, not 2, so we must move. Most of the move happens in x₁, because the bowl is **gentle** in x₁ and steep in x₂, so moving x₁ costs less.

**Exam answer:**
```latex
\mathcal{L} = \|Ax-b\|^2 + \lambda(x_1 + x_2 - 2)
\partial_{x_1}: 2(x_1-2) + \lambda = 0,\quad \partial_{x_2}: 18x_2 - 18 + \lambda = 0,\quad \partial_\lambda: x_1 + x_2 = 2
\Rightarrow \lambda = 1.8,\quad x^* = (1.1,\ 0.9)
```
[1 for 𝓛, 2 for the partial derivatives, 1 for λ, 1 for x\*]

## 2(e) SGD for 50 million rows [4]

**Idea:** full methods touch all 50 million rows for every step. SGD takes quick steps using one row (or a small batch) at a time.

**Exam answer (one new idea per bullet):**
- **Normal equations:** forming AᵀA costs O(Nd²) and solving it O(d³). With N = 5×10⁷ that's slow and memory-heavy, and it's unstable if AᵀA is ill-conditioned. **[1]**
- **Full GD:** each step reads all N rows, O(Nd), so even one step is expensive. **SGD** updates using one row or a mini-batch, O(d) per step, so it makes progress long before full GD has finished a single step. **[1]**
- **Memory and streaming:** SGD needs only one batch in memory at a time, so the data needn't fit in RAM, and new data can be used as it arrives. **[1]**
- **Drawback and fix:** the updates are noisy and keep wobbling around x\*. Fix this with a **decreasing learning rate** (α_t = α/t) or larger mini-batches. **[1]**

---

# Question 3: Probability [20]

## 3(a)(i) E[S] [1]

```latex
E[S] = \frac{4+6+3+5+2+4}{6} = \frac{24}{6} = 4
```

## 3(a)(ii) E[P] [2]

**Idea:** linearity of expectation: E[aS + b] = aE[S] + b. There's no need to compute each customer's points.
```latex
E[P] = E[2S + 5] = 2E[S] + 5 = 2(4) + 5 = 13 \quad \text{(linearity of expectation)}
```
[1 for the value, 1 for naming linearity]

## 3(a)(iii) Entropy [1]

**Idea:** entropy = average surprise. There are 3 lattes and 3 teas, so it's a 50/50 split, like a fair coin.
```latex
P(\text{latte}) = P(\text{tea}) = \tfrac{3}{6} = 0.5,\quad H = -2\times0.5\log_2 0.5 = 1 \text{ bit}
```

## 3(b) Conditional probabilities [5]

**Idea:** for P(A | B), keep only the rows where B is true, then count A within them.

**Working:**
- P(returned) = customers 1, 2 and 5 out of 6 = **3/6 = 0.5**
- Latte drinkers are 1, 2 and 4, and 1 and 2 returned: **P(returned | latte) = 2/3 ≈ 0.67**
- Tea drinkers are 3, 5 and 6, and only 5 returned: **P(returned | tea) = 1/3 ≈ 0.33**

**Exam answer:**
```latex
P(R) = \tfrac36 = 0.5,\quad P(R\mid\text{latte}) = \tfrac{\#(R\cap\text{latte})}{\#\text{latte}} = \tfrac23,\quad P(R\mid\text{tea}) = \tfrac13
```
**Conclusion [2]:**
- In this sample, latte drinkers return twice as often. P(R | latte) ≠ P(R), so drink and returning are **not independent** in this sample.
- **But** there are only 3 customers per group, so one customer changing would flip the result. We can't conclude a real effect without far more data or a significance test.

[3 for the three probabilities, 1 for independence, 1 for the sample-size caveat]

## 3(c) Fraud detector, Bayes [5]

**Idea:** we know P(flag | fraud) but want **P(fraud | flag)**, so Bayes flips it. The bottom line (the evidence) adds up **every** way a flag can happen.

**Working:**
1. Prior: P(F) = 0.02, P(¬F) = 0.98
2. Likelihoods: P(flag | F) = 0.9, P(flag | ¬F) = 0.05
3. Evidence by marginalisation: P(flag) = 0.9·0.02 + 0.05·0.98 = 0.018 + 0.049 = 0.067
4. Posterior: P(F | flag) = 0.018 / 0.067 ≈ **0.27**

**Natural frequencies (an easier way to see it):** imagine 10,000 transactions.
- 200 are fraud, and 180 of those get flagged.
- 9,800 are legitimate, and 490 of those get flagged.
- So 180 of the 670 flagged transactions are fraud ≈ 27%.

**Exam answer:**
```latex
P(F\mid\text{flag}) = \frac{P(\text{flag}\mid F)P(F)}{P(\text{flag}\mid F)P(F) + P(\text{flag}\mid\neg F)P(\neg F)} = \frac{0.9\times0.02}{0.9\times0.02 + 0.05\times0.98} = \frac{0.018}{0.067} \approx 0.27
```
**Comment:** even with a good detector, **about 73% of flags are false alarms**, because fraud is rare (low base rate). A flag should trigger a check, not an automatic block.

[1 prior, 1 likelihoods, 1 evidence, 1 answer, 1 comment]

## 3(d)(i) 2D normal [3]

**Idea:** one bell-shaped hill. μ is where the top is; Σ is how wide the hill is and which way it tilts.

**Exam answer:**
- **μ ∈ ℝ²**, the mean (2 numbers). **Σ ∈ ℝ²ˣ²**, the covariance: symmetric and PSD, with 3 free numbers. **Total: 5 parameters. [1]**
- **Estimate them by maximum likelihood** (choose the parameters that make the data most probable, i.e. maximise the sum of log N(xᵢ; μ, Σ)). This gives the sample mean and covariance: **[2]**
```latex
\hat\mu = \frac1N\sum_i x_i,\qquad \hat\Sigma = \frac1N\sum_i (x_i-\hat\mu)(x_i-\hat\mu)^\top
```
```python
mu = D.mean(axis=0); Sigma = np.cov(D, rowvar=False, bias=True)
```

## 3(d)(ii) Why a single normal fails, and the alternative [3]

**Idea:** a normal has **one** hill, but there are **two** rushes (morning and lunch). One bell would put its peak **between** them, at a time when hardly anyone comes in.

**Exam answer:**
- The data is **bimodal**, so a single normal puts high density where there's little data, and its fit (log-likelihood) is poor. You'd see two clusters in a scatter plot or histogram. **[1]**
- Use a **Gaussian mixture with K = 2**: p(x) = π₁N(x; μ₁, Σ₁) + π₂N(x; μ₂, Σ₂). Fit it with **EM**: the E-step computes each point's responsibilities, and the M-step does weighted MLE updates; repeat until it converges. **[1]**
- **Free parameters:** weights K − 1 = 1, means 2K = 4, covariances 3K = 6, so the total is **11**. **[1]**

---

# Question 4: Databases and Data Governance [20]

## 4(a) Blocking factor and blocks [4]

**Idea:** bfr = how many whole records fit in one block (round **down**). b = how many blocks hold all the records (round **up**).

**Working:**
- **Order:** R = 8 + 8 + 8 + 8 + 168 = 200 bytes. bfr = floor(4096/200) = floor(20.48) = **20**. b = cel(100000/20) = **5000**
- **Customer:** R = 8 + 60 + 60 = 128 bytes. bfr = floor(4096/128) = **32**. b = cel(2000/32) = cel(62.5) = **63**

**Exam answer:**
```
R_O = 200, bfr_O = floor(4096/200) = 20, b_O = cel(100000/20) = 5000
R_C = 128, bfr_C = floor(4096/128) = 32, b_C = cel(2000/32) = 63
```
[1 for each bfr, 1 for each b]

## 4(b) Nested-loop join [4]

**Idea:** load a chunk of the outer table (nB − 2 = 20 blocks at a time). For each chunk, scan the **whole** inner table. Fewer chunks means fewer scans of the inner table.

```
cost = n_outer + cel(n_outer / (nB − 2)) × n_inner
```

**Working:**
- **Customer outer:** 63 + cel(63/20)·5000 = 63 + 4·5000 = **20,063**
- **Order outer:** 5000 + cel(5000/20)·63 = 5000 + 250·63 = 5000 + 15,750 = **20,750**

**Customer outer is cheaper**, because the **smaller relation should be the outer one**. It needs only 4 chunks, so the big Order file is scanned 4 times. With Order outside, there are 250 chunks, each re-reading Customer. (They're close here because Customer just misses fitting into one chunk: 63 > 20.)

[1 for the formula, 1 for each cost, 1 for the choice with the reason]

## 4(c) Join cardinality and selectivity [2]

**Idea:** every order has exactly one customer (it's a foreign key to a primary key), so the join returns exactly one row per order.
```latex
jc = |\text{Order}| = 100{,}000,\qquad js = \frac{jc}{|O|\,|C|} = \frac{1}{|C|} = \frac{1}{2000} = 0.0005
```

## 4(d) B+ tree [3]

**Idea:** one node is one block. The internal nodes hold only keys and tree pointers (signposts), so the fan-out is high. The leaves hold keys and data pointers, plus one "next leaf" pointer.

**Working:**
- Internal: p ≤ (B + V)/(P + V) = (4096 + 8)/16 = 256.5, so **p = 256**
- Leaf: pL ≤ (B − P)/(Pr + V) = (4096 − 8)/16 = 255.5, so **pL = 255**
- 69% full: q = round(0.69·256) = 177, and qL = round(0.69·255) = 176
- 2 levels: 177 leaves × 176 = 31,152 keys. That's less than 100,000 ✗
- 3 levels: 177² = 31,329 leaves × 176 = 5,513,904 keys. That's at least 100,000 ✓, so **3 levels**
- **Search cost = 3 + 1 = 4 block accesses**: one node per level, plus the data block. For a B+ tree this is always the case.

[1 for p and pL, 1 for the number of levels, 1 for the cost]

## 4(e) Choosing data stores [3]

**Idea:** pick the store whose layout makes the question cheap.

**Exam answer:**
- **Dashboard of monthly totals:** use a **column store** (e.g. Parquet or BigQuery). The query reads only the Date and Amount columns, not Notes (168 B!) or the IDs. That's 16 of 200 bytes per row, about 8% of the data, and same-type columns compress well. Min/max block skipping can also skip the years you don't need. **[1.5]**
- **"Also bought":** use a **graph database** (e.g. Neo4j), with customers and products as nodes and "bought" as edges. "Also bought" is two hops (product → its buyers → their other products), and a graph DB follows stored edges instead of doing self-joins at query time. (A vector DB with product embeddings is also acceptable if you justify it with similarity search.) **[1.5]**

## 4(f) Fairness audit and the AI Act [4]

**Idea:** check whether the model makes more mistakes for one age group. TPR = "of the people who would repay, how many got approved". FPR = "of the people who wouldn't repay, how many got approved anyway".

**Working:**
- **Under 30:** TPR = 48/(48 + 32) = 48/80 = **0.60**. FPR = 12/(12 + 108) = 12/120 = **0.10**. Positive rate = (48 + 12)/200 = 0.30
- **30 and over:** TPR = 96/(96 + 24) = 96/120 = **0.80**. FPR = 8/(8 + 72) = 8/80 = **0.10**. Positive rate = (96 + 8)/200 = 0.52

**Criteria:**
- **Equal opportunity: violated** (TPR 0.60 vs 0.80). **40% of creditworthy under-30s are refused, against 20%** of over-30s. This is the most harmful gap here.
- **Equalised odds: violated.** The FPRs are equal (0.10), but the TPRs differ, and equalised odds needs both to be equal.
- **Demographic parity: violated** (0.30 vs 0.52). Note, though, that the share who would actually repay also differs (p = 0.4 vs 0.6), so parity isn't the right test here. **Choose the criterion by the harm.**

**EU AI Act:** this is **high risk**. Credit scoring falls under **Annex III, essential services**. So it carries strict obligations before deployment, including **Article 10** data governance (representative data, examining bias, identifying gaps), documentation, human oversight, and accuracy. GDPR compliance alone isn't enough.

[1 for the TPR and FPR values, 2 for the criteria, 1 for the AI Act level and reason]

---

# Self-marking table

| Question | Part | Max | Mine |
|---|---|---|---|
| Q1 | (a) | 7 | |
| | (b) | 6 | |
| | (c) | 7 | |
| Q2 | (a) | 4 | |
| | (b) | 5 | |
| | (c) | 2 | |
| | (d) | 5 | |
| | (e) | 4 | |
| Q3 | (a) | 4 | |
| | (b) | 5 | |
| | (c) | 5 | |
| | (d) | 6 | |
| Q4 | (a) | 4 | |
| | (b) | 4 | |
| | (c) | 2 | |
| | (d) | 3 | |
| | (e) | 3 | |
| | (f) | 4 | |
| **Total** | | **80** | |

**Common ways to lose marks:**
- leaving out the "conclude" or "comment" part
- leaving out the check line (for example, the rows sum to 1)
- writing a gradient step with a + instead of a −
- dividing u by the wrong σ
- forgetting to round up the number of blocks
- giving one idea twice in a "discuss" answer
