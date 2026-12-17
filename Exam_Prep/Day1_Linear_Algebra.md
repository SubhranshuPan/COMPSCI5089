# Day 1: Linear algebra workbook

How to use it: read the worked example, **do "Your turn" on paper**, type your answer the way you would in Moodle, then check Section 7.

Tonight: Blocks 0, 1, 2. Tomorrow: Blocks 3 to 6, then the timed question.

---

## Block 0: Typing maths (5 min)

The 2024-25 paper says NumPy-style or LaTeX are both fine and "incorrect syntax will not be penalised as long as it is clear". **Use NumPy style for matrices (faster) and LaTeX or plain text for formulas.**

| Maths | NumPy style | LaTeX |
|---|---|---|
| 2x2 matrix | `A = [[1,2],[3,4]]` | `\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}` |
| matrix product | `A @ B` | `AB` |
| transpose | `A.T` | `A^\top` |
| inverse, pseudo-inverse | `inv(A)`, `pinv(A)` | `A^{-1}`, `A^{+}` |
| L2 norm | `norm(x)` | `\|x\|_2` |
| fraction, root | `1/n`, `sqrt(x)` | `\frac{1}{n}`, `\sqrt{x}` |
| sum | `sum(x)` | `\sum_{i=1}^{n} x_i` |
| Greek | `Sigma`, `lam`, `mu` | `\Sigma`, `\lambda`, `\mu` |
| argmin | | `\arg\min_x \|Ax-b\|_2^2` |

In every answer, write **formula, then numbers, then result, then one sentence of meaning**. Method marks come from the first two.

---

## Block 1: Graphs as matrices and flow (20 min)

**Idea.** Warehouses send parcels to each other. Write a table: rows are "from", columns are "to". Multiply today's parcels by the table to get tomorrow's.

**Rules from the lecture**

- `A[i][j]` = weight of the edge from i to j. Row = from, column = to.
- `x` is a **row** vector, so tomorrow is `x1 = x0 @ A`, and after n days `xn = x0 @ A^n`.
- Row sum = 1 conserves parcels, above 1 is a source, below 1 is a sink.
- Undirected version: `A + A.T`.

**Worked example (2024-25 Q1a).** Edges: A→B 0.3, A→C 0.7, B→D 1, C→D 0.6, C→E 0.4, D→E 1, E→A 1.

```
        A    B    C    D    E
A  [[   0, 0.3, 0.7,   0,   0],
B   [   0,   0,   0,   1,   0],
C   [   0,   0,   0, 0.6, 0.4],
D   [   0,   0,   0,   0,   1],
E   [   1,   0,   0,   0,   0]]
```

Start x0 = [100, 10, 20, 0, 0]. For each site, go **down its column** and add what arrives:

- A: 1 × 0 = 0
- B: 0.3 × 100 = 30
- C: 0.7 × 100 = 70
- D: 1 × 10 + 0.6 × 20 = 22
- E: 0.4 × 20 + 1 × 0 = 8

x1 = [0, 30, 70, 22, 8]. Check: 130 parcels before, 130 after.

**The trap: "how would you calculate two days ago?"** The obvious answer is `x0 @ inv(A) @ inv(A)`. But look at the rows: row C = 0.6 × row B + 0.4 × row D. The rows are dependent, so det(A) = 0 and **A has no inverse**. Full answer:

> Going back uses x_{-2} = x_0 A^{-2}, which needs A to be invertible (det(A) ≠ 0). Here row C = 0.6 row B + 0.4 row D, so A is singular. I would use the pseudo-inverse from the SVD, x_{-2} ≈ x_0 (A^+)^2. This is only an approximation, because a singular map loses information.

**Your turn 1.** Edges: A→B 0.5, A→C 0.5, B→C 1, C→A 0.2, C→D 0.8, D→A 1. Today is x0 = [34, 20, 30, 16].

1. Write A in NumPy style. Is it conserving?
2. Find x1 by hand.
3. Write one line of NumPy for the distribution 7 days from now, and one for yesterday.
4. Find yesterday by hand. Hint: call it [a, b, c, d] and write one equation per column.

---

## Block 2: Eigenvalues and steady state (20 min)

**Idea.** Most arrows turn when a matrix hits them. An eigenvector keeps its direction and only stretches. The stretch is the eigenvalue: `A v = lambda v`.

**Recipe for a 2x2**

1. Solve det(A - λI) = 0. Shortcut: λ² - (trace)λ + (det) = 0.
2. For each λ, solve (A - λI)v = 0. One row is enough.
3. Check: the λs add up to the trace and multiply to the determinant.

**Worked example.** A = [[4, 1], [2, 3]].

- Trace 7, det 12 - 2 = 10, so λ² - 7λ + 10 = 0, (λ - 5)(λ - 2) = 0, λ = 5 and 2.
- λ = 5: -x + y = 0, so v = (1, 1). Unit length: (1, 1)/√2.
- λ = 2: 2x + y = 0, so v = (1, -2). Unit length: (1, -2)/√5.
- Check: 5 + 2 = 7, 5 × 2 = 10. Good.

**Steady state.** The distribution that stops changing: **x = xA**. That is an eigenvector with λ = 1. Because x is a row vector, use the eigenvectors of **A.T** in NumPy.

Using Block 1's graph, write one equation per column, with a for site A, and so on:

- B: b = 0.3a
- C: c = 0.7a
- D: d = b + 0.6c = 0.3a + 0.42a = 0.72a
- E: e = 0.4c + d = 0.28a + 0.72a = a
- Total: a(1 + 0.3 + 0.7 + 0.72 + 1) = 3.72a. Shares must add to 1, so a = 1/3.72.

Steady state = [0.269, 0.081, 0.188, 0.194, 0.269]. With 130 parcels, multiply by 130.

**Two ways to calculate it (worth 3 marks in 2024-25)**

```python
# 1. Power iteration: keep applying A until x stops changing
x = np.ones(5) / 5
for _ in range(1000):
    x = x @ A
    x = x / x.sum()

# 2. Eigendecomposition: eigenvector of A.T with eigenvalue 1
w, v = np.linalg.eig(A.T)
k = np.argmin(np.abs(w - 1))
s = np.real(v[:, k])
s = s / s.sum()
```

**Your turn 2.**

1. Find the eigenvalues and unit eigenvectors of [[5, 2], [2, 2]] by hand. Check with trace and det.
2. Find the steady state of the graph in Your turn 1 by hand.
3. In one sentence: what does an eigenvalue of 0 tell you about a matrix?

**Stop here tonight.**

---

## Block 3: Covariance, PCA and whitening (30 min)

**Idea.** A cloud of data is a stretched, tilted egg. Covariance describes the egg. PCA finds its long axis. Whitening turns it into a round ball.

For X with N rows (samples) and d columns (features):

| Step | Formula | Shape if X is 100 x 10 |
|---|---|---|
| 1. mean | mu = np.mean(X, axis=0) | (10,) |
| 2. centre | Xc = X - mu | 100 x 10 |
| 3. covariance | Sigma = Xc.T @ Xc / (N - 1) | 10 x 10 |
| 4. decompose | Sigma = U Λ U^T | U is 10 x 10, Λ is 10 x 10 diagonal |
| 5. inverse root | W = U Λ^(-1/2) U^T | 10 x 10 |
| 6. whiten | Xw = Xc @ W | 100 x 10 |

That table with one line per step is a full answer to 2023-24 Q1(a), 6 marks.

**PCA** stops after step 4: keep the top k eigenvectors V (10 x k) and project, P = Xc @ V (100 x k). Variance kept = those k eigenvalues / sum of all eigenvalues.

**Two versions of W.** The lecture and the revision lab use W = U Λ^(-1/2) U^T (called ZCA). The handout uses W = Λ^(-1/2) U^T (called PCA whitening; it does not rotate back). Both give covariance I. Use the first, unless the question says otherwise.

**Worked example.** X = [[5,3],[1,-1],[4,0],[2,2]].

1. mu = (12/4, 4/4) = (3, 1).
2. Xc = [[2,2],[-2,-2],[1,-1],[-1,1]].
3. Xc.T @ Xc = [[10,6],[6,10]]. Divide by N - 1 = 3: Sigma = [[10/3, 2],[2, 10/3]].
4. Trace 20/3, det 100/9 - 4 = 64/9, so λ = 16/3 and 4/3. Eigenvectors (1,1)/√2 and (1,-1)/√2.
5. Λ^(-1/2) = diag(√3/4, √3/2) = diag(0.433, 0.866).
   W = [[(0.433 + 0.866)/2, (0.433 - 0.866)/2], [same, same]] = [[0.650, -0.217], [-0.217, 0.650]].
6. The first principal component keeps (16/3)/(20/3) = 80% of the variance.

```python
mu = np.mean(X, axis=0)
Xc = X - mu
Sigma = np.cov(X, rowvar=False)
lam, U = np.linalg.eigh(Sigma)
W = U @ np.diag(1 / np.sqrt(lam)) @ U.T
Xw = Xc @ W        # np.cov(Xw, rowvar=False) is the identity
```

**Explain it (2023-24 Q1b).** Height in metres varies by about 0.1, weight in pounds by about 30. Distances are then almost all weight. Whitening gives both unit variance and removes their correlation, so each counts equally. Good before kNN, clustering or gradient descent. Bad when the original units or the correlation itself are what you care about, or when a direction has almost no variance (dividing by a tiny number blows up noise).

**Your turn 3.** X = [[7,5],[1,-1],[5,1],[3,3],[4,2]].

1. Find mu, Xc and Sigma.
2. Find the eigenvalues, eigenvectors and W.
3. Project the data onto the first principal component. What share of the variance does it keep?

---

## Block 4: SVD and pseudo-inverse (25 min)

**Idea.** Any matrix = rotate, stretch, rotate: `A = U Σ V^T`. To undo it, do the steps backwards.

For A of shape m x n: U is m x m, Σ is m x n, V is n x n. Singular values are never negative and are listed largest first.

**Recipe**

1. Compute A.T @ A. Its eigenvalues are σ², its eigenvectors are the columns of **V**.
2. For each non-zero σ: u = A v / σ. These are columns of **U**.
3. If U is short of columns, add unit vectors perpendicular to the ones you have.

**Worked example (2022-23 Q1c).** A = [[1,0],[0,0],[0,0]].

1. A.T @ A = [[1,0],[0,0]], so σ² = 1 and 0, V = I (2 x 2).
2. u1 = A(1,0)/1 = (1,0,0). Fill in (0,1,0) and (0,0,1), so U = I (3 x 3).
3. Σ = [[1,0],[0,0],[0,0]]. Check the shapes: (3x3)(3x2)(2x2) = 3x2.

**Pseudo-inverse (2024-25 Q1c).** A+ = V Σ+ U^T. To build Σ+: transpose the shape of Σ, then replace each non-zero σ by 1/σ. Zeros stay zero.

Given U = [[0,1],[1,0]], Σ = [[1.5,0,0],[0,0.5,0]], V = [[0,1,0],[1,0,0],[0,0,1]]:

- Singular values: 1.5 and 0.5.
- Why the formula works: (U Σ V^T)+ = (V^T)+ Σ+ U+. U and V are orthogonal, so U+ = U^T and (V^T)+ = V.
- Σ+ = [[2/3,0],[0,2],[0,0]], shape 3 x 2.
- A+ = V Σ+ U^T = [[2,0],[0,2/3],[0,0]], shape 3 x 2.

**Your turn 4.** B = [[0,2],[1,0],[0,0]].

1. Find U, Σ and V by hand, then multiply back to check.
2. Find B+. What shape is it?
3. What are the eigenvalues and the singular values of diag(3, -2)?

---

## Block 5: Finding a matrix from points; rank and singular (20 min)

**Idea.** If you know where two arrows land, you know the whole matrix, as long as the two arrows do not lie on the same line through the origin.

**Quick method.** Put the points side by side as **columns**: M [P Q] = [P' Q'], so M = [P' Q'] [P Q]^(-1).

2x2 inverse: [[a,b],[c,d]]^(-1) = 1/(ad - bc) × [[d,-b],[-c,a]].

**Worked example (2023-24 Q1c, points read from the figure).** P = (4,5) → (5,1), Q = (3,4) → (2,3).

- S = [[4,3],[5,4]], det = 16 - 15 = 1, inverse = [[4,-3],[-5,4]].
- M = [[5,2],[1,3]] @ [[4,-3],[-5,4]] = [[10,-7],[-11,9]].
- Check: MP = (40 - 35, -44 + 45) = (5, 1). Good.

**Handout method.** Stack the four unknowns into one vector and solve a 4x4 system. Know this one too: it extends to more points.

```python
K = np.array([[p1, p2, 0, 0], [0, 0, p1, p2], [q1, q2, 0, 0], [0, 0, q1, q2]])
y = np.array([pp1, pp2, qq1, qq2])
M = np.linalg.solve(K, y).reshape(2, 2)
```

**Third point R (2023-24 Q1c ii).** Now there are 6 equations and 4 unknowns. K is 6 x 4, not square, so it has no inverse, and there may be no exact M. Use least squares: argmin ||K m - y||², solved by m = pinv(K) @ y.

**Words that mean the same thing** for a square matrix: singular = det is 0 = no inverse = at least one eigenvalue is 0 = at least one singular value is 0 = rank below n = rows are dependent.

- Rank = number of non-zero singular values.
- Condition number = largest σ / smallest σ. Huge means nearly singular, so inverting amplifies rounding errors.
- Positive definite = symmetric with all eigenvalues above 0. A covariance matrix is always positive **semi**-definite (all ≥ 0).

**Your turn 5.**

1. P = (1,2) → (4,3), Q = (1,3) → (5,5). Find M and check it.
2. Why does the method fail for P = (2,4), Q = (4,8)?
3. What is the rank of [[1,2,3],[2,4,6],[0,1,1]]?

---

## Block 6: Vectors, norms and similarity (15 min)

| Norm | Meaning | For x = (3, -4, 0) |
|---|---|---|
| L0 | how many non-zeros | 2 |
| L1 | sum of absolute values | 7 |
| L2 | straight-line length | 5 |
| L-inf | largest absolute value | 4 |

Cosine similarity = a·b / (||a|| ||b||). It compares direction and ignores length, so a long and a short document on the same topic still match.

**kNN (2022-23 Q1a).** Distances from (173, 62) to U1..U6: 3.61, 2.24, 1, 2, 5.39, 4.47. The three nearest are U3 (M), U4 (L), U2 (M). Majority vote: **M**.

**Closest item in NumPy (2020-21 Q1a):** `i = np.argmin(np.linalg.norm(X - x_new, axis=1))`. It computes one distance per row, so the cost grows linearly with the number of rows.

**High dimensions.** Space becomes empty, distances become almost equal, and histograms need impossibly many bins.

**Your turn 6.**

1. Cosine similarity of (3,4,0) and (4,3,0)?
2. A term-count vector has L0 norm 12. What does that mean in plain English?
3. X is 500 x 8. What shape are `X.mean(axis=0)`, `X.T @ X` and `X @ X.T`?

---

## Timed question: 2024-25 Q1 (20 marks, 30 min)

Open the paper, close this file, and **type** the whole answer. You have now seen every part. Then mark yourself against Blocks 1, 2 and 4.

---

## 7. Answers

**1.** (1) `A = [[0,0.5,0.5,0],[0,0,1,0],[0.2,0,0,0.8],[1,0,0,0]]`. Every row sums to 1, so yes.
(2) A: 0.2×30 + 16 = 22. B: 0.5×34 = 17. C: 0.5×34 + 20 = 37. D: 0.8×30 = 24. x1 = [22, 17, 37, 24], total 100.
(3) `x7 = x0 @ np.linalg.matrix_power(A, 7)` and `x_prev = x0 @ np.linalg.inv(A)`. Here det(A) = -0.4, so the inverse exists.
(4) B: 0.5a = 20, a = 40. C: 0.5a + b = 30, b = 10. D: 0.8c = 16, c = 20. A: 0.2c + d = 34, d = 30. Yesterday = [40, 10, 20, 30].

**2.** (1) Trace 7, det 6: λ² - 7λ + 6 = 0, λ = 6 and 1. λ = 6: -x + 2y = 0, v = (2,1)/√5. λ = 1: 2x + y = 0, v = (1,-2)/√5. The signs may be flipped. They are perpendicular because the matrix is symmetric.
(2) b = 0.5a, c = 0.5a + b = a, d = 0.8c = 0.8a. Total 3.3a = 1. Steady state = [0.303, 0.152, 0.303, 0.242].
(3) It flattens one direction to nothing, so det = 0 and it cannot be inverted.

**3.** (1) mu = (4, 2). Xc = [[3,3],[-3,-3],[1,-1],[-1,1],[0,0]]. Xc.T @ Xc = [[20,16],[16,20]], divided by 4: Sigma = [[5,4],[4,5]].
(2) λ = 9 and 1, vectors (1,1)/√2 and (1,-1)/√2. Λ^(-1/2) = diag(1/3, 1). W = [[2/3,-1/3],[-1/3,2/3]].
(3) Xc @ (1,1)/√2 = [4.24, -4.24, 0, 0, 0]. Kept: 9/10 = 90%.

**4.** (1) B.T @ B = [[1,0],[0,4]], so σ = 2 and 1. v1 = (0,1), v2 = (1,0), V = [[0,1],[1,0]]. u1 = B v1/2 = (1,0,0), u2 = B v2/1 = (0,1,0), u3 = (0,0,1), so U = I. Σ = [[2,0],[0,1],[0,0]].
(2) Σ+ = [[1/2,0,0],[0,1,0]]. B+ = V Σ+ U^T = [[0,1,0],[0.5,0,0]], shape 2 x 3.
(3) Eigenvalues 3 and -2. Singular values 3 and 2: size only, no sign.

**5.** (1) S = [[1,1],[2,3]], det 1, inverse [[3,-1],[-2,1]]. M = [[4,5],[3,5]] @ [[3,-1],[-2,1]] = [[2,1],[-1,2]]. Check: M(1,2) = (4,3), M(1,3) = (5,5).
(2) Q = 2P, so det(S) = 0. Both points carry the same information, and there is no unique M.
(3) Row 2 = 2 × row 1, and row 3 is independent of them. Rank 2.

**6.** (1) (12 + 12)/(5×5) = 0.96. (2) The document has 12 different words. (3) (8,), (8, 8), (500, 500).
