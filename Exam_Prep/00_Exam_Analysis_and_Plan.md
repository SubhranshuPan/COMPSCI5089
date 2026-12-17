# IDSS exam (Friday 18 Dec 2026): paper analysis and plan

Built from the 6 past papers (2019-20 to 2024-25), both revision labs, the linear algebra handout, your lectures and labs 0-7.

## 1. What the exam has looked like

| Year | Shape | Linear algebra | Optimisation | Probability | Databases |
|---|---|---|---|---|---|
| 2019-20 | 3 Q, 60 marks, on paper | matrix form of equations, eigendecomposition | define the problem, gradient descent (GD) update, convergence | 2D normal, parameter shapes | blocks, file types, nested-loop join, index join |
| 2020-21 | 3 Q, 60, online | normalising, distances, pseudo-inverse, PCA to 3D | formulate "find x so f(x) = g" | Bayes: medical test, prevalence, vaccine | blocks, range query + join |
| 2021-22 | 3 Q, 60, online | document vectors, norms, cosine, Gaussian contours, PCA | SGD derivation, polynomial fit, learning rate | cards: counting, expected payout, decisions | blocks, range query + join |
| 2022-23 | 4 Q, 60, online | L2 distance + kNN, covariance, PCA, SVD, determinant | least squares set-up, parameters, constraints | empirical distribution, normal, Gaussian mixture | blocks, file choice, 3-way join |
| 2023-24 | 4 Q, 80, online | whitening, find M from points | read a contour plot, name the algorithm, local minima | expectation, conditional probability, independence | blocks, nested-loop join, selection cardinality |
| 2024-25 | 4 Q, 80, online, 2 h | graph matrix, steady state, SVD, pseudo-inverse | normal equations, 2 GD steps, SGD, Lagrange | 2D normal, mixture, Bayes with gaze data | blocks, join cardinality, vector database |

The last three papers have **4 equal questions, one per strand, answer all**. The December 2025 revision lab has the same four strands.
So every strand is worth about 25%, and none can be skipped. At 80 marks in 2 hours you get **1.5 minutes per mark**: 30 minutes per question.

**Confirmed 2026-12-15: this year is CLOSED BOOK, 90 minutes.** If it is still 4 questions, that is about **22 minutes per question**. If it is still 80 marks, that is about 1.1 minutes per mark. Consequences: memorise the formula sheet and the NumPy function names; past papers were open book, so expect fewer "look it up" parts and more short derivations by hand; practise at speed.

## 2. Prediction for Friday

This is my reading of the pattern, not inside information. Both lecturers write "the actual exam questions will be different".

| Strand | Very likely | Likely | Could surprise you |
|---|---|---|---|
| Linear algebra | covariance + whitening; eigenvalues or SVD of a small matrix by hand | graph flow and steady state; find M; pseudo-inverse | rank, positive definite, condition number |
| Optimisation | least squares: normal equations, GD steps by hand | turn a story into argmin L(theta); SGD, learning rate, local minima; penalty or Lagrange | Hessian and critical points, momentum, simulated annealing, genetic algorithms |
| Probability | Bayes with the evidence worked out by summing; expectation | normal parameters and their shapes; maximum likelihood; mixtures | entropy, MCMC, posterior predictive |
| Databases | blocking factor and number of blocks (**in all 6 papers**); nested-loop join, both orders (5 of 6) | selectivity and cardinality; primary and multilevel index | B+ tree fan-out and levels (in your Lab 7, never yet the main question); choosing a data store |

Question style: about half is calculation, half is "explain", "justify" or "when would this fail". Very little needs running code.

## 3. Four-day plan

Adjust the hours to your day. Keep the order.

| When | Work | Done when |
|---|---|---|
| **Mon night (now)** | Workbook Blocks 0, 1, 2 (45 min) | you can get a steady state by hand |
| **Tue** | Linear algebra Blocks 3-6, then 2024-25 Q1 timed. Optimisation (lectures 4, 5) | 2024-25 Q1 and Q2 each done in 30 min |
| **Wed** | Probability (lectures 6, 7, 8). Databases part 1: blocks, indexes, joins | revision lab Q3 and Q4 without looking |
| **Thu** | Databases part 2: selectivity, B+ trees, data stores. Then one full 2-hour mock, typed. Fix what it exposes. | mock marked, gaps patched |
| **Fri** | One-page formula sheet only. No new topics. | exam |

## 4. Coverage checklist

Tick an item only when you can do it without notes.

**Linear algebra (L1, L2):** [ ] norms L0, L1, L2, L-inf [ ] cosine, kNN [ ] curse of dimensionality [ ] matrix shapes, transpose rule [ ] covariance [ ] adjacency matrix, flow, sources and sinks [ ] matrix powers [ ] power iteration [ ] eigenvalues by hand [ ] steady state [ ] PCA [ ] low-rank approximation [ ] trace, determinant, definiteness [ ] inverse, singular [ ] linear systems [ ] SVD [ ] pseudo-inverse [ ] rank, condition number [ ] whitening

**Optimisation (L4, L5):** [ ] parameters, objective, constraints [ ] penalty vs constrained, Lagrange [ ] convexity, local and global minima [ ] least squares [ ] grid, random, hill climbing, annealing, genetic, ant colony [ ] convergence [ ] gradient, Jacobian, Hessian [ ] gradient descent, step size, Lipschitz [ ] autodiff [ ] SGD, momentum, restarts [ ] critical points [ ] Newton

**Probability (L6-L8):** [ ] axioms, PMF, PDF, CDF [ ] Bayesian vs frequentist [ ] expectation [ ] empirical distribution [ ] joint, marginal, conditional [ ] Bayes, evidence, natural frequencies [ ] odds, log-likelihood [ ] entropy [ ] normal, central limit theorem, multivariate normal [ ] Monte Carlo [ ] estimators, MLE, mixtures [ ] Bayesian inference, MCMC, posterior predictive [ ] linear regression three ways

**Databases (L9-10):** [ ] heap, sequential, hash files [ ] blocking factor, blocks [ ] primary, clustering, secondary index [ ] multilevel index [ ] B and B+ trees [ ] external sort [ ] SELECT strategies [ ] naive, nested-loop, index, sort-merge, hash join [ ] selectivity, cardinality [ ] plan choice [ ] ACID, BASE, CAP [ ] key-value, column, graph, vector, document stores

## 5. Things to find on Moodle or ask about

I could not open the course page: it needs your university login. Please look for:

1. ~~Open or closed book this year?~~ **Answered: closed book, 90 minutes.** All five papers from 2020-21 to 2024-25 say "open book, online". Do not assume that still holds: until you know, prepare as if it is closed book.
2. Date, start time, length, number of marks, and whether a calculator or Python is allowed.
3. **The 2025-26 paper.** You have papers only up to 2024-25.
4. This year's revision lab. The one you have is dated 4 December 2025.
5. Solutions for 2019-20, 2022-23, 2023-24 and 2024-25. You only have them for 2020-21 and 2021-22.
6. Any "Lecture 3" file, and an earlier database lecture on file storage. Lecture 9 opens with a *recap* of heap, sequential and hash files, and two past papers ask for their costs.

## 6. Mistakes in the official material

I recomputed these. Do not learn the wrong version.

| Where | Printed | Correct |
|---|---|---|
| Handout Q7, eigenvector for 5.56 | (0.85, 0.53) | (0.788, 0.615); the other is (-0.615, 0.788) |
| Lecture 2 notebook, SVD and eigenvectors | A^T A gives U, A A^T gives V | **A^T A gives V, A A^T gives U** (the handout has it right) |
| 2020-21 Q2(a)(i), P(D given negative) | 0.009 | 3/92 = 0.033 |
| 2020-21 Q2(b), P(D given vaccine group) | 0.0024, efficacy 93.6% | 0.7(0.002) + 0.01(0.998) = 0.0114, efficacy 69.7% |
| 2020-21 Q3(b), M outer | 812 + 40 x 100 = 4812 | ceil(812/20) = 41, so 4912 |
| 2021-22 Q1(c), gradient descent update | theta + alpha x gradient | theta **minus** alpha x gradient |
| 2021-22 Q2(a)(iii), P(diamond) | 1/8 | 8/32 = 1/4 |
| 2021-22 Q3(b)(ii), P outer | 1013 + 50 x 125 = 7263 | ceil(1013/20) = 51, so 7388 |
| Revision lab Q4(d) | log2(1985) | log2(1875); the answer, 11, is still right |
