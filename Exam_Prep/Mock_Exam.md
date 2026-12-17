# IDSS Mock Exam (COMPSCI5089)

**Time: 90 minutes. Closed book. Answer ALL four questions. Total: 80 marks.**

Type your answers as you would in Moodle: LaTeX or NumPy-style code. Incorrect syntax is not penalised as long as it is clear, for example `[[1,0],[0,1]]` or `inv(A)`. You may use `floor(x)` and `cel(x)` for rounding.

Budget about **1 minute per mark**. Do not open `Mock_Exam_Solutions.md` until you have finished.

---

## Question 1: Linear Algebra [20 marks]

**(a)** A delivery company moves parcels between four depots W, X, Y and Z. Each day:

| From | To | Share |
|---|---|---|
| W | X | 0.5 |
| W | Y | 0.5 |
| X | Z | 1 |
| Y | X | 0.4 |
| Y | Z | 0.6 |
| Z | W | 1 |

(i) Give the adjacency matrix A of this graph, ordered W, X, Y, Z. Make sure that the edge weights are encoded correctly. **[2]**

(ii) At t = 0 the parcels are distributed as W = 40, X = 20, Y = 20, Z = 0. What is the distribution at t = 1? **[2]**

(iii) Find the steady state of this process **by hand**, as shares that sum to 1. State one numerical method you could use to check your answer. **[3]**

**(b)** The covariance matrix of a 2D data set is

```
Sigma = [[10, 6],
         [ 6, 10]]
```

(i) Find the eigenvalues and unit eigenvectors of Sigma. **[3]**

(ii) What share of the total variance is kept if the data is projected onto the first principal component? **[1]**

(iii) Compute the whitening matrix W = U Λ^(-1/2) U^T. What is the covariance of the whitened data? **[2]**

**(c)** Consider the 3×2 matrix

```
A = [[3, 0],
     [0, 0],
     [0, 4]]
```

(i) What are the singular values and the rank of A? Show how you obtained them. **[2]**

(ii) Compute the pseudo-inverse A⁺, explaining the steps. **[4]**

(iii) Is A⁺A equal to the identity? Is AA⁺? Explain in one sentence. **[1]**

---

## Question 2: Optimisation [20 marks]

You are given the least squares problem: minimise f(x) = ‖Ax − b‖², with x ∈ ℝ² and

```
A = [[1, 0],      b = [2, 3]
     [0, 3]]
```

Hint: ∇f(x) = 2Aᵀ(Ax − b).

**(a)** Solve the problem using the normal equations to find x*. Show all steps. **[4]**

**(b)** Starting from x₀ = (0, 0) with step size α = 0.05, perform **two** iterations of gradient descent. Is the method moving towards x*? **[5]**

**(c)** What is the largest step size α for which gradient descent is guaranteed to converge on this problem? Explain what would happen with α = 0.2. **[2]**

**(d)** Now add the constraint x₁ + x₂ = 2. Solve the constrained problem using a Lagrange multiplier. Give x* and λ. **[5]**

**(e)** The same model must now be fitted on a data set with 50 million rows. Explain why stochastic gradient descent would be preferred to the normal equations and to full gradient descent. Give one drawback of SGD and how to address it. **[4]**

---

## Question 3: Probability [20 marks]

A café records six customers:

| Customer | Spend (£) | Drink | Returned within a week |
|---|---|---|---|
| 1 | 4 | latte | yes |
| 2 | 6 | latte | yes |
| 3 | 3 | tea | no |
| 4 | 5 | latte | no |
| 5 | 2 | tea | yes |
| 6 | 4 | tea | no |

**(a)**

(i) Compute the expected spend E[S]. **[1]**

(ii) Loyalty points are computed as P = 2S + 5. Compute E[P], and name the property you used. **[2]**

(iii) Compute the entropy, in bits, of the drink type (latte or tea) in this sample. **[1]**

**(b)** From the table, estimate:

- P(returned)
- P(returned | latte)
- P(returned | tea)

What can you conclude? Are "drink" and "returned" independent in this sample? **[5]**

**(c)** The café's card payments are screened by a fraud detector. 2% of transactions are fraudulent. The detector flags 90% of fraudulent transactions and 5% of legitimate ones. A transaction is flagged. What is the probability that it is fraudulent? Show all steps, and comment on the result. **[5]**

**(d)** The café models each customer's (arrival time, spend) as a 2D normal distribution.

(i) How is this distribution parametrised? State the dimension of each parameter, and how you would estimate them from data. **[3]**

(ii) Arrivals cluster around a morning rush and a lunch rush. Why is a single normal a poor model here, and what would you use instead? How many free parameters does your alternative have? **[3]**

---

## Question 4: Databases and Data Governance [20 marks]

An online shop stores two relations. The disk block size is B = 4096 bytes.

- **Order**(OrderId 8 B, CustomerId 8 B, Date 8 B, Amount 8 B, Notes 168 B), with 100,000 records
- **Customer**(CustomerId 8 B, Name 60 B, Email 60 B), with 2,000 records

Order.CustomerId is a foreign key to Customer.CustomerId (the primary key).

**(a)** Compute the blocking factor and the number of blocks for each relation. **[4]**

**(b)** The memory can hold nB = 22 blocks, and (nB − 2) blocks are used for the outer relation. Compute the cost of a nested-loop join of Order and Customer with each relation as the outer one. Which is cheaper, and why? **[4]**

**(c)** Estimate the join cardinality and the join selectivity of Order ⋈ Customer on CustomerId. **[2]**

**(d)** A B+ tree index is built on Order.OrderId, with key size 8 B, tree pointer 8 B and data pointer 8 B. Compute the internal order p and the leaf order pL. Assuming nodes are 69% full, how many levels are needed for the 100,000 orders, and what is the search cost in block accesses? **[3]**

**(e)** The shop also wants (1) a dashboard of total sales per month over five years of orders, and (2) a "customers who bought this also bought…" feature based on following purchase links. Which type of data store would you use for each? Justify. **[3]**

**(f)** The shop uses an AI model to approve customer credit. An audit on 200 applicants per age group gives the following ("positive" = approve; "actually positive" = the customer would repay):

| Group | TP | FN | FP | TN |
|---|---|---|---|---|
| Under 30 | 48 | 32 | 12 | 108 |
| 30 and over | 96 | 24 | 8 | 72 |

Compute the TPR and FPR for each group. Which of equal opportunity, equalised odds and demographic parity are violated? Under the EU AI Act, what risk level is this system and why? **[4]**

**END OF MOCK**
