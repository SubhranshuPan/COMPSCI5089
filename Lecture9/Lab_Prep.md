# Lab Prep Pack: Indexing and Query Optimisation (Lecture 9, PDF pages 1-88)

How to use this: go top to bottom. Every block is **plain-language version → maths → code → one check question**. Answers to check questions and drills are in Part 7. Every code snippet in this file was run, and the toolkit reproduces **every number printed on the slides** (7,500 blocks, 28 index blocks, 751, 4,125, 1,099, 65,535, 255,507, 6,000 / 4,010 / 260 / 2,010 / 6,030, ...). Page numbers below are **PDF page numbers**, not the footer numbers on the slides (the footer drifts by 1-2).

**What I have and haven't seen**
- I read PDF pages 1-88 (text, plus the formula and tree slides as images) and your completed `Lab06.ipynb`.
- I have **not** seen the last lab's notebook. Part 2 is a prediction from the lecture and from how Lab 6 was built. Practise the *skills*; don't expect these exact questions.
- PDF pages 89-120 (key-value, column, graph, vector stores) are **not** covered, because you said pages up to 88. If the lab has a short-answer question on those, you'll need that section separately.

---

## Part 0: Plan (about 3.5 hours)

| Time | Block | Goal |
|---|---|---|
| 10 min | 0-1 | Block accesses, `ceil` and `floor` without float bugs |
| 15 min | 2 | Primary index (sparse, one entry per **block**) |
| 15 min | 3 | Clustering index (one entry per **distinct value**) |
| 15 min | 4 | Secondary index (dense, one entry per **record**) |
| 15 min | 5 | Multilevel index (index of an index) |
| **25 min** | **6** | **B tree vs B+ tree: order, capacity, blocks** |
| 10 min | 7 | External sorting |
| 15 min | 8 | SELECT strategies S1-S7 |
| **25 min** | **9** | **Join cost formulas (most likely marks)** |
| **25 min** | **10** | **Join algorithms written in Python** |
| 15 min | 11 | B / B+ tree search and range query in Python |
| 10 min | 12 | Query optimisation theory (short answers) |
| 45 min | Part 5 | Drills: close this file, retype from memory |
| 10 min | Part 8 | Checklist |

Short on time? Do **1, 2, 5, 6, 9, 10** first. Those are the calculation and code marks.

---

## Part 1: What Lab 6 tells you about the format

| What Lab 6 did | What it means for the last lab |
|---|---|
| Task 0: `student_id` (8 chars) + signature, 0 marks | Do it first. Run its test cell. |
| 20 marks: **10 visible, 10 hidden** | Half the marks are invisible until grading. A green tick is not the end. |
| "We will test your solution on multiple instances so you cannot hardcode" | In a calculation lab this means: **write functions that take `r, R, B, V, P` as arguments**. Hidden tests will almost certainly call them with different numbers. Never type `7500` into an answer. |
| "Do not import additional python packages in your answers" | No `import math`, no `from bisect import ...`. `np` is already imported, so `np.ceil`, `np.floor`, `np.log2` are fine. The helpers in Block 0 need nothing at all. |
| Numeric tests: `check_scalar(value, '0xhash', tol=1)` and `check_hash(array, (shape, number))` | They compare to a stored answer. A block count that is off by **one** (forgot the `+1` data block, `floor` instead of `ceil`) fails. |
| Fixed names and signatures (`guess()`, `neighbour(theta)`, `cross_nllik(theta, data, pdf)`) | **Keep names, argument order and return type exactly.** A different return type (tuple vs dict vs number) fails silently. |
| `np.random.seed(42)` set outside your code, "DO NOT MODIFY" | Never call `np.random.seed` inside your function. |
| Sanity-check cells ("should return a positive number", "increases as you add observations") | They tell you the property the hidden test also checks. Read them as hints. |
| Final step: Restart Kernel and Run All, check marks summary, upload to Moodle before the session ends | Do this 10 minutes before the end. |

**Your Lab 6 slips, translated to this lab.** You lost marks on `llik_misfit` (you computed a sum where the question meant a mean) and on convergence. The common root: *answering a slightly different question from the one asked*. Here that becomes: "cost of the index search **plus the data block**", "one entry per block vs per record", "which relation is the outer loop". Before every answer, underline the one noun the question is about.

---

## Part 2: Predicted task types

Ranked by how likely I think they are.

| # | Likely task | Skill | Block |
|---|---|---|---|
| 1 | Given `r, R, B, V, P`: compute `bfr`, `b`, `ibfr`, index blocks, **cost** of lookup with each index type | Pure formulas, `ceil`/`floor` | 1-5 |
| 2 | Number of levels `t` of a multilevel index; cost `t+1` | A small loop | 5 |
| 3 | **Order** `p`, `pL` of a B tree / B+ tree for a block size; capacity at 69% full | Inequalities, `//` | 6 |
| 4 | Join cost for 2-3 strategies; **which is cheapest** | Plug into formulas | 9 |
| 5 | Implement a join (nested loop / hash / merge) on lists of tuples | Loops, dictionary or buckets | 10 |
| 6 | Search a B+ tree and count block accesses; a range query | Tree walk | 11 |
| 7 | External sort cost or simulate the merge passes | Run formation + merge | 7 |
| 8 | Short answers: why B+ beats B, why not hash for ranges, selection pushdown | Theory | 6, 8, 12 |

---

## Block 0: Three helpers that remove float bugs (5 min)

**Plain version.** Computers are blocks-of-books machines: you can only carry whole shelves. So "how many shelves do I need for 7,501 books of 40 per shelf?" is *round up* (188), and "how many books fit on a shelf?" is *round down*. Get one rounding direction wrong and you're off by one.

**Rule.** *Capacity per block* → **floor** (`//`). *Number of blocks needed* → **ceil**.

**Float trap (real).** `np.ceil(np.log(125)/np.log(5))` returns **4**, but 5³ = 125 so the answer is **3**. The float is `3.0000000000000004`. I found 22 such cases when testing bases 2-39 with 1-7 levels. So: never compute `ceil(log_m(b))` with floats. Use the loop in Block 5, and for base 2 use the exact bit trick below.

```python
def ceil_div(a, b):
    return -(-a // b)                 # exact integer ceiling, no floats

def ceil_log2(n):
    return (n - 1).bit_length()       # exact ceil(log2(n)) for n >= 1

def search_cost(blocks):
    return max(1, ceil_log2(blocks))  # binary search over `blocks` blocks, at least 1 read
```

`search_cost` has the `max(1, ...)`: a 1-block index still costs **1** read (the slide counts it: "1 + 750 = 751" on p.16), but `log2(1) = 0`.

**Check:** `ceil_div(7500, 273)` and `ceil_log2(1099)`? (answers in Part 7)

---

## Block 1: Blocks, file size, linear and binary search (10 min)

**Plain version.** The disk hands you one block at a time, so cost = **number of blocks touched**, not number of records read. Linear scan: on average you find your record halfway, so `b/2`. Binary search on a *sorted* file: cut the pile in half each time, `log2(b)` blocks.

**Maths (p.11).**
- `bfr = floor(B / R)` records per block
- `b = ceil(r / bfr)` blocks in the file
- Linear search, key equality: `b/2` expected (stop at the hit). If it is a non-key value you must scan on, `b`.
- Binary search, file sorted on the field: `ceil(log2 b)`
- Binary search on an **unsorted** file: sort first, then search: `log2(b) + 2b + 2b·log_M(L)` (p.64)

```python
def file_stats(r, R, B):
    bfr = B // R                      # records per block (floor)
    b = ceil_div(r, bfr)              # blocks in the file (ceil)
    return bfr, b

bfr, b = file_stats(300000, 100, 4096)
print(bfr, b, b / 2, ceil_log2(b))    # 40 7500 3750.0 13
```

**Check:** r = 1,000, R = 300 bytes, B = 1,000 bytes. What are `bfr` and `b`? (Part 7)

---

## Block 2: Primary index, sparse (15 min)

**Plain version.** The file is sorted by SSN. The index is like a table of contents that lists **only the first SSN on each page**. To find an SSN, search the (much shorter) table of contents, then open exactly one page.

**Maths (pp.8-13).**
- Entry = `{key, pointer}`, size `V + P`; `ibfr = floor(B / (V+P))` entries per index block
- **One entry per data block**, so there are `b` entries (sparse)
- Index blocks `ib = ceil(b / ibfr)`
- Cost = `ceil(log2 ib)` (binary search the index) **+ 1** (the data block)
- Create it only if one block holds **at least two** entries (`ibfr ≥ 2`), otherwise the index is as big as the file (p.8)
- p.9 questions: delete/update the **anchor** (first record of a block) → the index entry must change; a **non-anchor** → the index is untouched

```python
def primary_index(r, R, B, V, P):
    bfr, b = file_stats(r, R, B)
    ibfr = B // (V + P)
    ib = ceil_div(b, ibfr)            # SPARSE: one entry per DATA BLOCK
    cost = search_cost(ib) + 1        # binary search the index + 1 data block
    return dict(bfr=bfr, b=b, ibfr=ibfr, ib=ib, cost=cost, overhead_pct=100 * ib / b)

print(primary_index(300000, 100, 4096, 9, 6))
# {'bfr': 40, 'b': 7500, 'ibfr': 273, 'ib': 28, 'cost': 6, 'overhead_pct': 0.3733...}
```

Speed-up vs linear: `(3750 - 6) / 3750 = 99.84%`. Versus binary on the data file: `(13 - 6) / 13 = 53.8%` (slide says 53%).

**Check:** Why is the primary index called *sparse* and what would make it *dense*? (Part 7)

---

## Block 3: Clustering index (15 min)

**Plain version.** The file is sorted by department number, and many employees share one. It's like toys sorted into colour boxes: the index only needs **one line per colour** saying where that box starts. Then you read the whole box.

**Maths (pp.14-20).**
- **One entry per distinct value** `n` (not per block, not per record)
- `m = ceil(n / ibfr)` index blocks
- Cost of `WHERE DNO = d` = `search_cost(m) + b/n` (read the whole cluster)
- Fair comparison is **not** `b/2`: a file sorted on a non-key still has to be scanned to the *end* of the cluster, so the expected scan is `b(n+1)/(2n)`. With b = 7,500, n = 10: `7500·11/20 = 4,125` (p.16 gives the number; the reason is that cluster k ends at block `750k`, and the average of `750·(1..10)` is 4,125)
- Range query touching `L` extra clusters: `search_cost(m) + (L+1)·(b/n)` (p.19)
- Worth it iff `search_cost(m) + b/n < b(n+1)/(2n)`. The slide writes this as `m < 2^(b(n-1)/(2n))`, with **2 raised to that power** (the text extraction drops the superscript; I checked the rendered slide). Never evaluate `2**(...)` in code: it overflows. Compare the two costs instead.

```python
def clustering_index(r, R, B, V, P, n):
    bfr, b = file_stats(r, R, B)
    ibfr = B // (V + P)
    m = ceil_div(n, ibfr)             # one entry per DISTINCT VALUE
    cost = search_cost(m) + ceil_div(b, n)
    linear = b * (n + 1) / (2 * n)    # expected scan of a file sorted on a non-key
    return dict(b=b, ibfr=ibfr, m=m, cost=cost, linear=linear,
                speedup_pct=100 * (linear - cost) / linear, worth_it=cost < linear)

def clustering_range_cost(m, b, n, L):
    return search_cost(m) + (L + 1) * ceil_div(b, n)

print(clustering_index(300000, 100, 4096, 9, 6, 10))
# m=1, cost=751, linear=4125.0, speedup_pct=81.79, worth_it=True
```

**Check:** If n → very large (almost every record has its own value), what does `b(n+1)/(2n)` tend to, and what does that say about sorting on a non-key? (Part 7)

---

## Block 4: Secondary index (15 min)

**Plain version.** The file is **not** sorted by this field (think of the index at the back of a textbook). Because the pages aren't in order of the key, you can't say "the first key on each page". So the index must list **every single record**: dense.

**Maths (pp.20-25).**
- **[S1] non-ordering key field:** one entry **per record**: `ib = ceil(r / ibfr)`. Cost = `search_cost(ib) + 1`. Slide: `ceil(log2 1099) + 1 = 12`; speed-up 99.68%; overhead 14.65%.
- **[S2] non-ordering non-key field:** one entry per distinct value; it points to a **block of block-pointers** (level 1), each pointing to a data block (level 2). Search = 1 binary search in level 1 + 1 read of the pointer block + **all** data blocks holding the value. p.25 example: `1 + 1 + 4 = 6`.

```python
def secondary_dense(r, R, B, V, P):
    bfr, b = file_stats(r, R, B)
    ibfr = B // (V + P)
    ib = ceil_div(r, ibfr)            # DENSE: one entry per RECORD
    cost = search_cost(ib) + 1
    return dict(b=b, ibfr=ibfr, ib=ib, cost=cost, overhead_pct=100 * ib / b,
                speedup_pct=100 * (b / 2 - cost) / (b / 2))

print(secondary_dense(300000, 100, 4096, 9, 6))
# ib=1099, cost=12, overhead_pct=14.65, speedup_pct=99.68
```

**The one-line rule for the three:** primary → `b` entries; clustering → `n` entries; secondary (key) → `r` entries.

**Check:** With r = 300,000 and b = 7,500, why does the secondary index cost 12 and the primary only 6? (Part 7)

---

## Block 5: Multilevel index (15 min)

**Plain version.** The table of contents is itself a sorted list, so you can put a table of contents *on the table of contents*, like the thumb tabs on a big phone book. Each level cuts the search space by `m` (the fan-out), not by 2. Keep adding levels until the top level fits in **one** block.

**Maths (pp.26-33).**
- Fan-out `m = ibfr = floor(B/(V+P))`
- Level 1 has `b1 = ceil(entries / m)` blocks; level 2 has `ceil(b1 / m)`; ... stop when a level is **1 block**
- `t = ceil(log_m b)` levels. Equivalent: smallest `t` with `m^t ≥ b` (p.30). **Use the loop, not logs (Block 0 trap).**
- Cost = `t + 1` (one block per level + the data block)
- Level 1 of a *secondary* index is dense (`entries = r`), levels above are sparse primaries (`entries = blocks below`)

```python
def multilevel(entries, ibfr):
    """entries = #entries in the level-1 index (b for primary, r for dense secondary)."""
    sizes = [ceil_div(entries, ibfr)]
    while sizes[-1] > 1:
        sizes.append(ceil_div(sizes[-1], ibfr))
    t = len(sizes)
    return t, sizes, t + 1            # levels, blocks per level, cost = t + 1

print(multilevel(300000, 273))        # (3, [1099, 5, 1], 4)   p.32
print(multilevel(7500, 273))          # (2, [28, 1], 3)        primary version
```

Total index storage = `sum(sizes)` = 1,105 blocks = 14.73% of 7,500 (p.35, "L3: 14.73% storage; 99.9% speed-up, 66.7% faster than L1"). The extra levels cost almost no space but save 8 accesses (12 → 4).

**Why not just always use more levels?** Maintenance: every level is a physically ordered file, so an insert has to be reflected at all levels (p.34). That is what B / B+ trees fix.

**Check:** `multilevel(7500, 273)` (a multilevel **primary** index) costs 3. The plain primary index costs 6. Why is multilevel cheaper, and where does the slide's "12 → 4" come from? (Part 7)

---

## Block 6: B tree vs B+ tree (25 min)

**Plain version.** Turn the multilevel index on its side and it's a tree, but one that rebalances itself when you insert or delete. A **B tree** stores keys *and* data pointers in every node. A **B+ tree** is smarter: the upper floors hold **only signposts** (keys and tree pointers), so more fit per block, the tree is flatter, and all real entries sit on the bottom floor, linked in a row like a conga line.

**Maths (pp.36-55).**

| | B tree | B+ tree |
|---|---|---|
| Internal node | `p` tree ptrs, `p-1` keys, `p-1` data ptrs | `p` tree ptrs, `p-1` keys, **no data ptrs** |
| Leaf node | same as internal, null tree ptrs | `pL` (key, data ptr) pairs + `Pnext` |
| Where keys live | all over the tree | **all** keys in leaves; some copied up |
| Fit in a block | `p·P + (p-1)(V+Pr) ≤ B` → `p ≤ (B+V+Pr)/(P+V+Pr)` | internal `p ≤ (B+V)/(P+V)`; leaf `pL ≤ (B-P)/(Pr+V)` |
| Convention | `K(i-1) < X < K(i)` | `K(i-1) < X ≤ K(i)` |
| Range query | up and down the tree | **one descent, then follow leaf links** |
| Lookup cost (L levels) | **at most** `L + 1` (key may be found early) | **always** `L + 1` |

Slide example (`B = 512, V = 9, Pr = 7, P = 6`): B tree `p = 24`, B+ tree `p = 34`, `pL = 31`.

**Capacity at 69% full** (the slide's average fill): average tree pointers `q = round(0.69·p)` (15.87 → **16**, 23.46 → **23**: round to nearest, not floor); keys per node `q-1`.
- B tree, 4 levels, order 23: nodes `1 + 16 + 256 + 4096 = 4,369`; keys `15 · 4369 = 65,535`
- B+ tree, 4 levels (3 internal + leaf), `p = 34, pL = 31`: `q = 23`, leaf holds `round(0.69·31) = 21`; leaves `23³ = 12,167`; **keys = 12,167 · 21 = 255,507**; nodes `1 + 23 + 529 + 12,167 = 12,720`; about **3.9×** more keys than the B tree (p.54-55)
- Only **leaf** entries count as B+ keys; internal keys are copies.

```python
def tree_orders(B, V, Pr, P):
    p_btree = (B + V + Pr) // (P + V + Pr)
    p_bplus = (B + V) // (P + V)
    pL = (B - P) // (Pr + V)
    return p_btree, p_bplus, pL

def avg(p, fill=0.69):
    return int(fill * p + 0.5)        # round to nearest: 0.69*23 = 15.87 -> 16

def btree_capacity(p, levels, fill=0.69):
    q = avg(p, fill)                  # tree pointers per node; q-1 keys
    nodes = sum(q ** i for i in range(levels))
    return dict(q=q, nodes=nodes, keys=(q - 1) * nodes)

def bplus_capacity(p, pL, levels, fill=0.69):
    q, ql = avg(p, fill), avg(pL, fill)
    leaves = q ** (levels - 1)
    nodes = sum(q ** i for i in range(levels - 1)) + leaves
    return dict(q=q, ql=ql, leaves=leaves, nodes=nodes, keys=leaves * ql)

print(tree_orders(512, 9, 7, 6))      # (24, 34, 31)
print(btree_capacity(23, 4))          # q=16, nodes=4369, keys=65535
print(bplus_capacity(34, 31, 4))      # q=23, ql=21, leaves=12167, nodes=12720, keys=255507
```

**Other numbers on the slides (pp.42-43).**
- Maximum keys with every node **full**, 4 levels, order 23: `22 · (1 + 23 + 23² + 23³) = 279,840`
- B tree node size `23·6 + 22·7 + 22·9 = 490` bytes; `floor(512/490) = 1` node per block, so 4,369 blocks (not 4,369·490/512)
- Metadata only: `65,535·7 + 65,535·9 + 4,368·6 = 1,074,768` bytes

**Why each B+ property is good (p.50 asks "why?").**
1. Leaves linked and ordered → range queries and full ordered scans just walk the list
2. All keys in leaves → every lookup costs the same (`L+1`), predictable
3. Leaves hold keys + data pointers only → internal nodes are free for signposts, so higher fan-out
4. All leaves at the same level → balanced; no linked-list worst case (p.38)
5. Some keys copied up → they guide the search

**Insert / delete (p.50).** Insert into a full node: it **splits**, one key moves up; if the root splits a new root appears, so the tree grows only at the top. Delete leaving a node under half full: **borrow** from a sibling or **merge**; if the root is left with one child, the root is removed. Rebalancing changes `O(t)` nodes, versus up to `O(p^t)` for a plain search tree (p.38).

**Check:** B+ tree with 3 levels, `p = 34, pL = 31`, 69% full: how many keys? (Part 7)

---

## Block 7: External sorting (10 min)

**Plain version.** Your deck of cards doesn't fit on the table. Sort handfuls that do fit, then merge the sorted handfuls into bigger sorted piles, again and again.

**Maths (pp.61-63).**
- `b` file blocks, `nB` memory blocks → initial sorted runs `L = ceil(b / nB)`
- Cost = `2b + 2b·log_M(L)`. The first `2b` is run formation (read + write all), each merge pass is another `2b`
- `M` = how many runs you merge at once. `M = 2` is the worst case. The slides use `M = 2` and the **continuous** `log`, not the ceiling
- p.84-85 for the join example: `nE = 2000, nD = 10, nB = 7` → total sort-merge **≈ 38,690** (my run gives 38,689), of which only 2,010 (**5.2%**; the slide says 5.1%) is the actual join. If you count whole passes (`ceil`) instead, it's 42,050. **Use the slide's continuous version unless the lab says passes.**

```python
def ext_sort_cost(b, nB, M=2, exact_passes=False):
    L = ceil_div(b, nB)               # initial sorted runs
    if exact_passes:
        passes, runs = 0, L
        while runs > 1:
            runs, passes = ceil_div(runs, M), passes + 1
    else:
        passes = np.log(L) / np.log(M) if L > 1 else 0    # the slide's continuous log_M(L)
    return 2 * b + 2 * b * passes

def merge_runs(runs):                 # M-way merge without heapq (no imports allowed)
    pos, out = [0] * len(runs), []
    while True:
        best = None
        for i, run in enumerate(runs):
            if pos[i] < len(run) and (best is None or run[pos[i]] < runs[best][pos[best]]):
                best = i
        if best is None:
            return out
        out.append(runs[best][pos[best]])
        pos[best] += 1

def external_sort(data, run_size, M):
    runs = [sorted(data[i:i + run_size]) for i in range(0, len(data), run_size)]
    passes = 0
    while len(runs) > 1:
        runs = [merge_runs(runs[i:i + M]) for i in range(0, len(runs), M)]
        passes += 1
    return (runs[0] if runs else []), passes

print(round(ext_sort_cost(2000, 7)), round(ext_sort_cost(10, 7)))   # 36639 40
data = [(i * 37) % 101 for i in range(100)]
out, passes = external_sort(data, 7, 2)
print(out == sorted(data), passes)    # True 4   (15 runs -> 8 -> 4 -> 2 -> 1)
```

**Check:** Why does a bigger `M` reduce the cost? (Part 7)

---

## Block 8: SELECT strategies S1-S7 (15 min)

**Plain version.** The optimiser asks "what's the cheapest way to get to these rows?" and picks from a menu. The menu is decided by two questions: **is the file sorted on this field?** and **is there an index?**

**Maths (pp.64-70).** `t` = index levels, `b` = blocks, `c` = distinct values of the non-key.

| | Strategy | Needs | Expected cost |
|---|---|---|---|
| S1 | Linear scan | nothing | `b/2` (key); `b` otherwise |
| S2 | Binary search | file sorted on the field | `log2 b` (sorted); unsorted: `log2 b + 2b + 2b·log_M L` |
| S3 | Primary index / hash, **equality on key** | primary index | `t + 1`; hash ≈ **1** (no overflow) |
| S4 | Primary index, **range** on key | primary index | `(t+1) + O(b)`: find the start, then read on. **Never hash for ranges** |
| S5 | Clustering index, equality on non-key | clustering index | `(t+1) + O(b/c)` |
| S6 | Secondary B+ tree, equality | B+ tree | key: `t + 1`; non-key: `t + 1 + O(b)` |
| S7 | Secondary B+ tree, **range** | B+ tree | `t + 1 + O(b·n)`, `n` = #values in range; scan leaves via links |

**OR (disjunctive, p.69):** every attribute needs an access path to use indexes (union the results). If **any** attribute has none, you must linear scan.
**AND (conjunctive, p.70):** use the index on one condition, then **filter** the fetched rows by the others. Which first? The one with the **fewest** results. That is *selectivity*, estimated from statistics (row count, distinct values, histograms). The slides name selectivity but give no formula. The standard textbook estimate for equality is `1 / #distinct`, assuming uniform values; I'm adding that, it isn't on the slides.

**Putting S1-S6 side by side** (EMPLOYEE, `SSN = 'k'`, same file as Block 1):

| Access path | Block accesses |
|---|---|
| Heap, linear | 3,750 |
| Sorted file, binary | 13 |
| Primary index | 6 |
| Dense secondary index | 12 |
| 3-level secondary index | 4 |
| Hash on SSN | ≈ 1 |

**Check:** Which strategy for `WHERE salary BETWEEN 10K AND 40K` when salary has a secondary B+ tree and the file is unsorted? Which if the only structure is a hash on salary? (Part 7)

---

## Block 9: JOIN costs (25 min, most likely marks)

**Plain version.** Matching `n` kids to class lists.
- **Naive:** write down every (kid, list) pair, then check each. Absurd.
- **Nested loop:** for each kid, scan the whole list. Work in *chunks* of kids to scan the list fewer times.
- **Index nested loop:** for each kid, look the name up in the list's own index.
- **Merge:** both sorted, walk down both together once.
- **Hash:** drop the smaller list into labelled pigeonholes, then for each kid look in **one** pigeonhole.

**Maths (pp.71-88).** Setup: `E` = Employee (`nE` blocks, `rE` tuples), `D` = Department (`nD`, `rD`), `nB` memory blocks, `xE`, `xD` = B+ levels.

| Strategy | Formula | Example (`nE=2000, nD=10, rD=50, rE=6000, nB=7, xE=4, xD=2`) |
|---|---|---|
| Naive | `nE + nE·nD` (+ writing/reading T) | 22,000 |
| Nested loop | `n_outer + n_inner·ceil(n_outer / (nB-2))` | E outer **6,000**; D outer **4,010** |
| Index nested loop | `n_outer + r_outer·(x_inner + 1)` | E outer, index on D: 20,000; D outer, index on E: **260** |
| Merge (both sorted) | `nE + nD` | **2,010** |
| Merge (sort first) | `nE + nD` + two external sorts | ≈ **38,690** |
| Hash, best case | `nE + nD` if `nB > nD + 2` (smaller relation fits) | needs `nB > 12`; here nB = 7, so no |
| Hash, normal | `3·(nE + nD)` (read, write buckets, read buckets) | **6,030** |

Lessons the slides state (pp.81, 83, 88):
1. In nested loop the **smaller** relation goes **outer** (fewer passes over the inner). Reason: `nE + nD·ceil(nE/(nB-2))` vs `nD + nE·ceil(nD/(nB-2))`.
2. For a foreign-key join, loop over the **referencing** relation (D, whose `Mgr_Ssn` is the FK) and use the **primary-key index of the referenced** relation (E.Ssn). Every department finds exactly one manager, so every probe succeeds. Looping the other way wastes probes on non-managers (20,000 vs 260). Not for recursive FK-PK (employee-supervisor).
3. Don't sort **only** for a join: 36,700 of sort cost vs 2,010 when already sorted.
4. In the nested-loop formula, `nB-2` = memory blocks left after 1 for the inner file and 1 for the output.

```python
def naive_join_cost(nE, nD):
    return nE + nE * nD

def nlj_cost(n_outer, n_inner, nB):
    return n_outer + n_inner * ceil_div(n_outer, nB - 2)

def index_nlj_cost(n_outer, r_outer, x_inner):
    return n_outer + r_outer * (x_inner + 1)

def merge_join_cost(nE, nD, nB=None, sorted_already=True):
    if sorted_already:
        return nE + nD
    return nE + nD + ext_sort_cost(nE, nB) + ext_sort_cost(nD, nB)

def hash_join_cost(nE, nD, nB):
    return nE + nD if nB > min(nE, nD) + 2 else 3 * (nE + nD)

nE, nD, nB, rD, xE = 2000, 10, 7, 50, 4
print(naive_join_cost(nE, nD))                       # 22000
print(nlj_cost(nE, nD, nB), nlj_cost(nD, nE, nB))    # 6000 4010
print(index_nlj_cost(nD, rD, xE))                    # 260
print(merge_join_cost(nE, nD))                       # 2010
print(hash_join_cost(nE, nD, nB))                    # 6030
```

**Check:** In `nlj_cost`, why `ceil_div(n_outer, nB - 2)` and not `n_outer // (nB - 2)`? (Part 7)

---

## Block 10: Join algorithms written in Python (25 min)

**Plain version.** Same idea as Block 9, but now you write the algorithm on lists of tuples. A relation is a list of tuples, `a` and `b` are the **column positions** of the join attribute.

**Three traps.**
1. **Hash:** two different keys can land in the same bucket (`16 % 7 == 9 % 7`), so after finding the bucket you still check `r[a] == s[b]` (p.77).
2. **Merge:** duplicate keys. If R has two `2`s and S has two `2`s you must output **4** pairs, so don't just advance both pointers.
3. **Output:** `r + s` concatenates two tuples. Lists would need `list(r) + list(s)`.

```python
def nested_loop_join(R, S, a, b):
    return [r + s for r in R for s in S if r[a] == s[b]]

def hash_join(R, S, a, b, M=7):
    buckets = [[] for _ in range(M)]
    for r in R:                                   # partition (build) on the smaller relation
        buckets[r[a] % M].append(r)
    out = []
    for s in S:                                   # probe with the SAME hash function
        for r in buckets[s[b] % M]:
            if r[a] == s[b]:                      # equality check: different keys can collide
                out.append(r + s)
    return out

def merge_join(R, S, a, b):
    R, S = sorted(R, key=lambda t: t[a]), sorted(S, key=lambda t: t[b])
    out, i, j = [], 0, 0
    while i < len(R) and j < len(S):
        if R[i][a] < S[j][b]:
            i += 1
        elif R[i][a] > S[j][b]:
            j += 1
        else:
            v, j0 = R[i][a], j
            while i < len(R) and R[i][a] == v:    # every R tuple with this key ...
                j = j0
                while j < len(S) and S[j][b] == v:  # ... pairs with every S tuple with this key
                    out.append(R[i] + S[j])
                    j += 1
                i += 1
    return out

R = [(1, 'a'), (2, 'b'), (2, 'c'), (5, 'd'), (9, 'e')]
S = [(2, 'x'), (2, 'y'), (3, 'z'), (5, 'w'), (9, 'v'), (16, 'u')]   # 16 and 9 collide mod 7
print(len(nested_loop_join(R, S, 0, 0)))                            # 6
print(sorted(nested_loop_join(R, S, 0, 0)) == sorted(hash_join(R, S, 0, 0)) == sorted(merge_join(R, S, 0, 0)))  # True
```

**Block-level nested loop** (p.74: *"the loops are over blocks, not tuples"*). Counting reads gives the Block 9 formula exactly:

```python
def block_nested_loop_join(R_blocks, S_blocks, a, b, nB):
    reads, out = 0, []
    chunk = nB - 2
    for c in range(0, len(R_blocks), chunk):
        R_chunk = R_blocks[c:c + chunk]
        reads += len(R_chunk)                     # each outer block read once
        for s_block in S_blocks:
            reads += 1                            # inner file re-read once per chunk
            for r_block in R_chunk:
                for r in r_block:
                    for s in s_block:
                        if r[a] == s[b]:
                            out.append(r + s)
    return out, reads
# 10 outer blocks, 4 inner, nB = 5: reads == 10 + 4*ceil(10/3) == 26
```

**Check:** In `hash_join`, which relation is hashed and why? What breaks if you drop the `r[a] == s[b]` test? (Part 7)

---

## Block 11: B tree and B+ tree search in Python (15 min)

**Plain version.** Start at the root, at each node pick the pointer whose range holds your key, go down. B tree: stop as soon as you see the key. B+ tree: always go to the leaf. For a range, go to the first leaf **once**, then walk right along the links.

```python
class BNode:
    def __init__(self, keys, children=None):
        self.keys, self.children = keys, children

def btree_search(node, key, reads=1):
    if key in node.keys:
        return True, reads + 1                    # +1 data block, reached immediately
    if node.children is None:
        return False, reads
    i = sum(1 for k in node.keys if key > k)      # which child pointer
    return btree_search(node.children[i], key, reads + 1)

class Leaf:
    def __init__(self, keys, ptrs):
        self.keys, self.ptrs, self.next = keys, ptrs, None

class Internal:
    def __init__(self, keys, children):
        self.keys, self.children = keys, children

def descend(root, key):
    node, reads = root, 1
    while isinstance(node, Internal):
        i = 0
        while i < len(node.keys) and key > node.keys[i]:   # K(i-1) < X <= K(i)
            i += 1
        node, reads = node.children[i], reads + 1
    return node, reads

def bplus_search(root, key):
    leaf, reads = descend(root, key)
    for k, p in zip(leaf.keys, leaf.ptrs):
        if k == key:
            return p, reads + 1                   # +1 data block
    return None, reads

def bplus_range(root, lo, hi):                    # lo <= key <= hi (inclusive)
    leaf, reads = descend(root, lo)               # ONE descent ...
    out = []
    while leaf is not None:                       # ... then follow the leaf links
        for k, p in zip(leaf.keys, leaf.ptrs):
            if k > hi:
                return out, reads
            if k >= lo:
                out.append((k, p))
        leaf = leaf.next
        reads += 1
    return out, reads
```

Build the lecture's trees (p.40 and p.50) and test:

```python
bt_root = BNode([5, 8], [BNode([1, 3]), BNode([6, 7]), BNode([9, 12])])
print([btree_search(bt_root, k)[1] for k in (8, 5, 7, 12, 31)])   # [2, 2, 3, 3, 2]  matches p.40

def lecture_bplus_tree():
    mk = lambda ks: Leaf(ks, ["blk%d" % k for k in ks])
    L1, L2, L3, L4, L5 = mk([1, 3]), mk([5]), mk([6, 7]), mk([8]), mk([9, 12])
    for x, y in zip([L1, L2, L3, L4], [L2, L3, L4, L5]):
        x.next = y
    A, B = Internal([3], [L1, L2]), Internal([7, 8], [L3, L4, L5])
    return Internal([5], [A, B])

root = lecture_bplus_tree()
print(bplus_search(root, 8))        # ('blk8', 4)   root, internal, leaf, +1 data block
print(bplus_search(root, 10))       # (None, 3)     not found, no data block
print(bplus_range(root, 4, 9))      # keys 5,6,7,8,9; 6 index reads
```

For `key > 3 AND key < 10` (p.53) on integers that is `lo = 4, hi = 9`. For strict bounds on non-integers, test `k > lo` and `k < hi` inside the loop instead.

**Check:** Search 7 in the B+ tree. How many index blocks, and how does that compare to the B tree on p.40 (3 accesses)? (Part 7)

---

## Block 12: Query processing and optimisation, theory (10 min)

**Pipeline (p.57).** `Query → Parser → AST → Planner/Rewriter → Logical plan → Optimiser → Physical plan → Execution → Result`.

- **Heuristic optimisation:** apply relational-algebra rewrite rules that give an **equivalent** query (same result) that is cheaper. Main rule on p.60: **selection pushdown**, apply filters *before* joins so fewer tuples reach each join.
- **Cost-based optimisation:** (1) generate alternative plans, estimate their cost from **statistics** (row counts, distinct values, histograms); (2) pick the cheapest. The cost can be block accesses, memory, CPU or network bandwidth (p.58).
- **Join reordering** is chosen the same way: the optimiser estimates each ordering and runs the cheapest.
- **Why sorting matters (p.61):** `CREATE INDEX`, `ORDER BY`, `SELECT DISTINCT`, `GROUP BY` and merge joins all sort. Tables don't fit in memory, so this is **external** sorting.
- **File organisations (p.4):** heap = scan everything; sequential = good for ranges; hash = constant-time equality, bad for ranges; index = fast subset lookup with cheap updates.
- **Indexes (pp.5-7):** cost = extra file on disk + maintenance; benefit = avoids linear scans. Index file is separate, entries are sorted and unique, and it must be smaller than the data file, otherwise it is pointless.

**Check:** Why does selection pushdown never change the result but often cut the cost? (Part 7)

---

## Part 3: One-page formula sheet

```
bfr   = B // R                      b   = ceil(r / bfr)
ibfr  = B // (V + P)                m   = ibfr (fan-out)
linear (key)       b/2              linear (non-key)   b
binary             ceil(log2 b)     unsorted binary    log2 b + 2b + 2b log_M L

primary index      entries = b            ib = ceil(b/ibfr)       cost = ceil(log2 ib) + 1
clustering index   entries = n distinct   m  = ceil(n/ibfr)       cost = ceil(log2 m) + b/n
                   non-index linear = b(n+1)/(2n)                 range: log2 m + (L+1) b/n
secondary (key)    entries = r            ib = ceil(r/ibfr)       cost = ceil(log2 ib) + 1
multilevel         level sizes ceil(prev/ibfr) until 1             cost = t + 1

B tree  p  <= (B+V+Pr)/(P+V+Pr)     B+ internal p <= (B+V)/(P+V)    B+ leaf pL <= (B-P)/(Pr+V)
avg fill 0.69: q = round(0.69 p)    keys/node = q-1
B tree keys   = (q-1) * (1 + q + q^2 + ...)           B+ keys = q^(L-1) * round(0.69 pL)
B+ lookup = L + 1 always            B lookup <= L + 1

ext sort   2b + 2b log_M(ceil(b/nB))
nested loop  n_out + n_in * ceil(n_out/(nB-2))       small relation OUTER
index NLJ    n_out + r_out * (x_in + 1)              loop referencing(FK), index referenced(PK)
merge        nE + nD (sorted)                         hash best nE+nD (nB > nD+2), normal 3(nE+nD)
naive        nE + nE*nD
```

---

## Part 4: Self-test script

Paste Blocks 0-11 into a practice cell (or file), then run this at the bottom. It checks the lecture's own numbers. If it all passes, your toolkit matches the slides.

```python
assert (ceil_div(7500, 273), ceil_log2(1099)) == (28, 11)
p = primary_index(300000, 100, 4096, 9, 6)
assert (p['b'], p['ib'], p['cost']) == (7500, 28, 6)
c = clustering_index(300000, 100, 4096, 9, 6, 10)
assert (c['cost'], c['linear']) == (751, 4125.0)
s = secondary_dense(300000, 100, 4096, 9, 6)
assert (s['ib'], s['cost']) == (1099, 12)
assert multilevel(300000, 273) == (3, [1099, 5, 1], 4)
assert tree_orders(512, 9, 7, 6) == (24, 34, 31)
assert btree_capacity(23, 4)['keys'] == 65535
assert bplus_capacity(34, 31, 4)['keys'] == 255507 and bplus_capacity(34, 31, 4)['nodes'] == 12720
assert nlj_cost(2000, 10, 7) == 6000 and nlj_cost(10, 2000, 7) == 4010
assert index_nlj_cost(10, 50, 4) == 260 and hash_join_cost(2000, 10, 7) == 6030
print("toolkit OK")
```

---

## Part 5: Drills (close this file, retype from memory)

Use **different numbers from the lecture** so you can't pattern-match.

**Drill 1.** `r = 200,000`, `R = 80` bytes, `B = 2,048`, `V = 8`, `P = 4`. Compute `bfr`, `b`, linear and binary cost, primary-index `ib` and cost, dense-secondary `ib` and cost, and the multilevel secondary (levels, blocks per level, cost).

**Drill 2.** Same file, sorted on a non-key with `n = 20` distinct values. Cost with a clustering index, expected linear cost, is it worth it? Cost of a range that touches `L = 3` extra clusters.

**Drill 3.** `B = 1,024`, `V = 10`, `Pr = 8`, `P = 6`. Orders of the B tree, B+ internal and B+ leaf. Then the number of keys in a 3-level B tree and a 3-level B+ tree at 69% full. How many B+ levels would you need for 1,000,000 keys?

**Drill 4.** `nE = 1,500`, `nD = 30`, `nB = 12`, `rD = 200`, B+ tree on `E.key` with `xE = 3`. Cost of: naive, nested loop (both orders), index nested loop (D outer), merge (already sorted and unsorted), hash. Which is cheapest, and which is cheapest if nothing is sorted and there are no indexes?

**Drill 5.** From a blank cell, write `nested_loop_join`, `hash_join`, `merge_join`. Test them on lists **with duplicate keys on both sides** and a key that collides in your hash. All three must return the same sorted result.

**Drill 6.** Trace on paper, then confirm in code: on the Block 11 B+ tree, search for 6 and 4; then run the range query 2 ≤ key ≤ 7.

---

## Part 6: Slide quirks I found

| Where | Quirk | What to do |
|---|---|---|
| p.12 | "53% speed-up" vs binary search is really 7/13 = 53.8% | Fine. Lab tolerance presumably covers it |
| p.16 | Index cost "1 block" for a one-block index, but `log2(1) = 0` | Use `max(1, ...)` as in `search_cost` |
| p.16 | Linear is **4,125** for a non-key sorted file, not 3,750 | Use `b(n+1)/(2n)` |
| p.18 | Text export shows `2b(n-1)/(2n)`; the slide really says `2^(b(n-1)/(2n))` | Compare costs, don't compute the power |
| p.19 | Same: `m < 2^(b(n-(L+1))/n)` | Same |
| p.41 vs p.49 | Order **23** used in the 4-level example, but p.49 computes B tree order **24** for the same block | Use whichever number the question gives |
| p.63 vs p.84 | Slide cost uses continuous `log_M L`; a real merge counts whole passes | Slide version unless told otherwise (38,690 vs 42,050) |
| p.85 | "5.1% is devoted to join"; 2,010 / 38,690 = 5.2% | Cosmetic |
| p.81 | Nested-loop cost has `nB - 2` (1 inner + 1 output); hash best case needs `nB > nD + 2` | Don't mix them up |

---

## Part 7: Answers

**Block 0.** `ceil_div(7500, 273) = 28` (7500/273 = 27.47). `ceil_log2(1099) = 11` (2^10 = 1024 < 1099 ≤ 2048 = 2^11).

**Block 1.** `bfr = 1000 // 300 = 3` (floor: a 4th record doesn't fit). `b = ceil(1000/3) = 334`. Note 100 bytes per block are wasted; that's normal (unspanned records).

**Block 2.** Sparse: one entry per **block** (the anchor), not per record. It can be sparse *because the file is sorted*, so you find the right block by the anchor and scan inside it. Dense = one entry per **record**, needed when the file is not sorted on the field.

**Block 3.** `b(n+1)/(2n) → b/2`. So for a non-key field with almost-unique values, sorting gives no better than a plain scan: sorting on a non-key is meaningless when `n` is large (p.18).

**Block 4.** Primary: `ib = 28` blocks (one entry per block), so binary search is 5 blocks + 1 = 6. Secondary: `ib = 1,099` (one entry per record), 11 + 1 = 12. The dense index is 39× bigger, so a deeper search.

**Block 5.** `multilevel(7500, 273)` costs `t + 1 = 3` (2 index levels + 1 data block), versus 6 for the plain primary index (binary search over 28 blocks = 5, + 1). Each level splits the search 273 ways instead of 2 ways. The slide's "12 → 4" is the same idea on the **secondary** index: 1,099 blocks at level 1 (binary search 11 + 1 = 12) become 3 levels (3 + 1 = 4).

**Block 6.** `q = round(0.69·34) = 23`, `ql = round(0.69·31) = 21`. Leaves `23² = 529`. Keys = `529 · 21 = 11,109`. Nodes `1 + 23 + 529 = 553`. (Check with `bplus_capacity(34, 31, 3)`.)

**Block 7.** Fewer passes: each pass merges `M` runs into one, so passes = `log_M L`. With `M = 2`, 286 runs need ~8 passes; with `M = 6` (nB = 7 leaves 6 input buffers) only ~3.

**Block 8.** Range on a secondary B+ tree → **S7**: one descent, then walk the leaf links, fetching blocks. Hash on salary: **useless for a range** (hash scatters neighbouring values), so linear scan, cost `b`.

**Block 9.** The inner file is re-read once per **chunk**, and a partial last chunk still costs a full re-read. 2000 / 5 = 400 exactly here, but 10 / 5 = 2 and, say, 11 / 5 = 2.2 → **3** chunks, not 2. `//` would under-count.

**Block 10.** Hash the **smaller** relation (R in the code), because its buckets must fit in memory; S is streamed past it once. Without the equality test, 9 and 16 (both bucket 2 with `M = 7`) would produce a bogus pair.

**Block 11.** Search 7: root `[5]` (7 > 5) → internal `[7, 8]` (7 > 7? no → child 0) → leaf `[6, 7]` = **3 index blocks**, +1 data block = 4. The B tree found 7 at the second level (3 accesses including data). B+ always pays the full height; the B tree can be cheaper for keys near the root, but its tree is taller.

**Block 12.** Pushing a selection down only discards rows that would have been discarded by the join condition or filter later anyway, so the result is identical; but the join then processes fewer tuples (cost often scales with `n_outer·n_inner`).

**Drill 1.** `bfr = 25`, `b = 8,000`, `ibfr = 170`. Linear `4,000`; binary `13`. Primary: `ib = 48`, cost `6 + 1 = 7`. Dense secondary: `ib = 1,177`, cost `11 + 1 = 12`. Multilevel secondary: `(3, [1177, 7, 1], 4)`; multilevel primary `(2, [48, 1], 3)`.

**Drill 2.** `m = 1`; cost `1 + 400 = 401`. Linear `8000·21/40 = 4,200`. Worth it: yes (about 90% faster). Range with `L = 3`: `1 + 4·400 = 1,601`.

**Drill 3.** B tree `p = 43`; B+ `p = 64`, `pL = 56`. 3 levels at 69%: B tree `q = 30`, nodes `1+30+900 = 931`, keys `29·931 = 26,999`. B+ `q = 44`, `ql = 39`, leaves `44² = 1,936`, keys `1,936·39 = 75,504`, nodes 1,981. For 1,000,000 keys: 3 levels hold 75,504, 4 levels hold 3,322,176, so **4 levels**.

**Drill 4.** Naive `1500 + 1500·30 = 46,500`. Nested loop: E outer `1500 + 30·ceil(1500/10) = 6,000`; **D outer `30 + 1500·ceil(30/10) = 4,530`**. Index NLJ (D outer): `30 + 200·4 = 830`. Merge sorted `1,530`; unsorted ≈ `25,582`. Hash: `nB = 12`, `nD + 2 = 32`, 12 is not greater, so normal case `3·1,530 = 4,590`. **Cheapest: merge if already sorted (1,530), otherwise the index NLJ (830) beats it if the index exists.** With no sorting and no index: nested loop with D outer (4,530) vs hash (4,590): nested loop wins by 60.

**Drill 5.** Compare with Block 10. The merge join's inner `while` with `j = j0` is the line people forget.

**Drill 6.** Search 6: `root [5]` (6 > 5) → `[7, 8]` (6 > 7? no → child 0) → leaf `[6, 7]` found: `('blk6', 4)`. Search 4: root (4 > 5? no → child 0) → `[3]` (4 > 3 → child 1) → leaf `[5]`, no 4: `(None, 3)`. Range 2 ≤ key ≤ 7: `[3, 5, 6, 7]`, 6 index reads.

---

## Part 8: Exam-day checklist

- [ ] Task 0: `student_id` (8 chars), name. Run its test cell.
- [ ] Read the whole cell before writing. Underline the **noun** (cost? number of blocks? entries?).
- [ ] No imports in answer cells. `np` only. Prefer `ceil_div` and `ceil_log2` over `np.ceil`/`np.log2` (no float error).
- [ ] Replace **both** `# YOUR CODE HERE` and `raise NotImplementedError()`.
- [ ] Keep function names, argument order and return type exactly as given. Don't call `np.random.seed` in your code.
- [ ] Write **general** functions (arguments, not constants). Hidden tests use other numbers.
- [ ] Rounding: capacity per block → floor; number of blocks → ceil; average fill → round to nearest.
- [ ] Every lookup: index cost **+ 1 data block** (except hash ≈ 1 total and a "not found" in a tree).
- [ ] Nested loop: the **smaller** relation is outer. Foreign-key join: loop the FK side, index the PK side.
- [ ] Time-box: if stuck 8 minutes, move on and come back.
- [ ] 10 minutes before the end: **Kernel → Restart Kernel and Run All**, read the marks summary, upload to Moodle before the session ends.
