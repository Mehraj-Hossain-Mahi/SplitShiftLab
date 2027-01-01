# Mathematical foundations (0.2.0)

## Scope
Given a valid input, let G be the number of observed nonempty groups, N the number of rows, p in (0,1) the validation fraction, k = ceil(pG), and n_i the size of group i. Let a_ic be the number of rows of observed class c in group i; N_c = sum_i a_ic. Let r_t and r_v be positive integer training and validation row minima and m a nonnegative integer class minimum. Group and class equality follow pandas factorization/equality semantics; missing group IDs and missing targets when m>0 are invalid inputs. Distinct group IDs that share a string representation must be normalized before preflight.

For group cardinality, normalize the accepted fraction to a Python float, then interpret its shortest round-trip decimal representation exactly. For 25 groups and 0.28 this gives 7 validation groups. Pass the integer count to the group generator. This can differ from a splitter multiplying binary floats directly. Preflight and partition audit follow the same rule. Inputs that normalize to the same float are indistinguishable. This rule applies only to group mode.

A subset V of groups is admissible iff |V|=k, r_v <= sum_{i in V} n_i <= N-r_t, and for each observed class (when m>0), m <= sum_{i in V} a_ic <= N_c-m. Training is the complement of V. The feasibility checker only supports this group protocol; other split modes have separate audit rules.

## Conditions and proofs, mapped to implementation

| Code/evidence | Necessary condition or exclusion | Proof |
|---|---|---|
| `INSUFFICIENT_TOTAL_ROWS` | N >= r_t+r_v | Training and validation partition all N rows, so adding the lower bounds gives the condition. |
| `INSUFFICIENT_GROUPS` | 1 <= k <= G-1 | A positive row minimum on each side requires at least one nonempty group on each side; the validation set has exactly k groups. |
| `NO_VALID_GROUP_ALLOCATION` | An exact-k group subset has row sum in [r_v,N-r_t] | The exact DP recurrence below enumerates the reachable row sums. An empty intersection proves that no row-feasible allocation exists. |
| `INSUFFICIENT_GLOBAL_CLASS_SUPPORT` | N_c >= 2m for every observed class | Class-c training and validation counts sum to N_c, so if both are >=m then N_c>=2m. |
| `INSUFFICIENT_CLASS_GROUPS` | For m > 0 each observed class must occur in at least two groups | A training row and a validation row of class c must exist. Since their groups are disjoint, the two rows belong to different groups. A single group cannot contribute to both sides. |
| `NO_VALID_CLASS_SUPPORT_ALLOCATION` | Complete enumeration finds no admissible allocation | Every exact-k subset is enumerated once in lexicographic order; each is evaluated against all declared row/class predicates. If all are excluded, none exists. |

These are the implemented conditions, not a claim that satisfying each individual condition is sufficient. Row/class conditions may be individually satisfiable but jointly impossible. Invalid inputs are not mathematical infeasibility.

## Row-feasibility dynamic programming

Let D_i(j) contain all row sums reachable using exactly j groups chosen from the first i groups. Initialize D_0(0)={0} and D_0(j)=empty for j>0. For i>=1:

    D_i(j) = D_(i-1)(j) union {s+n_i : s in D_(i-1)(j-1)}.

Proof by induction on i: every j-subset either excludes group i, contributing to the first term, or includes it, contributing to the second term after removing i. Conversely every sum in either term comes from such a j-subset. The base case is exact. Thus D_G(k) contains precisely all attainable validation row sums. If D_G(k) intersects [r_v,N-r_t], retaining one witness per reachable sum is sufficient for row feasibility. Descending cardinality updates prevent reuse of the current group. This compression does not preserve all class-feasible witnesses; hence a failed DP witness class check cannot prove class infeasibility.

## Class-constrained search and verdicts

When m>0, first check global totals and the number of groups containing each class after the input caps and before row DP. Counting nonzero entries of the group-by-class matrix takes O(G C) time. These conditions only exclude impossible instances. For example, let each of three classes occur on one pair of groups among (A,B), (B,C), (C,A), with m copies at each endpoint. Both sides need every class, so the endpoints of every pair must be separated. Putting A on one side forces B and C to the other side, which leaves their pair together. A fourth group and a common fourth class can make all groups equally large without fixing this contradiction.

After these checks, test one row-feasible DP witness if one exists. If that witness fails the class constraints, enumerate at most B exact-k subsets, in deterministic lexicographic group-ID order, using batches. The budget B counts enumerated candidates, not the separate DP witness check. A batch can physically examine later candidates even when the first valid candidate occurs earlier. The report distinguishes the logical prefix length, physical batch candidates and separate DP witness check. An independently reconstructed row partition is audited before returning a feasible witness.

If a witness is found, it is feasible. If no witness is found after every one of binom(G,k) candidates is evaluated, it is infeasible. Otherwise it is undetermined. A resource cap is not a proof. The witness is a constructive feasibility certificate; an infeasibility report records an exclusion argument, not a standalone formal proof object that can be verified without recomputing or inspecting the relevant evidence.

## Complexity and limitations

There are at most (k+1)(N+1) reachable DP states. The DP transition count is O(G k N) in the worst case (dictionary operations assumed constant-time); copying retained witness tuples may add a factor of k in time and memory. Stored witnesses use O(k^2 N) index entries in the worst case. Aggregated class counts require O(G C) storage. Exact combination search has binom(G,k) candidates and O(k C) count work per row-eligible candidate, up to B candidates, with bounded batches. Validation and fingerprinting are additional costs. Default limits: 60 groups, 200,000 rows, 250,000 enumerated candidates. They are configuration caps, not tested maximum sizes, time guarantees or memory guarantees. DP itself has no separate time or memory budget. 

## Equivalent ILP / CP formulation 
Binary x_i indicates validation membership. Impose sum_i x_i=k, r_v<=sum_i n_i x_i<=N-r_t and m<=sum_i a_ic x_i<=N_c-m for each observed class. This is a binary integer feasibility model and can also be represented in constraint programming. Solver statuses must distinguish a verified witness, proved infeasibility and unresolved search; timeout is not infeasibility. General-purpose solvers can exploit pruning, propagation, bounds and presolve, but require appropriate solver configuration and evidence interpretation. SplitShiftLab's current strategy uses transparent row DP and deterministic enumeration without an additional solver dependency. No comparative runtime or superiority claim is established here.
