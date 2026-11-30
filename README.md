# memories about neural representations, coding, space probes and spheres

I often have random memories, usually vague, that pop into mind, and usually I let them go. This time I wanted to bring one back to the forefront. I guess it's something like refiring your muscles after a long hiatus: a way to keep my mind fresh on the things I used to really obsess over. _I used AI here and there to fill in some knowledge gaps about some maths I wasn't as familiar with. Feel free to destroy me if I made any mistakes!_

_Status: The current form of the doc is an initial brain dump. I may edit to clarify things even more later._

> **TL;DR**
>
> - **The question:** in an RNN's hidden layer, how far can channel A's coding axis be from *every one* of channel B's principal axes, if it has to stay (at least partly) inside B's subspace because both channels come from the same process?
> - **The answer:** the best it can do is be *equiangular*, at the same angle from every B axis: $\arccos\sqrt{\rho/k}$, where $k$ is the number of B axes and $\rho$ is how much of A's axis lies in B's subspace. With $\rho = 1$ this is my old note's $\arccos(1/\sqrt{N})$, with $N = k$.
> - **Why it's subtle:** principal angles can't see this, because they ignore how axes are rotated *inside* a shared subspace (Grassmannian vs. Stiefel manifold). Making *several* axes equiangular at once needs Hadamard matrices, which can only exist for $k = 1, 2$ or multiples of 4.
> - **As a loss:** one term holds the overlap $\rho$ at a target, and one pushes the angles to be equal. In a toy model it lands on the predicted angles (60.0° and 69.3°).
> - **The memories:** it's the same geometry as Mariner 9's Hadamard code for pictures of Mars, and Voyager's Golay code, which leads to the Leech lattice and Viazovska's sphere-packing results.

This one is a note I wrote a long time ago (during my PhD/postdoc) while working on a way to force a recurrent neural network to create latent representations of 2 observation channels coming from a single process:

<p align="center"><img src="figures/original_note.png" width="760" alt="Original note: a subspace cosine similarity of 0 is impossible if all dimensions are accounted for; any eigenvector of the 2nd subspace would have to be equiangular from all basis vectors of the 1st, at acos(sqrt(N)/N)"></p>
<p align="center"><em>The original note. Past me already suspected Grassmann frames or Stiefel manifolds were involved. This post works out whether that hunch was right.</em></p>

### As far apart as possible, but not orthogonal: equiangular coding axes in an RNN's hidden layer

The question behind it: how far apart can two channels' coding axes be in a shared hidden space when they come from the same underlying process? And how can you turn that into a training loss?

During my physics bachelor's, the rocket equation sent me off on a tangent nobody had assigned: once a probe is out there, how does it actually talk back to Earth? Following that curiosity, I learned that Mariner 9 sent its pictures of Mars home using a code built from Hadamard matrices, and that Voyager used the Golay code at Jupiter and Saturn. Later, Maryna Viazovska's Fields Medal for her work on sphere packing was in the news. The 24-dimensional case of that work runs through the very same Golay code.

I never expected any of it to matter for my own research, but the RNN problem in that note turned out to need the same geometry: equiangular vectors, Hadamard matrices, packings of lines. This post is that old note, cleaned up. The [last section](#6-related-ideas-codes-packings-and-sparse-coding) closes the loop.

---

## The setup

An RNN's $n$-dimensional hidden layer receives two input channels, **A** and **B**. Both come from the **same generative process**. I wanted the hidden activations to represent A along one specific principal axis, as **separated as possible** from how B is represented, **but without simply becoming orthogonal to it**.

That last condition matters. If the two channels share an underlying process, they should share representational structure. Forcing them into orthogonal subspaces would throw that structure away. So the question becomes:

> If A's coding axis has to stay inside (or partly inside) B's subspace, what is the largest angle it can keep from *every one* of B's coding axes at once?

My original note answered this in one line:

> Any eigenvector of the 2nd subspace would have to be equiangular from all basis vectors in the 1st subspace, at an angle of $\arccos(1/\sqrt{N})$.

The rest of this post explains why that's true, what $N$ actually has to be, and where it connects to existing math (Grassmannian frames, mutually unbiased bases, Stiefel manifolds). Then it turns the idea into a working loss.

---

## 1. The equiangular vector

Let $b_1, \dots, b_k$ be an orthonormal basis for B's subspace. These are B's principal axes. For a unit vector $a$ that lies inside that subspace, its coordinates are its direction cosines:

$$
a = \sum_{i=1}^{k} c_i\, b_i, \qquad c_i = \cos\theta_i = \langle a, b_i\rangle .
$$

Requiring every angle $\theta_i$ to be equal is the same as requiring every coordinate $c_i$ to be equal. So $a \propto (1, 1, \dots, 1)$, and after normalizing:

$$
c_i = \frac{1}{\sqrt{k}}, \qquad \theta_i = \arccos\frac{1}{\sqrt{k}} .
$$

That gives 45° for $k=2$, about 54.7° for $k=3$, 60° for $k=4$, and an approach to (but never arrival at) 90° as $k$ grows. Any sign pattern $(\pm1, \dots, \pm1)/\sqrt{k}$ works equally well if only the size of each angle matters.

### Why this is the best possible

Because $a$ is a unit vector, $\sum_i c_i^2 = 1$. The *average* squared cosine is therefore $1/k$, so at least one $|c_i| \ge 1/\sqrt{k}$. No vector in the subspace can stay further than $\arccos(1/\sqrt{k})$ from all of B's axes, and the equiangular vector is the only kind that reaches that limit.

> **Correction to my old note:** the $N$ in $\arccos(\sqrt N / N)$ must be **$k$, the dimension of B's subspace**, not the hidden size $n$. With $n = 128$ hidden units and $k = 3$ axes, the limit is about 54.7°, not about 85°.

### Allowing A's axis to leave the subspace

Let $\rho = \sum_i c_i^2 = \lVert Q_B^\top a \rVert^2$ be the fraction of $a$ that lies inside span(B). Here $Q_B = [b_1 \cdots b_k]$, and $\rho = \cos^2$ of the angle between $a$ and the subspace. The same argument now gives $\max_i c_i^2 \ge \rho/k$, so the best achievable angle is

$$
\theta^\star = \arccos\sqrt{\rho / k}.
$$

<p align="center"><img src="figures/angle_vs_k.png" width="640" alt="Largest achievable angle to every B axis, arccos(sqrt(rho/k)), against k for rho = 1, 0.5 and 0.25"></p>

$\rho$ is the "not orthogonal" knob. At $\rho = 0$ the axis is orthogonal to B, every angle is 90°, and equiangularity stops meaning anything.

---

## 2. Principal angles can't see this

The standard way to compare two subspaces is with **principal angles**. Take the SVD of the cross-cosine matrix

$$
Q_A^\top Q_B = U\,\Sigma\,V^\top, \qquad \Sigma = \mathrm{diag}(\cos\phi_1, \dots, \cos\phi_k).
$$

In the paired bases $Q_A U$ and $Q_B V$, the cross-cosine matrix is **diagonal**: each axis lines up with exactly one partner. That is the opposite of equiangular.

Principal angles also **don't depend on the basis**. If the network represents A and B in the *same* subspace but rotates the coding axes within it, every principal angle is 0°, and principal angles report that nothing changed.

The two measures answer different questions:

| | measures | depends on |
|---|---|---|
| principal angles / overlap $\rho$ | *how much* the subspaces overlap | only the spans |
| axis-level cosines $c_i$ | *how the code is arranged* inside the overlap | the specific axes (eigenvectors) |

An equiangular arrangement is the configuration where the overlap is as scrambled as possible relative to B's axes.

### Stiefel vs. Grassmann

The cleanest way to state this is geometric:

- The **Stiefel manifold** $V(k, n)$ is the set of orthonormal $k$-frames, i.e. $n \times k$ matrices with $Q^\top Q = I$. A point is a specific set of axes.
- The **Grassmannian** $\mathrm{Gr}(k, n) = V(k,n)/O(k)$ is the set of $k$-dimensional subspaces: frames with rotations inside the subspace factored out.

Principal angles and $\rho$ live on the Grassmannian. The equiangular condition lives on the Stiefel manifold: it is invariant only under sign flips and reordering of B's axes, not under all of $O(k)$. That is exactly the symmetry PCA eigenvectors have, which is why the note talks about *eigenvectors* and not just subspaces. So the original note was really a Stiefel-manifold calculation: **how far apart can two frames be while sitting at the same point on the Grassmannian?**

---

## 3. When several axes must be unbiased at once

My note also guessed that, because the rotations act on the *eigenvectors* (which are fixed), the best achievable cosine is "likely even higher". That is true in some dimensions, but not for the reason I gave.

A single equiangular vector exists for every $k$. The trouble starts when **several mutually orthogonal axes must each be equiangular** to B's basis. Then every axis needs entries $\pm 1/\sqrt{k}$ in B's basis, and those axes are rows of a (partial) **Hadamard matrix**. Two such bases are called **mutually unbiased**.

- For **odd $k > 1$**, at most **one** such axis exists: two $\pm1$ vectors of odd length have an odd dot product, which can never be 0.
- For **$k \equiv 2 \pmod 4$**, at most **two** exist.
- For **$k = 1, 2$ or a multiple of 4**, a full basis can be unbiased with B's, at least wherever Hadamard matrices are known. Their existence for *every* multiple of 4 is a famous open conjecture.
- Over the **complex numbers** the Fourier matrix always works, so the obstruction disappears.

So with two A axes and $k = 3$, some A axis is forced closer than 54.7° to some B axis. The best you can do is $\cos = 2/3$, about 48.2°, for example with $(2, 2, -1)/3$ and $(2, -1, 2)/3$.

This links to a well-studied area. A **Grassmannian frame** is a set of unit vectors whose worst pairwise overlap (the *coherence*) is as small as possible; the **Welch bound** gives the lower limit on coherence. In sparse coding, a union of two orthonormal bases always has coherence $\ge 1/\sqrt{k}$, with equality exactly for mutually unbiased bases. That low coherence is what guarantees sparse codes in the combined dictionary are unique and recoverable. The same objects appear as codebooks in MIMO communications.

---

## 4. Turning it into a loss

Let $a$ be A's top principal axis, $Q_B$ B's top-$k$ principal axes, and $c = Q_B^\top a$. The loss separates the two geometric quantities so each can be controlled independently:

$$
\mathcal{L} \;=\; w_c\Big(1 - \tfrac{\lambda_1^A}{\mathrm{tr}\Sigma_A}\Big)
\;+\; w_o\,(\rho - \rho^\star)^2
\;+\; w_s\,\frac{k\cdot\mathrm{IPR} - 1}{k-1},
\qquad
\rho = \sum_i c_i^2,\quad
\mathrm{IPR} = \frac{\sum_i c_i^4}{\rho^2}.
$$

- **Concentration** puts A's variance on one principal axis.
- **Overlap** holds $\rho$ at a target $\rho^\star > 0$, so A's axis can't simply become orthogonal to B. This is the "same generative process" constraint.
- **Scrambling** uses the inverse participation ratio (IPR) of the cosines. By Cauchy–Schwarz, $\mathrm{IPR} \ge 1/k$, with equality exactly when all $|c_i|$ are equal. It doesn't depend on $\rho$, so it controls only the *arrangement* of the overlap, never its *size*. The rescaled term runs from 0 (equiangular) to 1 (aligned with a single B axis).

At the optimum, every B axis sees A's axis at $\arccos\sqrt{\rho^\star/k}$.

### Toy check

As a stand-in for the RNN's hidden layer, A and B are linear read-ins of the **same** 6-dimensional latent process into a 16-dimensional hidden space, plus independent isotropic noise. Only the read-in weights are trained, on this loss alone ($k = 4$, Adam, 3000 steps).

| target ρ | final ρ | A variance on top axis | angles to B's 4 axes | predicted |
|---|---|---|---|---|
| 1.0 | 0.997 | 99.9% | 60.0°, 59.9°, 60.1°, 60.2° | 60.0° |
| 0.5 | 0.499 | 99.9% | 69.3°, 69.2°, 69.3°, 69.4° | 69.3° |

<p align="center"><img src="figures/training.png" width="760" alt="Angles from A's axis to each of B's 4 axes during training, converging to 60.0 degrees (rho = 1) and 69.3 degrees (rho = 0.5)"></p>

---

## 5. Practical caveats

**Degenerate eigenvalues.** Gradients through eigenvectors scale like $1/(\lambda_i - \lambda_j)$. When two eigenvalues are close, the individual axes are ill-defined: only their span is (they become Grassmannian, not Stiefel), the scrambling term has no well-defined value, and gradients blow up. The code detaches B's axes by default and uses only squared and quartic cosines, so the sign of an eigenvector doesn't matter. But this doesn't fix near-degeneracy.

**Choosing $k$.** It is tempting to think degeneracy appears exactly when $k = n$. Not quite: what matters is whether $k$ exceeds the **effective rank** of the activations. Hidden states driven by a $d$-dimensional latent process have about $d$ large eigenvalues and then a near-flat noise floor, which is (near-)degenerate. Pick $k$ at a clear gap in B's spectrum, inside the effective rank. Also note that at $k = n$ the subspace is the whole space, so $\rho \equiv 1$ and the overlap term does nothing.

**A more stable alternative.** Replace the eigenvectors with *learnable* orthonormal axes, e.g. via `torch.nn.utils.parametrizations.orthogonal` or geotorch. This is optimization directly on the Stiefel manifold, and it never needs an eigendecomposition.

**$\rho^\star = 0$.** With a tiny $\rho$, the small constant ε in the IPR denominator dominates, and the unclamped term would reward collapsing to orthogonal. The code clamps the term at 0; for $\rho^\star = 0$, set `w_scramble=0`.

**Concentration is strong.** In the toy, A collapses to essentially one dimension. In a real RNN that would probably destroy other information A carries, so weight this term lower.

**What "separation" means.** Equiangular means *no B axis is preferred*, with every axis weighted equally. If what you care about is how much of B's *variance* leaks onto A's axis, that's a different objective: penalizing $a^\top \Sigma_B\, a$ pushes $a$ toward B's lowest-variance direction, not toward equiangular.

---

## 6. Related ideas: codes, packings and sparse coding

### The Mariner 9 codebook is the equiangular construction

Mariner 9 (1971) encoded each 6-bit pixel as a 32-bit codeword from a $(32, 6, 16)$ Hadamard code, also known as the first-order Reed–Muller code. The 64 codewords are the rows of a $32 \times 32$ Hadamard matrix $H$ together with the rows of $-H$.

Write each codeword as a $\pm 1$ vector divided by $\sqrt{32}$. Then:

- any two codewords are either **orthogonal** or **exact opposites**: a Hamming distance of at least 16 out of 32 is the same as a cosine of at most 0;
- every codeword sits at $|\cos| = 1/\sqrt{32}$ to every standard basis vector, which is **exactly the equiangular vector** from section 1. The all-ones row is the $(1, \dots, 1)/\sqrt{N}$ vector from my original note.

So the mutually unbiased bases of section 3 are literally the codebook that carried pictures of Mars home. The parity argument from section 3 is why the length has to be a multiple of 4. It is a power of 2 because the code is linear: it is built with Sylvester's doubling construction, which repeatedly doubles a Hadamard matrix $H$ by arranging $H$, $H$, $H$ and $-H$ in a $2 \times 2$ block pattern, starting from $H = [1]$.

### Codes are sphere packings

Shannon's picture of a noisy channel treats each codeword as the centre of a ball of likely noise. Decoding works when those balls don't overlap, so a good code is a good packing. For $\pm 1$ codewords of length $N$, Hamming distance $d$ and angle are the same thing: $\cos\theta = 1 - 2d/N$.

Minimizing the worst $|\cos|$ between unit vectors, as in sections 1–4, is a packing problem too. Because $v$ and $-v$ count as the same, it packs *lines* through the origin rather than points on a sphere. That is packing in projective space, the simplest Grassmannian, and it is the problem studied by Conway, Hardin & Sloane.

### Voyager, the Golay code and Viazovska

Voyager encoded its Jupiter and Saturn images with the Golay code before switching to Reed–Solomon codes. The extended $[24, 12, 8]$ Golay code is the starting point for building the **Leech lattice**. Building on Viazovska's 2016 solution in dimension 8 (where the $E_8$ lattice can be built the same way from the $[8, 4, 4]$ extended Hamming code), Cohn, Kumar, Miller, Radchenko and Viazovska proved that the Leech lattice is the densest sphere packing in 24 dimensions.

### Sparse coding uses the same geometry

Sparse coding (representing a signal with a few elements of a dictionary) relies on the same quantity, coherence. As in section 3, low coherence between two bases is what guarantees that a sparse code is unique and recoverable.

| | wants vectors spread apart so that… | measured by |
|---|---|---|
| error-correcting codes | noise can't turn one codeword into another | minimum Hamming distance |
| sparse coding / compressed sensing | dictionary elements can't stand in for one another | coherence |
| Grassmannian packing | lines or subspaces are as spread out as possible | minimum principal angle |
| this post's RNN loss | A's axis favours none of B's axes | worst cosine (via the IPR term) |

There is one deliberate difference. Codes and packings want *maximal* separation. The loss here stops short of that, holding the overlap $\rho > 0$ because A and B come from the same process. It is closer to designing a code for two correlated sources than to a pure packing problem.

---
## Postscript: Plato's Key
 
While I was writing this up, Hazy Research published [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Cheng, Liu, Yau & Ré, 2026). It tests the Platonic Representation Hypothesis, the idea that separately trained networks converge on a shared representation of the world, by asking whether two LLMs' hidden states are not just *similar* but *interchangeable*. For factual recall, largely yes. They take one model's internal "key" for a subject (e.g. *France*), map it into another model with a shift, an orthogonal rotation and a single global scale, all fitted in closed form, and the receiving model often produces the right answer.
 
None of this post's vocabulary appears there, but the geometry is the same, seen from the other side.
 
**The same SVD, used the other way round.** Their rotation is orthogonal Procrustes: take the SVD $U\Sigma V^\top$ of the cross-covariance between the two models' keys and set $R = UV^\top$. Section 2 took the same kind of SVD and read off $\Sigma$, the principal angles, which say *how far apart* two frames are. Procrustes keeps $U$ and $V$ instead, which give *the rotation that brings them back together*. $R$ is itself a point on a Stiefel manifold.
 
**Similar geometry is not the same as usable geometry.** They find that a standard representational-similarity measure picks the wrong layers: layers chosen for similarity transfer far worse than layers chosen by transfer itself. That is section 2's point at a much larger scale. A measure that ignores the basis (principal angles, or nearest-neighbour overlap) cannot see how the code is laid out in the coordinates the next layer actually reads.
 
**A rotation can undo the equiangular scrambling.** If A's axes and B's axes span the same subspace, the equiangular (mutually unbiased) arrangement is just a rotation of B's basis. A reader that sees paired examples can learn that rotation with Procrustes and undo it exactly. So the loss in section 4 separates A from B *in the readout axes*, not *in information*. That is what I wanted, since two channels from the same process should keep their shared structure. But it is worth stating plainly: equiangular separation protects against a fixed, axis-aligned reader, not against one that can rotate.
 
**Their map preserves every quantity in this post.** A shift, a rotation and one uniform scale leave all cosines unchanged, so $\rho$, the IPR term and any equiangular structure would carry across such a map intact. They also report that a few hundred top principal components carry most of what transfers, which echoes the section 5 advice to choose $k$ within the effective rank.
 
**An experiment it suggests.** My two channels come from one generative process, just as their two models learned from one world. Their test can be run on the RNN directly: fit a Procrustes rotation from A's hidden states to B's on paired inputs, then check whether B's readout can decode the rotated A states, with and without the equiangular loss. If the loss works as intended, transfer should be low without the rotation (the axes are scrambled) and high with it (the shared information survives).

---

## Reproduce

```bash
pip install torch numpy matplotlib
python equiangular_loss.py   # quick sanity check
python make_figures.py       # regenerates figures/ and the table above
```

- [`equiangular_loss.py`](equiangular_loss.py) has the loss
- [`make_figures.py`](make_figures.py) has the toy experiment and figures

---

## License

The code (`*.py`) is released under the [MIT License](LICENSE). The text of this post and the figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): you can reuse and adapt them with attribution.

---

## References

- Björck, Å. & Golub, G. H. (1973). Numerical methods for computing angles between linear subspaces. *Mathematics of Computation*.
- Shannon, C. E. (1949). Communication in the presence of noise. *Proceedings of the IRE*.
- Conway, J. H. & Sloane, N. J. A. (1988). *Sphere Packings, Lattices and Groups*. Springer.
- Welch, L. R. (1974). Lower bounds on the maximum cross correlation of signals. *IEEE Transactions on Information Theory*.
- Conway, J. H., Hardin, R. H. & Sloane, N. J. A. (1996). Packing lines, planes, etc.: packings in Grassmannian spaces. *Experimental Mathematics*.
- Edelman, A., Arias, T. A. & Smith, S. T. (1998). The geometry of algorithms with orthogonality constraints. *SIAM Journal on Matrix Analysis and Applications*.
- Donoho, D. L. & Huo, X. (2001). Uncertainty principles and ideal atomic decomposition. *IEEE Transactions on Information Theory*.
- Elad, M. & Bruckstein, A. M. (2002). A generalized uncertainty principle and sparse representation in pairs of bases. *IEEE Transactions on Information Theory*.
- Strohmer, T. & Heath, R. W. (2003). Grassmannian frames with applications to coding and communication. *Applied and Computational Harmonic Analysis*.
- Love, D. J., Heath, R. W. & Strohmer, T. (2003). Grassmannian beamforming for multiple-input multiple-output wireless systems. *IEEE Transactions on Information Theory*.
- Viazovska, M. S. (2017). The sphere packing problem in dimension 8. *Annals of Mathematics* 185(3).
- Cohn, H., Kumar, A., Miller, S. D., Radchenko, D. & Viazovska, M. S. (2017). The sphere packing problem in dimension 24. *Annals of Mathematics* 185(3), 1017–1033.
- Lezcano-Casado, M. & Martínez-Rubio, D. (2019). Cheap orthogonal constraints in neural networks. *ICML*.
- Cheng, V., Liu, J., Yau, M. & Ré, C. (2026). Plato's Key. *Hazy Research blog*. https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
