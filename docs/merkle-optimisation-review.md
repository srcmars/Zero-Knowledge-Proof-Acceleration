# **Merkle tree optimisation**

Building the Merkle tree is the slowest part of our commit step. Sharing the hashing between the CPU and GPU makes it faster, but joining the two halves loses most of the gain. This table compares our plan with research papers and one existing project, the Flock challenge.

| Idea | Where we are | What the papers say | Verdict |
| :---- | :---- | :---- | :---- |
| **Focus on the Merkle tree** | It takes about 60–70% of our commit time on the GPU | [UniZK (2025)](https://people.iiis.tsinghua.edu.cn/~gaomy/pubs/unizk.asplos25.pdf): it took 57–69% of the time to make a proof (p.4) | Yes, worth doing |
| **Share the rows between the CPU and GPU** | [Quick tests](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/blob/merkle/row-split/whir-p3-metal/docs/merkle-split.md): between 8% faster and 10% slower | [FusionML (2026)](https://arxiv.org/pdf/2607.22785): sharing rows was 1.15–1.38× faster on five Apple chips, for AI work (p.1) [Zhang et al. (2016)](https://ieeexplore.ieee.org/abstract/document/7501903): only 8 of 42 programs got faster. It rarely helped when the GPU was much faster than the CPU (p.1, p.11) [Flock challenge](https://github.com/Layr-Labs/flock-challenge/pull/376) (not a paper, existing implementation): already does this on Apple chips | Could work, but we must test it |
| **Build one tree together, not two that get joined** | [Planned](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/blob/merkle/row-split/whir-p3-metal/docs/merkle-split.md), not built. Joining took about 6 ms in our large test | [Beischl et al. (2026)](https://db.in.tum.de/~beischl/papers/Evaluating_Apple_Silicon_for_Data_Processing.pdf): sharing work helped when joining the results was cheap. Slow joining cancelled the gain in some tests (p.7) [Flock challenge](https://github.com/Layr-Labs/flock-challenge/pull/376) (not a paper, existing implementation): the CPU and GPU fill in different parts of one tree | **Build this first** |
| **Find how many rows the CPU should get** | [Quick tests](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/blob/merkle/row-split/whir-p3-metal/docs/merkle-split.md): about 13–20%. Our estimate for the M4 Pro is 27–29% | [FusionML (2026)](https://arxiv.org/pdf/2607.22785): time the CPU and GPU while both are running. Timing them separately gives the CPU too much work (p.3) [Kaleem et al. (2014)](https://iss.oden.utexas.edu/Publications/Papers/PACT14.pdf): short timing tests got within 3.2% of the best split (p.10) [Flock challenge](https://github.com/Layr-Labs/flock-challenge/pull/376) (not a paper, existing implementation): about 44% was best on an M4 Pro, but that included NTT work | Do second: try 15–35% |
| **Predict the best split without testing every option** | We have an early model, but it cannot do this yet | [Zhang et al. (2016)](https://ieeexplore.ieee.org/abstract/document/7501903): a simple formula reached 87.7% of the best speed (p.13) | Our main contribution |
| **Let the CPU keep hashing until the GPU finishes** | New idea, not tested | [Kaleem et al. (2014)](https://iss.oden.utexas.edu/Publications/Papers/PACT14.pdf): the CPU keeps working while the GPU does its part (p.6) [Beischl et al. (2026)](https://db.in.tum.de/~beischl/papers/Evaluating_Apple_Silicon_for_Data_Processing.pdf): on Apple chips, the CPU and GPU can end up doing the same work twice if they pick jobs from one shared list (p.5) [Flock challenge](https://github.com/Layr-Labs/flock-challenge/blob/16a0e7a21db1d8d4f905cb9ecb2c593eb6cf7312/crates/flock-core/src/gpu_commit.rs#L4105) (not a paper, existing implementation): the CPU hashes 1,024 rows at a time until the GPU finishes | Do third |
| **Reuse the same memory each time** | Our code seems to ask for new memory on every commit | [Beischl et al. (2026)](https://db.in.tum.de/~beischl/papers/Evaluating_Apple_Silicon_for_Data_Processing.pdf): setting up new memory takes time. Reusing it made that cost almost zero (p.3) | Measure it first |

**About Flock:** It is an open coding competition, not a paper

**Limits:** Only UniZK covers Merkle trees. Zhang and Kaleem used older chips that are not Apple’s, so we use their methods. Our own tests were small, so we need a full run on the M4 Pro.

**What each paper does**

[UniZK (2025)](https://people.iiis.tsinghua.edu.cn/~gaomy/pubs/unizk.asplos25.pdf): designs a new chip that makes zero-knowledge proofs faster. It first measures which steps take the most time.

[FusionML (2026)](https://arxiv.org/pdf/2607.22785): splits the rows of AI calculations between the CPU and GPU on five Apple chips, and tests when this helps.

[Beischl et al. (2026)](https://db.in.tum.de/~beischl/papers/Evaluating_Apple_Silicon_for_Data_Processing.pdf): runs database searches on Apple chips using the CPU, the GPU or both, and measures the extra costs of sharing.

[Zhang et al. (2016)](https://ieeexplore.ieee.org/abstract/document/7501903): runs 42 programs on chips with a built-in GPU to see which ones get faster when the CPU and GPU share the work.

[Kaleem et al. (2014)](https://iss.oden.utexas.edu/Publications/Papers/PACT14.pdf): times a small part of the work on the CPU and GPU while the program runs, then uses that to split the rest.

[Flock challenge](https://github.com/Layr-Labs/flock-challenge/pull/376) (not a paper, existing implementation): people compete to make the Flock proof program run faster on a Mac.