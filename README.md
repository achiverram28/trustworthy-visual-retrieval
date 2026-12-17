# What Does a MaxSim Match Explain?

**Evidence and decisions in visual document retrieval**  
Ram Samarth B B · Department of Computer Science, Yale University

Do the regions identified by MaxSim explain why one page outranks another? This repository accompanies a study of four frozen late-interaction checkpoints on eight ViDoRe V3 collections. It evaluates query-template contributions, spatial grounding, semantic robustness and the effect of document vector selection on individual retrieval decisions.

## Reproduce the report

Use Python 3.12 on a CPU. From the repository root, run the following commands on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests -v
```

After dependency installation, all commands run offline. No CUDA, API keys, checkpoint downloads or machine-specific paths are needed. The exact versions used for validation are in [tested-versions.txt](tested-versions.txt). The replay verifies SHA-256 digests, rebuilds 15 CSV files in `tables/`, and saves PDF and PNG versions of the three figures in `figures/`. It prints a PASS message after completing all checks. The test suite contains eight additional checks. Run `python plots.py` to regenerate just the figures.

**Reproduction scope.** This is an analysis reproduction from archived experiment records. It reconstructs baseline nDCG from ranked page IDs and judgments. It computes the remaining tables from saved per-query, per-pair and per-intervention measurements. It includes the algorithms for use on new arrays and the original synthetic stimuli. A full GPU rerun of the encoders, cache construction and pixel perturbations requires external models, benchmark images, adapters and validation infrastructure. These resources are outside the release. Pruned ranks 2–10 were not exported, so compression uses saved per-query nDCG and independently checks top-1 changes from page IDs.

## Guide to the results

| Report | Computation | Regenerated output |
|---|---|---|
| §3, Table 1 | Linear-gain nDCG@10 from archived ranks | [Native retrieval](tables/01_native.csv) |
| §4, Table 2 | Structural omission and matched reassignment | [Effects and intervals](tables/02_structural.csv) · [Domains](tables/02_domains.csv) |
| §5, Table 3 | Evidence coverage and loss of strict leads | [Evidence](tables/03_evidence.csv) · [Domain results](tables/03_domains.csv) · [Shared pages](tables/03_same_page.csv) |
| §5, pixel controls | Paired bootstrap and held-out-domain regression | [Pixel effects](tables/pixel_contrasts.csv) · [Validation](tables/pixel_status.csv) · [Substitution](tables/substitution.csv) |
| §6, Table 4 | Two opposing claims with a fixed distractor | [Pairs](tables/04_twins.csv) · [Phrasing](tables/04_phrasing.csv) · [Strict criterion](tables/04_strict.csv) |
| §7, Table 5 | Retrieval, grade changes and margin quartiles | [Compression](tables/05_compression.csv) · [Grades](tables/05_grades.csv) · [Quartiles](tables/05_margins.csv) |

### Evidence localization and retrieval sensitivity

At a 20% area budget, spatial expansion covered more annotated evidence, while Top-5 deletion erased more strict leads in all 32 checkpoint–domain comparisons. The figure shows a separate test in which selected pixels were whitened and pages were re-encoded. Each point represents Top-5 minus Spatial. Intervals are pointwise 95% paired bootstrap intervals. Pooled intervals preserve domain counts. The two columns use different units.

![Coverage in percentage points and control-adjusted loss in thousandths per position](figures/pixel.png)

### Semantic robustness

The route panels below come from the original evaluation stimuli. The first two pages differ in the direction of the arrow. The third expresses the first route using explicit labels. The lower distractor panel is omitted here. A pair succeeds only if both opposing queries favor their corresponding pages.

![Opposing route diagrams and explicit From and To fields](figures/routes.png)

### Stability under index compression

Contrast retained 98.0% and 98.5% of full-index mean nDCG@10 at 25% visual retention. The first result changed for 370 and 460 of 2,419 queries on PPLX 0.6B and Nemotron 4B, respectively. A change can increase, decrease or preserve the recorded relevance grade.

![Contrast retention curve and top-ranked page changes by original score gap](figures/stability.png)

## Code and inputs

- [reproduce.py](reproduce.py) verifies inputs and computes tables. [plots.py](plots.py) produces publication figures with Matplotlib.
- [methods/kernels.py](methods/kernels.py) provides NumPy routines for MaxSim, within-domain structural reassignment, substitute loss, control-adjusted pixel loss, paired preferences and greedy vector selection.
- [methods/evidence.py](methods/evidence.py) is a standalone regular-grid reference implementation for new similarity matrices. The replay reads the measured coverage and deletion losses to preserve the original mask, seed and precision choices.
- [methods/fixture.py](methods/fixture.py) builds the 192 synthetic pages. Run `python methods/fixture.py` optionally with DejaVu Sans installed. It writes to `methods/pages/`. Font rasterization may vary by system. The plots use the exact PNGs in `data/pages.zip` and check their hashes.
- [Data and protocol](PROTOCOL.md) describes provenance, row counts, seeds, filtering, estimator definitions and limitations. [Domain counts](data/domains.csv) give dataset statistics.

## LaTeX integration

Copy the `latex/` and `figures/` directories into the paper project. Load `graphicx` in the preamble. Place these commands in their respective sections.

```latex
\input{latex/pixel}      % Section 5
\input{latex/routes}     % Section 6
\input{latex/stability}  % Section 7
```

Use `Fig.~\ref{fig:pixel}`, `Fig.~\ref{fig:routes}` and `Fig.~\ref{fig:stability}` for cross-references. Compile `preview.tex` with pdfLaTeX for a standalone preview.

## Benchmark and checkpoints

The original evaluation used [ViDoRe V3](https://aclanthology.org/2026.acl-long.755/), [PPLX Embed V2 Late 0.6B](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b) and [9B](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b), and [Nemotron ColEmbed VL V2 4B](https://huggingface.co/nvidia/nemotron-colembed-vl-4b-v2) and [8B](https://huggingface.co/nvidia/nemotron-colembed-vl-8b-v2). The corpus images and model weights remain with their providers. Consult the respective dataset and model terms for reuse.
