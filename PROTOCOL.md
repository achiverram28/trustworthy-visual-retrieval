# Data provenance and analysis protocol

The release contains compact extracts from completed evaluation runs. The files in `data/` are the input records. The replay never reads the published tables to compute a result. SHA-256 checks protect all inputs. The domain identifier is part of every query and page key. Gzip-compressed CSV files can be read directly by pandas.

## Retrieval and structural contributions

- `domains.csv` gives coverage across the eight study collections. In total, 2,419 English queries search 19,252 pages in the original document languages. Each query searches its own collection.
- `ranking.csv.gz` contains 9,676 checkpoint–query records from the native ranking export. `qrels.csv.gz` gives 12,336 positively judged query–page pairs. Linear nDCG@10 uses relevance divided by log2(rank + 1), normalized by the ideal ranking. Unjudged pages receive zero gain. Ties were resolved by document ID during ranking.
- `structural.csv.gz` contains 9,468 eligible records from the component swap run. Within each checkpoint and domain, donors matched content length and structural token IDs. Twenty permutations forbade self-assignment and could repeat. The records store average drops, so the replay resamples the matched groups rather than generating new donors. The block ID identifies connected donor groups. Omission uses full minus content nDCG on the same matched queries. Intervals use 5,000 percentile bootstrap replicates, resampling blocks within domains with seed 1973 and fixed domain weights. PPLX has no suffix.

## Spatial evidence

- `evidence.csv.gz` contains all 148,032 positive pair–checkpoint–selector rows for the 20% spatial budget. The 40 by 40 grid assigns 320 cells to each mask. All nonvisual embeddings remain available. The three selectors are Winner, Spatial and Top-5. The export stores per-position deletion loss and margin on the same scale.
- Coverage is the fraction of annotated area selected, averaged over annotators. Restrict the joint comparison to annotated pairs with positive margins against the highest-scoring page without a positive judgment. A tie after deletion eliminates a strict lead. Within each method, average eligible pages per query and then weight queries equally. The shared-page check requires all four checkpoints to have the same annotated positive page at rank one with a positive lead.
- `status.csv` accounts for all 384 planned pixel cases, including numerical exclusions. `cases.csv` includes 159 PPLX and 168 Nemotron validated cases, regardless of rank. No Nemotron computer science cases passed. `replacement.csv` contains the corresponding per-selector summaries. A single case ID may appear in both checkpoints. The measurement unit is a model–case pair.
- The pixel experiment whitened selected cells and re-encoded pages. Control-adjusted loss equals the mean score under two control masks minus the target-mask score, divided by query length. The two controls matched pixel count, spatial characteristics and mean darkness. Per-case contrasts are Top-5 minus Spatial. Coverage is plotted in percentage points and adjusted loss in thousandths per query position. For example, 4.51 in panel (b) means 0.00451. For each checkpoint and metric, draw 2,000 bootstrap samples of paired differences with replacement inside each domain using seed 1234. Pool replicates by preserving domain sample sizes. Interpret intervals as pointwise, conditional on validation.
- The regression uses positions for which both masks removed the winner. Hold out one domain at a time and fit ordinary least squares with an intercept on the others. Compare each predictor separately against the training mean using 1 minus the ratio of pooled held-out mean squared errors. This is an exploratory association. Mask construction directly favors removal of close substitutes.

## Synthetic relational comparisons

- `pages.zip` contains the original rendered stimuli and a manifest with paired queries, signs and hashes. The fixture generator uses seeds 982 through 993. Each task and view has 12 seeds, four pages per seed and two independently varied panels.
- `twins.csv.gz` includes the 384 native score-margin rows. Each row supplies four signed margins. Columns delta0 and delta1 give the first claim at two distractor settings. Columns delta2 and delta3 give the opposing claim in the same order. Positive values favor the correct page. The measurement unit fixes the distractor and compares two claims. The 96 pairs per model, task and representation share seeds and pages.
- The report uses paired correctness as a descriptive diagnostic. Both correct and same page do not exhaust the outcomes because both preferences can be wrong. The original stricter test required separation across both distractor settings and both phrasings. Neither checkpoint passed any of 24 target panels in any view, including explicit controls. The replay includes that floor result in `04_strict.csv`. Synthetic tasks measure these particular relations and templates.

## Compression

- `index.csv.gz` contains 91,922 per-query records for two checkpoints and 19 configurations. `sizes.csv.gz` stores the 304 domain-level records. Each page retains all nonvisual rows and a rounded-up fraction of visual rows. Budgets are 10%, 25% and 50%. Random results average three seeded permutations per query. Uniform samples evenly over a serpentine traversal of the visual grid.
- Support uses original visual unit directions as probes. Contrast adds normalized deviations from the page mean. Initialize with the vector maximizing mean probe similarity. Greedily add the best match for the currently worst approximated probe. If all deficits vanish, fill the remaining budget in row order. The selector uses a quadratic visual Gram matrix and no test queries. Estimated storage counts two bytes per embedding coordinate and four bytes per retained row ID in a compressed index. These are simulated storage requirements. No serving latency or serialized index size was measured.
- Top-1 change compares page IDs. Relevance-grade changes use the same positive judgments and zero-gain convention as retrieval. A change need not imply a less relevant result. The gap for Figure 3 uses the original first and second page scores divided by query length. Assign quartiles separately within each checkpoint and domain. This retrospective diagnostic differs from the fixed positive-versus-competitor margin used in the spatial study.

## Using the selector with new arrays

Run this example from the repository root. The small array illustrates the API and does not contribute to reported measurements.

```python
import numpy as np
from methods.kernels import subsets, maxsim

page = np.eye(5, dtype=np.float32)
meta = dict(grid_h=2, grid_w=2, visual_rows=[0,1,2,3], length=5)
visual = page[meta["visual_rows"]]
keep = subsets(visual @ visual.T, meta, "example", [.25])["contrast_25"]
query = page[[0,4]]
print(maxsim(query, page)[0], maxsim(query, page[keep])[0])
```
