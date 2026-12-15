# ViralCanvas training data and ViralVis-Bench provenance

ViralCanvas uses a large nucleotide corpus for model training and a smaller, frozen benchmark for evaluation. The model training corpus contains 29,148,888 eligible nucleotide records. ViralVis-Bench contains 19,912 genome-context windows and 5,318 distinct coding sequences (CDSs) across its two single-CDS panels. These numbers count different units. The public image track covers these items, including the probe-fitting splits. It releases paired renderings, image-level labels and memberships. Nucleotide release is limited to independently identified laboratory phage controls that occur in the freeze. The descriptions below distinguish the research inputs from the public image track.

## Model training

| Stage | Input and sampling population | Supervision |
| --- | --- | --- |
| S1, sequence encoder | DNA and RNA records from the six sources below. The index includes genomic records and gene fragments. Training continues from LucaVirus-mask-step3.8M. | Sequence self-supervision. The paper uses the encoder saved at step 37,746. |
| S2, sequence-to-image generation | The same unlabeled nucleotide training pool, with the S1 encoder frozen. An additional unpaired synthetic image collection supplies the style reference. | Cross-representation recovery and self-supervised interventional alignment. The paper evaluates the checkpoint at step 3,673. |
| S3, semantic grounding | The unlabeled stream continues. Labeled examples come from translation-verified RefSeq CDSs and complete INPHARED2 CDSs whose translations match source proteins. INPHARED2 contributes labeled examples to Train only. | PHROG functional class, cross-parent family membership and within-window functional-class relationships. Missing labels are masked per task. The paper evaluates step 16,800. |

### Nucleotide sources

The last two columns come from the frozen Train sampling index. “Eligible nt” is the sum of the index field `valid_nt`. Groups are counted distinctly within each source. Sequence sampling first weights each source by the square root of its eligible nucleotide count, then samples a group, a record and a window. These totals describe availability, not the frequency with which a particular record was seen during training.

| Sampling source | Historical input | Eligible nt | Groups within source |
| --- | --- | ---: | ---: |
| NCBI Viral RefSeq | Release 237, snapshot 2026-09-04. Genomic FASTA, GenBank annotations and translated proteins. | 252,349,503 | 13,452 |
| INPHARED2 | August 2026 GenomesDB archive, including the supplementary genomic FSA records from that archive. | 537,158,233 | 8,660 |
| OpenVirus RawData | LucaGroup/LucaVirus-OpenVirus-Gene-RawData, revision `e0257db24076f099ecdb3400b23b5af6d56f377a`. | 15,304,105,826 | 6,377,790 |
| OpenVirus-Gene | LucaGroup/LucaVirus-OpenVirus-Gene, revision `66eea0489dda48db45cdb68f55261c9ee30c5a9b`. Also supplies official split assignments. | 1,002,006 | 321 |
| MetaVR | NERSC snapshot 2026-10-10, `METAVR.fna.bgz`. The FASTA and metadata have separate file identities. | 223,004,613,004 | 21,448,820 |
| PhageScope | 26 nucleotide subcollections recorded on 2026-10-10, pooled under one sampling source. The lock lists each archive separately. | 10,687,411,694 | 312,682 |

OpenVirus-Prot is an auxiliary protein archive outside the nucleotide sampling pool. GenBank and IMG/VR records can also occur within upstream collections. The six rows identify the project's direct sampling sources after consolidation. The public lock supplies the original URLs, snapshot identifiers, historical byte lengths and SHA-256 digests for 40 upstream files, together with the two pretrained model revisions. A service URL can serve newer content. Compare each download against the recorded digest before reporting reproduction of this snapshot. [Upstream file lock](training_sources.lock.json)

### Processing and split assignment

1. Normalize nucleotide records, retaining their source identifiers and molecule-type metadata. The sequence representation uses T for U. Consolidate exact and reverse-complement duplicates and retain source aliases.
2. Form parent groups using documented parent relationships, accession links and verified fragment assignments. Apply `official_openvirus_parent_exact_v1` before drawing windows. For groups with conflicting OpenVirus-Gene assignments, Test takes precedence over Validation and Validation over Train. Assign the remaining groups by stable hash using fractions 0.90, 0.05 and 0.05 for Train, Validation and Test.
3. Construct the sampling index from Train records with positive eligible nucleotide content and exclude fragments already represented by their parent according to the index. The result contains 29,148,888 eligible records. The historical sampling-index digest and its six source totals are in the lock. The split isolates known parent links and exact sequence duplicates. More distant homologs can cross partitions, and upstream model pretraining exposure is unknown.
4. For S3, combine CDS coordinates and strand with a verified translation, then attach PHROG labels through exact protein matching. The semantic training manifest contains 28,950 parent records and 968,349 CDSs. Of these parents, 27,708 have a complete CDS that fits the 8K context. The addressable pool includes 82,513 CDSs with known function and 162,573 with a family assignment. There are 8,816 families eligible for cross-parent paired training. Family assignment and known function have different eligibility criteria.

The style collection `s2_style_nohelix_1000_v002` contains 1,019 unpaired synthetic image entries, with 830 used for training and 189 held out. The references supply visual texture and organization. No reference is a ground-truth image of a particular sequence. For a model release, the trained style adapter belongs with the weights. For a training-recipe release, document the prompt catalog, generation settings, split IDs and available seeds and digests separately. Exact regeneration of individual references depends on the availability of the historical generator and its settings.

## Frozen evaluation dataset

Use benchmark version `viralvis_bench_v2_20261206` and benchmark seed 42. The genome-context track uses greedy coverage with windows of up to 8,192 nucleotides. Short parents retain their actual length. Known parent groups remain disjoint across splits. Probe training samples come from the original Train partition, probe development from Validation and final evaluation from Test.

| 8K window provenance | Probe train | Probe dev | Test | Total windows | Distinct parent nucleotides |
| --- | ---: | ---: | ---: | ---: | ---: |
| NCBI Viral RefSeq | 2,715 | 500 | 16,412 | 19,627 | 6,445 |
| INPHARED2 | 285 | 0 | 0 | 285 | 285 |
| **Total** | **3,000** | **500** | **16,412** | **19,912** | **6,730** |

The single-CDS track uses complete, strand-oriented CDSs extracted from the frozen windows. Panel B has 1,500 probe-train, 500 probe-dev and 3,000 test CDSs. Panel A contains 352 unique test leaves for 10 protein-family trees and 1,280 topology quartets. Its intersection with Panel B Test is 34 CDSs, so their union has **5,000 + 352 − 34 = 5,318 unique CDSs**. Use the published panel memberships for scoring. The Test trees assess within-family topology on held-out parent genomes.

| Annotation source | Role in model training | Role in the benchmark |
| --- | --- | --- |
| PHROGs annotation table v4 and protein archive labeled 2021-03-10 | S3 class, family and relation supervision | Nine-class function evaluation and cross-parent family retrieval |
| ICTV 2025 MSL41.v1 and VMR MSL41.v1 dated 2026-07-29 | No taxonomy supervision in the evaluated S3 run | Genome-context taxonomy and probe stratification |
| Viral UniProtKB release 2026_03 | No text supervision in the evaluated S3 run | Protein-linked text with evidence tiers and multiple valid matches |
| Ten test-only locus trees | No tree supervision in the evaluated S3 run | Single-CDS quartet topology |

The benchmark records five protein homology protocols relative to the S3 training reference. Retain each record's existing flags for Standard, Exact-protein-disjoint, homology below 50%, homology below 30%, and no significant hit. A reader can use the frozen flags and task memberships to reproduce the benchmark without acquiring the training reference.
