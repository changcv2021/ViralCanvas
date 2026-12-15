# ViralCanvas

ViralCanvas encodes DNA and RNA sequences as 512 × 512 RGB images. **S1** extracts sequence features, **S2** learns to render them, and **S3** adds supervision from annotated coding sequences (CDSs). The images represent learned features. Their shapes and colors do not establish physical viral morphology.

**View S2 and S3 results online** · [8K test images](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/windows_8k/test) · [Single-CDS test images](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/single_cds/test)

[Model weights](#model-weights) · [Training](#how-we-trained-viralcanvas) · [All image splits](#visual-results) · [Render an example](#render-an-image) · [Dataset files](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/tree/63860b7344109896c4b1d4ded51763a8ecc900d0)

## Model weights

| Stage | Paper checkpoint | Download weights | Companion files |
| --- | ---: | --- | --- |
| [**S1** · Sequence encoder](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4/s1) | Step 37,746 | [encoder.safetensors](https://huggingface.co/benchmarkanon/ViralCanvas/resolve/09e32535068440a2ff5e61c512a67457f36771b4/s1/encoder.safetensors?download=true) (3.78 GB) | [Config](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s1/config.json) |
| [**S2** · Self-supervised generator](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4/s2) | Cycle 3,673 | [generator.safetensors](https://huggingface.co/benchmarkanon/ViralCanvas/resolve/09e32535068440a2ff5e61c512a67457f36771b4/s2/generator.safetensors?download=true) (737 MB) | [Config](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s2/inference.json) · [Empty prompt](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s2/empty_prompt.safetensors) |
| [**S3** · Semantically grounded generator](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4/s3) | Cycle 16,800 | [generator.safetensors](https://huggingface.co/benchmarkanon/ViralCanvas/resolve/09e32535068440a2ff5e61c512a67457f36771b4/s3/generator.safetensors?download=true) (737 MB) | [Config](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s3/inference.json) · [Empty prompt](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s3/empty_prompt.safetensors) |

Keep the two `generator.safetensors` files in separate `s2/` and `s3/` directories. Each stage uses its own configuration and cached prompt. The [rendering example](#render-an-image) downloads the files into the expected layout. Both generators require the separately distributed [Stable Diffusion 3.5 Medium backbone](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium).

[All model files](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4) · [Checkpoint metadata](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/checkpoints.json) · [SHA-256 checksums](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/checksums.json) · [Pinned revisions](release.json)

## How we trained ViralCanvas

The two evaluation tracks share the same checkpoints. The training pool contained **29,148,888 eligible nucleotide records** from NCBI Viral RefSeq, INPHARED2, OpenVirus RawData, OpenVirus-Gene, MetaVR and PhageScope. The benchmark contains **19,912 genome-context windows** and **5,318 unique single CDSs**. See [training sources and split rules](TRAINING_DATA.md) and the [source snapshots and checksums](training_sources.lock.json) for provenance.

### S1 — Learn sequence representations

We continued pretraining LucaVirus-mask-step3.8M on unlabeled sequence windows. The encoder learned to predict masked positions from their context using cross-entropy. This stage used no taxonomy, protein-family or functional labels. We froze the encoder after 37,746 AdamW updates covering 2,773,020 sampled windows, including repeats. Its last layer supplies a 2,560-dimensional representation at each input position. The released S1 file contains the embedding and encoder layers and excludes the training prediction head.

### S2 — Learn to render sequence features

We kept S1, the original SD3.5 Medium backbone and the VAE frozen. We first fit a style adapter for 500 updates on 830 unpaired synthetic reference images, then froze it. Each reference supplied a visual style without assigning a target image to a sequence.

The [spatial writer](viralcanvas/alignment.py) pools projected S1 features into groups of up to 32 positions and assigns them to a learned 16 × 16 grid. Four [spatial adapters](viralcanvas/image_models.py) inject this grid into the diffusion transformer. We trained the conditioning network, writer, adapters and image-side LoRA weights.

In both S2 and S3, each cycle used a base batch of 32 windows and alternated two AdamW updates.

1. **Reader update.** A DINOv2-based reader learned to recover global and local S1 features from the generated RGB image. Local queries supplied interval coordinates. The reader had no access to the original sequence features or the writer's map.
2. **Generator update.** We fixed the reader parameters and backpropagated the recovery losses through the image. Other objectives encouraged similar inputs to remain neighbors, consistent readings across noise seeds and variation across distinct inputs.

We added **Interventional Generative Alignment (IGA)** during S2. Paired renders shared noise and a spatial layout derived from the masked input. The loss compared the writer's map with the visual response and tested whether recovery changed more for the selected region than for other regions. S2 used no PHROG labels.

### S3 — Add biological supervision

We initialized the generator and reader from **S2 cycle 3,673**, created new task heads and optimizers, and started a new cycle counter. We kept S1 frozen. The annotation pool contained 968,349 CDSs from 28,950 RefSeq and INPHARED2 parent records. Exact protein matches linked a subset to PHROGs.

| Batch type | Sampling probability | Completed cycles |
| --- | ---: | ---: |
| Unlabeled windows | 40% | 6,694 |
| Annotated windows sampled individually | 40% | 6,768 |
| Cross-parent pairs | 20% | 3,338 |

The new heads operated on regional features read from the generated RGB image. CDS queries reused the existing local recovery loss. Each task averaged over its valid labels and skipped missing annotations.

| Objective | Reader weight | Generator weight |
| --- | ---: | ---: |
| Retained S2 objectives, including IGA | 1.00 | 1.00 |
| Nine-class PHROG function classification | 1.00 | 0.30 |
| Cross-parent protein-family contrastive learning | 0.50 | 0.15 |
| Shared functional class for two CDSs in a window | 0.10 | 0.05 |

The reader used the semantic weights immediately. We increased the three generator weights linearly from zero over 5,000 cycles. Two additional generator objectives compared spatial responses and regional erasure against shifted controls, each with a target weight of 0.05. ICTV taxonomy, tree topology and UniProt text were reserved for evaluation. The paper uses **S3 cycle 16,800**.

### What you can reproduce

You can compare the published image pairs without a GPU, render the bundled example with either generator, and reuse the [evaluation metrics](viralcanvas/metrics.py). The renderer accepts precomputed conditioning tensors and cannot directly process raw sequences. The training description documents the paper runs. The release excludes the training entry points, training-only readers and heads, optimizer states and full training corpus.

## Visual results

Open a split below to compare the **S2** and **S3** renderings of the same input in your browser. Each row contains two 512 × 512 images generated with seed 101. Look for the `s2_image` and `s3_image` columns. The viewer is public and requires no model download.

| Input | Test | Probe dev | Probe train |
| --- | ---: | ---: | ---: |
| 8K genome-context windows | [16,412 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/windows_8k/test) | [500 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/windows_8k/probe_dev) | [3,000 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/windows_8k/probe_train) |
| Single CDS | [3,318 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/single_cds/test) | [500 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/single_cds/probe_dev) | [1,500 pairs](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/viewer/single_cds/probe_train) |

The Single-CDS test viewer combines 3,000 Panel B test inputs and 352 Panel A tree leaves. The 34 inputs shared by both panels appear once. S1 provides sequence features, so the image comparison starts at S2.

### Read a frozen image pair

```python
from datasets import load_dataset

samples = load_dataset("benchmarkanon/ViralVis-Bench", "single_cds",
                       split="test", revision="63860b7344109896c4b1d4ded51763a8ecc900d0", streaming=True)
sample = next(iter(samples))
print(sample["sample_id"], sample["parent_group"])
sample["s2_image"].save("s2.png")
sample["s3_image"].save("s3.png")
```

Use the `windows_8k` configuration for whole-window taxonomy. The panel tables define CDS task eligibility. Ten tree IDs and 1,280 quartets are included. The image release preserves original generated PNG bytes, split memberships and stable sample IDs. The dataset card documents sequence coverage and limits to reproducing sequence-based comparisons from this public subset.

`viralcanvas/metrics.py` contains the original scoring functions for classification, cross-parent family ranking, retrieval summaries and parent-group bootstrap intervals. For cross-parent retrieval, join the Panel B test rows to your image embeddings using the panel's `id` and the image's `sample_id`. Keep eligible rows in the same order as the embedding matrix, then encode the identifiers as integers.

```python
import numpy as np
from viralcanvas.metrics import family_rank, retrieval_summary

family_ids = np.unique(panel_rows["family"], return_inverse=True)[1]
parent_ids = np.unique(panel_rows["parent_group"], return_inverse=True)[1]
scores = retrieval_summary(family_rank(embeddings, family_ids, parent_ids))
print(scores["eligible_queries"], scores["r1"])
```

## Render an image

Use a CUDA GPU with BF16 support. Install the PyTorch build appropriate for your hardware, then install the reference dependencies. Obtain access to SD3.5 Medium from its publisher before downloading its frozen components.

```bash
python -m pip install -r requirements.txt
hf download benchmarkanon/ViralCanvas --revision 09e32535068440a2ff5e61c512a67457f36771b4 --include 's2/*' 's3/*' 'example/*' --local-dir weights
hf download stabilityai/stable-diffusion-3.5-medium --revision b940f670f0eda2d07fbb75229e779da1ad11eb80 --include 'transformer/*' 'vae/*' 'scheduler/*' --local-dir sd35
python render.py --stage s2 --weights weights --sd35 sd35 --seed 101 --output example_s2.png
python render.py --stage s3 --weights weights --sd35 sd35 --seed 101 --output example_s3.png
```

Both commands render the same MS2 control at seed 101. The example includes cached conditioning tensors, so it skips the S1 download. Its benchmark sample ID and reference PNG digests are in `weights/example/sample.json`. The `--features` option accepts compatible, stage-specific visual conditioning tensors.

Generation uses 20 FlowMatchEulerDiscreteScheduler steps, empty text conditioning, CFG 1.0 and the learned style adapter. [Code provenance](code_provenance.json) records the source definitions and digests. Exact pixel agreement across hardware and library versions has not been independently tested.

## License

Original project code is released under the MIT license. The Model and Dataset cards identify upstream terms applicable to the weights and data. **Powered by Stability AI.** [Code license](LICENSE) · [SD3.5 Medium model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
