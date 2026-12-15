# ViralCanvas

**[ViralVis-Bench dataset and paired images](https://huggingface.co/datasets/benchmarkanon/ViralVis-Bench/tree/63860b7344109896c4b1d4ded51763a8ecc900d0) · [S1 encoder](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4/s1) · [All three checkpoints](https://huggingface.co/benchmarkanon/ViralCanvas/tree/09e32535068440a2ff5e61c512a67457f36771b4)**

ViralCanvas turns nucleotide inputs into RGB representations. Compare the S2 and S3 renderings of the same input in your browser or download them as image pairs. The image track covers 19,912 genome-context windows and 5,318 unique single-CDS inputs. A generated image is a model representation. Its visual structures should not be interpreted as observed viral morphology.

## Read a frozen image pair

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

`viralcanvas/metrics.py` contains the original scoring functions for classification, cross-parent family ranking, retrieval summaries and parent-group bootstrap intervals. For cross-parent retrieval, join the Panel B test rows to your image embeddings using the panel's `id` and the image's `sample_id`. Keep eligible rows in the same order as the embedding matrix, then encode the identifiers as integers:

```python
import numpy as np
from viralcanvas.metrics import family_rank, retrieval_summary

family_ids = np.unique(panel_rows["family"], return_inverse=True)[1]
parent_ids = np.unique(panel_rows["parent_group"], return_inverse=True)[1]
scores = retrieval_summary(family_rank(embeddings, family_ids, parent_ids))
print(scores["eligible_queries"], scores["r1"])
```

## S1 encoder weights

The frozen [S1 encoder weights](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s1/encoder.safetensors) and [configuration](https://huggingface.co/benchmarkanon/ViralCanvas/blob/09e32535068440a2ff5e61c512a67457f36771b4/s1/config.json) correspond to step 37,746. The file contains only the embedding and encoder layers. The masked prediction head, training state and training corpus are excluded. The model repository includes SHA-256 checksums for the release.

## Render an image

Use a CUDA GPU with BF16 support. Install the PyTorch build appropriate for your hardware, then install the reference dependencies. Obtain access to SD3.5 Medium from its publisher before downloading its frozen components.

```bash
python -m pip install -r requirements.txt
hf download benchmarkanon/ViralCanvas --revision 09e32535068440a2ff5e61c512a67457f36771b4 --local-dir weights
hf download stabilityai/stable-diffusion-3.5-medium --revision b940f670f0eda2d07fbb75229e779da1ad11eb80 --include 'transformer/*' 'vae/*' 'scheduler/*' --local-dir sd35
python render.py --stage s3 --weights weights --sd35 sd35 --seed 101 --output example.png
```

The example renders the frozen features of the MS2 bacteriophage control. Its benchmark sample ID and reference PNG digests are in `weights/example/sample.json`. Use `--stage s2` to render the same control with the earlier checkpoint. The `--features` option accepts compatible, stage-specific visual conditioning tensors. The CLI does not process raw sequences or take the S1 weight file as its feature input.

The benchmark used S1 step 37,746, S2 step 3,673 and S3 step 16,800. Generation uses 20 FlowMatchEulerDiscreteScheduler steps, empty text conditioning, CFG 1.0 and the learned style adapter. The source definitions in `viralcanvas/` are shared verbatim across the two historical generator implementations. Their names and digests are recorded in `code_provenance.json`. The frozen research run produced the benchmark PNGs. The CLI is a portable wrapper; comparisons across GPU and library versions have not been independently tested.

## Training data and scope

See [training sources and splits](TRAINING_DATA.md) and the [machine-readable source lock](training_sources.lock.json). The full training corpus stays with its original providers. The release includes weights for all three stages and rendering code for S2 and S3. The frozen benchmark can be read without the model or the training corpus.

## License

Original project code is released under the MIT license. The Model and Dataset cards identify upstream terms applicable to the weights and data. **Powered by Stability AI.** [Code license](LICENSE) · [SD3.5 Medium model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium)
