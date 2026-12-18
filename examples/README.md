# SmolLM2 on Apple Silicon

Run from the repository root with the Mac environment active. The two short passages
are synthetic. The second uses the same setting and vocabulary but is never sampled
by the optimizer. Its loss is a quick diagnostic, not a benchmark.

```bash
python mac.py --device mps --model HuggingFaceTB/SmolLM2-135M \
  --text examples/harbor.txt --eval-text examples/harbor_eval.txt \
  --length 64 --batch 1 --steps 30 --bits 0.8 --output outputs/harbor-replica \
  --prompt "The lighthouse on Gull Island has a" --tokens 16
```

For offline use, replace the model ID with the downloaded directory
`.cache/SmolLM2-135M`. The original run used Hugging Face revision
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, seed 42 and AdamW at 0.00004.
The 1,920 next-token training targets include repeated and overlapping windows.
The dense baseline runs on CPU. Both quantized evaluations run on MPS.

To generate with the original packed export after training:

```bash
python mac.py --load outputs/smol-harbor --prompt "The lighthouse on Gull Island has a" --tokens 16
```

## M1 Air run

| Evaluation stage | Mean next-token loss |
| --- | ---: |
| Dense | 3.0416 |
| LittleBit initialization | 17.6333 |
| After 30 updates | 8.8126 |

The trainer updated 78,503,520 parameters in 210 projections. Live MPS tensors
used 1,561 MiB at the end of training. This measurement excludes other system
memory and does not capture peak usage. The packed model reloaded on MPS but
repeated “to” for all 16 generated tokens. This run tests the training pipeline.
The output is unsuitable for normal text generation.

## LittleBit-2 distillation

This experiment uses Marmaduke Pickthall's 1930 English translation of the Qur’an,
[The Meaning of the Glorious Koran](https://quran-json.risanb.com/translations/en-pickthall/quran.json),
from [Quran JSON](https://quran-json.risanb.com/translations/index.json).
It trains a language model on an English translation. It does not teach hadith,
tafsir or jurisprudence. Generated text and verse numbers may be fabricated.
Use the source text for quotations.

```bash
mkdir -p .cache
curl -fLsS https://quran-json.risanb.com/translations/en-pickthall/quran.json -o .cache/pickthall.json
python examples/prepare_quran.py
python -u mac.py --model HuggingFaceTB/SmolLM2-135M --device mps \
  --distill --itq --itq-iterations 5 --text .cache/quran-train.txt \
  --eval-text .cache/quran-eval.txt --steps 500 --batch 1 --length 128 \
  --bits 0.8 --output outputs/quran-replica \
  --prompt "[1:1] In the name of Allah," --tokens 32
```

The script verifies the dataset checksum and verse numbering, prefixes each translation
with its reference, and reserves surahs 93–97 (51 verses) for evaluation.
The remaining 6,185 verses contain 239,925 tokens. The trainer samples 500 random
windows with replacement, totaling 64,000 next-token targets. This is a partial pass.
The original model may have encountered the evaluation text during pretraining.

The local run used the cached SmolLM2 revision above, seed 42 and AdamW at 0.00004.
LittleBit-2 uses five CPU ITQ iterations per projection. On MPS the student learns from
the frozen dense model and the observed tokens. The objective is the equally weighted
mean of next-token cross-entropy and teacher-to-student KL divergence per position,
plus mean cosine distance across hidden layers and positions. Cosine distance limits
the effect of unusually large activations. Evaluation reports only next-token
cross-entropy in nats on 869 targets. Lower is better. Results from the harbor
passage use different text and cannot be compared directly.

### Results on the 8 GB M1 Air

| Stage | Held-out loss |
| --- | ---: |
| Original dense teacher | 2.1139 |
| LittleBit-2 initialization | 21.7069 |
| 100 updates | 6.5383 |
| 200 updates | 5.7421 |
| 300 updates | 5.1198 |
| 400 updates | 4.7407 |
| 500 updates | 4.7014 |
| Packed model reloaded on CPU | 4.7014 |

The training loop took 997.8 seconds. MPS live tensors occupied 2,303 MiB at
the final evaluation, excluding other system allocations. The 119 MiB weights
reloaded on MPS. Greedy generation failed the opening verse completion test,
repeating the same word 32 times. This model cannot reliably quote the text.

```bash
python mac.py --load outputs/smol-quran-kd500 --prompt "[1:1] In the name of Allah," --tokens 32
```

## Mixed Islamic corpus at 1.5 bits

The local study run combines the Pickthall split above with two collections.

- [HadeethEnc](https://hadeethenc.com/en), English v1.25.0, supplied the hadith texts and grades. The filter accepts only explicit authentic grades paired with “Agreed upon” or attribution to both Bukhari and Muslim. The 859 reports retain their HadeethEnc IDs. These are source classifications, without independent chain analysis.
- [Quran.com](https://quran.com/1:1/tafsirs/en-tafisr-ibn-kathir) supplied the abridged English Ibn Kathir commentary, resource 169. The script checks the catalog, source ID, edition slug and sequence of verse keys for surahs 1, 31, 49, 55, 67 and 112–114. Grouped commentary appears once at its starting verse. These 47 passages include Arabic quotations. Source verification does not grade every narration embedded in the commentary.

The local manifest records source hashes, report IDs, starting verses and the final
corpus hash. Retain the original CSV with its version and publisher information.
Review the publishers' terms before redistributing content. The processed data are
kept under the ignored project cache.

After preparing the Pickthall split as described above, run the following commands.

```bash
curl -fsSL https://hadeethenc.com/en/browse/download/en/csv -o .cache/hadith.csv
curl -fsSL https://api.quran.com/api/v4/resources/tafsirs -o .cache/tafsirs.json
python examples/fetch_tafsir.py
python examples/prepare_islamic.py
python -u mac.py --model .cache/SmolLM2-135M --device mps --distill \
  --itq --itq-iterations 5 --text .cache/islamic-train.txt --eval-text .cache/quran-eval.txt \
  --steps 2000 --checkpoint-every 500 --batch 1 --length 128 --bits 1.5 \
  --output outputs/islamic-replica --prompt "[1:1] In the name of Allah," --tokens 32
```

This uses the original dense weights for both teacher and student initialization.
The 493,990-token corpus is sampled in random windows with replacement for 256,000
positions. The validation text is the same Pickthall sample as before. The script
checks for verbatim overlaps of six words or longer using complete held-out verses.
Short quotations, alternate translations and thematic overlap may remain.
The experiment changes both the training mix and step count as well as precision.

A rolling `.resume.pt` file stores full student latents, optimizer state and the CPU
random state used to sample windows. After an interruption, use the identical inputs
and output path with `--resume` before a packed export exists. Only load trusted
training states. Use `--load` with the packed directory for generation.
