# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Dox45
- Branch of the public fork that holds the final code: work

## What changed and why

Halo's offline text bake tokenized one document per tokenizer call, so every document paid the fast tokenizer
wrapper's fixed cost, and every `datasets` map and filter pickled the map callable, with the roughly 10 MB tokenizer
it closes over, to hash a fingerprint that Halo's own deterministic cache file name already implies. The bake now
encodes 1,000 documents per call (`TEXT_TOKENIZE_BATCH_ROWS`, `build_text_map`, `need_attention_mask` in
`halo/data/pipeline/text_rows.py` and `halo/data/preprocessed/tokenization.py`), drops the attention mask when the
packer removes it anyway, and hands `new_fingerprint` the md5 of that cache name
(`halo/data/pipeline/coordinated_map.py`). Both costs sat on top of the encoder, so the tokens are unchanged.

## Result

The kit's `compare.py run` measured base `db5cca3f2` and head `caa6254a` interleaved in one job, three launches per
side, on 16 pinned CPUs:

```
point                          base rows/s         head rows/s  speedup  checks
whole sample                       3,501.2             4,268.4    1.219  inputs ok, batch_digests ok, cold_launches ok, whole_launch ok
gain (geometric mean over 1 of 1 points): 1.219 (+21.9%, 1 points outside noise)
```

Per launch on the base: 29.674 s / 28.343 s / 28.562 s; on the head:
23.374 s / 23.89 s / 23.428 s. Every launch here is the whole 100,000-row sample,
CPU only, 16 map workers, no GPU.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16 --root /tmp/ref-root
```

Needs 16 CPUS and no GPU, about two minutes a launch including the one-time fetch of the sample and the tokenizer.
`compare.py run qwen3-4b-data-processing-cpu16 --base db5cca3f2 --repeats 3` reruns both sides interleaved.

## What it builds on

Nothing. The batched encode and the fingerprint substitution are written against Halo's own code paths.

## Limits

Still tokenizer-bound: in one process the encoder is about 90 percent of what is left of the map, so this change
removes the wrapper and the fingerprint and cannot speed up the encoder. No GPU row is affected. Measured at 2 and
16 CPUs only, and the 2-CPU figures come from a 20,000-row slice. A tokenizer without a fast backend keeps the
one-row map and gets only the fingerprint saving.

## Acknowledgment

- Rules read and accepted by: @Dox45, 2026-12-07
