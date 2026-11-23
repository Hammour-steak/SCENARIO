# Training data

SCENARIO trains on the one-, two- and three-object releases of the
[SCENARIO-Data pipeline](https://github.com/Hammour-steak/SCENARIO-Data). Run
its generation command in a SCENARIO-Data checkout with `--output outputs`, so
that the releases are written to `outputs/one_object`, `outputs/two_object` and
`outputs/three_object`, and point `$SCENARIO_DATASET_ROOT` at that checkout.

```sh
export SCENARIO_DATASET_ROOT=/path/to/SCENARIO-Data
```

Run the steps below from the root of this repository. Each step that takes
`$objects` runs once for `one_object`, `two_object` and `three_object`.

## 1. Adapt the releases

```sh
python tools/scenario/adapt_dataset_parallel.py \
  --dataset-root "$SCENARIO_DATASET_ROOT" \
  --release-root outputs/$objects \
  --output-root datasets/$objects \
  --workers 16
```

The adapter writes `datasets/$objects/manifest.jsonl` with one record per video,
the first frame of every base scene and the surface-point trajectories of every
video. `tools/scenario/adapt_dataset_release.py` takes the same arguments and
runs in one process.

## 2. Render the first-frame depth

```sh
python tools/scenario/prepare_visual_background.py \
  --dataset-root "$SCENARIO_DATASET_ROOT" \
  --manifest datasets/$objects/manifest.jsonl \
  --point-trajectory-manifest datasets/$objects/point_trajectories/manifest.json \
  --source-roots datasets \
  --external-dataset-roots assets/source_pool/generation \
  --blender "$SCENARIO_DATASET_ROOT/runtime/blender-3.4.0-linux-x64/blender" \
  --output-root cache/visual_background/$objects \
  --workers 16
```

The script finds the generation metadata of every base video in the given
directories of the SCENARIO-Data checkout, rebuilds its render scene in Blender
and stores the depth and object mask of the first frame. The track maps use
this depth to decide which points and background pixels are visible.

## 3. Encode the inputs for Wan

```sh
python tools/scenario/cache_wan_inputs.py \
  --dataset-root "$SCENARIO_DATASET_ROOT" \
  --manifest datasets/$objects/manifest.jsonl \
  --visual-background-manifest cache/visual_background/$objects/manifest.json \
  --cache-root cache/wan_inputs/$objects
```

This step encodes the videos with the Wan VAE and the prompts with T5 and
rasterizes the track maps. To use several GPUs, run shards with `--shard-count`
and `--shard-index` and merge their manifests:

```sh
python tools/scenario/merge_wan_cache_manifests.py \
  --shard cache/wan_inputs/$objects/manifest.shard-00000-of-00004.json \
  --shard cache/wan_inputs/$objects/manifest.shard-00001-of-00004.json \
  --shard cache/wan_inputs/$objects/manifest.shard-00002-of-00004.json \
  --shard cache/wan_inputs/$objects/manifest.shard-00003-of-00004.json \
  --output cache/wan_inputs/$objects/manifest.json
```

## 4. Build the training collection

```sh
python tools/scenario/prepare_training_collection.py \
  --cache cache/wan_inputs/one_object/manifest.json \
  --cache cache/wan_inputs/two_object/manifest.json \
  --cache cache/wan_inputs/three_object/manifest.json \
  --output cache/training_collection.json
```

The collection joins the three caches and leaves out every base scene whose
first frame also occurs in another split.

## 5. Sample the environment points

```sh
python tools/scenario/environment_cache.py \
  --cache-manifest cache/training_collection.json \
  --output cache/environment
```

The environment points of every base scene sample the static surfaces visible in
the first frame. Training continues as shown in the [README](../README.md#training).
