# Rayform code map

Open [graph.html](graph.html) from a local checkout in a recent browser. On GitHub, use **Download raw file** and open the downloaded HTML. Search by symbol or path, select a neighbor to follow a connection, or switch to **List** for source locations. The map starts at [HybridWorldRenderer](../src/main/java/net/vulkanmod/vulkan/hybrid/HybridWorldRenderer.java#L73) and works offline.

This Graphify snapshot covers [`909d2f2`](https://github.com/melicta/Rayform/tree/909d2f209ce16da240ec9885b9476fc615465eae) on `hybrid-path-tracer`. Line numbers refer to that revision.

## Trace a rendering pass

| Question | Start here | Follow the connection to |
| --- | --- | --- |
| Where is direct lighting computed? | [DirectLightManager.java](../src/main/java/net/vulkanmod/vulkan/hybrid/DirectLightManager.java#L185) | [direct_lighting.comp](../src/main/resources/assets/vulkanmod/shaders/hybrid/direct_lighting.comp) |
| Which pass marches through the clouds? | [VolumetricManager.java](../src/main/java/net/vulkanmod/vulkan/hybrid/VolumetricManager.java#L374) | [cloud_raymarch.comp](../src/main/resources/assets/vulkanmod/shaders/hybrid/cloud_raymarch.comp) |
| Where is the reactive mask extracted? | [UpscalerManager.java](../src/main/java/net/vulkanmod/vulkan/hybrid/UpscalerManager.java#L142) | [extract_reactive.comp](../src/main/resources/assets/vulkanmod/shaders/hybrid/extract_reactive.comp) |
| How does dispatch cross the JNI boundary? | [NativeUpscaler.nDispatch](../src/main/java/net/vulkanmod/vulkan/hybrid/NativeUpscaler.java#L483) | [upscaler_jni.cpp](../native/upscaler/src/upscaler_jni.cpp#L525) |

For example, search for `direct_lighting.comp`, switch to **List**, then filter its neighbors by `DirectLightManager`. The arrow points from the referencing class to the shader. Clearing the filter also shows shared GLSL includes. For the ordering of passes, see [the frame orchestration code](../src/main/java/net/vulkanmod/vulkan/hybrid/HybridWorldRenderer.java#L890).

## Coverage and interpretation

The snapshot contains **8,110 nodes, 23,977 unique edges and 267 communities**. It covers 535 tracked files, including 393 Java files and 96 shader stages and headers. The external Vulkan-Headers submodule and the binary Gradle wrapper JAR are excluded.

- **18,131 extracted edges** represent explicit evidence such as declarations, imports and shader resource paths.
- **5,846 inferred edges** are leads to check against the source. A symbol match can select the wrong overload or receiver. Plans in design documents may describe future work.
- Each node pair has one displayed edge. The full export retains additional evidence in `observations` where available. The map describes static relationships. Runtime order and timing require separate measurements.

Graphify 0.9.8 provided structural extraction, clustering and graph export. Additional indexing covered the Java files under source directories named `build`, GLSL declarations and includes, Java shader references, Fabric metadata, mixins and JNI bindings. Documentation and image annotations were added separately. A default Graphify scan alone will produce a different graph.

## Query the full graph

From the repository root, use Python 3.9+ to check and unpack the [compressed node-link JSON](graph.json.gz). The browser view does not require Python or Graphify.

```sh
python graphify-out/snapshot.py check
python graphify-out/snapshot.py unpack
graphify query "HybridWorldRenderer" --budget 1200
```

The last command requires the Graphify CLI (`graphifyy==0.9.8`). The unpacker leaves an existing, different `graph.json` untouched. To package an updated Graphify export, review its source paths and labels, place it at `graphify-out/graph.json`, then run `python graphify-out/snapshot.py pack`. This updates the compressed export and the offline viewer's search index. Update the revision, counts and example links above when refreshing the snapshot.
