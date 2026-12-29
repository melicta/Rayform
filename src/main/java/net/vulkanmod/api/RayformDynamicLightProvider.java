package net.vulkanmod.api;

import net.minecraft.client.multiplayer.ClientLevel;

/**
 * Optional Fabric entrypoint ({@code "rayform"} in {@code fabric.mod.json}) allowing mods to
 * register dynamic point or oriented area light emitters without any hard compile-time dependency
 * on VulkanMod internals.
 *
 * <p>Example {@code fabric.mod.json} registration:</p>
 * <pre>{@code
 * "entrypoints": {
 *   "rayform": [
 *     "com.example.mymod.MyDynamicLights"
 *   ]
 * }
 * }</pre>
 */
@FunctionalInterface
public interface RayformDynamicLightProvider {

    /** Fabric Loader entrypoint key checked once on client startup. */
    String ENTRYPOINT_KEY = "rayform";

    /**
     * Called once per frame on the client render thread when hybrid path tracing is active.
     * Implementations should avoid per-frame heap allocations.
     *
     * @param level current client level
     * @param sink  reusable zero-allocation light sink
     */
    void collectDynamicLights(ClientLevel level, DynamicLightSink sink);

    /**
     * Zero-allocation sink accepting world-space dynamic point or oriented area emitters.
     */
    @FunctionalInterface
    interface DynamicLightSink {
        int FLAG_NONE = 0;
        int FLAG_PLAYER_HELD = 1;
        int FLAG_ENTITY_EMITTER = 2;
        int FLAG_PLANAR_ONE_SIDED = 4;
        int FLAG_DOUBLE_SIDED = 8;

        /**
         * Submits a world-space dynamic point or oriented rectangular area emitter.
         *
         * @param x      world-space emitter center X
         * @param y      world-space emitter center Y
         * @param z      world-space emitter center Z
         * @param nx     unit outward normal X ({@code 0} when omnidirectional point emitter)
         * @param ny     unit outward normal Y ({@code 0} when omnidirectional point emitter)
         * @param nz     unit outward normal Z ({@code 0} when omnidirectional point emitter)
         * @param hx     oriented half-extent along local tangent in meters ({@code 0} for point emitter)
         * @param hy     oriented half-extent along local bitangent in meters ({@code 0} for point emitter)
         * @param r      linear RGB red chromaticity / exitance scale ({@code >= 0})
         * @param g      linear RGB green chromaticity / exitance scale ({@code >= 0})
         * @param b      linear RGB blue chromaticity / exitance scale ({@code >= 0})
         * @param flux   radiant power / flux scale (vanilla torch {@code emission=14} corresponds to {@code ~3.5})
         * @param radius maximum attenuation radius in blocks ({@code > 0})
         * @param flags  bitmask of {@code FLAG_*}
         */
        void accept(
                double x, double y, double z,
                float nx, float ny, float nz,
                float hx, float hy,
                float r, float g, float b,
                float flux, float radius,
                int flags
        );

        /**
         * Convenience overload for omnidirectional point emitters.
         */
        default void acceptPoint(
                double x, double y, double z,
                float r, float g, float b,
                float flux, float radius,
                int flags
        ) {
            accept(x, y, z, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, r, g, b, flux, radius, flags);
        }
    }
}
