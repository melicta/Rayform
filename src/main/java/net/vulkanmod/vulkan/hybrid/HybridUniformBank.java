package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.client.TextureFilteringMethod;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.shader.Uniforms;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

/**
 * Centralized lifecycle-managed bank of all off-heap {@link MappedBuffer}s backing
 * hybrid path-tracer graphics uniforms (extracted from {@link HybridWorldRenderer},
 * {@link TranslucentPassManager}, and {@link ShadowMap}).
 *
 * <p>Eliminates leaked static off-heap allocations: buffers are allocated via
 * {@link #ensureAllocated()} (called by {@link #registerUniforms()} and
 * {@link HybridWorldRenderer#init()}) and cleanly released via {@link #free()} on
 * {@link HybridWorldRenderer#cleanUp()} / live hybrid toggle OFF.</p>
 */
public final class HybridUniformBank {

    private static final int MAX_MOVING_ENTITIES = MovingEntityTracker.MAX_TRACKED_ENTITIES;
    private static final Matrix4f IDENTITY_MAT4 = new Matrix4f();

    private static volatile boolean allocated = false;
    private static int cachedGradScaleBits = Float.floatToRawIntBits(1.0f);
    private static Integer cachedGradScaleBoxed = Integer.valueOf(cachedGradScaleBits);

    // World / camera / G-Buffer / entity uniforms (25 buffers)
    private static MappedBuffer currUnjitteredVP;
    private static MappedBuffer prevUnjitteredVP;
    private static MappedBuffer invCurrUnjitteredVP;
    private static MappedBuffer invCurrMVP;
    private static MappedBuffer cameraDelta;
    private static MappedBuffer renderSize;
    private static MappedBuffer voxelCamOffset;
    private static MappedBuffer voxelOriginMod;
    private static MappedBuffer lightGridCamOffset;
    private static MappedBuffer lightGridOriginInfo;
    private static MappedBuffer sunColorAndElev;
    private static MappedBuffer hybridCamDelta4;
    private static MappedBuffer hybridRenderSize4;
    private static MappedBuffer hybridMovingEntityMeta;
    private static MappedBuffer hybridMovingEntities;
    private static MappedBuffer hybridPartPrevMats;
    private static MappedBuffer hybridPartSelfLit;
    private static MappedBuffer hybridPartMetallic;
    private static MappedBuffer hybridForwardSunDir;
    private static MappedBuffer hybridForwardSunCol;
    private static MappedBuffer hybridForwardSkyAmb;
    private static MappedBuffer hybridForwardDynPos;
    private static MappedBuffer hybridForwardDynCol;
    private static MappedBuffer hybridForwardBlockCol;
    private static MappedBuffer hybridForwardBlockPos;

    // ShadowMap uniform (1 live buffer; dead sunDirectionBuffer removed)
    private static MappedBuffer shadowVP;

    // TranslucentPassManager uniforms (12 buffers)
    private static MappedBuffer translucentSunDir4;
    private static MappedBuffer translucentCamTime4;
    private static MappedBuffer translucentRenderSize4;
    private static MappedBuffer translucentEnvFog4;
    private static MappedBuffer translucentEnvMeta4;
    private static MappedBuffer translucentBlockFog4;
    private static MappedBuffer translucentTlasOffset4;
    private static MappedBuffer translucentRainRipple4;
    private static MappedBuffer cloudShadowVP;
    private static MappedBuffer cloudShadowBounds;
    private static MappedBuffer translucentCloudMeta4;
    private static MappedBuffer translucentTlasAnchor4;

    private HybridUniformBank() {
    }

    /** Allocates all 37 hybrid uniform buffers if not currently allocated. */
    public static synchronized void ensureAllocated() {
        if (allocated) {
            return;
        }
        currUnjitteredVP = allocMat4();
        prevUnjitteredVP = allocMat4();
        invCurrUnjitteredVP = allocMat4();
        invCurrMVP = allocMat4();
        cameraDelta = allocZeroed(3 * Float.BYTES);
        renderSize = allocZeroed(2 * Float.BYTES);
        voxelCamOffset = allocZeroed(4 * Float.BYTES);
        voxelOriginMod = allocZeroed(4 * Float.BYTES);
        lightGridCamOffset = allocZeroed(4 * Float.BYTES);
        lightGridOriginInfo = allocZeroed(4 * Float.BYTES);
        sunColorAndElev = allocZeroed(4 * Float.BYTES);
        hybridCamDelta4 = allocZeroed(4 * Float.BYTES);
        hybridRenderSize4 = allocZeroed(4 * Float.BYTES);
        hybridMovingEntityMeta = allocZeroed(4 * Float.BYTES);
        hybridMovingEntities = allocZeroed(MAX_MOVING_ENTITIES * 12 * Float.BYTES);
        hybridPartPrevMats = allocZeroed(ModelPartMotionTracker.PART_MATS_FLOAT_COUNT * Float.BYTES);
        hybridPartSelfLit = allocZeroed(ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4 * Float.BYTES);
        hybridPartMetallic = allocZeroed(ModelPartMotionTracker.PART_FLAGS_VEC4_COUNT * 4 * Float.BYTES);
        hybridForwardSunDir = allocZeroed(4 * Float.BYTES);
        hybridForwardSunCol = allocZeroed(4 * Float.BYTES);
        hybridForwardSkyAmb = allocZeroed(4 * Float.BYTES);
        hybridForwardDynPos = allocZeroed(4 * Float.BYTES);
        hybridForwardDynCol = allocZeroed(4 * Float.BYTES);
        hybridForwardBlockCol = allocZeroed(4 * Float.BYTES);
        hybridForwardBlockPos = allocZeroed(4 * Float.BYTES);

        shadowVP = allocMat4();

        translucentSunDir4 = allocZeroed(4 * Float.BYTES);
        translucentCamTime4 = allocZeroed(4 * Float.BYTES);
        translucentRenderSize4 = allocZeroed(4 * Float.BYTES);
        translucentEnvFog4 = allocZeroed(4 * Float.BYTES);
        translucentEnvMeta4 = allocZeroed(4 * Float.BYTES);
        translucentBlockFog4 = allocZeroed(4 * Float.BYTES);
        translucentTlasOffset4 = allocZeroed(4 * Float.BYTES);
        translucentRainRipple4 = allocZeroed(4 * Float.BYTES);
        cloudShadowVP = allocMat4();
        cloudShadowBounds = allocZeroed(4 * Float.BYTES);
        translucentCloudMeta4 = allocZeroed(4 * Float.BYTES);
        putVec4(translucentCloudMeta4, 0.0f, 64.0f, 0.0f, 0.0f);
        translucentTlasAnchor4 = allocZeroed(4 * Float.BYTES);

        allocated = true;
    }

    /** Registers all hybrid uniform suppliers with {@link Uniforms}. */
    public static void registerUniforms() {
        ensureAllocated();
        Uniforms.mat4f_uniformMap.put("CurrUnjitteredVP", HybridUniformBank::getCurrUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("PrevUnjitteredVP", HybridUniformBank::getPrevUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("InvCurrUnjitteredVP", HybridUniformBank::getInvCurrUnjitteredVP);
        Uniforms.mat4f_uniformMap.put("InvCurrMVP", HybridUniformBank::getInvCurrMVP);
        Uniforms.mat4f_uniformMap.put("ShadowVP", HybridUniformBank::getShadowVP);
        Uniforms.vec3f_uniformMap.put("CameraDelta", HybridUniformBank::getCameraDelta);
        Uniforms.vec2f_uniformMap.put("RenderSize", HybridUniformBank::getRenderSize);
        Uniforms.vec4f_uniformMap.put("VoxelCamOffset", HybridUniformBank::getVoxelCamOffset);
        Uniforms.vec4f_uniformMap.put("VoxelOriginMod", HybridUniformBank::getVoxelOriginMod);
        Uniforms.vec4f_uniformMap.put("LightGridCamOffset", HybridUniformBank::getLightGridCamOffset);
        Uniforms.vec4f_uniformMap.put("LightGridOriginInfo", HybridUniformBank::getLightGridOriginInfo);
        Uniforms.vec4f_uniformMap.put("SunColorAndElev", HybridUniformBank::getSunColorAndElev);
        Uniforms.vec4f_uniformMap.put("HybridCamDelta4", HybridUniformBank::getHybridCamDelta4);
        Uniforms.vec4f_uniformMap.put("HybridRenderSize4", HybridUniformBank::getHybridRenderSize4);
        Uniforms.vec4f_uniformMap.put("HybridMovingEntityMeta", HybridUniformBank::getHybridMovingEntityMeta);
        Uniforms.vec4f_uniformMap.put("HybridMovingEntities", HybridUniformBank::getHybridMovingEntities);
        Uniforms.vec4f_uniformMap.put("HybridPartPrevMats", HybridUniformBank::getHybridPartPrevMats);
        Uniforms.vec4f_uniformMap.put("HybridPartSelfLit", HybridUniformBank::getHybridPartSelfLit);
        Uniforms.vec4f_uniformMap.put("HybridPartMetallic", HybridUniformBank::getHybridPartMetallic);
        Uniforms.vec4f_uniformMap.put("HybridForwardSunDir", HybridUniformBank::getHybridForwardSunDir);
        Uniforms.vec4f_uniformMap.put("HybridForwardSunCol", HybridUniformBank::getHybridForwardSunCol);
        Uniforms.vec4f_uniformMap.put("HybridForwardSkyAmb", HybridUniformBank::getHybridForwardSkyAmb);
        Uniforms.vec4f_uniformMap.put("HybridForwardDynPos", HybridUniformBank::getHybridForwardDynPos);
        Uniforms.vec4f_uniformMap.put("HybridForwardDynCol", HybridUniformBank::getHybridForwardDynCol);
        Uniforms.vec4f_uniformMap.put("HybridForwardBlockCol", HybridUniformBank::getHybridForwardBlockCol);
        Uniforms.vec4f_uniformMap.put("HybridForwardBlockPos", HybridUniformBank::getHybridForwardBlockPos);
        Uniforms.vec1i_uniformMap.put("HybridDebugView", () -> HybridConfig.DEBUG_VIEW.ordinal());
        // Reuse TERRAIN_UB1.UseRgss (unused in hybrid terrain_gbuffer*.fsh) to carry floatBitsToInt(upscaleGradScale)
        // when MRT is bound, while preserving exact vanilla RGSS flag (0/1) whenever hybrid or MRT is inactive.
        Uniforms.vec1i_uniformMap.put("UseRgss", HybridUniformBank::getUseRgssOrHybridGradScaleBits);
        registerTranslucentUniforms();
    }

    /** Registers translucent pass uniform suppliers with {@link Uniforms}. */
    public static void registerTranslucentUniforms() {
        ensureAllocated();
        Uniforms.vec4f_uniformMap.put("TranslucentSunDir4", HybridUniformBank::getTranslucentSunDir4);
        Uniforms.vec4f_uniformMap.put("TranslucentCamTime4", HybridUniformBank::getTranslucentCamTime4);
        Uniforms.vec4f_uniformMap.put("TranslucentRenderSize4", HybridUniformBank::getTranslucentRenderSize4);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvFog4", HybridUniformBank::getTranslucentEnvFog4);
        Uniforms.vec4f_uniformMap.put("TranslucentEnvMeta4", HybridUniformBank::getTranslucentEnvMeta4);
        Uniforms.vec4f_uniformMap.put("TranslucentBlockFog4", HybridUniformBank::getTranslucentBlockFog4);
        Uniforms.vec4f_uniformMap.put("TranslucentTlasOffset4", HybridUniformBank::getTranslucentTlasOffset4);
        Uniforms.vec4f_uniformMap.put("TranslucentRainRipple4", HybridUniformBank::getTranslucentRainRipple4);
        Uniforms.mat4f_uniformMap.put("CloudShadowVP", HybridUniformBank::getCloudShadowVP);
        Uniforms.vec4f_uniformMap.put("CloudShadowBounds", HybridUniformBank::getCloudShadowBounds);
        Uniforms.vec4f_uniformMap.put("TranslucentCloudMeta4", HybridUniformBank::getTranslucentCloudMeta4);
        Uniforms.vec4f_uniformMap.put("TranslucentTlasAnchor4", HybridUniformBank::getTranslucentTlasAnchor4);
    }

    /** Frees all 37 off-heap uniform buffers. Subsequent accesses lazily re-allocate if needed. */
    public static synchronized void free() {
        if (!allocated) {
            return;
        }
        allocated = false;
        currUnjitteredVP = freeBuffer(currUnjitteredVP);
        prevUnjitteredVP = freeBuffer(prevUnjitteredVP);
        invCurrUnjitteredVP = freeBuffer(invCurrUnjitteredVP);
        invCurrMVP = freeBuffer(invCurrMVP);
        cameraDelta = freeBuffer(cameraDelta);
        renderSize = freeBuffer(renderSize);
        voxelCamOffset = freeBuffer(voxelCamOffset);
        voxelOriginMod = freeBuffer(voxelOriginMod);
        lightGridCamOffset = freeBuffer(lightGridCamOffset);
        lightGridOriginInfo = freeBuffer(lightGridOriginInfo);
        sunColorAndElev = freeBuffer(sunColorAndElev);
        hybridCamDelta4 = freeBuffer(hybridCamDelta4);
        hybridRenderSize4 = freeBuffer(hybridRenderSize4);
        hybridMovingEntityMeta = freeBuffer(hybridMovingEntityMeta);
        hybridMovingEntities = freeBuffer(hybridMovingEntities);
        hybridPartPrevMats = freeBuffer(hybridPartPrevMats);
        hybridPartSelfLit = freeBuffer(hybridPartSelfLit);
        hybridPartMetallic = freeBuffer(hybridPartMetallic);
        hybridForwardSunDir = freeBuffer(hybridForwardSunDir);
        hybridForwardSunCol = freeBuffer(hybridForwardSunCol);
        hybridForwardSkyAmb = freeBuffer(hybridForwardSkyAmb);
        hybridForwardDynPos = freeBuffer(hybridForwardDynPos);
        hybridForwardDynCol = freeBuffer(hybridForwardDynCol);
        hybridForwardBlockCol = freeBuffer(hybridForwardBlockCol);
        hybridForwardBlockPos = freeBuffer(hybridForwardBlockPos);

        shadowVP = freeBuffer(shadowVP);

        translucentSunDir4 = freeBuffer(translucentSunDir4);
        translucentCamTime4 = freeBuffer(translucentCamTime4);
        translucentRenderSize4 = freeBuffer(translucentRenderSize4);
        translucentEnvFog4 = freeBuffer(translucentEnvFog4);
        translucentEnvMeta4 = freeBuffer(translucentEnvMeta4);
        translucentBlockFog4 = freeBuffer(translucentBlockFog4);
        translucentTlasOffset4 = freeBuffer(translucentTlasOffset4);
        translucentRainRipple4 = freeBuffer(translucentRainRipple4);
        cloudShadowVP = freeBuffer(cloudShadowVP);
        cloudShadowBounds = freeBuffer(cloudShadowBounds);
        translucentCloudMeta4 = freeBuffer(translucentCloudMeta4);
        translucentTlasAnchor4 = freeBuffer(translucentTlasAnchor4);
    }

    public static boolean isAllocated() {
        return allocated;
    }

    private static Integer getUseRgssOrHybridGradScaleBits() {
        Renderer renderer = Renderer.getInstance();
        if (HybridConfig.ENABLED && renderer != null && renderer.isMrtBound()) {
            int bits = Float.floatToRawIntBits(SamplerManager.getHybridUpscaleGradScale());
            if (bits != cachedGradScaleBits) {
                cachedGradScaleBits = bits;
                cachedGradScaleBoxed = Integer.valueOf(bits);
            }
            return cachedGradScaleBoxed;
        }
        Minecraft mc = Minecraft.getInstance();
        return (mc != null && mc.options != null
                && mc.options.textureFiltering().get() == TextureFilteringMethod.RGSS) ? 1 : 0;
    }

    public static void putVec4(MappedBuffer buf, float x, float y, float z, float w) {
        long p = buf.ptr;
        MemoryUtil.memPutFloat(p, x);
        MemoryUtil.memPutFloat(p + 4L, y);
        MemoryUtil.memPutFloat(p + 8L, z);
        MemoryUtil.memPutFloat(p + 12L, w);
    }

    private static MappedBuffer allocZeroed(int bytes) {
        MappedBuffer buf = new MappedBuffer(bytes);
        MemoryUtil.memSet(buf.ptr, 0, bytes);
        return buf;
    }

    private static MappedBuffer allocMat4() {
        MappedBuffer buf = new MappedBuffer(16 * Float.BYTES);
        IDENTITY_MAT4.getToAddress(buf.ptr);
        return buf;
    }

    private static MappedBuffer freeBuffer(MappedBuffer buf) {
        if (buf != null && buf.buffer != null) {
            MemoryUtil.memFree(buf.buffer);
        }
        return null;
    }

    // --- Accessors (zero-allocation steady state; lazy re-allocation guard after free()) ---

    public static MappedBuffer getCurrUnjitteredVP() {
        if (!allocated) ensureAllocated();
        return currUnjitteredVP;
    }

    public static MappedBuffer getPrevUnjitteredVP() {
        if (!allocated) ensureAllocated();
        return prevUnjitteredVP;
    }

    public static MappedBuffer getInvCurrUnjitteredVP() {
        if (!allocated) ensureAllocated();
        return invCurrUnjitteredVP;
    }

    public static MappedBuffer getInvCurrMVP() {
        if (!allocated) ensureAllocated();
        return invCurrMVP;
    }

    public static MappedBuffer getCameraDelta() {
        if (!allocated) ensureAllocated();
        return cameraDelta;
    }

    public static MappedBuffer getRenderSize() {
        if (!allocated) ensureAllocated();
        return renderSize;
    }

    public static MappedBuffer getVoxelCamOffset() {
        if (!allocated) ensureAllocated();
        return voxelCamOffset;
    }

    public static MappedBuffer getVoxelOriginMod() {
        if (!allocated) ensureAllocated();
        return voxelOriginMod;
    }

    public static MappedBuffer getLightGridCamOffset() {
        if (!allocated) ensureAllocated();
        return lightGridCamOffset;
    }

    public static MappedBuffer getLightGridOriginInfo() {
        if (!allocated) ensureAllocated();
        return lightGridOriginInfo;
    }

    public static MappedBuffer getSunColorAndElev() {
        if (!allocated) ensureAllocated();
        return sunColorAndElev;
    }

    public static MappedBuffer getHybridCamDelta4() {
        if (!allocated) ensureAllocated();
        return hybridCamDelta4;
    }

    public static MappedBuffer getHybridRenderSize4() {
        if (!allocated) ensureAllocated();
        return hybridRenderSize4;
    }

    public static MappedBuffer getHybridMovingEntityMeta() {
        if (!allocated) ensureAllocated();
        return hybridMovingEntityMeta;
    }

    public static MappedBuffer getHybridMovingEntities() {
        if (!allocated) ensureAllocated();
        return hybridMovingEntities;
    }

    public static MappedBuffer getHybridPartPrevMats() {
        if (!allocated) ensureAllocated();
        return hybridPartPrevMats;
    }

    public static MappedBuffer getHybridPartSelfLit() {
        if (!allocated) ensureAllocated();
        return hybridPartSelfLit;
    }

    public static MappedBuffer getHybridPartMetallic() {
        if (!allocated) ensureAllocated();
        return hybridPartMetallic;
    }

    public static MappedBuffer getHybridForwardSunDir() {
        if (!allocated) ensureAllocated();
        return hybridForwardSunDir;
    }

    public static MappedBuffer getHybridForwardSunCol() {
        if (!allocated) ensureAllocated();
        return hybridForwardSunCol;
    }

    public static MappedBuffer getHybridForwardSkyAmb() {
        if (!allocated) ensureAllocated();
        return hybridForwardSkyAmb;
    }

    public static MappedBuffer getHybridForwardDynPos() {
        if (!allocated) ensureAllocated();
        return hybridForwardDynPos;
    }

    public static MappedBuffer getHybridForwardDynCol() {
        if (!allocated) ensureAllocated();
        return hybridForwardDynCol;
    }

    public static MappedBuffer getHybridForwardBlockCol() {
        if (!allocated) ensureAllocated();
        return hybridForwardBlockCol;
    }

    public static MappedBuffer getHybridForwardBlockPos() {
        if (!allocated) ensureAllocated();
        return hybridForwardBlockPos;
    }

    public static MappedBuffer getShadowVP() {
        if (!allocated) ensureAllocated();
        return shadowVP;
    }

    public static MappedBuffer getTranslucentSunDir4() {
        if (!allocated) ensureAllocated();
        return translucentSunDir4;
    }

    public static MappedBuffer getTranslucentCamTime4() {
        if (!allocated) ensureAllocated();
        return translucentCamTime4;
    }

    public static MappedBuffer getTranslucentRenderSize4() {
        if (!allocated) ensureAllocated();
        return translucentRenderSize4;
    }

    public static MappedBuffer getTranslucentEnvFog4() {
        if (!allocated) ensureAllocated();
        return translucentEnvFog4;
    }

    public static MappedBuffer getTranslucentEnvMeta4() {
        if (!allocated) ensureAllocated();
        return translucentEnvMeta4;
    }

    public static MappedBuffer getTranslucentBlockFog4() {
        if (!allocated) ensureAllocated();
        return translucentBlockFog4;
    }

    public static MappedBuffer getTranslucentTlasOffset4() {
        if (!allocated) ensureAllocated();
        return translucentTlasOffset4;
    }

    public static MappedBuffer getTranslucentRainRipple4() {
        if (!allocated) ensureAllocated();
        return translucentRainRipple4;
    }

    public static MappedBuffer getCloudShadowVP() {
        if (!allocated) ensureAllocated();
        return cloudShadowVP;
    }

    public static MappedBuffer getCloudShadowBounds() {
        if (!allocated) ensureAllocated();
        return cloudShadowBounds;
    }

    public static MappedBuffer getTranslucentCloudMeta4() {
        if (!allocated) ensureAllocated();
        return translucentCloudMeta4;
    }

    public static MappedBuffer getTranslucentTlasAnchor4() {
        if (!allocated) ensureAllocated();
        return translucentTlasAnchor4;
    }
}
