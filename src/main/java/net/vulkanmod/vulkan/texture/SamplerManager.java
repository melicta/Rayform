package net.vulkanmod.vulkan.texture;

import it.unimi.dsi.fastutil.longs.Long2LongMap;
import it.unimi.dsi.fastutil.longs.Long2LongOpenHashMap;
import it.unimi.dsi.fastutil.objects.Object2LongMap;
import it.unimi.dsi.fastutil.objects.Object2LongOpenHashMap;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkSamplerCreateInfo;
import org.lwjgl.vulkan.VkSamplerReductionModeCreateInfo;

import java.nio.LongBuffer;

import static net.vulkanmod.vulkan.Vulkan.getVkDevice;
import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;

public abstract class SamplerManager {
    public static final int ADDRESS_MODE_BITS = 2;
    public static final int REDUCTION_MODE_BITS = 2;
    public static final int COMPARE_OP_BITS = 3;

    public static final int ADDRESS_MODE_MASK = 3;
    public static final int REDUCTION_MODE_MASK = 3;
    public static final int COMPARE_OP_MASK = 7;

    public static final int ADDRESS_MODE_U_OFFSET = 0;
    public static final int ADDRESS_MODE_V_OFFSET = 2;
    public static final int MIN_FILTER_OFFSET = 4;
    public static final int MAG_FILTER_OFFSET = 5;
    public static final int MIPMAP_MODE_OFFSET = 6;
    public static final int ANISOTROPY_OFFSET = 7;
    public static final int COMPARE_ENABLED_OFFSET = 8;
    public static final int COMPARE_OP_OFFSET = 9;
    public static final int REDUCTION_MODE_ENABLE_OFFSET = 12;
    public static final int REDUCTION_MODE_OFFSET = 13;
    public static final int ADDRESS_MODE_W_OFFSET = 15;

    static final float MIP_BIAS = -0.5f;

    static final Object2LongMap<SamplerInfo> SAMPLERS = new Object2LongOpenHashMap<>();
    static final Long2LongMap BIASED_SAMPLERS = new Long2LongOpenHashMap();

    /**
     * Returns the negative mip LOD bias required to maintain display-resolution texel density
     * under temporal upscaling (NVIDIA DLSS §3.5 / FSR formula): {@code max(-1.5, log2(renderScale))}.
     * At {@code 0.65x} this returns {@code -0.62f} ({@code gradScale = 0.65}); at {@code 0.50x},
     * {@code -1.00f}; at native {@code 1.0x} or when hybrid is inactive, {@code 0.0f}.
     */
    public static float getHybridUpscaleMipBias() {
        if (HybridConfig.ENABLED && HybridConfig.RENDER_SCALE < 0.99f) {
            return Math.max(-1.5f, (float) (Math.log(HybridConfig.RENDER_SCALE) / Math.log(2.0)));
        }
        return 0.0f;
    }

    /**
     * Returns the equivalent derivative gradient scale {@code exp2(getHybridUpscaleMipBias())}
     * for shaders using {@code textureGrad(...)} (which bypasses {@code VkSamplerCreateInfo.mipLodBias}
     * in Vulkan/GLSL). Returns {@code 1.0f} when no upscale mip bias is active.
     */
    public static float getHybridUpscaleGradScale() {
        float bias = getHybridUpscaleMipBias();
        return (bias == 0.0f) ? 1.0f : (float) Math.pow(2.0, bias);
    }

    /** Quantizes {@code mipLodBias} clamped to {@code [-4.0, 4.0]} into {@code 0.05f} steps for sampler cache keys. */
    public static int quantizeMipBiasBucket(float mipLodBias) {
        float clamped = Math.clamp(mipLodBias, -4.0f, 4.0f);
        return Math.round(clamped * 20.0f);
    }

    public static long getSampler(boolean clamp, boolean linearFiltering, int maxLod) {
        return getSampler(clamp, linearFiltering, maxLod, false, 0);
    }

    public static long getSampler(boolean clamp, boolean linearFiltering, int maxLod, boolean anisotropy, int maxAnisotropy) {
        return getSampler(clamp, linearFiltering, maxLod, anisotropy, maxAnisotropy, 0.0f);
    }

    public static long getSampler(boolean clamp, boolean linearFiltering, int maxLod, boolean anisotropy, int maxAnisotropy, float mipLodBias) {
        int addressMode = clamp ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        int filter = linearFiltering ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        int mipmapMode = linearFiltering ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;

        return getSampler(addressMode, addressMode, addressMode, filter, filter, mipmapMode, maxLod, anisotropy, maxAnisotropy, -1, mipLodBias);
    }

    public static long getSampler(int addressModeU, int addressModeV,
                                  int minFilter, int magFilter, int mipmapMode, float maxLod,
                                  boolean anisotropy, float maxAnisotropy, int reductionMode)
    {
        return getSampler(addressModeU, addressModeV, addressModeV,
                          minFilter, magFilter, mipmapMode, maxLod,
                          anisotropy, maxAnisotropy, reductionMode);
    }

    public static long getSampler(int addressModeU, int addressModeV,
                                  int minFilter, int magFilter, int mipmapMode, float maxLod,
                                  boolean anisotropy, float maxAnisotropy, int reductionMode,
                                  float mipLodBias)
    {
        return getSampler(addressModeU, addressModeV, addressModeV,
                          minFilter, magFilter, mipmapMode, maxLod,
                          anisotropy, maxAnisotropy, reductionMode, mipLodBias);
    }

    public static long getSampler(int addressModeU, int addressModeV, int addressModeW,
                                  int minFilter, int magFilter, int mipmapMode, float maxLod,
                                  boolean anisotropy, float maxAnisotropy, int reductionMode)
    {
        SamplerInfo samplerInfo = new SamplerInfo(addressModeU, addressModeV, addressModeW,
                                                  minFilter, magFilter, mipmapMode, maxLod,
                                                  anisotropy, maxAnisotropy, reductionMode);

        return getSampler(samplerInfo);
    }

    public static long getSampler(int addressModeU, int addressModeV, int addressModeW,
                                  int minFilter, int magFilter, int mipmapMode, float maxLod,
                                  boolean anisotropy, float maxAnisotropy, int reductionMode,
                                  float mipLodBias)
    {
        int biasBucket = quantizeMipBiasBucket(mipLodBias);
        if (biasBucket == 0) {
            return getSampler(addressModeU, addressModeV, addressModeW,
                              minFilter, magFilter, mipmapMode, maxLod,
                              anisotropy, maxAnisotropy, reductionMode);
        }

        int encodedState = getEncodedState(addressModeU, addressModeV, addressModeW,
                                           minFilter, magFilter, mipmapMode,
                                           anisotropy, false, 0, reductionMode);
        int maxLodInt = Math.clamp((int) maxLod, 0, 65535);
        int maxAnisoInt = Math.clamp((int) maxAnisotropy, 0, 255);
        long key = ((long) (encodedState & 0x1FFFF))
                | (((long) maxLodInt) << 17)
                | (((long) maxAnisoInt) << 33)
                | (((long) ((biasBucket + 128) & 0xFF)) << 41);

        long sampler = BIASED_SAMPLERS.getOrDefault(key, 0L);
        if (sampler == 0L) {
            SamplerInfo samplerInfo = new SamplerInfo(addressModeU, addressModeV, addressModeW,
                                                      minFilter, magFilter, mipmapMode, maxLod,
                                                      anisotropy, maxAnisotropy, reductionMode);
            sampler = createTextureSampler(samplerInfo, biasBucket * 0.05f);
            BIASED_SAMPLERS.put(key, sampler);
        }
        return sampler;
    }

    public static long getSampler(SamplerInfo samplerInfo) {
        long sampler = SAMPLERS.getOrDefault(samplerInfo, 0L);

        if (sampler == 0L) {
            sampler = createTextureSampler(samplerInfo);
            SAMPLERS.put(samplerInfo, sampler);
        }

        return sampler;
    }

    public static long getDefaultSampler() {
        return getSampler(false, false, 0);
    }

    public static long createTextureSampler(SamplerInfo sampler) {
        return createTextureSampler(sampler, 0.0f);
    }

    public static long createTextureSampler(SamplerInfo sampler, float mipLodBias) {
        int state = sampler.encodedState;

        try (MemoryStack stack = stackPush()) {
            VkSamplerCreateInfo samplerInfo = VkSamplerCreateInfo.calloc(stack);
            samplerInfo.sType(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);

            samplerInfo.magFilter(sampler.getMagFilter());
            samplerInfo.minFilter(sampler.getMinFilter());

            samplerInfo.addressModeU(sampler.getAddressModeU());
            samplerInfo.addressModeV(sampler.getAddressModeV());
            samplerInfo.addressModeW(sampler.getAddressModeW());

            samplerInfo.anisotropyEnable(sampler.getAnisotropy());
            samplerInfo.maxAnisotropy(sampler.getMaxAnisotropy());
            samplerInfo.borderColor(VK_BORDER_COLOR_INT_OPAQUE_WHITE);
            samplerInfo.unnormalizedCoordinates(false);
            samplerInfo.compareEnable(sampler.compareEnabled());
            samplerInfo.compareOp(sampler.getCompareOp());

            samplerInfo.mipmapMode(sampler.getMipmapMode());
            samplerInfo.maxLod(sampler.getMaxLod());
            samplerInfo.minLod(0.0F);
            float clampedBias = mipLodBias;
            if (clampedBias != 0.0f && DeviceManager.deviceProperties() != null) {
                float maxLodBias = DeviceManager.deviceProperties().limits().maxSamplerLodBias();
                clampedBias = Math.clamp(clampedBias, -maxLodBias, maxLodBias);
            }
            samplerInfo.mipLodBias(clampedBias);

            // Reduction Mode
            if (sampler.hasReductionMode()) {
                VkSamplerReductionModeCreateInfo reductionModeInfo = VkSamplerReductionModeCreateInfo.calloc(stack);
                reductionModeInfo.sType$Default();
                reductionModeInfo.reductionMode(sampler.getReductionMode());
                samplerInfo.pNext(reductionModeInfo.address());
            }

            LongBuffer pTextureSampler = stack.mallocLong(1);

            if (vkCreateSampler(getVkDevice(), samplerInfo, null, pTextureSampler) != VK_SUCCESS) {
                throw new RuntimeException("Failed to create texture sampler");
            }

            return pTextureSampler.get(0);
        }
    }

    public static void cleanUp() {
        for (long id : SAMPLERS.values()) {
            vkDestroySampler(DeviceManager.vkDevice, id, null);
        }
        SAMPLERS.clear();
        for (long id : BIASED_SAMPLERS.values()) {
            vkDestroySampler(DeviceManager.vkDevice, id, null);
        }
        BIASED_SAMPLERS.clear();
    }

    static int getEncodedState(int addressModeU, int addressModeV,
                               int minFilter, int magFilter, int mipmapMode,
                               boolean anisotropy,
                               boolean compare, int compareOp,
                               int reductionMode)
    {
        return getEncodedState(addressModeU, addressModeV, addressModeV,
                               minFilter, magFilter, mipmapMode,
                               anisotropy, compare, compareOp, reductionMode);
    }

    static int getEncodedState(int addressModeU, int addressModeV, int addressModeW,
                               int minFilter, int magFilter, int mipmapMode,
                               boolean anisotropy,
                               boolean compare, int compareOp,
                               int reductionMode)
    {
        int encodedState = (addressModeU & ADDRESS_MODE_MASK) << ADDRESS_MODE_U_OFFSET;
        encodedState |= (addressModeV & ADDRESS_MODE_MASK) << ADDRESS_MODE_V_OFFSET;
        encodedState |= (addressModeW & ADDRESS_MODE_MASK) << ADDRESS_MODE_W_OFFSET;
        encodedState |= (minFilter & 1) << MIN_FILTER_OFFSET;
        encodedState |= (magFilter & 1) << MAG_FILTER_OFFSET;
        encodedState |= (mipmapMode & 1) << MIPMAP_MODE_OFFSET;
        encodedState |= ((anisotropy ? 1 : 0) & 1) << ANISOTROPY_OFFSET;
        encodedState |= ((compare ? 1 : 0) & 1) << COMPARE_ENABLED_OFFSET;
        encodedState |= (compareOp & COMPARE_OP_MASK) << COMPARE_OP_OFFSET;
        encodedState |= (reductionMode != -1 ? 1 : 0) << REDUCTION_MODE_ENABLE_OFFSET;
        encodedState |= (reductionMode & REDUCTION_MODE_MASK) << REDUCTION_MODE_OFFSET;

        return encodedState;
    }

}
