package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.VkCommandBuffer;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
import static org.lwjgl.vulkan.VK10.VK_FORMAT_R8G8B8A8_UNORM;

/**
 * Shared 128x128x64 {@code R8G8B8A8_UNORM} (4.0 MiB, {@code NEAREST}, {@code REPEAT})
 * 3D Spatiotemporal Blue Noise (STBN) texture manager:
 * <ul>
 *     <li>{@code .rg}: 2D spatiotemporal blue-noise vector</li>
 *     <li>{@code .b}, {@code .a}: 2 independent scalar STBN channels</li>
 * </ul>
 * Generated once on startup via {@code stbn_init.comp} and transitioned permanently to
 * {@code VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL} for compute &amp; fragment consumers.
 */
public final class StbnManager {

    public static final int DIM_XY = 128;
    public static final int DIM_Z = 64;

    private VulkanImage stbn3D;
    private ComputePipeline initPipeline;
    private ImageDescriptor outStbnDesc;
    private final VulkanImage[] singleBatch = new VulkanImage[1];
    private boolean initialized = false;

    public void init() {
        cleanUp();
        this.stbn3D = HybridResourceUtil.createComputeTarget3D(
                "Hybrid Stbn3D", DIM_XY, DIM_XY, DIM_Z, VK_FORMAT_R8G8B8A8_UNORM, false, false);
        this.outStbnDesc = new ImageDescriptor(0, "image3D", "outStbn3D", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
        this.initPipeline = ComputePipeline.builder("stbn_init")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/stbn_init.comp")
                .addImageDescriptor(this.outStbnDesc)
                .build();
        this.initialized = false;
    }

    /**
     * Idempotently dispatches {@code stbn_init.comp} once on first frame and transitions
     * {@code stbn3D} to {@code SHADER_READ_ONLY_OPTIMAL} for compute and fragment readers.
     */
    public void ensureInitialized(VkCommandBuffer cmd, int frameIndex) {
        if (this.initialized || cmd == null || this.stbn3D == null || this.initPipeline == null) {
            return;
        }
        try (MemoryStack stack = stackPush()) {
            this.singleBatch[0] = this.stbn3D;
            VulkanImage.batchTransitionToCompute(stack, cmd, null, this.singleBatch);
            this.outStbnDesc.setImage(this.stbn3D);
            this.initPipeline.dispatch(
                    cmd, frameIndex,
                    HybridResourceUtil.divUp(DIM_XY, 8),
                    HybridResourceUtil.divUp(DIM_XY, 8),
                    HybridResourceUtil.divUp(DIM_Z, 4)
            );
            VulkanImage.batchTransitionComputeToShaderRead(stack, cmd, this.singleBatch);
        }
        this.initialized = true;
    }

    public VulkanImage getStbn3D() {
        if (this.initialized && this.stbn3D != null) {
            return this.stbn3D;
        }
        return SharedDummyResources.getZero3D();
    }

    public boolean isInitialized() {
        return this.initialized;
    }

    public void cleanUp() {
        this.initPipeline = HybridResourceUtil.cleanUpPipeline(this.initPipeline);
        this.stbn3D = HybridResourceUtil.freeImage(this.stbn3D);
        this.outStbnDesc = null;
        this.singleBatch[0] = null;
        this.initialized = false;
    }
}
