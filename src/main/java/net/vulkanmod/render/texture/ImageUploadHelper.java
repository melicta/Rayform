package net.vulkanmod.render.texture;

import it.unimi.dsi.fastutil.objects.ReferenceOpenHashSet;
import net.vulkanmod.vulkan.Synchronization;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.queue.CommandPool;
import net.vulkanmod.vulkan.queue.Queue;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;

import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
import static org.lwjgl.vulkan.VK10.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

public class ImageUploadHelper {

    public static final ImageUploadHelper INSTANCE = new ImageUploadHelper();

    final Queue queue;
    private CommandPool.CommandBuffer currentCmdBuffer;
    private final ReferenceOpenHashSet<VulkanImage> pendingUploadedImages = new ReferenceOpenHashSet<>();

    public ImageUploadHelper() {
        queue = DeviceManager.getGraphicsQueue();
    }

    public boolean hasPendingCommands() {
        return this.currentCmdBuffer != null;
    }

    public void trackUploadedImage(VulkanImage image) {
        if (image != null) {
            this.pendingUploadedImages.add(image);
        }
    }

    public void flushIfPending() {
        if (this.currentCmdBuffer != null) {
            this.submitCommands(true);
        }
    }

    /**
     * Transitions and submits a deferred texture upload still sitting in
     * {@code VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL} onto the upload command buffer
     * (which executes prior to the main frame command buffer via semaphore).
     */
    public boolean flushDeferredUploadForImage(VulkanImage image) {
        if (image == null || image.getCurrentLayout() != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            return false;
        }
        this.getOrStartCommandBuffer();
        this.pendingUploadedImages.add(image);
        this.submitCommands(true);
        return image.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    public void submitCommands() {
        this.submitCommands(true);
    }

    public void submitCommands(boolean useSemaphore) {
        if (this.currentCmdBuffer == null) {
            this.pendingUploadedImages.clear();
            return;
        }

        SpriteUpdateUtil.transitionLayouts();

        if (!this.pendingUploadedImages.isEmpty()) {
            try (MemoryStack stack = MemoryStack.stackPush()) {
                for (VulkanImage image : this.pendingUploadedImages) {
                    if (image != null && image.getCurrentLayout() == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        image.readOnlyLayout(stack, this.currentCmdBuffer.handle);
                    }
                }
            }
            this.pendingUploadedImages.clear();
        }

        queue.submitCommands(this.currentCmdBuffer, useSemaphore);
        Synchronization.INSTANCE.addCommandBuffer(this.currentCmdBuffer, useSemaphore);

        this.currentCmdBuffer = null;
    }

    public CommandPool.CommandBuffer getOrStartCommandBuffer() {
        if (this.currentCmdBuffer == null) {
            this.currentCmdBuffer = this.queue.beginCommands();
        }

        return this.currentCmdBuffer;
    }

    public CommandPool.CommandBuffer getCommandBuffer() {
        return this.currentCmdBuffer;
    }
}
