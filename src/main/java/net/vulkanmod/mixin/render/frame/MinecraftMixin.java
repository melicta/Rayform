package net.vulkanmod.mixin.render.frame;

import com.mojang.blaze3d.pipeline.RenderTarget;
import com.mojang.blaze3d.systems.CommandEncoder;
import com.mojang.blaze3d.textures.GpuTexture;
import net.minecraft.client.Minecraft;
import net.vulkanmod.render.texture.ImageUploadHelper;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import org.lwjgl.opengl.GL11;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(Minecraft.class)
public class MinecraftMixin {

    @Shadow public boolean noRender;

    @Unique
    private int vulkanmod$deferredClearMask = 0;

    @Unique
    private boolean vulkanmod$canSkipHybridClear(boolean renderLevel) {
        if (!renderLevel || this.noRender || !Renderer.isRecording()
                || !HybridConfig.ENABLED
                || HybridConfig.DEBUG_VIEW != HybridConfig.DebugView.LIT) {
            return false;
        }
        Minecraft mc = (Minecraft) (Object) this;
        if (mc.level == null || mc.player == null || mc.screen != null
                || mc.getOverlay() != null || !mc.isGameLoadFinished()) {
            return false;
        }
        Renderer renderer = Renderer.getInstance();
        if (renderer == null) {
            return false;
        }
        HybridWorldRenderer hybrid = renderer.getHybridWorldRenderer();
        return hybrid != null && hybrid.canGuaranteeSwapChainOverwrite(renderer);
    }

    @Inject(method = "runTick", at = @At(value = "HEAD"))
    private void preFrameOps(boolean bl, CallbackInfo ci) {
        // If a re-entrant runTick() starts before the outer frame reached beginRender(),
        // flush the outer frame's deferred SwapChain clear before beginFrame() ends it.
        if (this.vulkanmod$deferredClearMask != 0 && Renderer.isRecording()) {
            Renderer renderer = Renderer.getInstance();
            if (renderer != null && renderer.getMainPass() != null) {
                renderer.getMainPass().rebindMainTarget();
            }
            Renderer.clearAttachments(this.vulkanmod$deferredClearMask);
            this.vulkanmod$deferredClearMask = 0;
        }

//        Renderer.getInstance().preInitFrame();
        Renderer.getInstance().beginFrame();

        // P1-2: Defer the fullscreen SwapChain clear until beginRender() (post-tick /
        // post-packet-processing / post-reload) when Hybrid LIT world rendering is active so
        // post-HEAD disconnects, overlays, or re-entrant runTick(false) never leave SwapChain
        // color or depth UNDEFINED.
        if (vulkanmod$canSkipHybridClear(bl)) {
            this.vulkanmod$deferredClearMask = GL11.GL_DEPTH_BUFFER_BIT | GL11.GL_COLOR_BUFFER_BIT;
        } else {
            this.vulkanmod$deferredClearMask = 0;
            Renderer.clearAttachments(GL11.GL_DEPTH_BUFFER_BIT | GL11.GL_COLOR_BUFFER_BIT);
        }
    }

    @Redirect(method = "runTick", at = @At(value = "INVOKE", target = "Lcom/mojang/blaze3d/systems/CommandEncoder;clearColorAndDepthTextures(Lcom/mojang/blaze3d/textures/GpuTexture;ILcom/mojang/blaze3d/textures/GpuTexture;D)V"))
    private void beginRender(CommandEncoder instance, GpuTexture gpuTexture, int i, GpuTexture gpuTexture2, double v) {
        // Remove framebuffer clear

        ImageUploadHelper.INSTANCE.submitCommands();

        if (!Renderer.isRecording()) {
            // Recovery after a re-entrant runTick(false) closed the command buffer: always clear fully.
            this.vulkanmod$deferredClearMask = 0;
            Renderer.getInstance().beginFrame();
            Renderer.clearAttachments(GL11.GL_DEPTH_BUFFER_BIT | GL11.GL_COLOR_BUFFER_BIT);
            return;
        }

        if (this.vulkanmod$deferredClearMask != 0) {
            int pendingMask = this.vulkanmod$deferredClearMask;
            this.vulkanmod$deferredClearMask = 0;
            // Re-validate post-tick / post-packet / post-reload state immediately before
            // GameRenderer.render(). renderLevel is guaranteed true here because deferredClearMask
            // is only set when bl == true and any re-entrant runTick() closes recording above.
            if (vulkanmod$canSkipHybridClear(true)) {
                Renderer renderer = Renderer.getInstance();
                HybridWorldRenderer hybrid = renderer.getHybridWorldRenderer();
                if (hybrid.isUsingSwapChainHandDepth(renderer)) {
                    hybrid.markPreFrameClearSkipped(true, true);
                    return;
                }
                // SwapChain depth is not reused for the hand pass (e.g., D24S8): clear depth only.
                hybrid.markPreFrameClearSkipped(true, false);
                if (renderer.getMainPass() != null) {
                    renderer.getMainPass().rebindMainTarget();
                }
                VRenderSystem.clearDepth(v);
                Renderer.clearAttachments(GL11.GL_DEPTH_BUFFER_BIT);
                return;
            }
            Renderer renderer = Renderer.getInstance();
            if (renderer != null && renderer.getMainPass() != null) {
                renderer.getMainPass().rebindMainTarget();
            }
            VRenderSystem.clearDepth(v);
            Renderer.clearAttachments(pendingMask);
        }
    }

    @Inject(method = "disconnect(Lnet/minecraft/client/gui/screens/Screen;Z)V", at = @At(value = "RETURN"))
    private void beginRender2(CallbackInfo ci) {
//        Renderer.getInstance().beginFrame();
    }

    @Redirect(method = "runTick", at = @At(value = "INVOKE", target = "Lcom/mojang/blaze3d/pipeline/RenderTarget;blitToScreen()V"))
    private void removeBlit(RenderTarget instance) {
    }


    @Redirect(method = "runTick", at = @At(value = "INVOKE", target = "Ljava/lang/Thread;yield()V"))
    private void removeThreadYield() {
    }

}
