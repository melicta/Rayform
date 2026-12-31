package net.vulkanmod.mixin.render;

import com.llamalad7.mixinextras.sugar.Local;
import net.minecraft.client.GraphicsPreset;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Options;
import net.minecraft.client.gui.screens.AccessibilityOnboardingScreen;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.main.GameConfig;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.task.TaskDispatcher;
import net.vulkanmod.render.texture.SpriteUpdateUtil;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.hybrid.HybridBenchmarkHelper;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.objectweb.asm.Opcodes;
import org.spongepowered.asm.mixin.Final;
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
    @Shadow @Final public Options options;

    @Unique
    private boolean vulkanmod$autoLoadTriggered = false;

    @Inject(method = "tick", at = @At("TAIL"))
    private void autoLoadBenchmarkWorld(CallbackInfo ci) {
        Minecraft mc = (Minecraft) (Object) this;
        if (this.vulkanmod$autoLoadTriggered) {
            if (HybridBenchmarkHelper.isAutoLoadInProgress()
                    && (mc.level != null || mc.screen instanceof TitleScreen)) {
                HybridBenchmarkHelper.setAutoLoadInProgress(false);
            }
            return;
        }
        if (mc.level != null && HybridBenchmarkHelper.isAutoLoadInProgress()) {
            HybridBenchmarkHelper.setAutoLoadInProgress(false);
        }
        String worldName = HybridConfig.AUTO_LOAD_WORLD;
        boolean usedAlias = false;
        if (worldName.isBlank()) {
            String alias = System.getProperty("vulkanmod.hybrid.autoWorld", "").trim();
            if (!alias.isBlank()) {
                worldName = alias;
                usedAlias = true;
            }
        }
        boolean autoBenchFallback = false;
        if (worldName.isBlank()) {
            if (HybridConfig.AUTO_QUIT && !HybridConfig.BENCH_SCENE.isBlank()) {
                autoBenchFallback = true;
            } else {
                return;
            }
        }

        if (mc.level != null || mc.getOverlay() != null) {
            return;
        }
        if (mc.screen instanceof AccessibilityOnboardingScreen) {
            Initializer.LOGGER.info("Skipping AccessibilityOnboardingScreen for automated world load.");
            this.options.onboardingAccessibilityFinished();
            mc.setScreen(new TitleScreen());
            return;
        }
        if (!(mc.screen instanceof TitleScreen)) {
            return;
        }

        this.vulkanmod$autoLoadTriggered = true;
        if (usedAlias) {
            Initializer.LOGGER.warn(
                    "Property -Dvulkanmod.hybrid.autoWorld is deprecated; use -Dvulkanmod.hybrid.autoLoadWorld={}",
                    worldName
            );
        }
        if (autoBenchFallback) {
            if (mc.getLevelSource().levelExists("HybridBench")) {
                worldName = "HybridBench";
                Initializer.LOGGER.warn(
                        "benchScene='{}' with autoQuit=true had no -Dvulkanmod.hybrid.autoLoadWorld; falling back to 'HybridBench'",
                        HybridConfig.BENCH_SCENE
                );
            } else {
                Initializer.LOGGER.error(
                        "benchScene='{}' with autoQuit=true requires -Dvulkanmod.hybrid.autoLoadWorld=<save> (default 'HybridBench' not found in saves/). Stopping instead of hanging on TitleScreen.",
                        HybridConfig.BENCH_SCENE
                );
                mc.stop();
                return;
            }
        }
        if (!mc.getLevelSource().levelExists(worldName)) {
            Initializer.LOGGER.error("Auto-load world '{}' does not exist in saves/", worldName);
            if (HybridConfig.AUTO_QUIT) {
                mc.stop();
            }
            return;
        }
        Initializer.LOGGER.info("Auto-loading singleplayer world '{}'", worldName);
        HybridBenchmarkHelper.setAutoLoadInProgress(true);
        try {
            mc.createWorldOpenFlows().openWorld(worldName, () -> {
                HybridBenchmarkHelper.setAutoLoadInProgress(false);
                mc.setScreen(new TitleScreen());
            });
        } catch (RuntimeException e) {
            HybridBenchmarkHelper.setAutoLoadInProgress(false);
            throw e;
        }
    }

    @Inject(method = "<init>", at = @At(value = "RETURN"))
    private void forceGraphicsMode(GameConfig gameConfig, CallbackInfo ci) {
        var graphicsModeOption = this.options.graphicsPreset();

        if (graphicsModeOption.get() == GraphicsPreset.FABULOUS) {
            Initializer.LOGGER.error("Fabulous graphics mode not supported, forcing Fancy.");
            graphicsModeOption.set(GraphicsPreset.FANCY);
        }

        if (this.options.improvedTransparency().get()) {
            Initializer.LOGGER.error("Improved transparency currently not supported, forcing it off.");
            this.options.improvedTransparency().set(false);
        }
    }

    @Inject(method = "runTick", at = @At(value = "INVOKE", target = "Lnet/minecraft/client/Minecraft;tick()V"))
    private void redirectResourceTick(boolean bl, CallbackInfo ci, @Local(ordinal = 0) int i, @Local(ordinal = 1) int j) {
        int n = Math.min(10, i) - 1;
        boolean doUpload = j == n;
        SpriteUpdateUtil.setDoUpload(doUpload);
    }

    @Unique
    private static void stopChunkBuilderThreads() {
        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        if (worldRenderer != null) {
            TaskDispatcher taskDispatcher = worldRenderer.getTaskDispatcher();
            if (taskDispatcher != null) {
                taskDispatcher.stopThreads();
            }
        }
    }

    @Inject(method = "close", at = @At(value = "HEAD"))
    public void close(CallbackInfo ci) {
        stopChunkBuilderThreads();
        Vulkan.waitIdle();
    }


    @Inject(method = "close", at = @At(value = "INVOKE", target = "Lnet/minecraft/client/renderer/VirtualScreen;close()V"))
    public void close2(CallbackInfo ci) {
        stopChunkBuilderThreads();
        Vulkan.cleanUp();
        if (HybridConfig.AUTO_QUIT) {
            Initializer.LOGGER.info("[HybridBench] autoQuit=true: Vulkan cleanup finished cleanly -> exiting JVM (status 0).");
            Runtime.getRuntime().halt(0);
        }
    }

    @Inject(method = "resizeDisplay", at = @At("HEAD"))
    public void onResolutionChanged(CallbackInfo ci) {
        Renderer.scheduleSwapChainUpdate();
    }

    // Fixes crash when minimizing window before setScreen is called
    @Redirect(method = "setScreen", at = @At(value = "FIELD", target = "Lnet/minecraft/client/Minecraft;noRender:Z", opcode = Opcodes.PUTFIELD))
    private void keepVar(Minecraft instance, boolean value) {}

}
