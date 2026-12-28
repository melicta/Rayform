package net.vulkanmod.mixin.render;

import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.renderer.SkyRenderer;
import net.minecraft.world.level.MoonPhase;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(SkyRenderer.class)
public class SkyRendererMixin {

    @Inject(method = "renderSun", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaSun(float rainBrightness, PoseStack poseStack, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }

    @Inject(method = "renderMoon", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaMoon(MoonPhase moonPhase, float rainBrightness, PoseStack poseStack, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }

    @Inject(method = "renderSkyDisc", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaSkyDisc(int color, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }

    @Inject(method = "renderSunriseAndSunset", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaSunriseSunset(PoseStack poseStack, float sunAngle, int color, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }

    @Inject(method = "renderStars", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaStars(float starBrightness, PoseStack poseStack, CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }

    @Inject(method = "renderDarkDisc", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$hideVanillaDarkDisc(CallbackInfo ci) {
        if (HybridConfig.ENABLED) {
            ci.cancel();
        }
    }
}
