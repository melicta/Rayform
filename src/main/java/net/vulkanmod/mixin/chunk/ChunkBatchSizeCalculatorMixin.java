package net.vulkanmod.mixin.chunk;

import net.minecraft.client.multiplayer.ChunkBatchSizeCalculator;
import net.vulkanmod.render.chunk.WorldRenderer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(ChunkBatchSizeCalculator.class)
public class ChunkBatchSizeCalculatorMixin {
    private static final int STEADY_STATE_VISIBLE_SECTIONS_THRESHOLD = 512;
    private static final double STEADY_STATE_TARGET_BATCH_NS = 2_000_000.0D;
    private static final float STEADY_STATE_MAX_CHUNKS_PER_TICK = 8.0f;
    private static final float STEADY_STATE_MIN_CLAMP_FLOOR = 2.0f;

    @Shadow
    private double aggregatedNanosPerChunk;

    @Inject(method = "getDesiredChunksPerTick", at = @At("RETURN"), cancellable = true)
    private void vulkanmod$clampSteadyStateDesiredChunks(CallbackInfoReturnable<Float> cir) {
        float desired = cir.getReturnValueF();
        if (!Float.isFinite(desired) || desired <= STEADY_STATE_MIN_CLAMP_FLOOR) {
            return;
        }

        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        if (worldRenderer == null || worldRenderer.getSectionGrid() == null) {
            return;
        }

        int visibleSections;
        try {
            visibleSections = worldRenderer.getVisibleSectionsCount();
        } catch (NullPointerException ignored) {
            return;
        }
        if (visibleSections < STEADY_STATE_VISIBLE_SECTIONS_THRESHOLD) {
            return;
        }

        float budgetCap = STEADY_STATE_MAX_CHUNKS_PER_TICK;
        if (this.aggregatedNanosPerChunk > 0.0D && Double.isFinite(this.aggregatedNanosPerChunk)) {
            float targetByBudget = (float) (STEADY_STATE_TARGET_BATCH_NS / this.aggregatedNanosPerChunk);
            if (Float.isFinite(targetByBudget)) {
                budgetCap = Math.min(STEADY_STATE_MAX_CHUNKS_PER_TICK,
                        Math.max(STEADY_STATE_MIN_CLAMP_FLOOR, targetByBudget));
            }
        }

        if (desired > budgetCap) {
            cir.setReturnValue(budgetCap);
        }
    }
}
