package net.vulkanmod.mixin.render.entity;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.OutlineBufferSource;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.entity.state.EntityRenderState;
import net.minecraft.client.renderer.feature.ModelFeatureRenderer;
import net.minecraft.client.renderer.rendertype.RenderType;
import net.minecraft.client.renderer.state.CameraRenderState;
import net.minecraft.world.entity.Entity;
import net.vulkanmod.vulkan.hybrid.ModelPartMotionTracker;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Propagates exact Minecraft {@link Entity#getId()} across MC 1.21.11's two-phase
 * {@code EntityRenderDispatcher.extractEntity} -> {@code EntityRenderState} ->
 * {@code ModelFeatureRenderer.renderModel} pipeline into {@link ModelPartMotionTracker}
 * with zero steady-state heap allocations.
 */
public final class EntityRenderDispatcherM {

    private EntityRenderDispatcherM() {
    }

    @Mixin(EntityRenderState.class)
    public static class EntityRenderStateM implements ModelPartMotionTracker.EntityRenderStateIdHolder {
        @Unique
        private int vulkanmod$entityId = ModelPartMotionTracker.ENTITY_ID_NONE;

        @Override
        public int vulkanmod$getEntityId() {
            return this.vulkanmod$entityId;
        }

        @Override
        public void vulkanmod$setEntityId(int entityId) {
            this.vulkanmod$entityId = entityId;
        }
    }

    @Mixin(EntityRenderDispatcher.class)
    public static class DispatcherM {
        @Inject(method = "extractEntity", at = @At("RETURN"))
        private <E extends Entity> void vulkanmod$tagExtractedEntityId(
                E entity,
                float partialTick,
                CallbackInfoReturnable<EntityRenderState> cir
        ) {
            EntityRenderState state = cir.getReturnValue();
            if (state instanceof ModelPartMotionTracker.EntityRenderStateIdHolder holder && entity != null) {
                holder.vulkanmod$setEntityId(entity.getId());
            }
        }

        @Inject(method = "submit", at = @At("HEAD"))
        private <S extends EntityRenderState> void vulkanmod$pushSubmitEntityId(
                S state,
                CameraRenderState cameraRenderState,
                double x,
                double y,
                double z,
                PoseStack poseStack,
                SubmitNodeCollector submitNodeCollector,
                CallbackInfo ci
        ) {
            int entityId = (state instanceof ModelPartMotionTracker.EntityRenderStateIdHolder holder)
                    ? holder.vulkanmod$getEntityId()
                    : ModelPartMotionTracker.ENTITY_ID_NONE;
            ModelPartMotionTracker.pushCurrentRenderEntityId(entityId);
        }

        @Inject(method = "submit", at = @At("RETURN"))
        private <S extends EntityRenderState> void vulkanmod$popSubmitEntityId(
                S state,
                CameraRenderState cameraRenderState,
                double x,
                double y,
                double z,
                PoseStack poseStack,
                SubmitNodeCollector submitNodeCollector,
                CallbackInfo ci
        ) {
            ModelPartMotionTracker.popCurrentRenderEntityId();
        }
    }

    @Mixin(ModelFeatureRenderer.class)
    public static class ModelFeatureRendererM {
        @Inject(method = "renderModel", at = @At("HEAD"))
        private <S> void vulkanmod$pushRenderModelEntityId(
                SubmitNodeStorage.ModelSubmit<S> submit,
                RenderType renderType,
                VertexConsumer vertexConsumer,
                OutlineBufferSource outlineBufferSource,
                MultiBufferSource.BufferSource crumblingBufferSource,
                CallbackInfo ci
        ) {
            int entityId = ModelPartMotionTracker.ENTITY_ID_NONE;
            if (submit != null && submit.state() instanceof ModelPartMotionTracker.EntityRenderStateIdHolder holder) {
                entityId = holder.vulkanmod$getEntityId();
            }
            ModelPartMotionTracker.pushCurrentRenderEntityId(entityId);
        }

        @Inject(method = "renderModel", at = @At("RETURN"))
        private <S> void vulkanmod$popRenderModelEntityId(
                SubmitNodeStorage.ModelSubmit<S> submit,
                RenderType renderType,
                VertexConsumer vertexConsumer,
                OutlineBufferSource outlineBufferSource,
                MultiBufferSource.BufferSource crumblingBufferSource,
                CallbackInfo ci
        ) {
            ModelPartMotionTracker.popCurrentRenderEntityId();
        }
    }
}
