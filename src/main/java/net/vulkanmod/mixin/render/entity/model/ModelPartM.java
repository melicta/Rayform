package net.vulkanmod.mixin.render.entity.model;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.blaze3d.vertex.VertexConsumer;
import net.minecraft.client.model.geom.ModelPart;
import net.vulkanmod.interfaces.ExtendedVertexBuilder;
import net.vulkanmod.interfaces.ModelPartCubeMixed;
import net.vulkanmod.render.model.CubeModel;
import net.vulkanmod.render.vertex.format.I32_SNorm;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.hybrid.EntityPartProxyCollector;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.ModelPartMotionTracker;
import net.vulkanmod.vulkan.util.ColorUtil;
import org.joml.Matrix3f;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.spongepowered.asm.mixin.*;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

@Mixin(ModelPart.class)
public abstract class ModelPartM {
    @Shadow @Final private List<ModelPart.Cube> cubes;

    @Unique private static final AtomicInteger HYBRID_PART_ID_GEN = new AtomicInteger(1);
    @Unique private int hybridPartId = 0;
    @Unique Vector3f normal = new Vector3f();

    @Inject(method = "compile", at = @At("HEAD"), cancellable = true)
    private void injCompile(PoseStack.Pose pose, VertexConsumer vertexConsumer, int light, int overlay, int color, CallbackInfo ci) {
        this.renderCubes(pose, vertexConsumer, light, overlay, color);
        ci.cancel();
    }

    @Unique
    public void renderCubes(PoseStack.Pose pose, VertexConsumer vertexConsumer, int light, int overlay, int color) {
        Matrix4f matrix4f = pose.pose();
        Matrix3f matrix3f = pose.normal();

        ExtendedVertexBuilder vertexBuilder = ExtendedVertexBuilder.of(vertexConsumer);

        boolean useFastFormat = vertexBuilder != null && vertexBuilder.canUseFastVertex();

        int argbColor = color;
        EntityPartProxyCollector proxyCollector = null;
        int partSlot = ModelPartMotionTracker.SLOT_NONE;
        int matchedProxyEntityIdx = EntityPartProxyCollector.MATCH_ENTITY_UNRESOLVED;
        if (HybridConfig.ENABLED && !this.cubes.isEmpty()) {
            Renderer renderer = Renderer.getInstance();
            if (renderer != null && renderer.isHybridWorldPassActive()) {
                HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
                if (hybrid != null) {
                    proxyCollector = hybrid.getEntityPartProxyCollector();
                    CubeModel firstCube = ((ModelPartCubeMixed) (this.cubes.get(0))).getCubeModel();
                    int matchedEntityId = ModelPartMotionTracker.ENTITY_ID_NONE;
                    if (useFastFormat) {
                        if (this.hybridPartId == 0) {
                            this.hybridPartId = HYBRID_PART_ID_GEN.getAndIncrement();
                        }
                        float lcx = (firstCube.minX + firstCube.maxX) * (0.5f / 16.0f);
                        float lcy = (firstCube.minY + firstCube.maxY) * (0.5f / 16.0f);
                        float lcz = (firstCube.minZ + firstCube.maxZ) * (0.5f / 16.0f);
                        ModelPartMotionTracker motionTracker = hybrid.getModelPartMotionTracker();
                        partSlot = motionTracker.recordPartPose(
                                this.hybridPartId, matrix4f, lcx, lcy, lcz);
                        matchedEntityId = motionTracker.getLastMatchedEntityId();
                    }
                    if (proxyCollector != null) {
                        matchedProxyEntityIdx = proxyCollector.matchEntityForModelPart(
                                matrix4f, firstCube, matchedEntityId);
                    }
                }
            }
        }

        if (useFastFormat) {
            color = ColorUtil.RGBA.fromArgb32(color);

            for (ModelPart.Cube cube : this.cubes) {
                ModelPartCubeMixed cubeMixed = (ModelPartCubeMixed)(cube);
                CubeModel cubeModel = cubeMixed.getCubeModel();
                if (proxyCollector != null) {
                    proxyCollector.recordModelPartCube(matrix4f, cubeModel, argbColor, matchedProxyEntityIdx);
                }

                CubeModel.Polygon[] polygons = cubeModel.getPolygons();

                cubeModel.transformVertices(matrix4f);

                for (CubeModel.Polygon polygon : polygons) {
                    matrix3f.transform(this.normal.set(polygon.normal()));
                    this.normal.normalize();

                    int packedNormal = (partSlot != ModelPartMotionTracker.SLOT_NONE)
                            ? I32_SNorm.packNormalWithTag(normal.x(), normal.y(), normal.z(), partSlot)
                            : I32_SNorm.packNormal(normal.x(), normal.y(), normal.z());

                    CubeModel.Vertex[] vertices = polygon.vertices();

                    for (CubeModel.Vertex vertex : vertices) {
                        Vector3f pos = vertex.pos();
                        vertexBuilder.vertex(pos.x(), pos.y(), pos.z(),
                                             color,
                                             vertex.u(), vertex.v(),
                                             overlay, light, packedNormal);
                    }
                }
            }
        }
        else {
            for (ModelPart.Cube cube : this.cubes) {
                ModelPartCubeMixed cubeMixed = (ModelPartCubeMixed)(cube);
                CubeModel cubeModel = cubeMixed.getCubeModel();
                if (proxyCollector != null) {
                    proxyCollector.recordModelPartCube(matrix4f, cubeModel, argbColor, matchedProxyEntityIdx);
                }

                CubeModel.Polygon[] polygons = cubeModel.getPolygons();

                cubeModel.transformVertices(matrix4f);

                for (CubeModel.Polygon polygon : polygons) {
                    matrix3f.transform(this.normal.set(polygon.normal()));
                    this.normal.normalize();

                    CubeModel.Vertex[] vertices = polygon.vertices();

                    for (CubeModel.Vertex vertex : vertices) {
                        Vector3f pos = vertex.pos();
                        vertexConsumer.addVertex(pos.x(), pos.y(), pos.z(),
                                                 color,
                                                 vertex.u(), vertex.v(),
                                                 overlay, light,
                                                 normal.x(), normal.y(), normal.z());
                    }
                }
            }
        }

    }
}
