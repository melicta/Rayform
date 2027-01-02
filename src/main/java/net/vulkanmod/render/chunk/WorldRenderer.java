package net.vulkanmod.render.chunk;

import com.mojang.blaze3d.opengl.GlStateManager;
import com.mojang.blaze3d.vertex.PoseStack;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import it.unimi.dsi.fastutil.objects.ReferenceOpenHashSet;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.TextureFilteringMethod;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.RenderBuffers;
import net.minecraft.client.renderer.SubmitNodeStorage;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import net.minecraft.client.renderer.feature.ModelFeatureRenderer;
import net.minecraft.client.renderer.state.LevelRenderState;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.server.level.BlockDestructionProgress;
import net.minecraft.util.Mth;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.util.profiling.Zone;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.Initializer;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.chunk.buffer.DrawBuffers;
import net.vulkanmod.render.chunk.buffer.DrawParametersBuffer;
import net.vulkanmod.render.chunk.build.RenderRegionBuilder;
import net.vulkanmod.render.chunk.build.task.TaskDispatcher;
import net.vulkanmod.render.chunk.build.task.ChunkTask;
import net.vulkanmod.render.chunk.graph.SectionGraph;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.profiling.BuildTimeProfiler;
import net.vulkanmod.render.profiling.Profiler;
import net.vulkanmod.render.vertex.TerrainBuilder;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.device.DeviceManager;
import net.vulkanmod.vulkan.hybrid.HybridBenchmarkHelper;
import net.vulkanmod.vulkan.hybrid.HybridConfig;
import net.vulkanmod.vulkan.hybrid.HybridWorldRenderer;
import net.vulkanmod.vulkan.hybrid.VoxelBlockClassifier;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.memory.buffer.IndirectBuffer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import org.jetbrains.annotations.Nullable;
import org.joml.Matrix4f;
import org.joml.Vector3d;
import org.lwjgl.opengl.GL11;

import java.util.*;
import java.util.function.Consumer;

public class WorldRenderer {
    private static WorldRenderer INSTANCE;

    public static WorldRenderer init(EntityRenderDispatcher entityRenderDispatcher,
                                     BlockEntityRenderDispatcher blockEntityRenderDispatcher,
                                     RenderBuffers renderBuffers,
                                     LevelRenderState levelRenderState,
                                     FeatureRenderDispatcher featureRenderDispatcher)
    {
        if (INSTANCE != null) {
            return INSTANCE;
        }
        else {
            return INSTANCE = new WorldRenderer(entityRenderDispatcher, blockEntityRenderDispatcher, renderBuffers, levelRenderState, featureRenderDispatcher);
        }
    }

    public RenderRegionBuilder renderRegionCache;

    private final Minecraft minecraft;
    private ClientLevel level;
    private int renderDistance;
    private final RenderBuffers renderBuffers;

    private final EntityRenderDispatcher entityRenderDispatcher;
    private final BlockEntityRenderDispatcher blockEntityRenderDispatcher;
    private final LevelRenderState levelRenderState;
    private final FeatureRenderDispatcher featureRenderDispatcher;

    private float partialTick;
    private final Vector3d cameraPos = new Vector3d();
    private int lastCameraSectionX;
    private int lastCameraSectionY;
    private int lastCameraSectionZ;
    private float lastCameraX;
    private float lastCameraY;
    private float lastCameraZ;
    private float lastCamRotX;
    private float lastCamRotY;

    private SectionGrid sectionGrid;

    private SectionGraph sectionGraph;
    private boolean graphNeedsUpdate;
    private boolean deferredRebuildPrevFrame;

    private final ReferenceOpenHashSet<BlockEntity> globalBlockEntities = new ReferenceOpenHashSet<>();
    private final ReferenceOpenHashSet<BlockEntity> extractedGlobalBlockEntities = new ReferenceOpenHashSet<>();
    private final ObjectArrayList<BlockEntity> globalBlockEntitiesScratch = new ObjectArrayList<>();
    private final Consumer<BlockEntity> collectGlobalBlockEntity = this.globalBlockEntitiesScratch::add;

    private final TaskDispatcher taskDispatcher;

    private static final double TRANSLUCENT_SORT_DIST_SQ = 4.0D;
    private static final int MAX_TRANSLUCENT_SORTS_PER_TRIGGER = 24;
    // Matches SectionGraph's 2.0-deg rotation hysteresis with a tiny 0.25-block translation hysteresis
    // within the same 16^3 section so slow walking/bobbing doesn't re-run full RD=32 BFS every frame.
    private static final float CAMERA_MOVE_THRESHOLD_SQ = 0.0625f;
    // Coarse section-level cull for non-global BlockEntities (vanilla max view distance is 64-68m;
    // global BEs like Beacons/EndGateways/StructureBlocks are rendered separately with no distance limit).
    private static final double SECTION_BE_MAX_DIST_SQ = 144.0D * 144.0D;

    private final GraphicsPipeline[] translucentTierPipes = new GraphicsPipeline[3];
    private final UBO[] translucentTierSectionUbos = new UBO[3];
    private final boolean[] translucentTierUploadedUbos = new boolean[3];

    private double xTransparentOld;
    private double yTransparentOld;
    private double zTransparentOld;

    IndirectBuffer[] indirectBuffers;

    private long terrainSampler;
    private int cachedTerrainMaxLod = -1;
    private boolean cachedTerrainAnisotropy = false;
    private int cachedTerrainMaxAnisotropy = -1;
    private int cachedTerrainMipBiasBucket = 0;

    private final List<Runnable> onAllChangedCallbacks = new ObjectArrayList<>();

    private WorldRenderer(EntityRenderDispatcher entityRenderDispatcher,
                          BlockEntityRenderDispatcher blockEntityRenderDispatcher,
                          RenderBuffers renderBuffers,
                          LevelRenderState levelRenderState,
                          FeatureRenderDispatcher featureRenderDispatcher)
    {
        this.minecraft = Minecraft.getInstance();
        this.renderBuffers = renderBuffers;
        this.entityRenderDispatcher = entityRenderDispatcher;
        this.blockEntityRenderDispatcher = blockEntityRenderDispatcher;
        this.levelRenderState = levelRenderState;
        this.featureRenderDispatcher = featureRenderDispatcher;

        this.renderRegionCache = new RenderRegionBuilder();
        this.taskDispatcher = new TaskDispatcher();

        ChunkTask.setTaskDispatcher(this.taskDispatcher);
        allocateIndirectBuffers();
        TerrainRenderType.updateMapping();

        Renderer.getInstance().addOnResizeCallback(() -> {
            if (this.indirectBuffers.length != Renderer.getFramesNum())
                allocateIndirectBuffers();
        });
    }

    private void allocateIndirectBuffers() {
        if (this.indirectBuffers != null)
            Arrays.stream(this.indirectBuffers).forEach(Buffer::scheduleFree);

        this.indirectBuffers = new IndirectBuffer[Renderer.getFramesNum()];

        for (int i = 0; i < this.indirectBuffers.length; ++i) {
            this.indirectBuffers[i] = new IndirectBuffer(1000000, MemoryTypes.HOST_MEM);
        }
    }

    private void benchCallback() {
        BuildTimeProfiler.runBench(this.graphNeedsUpdate() || !this.taskDispatcher.isIdle());
    }

    public void setupRenderer(Camera camera, Frustum frustum, boolean isCapturedFrustum, boolean spectator) {
        Profiler profiler = Profiler.getMainProfiler();
        profiler.push("Setup_Renderer");

        ProfilerFiller mcProfiler = net.minecraft.util.profiling.Profiler.get();

        benchCallback();

        Vec3 camPos = camera.position();
        this.cameraPos.set(camPos.x(), camPos.y(), camPos.z());
        if (this.minecraft.options.getEffectiveRenderDistance() != this.renderDistance) {
            this.allChanged();
        }

        mcProfiler.push("camera");
        float cameraX = (float) cameraPos.x();
        float cameraY = (float) cameraPos.y();
        float cameraZ = (float) cameraPos.z();
        int sectionX = SectionPos.posToSectionCoord(cameraX);
        int sectionY = SectionPos.posToSectionCoord(cameraY);
        int sectionZ = SectionPos.posToSectionCoord(cameraZ);

        profiler.push("reposition");
        boolean hadPrevSection = this.lastCameraSectionX != Integer.MIN_VALUE;
        boolean xzSectionChanged = this.lastCameraSectionX != sectionX || this.lastCameraSectionZ != sectionZ;
        boolean sectionChanged = xzSectionChanged || this.lastCameraSectionY != sectionY;
        if (sectionChanged) {
            this.lastCameraSectionX = sectionX;
            this.lastCameraSectionY = sectionY;
            this.lastCameraSectionZ = sectionZ;
            if (xzSectionChanged) {
                this.sectionGrid.repositionCamera(cameraX, cameraZ);
            }
        }
        profiler.pop();

        double entityDistanceScaling = this.minecraft.options.entityDistanceScaling().get();
        Entity.setViewScale(Mth.clamp((double) this.renderDistance / 8.0D, 1.0D, 2.5D) * entityDistanceScaling);

        mcProfiler.popPush("cull");

        mcProfiler.popPush("update");

        boolean cameraMoved = sectionChanged;
        if (!cameraMoved) {
            float d_xRot = Math.abs(camera.xRot() - this.lastCamRotX);
            float d_yRot = Math.abs(Mth.wrapDegrees(camera.yRot() - this.lastCamRotY));
            if (d_xRot > 2.0f || d_yRot > 2.0f) {
                cameraMoved = true;
            } else {
                float dCamX = cameraX - this.lastCameraX;
                float dCamY = cameraY - this.lastCameraY;
                float dCamZ = cameraZ - this.lastCameraZ;
                cameraMoved = (dCamX * dCamX + dCamY * dCamY + dCamZ * dCamZ) > CAMERA_MOVE_THRESHOLD_SQ;
            }
        }
        this.graphNeedsUpdate |= cameraMoved;

        if (!isCapturedFrustum) {
            //Debug
//            this.graphNeedsUpdate = true;

            if (this.graphNeedsUpdate) {
                this.graphNeedsUpdate = false;
                this.lastCameraX = cameraX;
                this.lastCameraY = cameraY;
                this.lastCameraZ = cameraZ;
                this.lastCamRotX = camera.xRot();
                this.lastCamRotY = camera.yRot();

                // Decouple SectionGrid.repositionCamera() from SectionGraph.scheduleRebuilds() on
                // chunk-border frames so reposition + full RD=32 BFS + 27-container copies never
                // stack with a 20 Hz tick into a >8 ms CPU burst; rebuildQueue drains next frame.
                boolean deferRebuilds = hadPrevSection && xzSectionChanged && !this.deferredRebuildPrevFrame;
                this.deferredRebuildPrevFrame = deferRebuilds;
                this.sectionGraph.update(camera, frustum, spectator, !deferRebuilds);
            } else if (this.sectionGraph.hasPendingRebuilds()) {
                this.deferredRebuildPrevFrame = false;
                this.sectionGraph.drainPendingRebuilds(camera);
            } else {
                this.deferredRebuildPrevFrame = false;
            }
        } else {
            this.deferredRebuildPrevFrame = false;
        }

        this.indirectBuffers[Renderer.getCurrentFrame()].reset();

        mcProfiler.pop();
        profiler.pop();
    }

    public void uploadSections() {
        ProfilerFiller mcProfiler = net.minecraft.util.profiling.Profiler.get();
        mcProfiler.push("upload");

        Profiler profiler = Profiler.getMainProfiler();
        profiler.push("Uploads");

        try {
            if (this.sectionGrid != null) {
                this.sectionGrid.chunkAreaManager.drainDeferredReleases();
            }
            if (this.taskDispatcher.updateSections())
                this.graphNeedsUpdate = true;
        } catch (Exception e) {
            Initializer.LOGGER.error(e.getMessage());
            allChanged();
        }

        profiler.pop();

        mcProfiler.pop();
    }

    public boolean isSectionCompiled(BlockPos blockPos) {
        RenderSection renderSection = this.sectionGrid.getSectionAtBlockPos(blockPos);
        return renderSection != null && renderSection.isCompiled();
    }

    public void allChanged() {
        if (this.level != null) {
            this.level.clearTintCaches();
            VoxelBlockClassifier.clearCache();
            TerrainBuilder.clearAttributeCache();

            this.renderRegionCache.clear();
            this.taskDispatcher.createThreads(Initializer.CONFIG.builderThreads);

            this.graphNeedsUpdate = true;
            this.deferredRebuildPrevFrame = false;

            this.renderDistance = this.minecraft.options.getEffectiveRenderDistance();
            this.taskDispatcher.clearBatchQueue();
            this.taskDispatcher.clearCompileResults();
            if (this.sectionGrid != null) {
                this.sectionGrid.freeAllBuffers();
            }

            synchronized (this.globalBlockEntities) {
                this.globalBlockEntities.clear();
            }
            this.extractedGlobalBlockEntities.clear();
            this.globalBlockEntitiesScratch.clear();

            this.sectionGrid = new SectionGrid(this.level, this.renderDistance);
            this.sectionGraph = new SectionGraph(this.level, this.sectionGrid, this.taskDispatcher);

            this.onAllChangedCallbacks.forEach(Runnable::run);

            HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
            if (hybrid != null) {
                hybrid.onAllChanged();
            }

            Entity entity = this.minecraft.getCameraEntity();
            if (entity != null) {
                this.sectionGrid.repositionCamera(entity.getX(), entity.getZ());
            }

        }
    }

    public void setLevel(@Nullable ClientLevel level) {
        this.lastCameraX = Float.MIN_VALUE;
        this.lastCameraY = Float.MIN_VALUE;
        this.lastCameraZ = Float.MIN_VALUE;
        this.lastCameraSectionX = Integer.MIN_VALUE;
        this.lastCameraSectionY = Integer.MIN_VALUE;
        this.lastCameraSectionZ = Integer.MIN_VALUE;
        this.deferredRebuildPrevFrame = false;

//        this.entityRenderDispatcher.setLevel(level);
        this.level = level;
        VoxelBlockClassifier.clearCache();
        TerrainBuilder.clearAttributeCache();
        HybridBenchmarkHelper.reset();
        HybridWorldRenderer hybrid = HybridWorldRenderer.getInstance();
        if (hybrid != null) {
            hybrid.onLevelChanged(level);
        }
        ChunkStatusMap.createInstance(renderDistance);
        if (level != null) {
            this.allChanged();
        } else {
            this.taskDispatcher.stopThreads();
            this.taskDispatcher.clearBatchQueue();
            this.taskDispatcher.clearCompileResults();

            synchronized (this.globalBlockEntities) {
                this.globalBlockEntities.clear();
            }
            this.extractedGlobalBlockEntities.clear();
            this.globalBlockEntitiesScratch.clear();

            if (this.sectionGrid != null) {
                this.sectionGrid.freeAllBuffers();
                this.sectionGrid = null;
            }

            this.graphNeedsUpdate = true;
        }

    }

    public void updateGlobalBlockEntities(Collection<BlockEntity> toRemove, Collection<BlockEntity> toAdd) {
        synchronized (this.globalBlockEntities) {
            if (!toRemove.isEmpty()) {
                this.globalBlockEntities.removeAll(toRemove);
            }
            if (!toAdd.isEmpty()) {
                this.globalBlockEntities.addAll(toAdd);
            }
        }
    }

    public void addOnAllChangedCallback(Runnable runnable) {
        this.onAllChangedCallbacks.add(runnable);
    }

    public void clearOnAllChangedCallbacks() {
        this.onAllChangedCallbacks.clear();
    }

    public void renderSectionLayer(TerrainRenderType renderType, double camX, double camY, double camZ, Matrix4f modelView, Matrix4f projection) {
        Renderer.getInstance().getMainPass().rebindMainTarget();

        final boolean isTranslucent = renderType == TerrainRenderType.TRANSLUCENT;
        if (isTranslucent) {
            this.sortTranslucentSections(camX, camY, camZ);
        }

        ProfilerFiller mcProfiler = net.minecraft.util.profiling.Profiler.get();
        Zone zone = mcProfiler.zone(() -> "render_" + renderType);

        final boolean indirectDraw = Initializer.CONFIG.indirectDraw;

        if (!isTranslucent) {
            GlStateManager._disableBlend();
        } else {
            GlStateManager._enableBlend();
            VRenderSystem.glBlendFuncSeparate(GL11.GL_SRC_ALPHA, GL11.GL_ONE_MINUS_SRC_ALPHA, GL11.GL_ONE, GL11.GL_ONE_MINUS_SRC_ALPHA);
        }

        VRenderSystem.enableCull();
        VRenderSystem.glDepthFun(GL11.GL_LEQUAL);

        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);

        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPolygonModeGL(GL11.GL_FILL);

        VRenderSystem.applyMVP(modelView, projection);
        VRenderSystem.setPrimitiveTopologyGL(GL11.GL_TRIANGLES);

        Renderer.pushDebugSection("Terrain_" + renderType);

        Renderer renderer = Renderer.getInstance();
        GraphicsPipeline pipeline = PipelineManager.getTerrainShader(renderType);
        renderer.bindGraphicsPipeline(pipeline);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        boolean hybridActive = HybridConfig.ENABLED;
        boolean useAnisotropy;
        int maxAnisotropy;
        if (hybridActive) {
            boolean deviceSupportsAniso = DeviceManager.device != null
                    && DeviceManager.device.availableFeatures.features().samplerAnisotropy()
                    && DeviceManager.deviceProperties() != null
                    && DeviceManager.deviceProperties().limits().maxSamplerAnisotropy() >= 1.0f;
            int deviceMaxAniso = deviceSupportsAniso
                    ? Math.max(1, (int) Math.floor(DeviceManager.deviceProperties().limits().maxSamplerAnisotropy()))
                    : 1;
            int mcAniso = this.minecraft.options.maxAnisotropyValue();
            useAnisotropy = deviceSupportsAniso && deviceMaxAniso >= 2;
            maxAnisotropy = useAnisotropy ? Math.min(Math.max(4, mcAniso), deviceMaxAniso) : 1;
        } else {
            useAnisotropy = this.minecraft.options.textureFiltering().get() == TextureFilteringMethod.ANISOTROPIC;
            maxAnisotropy = this.minecraft.options.maxAnisotropyValue();
        }
        var texture = (VkGpuTexture)texView.texture();
        int maxLod = Math.max(0, texture.getVulkanImage().mipLevels - 1);
        float mipLodBias = hybridActive ? SamplerManager.getHybridUpscaleMipBias() : 0.0f;
        int mipBiasBucket = SamplerManager.quantizeMipBiasBucket(mipLodBias);

        if (this.terrainSampler == 0L
                || maxLod != this.cachedTerrainMaxLod
                || useAnisotropy != this.cachedTerrainAnisotropy
                || maxAnisotropy != this.cachedTerrainMaxAnisotropy
                || mipBiasBucket != this.cachedTerrainMipBiasBucket) {
            this.terrainSampler = SamplerManager.getSampler(true, true, maxLod, useAnisotropy, maxAnisotropy, mipLodBias);
            this.cachedTerrainMaxLod = maxLod;
            this.cachedTerrainAnisotropy = useAnisotropy;
            this.cachedTerrainMaxAnisotropy = maxAnisotropy;
            this.cachedTerrainMipBiasBucket = mipBiasBucket;
        }

        texture.getVulkanImage().setSampler(this.terrainSampler);

        VRenderSystem.setShaderTexture(0, texView);
        VRenderSystem.setShaderTexture(2, Minecraft.getInstance().gameRenderer.lightTexture().getTextureView());

        VTextureSelector.bindShaderTextures(pipeline);

        int atlasTexWidth = texView.getWidth(0);
        int atlasTexHeight = texView.getHeight(0);

        VRenderSystem.setTextureSize(atlasTexWidth, atlasTexHeight);
        long currentTimeMs = System.currentTimeMillis();
        VRenderSystem.setCurrentTime((int) currentTimeMs);

        float fadeTime = this.minecraft.options.chunkSectionFadeInTime().get().floatValue();
        int fadeTimeMs = (int) (fadeTime * 1000);
        float fadeTimeInv = fadeTime > 0 ? 1 / (fadeTime * 1000) : 1;

        var cmd = Renderer.getCommandBuffer();
        IndexBuffer indexBuffer = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
        Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);

        UBO sectionData = pipeline.getUBO(2);
        sectionData.setUseGlobalBuffer(false);

        int currentFrame = Renderer.getCurrentFrame();
        IndirectBuffer indirectBuffer = indirectDraw ? this.indirectBuffers[currentFrame] : null;
        Set<TerrainRenderType> allowedRenderTypes = TerrainRenderType.useCompactOpaqueLayer() ? TerrainRenderType.COMPACT_RENDER_TYPES : TerrainRenderType.SEMI_COMPACT_RENDER_TYPES;
        if (allowedRenderTypes.contains(renderType)) {
            renderType.setCutoutUniform();

            var pipelineUbos = pipeline.getBuffers();
            boolean uploadedLayerUBOs = false;
            var areaQueue = this.sectionGraph.getChunkAreaQueue().queue();
            int areaCount = areaQueue.size();
            try {
                for (int idx = 0; idx < areaCount; idx++) {
                    ChunkArea chunkArea = areaQueue.get(isTranslucent ? (areaCount - 1 - idx) : idx);
                    var queue = chunkArea.sectionQueue;
                    DrawBuffers drawBuffers = chunkArea.drawBuffers;

                    if (drawBuffers.getAreaBuffer(renderType) != null && queue.size() > 0) {

                        drawBuffers.bindBuffers(cmd, pipeline, renderType,
                                                sectionData,
                                                camX, camY, camZ,
                                                currentTimeMs, fadeTimeMs, fadeTimeInv);

                        renderer.uploadAndBindUBOs(pipeline);
                        if (!uploadedLayerUBOs) {
                            uploadedLayerUBOs = true;
                            for (int u = 0, n = pipelineUbos.size(); u < n; u++) {
                                UBO ub = pipelineUbos.get(u);
                                if (ub.useGlobalBuffer()) {
                                    ub.setUpdate(false);
                                }
                            }
                        }

                        if (indirectDraw) {
                            drawBuffers.buildDrawBatchesIndirect(cameraPos, indirectBuffer, queue, renderType);
                        }
                        else {
                            drawBuffers.buildDrawBatchesDirect(cameraPos, queue, renderType);
                        }
                    }
                }
            } finally {
                if (uploadedLayerUBOs) {
                    for (int u = 0, n = pipelineUbos.size(); u < n; u++) {
                        UBO ub = pipelineUbos.get(u);
                        if (ub.useGlobalBuffer()) {
                            ub.setUpdate(true);
                        }
                    }
                }
            }
        }

        if (renderType == TerrainRenderType.CUTOUT || renderType == TerrainRenderType.TRIPWIRE) {
            indirectBuffers[currentFrame].submitUploads();
//            uniformBuffers.submitUploads();
        }

        // Need to reset push constants in case the pipeline will still be used for rendering
        if (!indirectDraw) {
            VRenderSystem.setModelOffset(0, 0, 0);
            renderer.pushConstants(pipeline);
        }

        Renderer.popDebugSection();

        zone.close();
    }

    private void sortTranslucentSections(double camX, double camY, double camZ) {
        ProfilerFiller mcProfiler = net.minecraft.util.profiling.Profiler.get();
        mcProfiler.push("translucent_sort");
        double d0 = camX - this.xTransparentOld;
        double d1 = camY - this.yTransparentOld;
        double d2 = camZ - this.zTransparentOld;
        if (d0 * d0 + d1 * d1 + d2 * d2 >= TRANSLUCENT_SORT_DIST_SQ) {
            this.xTransparentOld = camX;
            this.yTransparentOld = camY;
            this.zTransparentOld = camZ;
            int scheduled = 0;

            var sectionQueue = this.sectionGraph.getSectionQueue();
            for (int i = 0, n = sectionQueue.size(); i < n && scheduled < MAX_TRANSLUCENT_SORTS_PER_TRIGGER; i++) {
                RenderSection section = sectionQueue.get(i);
                if (section.resortTransparency(this.taskDispatcher, this.cameraPos)) {
                    ++scheduled;
                }
            }
        }

        mcProfiler.pop();
    }

    public void renderBlockEntities(PoseStack poseStack, LevelRenderState levelRenderState,
                                    SubmitNodeStorage submitNodeStorage,
                                    Long2ObjectMap<SortedSet<BlockDestructionProgress>> destructionProgress) {
        Profiler profiler = Profiler.getMainProfiler();
        profiler.pop();
        profiler.push("Block-entities");

        Vec3 vec3 = levelRenderState.cameraRenderState.pos;
        double camX = vec3.x();
        double camY = vec3.y();
        double camZ = vec3.z();

        final boolean hasDestruction = destructionProgress != null && !destructionProgress.isEmpty();
        var beSections = this.sectionGraph.getBlockEntitiesSections();
        for (int s = 0, secCount = beSections.size(); s < secCount; s++) {
            RenderSection renderSection = beSections.get(s);
            double sdx = (renderSection.xOffset + 8.0D) - camX;
            double sdy = (renderSection.yOffset + 8.0D) - camY;
            double sdz = (renderSection.zOffset + 8.0D) - camZ;
            if (sdx * sdx + sdy * sdy + sdz * sdz > SECTION_BE_MAX_DIST_SQ) {
                continue;
            }
            List<BlockEntity> list = renderSection.getCompiledSection().getBlockEntities();
            int listSize = list.size();
            if (listSize > 0) {
                for (int bi = 0; bi < listSize; bi++) {
                    BlockEntity blockEntity = list.get(bi);
                    ModelFeatureRenderer.CrumblingOverlay crumblingOverlay = null;
                    if (hasDestruction) {
                        BlockPos blockPos = blockEntity.getBlockPos();
                        SortedSet<BlockDestructionProgress> sortedSet = destructionProgress.get(blockPos.asLong());
                        if (sortedSet != null && !sortedSet.isEmpty()) {
                            poseStack.pushPose();
                            poseStack.translate(blockPos.getX() - camX, blockPos.getY() - camY, blockPos.getZ() - camZ);
                            crumblingOverlay = new ModelFeatureRenderer.CrumblingOverlay(sortedSet.last()
                                                                                                  .getProgress(), poseStack.last());
                            poseStack.popPose();
                        }
                    }

                    BlockEntityRenderState blockEntityRenderState = this.blockEntityRenderDispatcher.tryExtractRenderState(blockEntity, this.partialTick, crumblingOverlay);
                    if (blockEntityRenderState != null) {
                        levelRenderState.blockEntityRenderStates.add(blockEntityRenderState);
                    }
                }
            }
        }

        this.extractedGlobalBlockEntities.clear();

        Set<BlockEntity> levelGlobalBlockEntities = this.level.getGloballyRenderedBlockEntities();
        if (!levelGlobalBlockEntities.isEmpty()) {
            Iterator<BlockEntity> iterator = levelGlobalBlockEntities.iterator();
            while (iterator.hasNext()) {
                BlockEntity blockEntity2 = iterator.next();
                if (blockEntity2.isRemoved()) {
                    iterator.remove();
                } else if (this.extractedGlobalBlockEntities.add(blockEntity2)) {
                    BlockEntityRenderState blockEntityRenderState2 = this.blockEntityRenderDispatcher.tryExtractRenderState(blockEntity2, this.partialTick, null);
                    if (blockEntityRenderState2 != null) {
                        levelRenderState.blockEntityRenderStates.add(blockEntityRenderState2);
                    }
                }
            }
        }

        this.globalBlockEntitiesScratch.clear();
        synchronized (this.globalBlockEntities) {
            if (!this.globalBlockEntities.isEmpty()) {
                this.globalBlockEntities.forEach(this.collectGlobalBlockEntity);
            }
        }

        int sectionGlobalCount = this.globalBlockEntitiesScratch.size();
        if (sectionGlobalCount > 0) {
            boolean hasRemovedGlobal = false;
            for (int i = 0; i < sectionGlobalCount; i++) {
                BlockEntity blockEntity2 = this.globalBlockEntitiesScratch.get(i);
                if (blockEntity2.isRemoved()) {
                    hasRemovedGlobal = true;
                } else if (this.extractedGlobalBlockEntities.add(blockEntity2)) {
                    BlockEntityRenderState blockEntityRenderState2 = this.blockEntityRenderDispatcher.tryExtractRenderState(blockEntity2, this.partialTick, null);
                    if (blockEntityRenderState2 != null) {
                        levelRenderState.blockEntityRenderStates.add(blockEntityRenderState2);
                    }
                }
            }
            if (hasRemovedGlobal) {
                synchronized (this.globalBlockEntities) {
                    for (int i = 0; i < sectionGlobalCount; i++) {
                        BlockEntity blockEntity2 = this.globalBlockEntitiesScratch.get(i);
                        if (blockEntity2.isRemoved()) {
                            this.globalBlockEntities.remove(blockEntity2);
                        }
                    }
                }
            }
            this.globalBlockEntitiesScratch.clear();
        }

        this.extractedGlobalBlockEntities.clear();

        var renderStates = levelRenderState.blockEntityRenderStates;
        for (int i = 0, n = renderStates.size(); i < n; i++) {
            BlockEntityRenderState blockEntityRenderState = renderStates.get(i);
            BlockPos blockPos = blockEntityRenderState.blockPos;
            poseStack.pushPose();
            poseStack.translate(blockPos.getX() - camX, blockPos.getY() - camY, blockPos.getZ() - camZ);
            this.blockEntityRenderDispatcher.submit(blockEntityRenderState, poseStack, submitNodeStorage, levelRenderState.cameraRenderState);
            poseStack.popPose();
        }
    }

    public void resetSampler() {
        this.terrainSampler = 0L;
        this.cachedTerrainMaxLod = -1;
        this.cachedTerrainAnisotropy = false;
        this.cachedTerrainMaxAnisotropy = -1;
        this.cachedTerrainMipBiasBucket = 0;
    }

    public void setPartialTick(float partialTick) {
        this.partialTick = partialTick;
    }

    public void scheduleGraphUpdate() {
        this.graphNeedsUpdate = true;
    }

    public boolean graphNeedsUpdate() {
        return this.graphNeedsUpdate || (this.sectionGraph != null && this.sectionGraph.hasPendingRebuilds());
    }

    public int getVisibleSectionsCount() {
        return this.sectionGraph.getSectionQueue().size();
    }

    public void setSectionDirty(int x, int y, int z, boolean flag) {
        this.sectionGrid.setDirty(x, y, z, flag);

        this.renderRegionCache.remove(x, z);
    }

    private static boolean chunkAreaHasTranslucentDraws(ChunkArea chunkArea) {
        var queue = chunkArea.sectionQueue;
        int size = queue.size();
        if (size <= 0) {
            return false;
        }
        DrawBuffers drawBuffers = chunkArea.drawBuffers;
        if (drawBuffers.getAreaBuffer(TerrainRenderType.TRANSLUCENT) == null) {
            return false;
        }
        long basePtr = drawBuffers.getDrawParamsPtr();
        int rtOrd = TerrainRenderType.TRANSLUCENT.ordinal();
        int facing = DrawBuffers.UNDEFINED_FACING_IDX;
        for (int i = size - 1; i >= 0; i--) {
            RenderSection section = queue.get(i);
            long ptr = DrawParametersBuffer.getParamsPtr(basePtr, section.inAreaIndex, rtOrd, facing);
            if (DrawParametersBuffer.getIndexCount(ptr) > 0) {
                return true;
            }
        }
        return false;
    }

    public boolean hasTranslucentSections() {
        if (this.sectionGraph == null) {
            return false;
        }
        var areaQueue = this.sectionGraph.getChunkAreaQueue().queue();
        for (int i = areaQueue.size() - 1; i >= 0; i--) {
            if (chunkAreaHasTranslucentDraws(areaQueue.get(i))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Zero-allocation O(visible sections) check for whether any frustum-visible section with
     * translucent draws contains water (via exact compile-time {@link RenderSection#hasWater()}).
     */
    public boolean hasVisibleWaterSections() {
        if (this.sectionGraph == null) {
            return false;
        }
        var areaQueue = this.sectionGraph.getChunkAreaQueue().queue();
        final int rtOrd = TerrainRenderType.TRANSLUCENT.ordinal();
        final int facing = DrawBuffers.UNDEFINED_FACING_IDX;

        for (int a = areaQueue.size() - 1; a >= 0; a--) {
            ChunkArea chunkArea = areaQueue.get(a);
            var queue = chunkArea.sectionQueue;
            int size = queue.size();
            if (size <= 0) {
                continue;
            }
            DrawBuffers drawBuffers = chunkArea.drawBuffers;
            if (drawBuffers.getAreaBuffer(TerrainRenderType.TRANSLUCENT) == null) {
                continue;
            }
            long basePtr = drawBuffers.getDrawParamsPtr();
            for (int i = size - 1; i >= 0; i--) {
                RenderSection section = queue.get(i);
                if (!section.hasWater()) {
                    continue;
                }
                long ptr = DrawParametersBuffer.getParamsPtr(basePtr, section.inAreaIndex, rtOrd, facing);
                if (DrawParametersBuffer.getIndexCount(ptr) > 0) {
                    return true;
                }
            }
        }
        return false;
    }

    public void renderHybridTranslucentPass(
            GraphicsPipeline waterPipe,
            GraphicsPipeline noWaterPipe,
            GraphicsPipeline glassOnlyPipe,
            double camX, double camY, double camZ,
            Matrix4f modelView, Matrix4f projection
    ) {
        if (waterPipe == null || this.sectionGraph == null) {
            return;
        }
        this.sortTranslucentSections(camX, camY, camZ);
        VRenderSystem.applyMVP(modelView, projection);

        GraphicsPipeline resolvedNoWater = (noWaterPipe != null) ? noWaterPipe : waterPipe;
        GraphicsPipeline resolvedGlassOnly = (glassOnlyPipe != null) ? glassOnlyPipe : resolvedNoWater;

        final GraphicsPipeline[] pipes = this.translucentTierPipes;
        final UBO[] sectionUbos = this.translucentTierSectionUbos;
        final boolean[] uploadedUbos = this.translucentTierUploadedUbos;
        pipes[RenderSection.TRANSLUCENT_TIER_GLASS_ONLY] = resolvedGlassOnly;
        pipes[RenderSection.TRANSLUCENT_TIER_NO_WATER] = resolvedNoWater;
        pipes[RenderSection.TRANSLUCENT_TIER_WATER] = waterPipe;
        for (int t = 0; t < 3; t++) {
            UBO sd = pipes[t].getUBO(2);
            sd.setUseGlobalBuffer(false);
            sectionUbos[t] = sd;
            uploadedUbos[t] = false;
        }

        Renderer renderer = Renderer.getInstance();
        var cmd = Renderer.getCommandBuffer();
        IndexBuffer indexBuffer = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
        Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);

        long currentTimeMs = System.currentTimeMillis();
        float fadeTime = this.minecraft.options.chunkSectionFadeInTime().get().floatValue();
        int fadeTimeMs = (int) (fadeTime * 1000);
        float fadeTimeInv = fadeTime > 0 ? 1.0f / (fadeTime * 1000.0f) : 1.0f;

        final int currentFrame = Renderer.getCurrentFrame();
        final boolean indirectDraw = Initializer.CONFIG.indirectDraw
                && this.indirectBuffers != null
                && currentFrame < this.indirectBuffers.length;
        final IndirectBuffer indirectBuffer = indirectDraw ? this.indirectBuffers[currentFrame] : null;

        final int rtOrd = TerrainRenderType.TRANSLUCENT.ordinal();
        final int facing = DrawBuffers.UNDEFINED_FACING_IDX;
        var areaQueue = this.sectionGraph.getChunkAreaQueue().queue();
        GraphicsPipeline boundPipe = null;
        try {
            for (int i = areaQueue.size() - 1; i >= 0; i--) {
                ChunkArea chunkArea = areaQueue.get(i);
                if (!chunkAreaHasTranslucentDraws(chunkArea)) {
                    continue;
                }
                var queue = chunkArea.sectionQueue;
                int size = queue.size();
                DrawBuffers drawBuffers = chunkArea.drawBuffers;
                drawBuffers.bindTranslucentGeometryBuffers(cmd, currentTimeMs, fadeTimeMs, fadeTimeInv);

                long basePtr = drawBuffers.getDrawParamsPtr();
                GraphicsPipeline areaBoundPipe = null;
                int runDrawCount = 0;

                for (int s = size - 1; s >= 0; s--) {
                    RenderSection section = queue.get(s);
                    long paramPtr = DrawParametersBuffer.getParamsPtr(basePtr, section.inAreaIndex, rtOrd, facing);
                    if (DrawParametersBuffer.getIndexCount(paramPtr) <= 0) {
                        continue;
                    }
                    int tier = section.getTranslucentTier();
                    if (tier < 0 || tier > 2) {
                        tier = RenderSection.TRANSLUCENT_TIER_WATER;
                    }
                    GraphicsPipeline targetPipe = pipes[tier];
                    if (targetPipe != areaBoundPipe) {
                        if (runDrawCount > 0) {
                            DrawBuffers.flushTranslucentIndirectBatch(cmd, indirectBuffer, runDrawCount);
                            runDrawCount = 0;
                        }
                        if (boundPipe != targetPipe) {
                            renderer.bindGraphicsPipeline(targetPipe);
                            boundPipe = targetPipe;
                        }
                        drawBuffers.bindTranslucentAreaUniforms(cmd, targetPipe, sectionUbos[tier], camX, camY, camZ);
                        renderer.uploadAndBindUBOs(targetPipe);
                        if (!uploadedUbos[tier]) {
                            for (int k = 0; k < 3; k++) {
                                if (pipes[k] == targetPipe) {
                                    uploadedUbos[k] = true;
                                }
                            }
                            var targetUbos = targetPipe.getBuffers();
                            for (int u = 0, n = targetUbos.size(); u < n; u++) {
                                UBO ub = targetUbos.get(u);
                                if (ub.useGlobalBuffer()) {
                                    ub.setUpdate(false);
                                }
                            }
                        }
                        areaBoundPipe = targetPipe;
                    }
                    if (indirectDraw) {
                        runDrawCount = DrawBuffers.appendTranslucentIndirectCmd(runDrawCount, paramPtr);
                    } else {
                        DrawBuffers.drawTranslucentDirectCmd(cmd, paramPtr);
                    }
                }

                if (runDrawCount > 0) {
                    DrawBuffers.flushTranslucentIndirectBatch(cmd, indirectBuffer, runDrawCount);
                }
            }
        } finally {
            for (int t = 0; t < 3; t++) {
                if (uploadedUbos[t] && pipes[t] != null) {
                    var targetUbos = pipes[t].getBuffers();
                    for (int u = 0, n = targetUbos.size(); u < n; u++) {
                        UBO ub = targetUbos.get(u);
                        if (ub.useGlobalBuffer()) {
                            ub.setUpdate(true);
                        }
                    }
                }
                pipes[t] = null;
                sectionUbos[t] = null;
                uploadedUbos[t] = false;
            }
        }

        if (indirectDraw) {
            this.indirectBuffers[currentFrame].submitUploads();
        } else if (boundPipe != null) {
            VRenderSystem.setModelOffset(0, 0, 0);
            renderer.pushConstants(boundPipe);
        }
    }

    public SectionGrid getSectionGrid() {
        return this.sectionGrid;
    }

    public ChunkAreaManager getChunkAreaManager() {
        if (this.sectionGrid == null)
            return null;
        return this.sectionGrid.chunkAreaManager;
    }

    public TaskDispatcher getTaskDispatcher() {
        return taskDispatcher;
    }

    public short getLastFrame() {
        return this.sectionGraph.getLastFrame();
    }

    public int getRenderDistance() {
        return this.renderDistance;
    }

    public String getChunkStatistics() {
        if (this.sectionGraph == null) {
            return null;
        }

        return this.sectionGraph.getStatistics();
    }

    public void cleanUp() {
        if (indirectBuffers != null)
            Arrays.stream(indirectBuffers).forEach(Buffer::scheduleFree);
        DrawBuffers.cleanUpSharedSectionData();
    }

    public static WorldRenderer getInstance() {
        return INSTANCE;
    }

    public static ClientLevel getLevel() {
        return INSTANCE.level;
    }

    public static Vector3d getCameraPos() {
        return INSTANCE.cameraPos;
    }

}
