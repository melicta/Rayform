package net.vulkanmod.vulkan.hybrid;

import com.mojang.blaze3d.opengl.GlStateManager;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.texture.AbstractTexture;
import net.minecraft.client.renderer.texture.TextureAtlas;
import net.minecraft.client.renderer.texture.TextureManager;
import net.minecraft.util.Mth;
import net.vulkanmod.Initializer;
import net.vulkanmod.gl.VkGlFramebuffer;
import net.vulkanmod.render.chunk.ChunkArea;
import net.vulkanmod.render.chunk.ChunkAreaManager;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.buffer.DrawBuffers;
import net.vulkanmod.render.chunk.util.StaticQueue;
import net.vulkanmod.render.shader.PipelineConfigs;
import net.vulkanmod.render.shader.PipelineManager;
import net.vulkanmod.render.engine.VkGpuTexture;
import net.vulkanmod.render.vertex.CustomVertexFormat;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.RenderTargetKind;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.VRenderSystem;
import net.vulkanmod.vulkan.Vulkan;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.IndexBuffer;
import net.vulkanmod.vulkan.memory.buffer.IndirectBuffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.GraphicsPipeline;
import net.vulkanmod.vulkan.shader.PipelineConfig;
import net.vulkanmod.vulkan.shader.SpirvCompiler;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.UBO;
import net.vulkanmod.vulkan.texture.SamplerManager;
import net.vulkanmod.vulkan.texture.VTextureSelector;
import net.vulkanmod.vulkan.texture.VulkanImage;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.joml.Vector3f;
import org.joml.Vector3i;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.vulkan.KHRDynamicRendering;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkRect2D;
import org.lwjgl.vulkan.VkRenderingAttachmentInfo;
import org.lwjgl.vulkan.VkRenderingInfo;
import org.lwjgl.vulkan.VkViewport;

import java.util.Arrays;
import java.util.Set;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.VK10.*;
import static org.lwjgl.vulkan.KHRDynamicRendering.*;
import static org.lwjgl.vulkan.KHRSynchronization2.*;

/**
 * 2-cascade texel-snapped directional shadow map (4096^2 near D16_UNORM,
 * 2048^2 amortized far D16_UNORM, 1024^2 conditional colored).
 */
public class ShadowMap {

    public static final int FAR_RESOLUTION = 2048;
    public static final int COLORED_RESOLUTION = 1024;
    public static final float DISTANCE = HybridConfig.SHADOW_DISTANCE;
    public static final float FAR_DISTANCE = 256.0f;
    public static final float FAR_DISTANCE_EXTENDED = 512.0f;
    public static final int DEPTH_FORMAT = VK_FORMAT_D16_UNORM;
    public static final int COLORED_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
    private int resolution = HybridConfig.SHADOW_RESOLUTION;

    // Asymmetric light-space Z bounds: 192m toward +sunDirection catches mountains & cave roofs,
    // while 112m behind/below camera drops irrelevant far/underground sections and boosts D16 precision (4.6mm/ULP).
    private static final float SHADOW_Z_NEAR = -192.0f;
    private static final float SHADOW_Z_FAR = 112.0f;
    private static final float FAR_Z_NEAR = -320.0f;
    private static final float FAR_Z_FAR = 280.0f;
    private static final float SHADOW_SUN_STEP_COS = 0.9999968f; // cos(0.0025 rad) ~= 0.14 deg
    private static final float FAR_SUN_STEP_COS = 0.999985f; // cos(0.00548 rad) ~= 0.31 deg (~1.0 s)
    private static final int MAX_PROXIES = 512;
    private static final int PROXY_STRIDE_BYTES = 48; // 3 vec4 rows (row-major 3x4 OBB transform)

    private final Matrix4f shadowView = new Matrix4f();
    private final Matrix4f shadowProj = new Matrix4f();
    private final Matrix4f shadowVP = new Matrix4f();
    private final Matrix4f farShadowView = new Matrix4f();
    private final Matrix4f farShadowProj = new Matrix4f();
    private final Matrix4f farShadowVP = new Matrix4f();
    private final Vector3f sunDirection = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private final Vector3f shadowSunDir = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private final Vector3f lastFarShadowSunDir = new Vector3f(0.3f, 0.9f, 0.2f).normalize();
    private boolean shadowSunInitialized = false;
    private boolean farShadowSunInitialized = false;
    private boolean shadowSunStepped = true;
    private boolean shadowElevSignFlipped = false;
    private float prevShadowRawElevSign = 1.0f;
    private double anchorX, anchorY, anchorZ;
    private boolean hasAnchor = false;
    private double farCamX, farCamY, farCamZ;
    private final Vector3f farCamOffset = new Vector3f();
    private boolean farInitialized = false;
    private boolean farActive = false;
    private boolean farPendingCutoutPass = false;
    private int farFrameCounter = 0;
    private boolean farSunDirty = true;
    private boolean farElevSignDirty = false;
    private int lastFarRenderFrame = -90;
    private long farRenderedVoxelChangeGen = Long.MIN_VALUE;
    private long farLastSeenVoxelChangeGen = Long.MIN_VALUE;
    private int farVoxelStableFrames = 0;
    private SectionGrid farRenderedSectionGrid = null;
    private int farRenderedLevelMinY = Integer.MIN_VALUE;
    private int farRenderedRenderDistance = -1;
    private boolean farRenderedExtended = false;

    // Pre-allocated far-CSM visible section cache reused across intra-section frames
    // (backed by areaQueues / activeAreas; zero per-frame allocations).
    private boolean farCacheValid = false;
    private int farCacheCamSecX = Integer.MIN_VALUE;
    private int farCacheCamSecY = Integer.MIN_VALUE;
    private int farCacheCamSecZ = Integer.MIN_VALUE;
    private int farCacheLevelMinY = Integer.MIN_VALUE;
    private int farCacheRenderDistance = -1;
    private int farCacheGridWidth = -1;
    private int farCacheGridHeight = -1;
    private boolean farCacheExtended = false;
    private SectionGrid farCacheSectionGrid = null;
    private long farCacheVoxelChangeGen = Long.MIN_VALUE;

    // Static-frame Near CSM render skip tracking (RT:HYB only, where entities use RT rays)
    private boolean nearRenderedValid = false;
    private double nearRenderedCamX = Double.NaN;
    private double nearRenderedCamY = Double.NaN;
    private double nearRenderedCamZ = Double.NaN;
    private double nearRenderedAnchorX = Double.NaN;
    private double nearRenderedAnchorY = Double.NaN;
    private double nearRenderedAnchorZ = Double.NaN;
    private int nearRenderedResolution = -1;
    private SectionGrid nearRenderedSectionGrid = null;
    private int nearRenderedLevelMinY = Integer.MIN_VALUE;
    private int nearRenderedRenderDistance = -1;
    private boolean nearRenderedCollectColored = false;
    private long nearRenderedVoxelChangeGen = Long.MIN_VALUE;
    private final Vector3f sunColor = new Vector3f(1.0f, 0.95f, 0.88f);
    private float rawSunElevation = 0.9f;
    private float sunIntensity = 3.0f;
    private long lastMatrixUpdateNs = 0L;
    private CelestialState celestialState = new CelestialState();
    private FrameLightingContext frameContext;

    private VulkanImage depthImage;
    private VulkanImage farDepthImage;
    private VulkanImage coloredShadowImage;
    private long shadowSampler;
    private long atlasCutoutSampler;
    private GraphicsPipeline shadowPipeline;
    private GraphicsPipeline shadowSolidPipeline;
    private GraphicsPipeline shadowProxyPipeline;
    private StorageBufferDescriptor proxyBufferDesc;
    private StorageBuffer[] proxyBuffers;
    private GraphicsPipeline coloredShadowPipeline;
    private IndirectBuffer[] indirectBuffers;
    private IndirectBuffer[] farIndirectBuffers;

    private StaticQueue<RenderSection>[] areaQueues = new StaticQueue[0];
    private StaticQueue<RenderSection>[] coloredAreaQueues = new StaticQueue[0];
    private ChunkArea[] activeAreas = new ChunkArea[256];
    private int activeAreaCount = 0;

    // Pre-allocated near-CSM visible section cache reused across intra-section static frames
    // (zero per-frame allocations; kept separate from far-cascade scratch queues).
    private StaticQueue<RenderSection>[] nearAreaQueues = new StaticQueue[0];
    private StaticQueue<RenderSection>[] nearColoredAreaQueues = new StaticQueue[0];
    private ChunkArea[] nearActiveAreas = new ChunkArea[256];
    private int nearActiveAreaCount = 0;
    private boolean nearCacheValid = false;
    private boolean nearCacheHasColoredGlass = false;
    private boolean nearCacheCollectColored = false;
    private int nearCacheCamSecX = Integer.MIN_VALUE;
    private int nearCacheCamSecY = Integer.MIN_VALUE;
    private int nearCacheCamSecZ = Integer.MIN_VALUE;
    private int nearCacheLevelMinY = Integer.MIN_VALUE;
    private int nearCacheRenderDistance = -1;
    private int nearCacheGridWidth = -1;
    private int nearCacheGridHeight = -1;
    private SectionGrid nearCacheSectionGrid = null;
    private long nearCacheVoxelChangeGen = Long.MIN_VALUE;

    private boolean hasColoredGlassInRange = false;
    private boolean prevHasColoredGlass = false;
    private boolean coloredClearedOnce = false;
    private boolean skyLightActive = true;
    private boolean clearedForNoSky = false;
    private boolean bakedSkipFar = false;
    private boolean bakedSkipColored = false;
    private boolean bakedSkipNear = false;
    private int lastProxyCount = 0;
    private long lastProxyDataPtr = 0L;

    public void init() {
        this.resolution = Math.clamp(HybridConfig.resolveEffectiveShadowResolution(), 1024, 8192);
        boolean skipNear = HybridConfig.skipNearShadowMap();
        boolean skipFar = HybridConfig.skipFarShadowMap();
        boolean skipColored = HybridConfig.skipColoredShadowMap();

        this.shadowSampler = SamplerManager.getSampler(true, false, 0, false, 0);
        this.atlasCutoutSampler = SamplerManager.getSampler(false, false, 0, false, 0);

        this.depthImage = createNearDepthImage(skipNear);
        this.farDepthImage = skipFar ? null : createFarDepthImage();

        PipelineConfig config = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_terrain")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "shadow_terrain")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB1)
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .build();

        this.shadowPipeline = PipelineManager.createHybridPipeline(
                "shadow_terrain",
                "hybrid",
                config,
                PipelineManager.getTerrainVertexFormat(),
                new int[0],
                DEPTH_FORMAT
        );

        // Depth-only opaque shadow pipeline (no fragment shader / no discard -> hardware fast-Z & Early-Z).
        PipelineConfig solidConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_terrain_solid")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .build();

        this.shadowSolidPipeline = PipelineManager.createHybridPipeline(
                "shadow_terrain_solid",
                "hybrid",
                solidConfig,
                PipelineManager.getTerrainVertexFormat(),
                new int[0],
                DEPTH_FORMAT
        );

        // Depth-only instanced entity / block-entity proxy shadow pipeline.
        this.proxyBufferDesc = new StorageBufferDescriptor(1, "ShadowProxiesBuf", VK_SHADER_STAGE_VERTEX_BIT);
        PipelineConfig proxyConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_proxy")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .build();

        this.shadowProxyPipeline = PipelineManager.createHybridPipeline(
                "shadow_proxy",
                "hybrid",
                proxyConfig,
                CustomVertexFormat.NONE,
                new int[0],
                DEPTH_FORMAT,
                this.proxyBufferDesc
        );

        this.coloredShadowImage = createColoredShadowImage(skipColored);
        this.bakedSkipNear = skipNear;
        this.bakedSkipFar = skipFar;
        this.bakedSkipColored = skipColored;

        PipelineConfig coloredConfig = PipelineConfig.builder()
                .withShader(SpirvCompiler.ShaderKind.VERTEX_SHADER, "shadow_colored")
                .withShader(SpirvCompiler.ShaderKind.FRAGMENT_SHADER, "shadow_colored")
                .addUB(PipelineConfig.UB.builder(0, VK_SHADER_STAGE_VERTEX_BIT)
                        .addUniform("mat4", "ShadowVP")
                        .build())
                .addUB(PipelineConfigs.TERRAIN_UB2)
                .setPushConstants(PipelineConfigs.TERRAIN_PC)
                .addImageDescriptor(3, "sampler2D", "Sampler0", 0)
                .addImageDescriptor(4, "sampler2D", "OpaqueShadowMap", 1)
                .build();

        this.coloredShadowPipeline = PipelineManager.createHybridPipeline(
                "shadow_colored",
                "hybrid",
                coloredConfig,
                PipelineManager.getTerrainVertexFormat(),
                new int[]{COLORED_FORMAT},
                0
        );
    }

    public void render(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        render(level, camX, camY, camZ, partialTick, false, null);
    }

    public void render(
            ClientLevel level,
            double camX, double camY, double camZ,
            float partialTick,
            boolean rtActive,
            EntityPartProxyCollector proxyCollector
    ) {
        if (!Renderer.isRecording()) {
            return;
        }
        if (this.depthImage == null || this.shadowPipeline == null) {
            return;
        }

        boolean hasSkyLight = (level != null && EnvironmentState.getDimensionMode(level) == EnvironmentState.DIM_OVERWORLD);
        this.skyLightActive = hasSkyLight;
        if (!hasSkyLight) {
            this.celestialState.setNoSky();
            this.sunColor.set(0.0f, 0.0f, 0.0f);
            this.sunIntensity = 0.0f;
            this.rawSunElevation = -1.0f;
            this.hasColoredGlassInRange = false;
            this.farActive = false;
            this.lastProxyCount = 0;
            this.lastProxyDataPtr = 0L;
            clearNearCache();
            clearFarCache();
            invalidateNearRendered();
            this.farInitialized = false;
            this.farShadowSunInitialized = false;
            this.farSunDirty = true;
            clearShadowImagesIfNeeded(!this.clearedForNoSky);
            this.clearedForNoSky = true;
            return;
        }
        this.clearedForNoSky = false;

        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        SectionGrid sectionGrid = worldRenderer.getSectionGrid();
        if (sectionGrid == null) {
            this.farActive = false;
            clearShadowImagesIfNeeded(false);
            return;
        }

        int levelMinY = level.getMinY();
        updateShadowMatrix(level, camX, camY, camZ, partialTick);
        if ((this.bakedSkipNear && this.bakedSkipFar) || this.sunIntensity <= 0.001f) {
            this.farActive = false;
            this.hasColoredGlassInRange = false;
            this.prevHasColoredGlass = false;
            this.farCamOffset.zero();
            this.lastProxyCount = 0;
            this.lastProxyDataPtr = 0L;
            if (this.sunIntensity <= 0.001f) {
                this.farInitialized = false;
                this.farShadowSunInitialized = false;
                this.farSunDirty = true;
                clearFarCache();
                invalidateNearRendered();
            }
            clearShadowImagesIfNeeded(false);
            return;
        }

        if (this.bakedSkipFar) {
            this.farActive = false;
            this.farCamOffset.zero();
        } else {
            this.farCamOffset.set((float) (camX - this.farCamX), (float) (camY - this.farCamY), (float) (camZ - this.farCamZ));
        }
        if (this.bakedSkipColored) {
            this.hasColoredGlassInRange = false;
        }

        int camSecX = Mth.floor(camX) >> 4;
        int camSecY = Mth.floor(camY) >> 4;
        int camSecZ = Mth.floor(camZ) >> 4;
        int curRenderDist = worldRenderer.getRenderDistance();
        long curVoxelChangeGen = VoxelSectionData.getVoxelChangeGeneration();
        if (curVoxelChangeGen == this.farLastSeenVoxelChangeGen) {
            if (this.farVoxelStableFrames < 32) {
                this.farVoxelStableFrames++;
            }
        } else {
            this.farLastSeenVoxelChangeGen = curVoxelChangeGen;
            this.farVoxelStableFrames = 0;
        }
        boolean rtConeSun = rtActive && HybridConfig.isRtConeSunActive();
        boolean extendedFar = rtActive && (HybridConfig.FAR_SHADOWS_IN_RT || rtConeSun);
        Minecraft mc = Minecraft.getInstance();
        int effectiveRenderDist = (curRenderDist > 0)
                ? curRenderDist
                : ((mc != null && mc.options != null) ? mc.options.getEffectiveRenderDistance() : 16);
        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        int effectiveRtRadius = (hwr != null && hwr.getRtAccelerationManager() != null)
                ? hwr.getRtAccelerationManager().getEffectiveRtRadius()
                : HybridConfig.RT_RADIUS_CHUNKS;
        boolean farCoveredByRt = rtActive
                && this.bakedSkipNear
                && HybridConfig.isFarShadowCoveredByRt(effectiveRenderDist, effectiveRtRadius);

        if (!this.farShadowSunInitialized
                || this.sunDirection.dot(this.lastFarShadowSunDir) < FAR_SUN_STEP_COS) {
            this.farSunDirty = true;
        }
        if (this.shadowElevSignFlipped) {
            this.farElevSignDirty = true;
        }

        boolean clearFarForCoverageSkip = false;
        boolean refreshFar;
        boolean runFarCutoutPass = false;
        if (farCoveredByRt) {
            if (this.farActive) {
                clearFarForCoverageSkip = true;
            }
            this.farActive = false;
            this.farCamOffset.zero();
            this.farInitialized = false;
            this.farPendingCutoutPass = false;
            this.farShadowSunInitialized = false;
            this.farSunDirty = true;
            refreshFar = false;
        } else {
            float farCamMoveSq = this.farCamOffset.lengthSquared();
            boolean farMandatory = !this.farInitialized
                    || this.farElevSignDirty
                    || (this.farDepthImage != null && this.farDepthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED)
                    || this.farRenderedSectionGrid != sectionGrid
                    || this.farRenderedLevelMinY != levelMinY
                    || this.farRenderedRenderDistance != curRenderDist
                    || this.farRenderedExtended != extendedFar
                    || farCamMoveSq > 4096.0f;
            boolean canFinishSplitCutout = this.farPendingCutoutPass
                    && !farMandatory
                    && rtActive
                    && !this.bakedSkipFar
                    && this.farDepthImage != null
                    && this.farDepthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                    && this.farCacheValid
                    && this.farCacheSectionGrid == sectionGrid
                    && this.farCacheLevelMinY == levelMinY
                    && this.farCacheRenderDistance == curRenderDist
                    && this.farCacheExtended == extendedFar
                    && !TerrainRenderType.useCompactOpaqueLayer();
            if (canFinishSplitCutout) {
                runFarCutoutPass = true;
                refreshFar = false;
            } else {
                this.farPendingCutoutPass = false;
                boolean farOnlyRtSun = rtConeSun || (rtActive && this.bakedSkipNear);
                float farCamMoveThresholdSq = farOnlyRtSun ? 576.0f : 64.0f; // 24m in RT Cone-Sun vs 8m in legacy CSM
                boolean farVoxelDirty = curVoxelChangeGen != this.farRenderedVoxelChangeGen
                        && (!farOnlyRtSun || this.farVoxelStableFrames >= 16);
                boolean farDirty = this.farSunDirty
                        || farCamMoveSq > farCamMoveThresholdSq
                        || farVoxelDirty;
                int farCooldownFrames = farOnlyRtSun
                        ? (farCamMoveSq > 256.0f ? 12 : 30)
                        : 4;
                boolean farCooldownReady = (this.farFrameCounter - this.lastFarRenderFrame) >= farCooldownFrames;
                refreshFar = !this.bakedSkipFar
                        && this.farDepthImage != null
                        && (farMandatory || (farDirty && farCooldownReady));
            }
        }
        this.farFrameCounter++;

        // Idle frame with Near CSM skipped and no Far CSM refresh/split pass: skip profiler bracket cleanly (0.00 ms).
        if (!refreshFar && !runFarCutoutPass && this.bakedSkipNear) {
            invalidateNearRendered();
            this.lastProxyCount = 0;
            this.lastProxyDataPtr = 0L;
            this.hasColoredGlassInRange = false;
            this.prevHasColoredGlass = false;
            clearShadowImagesIfNeeded(false, clearFarForCoverageSkip);
            return;
        }

        Renderer renderer = Renderer.getInstance();
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        int frameIndex = Renderer.getCurrentFrame();

        renderer.endRenderPass(cmd);
        renderer.setActiveTargetSignature(RenderTargetKind.SHADOW_MAP);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);
        Renderer.pushDebugSection("Hybrid_ShadowMap");
        try {
            // Cascade 1 (Far, dirty-gated 2048^2 with >=4f cooldown during movement; up to +-256m in CSM,
            // up to +-512m when optional RT Far CSM is enabled). In hybrid RT mode, periodic refreshes
            // split SOLID (Frame N, LOAD_OP_CLEAR) and CUTOUT (Frame N+1, LOAD_OP_LOAD) across 2 frames.
            if (refreshFar) {
                boolean wasFarInitialized = this.farInitialized;
                float maxFarDist = extendedFar ? FAR_DISTANCE_EXTENDED : FAR_DISTANCE;
                float minFarDist = extendedFar ? FAR_DISTANCE : 96.0f;
                float renderDistBlocks = (mc != null && mc.options != null)
                        ? mc.options.getEffectiveRenderDistance() * 16.0f
                        : maxFarDist;
                float farDist = Math.clamp(renderDistBlocks, minFarDist, maxFarDist);
                float farZNear = -Math.max(-FAR_Z_NEAR, farDist + 64.0f);
                float farZFar = Math.max(FAR_Z_FAR, farDist + 32.0f);
                buildSnappedOrthoMatrix(this.shadowSunDir, camX, camY, camZ, farDist, FAR_RESOLUTION, farZNear, farZFar,
                        this.farShadowView, this.farShadowProj, this.farShadowVP);
                this.farCamX = camX;
                this.farCamY = camY;
                this.farCamZ = camZ;
                this.farCamOffset.zero();
                this.farInitialized = true;
                this.farActive = true;

                boolean farCacheHit = this.farCacheValid
                        && !this.farSunDirty
                        && sectionGrid == this.farCacheSectionGrid
                        && camSecX == this.farCacheCamSecX
                        && camSecY == this.farCacheCamSecY
                        && camSecZ == this.farCacheCamSecZ
                        && levelMinY == this.farCacheLevelMinY
                        && curRenderDist == this.farCacheRenderDistance
                        && sectionGrid.getGridWidth() == this.farCacheGridWidth
                        && sectionGrid.getGridHeight() == this.farCacheGridHeight
                        && extendedFar == this.farCacheExtended
                        && curVoxelChangeGen == this.farCacheVoxelChangeGen;
                if (!farCacheHit) {
                    clearFarCache();
                    double refCamX = (camSecX << 4) + 8.0;
                    double refCamY = (camSecY << 4) + 8.0;
                    double refCamZ = (camSecZ << 4) + 8.0;
                    gatherVisibleSectionsForFrustum(sectionGrid, levelMinY, refCamX, refCamY, refCamZ,
                            farDist, farZNear, farZFar, this.farShadowView, this.farShadowVP, false,
                            false, 0.0f, 0.0f, 0.0f, false, 16.0f);
                    this.farCacheSectionGrid = sectionGrid;
                    this.farCacheCamSecX = camSecX;
                    this.farCacheCamSecY = camSecY;
                    this.farCacheCamSecZ = camSecZ;
                    this.farCacheLevelMinY = levelMinY;
                    this.farCacheRenderDistance = curRenderDist;
                    this.farCacheGridWidth = sectionGrid.getGridWidth();
                    this.farCacheGridHeight = sectionGrid.getGridHeight();
                    this.farCacheExtended = extendedFar;
                    this.farCacheVoxelChangeGen = curVoxelChangeGen;
                    this.farCacheValid = true;
                }
                boolean splitFarAcrossTwoFrames = rtActive
                        && wasFarInitialized
                        && !TerrainRenderType.useCompactOpaqueLayer();
                TerrainRenderType farPassLayer = splitFarAcrossTwoFrames ? TerrainRenderType.SOLID : null;

                this.farShadowVP.getToAddress(HybridUniformBank.getShadowVP().ptr);
                try (MemoryStack stack = stackPush()) {
                    boolean prevDyn = renderer.isDynamicRenderingActive();
                    beginDepthDynamicRendering(cmd, stack, this.farDepthImage, this.farDepthImage.width, true);
                    try {
                        drawShadowGeometry(renderer, cmd, camX, camY, camZ, getFarIndirectBuffer(frameIndex),
                                this.activeAreas, this.activeAreaCount, this.areaQueues, farPassLayer);
                    } finally {
                        try {
                            vkCmdEndRenderingKHR(cmd);
                        } finally {
                            renderer.setDynamicRenderingActive(prevDyn);
                        }
                    }
                    transitionDepthToShaderRead(cmd, stack, this.farDepthImage);
                }
                this.farPendingCutoutPass = splitFarAcrossTwoFrames;
                this.lastFarShadowSunDir.set(this.shadowSunDir);
                this.farShadowSunInitialized = true;
                this.farSunDirty = false;
                this.farElevSignDirty = false;
                this.lastFarRenderFrame = this.farFrameCounter - 1;
                this.farRenderedVoxelChangeGen = curVoxelChangeGen;
                this.farRenderedSectionGrid = sectionGrid;
                this.farRenderedLevelMinY = levelMinY;
                this.farRenderedRenderDistance = curRenderDist;
                this.farRenderedExtended = extendedFar;
                this.shadowVP.getToAddress(HybridUniformBank.getShadowVP().ptr);
            } else if (runFarCutoutPass) {
                // Pass 2 of 2-frame split Far CSM: preserve SOLID depth via LOAD_OP_LOAD + Sync2
                // SHADER_READ_ONLY_OPTIMAL -> DEPTH_STENCIL_ATTACHMENT_OPTIMAL barrier, then rasterize CUTOUT.
                this.farShadowVP.getToAddress(HybridUniformBank.getShadowVP().ptr);
                try (MemoryStack stack = stackPush()) {
                    boolean prevDyn = renderer.isDynamicRenderingActive();
                    beginDepthDynamicRendering(cmd, stack, this.farDepthImage, this.farDepthImage.width, false);
                    try {
                        drawShadowGeometry(renderer, cmd, this.farCamX, this.farCamY, this.farCamZ,
                                getFarIndirectBuffer(frameIndex),
                                this.activeAreas, this.activeAreaCount, this.areaQueues, TerrainRenderType.CUTOUT);
                    } finally {
                        try {
                            vkCmdEndRenderingKHR(cmd);
                        } finally {
                            renderer.setDynamicRenderingActive(prevDyn);
                        }
                    }
                    transitionDepthToShaderRead(cmd, stack, this.farDepthImage);
                }
                this.farPendingCutoutPass = false;
                this.shadowVP.getToAddress(HybridUniformBank.getShadowVP().ptr);
            }

            if (this.bakedSkipNear) {
                invalidateNearRendered();
                this.lastProxyCount = 0;
                this.lastProxyDataPtr = 0L;
                this.hasColoredGlassInRange = false;
                this.prevHasColoredGlass = false;
                try (MemoryStack stack = stackPush()) {
                    if (this.depthImage != null && this.depthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED) {
                        boolean prevDyn = renderer.isDynamicRenderingActive();
                        beginDepthDynamicRendering(cmd, stack, this.depthImage, this.depthImage.width);
                        try {
                            // Clear-only pass for 1x1 dummy near depth image in RT FULL + Far CSM mode
                        } finally {
                            try {
                                vkCmdEndRenderingKHR(cmd);
                            } finally {
                                renderer.setDynamicRenderingActive(prevDyn);
                            }
                        }
                        transitionDepthToShaderRead(cmd, stack, this.depthImage);
                    }
                    if (this.coloredShadowImage != null
                            && (!this.coloredClearedOnce || this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED)) {
                        boolean prevDyn = renderer.isDynamicRenderingActive();
                        beginColoredDynamicRendering(cmd, stack);
                        try {
                            // Clear-only pass for 1x1 dummy colored image
                        } finally {
                            try {
                                vkCmdEndRenderingKHR(cmd);
                            } finally {
                                renderer.setDynamicRenderingActive(prevDyn);
                            }
                        }
                        transitionColoredToShaderRead(cmd, stack);
                        this.coloredClearedOnce = true;
                    }
                }
            } else {
                // Cascade 0 (Near, 2048^2/4096^2, +-64m; skipped on stationary RT:HYB frames when bit-identical)
                // Keep cullBehindCamera = false because irc_update.comp, diffuse_gi_dda.comp, and
                // rt_specular_half.comp sample Near CSM behind the camera for secondary GI/reflection shadows.
                // When RT is active, skip entity proxy draws into Near CSM because direct_lighting.comp
                // traces hardware RT_MASK_ENTITY sun rays against 0-lag post-GBUFFER articulated OBBs.
                boolean collectColored = !this.bakedSkipColored;
                boolean nearCacheHit = this.nearCacheValid
                        && !this.shadowSunStepped
                        && sectionGrid == this.nearCacheSectionGrid
                        && camSecX == this.nearCacheCamSecX
                        && camSecY == this.nearCacheCamSecY
                        && camSecZ == this.nearCacheCamSecZ
                        && levelMinY == this.nearCacheLevelMinY
                        && curRenderDist == this.nearCacheRenderDistance
                        && sectionGrid.getGridWidth() == this.nearCacheGridWidth
                        && sectionGrid.getGridHeight() == this.nearCacheGridHeight
                        && collectColored == this.nearCacheCollectColored
                        && curVoxelChangeGen == this.nearCacheVoxelChangeGen;
                if (nearCacheHit) {
                    this.hasColoredGlassInRange = this.nearCacheHasColoredGlass;
                } else {
                    clearNearCache();
                    // Cull around section center with +/-16m margin so camera movement anywhere inside
                    // (camSecX, camSecY, camSecZ) plus worst-case actualCam->refCam offset never pops border casters.
                    double refCamX = (camSecX << 4) + 8.0;
                    double refCamY = (camSecY << 4) + 8.0;
                    double refCamZ = (camSecZ << 4) + 8.0;
                    gatherVisibleSectionsForFrustum(sectionGrid, levelMinY, refCamX, refCamY, refCamZ,
                            DISTANCE, SHADOW_Z_NEAR, SHADOW_Z_FAR, this.shadowView, this.shadowVP, collectColored,
                            false, 0.0f, 0.0f, 0.0f, true, 16.0f);
                    this.nearCacheSectionGrid = sectionGrid;
                    this.nearCacheCamSecX = camSecX;
                    this.nearCacheCamSecY = camSecY;
                    this.nearCacheCamSecZ = camSecZ;
                    this.nearCacheLevelMinY = levelMinY;
                    this.nearCacheRenderDistance = curRenderDist;
                    this.nearCacheGridWidth = sectionGrid.getGridWidth();
                    this.nearCacheGridHeight = sectionGrid.getGridHeight();
                    this.nearCacheCollectColored = collectColored;
                    this.nearCacheVoxelChangeGen = curVoxelChangeGen;
                    this.nearCacheHasColoredGlass = this.hasColoredGlassInRange;
                    this.nearCacheValid = true;
                }

                if (this.bakedSkipColored) {
                    this.hasColoredGlassInRange = false;
                }
                boolean hasColoredShadowChange = !this.coloredClearedOnce
                        || (this.coloredShadowImage != null
                            && this.coloredShadowImage.getCurrentLayout() != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                        || (!this.bakedSkipColored && (this.hasColoredGlassInRange != this.prevHasColoredGlass));
                boolean canSkipNearRender = rtActive
                        && this.nearRenderedValid
                        && nearCacheHit
                        && !this.shadowSunStepped
                        && this.depthImage != null
                        && this.depthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                        && camX == this.nearRenderedCamX
                        && camY == this.nearRenderedCamY
                        && camZ == this.nearRenderedCamZ
                        && this.anchorX == this.nearRenderedAnchorX
                        && this.anchorY == this.nearRenderedAnchorY
                        && this.anchorZ == this.nearRenderedAnchorZ
                        && this.resolution == this.nearRenderedResolution
                        && sectionGrid == this.nearRenderedSectionGrid
                        && levelMinY == this.nearRenderedLevelMinY
                        && curRenderDist == this.nearRenderedRenderDistance
                        && collectColored == this.nearRenderedCollectColored
                        && curVoxelChangeGen == this.nearRenderedVoxelChangeGen
                        && !hasColoredShadowChange;

                if (canSkipNearRender) {
                    this.lastProxyCount = 0;
                    this.lastProxyDataPtr = 0L;
                } else {
                    int proxyCount = 0;
                    if (!rtActive && proxyCollector != null) {
                        StorageBuffer proxyBuf = getProxyBuffer(frameIndex);
                        if (proxyBuf != null) {
                            proxyCount = proxyCollector.writeCsmProxies(
                                    this.shadowVP, camX, camY, camZ, proxyBuf.getDataPtr(), MAX_PROXIES);
                        }
                    }
                    StorageBuffer lastProxyBuf = (proxyCount > 0) ? getProxyBuffer(frameIndex) : null;
                    this.lastProxyCount = (lastProxyBuf != null) ? proxyCount : 0;
                    this.lastProxyDataPtr = (lastProxyBuf != null) ? lastProxyBuf.getDataPtr() : 0L;

                    try (MemoryStack stack = stackPush()) {
                        boolean prevDyn = renderer.isDynamicRenderingActive();
                        beginDepthDynamicRendering(cmd, stack, this.depthImage, this.depthImage.width);
                        try {
                            drawShadowGeometry(renderer, cmd, camX, camY, camZ, getIndirectBuffer(frameIndex),
                                    this.nearActiveAreas, this.nearActiveAreaCount, this.nearAreaQueues);
                            if (!rtActive && proxyCount > 0) {
                                drawShadowProxies(renderer, cmd, frameIndex, proxyCount);
                            }
                        } finally {
                            try {
                                vkCmdEndRenderingKHR(cmd);
                            } finally {
                                renderer.setDynamicRenderingActive(prevDyn);
                            }
                        }
                        transitionDepthToShaderRead(cmd, stack, this.depthImage);

                        boolean needColoredClear = this.bakedSkipColored
                                ? (!this.coloredClearedOnce
                                    || (this.coloredShadowImage != null && this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED))
                                : (this.hasColoredGlassInRange
                                    || this.prevHasColoredGlass
                                    || !this.coloredClearedOnce
                                    || (this.coloredShadowImage != null && this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED));
                        if (needColoredClear && this.coloredShadowImage != null) {
                            prevDyn = renderer.isDynamicRenderingActive();
                            beginColoredDynamicRendering(cmd, stack);
                            try {
                                if (!this.bakedSkipColored && this.hasColoredGlassInRange) {
                                    drawColoredShadowGeometry(renderer, cmd, camX, camY, camZ,
                                            this.nearActiveAreas, this.nearActiveAreaCount, this.nearColoredAreaQueues);
                                }
                            } finally {
                                try {
                                    vkCmdEndRenderingKHR(cmd);
                                } finally {
                                    renderer.setDynamicRenderingActive(prevDyn);
                                }
                            }
                            transitionColoredToShaderRead(cmd, stack);
                            this.coloredClearedOnce = true;
                        }
                        this.prevHasColoredGlass = !this.bakedSkipColored && this.hasColoredGlassInRange;
                    }

                    this.nearRenderedCamX = camX;
                    this.nearRenderedCamY = camY;
                    this.nearRenderedCamZ = camZ;
                    this.nearRenderedAnchorX = this.anchorX;
                    this.nearRenderedAnchorY = this.anchorY;
                    this.nearRenderedAnchorZ = this.anchorZ;
                    this.nearRenderedResolution = this.resolution;
                    this.nearRenderedSectionGrid = sectionGrid;
                    this.nearRenderedLevelMinY = levelMinY;
                    this.nearRenderedRenderDistance = curRenderDist;
                    this.nearRenderedCollectColored = collectColored;
                    this.nearRenderedVoxelChangeGen = curVoxelChangeGen;
                    this.nearRenderedValid = true;
                }
            }
        } finally {
            Renderer.popDebugSection();
            GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.SHADOW_MAP);
            renderer.setActiveTargetSignature(RenderTargetKind.SWAPCHAIN);
        }
    }

    public void resetTracking() {
        this.celestialState.reset();
        this.lastMatrixUpdateNs = 0L;
        this.shadowSunInitialized = false;
        this.farShadowSunInitialized = false;
        this.shadowSunStepped = true;
        this.shadowElevSignFlipped = false;
        this.hasAnchor = false;
        this.farInitialized = false;
        this.farActive = false;
        this.farPendingCutoutPass = false;
        this.farFrameCounter = 0;
        this.farSunDirty = true;
        this.farElevSignDirty = false;
        this.lastFarRenderFrame = -90;
        this.farRenderedVoxelChangeGen = Long.MIN_VALUE;
        this.farLastSeenVoxelChangeGen = Long.MIN_VALUE;
        this.farVoxelStableFrames = 0;
        this.farRenderedSectionGrid = null;
        this.farRenderedLevelMinY = Integer.MIN_VALUE;
        this.farRenderedRenderDistance = -1;
        this.farRenderedExtended = false;
        this.farCamOffset.zero();
        this.coloredClearedOnce = false;
        this.prevHasColoredGlass = false;
        this.hasColoredGlassInRange = false;
        this.skyLightActive = true;
        this.clearedForNoSky = false;
        this.lastProxyCount = 0;
        this.lastProxyDataPtr = 0L;
        clearNearCache();
        clearFarCache();
        invalidateNearRendered();
    }

    private void clearShadowImagesIfNeeded(boolean forceDepthClear) {
        clearShadowImagesIfNeeded(forceDepthClear, forceDepthClear);
    }

    private void clearShadowImagesIfNeeded(boolean forceNearDepthClear, boolean forceFarDepthClear) {
        boolean needDepthClear = this.depthImage != null
                && (forceNearDepthClear || this.depthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        boolean needFarDepthClear = this.farDepthImage != null
                && (forceFarDepthClear || this.farDepthImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        boolean needColorClear = this.coloredShadowImage != null
                && (!this.coloredClearedOnce || this.coloredShadowImage.getCurrentLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        if (!needDepthClear && !needFarDepthClear && !needColorClear) {
            return;
        }
        Renderer renderer = Renderer.getInstance();
        VkCommandBuffer cmd = Renderer.getCommandBuffer();
        renderer.endRenderPass(cmd);
        renderer.setActiveTargetSignature(RenderTargetKind.SHADOW_MAP);
        try (MemoryStack stack = stackPush()) {
            if (needDepthClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginDepthDynamicRendering(cmd, stack, this.depthImage, this.depthImage.width);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionDepthToShaderRead(cmd, stack, this.depthImage);
            }
            if (needFarDepthClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginDepthDynamicRendering(cmd, stack, this.farDepthImage, this.farDepthImage.width);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionDepthToShaderRead(cmd, stack, this.farDepthImage);
            }
            if (needColorClear) {
                boolean prevDyn = renderer.isDynamicRenderingActive();
                beginColoredDynamicRendering(cmd, stack);
                try {
                    // Clear-only pass
                } finally {
                    try {
                        vkCmdEndRenderingKHR(cmd);
                    } finally {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
                transitionColoredToShaderRead(cmd, stack);
                this.coloredClearedOnce = true;
                this.prevHasColoredGlass = false;
            }
        }
        renderer.setActiveTargetSignature(RenderTargetKind.SWAPCHAIN);
    }

    private void updateShadowMatrix(ClientLevel level, double camX, double camY, double camZ, float partialTick) {
        long nowNs = System.nanoTime();
        double dtSec = this.lastMatrixUpdateNs != 0L
                ? Math.clamp((nowNs - this.lastMatrixUpdateNs) * 1.0e-9, 0.001, 0.5)
                : 0.0;
        this.lastMatrixUpdateNs = nowNs;

        boolean paused = Minecraft.getInstance().isPaused();
        float rainLevel = this.frameContext != null
                ? this.frameContext.rainLevel
                : EnvironmentState.getRainLevel(level, EnvironmentState.DIM_OVERWORLD, partialTick);
        float thunderLevel = this.frameContext != null
                ? this.frameContext.thunderLevel
                : EnvironmentState.getThunderLevel(level, EnvironmentState.DIM_OVERWORLD, partialTick);
        float weatherHumidity = this.frameContext != null
                ? this.frameContext.weatherHumidity
                : 0.5f;
        int effectiveMoonPhase = (HybridConfig.TEST_MOON_PHASE >= 0)
                ? HybridConfig.TEST_MOON_PHASE
                : HybridBenchmarkHelper.getActiveSceneMoonPhase();
        this.celestialState.update(
                level, dtSec, paused, rainLevel, thunderLevel,
                HybridConfig.SUN_ANGULAR_SCALE, effectiveMoonPhase, weatherHumidity);

        // ShadowMap uses clamped shadowLightDir (y >= 0.14) and active spectral color/intensity
        // while visual sky/sun/moon shaders read unclamped visualSunDir/visualMoonDir from CelestialState.
        this.sunDirection.set(this.celestialState.getShadowLightDir());
        this.sunColor.set(this.celestialState.getShadowLightColor());
        this.sunIntensity = this.celestialState.getShadowLightIntensity();
        this.rawSunElevation = this.celestialState.getSunElevation();

        // Quantize shadow-map sun direction in ~0.14 deg steps while keeping sky sunDirection smooth,
        // so light-space texel snapping stays mathematically rock-solid between steps.
        float elevSign = this.celestialState.isMoonActive() ? -1.0f : 1.0f;
        this.shadowElevSignFlipped = this.shadowSunInitialized && elevSign != this.prevShadowRawElevSign;
        this.shadowSunStepped = !this.shadowSunInitialized
                || this.shadowElevSignFlipped
                || this.shadowSunDir.dot(this.sunDirection) < SHADOW_SUN_STEP_COS;
        if (this.shadowSunStepped) {
            this.shadowSunDir.set(this.sunDirection);
            this.prevShadowRawElevSign = elevSign;
            this.shadowSunInitialized = true;
        }

        // Hysteresis local anchor (snapped to 64 blocks, only updated when > 128m away)
        // prevents world-origin lever arm from amplifying sun rotation errors at high coordinates.
        if (!this.hasAnchor
                || Math.abs(camX - this.anchorX) > 128.0
                || Math.abs(camY - this.anchorY) > 128.0
                || Math.abs(camZ - this.anchorZ) > 128.0) {
            this.anchorX = Math.floor(camX / 64.0) * 64.0;
            this.anchorY = Math.floor(camY / 64.0) * 64.0;
            this.anchorZ = Math.floor(camZ / 64.0) * 64.0;
            this.hasAnchor = true;
            this.farInitialized = false;
            this.farShadowSunInitialized = false;
            this.farSunDirty = true;
            clearFarCache();
            invalidateNearRendered();
        }

        buildSnappedOrthoMatrix(this.shadowSunDir, camX, camY, camZ, DISTANCE, this.resolution, SHADOW_Z_NEAR, SHADOW_Z_FAR,
                this.shadowView, this.shadowProj, this.shadowVP);
        this.shadowVP.getToAddress(HybridUniformBank.getShadowVP().ptr);
    }

    private void buildSnappedOrthoMatrix(
            Vector3f sunDir, double camX, double camY, double camZ,
            float distance, int resolution, float zNear, float zFar,
            Matrix4f outView, Matrix4f outProj, Matrix4f outVP
    ) {
        final double upX = 0.0;
        final double upY = 0.0;
        final double upZ = 1.0;

        outView.identity().lookAlong(-sunDir.x, -sunDir.y, -sunDir.z, (float) upX, (float) upY, (float) upZ);

        double fx = -sunDir.x;
        double fy = -sunDir.y;
        double fz = -sunDir.z;
        double invFLen = 1.0 / Math.sqrt(fx * fx + fy * fy + fz * fz);
        fx *= invFLen;
        fy *= invFLen;
        fz *= invFLen;

        double rx = fy * upZ - fz * upY;
        double ry = fz * upX - fx * upZ;
        double rz = fx * upY - fy * upX;
        double invRLen = 1.0 / Math.sqrt(rx * rx + ry * ry + rz * rz);
        rx *= invRLen;
        ry *= invRLen;
        rz *= invRLen;

        double ux = ry * fz - rz * fy;
        double uy = rz * fx - rx * fz;
        double uz = rx * fy - ry * fx;

        double relCamX = camX - this.anchorX;
        double relCamY = camY - this.anchorY;
        double relCamZ = camZ - this.anchorZ;
        double rawLightX = rx * relCamX + ry * relCamY + rz * relCamZ;
        double rawLightY = ux * relCamX + uy * relCamY + uz * relCamZ;
        double rawLightZ = outView.m02() * relCamX + outView.m12() * relCamY + outView.m22() * relCamZ;

        double texelSize = (2.0 * distance) / resolution;
        double snappedLightX = Math.floor(rawLightX / texelSize) * texelSize;
        double snappedLightY = Math.floor(rawLightY / texelSize) * texelSize;
        double depthStep = ((double) zFar - (double) zNear) / 65535.0;
        double snappedLightZ = Math.floor(rawLightZ / depthStep) * depthStep;
        float offsetX = (float) (rawLightX - snappedLightX);
        float offsetY = (float) (rawLightY - snappedLightY);
        float offsetZ = (float) (rawLightZ - snappedLightZ);

        outView.m30(offsetX);
        outView.m31(offsetY);
        outView.m32(offsetZ);

        outProj.identity().orthoSymmetric(2.0f * distance, 2.0f * distance, zNear, zFar, true);
        outProj.mul(outView, outVP);
    }

    private void gatherVisibleSectionsForFrustum(
            SectionGrid sectionGrid, int levelMinY,
            double camX, double camY, double camZ,
            float distance, float zNear, float zFar,
            Matrix4f viewMat, Matrix4f vpMat, boolean collectColored,
            boolean cullBehindCamera, float camFwdX, float camFwdY, float camFwdZ,
            boolean writeToNearCache, float camIntraMargin
    ) {
        int gridHalf = (sectionGrid.getGridWidth() - 1) >> 1;
        int camSecX = Mth.floor(camX) >> 4;
        int camSecZ = Mth.floor(camZ) >> 4;
        int gridHeight = sectionGrid.getGridHeight();

        final float vm00 = viewMat.m00(), vm01 = viewMat.m01(), vm02 = viewMat.m02();
        final float vm20 = viewMat.m20(), vm21 = viewMat.m21(), vm22 = viewMat.m22();
        final float halfSpanX = distance * (Math.abs(vm00) + Math.abs(vm01)) + 16.0f + camIntraMargin;
        final float halfSpanZ = distance * (Math.abs(vm20) + Math.abs(vm21)) + 16.0f + camIntraMargin;
        final float zMinX = Math.min(-zFar * vm02, -zNear * vm02);
        final float zMaxX = Math.max(-zFar * vm02, -zNear * vm02);
        final float zMinZ = Math.min(-zFar * vm22, -zNear * vm22);
        final float zMaxZ = Math.max(-zFar * vm22, -zNear * vm22);

        int minSecX = Math.max(camSecX - gridHalf, Mth.floor(camX - halfSpanX + zMinX) >> 4);
        int maxSecX = Math.min(camSecX + gridHalf, Mth.floor(camX + halfSpanX + zMaxX) >> 4);
        int minSecZ = Math.max(camSecZ - gridHalf, Mth.floor(camZ - halfSpanZ + zMinZ) >> 4);
        int maxSecZ = Math.min(camSecZ + gridHalf, Mth.floor(camZ + halfSpanZ + zMaxZ) >> 4);

        final float m00 = vpMat.m00(), m10 = vpMat.m10(), m20 = vpMat.m20(), m30 = vpMat.m30();
        final float m01 = vpMat.m01(), m11 = vpMat.m11(), m21 = vpMat.m21(), m31 = vpMat.m31();
        final float m02 = vpMat.m02(), m12 = vpMat.m12(), m22 = vpMat.m22(), m32 = vpMat.m32();
        final float halfExtent = 8.0f + camIntraMargin;
        final float clipEps = (camIntraMargin > 0.0f) ? 0.02f : 0.001f;
        final float ex = (Math.abs(m00) + Math.abs(m10) + Math.abs(m20)) * halfExtent + clipEps;
        final float ey = (Math.abs(m01) + Math.abs(m11) + Math.abs(m21)) * halfExtent + clipEps;
        final float ez = (Math.abs(m02) + Math.abs(m12) + Math.abs(m22)) * halfExtent + clipEps;

        final float sdx = this.shadowSunDir.x;
        final float sdy = this.shadowSunDir.y;
        final float sdz = this.shadowSunDir.z;
        final float sunFwdDot = cullBehindCamera ? (sdx * camFwdX + sdy * camFwdY + sdz * camFwdZ) : 0.0f;

        final double sinSunY = Math.abs(sdy);
        final double cosSunY = Math.sqrt(Math.max(0.0, 1.0 - sinSunY * sinSunY));
        final double minCasterTopY = camY - (distance * cosSunY + zFar * sinSunY) - 16.0 - camIntraMargin;
        final int minSecY = Math.max(0, (Mth.floor(minCasterTopY) - levelMinY) >> 4);

        final int stepX = sdx >= 0.0f ? -1 : 1;
        final int startX = stepX < 0 ? maxSecX : minSecX;
        final int endX = stepX < 0 ? minSecX - 1 : maxSecX + 1;
        final int stepZ = sdz >= 0.0f ? -1 : 1;
        final int startZ = stepZ < 0 ? maxSecZ : minSecZ;
        final int endZ = stepZ < 0 ? minSecZ - 1 : maxSecZ + 1;

        if (writeToNearCache) {
            this.nearActiveAreaCount = 0;
        } else {
            this.activeAreaCount = 0;
        }

        if (collectColored) {
            this.hasColoredGlassInRange = false;
        }
        if (minSecX > maxSecX || minSecZ > maxSecZ || minSecY >= gridHeight) {
            return;
        }

        ChunkAreaManager areaMgr = sectionGrid.getChunkAreaManager();
        if (areaMgr != null) {
            final int minAreaX = minSecX >> 3;
            final int maxAreaX = maxSecX >> 3;
            final int minAreaZ = minSecZ >> 3;
            final int maxAreaZ = maxSecZ >> 3;
            final int minAreaY = Math.max(0, minSecY >> 3);
            final int maxAreaY = Math.min(areaMgr.getYSize() - 1, (gridHeight - 1) >> 3);

            final float areaHalfExtent = 64.0f + camIntraMargin;
            final float aex = (Math.abs(m00) + Math.abs(m10) + Math.abs(m20)) * areaHalfExtent + clipEps;
            final float aey = (Math.abs(m01) + Math.abs(m11) + Math.abs(m21)) * areaHalfExtent + clipEps;
            final float aez = (Math.abs(m02) + Math.abs(m12) + Math.abs(m22)) * areaHalfExtent + clipEps;

            final int aStartX = stepX < 0 ? maxAreaX : minAreaX;
            final int aEndX = stepX < 0 ? minAreaX - 1 : maxAreaX + 1;
            final int aStartZ = stepZ < 0 ? maxAreaZ : minAreaZ;
            final int aEndZ = stepZ < 0 ? minAreaZ - 1 : maxAreaZ + 1;

            for (int ax = aStartX; ax != aEndX; ax += stepX) {
                int axBlock = ax << 7;
                int sMinX = Math.max(minSecX, ax << 3);
                int sMaxX = Math.min(maxSecX, (ax << 3) + 7);
                int lsStartX = stepX < 0 ? sMaxX : sMinX;
                int lsEndX = stepX < 0 ? sMinX - 1 : sMaxX + 1;

                for (int az = aStartZ; az != aEndZ; az += stepZ) {
                    int azBlock = az << 7;
                    int sMinZ = Math.max(minSecZ, az << 3);
                    int sMaxZ = Math.min(maxSecZ, (az << 3) + 7);
                    int lsStartZ = stepZ < 0 ? sMaxZ : sMinZ;
                    int lsEndZ = stepZ < 0 ? sMinZ - 1 : sMaxZ + 1;

                    for (int ay = maxAreaY; ay >= minAreaY; ay--) {
                        int ayBlock = levelMinY + (ay << 7);
                        if ((ayBlock + 128) < minCasterTopY) {
                            continue;
                        }
                        ChunkArea area = areaMgr.getChunkArea(null, axBlock, ayBlock, azBlock);
                        if (area == null || !area.getDrawBuffers().isAllocated()) {
                            continue;
                        }
                        Vector3i ap = area.getPosition();
                        if (ap.x != axBlock || ap.y != ayBlock || ap.z != azBlock) {
                            continue;
                        }

                        // Coarse 128x128x128 ChunkArea AABB frustum pre-cull (skips up to 512 sections at once).
                        float adx = (float) ((ap.x + 64.0) - camX);
                        float ady = (float) ((ap.y + 64.0) - camY);
                        float adz = (float) ((ap.z + 64.0) - camZ);
                        float acx = m00 * adx + m10 * ady + m20 * adz + m30;
                        if (acx + aex < -1.0f || acx - aex > 1.0f) {
                            continue;
                        }
                        float acy = m01 * adx + m11 * ady + m21 * adz + m31;
                        if (acy + aey < -1.0f || acy - aey > 1.0f) {
                            continue;
                        }
                        float acz = m02 * adx + m12 * ady + m22 * adz + m32;
                        if (acz + aez < 0.0f || acz - aez > 1.0f) {
                            continue;
                        }

                        boolean areaFullyInside = !cullBehindCamera
                                && (acx - aex >= -1.0f && acx + aex <= 1.0f)
                                && (acy - aey >= -1.0f && acy + aey <= 1.0f)
                                && (acz - aez >= 0.0f && acz + aez <= 1.0f);

                        int sMinY = Math.max(minSecY, ay << 3);
                        int sMaxY = Math.min(gridHeight - 1, (ay << 3) + 7);
                        StaticQueue<RenderSection> queue = null;
                        StaticQueue<RenderSection> cQueue = null;
                        boolean areaHasTranslucent = collectColored
                                && area.getDrawBuffers().hasRenderType(TerrainRenderType.TRANSLUCENT);

                        for (int sx = lsStartX; sx != lsEndX; sx += stepX) {
                            for (int sz = lsStartZ; sz != lsEndZ; sz += stepZ) {
                                for (int sy = sMaxY; sy >= sMinY; sy--) {
                                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                                    if (section == null || section.isCompletelyEmpty()
                                            || (section.xOffset >> 4) != sx || (section.zOffset >> 4) != sz
                                            || (section.yOffset + 16) < minCasterTopY) {
                                        continue;
                                    }

                                    if (!areaFullyInside) {
                                        float dx = (float) ((section.xOffset + 8.0) - camX);
                                        float dy = (float) ((section.yOffset + 8.0) - camY);
                                        float dz = (float) ((section.zOffset + 8.0) - camZ);
                                        if (cullBehindCamera) {
                                            float forwardDot = dx * camFwdX + dy * camFwdY + dz * camFwdZ;
                                            if (forwardDot < -22.0f) {
                                                if (sunFwdDot >= 0.0f) {
                                                    continue;
                                                }
                                                float rayDist = dx * sdx + dy * sdy + dz * sdz + zFar + 14.0f;
                                                if (rayDist <= 0.0f || (forwardDot - sunFwdDot * rayDist) < -22.0f) {
                                                    continue;
                                                }
                                            }
                                        }
                                        float cx = m00 * dx + m10 * dy + m20 * dz + m30;
                                        if (cx + ex < -1.0f || cx - ex > 1.0f) {
                                            continue;
                                        }
                                        float cy = m01 * dx + m11 * dy + m21 * dz + m31;
                                        if (cy + ey < -1.0f || cy - ey > 1.0f) {
                                            continue;
                                        }
                                        float cz = m02 * dx + m12 * dy + m22 * dz + m32;
                                        if (cz + ez < 0.0f || cz - ez > 1.0f) {
                                            continue;
                                        }
                                    }

                                    if (queue == null) {
                                        queue = writeToNearCache
                                                ? getNearQueueForArea(area)
                                                : getQueueForArea(area);
                                        if (queue.size() == 0) {
                                            if (writeToNearCache) {
                                                addNearActiveArea(area);
                                            } else {
                                                addActiveArea(area);
                                            }
                                        }
                                    }
                                    queue.add(section);

                                    if (areaHasTranslucent) {
                                        VoxelSectionData vox = section.getVoxelSectionData();
                                        if (vox != null && vox.hasColoredGlass) {
                                            if (cQueue == null) {
                                                cQueue = writeToNearCache
                                                        ? getNearColoredQueueForArea(area)
                                                        : getColoredQueueForArea(area);
                                            }
                                            cQueue.add(section);
                                            this.hasColoredGlassInRange = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int sx = startX; sx != endX; sx += stepX) {
                for (int sz = startZ; sz != endZ; sz += stepZ) {
                    for (int sy = gridHeight - 1; sy >= minSecY; sy--) {
                        RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                        if (section == null || section.isCompletelyEmpty()
                                || (section.xOffset >> 4) != sx || (section.zOffset >> 4) != sz
                                || (section.yOffset + 16) < minCasterTopY) {
                            continue;
                        }

                        float dx = (float) ((section.xOffset + 8.0) - camX);
                        float dy = (float) ((section.yOffset + 8.0) - camY);
                        float dz = (float) ((section.zOffset + 8.0) - camZ);
                        // Conservative camera-hemisphere shadow caster culling (near cascade only):
                        // skip a behind-camera section only if its entire shadow ray along -shadowSunDir
                        // within the near frustum remains strictly behind the camera plane (13.86m radius + 8m margin).
                        if (cullBehindCamera) {
                            float forwardDot = dx * camFwdX + dy * camFwdY + dz * camFwdZ;
                            if (forwardDot < -22.0f) {
                                if (sunFwdDot >= 0.0f) {
                                    continue;
                                }
                                float rayDist = dx * sdx + dy * sdy + dz * sdz + zFar + 14.0f;
                                if (rayDist <= 0.0f || (forwardDot - sunFwdDot * rayDist) < -22.0f) {
                                    continue;
                                }
                            }
                        }
                        float cx = m00 * dx + m10 * dy + m20 * dz + m30;
                        if (cx + ex < -1.0f || cx - ex > 1.0f) {
                            continue;
                        }
                        float cy = m01 * dx + m11 * dy + m21 * dz + m31;
                        if (cy + ey < -1.0f || cy - ey > 1.0f) {
                            continue;
                        }
                        float cz = m02 * dx + m12 * dy + m22 * dz + m32;
                        if (cz + ez < 0.0f || cz - ez > 1.0f) {
                            continue;
                        }

                        ChunkArea area = section.getChunkArea();
                        if (area == null || !area.getDrawBuffers().isAllocated()) {
                            continue;
                        }

                        StaticQueue<RenderSection> queue = writeToNearCache
                                ? getNearQueueForArea(area)
                                : getQueueForArea(area);
                        if (queue.size() == 0) {
                            if (writeToNearCache) {
                                addNearActiveArea(area);
                            } else {
                                addActiveArea(area);
                            }
                        }
                        queue.add(section);

                        if (collectColored) {
                            VoxelSectionData vox = section.getVoxelSectionData();
                            if (vox != null && vox.hasColoredGlass && area.getDrawBuffers().hasRenderType(TerrainRenderType.TRANSLUCENT)) {
                                StaticQueue<RenderSection> cQueue = writeToNearCache
                                        ? getNearColoredQueueForArea(area)
                                        : getColoredQueueForArea(area);
                                cQueue.add(section);
                                this.hasColoredGlassInRange = true;
                            }
                        }
                    }
                }
            }
        }

        ChunkArea[] targetAreas = writeToNearCache ? this.nearActiveAreas : this.activeAreas;
        int targetCount = writeToNearCache ? this.nearActiveAreaCount : this.activeAreaCount;
        for (int i = 1; i < targetCount; i++) {
            ChunkArea key = targetAreas[i];
            var kp = key.getPosition();
            float keyProj = kp.x * sdx + kp.y * sdy + kp.z * sdz;
            int j = i - 1;
            while (j >= 0) {
                var jp = targetAreas[j].getPosition();
                if ((jp.x * sdx + jp.y * sdy + jp.z * sdz) >= keyProj) {
                    break;
                }
                targetAreas[j + 1] = targetAreas[j];
                j--;
            }
            targetAreas[j + 1] = key;
        }
    }

    private StaticQueue<RenderSection> getNearColoredQueueForArea(ChunkArea area) {
        if (area.index >= this.nearColoredAreaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.nearColoredAreaQueues.length * 2));
            this.nearColoredAreaQueues = Arrays.copyOf(this.nearColoredAreaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.nearColoredAreaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
            this.nearColoredAreaQueues[area.index] = queue;
        }
        return queue;
    }

    private StaticQueue<RenderSection> getNearQueueForArea(ChunkArea area) {
        if (area.index >= this.nearAreaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.nearAreaQueues.length * 2));
            this.nearAreaQueues = Arrays.copyOf(this.nearAreaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.nearAreaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
            this.nearAreaQueues[area.index] = queue;
        }
        return queue;
    }

    private void addNearActiveArea(ChunkArea area) {
        if (this.nearActiveAreaCount >= this.nearActiveAreas.length) {
            this.nearActiveAreas = Arrays.copyOf(this.nearActiveAreas, this.nearActiveAreas.length * 2);
        }
        this.nearActiveAreas[this.nearActiveAreaCount++] = area;
    }

    private void clearNearCache() {
        for (int i = 0; i < this.nearActiveAreaCount; i++) {
            ChunkArea area = this.nearActiveAreas[i];
            if (area != null) {
                if (area.index < this.nearAreaQueues.length && this.nearAreaQueues[area.index] != null) {
                    this.nearAreaQueues[area.index].clear();
                }
                if (area.index < this.nearColoredAreaQueues.length && this.nearColoredAreaQueues[area.index] != null) {
                    this.nearColoredAreaQueues[area.index].clear();
                }
            }
            this.nearActiveAreas[i] = null;
        }
        this.nearActiveAreaCount = 0;
        this.nearCacheValid = false;
        this.nearCacheHasColoredGlass = false;
        this.nearCacheSectionGrid = null;
        this.nearCacheVoxelChangeGen = Long.MIN_VALUE;
    }

    private StaticQueue<RenderSection> getColoredQueueForArea(ChunkArea area) {
        if (area.index >= this.coloredAreaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.coloredAreaQueues.length * 2));
            this.coloredAreaQueues = Arrays.copyOf(this.coloredAreaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.coloredAreaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
            this.coloredAreaQueues[area.index] = queue;
        }
        return queue;
    }

    private StaticQueue<RenderSection> getQueueForArea(ChunkArea area) {
        if (area.index >= this.areaQueues.length) {
            int newSize = Math.max(area.index + 1, Math.max(64, this.areaQueues.length * 2));
            this.areaQueues = Arrays.copyOf(this.areaQueues, newSize);
        }
        StaticQueue<RenderSection> queue = this.areaQueues[area.index];
        if (queue == null) {
            queue = new StaticQueue<>(512);
            this.areaQueues[area.index] = queue;
        }
        return queue;
    }

    private void addActiveArea(ChunkArea area) {
        if (this.activeAreaCount >= this.activeAreas.length) {
            this.activeAreas = Arrays.copyOf(this.activeAreas, this.activeAreas.length * 2);
        }
        this.activeAreas[this.activeAreaCount++] = area;
    }

    private void clearFarCache() {
        clearAreaQueues();
        this.farCacheValid = false;
        this.farPendingCutoutPass = false;
        this.farCacheSectionGrid = null;
        this.farCacheVoxelChangeGen = Long.MIN_VALUE;
    }

    private void invalidateNearRendered() {
        this.nearRenderedValid = false;
        this.nearRenderedSectionGrid = null;
        this.nearRenderedVoxelChangeGen = Long.MIN_VALUE;
    }

    private void clearAreaQueues() {
        for (int i = 0; i < this.activeAreaCount; i++) {
            ChunkArea area = this.activeAreas[i];
            if (area != null) {
                if (area.index < this.areaQueues.length && this.areaQueues[area.index] != null) {
                    this.areaQueues[area.index].clear();
                }
                if (area.index < this.coloredAreaQueues.length && this.coloredAreaQueues[area.index] != null) {
                    this.coloredAreaQueues[area.index].clear();
                }
            }
            this.activeAreas[i] = null;
        }
        this.activeAreaCount = 0;
    }

    private void beginDepthDynamicRendering(VkCommandBuffer cmd, MemoryStack stack, VulkanImage target, int resolution) {
        beginDepthDynamicRendering(cmd, stack, target, resolution, true);
    }

    private void beginDepthDynamicRendering(VkCommandBuffer cmd, MemoryStack stack, VulkanImage target, int resolution, boolean clear) {
        int currentLayout = target.getCurrentLayout();
        boolean doClear = clear || currentLayout == VK_IMAGE_LAYOUT_UNDEFINED;
        // LOAD_OP_CLEAR discards prior contents (oldLayout=UNDEFINED allows fast-clear / ZCull discard);
        // LOAD_OP_LOAD MUST preserve prior contents (oldLayout=currentLayout, never UNDEFINED).
        int oldLayout = doClear ? VK_IMAGE_LAYOUT_UNDEFINED : currentLayout;
        target.transitionLayout2(
                stack, cmd,
                VulkanImage.srcStageForLayout(currentLayout),
                VulkanImage.srcAccessForLayout(currentLayout),
                VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT_KHR | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT_KHR,
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT_KHR,
                oldLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo depthAttachment = VkRenderingAttachmentInfo.calloc(stack);
        depthAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        depthAttachment.imageView(target.getImageView());
        depthAttachment.imageLayout(VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        depthAttachment.loadOp(doClear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD);
        depthAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        if (doClear) {
            depthAttachment.clearValue().depthStencil().set(1.0f, 0);
        }

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(resolution, resolution);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pDepthAttachment(depthAttachment);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, renderingInfo);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(resolution);
            viewport.width(resolution);
            viewport.height(-resolution);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(resolution, resolution);
            vkCmdSetScissor(cmd, 0, scissor);
            needsCleanup = false;
        } finally {
            if (needsCleanup) {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
            }
        }
    }

    private void drawShadowGeometry(
            Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ,
            IndirectBuffer indirectBuffer,
            ChunkArea[] areas, int areaCount, StaticQueue<RenderSection>[] queues
    ) {
        drawShadowGeometry(renderer, cmd, camX, camY, camZ, indirectBuffer, areas, areaCount, queues, null);
    }

    private void drawShadowGeometry(
            Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ,
            IndirectBuffer indirectBuffer,
            ChunkArea[] areas, int areaCount, StaticQueue<RenderSection>[] queues,
            TerrainRenderType onlyRenderType
    ) {
        if (areaCount == 0) {
            return;
        }

        // Configure graphics pipeline state compatible with depth-only shadow pass.
        // Disable backface culling so downward-facing cave ceilings and inward walls cast shadows.
        GlStateManager._disableBlend();
        VRenderSystem.disableCull();
        VRenderSystem.setDepthFun(VK_COMPARE_OP_LESS_OR_EQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
        VRenderSystem.colorMask(false, false, false, false);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) texView.texture();
        VulkanImage atlasImage = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImage.getSampler();
        atlasImage.setSampler(this.atlasCutoutSampler);
        VRenderSystem.setShaderTexture(0, texView);

        try {
            VRenderSystem.setTextureSize(texView.getWidth(0), texView.getHeight(0));

            var quadsIndexBuffer = Renderer.getDrawer().getQuadsIndexBuffer();
            IndexBuffer indexBuffer = quadsIndexBuffer.getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);
            int maxAutoIndexCount = (int) (indexBuffer.getBufferSize() / indexBuffer.indexType.size);

            indirectBuffer.reset();

            Set<TerrainRenderType> allowedRenderTypes = TerrainRenderType.useCompactOpaqueLayer()
                    ? TerrainRenderType.COMPACT_RENDER_TYPES
                    : TerrainRenderType.SEMI_COMPACT_RENDER_TYPES;

            GraphicsPipeline activePipeline = null;
            for (TerrainRenderType renderType : allowedRenderTypes) {
                if (renderType == TerrainRenderType.TRANSLUCENT || renderType == TerrainRenderType.TRIPWIRE) {
                    continue;
                }
                if (onlyRenderType != null && renderType != onlyRenderType) {
                    continue;
                }
                renderType.setCutoutUniform();

                // Keep cull disabled for SOLID so downward-facing cave ceilings cast watertight shadows,
                // but enable hardware backface culling for CUTOUT (closed leaf cubes + double-sided grass/flowers)
                // to cut alpha-tested shadow fragment work nearly in half.
                boolean cullBackFacing = (renderType != TerrainRenderType.SOLID);
                if (!cullBackFacing) {
                    VRenderSystem.disableCull();
                } else {
                    VRenderSystem.enableCull();
                }

                GraphicsPipeline targetPipeline = (!cullBackFacing && this.shadowSolidPipeline != null)
                        ? this.shadowSolidPipeline
                        : this.shadowPipeline;
                if (targetPipeline != activePipeline) {
                    activePipeline = targetPipeline;
                    renderer.bindGraphicsPipeline(activePipeline);
                    if (activePipeline == this.shadowPipeline) {
                        VTextureSelector.bindShaderTextures(activePipeline);
                    }
                }
                UBO sectionData = activePipeline.getUBO(2);
                sectionData.setUseGlobalBuffer(false);
                var pipelineUbos = activePipeline.getBuffers();
                boolean uploadedLayerUBOs = false;
                try {
                    for (int i = 0; i < areaCount; i++) {
                        ChunkArea area = areas[i];
                        if (area == null || area.index >= queues.length) {
                            continue;
                        }
                        DrawBuffers drawBuffers = area.getDrawBuffers();
                        if (!drawBuffers.isAllocated() || !drawBuffers.hasRenderType(renderType)) {
                            continue;
                        }

                        StaticQueue<RenderSection> queue = queues[area.index];
                        if (queue == null || queue.size() == 0) {
                            continue;
                        }

                        drawBuffers.bindBuffersForShadow(
                                cmd, activePipeline, renderType,
                                sectionData,
                                camX, camY, camZ
                        );
                        renderer.uploadAndBindUBOs(activePipeline);
                        if (!uploadedLayerUBOs) {
                            uploadedLayerUBOs = true;
                            for (int u = 0, n = pipelineUbos.size(); u < n; u++) {
                                UBO ub = pipelineUbos.get(u);
                                if (ub.useGlobalBuffer()) {
                                    ub.setUpdate(false);
                                }
                            }
                        }
                        drawBuffers.buildShadowBatchesIndirect(
                                indirectBuffer, queue, renderType, maxAutoIndexCount,
                                cullBackFacing, this.shadowSunDir.x, this.shadowSunDir.y, this.shadowSunDir.z
                        );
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
            indirectBuffer.submitUploads();

            VRenderSystem.setModelOffset(0.0f, 0.0f, 0.0f);
            renderer.pushConstants(activePipeline != null ? activePipeline : this.shadowPipeline);
            VkGlFramebuffer.resetBoundFramebuffer();
        } finally {
            VRenderSystem.colorMask(true, true, true, true);
            atlasImage.setSampler(prevAtlasSampler);
            VRenderSystem.enableCull();
        }
    }

    private void transitionDepthToShaderRead(VkCommandBuffer cmd, MemoryStack stack, VulkanImage target) {
        target.transitionTo(
                stack, cmd,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
    }

    private void beginColoredDynamicRendering(VkCommandBuffer cmd, MemoryStack stack) {
        int currentLayout = this.coloredShadowImage.getCurrentLayout();
        this.coloredShadowImage.transitionLayout2(
                stack, cmd,
                VulkanImage.srcStageForLayout(currentLayout),
                VulkanImage.srcAccessForLayout(currentLayout),
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT_KHR,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT_KHR | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT_KHR,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
        );

        VkRenderingAttachmentInfo.Buffer colorAttachment = VkRenderingAttachmentInfo.calloc(1, stack);
        colorAttachment.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR);
        colorAttachment.imageView(this.coloredShadowImage.getImageView());
        colorAttachment.imageLayout(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        colorAttachment.loadOp(VK_ATTACHMENT_LOAD_OP_CLEAR);
        colorAttachment.storeOp(VK_ATTACHMENT_STORE_OP_STORE);
        colorAttachment.clearValue().color().float32(0, 1.0f).float32(1, 1.0f).float32(2, 1.0f).float32(3, 1.0f);

        int cw = this.coloredShadowImage.width;
        int ch = this.coloredShadowImage.height;

        VkRect2D renderArea = VkRect2D.malloc(stack);
        renderArea.offset().set(0, 0);
        renderArea.extent().set(cw, ch);

        VkRenderingInfo renderingInfo = VkRenderingInfo.calloc(stack);
        renderingInfo.sType(KHRDynamicRendering.VK_STRUCTURE_TYPE_RENDERING_INFO_KHR);
        renderingInfo.renderArea(renderArea);
        renderingInfo.layerCount(1);
        renderingInfo.pColorAttachments(colorAttachment);

        Renderer renderer = Renderer.getInstance();
        boolean prevDyn = renderer != null && renderer.isDynamicRenderingActive();
        vkCmdBeginRenderingKHR(cmd, renderingInfo);
        if (renderer != null) {
            renderer.setDynamicRenderingActive(true);
        }

        boolean needsCleanup = true;
        try {
            VkViewport.Buffer viewport = VkViewport.malloc(1, stack);
            viewport.x(0.0f);
            viewport.y(ch);
            viewport.width(cw);
            viewport.height(-ch);
            viewport.minDepth(0.0f);
            viewport.maxDepth(1.0f);
            vkCmdSetViewport(cmd, 0, viewport);

            VkRect2D.Buffer scissor = VkRect2D.malloc(1, stack);
            scissor.offset().set(0, 0);
            scissor.extent().set(cw, ch);
            vkCmdSetScissor(cmd, 0, scissor);
            needsCleanup = false;
        } finally {
            if (needsCleanup) {
                try {
                    vkCmdEndRenderingKHR(cmd);
                } finally {
                    if (renderer != null) {
                        renderer.setDynamicRenderingActive(prevDyn);
                    }
                }
            }
        }
    }

    private void drawColoredShadowGeometry(
            Renderer renderer, VkCommandBuffer cmd, double camX, double camY, double camZ,
            ChunkArea[] areas, int areaCount, StaticQueue<RenderSection>[] coloredQueues
    ) {
        if (this.coloredShadowPipeline == null || areaCount == 0) {
            return;
        }

        GlStateManager._enableBlend();
        VRenderSystem.glBlendFuncSeparate(org.lwjgl.opengl.GL11.GL_ZERO, org.lwjgl.opengl.GL11.GL_SRC_COLOR,
                org.lwjgl.opengl.GL11.GL_ZERO, org.lwjgl.opengl.GL11.GL_ONE);
        VRenderSystem.disableCull();
        GlStateManager._disableDepthTest();
        GlStateManager._depthMask(false);
        GlStateManager._colorMask(true, true, true, true);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        renderer.bindGraphicsPipeline(this.coloredShadowPipeline);

        TextureManager textureManager = Minecraft.getInstance().getTextureManager();
        AbstractTexture atlasTexture = textureManager.getTexture(TextureAtlas.LOCATION_BLOCKS);
        var texView = atlasTexture.getTextureView();
        var atlasGpuTex = (VkGpuTexture) texView.texture();
        VulkanImage atlasImage = atlasGpuTex.getVulkanImage();
        long prevAtlasSampler = atlasImage.getSampler();
        atlasImage.setSampler(this.atlasCutoutSampler);
        VRenderSystem.setShaderTexture(0, texView);
        VTextureSelector.bindShaderTextures(this.coloredShadowPipeline);
        VTextureSelector.bindTexture(1, this.depthImage);

        try {
            IndexBuffer indexBuffer = Renderer.getDrawer().getQuadsIndexBuffer().getIndexBuffer();
            Renderer.getDrawer().bindIndexBuffer(cmd, indexBuffer, indexBuffer.indexType.value);

            UBO sectionData = this.coloredShadowPipeline.getUBO(2);
            sectionData.setUseGlobalBuffer(false);
            var pipelineUbos = this.coloredShadowPipeline.getBuffers();
            boolean uploadedLayerUBOs = false;
            try {
                for (int i = 0; i < areaCount; i++) {
                    ChunkArea area = areas[i];
                    if (area == null || area.index >= coloredQueues.length) {
                        continue;
                    }
                    StaticQueue<RenderSection> queue = coloredQueues[area.index];
                    if (queue == null || queue.size() == 0) {
                        continue;
                    }
                    DrawBuffers drawBuffers = area.getDrawBuffers();
                    if (!drawBuffers.isAllocated() || !drawBuffers.hasRenderType(TerrainRenderType.TRANSLUCENT)) {
                        continue;
                    }
                    drawBuffers.bindBuffersForShadow(
                            cmd, this.coloredShadowPipeline, TerrainRenderType.TRANSLUCENT,
                            sectionData,
                            camX, camY, camZ
                    );
                    renderer.uploadAndBindUBOs(this.coloredShadowPipeline);
                    if (!uploadedLayerUBOs) {
                        uploadedLayerUBOs = true;
                        for (int u = 0, n = pipelineUbos.size(); u < n; u++) {
                            UBO ub = pipelineUbos.get(u);
                            if (ub.useGlobalBuffer()) {
                                ub.setUpdate(false);
                            }
                        }
                    }
                    drawBuffers.buildShadowBatchesDirect(queue, TerrainRenderType.TRANSLUCENT);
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

            VRenderSystem.setModelOffset(0.0f, 0.0f, 0.0f);
            renderer.pushConstants(this.coloredShadowPipeline);
        } finally {
            atlasImage.setSampler(prevAtlasSampler);
            GlStateManager._disableBlend();
            VRenderSystem.glBlendFuncSeparate(org.lwjgl.opengl.GL11.GL_SRC_ALPHA, org.lwjgl.opengl.GL11.GL_ONE_MINUS_SRC_ALPHA,
                    org.lwjgl.opengl.GL11.GL_ONE, org.lwjgl.opengl.GL11.GL_ZERO);
            GlStateManager._enableDepthTest();
            GlStateManager._depthMask(true);
            VRenderSystem.enableCull();
            VkGlFramebuffer.resetBoundFramebuffer();
        }
    }

    private void transitionColoredToShaderRead(VkCommandBuffer cmd, MemoryStack stack) {
        this.coloredShadowImage.transitionTo(
                stack, cmd,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VulkanImage.SHADER_READ_STAGES,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );
    }

    private void drawShadowProxies(Renderer renderer, VkCommandBuffer cmd, int frameIndex, int proxyCount) {
        if (proxyCount <= 0 || this.shadowProxyPipeline == null || this.proxyBufferDesc == null) {
            return;
        }
        StorageBuffer proxyBuf = getProxyBuffer(frameIndex);
        if (proxyBuf == null) {
            return;
        }

        GlStateManager._disableBlend();
        // Disable backface culling because mirrored ModelPart limbs can have det(M_obb) < 0.
        VRenderSystem.disableCull();
        VRenderSystem.setDepthFun(VK_COMPARE_OP_LESS_OR_EQUAL);
        GlStateManager._enableDepthTest();
        GlStateManager._depthMask(true);
        VRenderSystem.colorMask(false, false, false, false);
        GlStateManager._disablePolygonOffset();
        VRenderSystem.setPrimitiveTopologyGL(org.lwjgl.opengl.GL11.GL_TRIANGLES);
        VRenderSystem.setPolygonModeGL(org.lwjgl.opengl.GL11.GL_FILL);

        try {
            this.proxyBufferDesc.setBuffer(proxyBuf);
            renderer.bindGraphicsPipeline(this.shadowProxyPipeline);
            renderer.uploadAndBindUBOs(this.shadowProxyPipeline);
            vkCmdDraw(cmd, 36, proxyCount, 0, 0);
        } finally {
            VRenderSystem.colorMask(true, true, true, true);
            VRenderSystem.enableCull();
        }
    }

    private StorageBuffer getProxyBuffer(int frameIndex) {
        int framesNum = Renderer.getFramesNum();
        if (framesNum <= 0 || frameIndex < 0 || frameIndex >= framesNum) {
            return null;
        }
        if (this.proxyBuffers == null || this.proxyBuffers.length != framesNum) {
            if (this.proxyBuffers != null) {
                for (StorageBuffer buf : this.proxyBuffers) {
                    if (buf != null) {
                        buf.scheduleFree();
                    }
                }
            }
            this.proxyBuffers = new StorageBuffer[framesNum];
            long bufferBytes = (long) MAX_PROXIES * PROXY_STRIDE_BYTES;
            for (int i = 0; i < framesNum; i++) {
                this.proxyBuffers[i] = new StorageBuffer("Hybrid ShadowProxies_" + i, bufferBytes, MemoryTypes.HOST_MEM);
            }
        }
        return this.proxyBuffers[frameIndex];
    }

    private IndirectBuffer getIndirectBuffer(int frameIndex) {
        return getOrCreateIndirectBuffer(false, frameIndex);
    }

    private IndirectBuffer getFarIndirectBuffer(int frameIndex) {
        return getOrCreateIndirectBuffer(true, frameIndex);
    }

    private IndirectBuffer getOrCreateIndirectBuffer(boolean far, int frameIndex) {
        int framesNum = Renderer.getFramesNum();
        IndirectBuffer[] pool = far ? this.farIndirectBuffers : this.indirectBuffers;
        if (pool == null || pool.length != framesNum) {
            if (pool != null) {
                for (IndirectBuffer buf : pool) {
                    if (buf != null) {
                        buf.scheduleFree();
                    }
                }
            }
            pool = new IndirectBuffer[framesNum];
            for (int i = 0; i < framesNum; i++) {
                pool[i] = new IndirectBuffer(262144, MemoryTypes.HOST_MEM);
            }
            if (far) {
                this.farIndirectBuffers = pool;
            } else {
                this.indirectBuffers = pool;
            }
        }
        return pool[frameIndex];
    }

    public void recreateForFrames(int newFramesNum) {
        if (this.farIndirectBuffers != null) {
            for (IndirectBuffer buf : this.farIndirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.farIndirectBuffers = null;
        }
        if (this.indirectBuffers != null) {
            for (IndirectBuffer buf : this.indirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.indirectBuffers = null;
        }
        if (this.proxyBuffers != null) {
            for (StorageBuffer buf : this.proxyBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.proxyBuffers = null;
        }
    }

    public void cleanUp() {
        if (this.farIndirectBuffers != null) {
            for (IndirectBuffer buf : this.farIndirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.farIndirectBuffers = null;
        }
        if (this.indirectBuffers != null) {
            for (IndirectBuffer buf : this.indirectBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.indirectBuffers = null;
        }
        if (this.proxyBuffers != null) {
            for (StorageBuffer buf : this.proxyBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.proxyBuffers = null;
        }
        if (this.shadowPipeline != null) {
            this.shadowPipeline.cleanUp();
            this.shadowPipeline = null;
        }
        if (this.shadowSolidPipeline != null) {
            this.shadowSolidPipeline.cleanUp();
            this.shadowSolidPipeline = null;
        }
        if (this.shadowProxyPipeline != null) {
            this.shadowProxyPipeline.cleanUp();
            this.shadowProxyPipeline = null;
        }
        this.proxyBufferDesc = null;
        if (this.coloredShadowPipeline != null) {
            this.coloredShadowPipeline.cleanUp();
            this.coloredShadowPipeline = null;
        }
        if (this.depthImage != null) {
            this.depthImage.free();
            this.depthImage = null;
        }
        if (this.farDepthImage != null) {
            this.farDepthImage.free();
            this.farDepthImage = null;
        }
        if (this.coloredShadowImage != null) {
            this.coloredShadowImage.free();
            this.coloredShadowImage = null;
        }
        clearFarCache();
        clearNearCache();
        invalidateNearRendered();
    }

    public void syncResourcesForRtMode() {
        int wantRes = Math.clamp(HybridConfig.resolveEffectiveShadowResolution(), 1024, 8192);
        boolean resChanged = (wantRes != this.resolution);
        boolean wantSkipNear = HybridConfig.skipNearShadowMap();
        boolean wantSkipFar = HybridConfig.skipFarShadowMap();
        boolean wantSkipColored = HybridConfig.skipColoredShadowMap();
        if (this.shadowPipeline == null) {
            this.resolution = wantRes;
            this.bakedSkipNear = wantSkipNear;
            this.bakedSkipFar = wantSkipFar;
            this.bakedSkipColored = wantSkipColored;
            return;
        }
        if (!resChanged
                && wantSkipNear == this.bakedSkipNear
                && wantSkipFar == this.bakedSkipFar
                && wantSkipColored == this.bakedSkipColored) {
            return;
        }

        this.resolution = wantRes;
        if (resChanged || wantSkipNear != this.bakedSkipNear || this.depthImage == null) {
            if (this.depthImage != null) {
                this.depthImage.free();
                this.depthImage = null;
            }
            this.depthImage = createNearDepthImage(wantSkipNear);
        }
        if (wantSkipFar != this.bakedSkipFar || (!wantSkipFar && this.farDepthImage == null)) {
            if (this.farDepthImage != null) {
                this.farDepthImage.free();
                this.farDepthImage = null;
            }
            if (!wantSkipFar) {
                this.farDepthImage = createFarDepthImage();
            }
        }
        if (wantSkipColored != this.bakedSkipColored || this.coloredShadowImage == null) {
            if (this.coloredShadowImage != null) {
                this.coloredShadowImage.free();
                this.coloredShadowImage = null;
            }
            this.coloredShadowImage = createColoredShadowImage(wantSkipColored);
        }

        this.bakedSkipNear = wantSkipNear;
        this.bakedSkipFar = wantSkipFar;
        this.bakedSkipColored = wantSkipColored;
        resetTracking();

        String modeLabel = wantSkipNear
                ? (wantSkipFar ? "FULL-RT skip" : "FULL-RT + Far CSM")
                : (wantSkipFar ? "HYBRID near-only" : (wantSkipColored ? "HYBRID + Far CSM" : "FULL CSM"));
        Initializer.LOGGER.info(
                "[ShadowMap] Synced shadow resources for RT mode: {} (near={}x{}, far={}, colored={}x{})",
                modeLabel,
                this.depthImage != null ? this.depthImage.width : 0,
                this.depthImage != null ? this.depthImage.height : 0,
                this.farDepthImage != null ? (this.farDepthImage.width + "x" + this.farDepthImage.height) : "null",
                this.coloredShadowImage != null ? this.coloredShadowImage.width : 0,
                this.coloredShadowImage != null ? this.coloredShadowImage.height : 0
        );
    }

    public void resizeNearCascade(int newResolution) {
        resizeNearCascade(newResolution, false);
    }

    public void resizeNearCascade(int newResolution, boolean alreadyIdle) {
        int clamped = Math.clamp(newResolution, 1024, 8192);
        if (clamped == this.resolution && this.depthImage != null) {
            return;
        }
        this.resolution = clamped;
        if (this.bakedSkipNear) {
            return;
        }
        if (!alreadyIdle) {
            Vulkan.waitIdle();
        }
        if (this.depthImage != null) {
            this.depthImage.free();
            this.depthImage = null;
        }
        this.depthImage = createNearDepthImage(false);
        resetTracking();
    }

    private VulkanImage createNearDepthImage(boolean skipNear) {
        int dim = skipNear ? 1 : this.resolution;
        VulkanImage image = VulkanImage.builder(dim, dim)
                .setName("Hybrid ShadowMap")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        if (this.shadowSampler != VK_NULL_HANDLE) {
            image.setSampler(this.shadowSampler);
        }
        return image;
    }

    private VulkanImage createFarDepthImage() {
        VulkanImage image = VulkanImage.builder(FAR_RESOLUTION, FAR_RESOLUTION)
                .setName("Hybrid ShadowMapFar")
                .setFormat(DEPTH_FORMAT)
                .setUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(false)
                .setClamp(true)
                .createVulkanImage();
        if (this.shadowSampler != VK_NULL_HANDLE) {
            image.setSampler(this.shadowSampler);
        }
        return image;
    }

    private VulkanImage createColoredShadowImage(boolean skipFarColored) {
        int dim = skipFarColored ? 1 : COLORED_RESOLUTION;
        return VulkanImage.builder(dim, dim)
                .setName("Hybrid ColoredShadowMap")
                .setFormat(COLORED_FORMAT)
                .setUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                .setLinearFiltering(true)
                .setClamp(true)
                .createVulkanImage();
    }

    public int getResolution() {
        return this.resolution;
    }

    public VulkanImage getDepthImage() {
        return this.depthImage;
    }

    public VulkanImage getFarDepthImage() {
        return this.farDepthImage;
    }

    public Matrix4f getFarShadowVPMatrix() {
        return this.farShadowVP;
    }

    public Vector3f getFarCamOffset() {
        return this.farCamOffset;
    }

    public boolean isFarCascadeActive() {
        return this.farActive;
    }

    public boolean hasFarCascade() {
        return this.farActive;
    }

    public VulkanImage getColoredShadowImage() {
        return this.coloredShadowImage;
    }

    public boolean hasColoredShadow() {
        return this.hasColoredGlassInRange;
    }

    public boolean isSkyLightActive() {
        return this.skyLightActive;
    }

    public Matrix4f getShadowVPMatrix() {
        return this.shadowVP;
    }

    public Vector3f getSunDirection() {
        return this.sunDirection;
    }

    public Vector3f getSunColor() {
        return this.sunColor;
    }

    public float getSunIntensity() {
        return this.sunIntensity;
    }

    public float getRawSunElevation() {
        return this.rawSunElevation;
    }

    public CelestialState getCelestialState() {
        return this.celestialState;
    }

    public void setCelestialState(CelestialState celestialState) {
        if (celestialState != null) {
            this.celestialState = celestialState;
        }
    }

    public void setFrameContext(FrameLightingContext frameContext) {
        this.frameContext = frameContext;
    }

    public static MappedBuffer getShadowVP() {
        return HybridUniformBank.getShadowVP();
    }

    public int getProxyCount() {
        return this.lastProxyCount;
    }

    public long getProxyDataPtr() {
        return this.lastProxyDataPtr;
    }
}
