package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.longs.Long2LongOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectLinkedOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.vulkan.GpuPassProfiler;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.Buffer;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import net.vulkanmod.vulkan.shader.ComputePipeline;
import net.vulkanmod.vulkan.shader.descriptor.ImageDescriptor;
import net.vulkanmod.vulkan.shader.descriptor.StorageBufferDescriptor;
import net.vulkanmod.vulkan.texture.VulkanImage;
import org.lwjgl.system.MemoryStack;
import org.lwjgl.system.MemoryUtil;
import org.lwjgl.vulkan.VkBufferCopy;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2;
import org.lwjgl.vulkan.VkBufferMemoryBarrier2KHR;
import org.lwjgl.vulkan.VkCommandBuffer;
import org.lwjgl.vulkan.VkDependencyInfo;

import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;

import static org.lwjgl.system.MemoryStack.stackPush;
import static org.lwjgl.vulkan.KHRSynchronization2.*;
import static org.lwjgl.vulkan.VK10.*;

/**
 * Gathers active {@code EmissiveBlock}s around the camera into {@code EmissiveLights}
 * and builds the toroidal {@code 64x32x64} (2x2x2-block cell) {@code LightGrid} SSBO via
 * {@code light_grid_build.comp}.
 *
 * <p>In parallel it fills a per-frame host-mapped {@code EmissiveFogBuf} holding
 * {@code vec4(strength, radius, 0, 0)} per light index (from each emissive block's fog
 * profile) for {@code block_fog_volume_update.comp}. Surface lighting/GI keep reading the
 * unmodified {@code EmissiveLightsBuf}.</p>
 */
public class LightGridManager {

    private static final int GRID_XZ = HybridConfig.LIGHT_GRID_XZ;
    private static final int GRID_Y = HybridConfig.LIGHT_GRID_Y;
    private static final int CELL_SIZE = HybridConfig.LIGHT_GRID_CELL_SIZE;
    private static final int ORIGIN_SNAP_CELLS = 8; // 16-block snap -> 8x fewer rebuilds while walking
    private static final int ORIGIN_SNAP_BLOCKS = CELL_SIZE * ORIGIN_SNAP_CELLS;
    private static final int ORIGIN_SNAP_CELLS_Y = 4; // 8-block vertical snap matching +/-8 block Y hysteresis
    private static final int ORIGIN_SNAP_BLOCKS_Y = CELL_SIZE * ORIGIN_SNAP_CELLS_Y;
    private static final int ORIGIN_HYSTERESIS_XZ_BLOCKS = 16;
    private static final int ORIGIN_HYSTERESIS_Y_BLOCKS = 8;
    private static final float MAX_EMISSIVE_RADIUS = 32.0f;
    private static final int LIGHT_GATHER_BORDER_BLOCKS = 32;
    private static final int BUILD_PARAMS_BYTES = 12 * Integer.BYTES;
    private static final int VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES = 12;
    private static final long NEAR_VOXEL_MISSING_KEY = Long.MIN_VALUE;
    private static final long NEAR_VOXEL_UNCOMPILED_REV = Long.MIN_VALUE + 1L;
    private static final int CELL_INTS = HybridConfig.LIGHT_GRID_CELL_INTS;
    private static final int MAX_LIGHTS = HybridConfig.MAX_EMISSIVE_LIGHTS;

    private static final float[] SRGB_TO_LINEAR_LUT = new float[256];
    static {
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            SRGB_TO_LINEAR_LUT[i] = (float) (c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4));
        }
    }

    // 64 bytes (16 uint32/float words) per EmissiveLight (std430 EmissiveLightPatch):
    //   [0..3]  vec4 posAndRadius     (xyz = grid-rel exact patch center, w = radius)
    //   [4..7]  vec4 colorAndPower    (rgb = linear exitance * color, w = calibrated effective power)
    //   [8..11] vec4 normalAndArea    (xyz = unit outward normal or 0 for omni, w = emitting area A [m^2])
    //   [12..15] uvec4 tangentExtFlags (x = packHalf2x16(tx, ty), y = packHalf2x16(tz, hx),
    //                                   z = packHalf2x16(hy, fogStrength), w = flags | (fogRadiusQ88 << 16))
    private static final int LIGHT_STRUCT_WORDS = 16;
    private static final int LIGHT_STRUCT_BYTES = LIGHT_STRUCT_WORDS * Integer.BYTES;
    // 16 bytes per EmissiveFog entry: vec4(fogStrength, fogRadius, 0, 0)
    private static final int FOG_STRUCT_BYTES = 4 * Float.BYTES;
    // O(1) Walker/Vose Alias Table over EmissiveLightsBuf (16 B/entry = {prob, aliasIdx, pdfSelf, pdfAlias}
    // + 32 B header = 262,176 B <= 256 KiB -> 100% L2-resident on Turing, replacing 512 KiB LightBVH + 1 MiB dead copies).
    private static final int LIGHT_ALIAS_MAGIC = 0x4C414C53; // "LALS"
    private static final int ALIAS_HEADER_WORDS = 8;         // 32 bytes (2 x uvec4)
    private static final int ALIAS_ENTRY_WORDS = 4;          // 16 bytes (1 x uvec4)
    private static final long LIGHT_ALIAS_PACKED_BYTES =
            ((long) ALIAS_HEADER_WORDS + (long) MAX_LIGHTS * ALIAS_ENTRY_WORDS) * Integer.BYTES;
    // S3 Streaming Debounce: distant (>32 m) chunk-streaming emissive updates rebuild at most every 4 frames.
    private static final int DISTANT_STREAM_DEBOUNCE_FRAMES = 4;
    private static final double NEAR_CHANGE_RADIUS_SQ = 32.0 * 32.0;
    // Retained for ParamWriterTest / ShaderContractTest contract checks (regir_cell_update.comp is no longer dispatched).
    public static final int REGIR_PARAMS_BYTES = 64;
    public static final int REGIR_L0_CELLS = 64 * 32 * 64;
    public static final int REGIR_L1_CELLS = 32 * 32 * 32;
    public static final int REGIR_TOTAL_CELLS = REGIR_L0_CELLS + REGIR_L1_CELLS;
    public static final int REGIR_SLOTS_PER_CELL = 8;
    private static final int MAX_SECTION_CACHE_ENTRIES = 4096;
    private static final int SECTION_CACHE_EVICT_BATCH = 256;
    // Dead-slot sentinel position: outside [0,128]^3 LightGrid with radius=0 and power=0 so
    // light_grid_build.comp (dot(diffWg, diffWg) <= r*r), evalAreaLightContribAndPdf, and
    // restir_di_temporal.comp all safely skip freed slots without affecting cell (0,0,0).
    private static final int DEAD_POS_BITS = Float.floatToRawIntBits(-1.0e6f);

    public static final float DEFAULT_BLOCK_LIGHT_TINT_R = 1.0f;
    public static final float DEFAULT_BLOCK_LIGHT_TINT_G = 0.78f;
    public static final float DEFAULT_BLOCK_LIGHT_TINT_B = 0.52f;
    private static final float BLOCK_LIGHT_TINT_MAX_DIST_SQ = 16.0f * 16.0f;

    /** Incremental per-chunk emissive light cache (O(K) extraction per dirty chunk on redstone clocks). */
    private static final class ChunkLightCache {
        long revision = Long.MIN_VALUE;
        int lastUsedFrame = 0;
        int lightCount = 0;
        int[] lightWords = new int[0]; // section-local coords [0..16]
        float[] fogFloats = new float[0];

        void ensureLightCapacity(int count) {
            int words = count * LIGHT_STRUCT_WORDS;
            if (this.lightWords.length < words) {
                this.lightWords = new int[words];
            }
            int fogs = count * 4;
            if (this.fogFloats.length < fogs) {
                this.fogFloats = new float[fogs];
            }
        }
    }

    /** Tracks persistent slot indices owned by an active emissive chunk section in {@code EmissiveLightsBuf}. */
    private static final class ActiveSectionSlots {
        final long secKey;
        final int secX;
        final int secY;
        final int secZ;
        long revision = Long.MIN_VALUE;
        int lastSeenStamp = 0;
        int slotCount = 0;
        int[] slots = new int[0];
        boolean truncated = false;

        ActiveSectionSlots(long secKey, int secX, int secY, int secZ) {
            this.secKey = secKey;
            this.secX = secX;
            this.secY = secY;
            this.secZ = secZ;
        }

        void ensureCapacity(int count) {
            if (this.slots.length < count) {
                this.slots = new int[Math.max(count, this.slots.length * 2)];
            }
        }
    }

    private StorageBuffer lightGridBuffer;
    private StorageBuffer regirCellsBuffer;
    private StorageBuffer[] paramsBuffers;
    private StorageBuffer[] emissiveLightBuffers;
    private StorageBuffer[] emissiveFogBuffers;
    private Buffer[] emissiveLightStagingBuffers;
    private Buffer[] emissiveFogStagingBuffers;
    private Buffer[] aliasStagingBuffers;
    private IntBuffer[] emissiveLightStagingViews;
    private FloatBuffer[] emissiveFogStagingViews;
    private IntBuffer[] aliasStagingViews;

    private ComputePipeline buildPipeline;
    private StorageBufferDescriptor paramsDesc;
    private StorageBufferDescriptor lightsDesc;
    private StorageBufferDescriptor gridDesc;
    private ImageDescriptor voxelOccDesc;
    private ImageDescriptor voxelSupermaskDesc;

    private int gridOriginCellX;
    private int gridOriginCellY;
    private int gridOriginCellZ;
    private int activeLightCount = 0;
    private final int[] cachedLightData = new int[MAX_LIGHTS * LIGHT_STRUCT_WORDS];
    // 16 bytes per light: vec4(fogStrength, fogRadius, 0, 0) parallel to emissiveLightBuffers.
    private final float[] cachedFogData = new float[MAX_LIGHTS * 4];
    // Packed O(1) Vose Alias Table: 32 B header + MAX_LIGHTS * 16 B entries (262,176 B).
    private final int[] cachedAliasData = new int[ALIAS_HEADER_WORDS + MAX_LIGHTS * ALIAS_ENTRY_WORDS];
    private final float[] aliasWeights = new float[MAX_LIGHTS];
    private final double[] aliasScaled = new double[MAX_LIGHTS];
    private final int[] aliasSmall = new int[MAX_LIGHTS];
    private final int[] aliasLarge = new int[MAX_LIGHTS];
    private long[] frameLightSig = new long[0];
    private boolean[] dirty = new boolean[0];

    // Persistent free-list slot allocator [0, MAX_LIGHTS) keeping surviving lights at exact lightId indices
    // across 16 m grid-origin snaps and incremental chunk streaming (eliminates full-screen ReSTIR DI wipes).
    private final boolean[] slotOccupied = new boolean[MAX_LIGHTS];
    private final boolean[] slotInFreeQueue = new boolean[MAX_LIGHTS];
    private final int[] freeSlotQueue = new int[MAX_LIGHTS];
    private int freeQueueHead = 0;
    private int freeQueueTail = 0;
    private int freeQueueCount = 0;
    private int[] quarantinePrev = new int[256];
    private int quarantinePrevCount = 0;
    private int[] quarantineCurr = new int[256];
    private int quarantineCurrCount = 0;
    private int lastQuarantineFrame = Integer.MIN_VALUE;
    private int highWaterCount = 0;
    private int liveLightCount = 0;
    private int sectionScanStamp = 0;

    private final Long2ObjectOpenHashMap<ActiveSectionSlots> activeSectionSlots = new Long2ObjectOpenHashMap<>(256);
    private final Long2ObjectLinkedOpenHashMap<ChunkLightCache> chunkLightCache = new Long2ObjectLinkedOpenHashMap<>(512);
    private final ArrayList<RenderSection> pendingNewSections = new ArrayList<>(64);
    private long[] evictKeysScratch = new long[128];
    private boolean[] matchedOldSlotScratch = new boolean[64];
    private int[] newSlotIdsScratch = new int[64];
    private int cacheFrameCounter = 0;
    private int updateFrameCounter = 0;
    private int lastRebuildFrame = -DISTANT_STREAM_DEBOUNCE_FRAMES;

    private final ArrayList<RenderSection> activeEmissiveSections = new ArrayList<>(128);
    private double[] activeEmissiveDistSq = new double[256];
    private int lastOriginCellX = Integer.MIN_VALUE;
    private int lastOriginCellY = Integer.MIN_VALUE;
    private int lastOriginCellZ = Integer.MIN_VALUE;
    private int lastVoxelOriginBlockX = Integer.MIN_VALUE;
    private int lastVoxelOriginBlockY = Integer.MIN_VALUE;
    private int lastVoxelOriginBlockZ = Integer.MIN_VALUE;
    private boolean pendingVoxelVisRebuild = false;
    private boolean pendingNearVoxelVisRebuild = false;
    private int lastVoxelGridRebuildFrame = -VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES;
    private final Long2LongOpenHashMap nearVoxelRevs = new Long2LongOpenHashMap(256);
    {
        this.nearVoxelRevs.defaultReturnValue(NEAR_VOXEL_MISSING_KEY);
    }
    private boolean nearVoxelSeeded = false;
    private int nearVoxelSeedCamSecX = Integer.MIN_VALUE;
    private int nearVoxelSeedCamSecY = Integer.MIN_VALUE;
    private int nearVoxelSeedCamSecZ = Integer.MIN_VALUE;
    private long lastEmissiveChangeGen = -1L;
    private long lastSignature = Long.MIN_VALUE;
    // Epoch incremented ONLY on full pool reset / dimension change (keeps RESTIR_FLAG_STATIC_IDS_VALID = 1 during normal play).
    private long lightLayoutGen = 0L;
    // Incremented ONLY when an emissive section within 32 m is added/edited/removed (gates GiManager full-rate refresh).
    private long nearEmissiveEditGen = 0L;
    private int lastUploadedLightCount = -1;
    private boolean builtOnce = false;
    private boolean clearedOnce = false;
    private boolean regirClearedOnce = false;
    private boolean regirBuiltOnce = false;
    private boolean regirNeedsFullRebuild = true;
    private boolean regirDispatchedThisFrame = false;
    private int regirFrameCounter = 0;

    public void init(int framesNum) {
        long gridBytes = (long) HybridConfig.LIGHT_GRID_CELL_COUNT * CELL_INTS * Integer.BYTES;
        this.lightGridBuffer = new StorageBuffer("Hybrid LightGrid", gridBytes, MemoryTypes.GPU_MEM);
        // Repurposed as packed O(1) Vose Alias Table + 32 B header (256 KiB -> L2-resident) for
        // disjoint 2-stratum unbiased RIS in restir_di_temporal.comp (binding 14).
        this.regirCellsBuffer = new StorageBuffer(
                "Hybrid LightAliasTable", LIGHT_ALIAS_PACKED_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);

        this.paramsDesc = new StorageBufferDescriptor(0, "LightGridParams", VK_SHADER_STAGE_COMPUTE_BIT);
        this.lightsDesc = new StorageBufferDescriptor(1, "EmissiveLightsBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.gridDesc = new StorageBufferDescriptor(2, "LightGridBuf", VK_SHADER_STAGE_COMPUTE_BIT);
        this.voxelOccDesc = new ImageDescriptor(3, "usampler3D", "voxelOccupancy", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        this.voxelSupermaskDesc = new ImageDescriptor(4, "usampler3D", "voxelSupermask", VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);

        this.buildPipeline = ComputePipeline.builder("light_grid_build")
                .setShaderResource("/assets/vulkanmod/shaders/hybrid/light_grid_build.comp")
                .addStorageBuffer(this.paramsDesc)
                .addStorageBuffer(this.lightsDesc)
                .addStorageBuffer(this.gridDesc)
                .addImageDescriptor(this.voxelOccDesc)
                .addImageDescriptor(this.voxelSupermaskDesc)
                .build();

        allocatePerFrameBuffers(framesNum);
    }

    private void allocatePerFrameBuffers(int framesNum) {
        this.paramsBuffers = new StorageBuffer[framesNum];
        this.emissiveLightBuffers = new StorageBuffer[framesNum];
        this.emissiveFogBuffers = new StorageBuffer[framesNum];
        this.emissiveLightStagingBuffers = new Buffer[framesNum];
        this.emissiveFogStagingBuffers = new Buffer[framesNum];
        this.aliasStagingBuffers = new Buffer[framesNum];
        this.emissiveLightStagingViews = new IntBuffer[framesNum];
        this.emissiveFogStagingViews = new FloatBuffer[framesNum];
        this.aliasStagingViews = new IntBuffer[framesNum];
        this.frameLightSig = new long[framesNum];
        this.dirty = new boolean[framesNum];
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        Arrays.fill(this.dirty, true);
        long lightsBytes = (long) MAX_LIGHTS * LIGHT_STRUCT_BYTES;
        long fogBytes = (long) MAX_LIGHTS * FOG_STRUCT_BYTES;
        for (int i = 0; i < framesNum; i++) {
            this.paramsBuffers[i] = new StorageBuffer("Hybrid LightGridParams_" + i, BUILD_PARAMS_BYTES, MemoryTypes.HOST_MEM);
            this.emissiveLightBuffers[i] = new StorageBuffer(
                    "Hybrid EmissiveLights_" + i, lightsBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
            this.emissiveFogBuffers[i] = new StorageBuffer(
                    "Hybrid EmissiveFog_" + i, fogBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryTypes.GPU_MEM);
            Buffer lightStaging = new Buffer(
                    "Hybrid EmissiveLightsStaging_" + i, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            lightStaging.createBuffer(lightsBytes);
            this.emissiveLightStagingBuffers[i] = lightStaging;
            this.emissiveLightStagingViews[i] = lightStaging.getDataPtr() != 0L
                    ? MemoryUtil.memIntBuffer(lightStaging.getDataPtr(), MAX_LIGHTS * LIGHT_STRUCT_WORDS)
                    : null;
            Buffer fogStaging = new Buffer(
                    "Hybrid EmissiveFogStaging_" + i, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            fogStaging.createBuffer(fogBytes);
            this.emissiveFogStagingBuffers[i] = fogStaging;
            this.emissiveFogStagingViews[i] = fogStaging.getDataPtr() != 0L
                    ? MemoryUtil.memFloatBuffer(fogStaging.getDataPtr(), MAX_LIGHTS * 4)
                    : null;
            Buffer aliasStaging = new Buffer(
                    "Hybrid LightAliasStaging_" + i, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, MemoryTypes.HOST_MEM);
            aliasStaging.createBuffer(LIGHT_ALIAS_PACKED_BYTES);
            this.aliasStagingBuffers[i] = aliasStaging;
            this.aliasStagingViews[i] = aliasStaging.getDataPtr() != 0L
                    ? MemoryUtil.memIntBuffer(aliasStaging.getDataPtr(), ALIAS_HEADER_WORDS + MAX_LIGHTS * ALIAS_ENTRY_WORDS)
                    : null;
        }
    }

    public void recreateForFrames(int newFramesNum) {
        freePerFrameBuffers();
        allocatePerFrameBuffers(newFramesNum);
        this.builtOnce = false;
        this.regirNeedsFullRebuild = true;
        this.lastUploadedLightCount = -1;
        this.lastRebuildFrame = this.updateFrameCounter - DISTANT_STREAM_DEBOUNCE_FRAMES;
        this.pendingVoxelVisRebuild = false;
        this.pendingNearVoxelVisRebuild = false;
        this.lastVoxelGridRebuildFrame = this.updateFrameCounter - VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES;
    }

    public void resetTracking() {
        this.builtOnce = false;
        this.clearedOnce = false;
        this.regirClearedOnce = false;
        this.regirBuiltOnce = false;
        this.regirNeedsFullRebuild = true;
        this.regirDispatchedThisFrame = false;
        this.lastOriginCellX = Integer.MIN_VALUE;
        this.lastOriginCellY = Integer.MIN_VALUE;
        this.lastOriginCellZ = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockX = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockY = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockZ = Integer.MIN_VALUE;
        this.pendingVoxelVisRebuild = false;
        this.pendingNearVoxelVisRebuild = false;
        this.lastVoxelGridRebuildFrame = this.updateFrameCounter - VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES;
        this.nearVoxelRevs.clear();
        this.nearVoxelSeeded = false;
        this.nearVoxelSeedCamSecX = Integer.MIN_VALUE;
        this.nearVoxelSeedCamSecY = Integer.MIN_VALUE;
        this.nearVoxelSeedCamSecZ = Integer.MIN_VALUE;
        this.lastEmissiveChangeGen = -1L;
        this.lastSignature = Long.MIN_VALUE;
        this.lightLayoutGen++;
        this.nearEmissiveEditGen++;
        this.lastUploadedLightCount = -1;
        this.activeLightCount = 0;
        this.lastRebuildFrame = this.updateFrameCounter - DISTANT_STREAM_DEBOUNCE_FRAMES;
        Arrays.fill(this.frameLightSig, Long.MIN_VALUE);
        Arrays.fill(this.dirty, true);
        resetSlotPool();
        this.activeSectionSlots.clear();
        this.activeEmissiveSections.clear();
        this.pendingNewSections.clear();
        this.chunkLightCache.clear();
    }

    public void update(VkCommandBuffer cmd, int frameIndex, ClientLevel level, double camX, double camY, double camZ) {
        if (this.lightGridBuffer == null || level == null) {
            return;
        }

        if (!this.clearedOnce) {
            // Synchronize any prior frame compute/fragment reads (e.g. after teleport/dimension change)
            // before clearing lightGridBuffer with vkCmdFillBuffer.
            // PA-03: include VERTEX_SHADER (rain_streak.vsh reads LightGridBuf) in the WAR scope.
            recordLightGridBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
            );
            vkCmdFillBuffer(cmd, this.lightGridBuffer.getId(), 0L, VK_WHOLE_SIZE, 0);
            recordLightGridBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                    VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_SHADER_WRITE_BIT_KHR
            );
            this.clearedOnce = true;
        }

        this.updateFrameCounter++;

        SectionGrid sectionGrid = WorldRenderer.getInstance().getSectionGrid();
        if (sectionGrid == null) {
            return;
        }

        int camBlockX = Mth.floor(camX);
        int camBlockY = Mth.floor(camY);
        int camBlockZ = Mth.floor(camZ);

        int originCellX;
        int originCellY;
        int originCellZ;
        if (this.lastOriginCellX != Integer.MIN_VALUE) {
            int centerX = this.gridOriginCellX * CELL_SIZE + 64;
            int centerY = this.gridOriginCellY * CELL_SIZE + 32;
            int centerZ = this.gridOriginCellZ * CELL_SIZE + 64;
            originCellX = (Math.abs(camBlockX - centerX) <= ORIGIN_HYSTERESIS_XZ_BLOCKS)
                    ? this.gridOriginCellX
                    : Math.floorDiv(camBlockX - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
            originCellY = (Math.abs(camBlockY - centerY) <= ORIGIN_HYSTERESIS_Y_BLOCKS)
                    ? this.gridOriginCellY
                    : Math.floorDiv(camBlockY - 32 + (ORIGIN_SNAP_BLOCKS_Y >> 1), ORIGIN_SNAP_BLOCKS_Y) * ORIGIN_SNAP_CELLS_Y;
            originCellZ = (Math.abs(camBlockZ - centerZ) <= ORIGIN_HYSTERESIS_XZ_BLOCKS)
                    ? this.gridOriginCellZ
                    : Math.floorDiv(camBlockZ - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        } else {
            originCellX = Math.floorDiv(camBlockX - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
            originCellY = Math.floorDiv(camBlockY - 32 + (ORIGIN_SNAP_BLOCKS_Y >> 1), ORIGIN_SNAP_BLOCKS_Y) * ORIGIN_SNAP_CELLS_Y;
            originCellZ = Math.floorDiv(camBlockZ - 64 + (ORIGIN_SNAP_BLOCKS >> 1), ORIGIN_SNAP_BLOCKS) * ORIGIN_SNAP_CELLS;
        }

        int camSecX = camBlockX >> 4;
        int camSecY = camBlockY >> 4;
        int camSecZ = camBlockZ >> 4;

        HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
        VoxelWorldManager voxelMgr = (hwr != null) ? hwr.getVoxelWorldManager() : null;
        boolean voxelUploadedThisFrame = (voxelMgr != null) && (voxelMgr.getLastBatchCount() > 0);
        boolean voxelOriginMoved = (voxelMgr != null) && (this.lastVoxelOriginBlockX != voxelMgr.getOriginBlockX()
                || this.lastVoxelOriginBlockY != voxelMgr.getOriginBlockY()
                || this.lastVoxelOriginBlockZ != voxelMgr.getOriginBlockZ());
        boolean nearVoxelEdited = updateNearVoxelTracking(
                sectionGrid, level, camSecX, camSecY, camSecZ, camX, camY, camZ, voxelUploadedThisFrame);
        if (nearVoxelEdited) {
            this.pendingVoxelVisRebuild = true;
            this.pendingNearVoxelVisRebuild = true;
        } else if (voxelUploadedThisFrame || voxelOriginMoved) {
            this.pendingVoxelVisRebuild = true;
        }

        long curEmissiveChangeGen = VoxelSectionData.getEmissiveChangeGeneration();
        boolean originMoved = this.lastOriginCellX != originCellX
                || this.lastOriginCellY != originCellY
                || this.lastOriginCellZ != originCellZ;
        if (this.clearedOnce && this.builtOnce && !originMoved && this.lastEmissiveChangeGen == curEmissiveChangeGen) {
            syncPerFrameLightsBuffer(cmd, frameIndex);
            maybeRebuildLightGridForVoxelChanges(cmd, frameIndex, voxelMgr);
            return;
        }

        int originBlockX = originCellX * CELL_SIZE;
        int originBlockY = originCellY * CELL_SIZE;
        int originBlockZ = originCellZ * CELL_SIZE;

        // Include +/-24 block border around the 128x64x128 LightGrid so distant bright emitters (radius up to 24m) reach edge cells.
        int minSecX = Math.floorDiv(originBlockX - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecX = Math.floorDiv(originBlockX + 128 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);
        int minSecY = Math.floorDiv(originBlockY - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecY = Math.floorDiv(originBlockY + 64 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);
        int minSecZ = Math.floorDiv(originBlockZ - LIGHT_GATHER_BORDER_BLOCKS, 16);
        int maxSecZ = Math.floorDiv(originBlockZ + 128 + LIGHT_GATHER_BORDER_BLOCKS - 1, 16);

        int levelMinSecY = level.getMinSectionY();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;
        int clampedMinSecX = Math.max(minSecX, camSecX - gridHalfWidth);
        int clampedMaxSecX = Math.min(maxSecX, camSecX + gridHalfWidth);
        int clampedMinSecZ = Math.max(minSecZ, camSecZ - gridHalfWidth);
        int clampedMaxSecZ = Math.min(maxSecZ, camSecZ + gridHalfWidth);
        int clampedMinSecY = Math.max(minSecY, levelMinSecY);
        int clampedMaxSecY = Math.min(maxSecY, levelMinSecY + sectionGrid.getGridHeight() - 1);

        long sig = 1469598103934665603L;
        sig = (sig ^ originCellX) * 1099511628211L;
        sig = (sig ^ originCellY) * 1099511628211L;
        sig = (sig ^ originCellZ) * 1099511628211L;

        this.activeEmissiveSections.clear();
        boolean nearDirty = false;
        for (int sy = clampedMinSecY; sy <= clampedMaxSecY; sy++) {
            int localSy = sy - levelMinSecY;
            int expectedY = sy << 4;
            for (int sz = clampedMinSecZ; sz <= clampedMaxSecZ; sz++) {
                int expectedZ = sz << 4;
                for (int sx = clampedMinSecX; sx <= clampedMaxSecX; sx++) {
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, localSy, sz);
                    if (section == null || section.xOffset != (sx << 4) || section.yOffset != expectedY || section.zOffset != expectedZ) {
                        continue;
                    }
                    VoxelSectionData vox = section.getVoxelSectionData();
                    boolean hasLights = vox != null && (vox.hasPatches() || vox.emissiveCount() > 0);
                    if (hasLights) {
                        this.activeEmissiveSections.add(section);
                        long packedCoord = ((long) (sx & 0xFFFFF) << 40) | ((long) (sy & 0xFFFFF) << 20) | (sz & 0xFFFFF);
                        sig = (sig ^ packedCoord) * 1099511628211L;
                        sig = (sig ^ vox.revision) * 1099511628211L;
                        if (!nearDirty && isSectionWithin32m(section, camX, camY, camZ)) {
                            long secKey = packSectionCoordKey(sx, sy, sz);
                            ActiveSectionSlots existing = this.activeSectionSlots.get(secKey);
                            if (existing == null || existing.revision != vox.revision) {
                                nearDirty = true;
                            }
                        }
                    } else if (!nearDirty && isSectionWithin32m(section, camX, camY, camZ)) {
                        long secKey = packSectionCoordKey(sx, sy, sz);
                        ActiveSectionSlots existing = this.activeSectionSlots.get(secKey);
                        if (existing != null && existing.slotCount > 0) {
                            nearDirty = true;
                        }
                    }
                }
            }
        }

        if (this.builtOnce && !originMoved && sig == this.lastSignature) {
            this.lastOriginCellX = originCellX;
            this.lastOriginCellY = originCellY;
            this.lastOriginCellZ = originCellZ;
            this.lastEmissiveChangeGen = curEmissiveChangeGen;
            this.activeEmissiveSections.clear();
            syncPerFrameLightsBuffer(cmd, frameIndex);
            maybeRebuildLightGridForVoxelChanges(cmd, frameIndex, voxelMgr);
            return;
        }

        // S3 Streaming Debounce: when only distant (>32 m) chunks changed and the 16 m grid origin did
        // not shift, coalesce full LightGrid + Alias Table rebuilds to at most once every 4 frames.
        // Keep lastEmissiveChangeGen un-advanced so queued distant updates are picked up on frame +4.
        if (this.builtOnce && !originMoved && !nearDirty
                && (this.updateFrameCounter - this.lastRebuildFrame) < DISTANT_STREAM_DEBOUNCE_FRAMES) {
            this.activeEmissiveSections.clear();
            syncPerFrameLightsBuffer(cmd, frameIndex);
            maybeRebuildLightGridForVoxelChanges(cmd, frameIndex, voxelMgr);
            return;
        }

        boolean hadPrevOrigin = this.builtOnce && this.lastOriginCellX != Integer.MIN_VALUE;
        int prevOriginBlockX = this.gridOriginCellX * CELL_SIZE;
        int prevOriginBlockY = this.gridOriginCellY * CELL_SIZE;
        int prevOriginBlockZ = this.gridOriginCellZ * CELL_SIZE;

        this.lastOriginCellX = originCellX;
        this.lastOriginCellY = originCellY;
        this.lastOriginCellZ = originCellZ;
        this.lastEmissiveChangeGen = curEmissiveChangeGen;
        this.lastRebuildFrame = this.updateFrameCounter;

        this.gridOriginCellX = originCellX;
        this.gridOriginCellY = originCellY;
        this.gridOriginCellZ = originCellZ;
        this.lastSignature = sig;
        this.builtOnce = true;

        boolean evictedNear = updatePersistentLightSlots(
                originBlockX, originBlockY, originBlockZ,
                hadPrevOrigin && originMoved,
                prevOriginBlockX, prevOriginBlockY, prevOriginBlockZ,
                camX, camY, camZ
        );
        this.activeEmissiveSections.clear();

        int count = this.highWaterCount;
        this.activeLightCount = count;
        if (nearDirty || evictedNear) {
            this.nearEmissiveEditGen++;
        }
        // NOTE: Do NOT increment lightLayoutGen here! Persistent slot IDs guarantee surviving lights
        // keep their exact lightId across 16 m origin snaps and incremental chunk streaming.
        this.regirNeedsFullRebuild = true;

        // Empty-world fast path: lightGridBuffer is already all zeros, so skip staging upload,
        // barriers, and light_grid_build.comp dispatch while keeping CPU gridOriginCellX/Y/Z current.
        if (count == 0 && this.lastUploadedLightCount == 0 && this.clearedOnce) {
            this.pendingVoxelVisRebuild = false;
            this.pendingNearVoxelVisRebuild = false;
            return;
        }

        Arrays.fill(this.dirty, true);
        syncPerFrameLightsBuffer(cmd, frameIndex);
        dispatchLightGridBuild(cmd, frameIndex, originCellX, originCellY, originCellZ, count, voxelMgr);
        this.lastUploadedLightCount = count;
    }

    /**
     * Tracks {@code VoxelSectionData.revision} for sections within 32 m of the camera (zero-alloc)
     * so nearby block edits trigger immediate {@code light_grid_build.comp} visibility updates while
     * distant ({@code > 32 m}) streaming voxel uploads debounce for {@value #VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES} frames.
     */
    private boolean updateNearVoxelTracking(
            SectionGrid sectionGrid,
            ClientLevel level,
            int camSecX, int camSecY, int camSecZ,
            double camX, double camY, double camZ,
            boolean checkEdits
    ) {
        boolean camSecChanged = !this.nearVoxelSeeded
                || this.nearVoxelSeedCamSecX != camSecX
                || this.nearVoxelSeedCamSecY != camSecY
                || this.nearVoxelSeedCamSecZ != camSecZ;
        if (!checkEdits && !camSecChanged) {
            return false;
        }
        int levelMinSecY = level.getMinSectionY();
        int gridHeight = sectionGrid.getGridHeight();
        int gridHalfWidth = (sectionGrid.getGridWidth() - 1) >> 1;
        int minSy = Math.max(camSecY - 2, levelMinSecY);
        int maxSy = Math.min(camSecY + 2, levelMinSecY + gridHeight - 1);
        int radiusXZ = Math.min(2, gridHalfWidth);
        int minSx = camSecX - radiusXZ;
        int maxSx = camSecX + radiusXZ;
        int minSz = camSecZ - radiusXZ;
        int maxSz = camSecZ + radiusXZ;

        boolean nearEdited = false;
        for (int sy = minSy; sy <= maxSy; sy++) {
            int localSy = sy - levelMinSecY;
            int expectedY = sy << 4;
            for (int sz = minSz; sz <= maxSz; sz++) {
                int expectedZ = sz << 4;
                for (int sx = minSx; sx <= maxSx; sx++) {
                    int expectedX = sx << 4;
                    if (!isBlockBoxWithin32m(expectedX, expectedY, expectedZ, camX, camY, camZ)) {
                        continue;
                    }
                    RenderSection section = sectionGrid.getSectionAtSectionPos(sx, localSy, sz);
                    long rev = NEAR_VOXEL_UNCOMPILED_REV;
                    if (section != null
                            && section.xOffset == expectedX
                            && section.yOffset == expectedY
                            && section.zOffset == expectedZ) {
                        VoxelSectionData vox = section.getVoxelSectionData();
                        if (vox != null) {
                            rev = vox.revision;
                        }
                    }
                    long secKey = packSectionCoordKey(sx, sy, sz);
                    long prevRev = this.nearVoxelRevs.put(secKey, rev);
                    if (checkEdits && this.nearVoxelSeeded && prevRev != NEAR_VOXEL_MISSING_KEY && prevRev != rev) {
                        nearEdited = true;
                    }
                }
            }
        }
        if (this.nearVoxelRevs.size() > 2048) {
            this.nearVoxelRevs.clear();
            for (int sy = minSy; sy <= maxSy; sy++) {
                int localSy = sy - levelMinSecY;
                int expectedY = sy << 4;
                for (int sz = minSz; sz <= maxSz; sz++) {
                    int expectedZ = sz << 4;
                    for (int sx = minSx; sx <= maxSx; sx++) {
                        int expectedX = sx << 4;
                        if (!isBlockBoxWithin32m(expectedX, expectedY, expectedZ, camX, camY, camZ)) {
                            continue;
                        }
                        RenderSection section = sectionGrid.getSectionAtSectionPos(sx, localSy, sz);
                        long rev = NEAR_VOXEL_UNCOMPILED_REV;
                        if (section != null
                                && section.xOffset == expectedX
                                && section.yOffset == expectedY
                                && section.zOffset == expectedZ) {
                            VoxelSectionData vox = section.getVoxelSectionData();
                            if (vox != null) {
                                rev = vox.revision;
                            }
                        }
                        this.nearVoxelRevs.put(packSectionCoordKey(sx, sy, sz), rev);
                    }
                }
            }
        }
        this.nearVoxelSeeded = true;
        this.nearVoxelSeedCamSecX = camSecX;
        this.nearVoxelSeedCamSecY = camSecY;
        this.nearVoxelSeedCamSecZ = camSecZ;
        return nearEdited;
    }

    private void maybeRebuildLightGridForVoxelChanges(
            VkCommandBuffer cmd,
            int frameIndex,
            VoxelWorldManager voxelMgr
    ) {
        if (!this.pendingVoxelVisRebuild || this.activeLightCount <= 0 || voxelMgr == null) {
            return;
        }
        // Nearby (<= 32 m) block edits rebuild immediately; distant (> 32 m) voxel uploads debounce 12 frames.
        if (!this.pendingNearVoxelVisRebuild
                && (this.updateFrameCounter - this.lastVoxelGridRebuildFrame) < VOXEL_VIS_REBUILD_DEBOUNCE_FRAMES) {
            return;
        }
        dispatchLightGridBuild(
                cmd, frameIndex,
                this.gridOriginCellX, this.gridOriginCellY, this.gridOriginCellZ,
                this.activeLightCount, voxelMgr
        );
    }

    private void dispatchLightGridBuild(
            VkCommandBuffer cmd,
            int frameIndex,
            int originCellX,
            int originCellY,
            int originCellZ,
            int count,
            VoxelWorldManager voxelMgr
    ) {
        VulkanImage voxelOcc = (voxelMgr != null) ? voxelMgr.getVoxelOccupancy() : null;
        VulkanImage voxelSupermask = (voxelMgr != null) ? voxelMgr.getVoxelSupermask() : null;
        if (voxelOcc == null || voxelSupermask == null) {
            return;
        }

        int originBlockX = originCellX * CELL_SIZE;
        int originBlockY = originCellY * CELL_SIZE;
        int originBlockZ = originCellZ * CELL_SIZE;
        int voxelOriginBlockX = voxelMgr.getOriginBlockX();
        int voxelOriginBlockY = voxelMgr.getOriginBlockY();
        int voxelOriginBlockZ = voxelMgr.getOriginBlockZ();

        StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];
        StorageBuffer paramsBuf = this.paramsBuffers[frameIndex];
        long paramsPtr = paramsBuf.getDataPtr();
        MemoryUtil.memPutInt(paramsPtr, originCellX);
        MemoryUtil.memPutInt(paramsPtr + 4L, originCellY);
        MemoryUtil.memPutInt(paramsPtr + 8L, originCellZ);
        MemoryUtil.memPutInt(paramsPtr + 12L, count);
        MemoryUtil.memPutInt(paramsPtr + 16L, originBlockX - voxelOriginBlockX);
        MemoryUtil.memPutInt(paramsPtr + 20L, originBlockY - voxelOriginBlockY);
        MemoryUtil.memPutInt(paramsPtr + 24L, originBlockZ - voxelOriginBlockZ);
        MemoryUtil.memPutInt(paramsPtr + 28L, 1);
        MemoryUtil.memPutInt(paramsPtr + 32L, voxelOriginBlockX & 127);
        MemoryUtil.memPutInt(paramsPtr + 36L, voxelOriginBlockY & 127);
        MemoryUtil.memPutInt(paramsPtr + 40L, voxelOriginBlockZ & 127);
        MemoryUtil.memPutInt(paramsPtr + 44L, 0);

        GpuPassProfiler.beginCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);
        Renderer.pushDebugSection("Hybrid_LightGrid");

        this.paramsDesc.setBuffer(paramsBuf);
        this.lightsDesc.setBuffer(lightsBuf);
        this.gridDesc.setBuffer(this.lightGridBuffer);
        this.voxelOccDesc.setImage(voxelOcc);
        this.voxelSupermaskDesc.setImage(voxelSupermask);

        recordLightGridBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR
        );

        this.buildPipeline.dispatch(cmd, frameIndex, GRID_XZ / 4, GRID_Y / 4, GRID_XZ / 4);

        recordLightGridBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                        | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR
        );

        Renderer.popDebugSection();
        GpuPassProfiler.endCurrentPass(GpuPassProfiler.Pass.LIGHT_GRID);

        this.lastVoxelOriginBlockX = voxelOriginBlockX;
        this.lastVoxelOriginBlockY = voxelOriginBlockY;
        this.lastVoxelOriginBlockZ = voxelOriginBlockZ;
        this.pendingVoxelVisRebuild = false;
        this.pendingNearVoxelVisRebuild = false;
        this.lastVoxelGridRebuildFrame = this.updateFrameCounter;
    }

    private void recordLightGridBarrier(VkCommandBuffer cmd, long srcStage, long srcAccess, long dstStage, long dstAccess) {
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
            barrier.sType$Default();
            barrier.srcStageMask(srcStage);
            barrier.srcAccessMask(srcAccess);
            barrier.dstStageMask(dstStage);
            barrier.dstAccessMask(dstAccess);
            barrier.srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED);
            barrier.buffer(this.lightGridBuffer.getId());
            barrier.offset(0L);
            barrier.size(VK_WHOLE_SIZE);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pBufferMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }
    }

    private static boolean isSectionWithin32m(RenderSection section, double camX, double camY, double camZ) {
        return isBlockBoxWithin32m(section.xOffset, section.yOffset, section.zOffset, camX, camY, camZ);
    }

    private static boolean isBlockBoxWithin32m(int secX, int secY, int secZ, double camX, double camY, double camZ) {
        double clX = Math.clamp(camX, secX, secX + 16.0);
        double clY = Math.clamp(camY, secY, secY + 16.0);
        double clZ = Math.clamp(camZ, secZ, secZ + 16.0);
        double dx = camX - clX;
        double dy = camY - clY;
        double dz = camZ - clZ;
        return (dx * dx + dy * dy + dz * dz) <= NEAR_CHANGE_RADIUS_SQ;
    }

    private void populateAliasStagingBuffer(int frameIndex) {
        Buffer aliasStaging = this.aliasStagingBuffers[frameIndex];
        long aliasStagingPtr = aliasStaging.getDataPtr();
        int count = this.activeLightCount;
        int totalWords = ALIAS_HEADER_WORDS + Math.max(count, 0) * ALIAS_ENTRY_WORDS;

        IntBuffer aliasView = this.aliasStagingViews != null ? this.aliasStagingViews[frameIndex] : null;
        if (aliasView != null) {
            aliasView.clear();
            aliasView.put(this.cachedAliasData, 0, totalWords);
        } else {
            int[] src = this.cachedAliasData;
            for (int i = 0; i < totalWords; i++) {
                MemoryUtil.memPutInt(aliasStagingPtr + ((long) i << 2), src[i]);
            }
        }
    }

    private void syncPerFrameLightsBuffer(VkCommandBuffer cmd, int frameIndex) {
        if (this.emissiveLightBuffers == null || this.emissiveFogBuffers == null
                || this.emissiveLightStagingBuffers == null || this.emissiveFogStagingBuffers == null
                || frameIndex < 0
                || frameIndex >= this.emissiveLightBuffers.length
                || frameIndex >= this.emissiveFogBuffers.length) {
            return;
        }
        if (!this.dirty[frameIndex] && this.frameLightSig[frameIndex] == this.lastSignature) {
            return;
        }
        Buffer lightStaging = this.emissiveLightStagingBuffers[frameIndex];
        Buffer fogStaging = this.emissiveFogStagingBuffers[frameIndex];
        StorageBuffer lightsBuf = this.emissiveLightBuffers[frameIndex];
        StorageBuffer fogBuf = this.emissiveFogBuffers[frameIndex];

        long lightStagingPtr = lightStaging.getDataPtr();
        long fogStagingPtr = fogStaging.getDataPtr();
        int count = this.activeLightCount;
        if (count > 0) {
            IntBuffer lightView = this.emissiveLightStagingViews != null ? this.emissiveLightStagingViews[frameIndex] : null;
            if (lightView != null) {
                lightView.clear();
                lightView.put(this.cachedLightData, 0, count * LIGHT_STRUCT_WORDS);
            } else {
                int lightWords = count * LIGHT_STRUCT_WORDS;
                int[] lightSrc = this.cachedLightData;
                for (int i = 0; i < lightWords; i++) {
                    MemoryUtil.memPutInt(lightStagingPtr + ((long) i << 2), lightSrc[i]);
                }
            }
            FloatBuffer fogView = this.emissiveFogStagingViews != null ? this.emissiveFogStagingViews[frameIndex] : null;
            if (fogView != null) {
                fogView.clear();
                fogView.put(this.cachedFogData, 0, count * 4);
            } else {
                int fogFloats = count * 4;
                float[] fogSrc = this.cachedFogData;
                for (int i = 0; i < fogFloats; i++) {
                    MemoryUtil.memPutFloat(fogStagingPtr + ((long) i << 2), fogSrc[i]);
                }
            }
        } else {
            MemoryUtil.memSet(lightStagingPtr, 0, LIGHT_STRUCT_BYTES);
            MemoryUtil.memSet(fogStagingPtr, 0, FOG_STRUCT_BYTES);
        }

        long copyCount = Math.max(count, 1);
        long lightCopyBytes = copyCount * LIGHT_STRUCT_BYTES;
        long fogCopyBytes = copyCount * FOG_STRUCT_BYTES;

        try (MemoryStack stack = stackPush()) {
            VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
            copyRegion.srcOffset(0L).dstOffset(0L).size(lightCopyBytes);
            vkCmdCopyBuffer(cmd, lightStaging.getId(), lightsBuf.getId(), copyRegion);

            copyRegion.size(fogCopyBytes);
            vkCmdCopyBuffer(cmd, fogStaging.getId(), fogBuf.getId(), copyRegion);

            long dstStages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR
                    | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT_KHR
                    | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT_KHR;
            VkBufferMemoryBarrier2.Buffer barriers = VkBufferMemoryBarrier2.calloc(2, stack);
            barriers.get(0)
                    .sType$Default()
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(dstStages)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(lightsBuf.getId())
                    .offset(0L)
                    .size(lightCopyBytes);
            barriers.get(1)
                    .sType$Default()
                    .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                    .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                    .dstStageMask(dstStages)
                    .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(fogBuf.getId())
                    .offset(0L)
                    .size(fogCopyBytes);

            VkDependencyInfo depInfo = VkDependencyInfo.calloc(stack);
            depInfo.sType$Default();
            depInfo.pBufferMemoryBarriers(barriers);
            vkCmdPipelineBarrier2KHR(cmd, depInfo);
        }

        this.dirty[frameIndex] = false;
        this.frameLightSig[frameIndex] = this.lastSignature;
    }

    private void sortSectionListNearestFirst(ArrayList<RenderSection> sections, double camX, double camY, double camZ) {
        int n = sections.size();
        if (n <= 1) {
            return;
        }
        if (this.activeEmissiveDistSq.length < n) {
            this.activeEmissiveDistSq = new double[Math.max(n, this.activeEmissiveDistSq.length * 2)];
        }
        double[] dists = this.activeEmissiveDistSq;
        for (int i = 0; i < n; i++) {
            RenderSection section = sections.get(i);
            double dx = (section.xOffset + 8.0) - camX;
            double dy = (section.yOffset + 8.0) - camY;
            double dz = (section.zOffset + 8.0) - camZ;
            dists[i] = dx * dx + dy * dy + dz * dz;
        }
        // In-place O(N log N) heapsort (strictly zero heap allocations, deterministic worst-case).
        for (int i = (n >>> 1) - 1; i >= 0; i--) {
            siftDown(dists, sections, i, n);
        }
        for (int end = n - 1; end > 0; end--) {
            double maxDist = dists[0];
            RenderSection maxSec = sections.get(0);
            dists[0] = dists[end];
            sections.set(0, sections.get(end));
            dists[end] = maxDist;
            sections.set(end, maxSec);
            siftDown(dists, sections, 0, end);
        }
    }

    private static void siftDown(double[] dists, ArrayList<RenderSection> sections, int start, int end) {
        int root = start;
        double rootDist = dists[root];
        RenderSection rootSec = sections.get(root);
        while (true) {
            int child = (root << 1) + 1;
            if (child >= end) {
                break;
            }
            int right = child + 1;
            if (right < end && dists[right] > dists[child]) {
                child = right;
            }
            if (dists[child] <= rootDist) {
                break;
            }
            dists[root] = dists[child];
            sections.set(root, sections.get(child));
            root = child;
        }
        dists[root] = rootDist;
        sections.set(root, rootSec);
    }

    private static int packHalf2x16(float lo, float hi) {
        return (Float.floatToFloat16(lo) & 0xFFFF) | ((Float.floatToFloat16(hi) & 0xFFFF) << 16);
    }

    /** Matches {@code evalEmissiveLightRadius(power)} in {@code light_common.glsl}. */
    static float evalEmissiveLightRadius(float power) {
        float safePower = Math.max(power, 0.0f);
        return Math.min(MAX_EMISSIVE_RADIUS, 1.0f + 7.0f * (float) Math.sqrt(safePower));
    }

    /**
     * Calibrates area-weighted effective power ({@code colorAndPower.w}) from physical patch flux so
     * a small 2x2 px indicator LED or partial-crack low-em block (e.g., magma_block, em=3) has
     * proportionally smaller flux/power than a full 1 m^2 glowing panel while matching the existing
     * {@code 0.25} energy scale cleanly for standard high-emission blocks (em >= 8).
     */
    static float calibratePatchPower(int emission, float patchArea, float patchFlux, int flags) {
        float power;
        if ((flags & VoxelSectionData.PATCH_FLAG_OMNI_SMALL) != 0) {
            // Truly non-model omnidirectional emitters (Blocks.LIGHT, BER beacons/conduits):
            // BuildTask stores total 4*PI radiant flux -> intensity = flux / (4*PI).
            power = patchFlux / (4.0f * (float) Math.PI);
        } else if ((flags & VoxelSectionData.PATCH_FLAG_DOUBLE_SIDED) != 0) {
            // Double-sided planar emitter: BlockRenderer stores flux = 2*PI*A*em -> per-side intensity = A*em.
            power = patchFlux / (2.0f * (float) Math.PI);
        } else {
            // Single-sided planar emitter: BlockRenderer stores flux = PI*A*em -> on-axis intensity = A*em.
            power = patchFlux / (float) Math.PI;
        }
        if (emission > 0 && emission < 8) {
            // Perceptual rolloff for low-emission blocks (em <= 7) while keeping em >= 8 untouched.
            power *= (0.15f + 0.85f * (emission / 8.0f));
        }
        return Math.clamp(power, 0.02f, 250.0f);
    }

    private static long packSectionCoordKey(int sx, int sy, int sz) {
        return ((long) (sx & 0x1FFFFF) << 42) | ((long) (sy & 0x1FFFFF) << 21) | (sz & 0x1FFFFFL);
    }

    private static void storeLocalLightWords(
            int[] dst, float[] dstFog, int index,
            float localX, float localY, float localZ, float radius,
            float r, float g, float b, float power,
            float nx, float ny, float nz, float area,
            float tx, float ty, float tz, float hx, float hy,
            float fogStrength, float fogRadius, int flags
    ) {
        int baseIdx = index * LIGHT_STRUCT_WORDS;
        dst[baseIdx]      = Float.floatToRawIntBits(localX);
        dst[baseIdx + 1]  = Float.floatToRawIntBits(localY);
        dst[baseIdx + 2]  = Float.floatToRawIntBits(localZ);
        dst[baseIdx + 3]  = Float.floatToRawIntBits(radius);
        dst[baseIdx + 4]  = Float.floatToRawIntBits(r);
        dst[baseIdx + 5]  = Float.floatToRawIntBits(g);
        dst[baseIdx + 6]  = Float.floatToRawIntBits(b);
        dst[baseIdx + 7]  = Float.floatToRawIntBits(power);
        dst[baseIdx + 8]  = Float.floatToRawIntBits(nx);
        dst[baseIdx + 9]  = Float.floatToRawIntBits(ny);
        dst[baseIdx + 10] = Float.floatToRawIntBits(nz);
        dst[baseIdx + 11] = Float.floatToRawIntBits(area);
        dst[baseIdx + 12] = packHalf2x16(tx, ty);
        dst[baseIdx + 13] = packHalf2x16(tz, hx);
        dst[baseIdx + 14] = packHalf2x16(hy, fogStrength);
        int fogRadiusQ88 = Math.clamp(Math.round(Math.max(fogRadius, 0.0f) * 256.0f), 0, 65535);
        dst[baseIdx + 15] = (flags & 0xFFFF) | (fogRadiusQ88 << 16);

        int fogBaseIdx = index * 4;
        dstFog[fogBaseIdx] = fogStrength;
        dstFog[fogBaseIdx + 1] = fogRadius;
        dstFog[fogBaseIdx + 2] = 0.0f;
        dstFog[fogBaseIdx + 3] = 0.0f;
    }

    /** Rebuilds a single dirty chunk section's emissive light list in O(K). */
    private void rebuildChunkLights(ChunkLightCache cache, VoxelSectionData vox) {
        int rawCap = vox.hasPatches() ? vox.patchCount() : vox.emissiveCount();
        cache.ensureLightCapacity(Math.max(rawCap, 1));
        int count = 0;

        if (vox.hasPatches()) {
            int patchCount = vox.patchCount();
            for (int i = 0; i < patchCount; i++) {
                int emission = vox.patchEmission(i);
                float flux = vox.patchFlux(i);
                if (emission <= 0 && flux <= 0.0f) {
                    continue;
                }
                int flags = vox.patchFlags(i);
                float area = Math.max(vox.patchArea(i), 1e-4f);
                float power = calibratePatchPower(emission, area, flux, flags);
                float radius = evalEmissiveLightRadius(power);
                int rgb24 = vox.patchRgb24(i);
                float r = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
                float g = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
                float b = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];

                storeLocalLightWords(
                        cache.lightWords, cache.fogFloats, count,
                        vox.patchLocalPosX(i), vox.patchLocalPosY(i), vox.patchLocalPosZ(i), radius,
                        r, g, b, power,
                        vox.patchNormalX(i), vox.patchNormalY(i), vox.patchNormalZ(i), area,
                        vox.patchTangentX(i), vox.patchTangentY(i), vox.patchTangentZ(i),
                        vox.patchHalfExtentX(i), vox.patchHalfExtentY(i),
                        vox.patchFogStrength(i), vox.patchFogRadius(i), flags
                );
                count++;
            }
        } else {
            int emissiveCount = vox.emissiveCount();
            int[] packed = vox.packedEmissives;
            for (int i = 0; i < emissiveCount; i++) {
                int packedBase = i * 3;
                int meta = packed[packedBase];
                int rgb24 = packed[packedBase + 1];
                int fogParams = packed[packedBase + 2];
                int lx = meta & 0xF;
                int ly = (meta >> 4) & 0xF;
                int lz = (meta >> 8) & 0xF;
                int emission = (meta >> 12) & 0xF;
                if (emission <= 0) {
                    continue;
                }
                boolean hasSubOffset = (meta & (1 << 28)) != 0;
                float offX = hasSubOffset ? (((meta >> 16) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offY = hasSubOffset ? (((meta >> 20) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float offZ = hasSubOffset ? (((meta >> 24) & 0xF) + 0.5f) / 16.0f : 0.5f;
                float power = (emission < 8)
                        ? (float) emission * (0.15f + 0.85f * (emission / 8.0f))
                        : (float) emission;
                float radius = evalEmissiveLightRadius(power);
                float r = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
                float g = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
                float b = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];

                storeLocalLightWords(
                        cache.lightWords, cache.fogFloats, count,
                        lx + offX, ly + offY, lz + offZ, radius,
                        r, g, b, power,
                        0.0f, 0.0f, 0.0f, 1.0f,
                        1.0f, 0.0f, 0.0f, 0.25f, 0.25f,
                        VoxelSectionData.unpackFogStrength(fogParams),
                        VoxelSectionData.unpackFogRadius(fogParams),
                        VoxelSectionData.PATCH_FLAG_OMNI_SMALL
                );
                count++;
            }
        }

        cache.revision = vox.revision;
        cache.lightCount = count;
    }

    /**
     * Builds an O(N) Walker/Vose Alias Table over {@code [0, count)} in {@code cachedLightData}
     * weighted by physical emitted power ({@code max(luminance(color) * power, 1e-5f)}).
     * Freed/dead slots ({@code !slotOccupied[i] || power <= 0}) receive zero weight and are paired
     * first with active large slots ({@code prob = 0, aliasIdx = active}) so GPU draws never waste
     * samples on dead slots and marginal PDFs remain 100% unbiased without NaN/Inf/div-by-zero.
     */
    private void buildLightAliasTable(int count) {
        int[] dst = this.cachedAliasData;
        if (count <= 0) {
            for (int i = 0; i < ALIAS_HEADER_WORDS; i++) {
                dst[i] = 0;
            }
            return;
        }

        double totalFlux = 0.0;
        int firstActiveIdx = -1;
        int[] lightSrc = this.cachedLightData;
        float[] weights = this.aliasWeights;
        for (int i = 0; i < count; i++) {
            if (!this.slotOccupied[i]) {
                weights[i] = 0.0f;
                continue;
            }
            int base = i * LIGHT_STRUCT_WORDS;
            float power = Float.intBitsToFloat(lightSrc[base + 7]);
            if (!(power > 0.0f) || !Float.isFinite(power)) {
                weights[i] = 0.0f;
                continue;
            }
            float r = Float.intBitsToFloat(lightSrc[base + 4]);
            float g = Float.intBitsToFloat(lightSrc[base + 5]);
            float b = Float.intBitsToFloat(lightSrc[base + 6]);
            float lum = Math.max(0.2126f * r + 0.7152f * g + 0.0722f * b,
                    Math.max(r, Math.max(g, b)) * 0.25f);
            float w = Math.max(power * Math.max(lum, 0.05f), 1e-5f);
            if (!Float.isFinite(w)) {
                w = 1e-5f;
            }
            weights[i] = w;
            totalFlux += w;
            if (firstActiveIdx < 0) {
                firstActiveIdx = i;
            }
        }
        if (firstActiveIdx < 0 || !(totalFlux > 0.0) || !Double.isFinite(totalFlux)) {
            for (int i = 0; i < ALIAS_HEADER_WORDS; i++) {
                dst[i] = 0;
            }
            return;
        }

        double invTotal = 1.0 / totalFlux;
        double scale = (double) count * invTotal;

        double[] scaled = this.aliasScaled;
        int[] small = this.aliasSmall;
        int[] large = this.aliasLarge;
        int smallTop = 0;
        int largeTop = 0;
        // Push non-zero active small slots first, then zero-weight dead slots second (LIFO stack)
        // so dead slots pop first while large[] has active excess, guaranteeing prob=0 -> active alias.
        for (int i = 0; i < count; i++) {
            double s = (double) weights[i] * scale;
            scaled[i] = s;
            if (weights[i] > 0.0f) {
                if (s < 1.0) {
                    small[smallTop++] = i;
                } else {
                    large[largeTop++] = i;
                }
            }
        }
        for (int i = 0; i < count; i++) {
            if (weights[i] <= 0.0f) {
                small[smallTop++] = i;
            }
        }

        // 32 B header (8 uints): magic, count, floatBitsToUint(totalFlux), 0, 0, 0, 0, 0
        dst[0] = LIGHT_ALIAS_MAGIC;
        dst[1] = count;
        dst[2] = Float.floatToRawIntBits((float) totalFlux);
        dst[3] = 0;
        dst[4] = 0;
        dst[5] = 0;
        dst[6] = 0;
        dst[7] = 0;

        while (smallTop > 0 && largeTop > 0) {
            int l = small[--smallTop];
            int g = large[--largeTop];
            float prob = (weights[l] <= 0.0f) ? 0.0f : Math.clamp((float) scaled[l], 0.0f, 1.0f);
            float pdfSelf = (float) (weights[l] * invTotal);
            float pdfAlias = (float) (weights[g] * invTotal);
            int off = ALIAS_HEADER_WORDS + l * ALIAS_ENTRY_WORDS;
            dst[off]     = Float.floatToRawIntBits(prob);
            dst[off + 1] = g;
            dst[off + 2] = Float.floatToRawIntBits(pdfSelf);
            dst[off + 3] = Float.floatToRawIntBits(pdfAlias);

            double rem = (scaled[g] + scaled[l]) - 1.0;
            scaled[g] = rem;
            if (rem < 1.0) {
                small[smallTop++] = g;
            } else {
                large[largeTop++] = g;
            }
        }
        while (largeTop > 0) {
            int g = large[--largeTop];
            float pdfSelf = (float) (weights[g] * invTotal);
            int off = ALIAS_HEADER_WORDS + g * ALIAS_ENTRY_WORDS;
            dst[off]     = Float.floatToRawIntBits(1.0f);
            dst[off + 1] = g;
            dst[off + 2] = Float.floatToRawIntBits(pdfSelf);
            dst[off + 3] = Float.floatToRawIntBits(pdfSelf);
        }
        float firstActivePdf = (float) (weights[firstActiveIdx] * invTotal);
        while (smallTop > 0) {
            int l = small[--smallTop];
            int off = ALIAS_HEADER_WORDS + l * ALIAS_ENTRY_WORDS;
            if (weights[l] <= 0.0f) {
                dst[off]     = Float.floatToRawIntBits(0.0f);
                dst[off + 1] = firstActiveIdx;
                dst[off + 2] = 0;
                dst[off + 3] = Float.floatToRawIntBits(firstActivePdf);
            } else {
                float pdfSelf = (float) (weights[l] * invTotal);
                dst[off]     = Float.floatToRawIntBits(1.0f);
                dst[off + 1] = l;
                dst[off + 2] = Float.floatToRawIntBits(pdfSelf);
                dst[off + 3] = Float.floatToRawIntBits(pdfSelf);
            }
        }
    }

    private void clearLightSlot(int slot) {
        int base = slot * LIGHT_STRUCT_WORDS;
        this.cachedLightData[base]     = DEAD_POS_BITS;
        this.cachedLightData[base + 1] = DEAD_POS_BITS;
        this.cachedLightData[base + 2] = DEAD_POS_BITS;
        Arrays.fill(this.cachedLightData, base + 3, base + LIGHT_STRUCT_WORDS, 0);
        int fogBase = slot * 4;
        this.cachedFogData[fogBase]     = 0.0f;
        this.cachedFogData[fogBase + 1] = 0.0f;
        this.cachedFogData[fogBase + 2] = 0.0f;
        this.cachedFogData[fogBase + 3] = 0.0f;
    }

    private void resetSlotPool() {
        Arrays.fill(this.slotOccupied, 0, Math.min(this.highWaterCount, MAX_LIGHTS), false);
        Arrays.fill(this.slotInFreeQueue, false);
        this.freeQueueHead = 0;
        this.freeQueueTail = 0;
        this.freeQueueCount = 0;
        this.quarantinePrevCount = 0;
        this.quarantineCurrCount = 0;
        this.highWaterCount = 0;
        this.liveLightCount = 0;
    }

    private void enqueueFreeSlot(int slot) {
        if (slot < 0 || slot >= this.highWaterCount || this.slotOccupied[slot] || this.slotInFreeQueue[slot]) {
            return;
        }
        this.freeSlotQueue[this.freeQueueTail] = slot;
        this.freeQueueTail = (this.freeQueueTail + 1) % MAX_LIGHTS;
        this.freeQueueCount++;
        this.slotInFreeQueue[slot] = true;
    }

    private void pushQuarantineSlot(int slot) {
        if (this.quarantineCurrCount >= this.quarantineCurr.length) {
            this.quarantineCurr = Arrays.copyOf(this.quarantineCurr, this.quarantineCurr.length * 2);
        }
        this.quarantineCurr[this.quarantineCurrCount++] = slot;
    }

    private void advanceQuarantineIfNewFrame() {
        if (this.updateFrameCounter == this.lastQuarantineFrame) {
            return;
        }
        for (int i = 0; i < this.quarantinePrevCount; i++) {
            enqueueFreeSlot(this.quarantinePrev[i]);
        }
        this.quarantinePrevCount = 0;
        int[] tmp = this.quarantinePrev;
        this.quarantinePrev = this.quarantineCurr;
        this.quarantinePrevCount = this.quarantineCurrCount;
        this.quarantineCurr = tmp;
        this.quarantineCurrCount = 0;
        this.lastQuarantineFrame = this.updateFrameCounter;
    }

    private void freeSlot(int slot, boolean immediateReuse) {
        if (slot < 0 || slot >= MAX_LIGHTS || !this.slotOccupied[slot]) {
            return;
        }
        this.slotOccupied[slot] = false;
        this.liveLightCount--;
        clearLightSlot(slot);
        if (immediateReuse) {
            enqueueFreeSlot(slot);
        } else {
            pushQuarantineSlot(slot);
        }
    }

    private int allocSlot() {
        while (this.freeQueueCount > 0) {
            int slot = this.freeSlotQueue[this.freeQueueHead];
            this.freeQueueHead = (this.freeQueueHead + 1) % MAX_LIGHTS;
            this.freeQueueCount--;
            this.slotInFreeQueue[slot] = false;
            if (slot < this.highWaterCount && !this.slotOccupied[slot]) {
                this.slotOccupied[slot] = true;
                this.liveLightCount++;
                return slot;
            }
        }
        if (this.highWaterCount < MAX_LIGHTS) {
            int slot = this.highWaterCount++;
            this.slotOccupied[slot] = true;
            this.liveLightCount++;
            return slot;
        }
        // Pool at capacity: drain quarantined slots so active lights are not dropped.
        for (int i = 0; i < this.quarantinePrevCount; i++) {
            enqueueFreeSlot(this.quarantinePrev[i]);
        }
        this.quarantinePrevCount = 0;
        if (this.freeQueueCount == 0) {
            for (int i = 0; i < this.quarantineCurrCount; i++) {
                enqueueFreeSlot(this.quarantineCurr[i]);
            }
            this.quarantineCurrCount = 0;
        }
        while (this.freeQueueCount > 0) {
            int slot = this.freeSlotQueue[this.freeQueueHead];
            this.freeQueueHead = (this.freeQueueHead + 1) % MAX_LIGHTS;
            this.freeQueueCount--;
            this.slotInFreeQueue[slot] = false;
            if (slot < this.highWaterCount && !this.slotOccupied[slot]) {
                this.slotOccupied[slot] = true;
                this.liveLightCount++;
                return slot;
            }
        }
        if (this.liveLightCount < MAX_LIGHTS) {
            for (int i = 0; i < MAX_LIGHTS; i++) {
                if (!this.slotOccupied[i]) {
                    this.slotOccupied[i] = true;
                    this.liveLightCount++;
                    if (i >= this.highWaterCount) {
                        this.highWaterCount = i + 1;
                    }
                    return i;
                }
            }
        }
        return -1;
    }

    private void writeLightToSlot(ChunkLightCache cache, int srcIdx, float secRelX, float secRelY, float secRelZ, int slot) {
        int srcBase = srcIdx * LIGHT_STRUCT_WORDS;
        int dstBase = slot * LIGHT_STRUCT_WORDS;
        int[] srcWords = cache.lightWords;
        int[] dstWords = this.cachedLightData;
        System.arraycopy(srcWords, srcBase, dstWords, dstBase, LIGHT_STRUCT_WORDS);
        dstWords[dstBase]     = Float.floatToRawIntBits(Float.intBitsToFloat(srcWords[srcBase])     + secRelX);
        dstWords[dstBase + 1] = Float.floatToRawIntBits(Float.intBitsToFloat(srcWords[srcBase + 1]) + secRelY);
        dstWords[dstBase + 2] = Float.floatToRawIntBits(Float.intBitsToFloat(srcWords[srcBase + 2]) + secRelZ);
        System.arraycopy(cache.fogFloats, srcIdx * 4, this.cachedFogData, slot * 4, 4);
    }

    private ChunkLightCache getOrUpdateChunkCache(long secKey, VoxelSectionData vox) {
        ChunkLightCache cache = this.chunkLightCache.getAndMoveToLast(secKey);
        if (cache == null) {
            if (this.chunkLightCache.size() >= MAX_SECTION_CACHE_ENTRIES) {
                // Bounded LRU eviction of oldest inactive entries (eliminates 4 ms full-cache clear stalls).
                int limit = Math.min(SECTION_CACHE_EVICT_BATCH, this.chunkLightCache.size());
                int evicted = 0;
                int inspected = 0;
                int maxInspect = Math.min(this.chunkLightCache.size(), SECTION_CACHE_EVICT_BATCH * 4);
                while (evicted < limit && inspected < maxInspect && !this.chunkLightCache.isEmpty()) {
                    long oldestKey = this.chunkLightCache.firstLongKey();
                    inspected++;
                    if (this.activeSectionSlots.containsKey(oldestKey)) {
                        this.chunkLightCache.getAndMoveToLast(oldestKey);
                    } else {
                        this.chunkLightCache.removeFirst();
                        evicted++;
                    }
                }
            }
            cache = new ChunkLightCache();
            this.chunkLightCache.put(secKey, cache);
        }
        if (cache.revision != vox.revision) {
            rebuildChunkLights(cache, vox);
        }
        cache.lastUsedFrame = this.cacheFrameCounter;
        return cache;
    }

    private void updateExistingSectionSlots(
            ActiveSectionSlots rec,
            ChunkLightCache cache,
            int originBlockX, int originBlockY, int originBlockZ
    ) {
        float secRelX = rec.secX - originBlockX;
        float secRelY = rec.secY - originBlockY;
        float secRelZ = rec.secZ - originBlockZ;
        int oldCount = rec.slotCount;
        int newCount = cache.lightCount;

        if (oldCount > 0 && newCount > 0 && oldCount <= 64 && newCount <= 64) {
            if (this.matchedOldSlotScratch.length < oldCount) {
                this.matchedOldSlotScratch = new boolean[oldCount];
            }
            if (this.newSlotIdsScratch.length < newCount) {
                this.newSlotIdsScratch = new int[newCount];
            }
            Arrays.fill(this.matchedOldSlotScratch, 0, oldCount, false);
            Arrays.fill(this.newSlotIdsScratch, 0, newCount, -1);

            int[] srcWords = cache.lightWords;
            int[] dstWords = this.cachedLightData;
            for (int j = 0; j < newCount; j++) {
                int sb = j * LIGHT_STRUCT_WORDS;
                float nx = Float.intBitsToFloat(srcWords[sb])     + secRelX;
                float ny = Float.intBitsToFloat(srcWords[sb + 1]) + secRelY;
                float nz = Float.intBitsToFloat(srcWords[sb + 2]) + secRelZ;
                int nFlags = srcWords[sb + 15] & 0xFFFF;
                for (int k = 0; k < oldCount; k++) {
                    if (this.matchedOldSlotScratch[k]) {
                        continue;
                    }
                    int oldSlot = rec.slots[k];
                    int ob = oldSlot * LIGHT_STRUCT_WORDS;
                    if ((dstWords[ob + 15] & 0xFFFF) == nFlags
                            && Math.abs(Float.intBitsToFloat(dstWords[ob])     - nx) < 1e-3f
                            && Math.abs(Float.intBitsToFloat(dstWords[ob + 1]) - ny) < 1e-3f
                            && Math.abs(Float.intBitsToFloat(dstWords[ob + 2]) - nz) < 1e-3f) {
                        this.matchedOldSlotScratch[k] = true;
                        this.newSlotIdsScratch[j] = oldSlot;
                        writeLightToSlot(cache, j, secRelX, secRelY, secRelZ, oldSlot);
                        break;
                    }
                }
            }
            for (int k = 0; k < oldCount; k++) {
                if (!this.matchedOldSlotScratch[k]) {
                    freeSlot(rec.slots[k], false);
                }
            }
            rec.ensureCapacity(newCount);
            int finalCount = 0;
            boolean truncated = false;
            for (int j = 0; j < newCount; j++) {
                int slot = this.newSlotIdsScratch[j];
                if (slot < 0) {
                    slot = allocSlot();
                    if (slot < 0) {
                        truncated = true;
                        continue;
                    }
                    writeLightToSlot(cache, j, secRelX, secRelY, secRelZ, slot);
                }
                rec.slots[finalCount++] = slot;
            }
            rec.slotCount = finalCount;
            rec.revision = cache.revision;
            rec.truncated = truncated;
            return;
        }

        for (int k = 0; k < oldCount; k++) {
            freeSlot(rec.slots[k], false);
        }
        rec.ensureCapacity(Math.max(newCount, 1));
        int finalCount = 0;
        boolean truncated = false;
        for (int j = 0; j < newCount; j++) {
            int slot = allocSlot();
            if (slot < 0) {
                truncated = true;
                break;
            }
            writeLightToSlot(cache, j, secRelX, secRelY, secRelZ, slot);
            rec.slots[finalCount++] = slot;
        }
        rec.slotCount = finalCount;
        rec.revision = cache.revision;
        rec.truncated = truncated;
    }

    private boolean evictFurthestSectionFor(double newDistSq, double camX, double camY, double camZ) {
        ActiveSectionSlots furthest = null;
        double maxDistSq = newDistSq + 1.0;
        ObjectIterator<Long2ObjectMap.Entry<ActiveSectionSlots>> it =
                this.activeSectionSlots.long2ObjectEntrySet().fastIterator();
        while (it.hasNext()) {
            ActiveSectionSlots cand = it.next().getValue();
            if (cand.slotCount <= 0) {
                continue;
            }
            double dx = (cand.secX + 8.0) - camX;
            double dy = (cand.secY + 8.0) - camY;
            double dz = (cand.secZ + 8.0) - camZ;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > maxDistSq) {
                maxDistSq = d2;
                furthest = cand;
            }
        }
        if (furthest == null) {
            return false;
        }
        for (int k = 0; k < furthest.slotCount; k++) {
            freeSlot(furthest.slots[k], true);
        }
        this.activeSectionSlots.remove(furthest.secKey);
        return true;
    }

    /**
     * Incrementally maintains persistent {@code EmissiveLightsBuf} slot indices across 16 m grid-origin
     * shifts and chunk streaming:
     * <ol>
     *     <li>Translates surviving occupied slots in-place on origin shift (exact same {@code lightId}s).</li>
     *     <li>Evicts sections that left the gather window or lost all lights, zeroing their slots into
     *         quarantine ({@code power = 0, pos = -1e6}).</li>
     *     <li>Incrementally updates only edited or newly entering sections from the free-list queue.</li>
     *     <li>Rebuilds the O(1) Vose Alias Table over {@code [0, highWaterCount)} skipping dead slots.</li>
     * </ol>
     *
     * @return {@code true} if any evicted section lay within 32 m of the camera
     */
    private boolean updatePersistentLightSlots(
            int originBlockX, int originBlockY, int originBlockZ,
            boolean translateActive,
            int prevOriginBlockX, int prevOriginBlockY, int prevOriginBlockZ,
            double camX, double camY, double camZ
    ) {
        this.cacheFrameCounter++;
        advanceQuarantineIfNewFrame();

        // 1. In-place coordinate translation of all surviving slots on 16 m XZ / 8 m Y origin shift.
        if (translateActive && this.highWaterCount > 0) {
            float dx = prevOriginBlockX - originBlockX;
            float dy = prevOriginBlockY - originBlockY;
            float dz = prevOriginBlockZ - originBlockZ;
            if (dx != 0.0f || dy != 0.0f || dz != 0.0f) {
                int[] dstWords = this.cachedLightData;
                for (int i = 0; i < this.highWaterCount; i++) {
                    if (!this.slotOccupied[i]) {
                        continue;
                    }
                    int base = i * LIGHT_STRUCT_WORDS;
                    dstWords[base]     = Float.floatToRawIntBits(Float.intBitsToFloat(dstWords[base])     + dx);
                    dstWords[base + 1] = Float.floatToRawIntBits(Float.intBitsToFloat(dstWords[base + 1]) + dy);
                    dstWords[base + 2] = Float.floatToRawIntBits(Float.intBitsToFloat(dstWords[base + 2]) + dz);
                }
            }
        }

        // 2. Mark surviving sections and collect newly entering sections.
        int scanStamp = ++this.sectionScanStamp;
        this.pendingNewSections.clear();
        int sectionCount = this.activeEmissiveSections.size();
        for (int s = 0; s < sectionCount; s++) {
            RenderSection section = this.activeEmissiveSections.get(s);
            VoxelSectionData vox = section.getVoxelSectionData();
            if (vox == null) {
                continue;
            }
            long secKey = packSectionCoordKey(section.xOffset >> 4, section.yOffset >> 4, section.zOffset >> 4);
            ActiveSectionSlots rec = this.activeSectionSlots.get(secKey);
            if (rec != null) {
                rec.lastSeenStamp = scanStamp;
                if (rec.revision != vox.revision || rec.truncated) {
                    ChunkLightCache cache = getOrUpdateChunkCache(secKey, vox);
                    if (cache.lightCount <= 0) {
                        // Section lost all lights -> let step 3 evict it cleanly.
                        rec.lastSeenStamp = scanStamp - 1;
                    } else {
                        updateExistingSectionSlots(rec, cache, originBlockX, originBlockY, originBlockZ);
                    }
                }
            } else {
                this.pendingNewSections.add(section);
            }
        }

        // 3. Evict sections no longer present in the gather window (or now empty), zeroing their slots.
        boolean evictedNear = false;
        int evictCount = 0;
        ObjectIterator<Long2ObjectMap.Entry<ActiveSectionSlots>> it =
                this.activeSectionSlots.long2ObjectEntrySet().fastIterator();
        while (it.hasNext()) {
            ActiveSectionSlots rec = it.next().getValue();
            if (rec.lastSeenStamp != scanStamp) {
                if (evictCount >= this.evictKeysScratch.length) {
                    this.evictKeysScratch = Arrays.copyOf(this.evictKeysScratch, this.evictKeysScratch.length * 2);
                }
                this.evictKeysScratch[evictCount++] = rec.secKey;
            }
        }
        for (int i = 0; i < evictCount; i++) {
            ActiveSectionSlots rec = this.activeSectionSlots.remove(this.evictKeysScratch[i]);
            if (rec == null) {
                continue;
            }
            if (!evictedNear && rec.slotCount > 0
                    && isBlockBoxWithin32m(rec.secX, rec.secY, rec.secZ, camX, camY, camZ)) {
                evictedNear = true;
            }
            for (int k = 0; k < rec.slotCount; k++) {
                freeSlot(rec.slots[k], false);
            }
        }

        // 4. Allocate persistent slots for newly entering sections (nearest-first so close torches win if full).
        int newSecCount = this.pendingNewSections.size();
        if (newSecCount > 1) {
            sortSectionListNearestFirst(this.pendingNewSections, camX, camY, camZ);
        }
        for (int s = 0; s < newSecCount; s++) {
            RenderSection section = this.pendingNewSections.get(s);
            VoxelSectionData vox = section.getVoxelSectionData();
            if (vox == null) {
                continue;
            }
            long secKey = packSectionCoordKey(section.xOffset >> 4, section.yOffset >> 4, section.zOffset >> 4);
            ChunkLightCache cache = getOrUpdateChunkCache(secKey, vox);
            int secLights = cache.lightCount;
            if (secLights <= 0) {
                continue;
            }

            double dx = (section.xOffset + 8.0) - camX;
            double dy = (section.yOffset + 8.0) - camY;
            double dz = (section.zOffset + 8.0) - camZ;
            double newDistSq = dx * dx + dy * dy + dz * dz;

            ActiveSectionSlots rec = new ActiveSectionSlots(secKey, section.xOffset, section.yOffset, section.zOffset);
            rec.lastSeenStamp = scanStamp;
            rec.revision = cache.revision;
            rec.ensureCapacity(secLights);

            float secRelX = section.xOffset - originBlockX;
            float secRelY = section.yOffset - originBlockY;
            float secRelZ = section.zOffset - originBlockZ;

            int allocated = 0;
            boolean truncated = false;
            for (int j = 0; j < secLights; j++) {
                int slot = allocSlot();
                if (slot < 0) {
                    if (evictFurthestSectionFor(newDistSq, camX, camY, camZ)) {
                        slot = allocSlot();
                    }
                    if (slot < 0) {
                        truncated = true;
                        break;
                    }
                }
                writeLightToSlot(cache, j, secRelX, secRelY, secRelZ, slot);
                rec.slots[allocated++] = slot;
            }
            if (allocated > 0) {
                rec.slotCount = allocated;
                rec.truncated = truncated;
                this.activeSectionSlots.put(secKey, rec);
            } else {
                // Remaining pendingNewSections are sorted further away -> stop early when full.
                break;
            }
        }
        this.pendingNewSections.clear();

        // 5. Trim trailing free slots from highWaterCount (after allocations so newly freed tail slots
        //    are never handed out on the same frame they were evicted).
        while (this.highWaterCount > 0 && !this.slotOccupied[this.highWaterCount - 1]) {
            this.highWaterCount--;
        }
        if (this.liveLightCount == 0) {
            resetSlotPool();
        }

        buildLightAliasTable(this.highWaterCount);
        return evictedNear;
    }

    private void recordRegirBarrier(VkCommandBuffer cmd, long srcStage, long srcAccess, long dstStage, long dstAccess) {
        try (MemoryStack stack = stackPush()) {
            VkBufferMemoryBarrier2.Buffer barrier = VkBufferMemoryBarrier2.calloc(1, stack);
            barrier.get(0)
                    .sType$Default()
                    .srcStageMask(srcStage)
                    .srcAccessMask(srcAccess)
                    .dstStageMask(dstStage)
                    .dstAccessMask(dstAccess)
                    .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                    .buffer(this.regirCellsBuffer.getId())
                    .offset(0L)
                    .size(VK_WHOLE_SIZE);
            VkDependencyInfo dep = VkDependencyInfo.calloc(stack)
                    .sType$Default()
                    .pBufferMemoryBarriers(barrier);
            vkCmdPipelineBarrier2KHR(cmd, dep);
        }
    }

    /**
     * Synchronizes the packed GPU O(1) Vose Alias Table ({@code regirCellsBuffer}, 32 B header +
     * {@code count * 16 B} entries) BEFORE Window A's single batched pre-barrier whenever the emissive
     * light layout changes (zero GPU work on steady-state frames).
     */
    public void dispatchRegirPreWindowA(
            VkCommandBuffer cmd,
            int frameIndex,
            double camX, double camY, double camZ,
            StorageBuffer dynLightsBuf,
            int dynLightCount
    ) {
        this.regirDispatchedThisFrame = false;
        if (cmd == null || this.regirCellsBuffer == null || this.aliasStagingBuffers == null
                || frameIndex < 0 || frameIndex >= this.aliasStagingBuffers.length) {
            return;
        }
        if (this.regirClearedOnce && !this.regirNeedsFullRebuild) {
            return;
        }

        // WAR + WAW sync before updating the packed Alias Table buffer (prior frame compute read /
        // prior transfer write if Window A was skipped -> TRANSFER_WRITE).
        recordRegirBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_SHADER_READ_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR,
                VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR
        );

        if (this.activeLightCount <= 0) {
            // Clear 32 B header so magic == 0 disables Alias Table sampling immediately.
            vkCmdFillBuffer(cmd, this.regirCellsBuffer.getId(), 0L, (long) ALIAS_HEADER_WORDS * Integer.BYTES, 0);
            this.regirBuiltOnce = false;
        } else {
            populateAliasStagingBuffer(frameIndex);
            long packedBytes = ((long) ALIAS_HEADER_WORDS + (long) this.activeLightCount * ALIAS_ENTRY_WORDS) * Integer.BYTES;
            try (MemoryStack stack = stackPush()) {
                VkBufferCopy.Buffer copyRegion = VkBufferCopy.calloc(1, stack);
                copyRegion.srcOffset(0L).dstOffset(0L).size(packedBytes);
                vkCmdCopyBuffer(cmd, this.aliasStagingBuffers[frameIndex].getId(), this.regirCellsBuffer.getId(), copyRegion);
            }
            this.regirBuiltOnce = true;
        }

        this.regirClearedOnce = true;
        this.regirNeedsFullRebuild = false;
        this.regirDispatchedThisFrame = true;
        this.regirFrameCounter++;
    }

    /**
     * Folds the packed Alias Table {@code TRANSFER_WRITE -> COMPUTE_READ} barrier directly into
     * Window A's single batched {@code vkCmdPipelineBarrier2KHR} (ZERO intra-WinA barriers).
     */
    public int fillRegirWinAPreBarrier(VkBufferMemoryBarrier2KHR.Buffer barriers, int offset) {
        if (!this.regirDispatchedThisFrame || this.regirCellsBuffer == null) {
            return offset;
        }
        barriers.get(offset)
                .sType(VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2_KHR)
                .srcStageMask(VK_PIPELINE_STAGE_2_TRANSFER_BIT_KHR)
                .srcAccessMask(VK_ACCESS_2_TRANSFER_WRITE_BIT_KHR)
                .dstStageMask(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT_KHR)
                .dstAccessMask(VK_ACCESS_2_SHADER_READ_BIT_KHR)
                .srcQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .dstQueueFamilyIndex(VK_QUEUE_FAMILY_IGNORED)
                .buffer(this.regirCellsBuffer.getId())
                .offset(0L)
                .size(VK_WHOLE_SIZE);
        return offset + 1;
    }

    private void freePerFrameBuffers() {
        if (this.paramsBuffers != null) {
            for (StorageBuffer buf : this.paramsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.paramsBuffers = null;
        }
        if (this.emissiveLightBuffers != null) {
            for (StorageBuffer buf : this.emissiveLightBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveLightBuffers = null;
        }
        if (this.emissiveFogBuffers != null) {
            for (StorageBuffer buf : this.emissiveFogBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveFogBuffers = null;
        }
        if (this.emissiveLightStagingBuffers != null) {
            for (Buffer buf : this.emissiveLightStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveLightStagingBuffers = null;
        }
        if (this.emissiveFogStagingBuffers != null) {
            for (Buffer buf : this.emissiveFogStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.emissiveFogStagingBuffers = null;
        }
        if (this.aliasStagingBuffers != null) {
            for (Buffer buf : this.aliasStagingBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.aliasStagingBuffers = null;
        }
        this.emissiveLightStagingViews = null;
        this.emissiveFogStagingViews = null;
        this.aliasStagingViews = null;
    }

    public void cleanUp() {
        if (this.buildPipeline != null) {
            this.buildPipeline.cleanUp();
            this.buildPipeline = null;
        }
        freePerFrameBuffers();
        if (this.lightGridBuffer != null) {
            this.lightGridBuffer.scheduleFree();
            this.lightGridBuffer = null;
        }
        if (this.regirCellsBuffer != null) {
            this.regirCellsBuffer.scheduleFree();
            this.regirCellsBuffer = null;
        }
        this.clearedOnce = false;
        this.regirClearedOnce = false;
        this.regirBuiltOnce = false;
        this.regirNeedsFullRebuild = true;
        this.regirDispatchedThisFrame = false;
        this.pendingVoxelVisRebuild = false;
        this.pendingNearVoxelVisRebuild = false;
        this.nearVoxelRevs.clear();
        this.nearVoxelSeeded = false;
        this.nearVoxelSeedCamSecX = Integer.MIN_VALUE;
        this.nearVoxelSeedCamSecY = Integer.MIN_VALUE;
        this.nearVoxelSeedCamSecZ = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockX = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockY = Integer.MIN_VALUE;
        this.lastVoxelOriginBlockZ = Integer.MIN_VALUE;
        this.lastUploadedLightCount = -1;
        resetSlotPool();
        this.activeSectionSlots.clear();
        this.activeEmissiveSections.clear();
        this.pendingNewSections.clear();
        this.chunkLightCache.clear();
    }

    public StorageBuffer getLightGridBuffer() {
        return this.lightGridBuffer;
    }

    public StorageBuffer getRegirCellsBuffer() {
        return this.regirCellsBuffer;
    }

    public boolean isRegirActive() {
        return this.activeLightCount > 0 && this.regirCellsBuffer != null;
    }

    public boolean wasRegirDispatchedThisFrame() {
        return this.regirDispatchedThisFrame;
    }

    /**
     * Epoch incremented ONLY on full pool reset / dimension change (NOT on 16 m origin snaps or
     * incremental chunk streaming) so persistent {@code EmissiveLightsBuf} slot IDs remain valid.
     */
    public long getLightLayoutGeneration() {
        return this.lightLayoutGen;
    }

    /**
     * Generation incremented ONLY when an emissive section within 32 m of the camera is added,
     * edited, or removed (or on full reset), used by {@link GiManager} to gate full-rate GI refreshes.
     */
    public long getNearEmissiveEditGen() {
        return this.nearEmissiveEditGen;
    }

    public StorageBuffer getActiveEmissiveLightsBuffer(int frameIndex) {
        return this.emissiveLightBuffers != null ? this.emissiveLightBuffers[frameIndex] : null;
    }

    public StorageBuffer getActiveEmissiveFogBuffer(int frameIndex) {
        return this.emissiveFogBuffers != null ? this.emissiveFogBuffers[frameIndex] : null;
    }

    public StorageBuffer getActiveLightBvhBuffer(int frameIndex) {
        return null;
    }

    public int getActiveLightCount() {
        return this.activeLightCount;
    }

    public int getGridOriginCellX() {
        return this.gridOriginCellX;
    }

    public int getGridOriginCellY() {
        return this.gridOriginCellY;
    }

    public int getGridOriginCellZ() {
        return this.gridOriginCellZ;
    }

    public int getGridOriginBlockX() {
        return this.gridOriginCellX * CELL_SIZE;
    }

    public int getGridOriginBlockY() {
        return this.gridOriginCellY * CELL_SIZE;
    }

    public int getGridOriginBlockZ() {
        return this.gridOriginCellZ * CELL_SIZE;
    }

    /**
     * Zero-allocation environmental block-light tint sampler at an arbitrary world position
     * (F-20: per-entity / per-BE tint sampling instead of camera-only tint).
     */
    public void sampleNearestBlockLightTintAt(double worldX, double worldY, double worldZ, float[] outRgb) {
        sampleNearestBlockLightTint(worldX, worldY, worldZ, outRgb, null);
    }

    /**
     * Zero-allocation environmental block-light tint sampler for forward translucent entities
     * (e.g. Slimes, dropped items, particles, 1st-person hand).
     */
    public void sampleNearestBlockLightTint(double camX, double camY, double camZ, float[] outRgb) {
        sampleNearestBlockLightTint(camX, camY, camZ, outRgb, null);
    }

    /**
     * Zero-allocation environmental block-light tint + dominant camera-relative position sampler
     * for forward translucent entities (e.g. Slime subsurface scattering toward a nearby lantern).
     * Averages the 4 closest active placed lights within 16 m weighted by {@code power / (distSq + 1.0)},
     * peak-normalizing RGB chromaticity while writing dominant light cam-relative XYZ and effective
     * directional strength {@code [0, 1]} into {@code outPosCamRel4} (when non-null, length >= 4).
     * Falls back to neutral warm {@code (1.0, 0.78, 0.52)} and {@code outPosCamRel4[3] = 0.0} when
     * no placed lights are nearby.
     */
    public void sampleNearestBlockLightTint(
            double camX, double camY, double camZ,
            float[] outRgb,
            float[] outPosCamRel4
    ) {
        if (outRgb == null || outRgb.length < 3) {
            return;
        }
        if (this.activeLightCount <= 0 || !this.builtOnce) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (outPosCamRel4 != null && outPosCamRel4.length >= 4) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        float relCamX = (float) (camX - getGridOriginBlockX());
        float relCamY = (float) (camY - getGridOriginBlockY());
        float relCamZ = (float) (camZ - getGridOriginBlockZ());
        sampleNearestBlockLightTintFromPackedArray(
                this.cachedLightData, this.activeLightCount, relCamX, relCamY, relCamZ, outRgb, outPosCamRel4);
    }

    static void sampleNearestBlockLightTintFromPackedArray(
            int[] packedLightData,
            int lightCount,
            float posRelOriginX,
            float posRelOriginY,
            float posRelOriginZ,
            float[] outRgb,
            float[] outPosRel4
    ) {
        boolean writePos = (outPosRel4 != null && outPosRel4.length >= 4);
        if (packedLightData == null || lightCount <= 0) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }
        int limit = Math.min(lightCount, packedLightData.length / LIGHT_STRUCT_WORDS);

        // Track up to 4 closest lights within 16 m without any heap allocations.
        float d0 = Float.MAX_VALUE, d1 = Float.MAX_VALUE, d2 = Float.MAX_VALUE, d3 = Float.MAX_VALUE;
        int i0 = -1, i1 = -1, i2 = -1, i3 = -1;

        for (int i = 0; i < limit; i++) {
            int base = i * LIGHT_STRUCT_WORDS;
            float power = Float.intBitsToFloat(packedLightData[base + 7]);
            if (!(power > 0.0f)) {
                continue;
            }
            float dx = Float.intBitsToFloat(packedLightData[base]) - posRelOriginX;
            float dy = Float.intBitsToFloat(packedLightData[base + 1]) - posRelOriginY;
            float dz = Float.intBitsToFloat(packedLightData[base + 2]) - posRelOriginZ;
            float distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > BLOCK_LIGHT_TINT_MAX_DIST_SQ) {
                continue;
            }
            if (distSq < d0) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = d0; i1 = i0;
                d0 = distSq; i0 = i;
            } else if (distSq < d1) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = distSq; i1 = i;
            } else if (distSq < d2) {
                d3 = d2; i3 = i2;
                d2 = distSq; i2 = i;
            } else if (distSq < d3) {
                d3 = distSq; i3 = i;
            }
        }

        float sumR = 0.0f;
        float sumG = 0.0f;
        float sumB = 0.0f;
        float sumW = 0.0f;
        float sumPx = 0.0f;
        float sumPy = 0.0f;
        float sumPz = 0.0f;
        float sumWPos = 0.0f;

        if (i0 >= 0) {
            int b = i0 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d0 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i1 >= 0) {
            int b = i1 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d1 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i2 >= 0) {
            int b = i2 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d2 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i3 >= 0) {
            int b = i3 * LIGHT_STRUCT_WORDS;
            float w = Float.intBitsToFloat(packedLightData[b + 7]) / (d3 + 1.0f);
            sumR += Float.intBitsToFloat(packedLightData[b + 4]) * w;
            sumG += Float.intBitsToFloat(packedLightData[b + 5]) * w;
            sumB += Float.intBitsToFloat(packedLightData[b + 6]) * w;
            sumW += w;
            float wp = w * w;
            sumPx += (Float.intBitsToFloat(packedLightData[b]) - posRelOriginX) * wp;
            sumPy += (Float.intBitsToFloat(packedLightData[b + 1]) - posRelOriginY) * wp;
            sumPz += (Float.intBitsToFloat(packedLightData[b + 2]) - posRelOriginZ) * wp;
            sumWPos += wp;
        }

        if (sumW <= 1e-6f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }

        float r = Math.max(0.0f, sumR / sumW);
        float g = Math.max(0.0f, sumG / sumW);
        float b = Math.max(0.0f, sumB / sumW);
        float peak = Math.max(r, Math.max(g, b));
        if (peak <= 1e-5f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
            return;
        }
        float invPeak = 1.0f / peak;
        outRgb[0] = r * invPeak;
        outRgb[1] = g * invPeak;
        outRgb[2] = b * invPeak;
        if (writePos) {
            if (sumWPos > 1e-8f) {
                float invWPos = 1.0f / sumWPos;
                outPosRel4[0] = sumPx * invWPos;
                outPosRel4[1] = sumPy * invWPos;
                outPosRel4[2] = sumPz * invWPos;
                outPosRel4[3] = Math.clamp(1.0f - (float) Math.sqrt(d0) / 16.0f, 0.0f, 1.0f);
            } else {
                outPosRel4[0] = 0.0f;
                outPosRel4[1] = 0.0f;
                outPosRel4[2] = 0.0f;
                outPosRel4[3] = 0.0f;
            }
        }
    }

    static void sampleNearestBlockLightTintFromArray(
            float[] lightData,
            int lightCount,
            float camRelOriginX,
            float camRelOriginY,
            float camRelOriginZ,
            float[] outRgb
    ) {
        sampleNearestBlockLightTintFromArray(
                lightData, lightCount, camRelOriginX, camRelOriginY, camRelOriginZ, outRgb, null);
    }

    static void sampleNearestBlockLightTintFromArray(
            float[] lightData,
            int lightCount,
            float camRelOriginX,
            float camRelOriginY,
            float camRelOriginZ,
            float[] outRgb,
            float[] outPosCamRel4
    ) {
        boolean writePos = (outPosCamRel4 != null && outPosCamRel4.length >= 4);
        if (lightData == null || lightCount <= 0) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        int limit = Math.min(lightCount, lightData.length / 8);

        // Track up to 4 closest lights within 16 m without any heap allocations.
        float d0 = Float.MAX_VALUE, d1 = Float.MAX_VALUE, d2 = Float.MAX_VALUE, d3 = Float.MAX_VALUE;
        int i0 = -1, i1 = -1, i2 = -1, i3 = -1;

        for (int i = 0; i < limit; i++) {
            int base = i * 8;
            float emission = lightData[base + 7];
            if (!(emission > 0.0f)) {
                continue;
            }
            float dx = lightData[base] - camRelOriginX;
            float dy = lightData[base + 1] - camRelOriginY;
            float dz = lightData[base + 2] - camRelOriginZ;
            float distSq = dx * dx + dy * dy + dz * dz;
            if (distSq > BLOCK_LIGHT_TINT_MAX_DIST_SQ) {
                continue;
            }
            if (distSq < d0) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = d0; i1 = i0;
                d0 = distSq; i0 = i;
            } else if (distSq < d1) {
                d3 = d2; i3 = i2;
                d2 = d1; i2 = i1;
                d1 = distSq; i1 = i;
            } else if (distSq < d2) {
                d3 = d2; i3 = i2;
                d2 = distSq; i2 = i;
            } else if (distSq < d3) {
                d3 = distSq; i3 = i;
            }
        }

        float sumR = 0.0f;
        float sumG = 0.0f;
        float sumB = 0.0f;
        float sumW = 0.0f;
        float sumPx = 0.0f;
        float sumPy = 0.0f;
        float sumPz = 0.0f;
        float sumWPos = 0.0f;

        if (i0 >= 0) {
            int b = i0 * 8;
            float w = lightData[b + 7] / (d0 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i1 >= 0) {
            int b = i1 * 8;
            float w = lightData[b + 7] / (d1 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i2 >= 0) {
            int b = i2 * 8;
            float w = lightData[b + 7] / (d2 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }
        if (i3 >= 0) {
            int b = i3 * 8;
            float w = lightData[b + 7] / (d3 + 1.0f);
            sumR += lightData[b + 4] * w;
            sumG += lightData[b + 5] * w;
            sumB += lightData[b + 6] * w;
            sumW += w;
            float wp = w * w;
            sumPx += (lightData[b] - camRelOriginX) * wp;
            sumPy += (lightData[b + 1] - camRelOriginY) * wp;
            sumPz += (lightData[b + 2] - camRelOriginZ) * wp;
            sumWPos += wp;
        }

        if (sumW <= 1e-6f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }

        float r = Math.max(0.0f, sumR / sumW);
        float g = Math.max(0.0f, sumG / sumW);
        float b = Math.max(0.0f, sumB / sumW);
        float peak = Math.max(r, Math.max(g, b));
        if (peak <= 1e-5f) {
            outRgb[0] = DEFAULT_BLOCK_LIGHT_TINT_R;
            outRgb[1] = DEFAULT_BLOCK_LIGHT_TINT_G;
            outRgb[2] = DEFAULT_BLOCK_LIGHT_TINT_B;
            if (writePos) {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
            return;
        }
        float invPeak = 1.0f / peak;
        outRgb[0] = r * invPeak;
        outRgb[1] = g * invPeak;
        outRgb[2] = b * invPeak;
        if (writePos) {
            if (sumWPos > 1e-8f) {
                float invWPos = 1.0f / sumWPos;
                outPosCamRel4[0] = sumPx * invWPos;
                outPosCamRel4[1] = sumPy * invWPos;
                outPosCamRel4[2] = sumPz * invWPos;
                outPosCamRel4[3] = Math.clamp(1.0f - (float) Math.sqrt(d0) / 16.0f, 0.0f, 1.0f);
            } else {
                outPosCamRel4[0] = 0.0f;
                outPosCamRel4[1] = 0.0f;
                outPosCamRel4[2] = 0.0f;
                outPosCamRel4[3] = 0.0f;
            }
        }
    }
}
