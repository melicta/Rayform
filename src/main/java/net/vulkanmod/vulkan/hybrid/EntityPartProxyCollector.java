package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.Mth;
import net.minecraft.world.TickRateManager;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.animal.sheep.Sheep;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.ShulkerBoxBlock;
import net.minecraft.world.level.block.entity.BlockEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.shapes.Shapes;
import net.minecraft.world.phys.shapes.VoxelShape;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.SectionGrid;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.build.task.CompiledSection;
import net.vulkanmod.render.model.CubeModel;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;
import java.util.List;

/**
 * Zero-allocation per-frame collector of articulated {@code ModelPart} oriented bounding boxes (OBBs),
 * first-person player body OBBs, yaw-rotated offscreen/mid-range entity fallback OBBs, and non-solid
 * BlockEntity proxies for both hardware RT TLAS (0-frame lag post-GBUFFER) and RT=OFF Near CSM.
 *
 * <p>Each OBB is stored as a row-major {@code 3x4} affine matrix mapping unit cube {@code [0,1]^3}
 * into camera-relative world space, paired with a 24-bit packed {@code customIndex}:
 * <ul>
 *   <li>{@code bits 0..5}: 6-bit sRGB R ({@code 0..63})</li>
 *   <li>{@code bits 6..11}: 6-bit sRGB G ({@code 0..63})</li>
 *   <li>{@code bits 12..17}: 6-bit sRGB B ({@code 0..63})</li>
 *   <li>{@code bits 18..21}: 4-bit emission ({@code 0..15})</li>
 *   <li>{@code bit 22}: 1-bit glossy/metallic flag</li>
 *   <li>{@code bit 23}: {@code 1} ({@link #ENTITY_INDEX_BIT}, always {@code >= RT_MAX_META_SLOTS = 16384})</li>
 * </ul>
 */
public final class EntityPartProxyCollector {

    public static final int MAX_OBBS = 512;
    public static final int MAX_CAPTURED_PARTS = 384;
    public static final int ENTITY_INDEX_BIT = 0x00800000;
    public static final int MATCH_ENTITY_NONE = -1;
    public static final int MATCH_ENTITY_UNRESOLVED = -2;

    public static final int DEFAULT_ENTITY_RGB = EntityVisualTraits.DEFAULT_ENTITY_RGB;
    public static final int DEFAULT_BLOCK_ENTITY_RGB = 0x9B7653;

    private static final int MAX_NEARBY_ENTITIES = 128;
    private static final double MAX_ENTITY_DIST = 96.0;
    private static final double MAX_ENTITY_DIST_SQ = MAX_ENTITY_DIST * MAX_ENTITY_DIST;
    private static final double ENTITY_MATCH_PAD_XZ = 0.55;
    private static final double ENTITY_MATCH_PAD_Y_MIN = 0.35;
    private static final double ENTITY_MATCH_PAD_Y_MAX = 0.55;
    private static final float FALLBACK_XZ_INSET = 0.045f;
    private static final float MIN_PART_MAX_DIM = 0.04f;
    private static final float FLAT_THIN_THRESHOLD = 0.02f;
    private static final float FLAT_WIDE_THRESHOLD = 0.15f;
    private static final float MIN_PART_VOLUME = 1e-5f;
    private static final float DUPLICATE_CENTER_EPS = 0.03f;
    private static final float DUPLICATE_SCALE_EPS = 0.06f;
    // Scale-invariant squared equivalent of |scaleSum1 - scaleSum2| < DUPLICATE_SCALE_EPS:
    // for Q = L0^2+L1^2+L2^2 and S = L0+L1+L2, (Q1-Q2)^2 / (Q1+Q2) ≈ (2/3) * (S1-S2)^2.
    private static final float DUPLICATE_SCALE_SQ_FACTOR = (2.0f / 3.0f) * DUPLICATE_SCALE_EPS * DUPLICATE_SCALE_EPS;
    private static final float MIN_SCALE_SQ_SUM = (0.08f * 0.08f) / 3.0f;
    private static final float SLIME_CORE_SCALE_SQ_RATIO = 0.65f * 0.65f;
    private static final int DUPLICATE_LOOKBACK = 12;
    private static final int BE_HASH_SIZE = 1024;
    private static final int BE_HASH_MASK = BE_HASH_SIZE - 1;
    private static final double CAM_TELEPORT_SQ = 64.0 * 64.0;
    private static final double BE_REBUILD_TELEPORT_SQ = 32.0 * 32.0;
    private static final AABB EMPTY_AABB_SENTINEL = new AABB(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    private static final AABB UNIT_CUBE_AABB = new AABB(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);

    private static final class EntitySnapshot {
        int entityId;
        double distSq;
        float matchMinX, matchMinY, matchMinZ;
        float matchMaxX, matchMaxY, matchMaxZ;
        float bbMinX, bbMinY, bbMinZ;
        float bbMaxX, bbMaxY, bbMaxZ;
        float cx, cy, cz;
        float bodyYawRad;
        int baseRgb24;
        int emit4;
        boolean glossy;
        boolean translucent;
        boolean isSheep;
        boolean skipFallback;
        boolean captured;

        void set(
                int entityId, double distSq,
                float bbMinX, float bbMinY, float bbMinZ,
                float bbMaxX, float bbMaxY, float bbMaxZ,
                float matchPadXZ, float matchPadYMin, float matchPadYMax,
                float bodyYawRad,
                int baseRgb24, int emit4, boolean glossy, boolean translucent, boolean isSheep, boolean skipFallback
        ) {
            this.entityId = entityId;
            this.distSq = distSq;
            this.bbMinX = bbMinX;
            this.bbMinY = bbMinY;
            this.bbMinZ = bbMinZ;
            this.bbMaxX = bbMaxX;
            this.bbMaxY = bbMaxY;
            this.bbMaxZ = bbMaxZ;
            this.matchMinX = bbMinX - matchPadXZ;
            this.matchMinY = bbMinY - matchPadYMin;
            this.matchMinZ = bbMinZ - matchPadXZ;
            this.matchMaxX = bbMaxX + matchPadXZ;
            this.matchMaxY = bbMaxY + matchPadYMax;
            this.matchMaxZ = bbMaxZ + matchPadXZ;
            this.cx = 0.5f * (bbMinX + bbMaxX);
            this.cy = 0.5f * (bbMinY + bbMaxY);
            this.cz = 0.5f * (bbMinZ + bbMaxZ);
            this.bodyYawRad = bodyYawRad;
            this.baseRgb24 = baseRgb24;
            this.emit4 = emit4;
            this.glossy = glossy;
            this.translucent = translucent;
            this.isSheep = isSheep;
            this.skipFallback = skipFallback;
            this.captured = false;
        }
    }

    private final EntitySnapshot[] nearbyEntities = new EntitySnapshot[MAX_NEARBY_ENTITIES];
    private int nearbyEntityCount = 0;
    private float nearbyMinX = Float.POSITIVE_INFINITY, nearbyMinY = Float.POSITIVE_INFINITY, nearbyMinZ = Float.POSITIVE_INFINITY;
    private float nearbyMaxX = Float.NEGATIVE_INFINITY, nearbyMaxY = Float.NEGATIVE_INFINITY, nearbyMaxZ = Float.NEGATIVE_INFINITY;
    private final Int2IntOpenHashMap entityIdToSnapshotIdx = new Int2IntOpenHashMap(MAX_NEARBY_ENTITIES);

    // Current-frame finalized OBBs (row-major 3x4 = 12 floats per OBB)
    private final float[] currMats = new float[MAX_OBBS * 12];
    private final int[] currCustomIndices = new int[MAX_OBBS];
    private final boolean[] currTranslucent = new boolean[MAX_OBBS];
    private final float[] currCenters = new float[MAX_OBBS * 3];
    private final float[] currScaleSqSums = new float[MAX_OBBS];
    private int currCount = 0;

    // Previous-frame finalized OBB snapshot for RT=OFF Near CSM (runs before GBUFFER)
    private final float[] prevMats = new float[MAX_OBBS * 12];
    private final int[] prevCustomIndices = new int[MAX_OBBS];
    private final boolean[] prevTranslucent = new boolean[MAX_OBBS];
    private int prevCount = 0;
    private double prevCamX = 0.0;
    private double prevCamY = 0.0;
    private double prevCamZ = 0.0;
    private boolean hasPrevSnapshot = false;

    // Track captured BlockEntity voxel positions in an O(1) zero-alloc open-addressed hash table
    private final long[] capturedBeKeysTable = new long[BE_HASH_SIZE];
    private final int[] capturedBeGenTable = new int[BE_HASH_SIZE];
    private int capturedBeGen = 1;
    private int capturedBeKeyCount = 0;
    private AABB[] beBoundsCache = new AABB[0];
    private final double[] beBoundsScratch = new double[6];

    // Cached static fallback BlockEntity OBBs (zero per-frame getBlockState/getShape/getMapColor on cache hit)
    private static final int MAX_CACHED_FALLBACK_BES = MAX_OBBS;
    private static final int MAX_CACHED_DYNAMIC_BES = 64;
    private static final int LOCAL_BE_WINDOW_RADIUS = 4;
    private static final int LOCAL_BE_WINDOW_DIM = LOCAL_BE_WINDOW_RADIUS * 2 + 1; // 9
    private static final int LOCAL_BE_WINDOW_SIZE = LOCAL_BE_WINDOW_DIM * LOCAL_BE_WINDOW_DIM * LOCAL_BE_WINDOW_DIM; // 729
    private final CompiledSection[] cachedLocalBeSections = new CompiledSection[LOCAL_BE_WINDOW_SIZE];
    private final int[] cachedBeBlockX = new int[MAX_CACHED_FALLBACK_BES];
    private final int[] cachedBeBlockY = new int[MAX_CACHED_FALLBACK_BES];
    private final int[] cachedBeBlockZ = new int[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeMinX = new float[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeMinY = new float[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeMinZ = new float[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeLenX = new float[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeLenY = new float[MAX_CACHED_FALLBACK_BES];
    private final float[] cachedBeLenZ = new float[MAX_CACHED_FALLBACK_BES];
    private final int[] cachedBeCustomIdx = new int[MAX_CACHED_FALLBACK_BES];
    private int cachedBeCount = 0;
    private final BlockEntity[] cachedDynamicBes = new BlockEntity[MAX_CACHED_DYNAMIC_BES];
    private int cachedDynamicBeCount = 0;
    private double cachedBeAnchorX = 0.0;
    private double cachedBeAnchorY = 0.0;
    private double cachedBeAnchorZ = 0.0;
    private int cachedBeCamSecX = Integer.MIN_VALUE;
    private int cachedBeCamSecY = Integer.MIN_VALUE;
    private int cachedBeCamSecZ = Integer.MIN_VALUE;
    private int cachedBeLevelMinY = Integer.MIN_VALUE;
    private int cachedBeLevelHash = 0;
    private long cachedBeVoxelGen = Long.MIN_VALUE;
    private SectionGrid cachedBeGrid = null;
    private boolean deferredBeRebuild = false;

    // Frame state
    private boolean frameActive = false;
    private double currCamX = 0.0;
    private double currCamY = 0.0;
    private double currCamZ = 0.0;

    // First-person player snapshot (cached in beginFrame so RT=OFF frame-0 CSM can also use it)
    private boolean hasFpPlayer = false;
    private float fpRelX, fpRelY, fpRelZ;
    private float fpBodyYawRad;
    private float fpHeadYawRad;
    private float fpHeadPitchRad;
    private float fpWalkPos;
    private float fpWalkSpeed;
    private boolean fpCrouching;
    private boolean fpProne;
    private int fpEmit4;

    public EntityPartProxyCollector() {
        for (int i = 0; i < MAX_NEARBY_ENTITIES; i++) {
            this.nearbyEntities[i] = new EntitySnapshot();
        }
        this.entityIdToSnapshotIdx.defaultReturnValue(MATCH_ENTITY_NONE);
    }

    public void reset() {
        this.nearbyEntityCount = 0;
        this.nearbyMinX = Float.POSITIVE_INFINITY;
        this.nearbyMinY = Float.POSITIVE_INFINITY;
        this.nearbyMinZ = Float.POSITIVE_INFINITY;
        this.nearbyMaxX = Float.NEGATIVE_INFINITY;
        this.nearbyMaxY = Float.NEGATIVE_INFINITY;
        this.nearbyMaxZ = Float.NEGATIVE_INFINITY;
        this.entityIdToSnapshotIdx.clear();
        this.currCount = 0;
        this.prevCount = 0;
        this.hasPrevSnapshot = false;
        clearCapturedBeKeys();
        this.frameActive = false;
        this.hasFpPlayer = false;
        Arrays.fill(this.beBoundsCache, null);
        Arrays.fill(this.cachedLocalBeSections, null);
        this.cachedBeCount = 0;
        if (this.cachedDynamicBeCount > 0) {
            Arrays.fill(this.cachedDynamicBes, 0, this.cachedDynamicBeCount, null);
            this.cachedDynamicBeCount = 0;
        }
        this.cachedBeCamSecX = Integer.MIN_VALUE;
        this.cachedBeCamSecY = Integer.MIN_VALUE;
        this.cachedBeCamSecZ = Integer.MIN_VALUE;
        this.cachedBeLevelMinY = Integer.MIN_VALUE;
        this.cachedBeLevelHash = 0;
        this.cachedBeVoxelGen = Long.MIN_VALUE;
        this.cachedBeGrid = null;
        this.deferredBeRebuild = false;
    }

    /**
     * Packs an entity/BlockEntity part's sRGB color, emission level, and glossy flag into a 24-bit
     * TLAS {@code instanceCustomIndex} with {@link #ENTITY_INDEX_BIT} (bit 23) set.
     */
    public static int packEntityCustomIndex(int r8, int g8, int b8, int emit4, boolean glossy) {
        int cr = Math.clamp(r8, 0, 255);
        int cg = Math.clamp(g8, 0, 255);
        int cb = Math.clamp(b8, 0, 255);
        int r6 = (cr * 63 + 127) / 255;
        int g6 = (cg * 63 + 127) / 255;
        int b6 = (cb * 63 + 127) / 255;
        int e4 = Math.clamp(emit4, 0, 15);
        return ENTITY_INDEX_BIT
                | r6
                | (g6 << 6)
                | (b6 << 12)
                | (e4 << 18)
                | (glossy ? (1 << 22) : 0);
    }

    public static int packEntityCustomIndexRgb24(int rgb24, int emit4, boolean glossy) {
        return packEntityCustomIndex((rgb24 >> 16) & 0xFF, (rgb24 >> 8) & 0xFF, rgb24 & 0xFF, emit4, glossy);
    }

    public static int modulateRgb24(int baseRgb24, int argbTint) {
        int tintRgb = argbTint & 0x00FFFFFF;
        if (tintRgb == 0x00FFFFFF) {
            return baseRgb24 & 0x00FFFFFF;
        }
        int br = (baseRgb24 >> 16) & 0xFF;
        int bg = (baseRgb24 >> 8) & 0xFF;
        int bb = baseRgb24 & 0xFF;
        int tr = (tintRgb >> 16) & 0xFF;
        int tg = (tintRgb >> 8) & 0xFF;
        int tb = tintRgb & 0xFF;
        int r = (br * tr + 127) / 255;
        int g = (bg * tg + 127) / 255;
        int b = (bb * tb + 127) / 255;
        return (r << 16) | (g << 8) | b;
    }

    /**
     * Pure math helper: computes the row-major {@code 3x4} OBB matrix mapping unit cube {@code [0,1]^3}
     * to world space from a {@code ModelPart} pose matrix and local cube bounds (in Minecraft 1/16 block units).
     *
     * @return {@code true} if the cube is non-degenerate and written to {@code outMat12} at {@code offset}
     */
    public static boolean computeCubeObbMatrix(
            Matrix4f pose,
            float minX16, float minY16, float minZ16,
            float maxX16, float maxY16, float maxZ16,
            float[] outMat12,
            int offset
    ) {
        if (pose == null) {
            return false;
        }
        float lx0 = Math.min(minX16, maxX16) * (1.0f / 16.0f);
        float ly0 = Math.min(minY16, maxY16) * (1.0f / 16.0f);
        float lz0 = Math.min(minZ16, maxZ16) * (1.0f / 16.0f);
        float dx = Math.abs(maxX16 - minX16) * (1.0f / 16.0f);
        float dy = Math.abs(maxY16 - minY16) * (1.0f / 16.0f);
        float dz = Math.abs(maxZ16 - minZ16) * (1.0f / 16.0f);

        float maxDim = Math.max(dx, Math.max(dy, dz));
        if (!Float.isFinite(maxDim) || maxDim < MIN_PART_MAX_DIM) {
            return false;
        }

        // Thicken flat planes (capes/wings/banners/elytra) to 0.02m centered so RT never z-fights.
        if (dx < FLAT_THIN_THRESHOLD && dy >= FLAT_WIDE_THRESHOLD && dz >= FLAT_WIDE_THRESHOLD) {
            lx0 -= 0.5f * (FLAT_THIN_THRESHOLD - dx);
            dx = FLAT_THIN_THRESHOLD;
        } else if (dy < FLAT_THIN_THRESHOLD && dx >= FLAT_WIDE_THRESHOLD && dz >= FLAT_WIDE_THRESHOLD) {
            ly0 -= 0.5f * (FLAT_THIN_THRESHOLD - dy);
            dy = FLAT_THIN_THRESHOLD;
        } else if (dz < FLAT_THIN_THRESHOLD && dx >= FLAT_WIDE_THRESHOLD && dy >= FLAT_WIDE_THRESHOLD) {
            lz0 -= 0.5f * (FLAT_THIN_THRESHOLD - dz);
            dz = FLAT_THIN_THRESHOLD;
        }

        if (dx * dy * dz < MIN_PART_VOLUME) {
            return false;
        }

        float m00 = pose.m00(), m01 = pose.m01(), m02 = pose.m02();
        float m10 = pose.m10(), m11 = pose.m11(), m12 = pose.m12();
        float m20 = pose.m20(), m21 = pose.m21(), m22 = pose.m22();
        float m30 = pose.m30(), m31 = pose.m31(), m32 = pose.m32();

        float r00 = m00 * dx, r01 = m10 * dy, r02 = m20 * dz;
        float r03 = m00 * lx0 + m10 * ly0 + m20 * lz0 + m30;
        float r10 = m01 * dx, r11 = m11 * dy, r12 = m21 * dz;
        float r13 = m01 * lx0 + m11 * ly0 + m21 * lz0 + m31;
        float r20 = m02 * dx, r21 = m12 * dy, r22 = m22 * dz;
        float r23 = m02 * lx0 + m12 * ly0 + m22 * lz0 + m32;

        if (!Float.isFinite(r00) || !Float.isFinite(r01) || !Float.isFinite(r02) || !Float.isFinite(r03)
                || !Float.isFinite(r10) || !Float.isFinite(r11) || !Float.isFinite(r12) || !Float.isFinite(r13)
                || !Float.isFinite(r20) || !Float.isFinite(r21) || !Float.isFinite(r22) || !Float.isFinite(r23)) {
            return false;
        }

        float col0Sq = r00 * r00 + r10 * r10 + r20 * r20;
        float col1Sq = r01 * r01 + r11 * r11 + r21 * r21;
        float col2Sq = r02 * r02 + r12 * r12 + r22 * r22;
        if (col0Sq < 1e-6f || col1Sq < 1e-6f || col2Sq < 1e-6f) {
            return false;
        }

        outMat12[offset] = r00;
        outMat12[offset + 1] = r01;
        outMat12[offset + 2] = r02;
        outMat12[offset + 3] = r03;
        outMat12[offset + 4] = r10;
        outMat12[offset + 5] = r11;
        outMat12[offset + 6] = r12;
        outMat12[offset + 7] = r13;
        outMat12[offset + 8] = r20;
        outMat12[offset + 9] = r21;
        outMat12[offset + 10] = r22;
        outMat12[offset + 11] = r23;
        return true;
    }

    /**
     * Snapshots nearby entities ({@code <= 96 m}, distance-sorted nearest first, works in Overworld,
     * Nether, and End) before {@code ShadowMap} and {@code GBUFFER}.
     */
    public void beginFrame(
            ClientLevel level,
            double camX, double camY, double camZ,
            float partialTick,
            boolean firstPerson,
            Entity cameraEntity
    ) {
        this.currCount = 0;
        this.nearbyEntityCount = 0;
        clearCapturedBeKeys();
        this.currCamX = camX;
        this.currCamY = camY;
        this.currCamZ = camZ;
        this.hasFpPlayer = false;

        if (level == null || !HybridConfig.ENABLED) {
            this.frameActive = false;
            return;
        }

        // Discard stale prev snapshot on camera teleport.
        if (this.hasPrevSnapshot) {
            double jx = camX - this.prevCamX;
            double jy = camY - this.prevCamY;
            double jz = camZ - this.prevCamZ;
            if (jx * jx + jy * jy + jz * jz > CAM_TELEPORT_SQ) {
                this.hasPrevSnapshot = false;
                this.prevCount = 0;
            }
        }

        Minecraft mc = Minecraft.getInstance();
        DeltaTracker deltaTracker = (mc != null) ? mc.getDeltaTracker() : null;
        TickRateManager tickRateManager = level.tickRateManager();
        final boolean hasTracker = deltaTracker != null && tickRateManager != null;
        final boolean runsNormally = !hasTracker || tickRateManager.runsNormally();
        final float ptNormal = hasTracker ? deltaTracker.getGameTimeDeltaPartialTick(true) : partialTick;
        final float ptFrozen = (!runsNormally) ? deltaTracker.getGameTimeDeltaPartialTick(false) : ptNormal;

        // Snapshot first-person player state (even though vanilla skips drawing player in GBUFFER).
        if (firstPerson && cameraEntity != null && !cameraEntity.isRemoved()
                && !cameraEntity.isSpectator() && !cameraEntity.isInvisible()) {
            float fpPt = (runsNormally || !tickRateManager.isEntityFrozen(cameraEntity)) ? ptNormal : ptFrozen;
            double px = Mth.lerp(fpPt, cameraEntity.xOld, cameraEntity.getX());
            double py = Mth.lerp(fpPt, cameraEntity.yOld, cameraEntity.getY());
            double pz = Mth.lerp(fpPt, cameraEntity.zOld, cameraEntity.getZ());
            this.fpRelX = (float) (px - camX);
            this.fpRelY = (float) (py - camY);
            this.fpRelZ = (float) (pz - camZ);
            this.fpBodyYawRad = (float) Math.toRadians(computeEntityYawDeg(cameraEntity, fpPt));
            this.fpHeadYawRad = (float) Math.toRadians(lerpAngleDeg(fpPt, cameraEntity.yRotO, cameraEntity.getYRot()));
            float headPitchDeg = Mth.clamp(Mth.lerp(fpPt, cameraEntity.xRotO, cameraEntity.getXRot()), -85.0f, 85.0f);
            this.fpHeadPitchRad = (float) Math.toRadians(headPitchDeg);
            this.fpCrouching = cameraEntity.isCrouching();
            this.fpEmit4 = cameraEntity.displayFireAnimation() ? 10 : 0;
            if (cameraEntity instanceof LivingEntity living) {
                this.fpWalkPos = living.walkAnimation.position(fpPt);
                this.fpWalkSpeed = Math.min(living.walkAnimation.speed(fpPt), 1.0f);
                this.fpProne = living.isFallFlying() || living.isVisuallySwimming();
            } else {
                this.fpWalkPos = 0.0f;
                this.fpWalkSpeed = 0.0f;
                this.fpProne = false;
            }
            this.hasFpPlayer = true;
        }

        int count = 0;
        int farthestIdx = 0;
        double farthestDistSq = -1.0;

        ObjectArrayList<Entity> frameEntities = MovingEntityTracker.getFrameEntities(level, camX, camY, camZ, cameraEntity);
        for (int ei = 0, en = frameEntities.size(); ei < en; ei++) {
            Entity entity = frameEntities.get(ei);
            if (EntityVisualTraits.isExcludedFromTracking(entity, firstPerson, cameraEntity)
                    || entity.isInvisible()) {
                continue;
            }
            float entPt = (runsNormally || !tickRateManager.isEntityFrozen(entity)) ? ptNormal : ptFrozen;

            double ex = Mth.lerp(entPt, entity.xOld, entity.getX());
            double ey = Mth.lerp(entPt, entity.yOld, entity.getY());
            double ez = Mth.lerp(entPt, entity.zOld, entity.getZ());
            double rx = ex - camX;
            double ry = ey - camY;
            double rz = ez - camZ;
            double distSq = rx * rx + ry * ry + rz * rz;
            if (distSq > MAX_ENTITY_DIST_SQ) {
                continue;
            }

            int slot;
            if (count < MAX_NEARBY_ENTITIES) {
                slot = count++;
            } else if (distSq < farthestDistSq) {
                slot = farthestIdx;
            } else {
                continue;
            }

            AABB bb = entity.getBoundingBox();
            double bxOff = (ex - entity.getX()) - camX;
            double byOff = (ey - entity.getY()) - camY;
            double bzOff = (ez - entity.getZ()) - camZ;
            float bbMinX = (float) (bb.minX + bxOff);
            float bbMinY = (float) (bb.minY + byOff);
            float bbMinZ = (float) (bb.minZ + bzOff);
            float bbMaxX = (float) (bb.maxX + bxOff);
            float bbMaxY = (float) (bb.maxY + byOff);
            float bbMaxZ = (float) (bb.maxZ + bzOff);

            float bodyYawRad = (float) Math.toRadians(computeEntityYawDeg(entity, entPt));
            boolean skipFallback = false;

            int baseRgb = EntityVisualTraits.resolveProxyBaseRgb24(entity);
            int emit4 = EntityVisualTraits.resolveProxyEmit4(entity);
            boolean glossy = EntityVisualTraits.isGlossyProxy(entity);
            boolean translucent = EntityVisualTraits.isTranslucentGel(entity);
            boolean isSheep = entity instanceof Sheep;

            float matchPadXZ = (float) EntityVisualTraits.getMatchPadXZ(entity, ENTITY_MATCH_PAD_XZ);
            float matchPadYMin = (float) EntityVisualTraits.getMatchPadYMin(entity, ENTITY_MATCH_PAD_Y_MIN);
            float matchPadYMax = (float) EntityVisualTraits.getMatchPadYMax(entity, ENTITY_MATCH_PAD_Y_MAX);
            this.nearbyEntities[slot].set(
                    entity.getId(), distSq,
                    bbMinX, bbMinY, bbMinZ,
                    bbMaxX, bbMaxY, bbMaxZ,
                    matchPadXZ, matchPadYMin, matchPadYMax,
                    bodyYawRad,
                    baseRgb, emit4, glossy, translucent, isSheep, skipFallback
            );

            if (count == MAX_NEARBY_ENTITIES) {
                farthestIdx = 0;
                farthestDistSq = this.nearbyEntities[0].distSq;
                for (int i = 1; i < MAX_NEARBY_ENTITIES; i++) {
                    double d = this.nearbyEntities[i].distSq;
                    if (d > farthestDistSq) {
                        farthestDistSq = d;
                        farthestIdx = i;
                    }
                }
            }
        }

        // Insertion-sort ascending by distance so closer entities win fallback budget & part matching.
        for (int i = 1; i < count; i++) {
            EntitySnapshot key = this.nearbyEntities[i];
            int j = i - 1;
            while (j >= 0 && this.nearbyEntities[j].distSq > key.distSq) {
                this.nearbyEntities[j + 1] = this.nearbyEntities[j];
                j--;
            }
            this.nearbyEntities[j + 1] = key;
        }

        this.nearbyEntityCount = count;
        this.entityIdToSnapshotIdx.clear();
        float nMinX = Float.POSITIVE_INFINITY, nMinY = Float.POSITIVE_INFINITY, nMinZ = Float.POSITIVE_INFINITY;
        float nMaxX = Float.NEGATIVE_INFINITY, nMaxY = Float.NEGATIVE_INFINITY, nMaxZ = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < count; i++) {
            EntitySnapshot e = this.nearbyEntities[i];
            this.entityIdToSnapshotIdx.put(e.entityId, i);
            if (e.matchMinX < nMinX) nMinX = e.matchMinX;
            if (e.matchMinY < nMinY) nMinY = e.matchMinY;
            if (e.matchMinZ < nMinZ) nMinZ = e.matchMinZ;
            if (e.matchMaxX > nMaxX) nMaxX = e.matchMaxX;
            if (e.matchMaxY > nMaxY) nMaxY = e.matchMaxY;
            if (e.matchMaxZ > nMaxZ) nMaxZ = e.matchMaxZ;
        }
        this.nearbyMinX = nMinX;
        this.nearbyMinY = nMinY;
        this.nearbyMinZ = nMinZ;
        this.nearbyMaxX = nMaxX;
        this.nearbyMaxY = nMaxY;
        this.nearbyMaxZ = nMaxZ;
        this.frameActive = true;
    }

    /**
     * Resolves the matched nearby entity index once per {@code ModelPart} so multi-cube parts do not
     * re-scan up to 128 entities per cube. Uses {@code hintEntityId} (from {@link ModelPartMotionTracker})
     * for an O(1) lookup when available, falling back to a single scan on miss.
     *
     * @return snapshot index in {@code [0, nearbyEntityCount)}, or {@link #MATCH_ENTITY_NONE} for BlockEntities
     */
    public int matchEntityForModelPart(Matrix4f pose, CubeModel firstCube, int hintEntityId) {
        if (!this.frameActive || this.currCount >= MAX_CAPTURED_PARTS
                || pose == null || firstCube == null || this.nearbyEntityCount == 0) {
            return MATCH_ENTITY_NONE;
        }
        float lcx = (firstCube.minX + firstCube.maxX) * (0.5f / 16.0f);
        float lcy = (firstCube.minY + firstCube.maxY) * (0.5f / 16.0f);
        float lcz = (firstCube.minZ + firstCube.maxZ) * (0.5f / 16.0f);
        float cx = pose.m00() * lcx + pose.m10() * lcy + pose.m20() * lcz + pose.m30();
        float cy = pose.m01() * lcx + pose.m11() * lcy + pose.m21() * lcz + pose.m31();
        float cz = pose.m02() * lcx + pose.m12() * lcy + pose.m22() * lcz + pose.m32();
        if (cx < this.nearbyMinX || cx > this.nearbyMaxX
                || cy < this.nearbyMinY || cy > this.nearbyMaxY
                || cz < this.nearbyMinZ || cz > this.nearbyMaxZ
                || cx * cx + cy * cy + cz * cz > MAX_ENTITY_DIST_SQ) {
            return MATCH_ENTITY_NONE;
        }

        if (hintEntityId != ModelPartMotionTracker.ENTITY_ID_NONE) {
            int idx = this.entityIdToSnapshotIdx.get(hintEntityId);
            if (idx >= 0 && idx < this.nearbyEntityCount) {
                EntitySnapshot e = this.nearbyEntities[idx];
                if (cx >= e.matchMinX && cx <= e.matchMaxX
                        && cy >= e.matchMinY && cy <= e.matchMaxY
                        && cz >= e.matchMinZ && cz <= e.matchMaxZ) {
                    return idx;
                }
            }
        }

        int bestIdx = MATCH_ENTITY_NONE;
        float bestDistSq = Float.MAX_VALUE;
        for (int i = 0; i < this.nearbyEntityCount; i++) {
            EntitySnapshot e = this.nearbyEntities[i];
            if (cx >= e.matchMinX && cx <= e.matchMaxX
                    && cy >= e.matchMinY && cy <= e.matchMaxY
                    && cz >= e.matchMinZ && cz <= e.matchMaxZ) {
                float dx = cx - e.cx;
                float dy = cy - e.cy;
                float dz = cz - e.cz;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < bestDistSq) {
                    bestDistSq = d2;
                    bestIdx = i;
                }
            }
        }
        return bestIdx;
    }

    /**
     * Captures a rendered {@code ModelPart.Cube} during {@code GBUFFER} into the current-frame OBB list.
     *
     * @param pose      camera-relative model pose matrix
     * @param cubeModel cube local bounds (in 1/16 block units)
     * @param argbColor raw ARGB32 vertex tint passed to {@code ModelPart.compile}
     */
    public void recordModelPartCube(Matrix4f pose, CubeModel cubeModel, int argbColor) {
        recordModelPartCube(pose, cubeModel, argbColor, MATCH_ENTITY_UNRESOLVED);
    }

    /**
     * Captures a rendered {@code ModelPart.Cube} with an optional pre-matched entity index from
     * {@link #matchEntityForModelPart} to avoid redundant per-cube entity scans.
     */
    public void recordModelPartCube(Matrix4f pose, CubeModel cubeModel, int argbColor, int matchedEntityIdx) {
        if (!this.frameActive || this.currCount >= MAX_CAPTURED_PARTS || pose == null || cubeModel == null) {
            return;
        }
        // Skip invisible or near-invisible alpha fade layers so ghosts/spectators don't cast opaque shadows.
        if (((argbColor >>> 24) & 0xFF) < 32) {
            return;
        }
        int dstIdx = this.currCount;
        int matOff = dstIdx * 12;
        if (!computeCubeObbMatrix(
                pose,
                cubeModel.minX, cubeModel.minY, cubeModel.minZ,
                cubeModel.maxX, cubeModel.maxY, cubeModel.maxZ,
                this.currMats, matOff)) {
            return;
        }

        float r00 = this.currMats[matOff], r01 = this.currMats[matOff + 1], r02 = this.currMats[matOff + 2], r03 = this.currMats[matOff + 3];
        float r10 = this.currMats[matOff + 4], r11 = this.currMats[matOff + 5], r12 = this.currMats[matOff + 6], r13 = this.currMats[matOff + 7];
        float r20 = this.currMats[matOff + 8], r21 = this.currMats[matOff + 9], r22 = this.currMats[matOff + 10], r23 = this.currMats[matOff + 11];

        float cx = 0.5f * (r00 + r01 + r02) + r03;
        float cy = 0.5f * (r10 + r11 + r12) + r13;
        float cz = 0.5f * (r20 + r21 + r22) + r23;
        if (cx * cx + cy * cy + cz * cz > MAX_ENTITY_DIST_SQ) {
            return;
        }

        float scaleSqSum = (r00 * r00 + r10 * r10 + r20 * r20)
                + (r01 * r01 + r11 * r11 + r21 * r21)
                + (r02 * r02 + r12 * r12 + r22 * r22);
        if (scaleSqSum < MIN_SCALE_SQ_SUM) {
            return;
        }

        // Match nearest entity containing part center (O(1) when pre-matched per ModelPart).
        EntitySnapshot matched = null;
        if (matchedEntityIdx >= 0 && matchedEntityIdx < this.nearbyEntityCount) {
            matched = this.nearbyEntities[matchedEntityIdx];
        } else if (matchedEntityIdx == MATCH_ENTITY_UNRESOLVED
                && this.nearbyEntityCount > 0
                && cx >= this.nearbyMinX && cx <= this.nearbyMaxX
                && cy >= this.nearbyMinY && cy <= this.nearbyMaxY
                && cz >= this.nearbyMinZ && cz <= this.nearbyMaxZ) {
            float bestDistSq = Float.MAX_VALUE;
            for (int i = 0; i < this.nearbyEntityCount; i++) {
                EntitySnapshot e = this.nearbyEntities[i];
                if (cx >= e.matchMinX && cx <= e.matchMaxX
                        && cy >= e.matchMinY && cy <= e.matchMaxY
                        && cz >= e.matchMinZ && cz <= e.matchMaxZ) {
                    float dx = cx - e.cx;
                    float dy = cy - e.cy;
                    float dz = cz - e.cz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < bestDistSq) {
                        bestDistSq = d2;
                        matched = e;
                    }
                }
            }
        }

        // Always record the cube's voxel position in capturedBeKeysTable (deduplicated) even if
        // matched != null: if a nearby mob overlaps a Sign/Chest/Bed/Banner's block, we must
        // never emit a duplicate axis-aligned fallback BlockEntity box on top of its ModelPart OBBs.
        int bx = Mth.floor(this.currCamX + cx);
        int by = Mth.floor(this.currCamY + cy);
        int bz = Mth.floor(this.currCamZ + cz);
        recordCapturedBlockKey(bx, by, bz);

        int rgb24;
        int emit4;
        boolean glossy;
        boolean translucent;
        int tintRgb = argbColor & 0x00FFFFFF;
        if (matched != null) {
            matched.captured = true;
            if (matched.isSheep && tintRgb != 0x00FFFFFF) {
                rgb24 = tintRgb;
            } else {
                rgb24 = modulateRgb24(matched.baseRgb24, argbColor);
            }
            emit4 = matched.emit4;
            translucent = matched.translucent;
            if (translucent) {
                // For Slimes, distinguish the smaller inner core cube from the outer gel cube
                // via bit 22 (glossy = true => slightly denser green core, false => soft outer gel).
                float bbDx = matched.bbMaxX - matched.bbMinX;
                float bbDy = matched.bbMaxY - matched.bbMinY;
                float bbDz = matched.bbMaxZ - matched.bbMinZ;
                float bbExtentSqSum = bbDx * bbDx + bbDy * bbDy + bbDz * bbDz;
                glossy = scaleSqSum < bbExtentSqSum * SLIME_CORE_SCALE_SQ_RATIO;
            } else {
                glossy = matched.glossy;
            }
        } else {
            // Non-entity ModelPart (chest, bed, shulker, bell, banner, sign).
            rgb24 = modulateRgb24(DEFAULT_BLOCK_ENTITY_RGB, argbColor);
            emit4 = 0;
            glossy = false;
            translucent = false;
        }

        int customIdx = packEntityCustomIndexRgb24(rgb24, emit4, glossy);

        // Suppress coplanar multi-layer duplicates (armor, sheep wool overlay, glowing eyes)
        // to avoid RT z-fighting and preserve OBB budget.
        int lookStart = Math.max(0, dstIdx - DUPLICATE_LOOKBACK);
        for (int k = dstIdx - 1; k >= lookStart; k--) {
            int cOff = k * 3;
            float diffC = Math.abs(cx - this.currCenters[cOff])
                    + Math.abs(cy - this.currCenters[cOff + 1])
                    + Math.abs(cz - this.currCenters[cOff + 2]);
            if (diffC < DUPLICATE_CENTER_EPS) {
                float prevScaleSq = this.currScaleSqSums[k];
                float diffScaleSq = scaleSqSum - prevScaleSq;
                if (diffScaleSq * diffScaleSq < DUPLICATE_SCALE_SQ_FACTOR * (scaleSqSum + prevScaleSq)) {
                    if (tintRgb != 0x00FFFFFF) {
                        this.currCustomIndices[k] = customIdx;
                        this.currTranslucent[k] = translucent;
                    }
                    return;
                }
            }
        }

        ensurePositiveDeterminant(this.currMats, matOff);
        int cOff = dstIdx * 3;
        this.currCenters[cOff] = cx;
        this.currCenters[cOff + 1] = cy;
        this.currCenters[cOff + 2] = cz;
        this.currScaleSqSums[dstIdx] = scaleSqSum;
        this.currCustomIndices[dstIdx] = customIdx;
        this.currTranslucent[dstIdx] = translucent;
        this.currCount = dstIdx + 1;
    }

    /**
     * Finalizes the current frame's OBB list right after {@code GBUFFER} and before {@code TlasBuilder.build}:
     * appends articulated first-person player OBBs, yaw-rotated offscreen/mid-range entity fallback OBBs,
     * and non-solid BlockEntity fallbacks, then saves the double-buffered snapshot for {@code RT=OFF} Near CSM.
     */
    public void finalizeForTlas(ClientLevel level) {
        if (!this.frameActive) {
            return;
        }

        // 1. First-person player articulated humanoid shadow/reflection OBBs.
        if (this.hasFpPlayer) {
            emitFirstPersonPlayerObbs();
        }

        // 2. Yaw-rotated off-screen & mid-range fallback OBBs (<= 96 m) for uncaptured entities.
        for (int i = 0; i < this.nearbyEntityCount && this.currCount < MAX_OBBS; i++) {
            EntitySnapshot e = this.nearbyEntities[i];
            if (e.captured || e.skipFallback) {
                continue;
            }
            float wRaw = e.bbMaxX - e.bbMinX;
            float h = e.bbMaxY - e.bbMinY;
            float dRaw = e.bbMaxZ - e.bbMinZ;
            if (wRaw <= 0.04f || h <= 0.04f || dRaw <= 0.04f) {
                continue;
            }
            float insetX = Math.min(FALLBACK_XZ_INSET, wRaw * 0.30f);
            float insetZ = Math.min(FALLBACK_XZ_INSET, dRaw * 0.30f);
            float w = Math.max(0.06f, wRaw - 2.0f * insetX);
            float d = Math.max(0.06f, dRaw - 2.0f * insetZ);
            int customIdx = packEntityCustomIndexRgb24(e.baseRgb24, e.emit4, e.glossy);
            emitYawRotatedBox(e.cx, e.bbMinY, e.cz, w, h, d, e.bodyYawRad, customIdx, e.translucent);
        }

        // 3. Fallback non-solid BlockEntities behind camera / not captured during GBUFFER.
        if (level != null && this.currCount < MAX_OBBS) {
            appendFallbackBlockEntities(level);
        }

        // 4. Snapshot finalized OBBs for next frame's RT=OFF Near CSM (0 allocations).
        if (this.currCount > 0) {
            System.arraycopy(this.currMats, 0, this.prevMats, 0, this.currCount * 12);
            System.arraycopy(this.currCustomIndices, 0, this.prevCustomIndices, 0, this.currCount);
            System.arraycopy(this.currTranslucent, 0, this.prevTranslucent, 0, this.currCount);
        }
        this.prevCount = this.currCount;
        this.prevCamX = this.currCamX;
        this.prevCamY = this.currCamY;
        this.prevCamZ = this.currCamZ;
        this.hasPrevSnapshot = true;
        this.frameActive = false;
    }

    /**
     * Writes camera-relative {@code 3x4} row-major OBBs (48 B/proxy) into {@code dstPtr} for the
     * {@code RT=OFF} Near CSM {@code shadow_proxy.vsh} pass, frustum-culled against {@code shadowVP}.
     * Uses previous frame's articulated OBBs re-anchored to {@code (camX, camY, camZ)} when available,
     * falling back to current-frame yaw-rotated entities + first-person player on frame 0 / post-teleport.
     */
    public int writeCsmProxies(
            Matrix4f shadowVP,
            double camX, double camY, double camZ,
            long dstPtr,
            int maxProxies
    ) {
        if (shadowVP == null || dstPtr == 0L || maxProxies <= 0) {
            return 0;
        }
        final int cap = Math.min(maxProxies, MAX_OBBS);
        final float m00 = shadowVP.m00(), m10 = shadowVP.m10(), m20 = shadowVP.m20(), m30 = shadowVP.m30();
        final float m01 = shadowVP.m01(), m11 = shadowVP.m11(), m21 = shadowVP.m21(), m31 = shadowVP.m31();
        final float m02 = shadowVP.m02(), m12 = shadowVP.m12(), m22 = shadowVP.m22(), m32 = shadowVP.m32();
        final float absM00 = Math.abs(m00), absM10 = Math.abs(m10), absM20 = Math.abs(m20);
        final float absM01 = Math.abs(m01), absM11 = Math.abs(m11), absM21 = Math.abs(m21);
        final float absM02 = Math.abs(m02), absM12 = Math.abs(m12), absM22 = Math.abs(m22);

        int written = 0;

        if (this.hasPrevSnapshot && this.prevCount > 0) {
            float shiftX = (float) (this.prevCamX - camX);
            float shiftY = (float) (this.prevCamY - camY);
            float shiftZ = (float) (this.prevCamZ - camZ);
            for (int i = 0; i < this.prevCount && written < cap; i++) {
                // Skip translucent outer gel cubes in depth-only CSM (RT=OFF) so Slimes never cast
                // a solid pitch-black block shadow; inner core cube (bit 22 set) still casts a small soft core.
                if (this.prevTranslucent[i] && ((this.prevCustomIndices[i] >> 22) & 1) == 0) {
                    continue;
                }
                int off = i * 12;
                float r00 = this.prevMats[off], r01 = this.prevMats[off + 1], r02 = this.prevMats[off + 2], r03 = this.prevMats[off + 3] + shiftX;
                float r10 = this.prevMats[off + 4], r11 = this.prevMats[off + 5], r12 = this.prevMats[off + 6], r13 = this.prevMats[off + 7] + shiftY;
                float r20 = this.prevMats[off + 8], r21 = this.prevMats[off + 9], r22 = this.prevMats[off + 10], r23 = this.prevMats[off + 11] + shiftZ;
                if (writeCsmObbIfVisible(
                        dstPtr, written,
                        r00, r01, r02, r03,
                        r10, r11, r12, r13,
                        r20, r21, r22, r23,
                        m00, m10, m20, m30, m01, m11, m21, m31, m02, m12, m22, m32,
                        absM00, absM10, absM20, absM01, absM11, absM21, absM02, absM12, absM22)) {
                    written++;
                }
            }
            return written;
        }

        // Frame 0 / post-teleport fallback: write current-frame yaw-rotated entities + first-person player.
        int savedCurrCount = this.currCount;
        if (this.hasFpPlayer) {
            emitFirstPersonPlayerObbs();
        }
        for (int i = 0; i < this.nearbyEntityCount && this.currCount < MAX_OBBS; i++) {
            EntitySnapshot e = this.nearbyEntities[i];
            if (e.skipFallback || e.translucent) {
                continue;
            }
            float wRaw = e.bbMaxX - e.bbMinX;
            float h = e.bbMaxY - e.bbMinY;
            float dRaw = e.bbMaxZ - e.bbMinZ;
            if (wRaw <= 0.04f || h <= 0.04f || dRaw <= 0.04f) {
                continue;
            }
            float insetX = Math.min(FALLBACK_XZ_INSET, wRaw * 0.30f);
            float insetZ = Math.min(FALLBACK_XZ_INSET, dRaw * 0.30f);
            float w = Math.max(0.06f, wRaw - 2.0f * insetX);
            float d = Math.max(0.06f, dRaw - 2.0f * insetZ);
            emitYawRotatedBox(e.cx, e.bbMinY, e.cz, w, h, d, e.bodyYawRad, 0);
        }
        for (int i = savedCurrCount; i < this.currCount && written < cap; i++) {
            int off = i * 12;
            if (writeCsmObbIfVisible(
                    dstPtr, written,
                    this.currMats[off], this.currMats[off + 1], this.currMats[off + 2], this.currMats[off + 3],
                    this.currMats[off + 4], this.currMats[off + 5], this.currMats[off + 6], this.currMats[off + 7],
                    this.currMats[off + 8], this.currMats[off + 9], this.currMats[off + 10], this.currMats[off + 11],
                    m00, m10, m20, m30, m01, m11, m21, m31, m02, m12, m22, m32,
                    absM00, absM10, absM20, absM01, absM11, absM21, absM02, absM12, absM22)) {
                written++;
            }
        }
        // Restore currCount so GBUFFER capture starts cleanly at 0.
        this.currCount = savedCurrCount;
        return written;
    }

    public int getObbCount() {
        return this.currCount;
    }

    public float[] getObbMatrices() {
        return this.currMats;
    }

    public int getObbCustomIndex(int index) {
        return this.currCustomIndices[index];
    }

    public boolean isObbTranslucent(int index) {
        return this.currTranslucent[index];
    }

    private void emitFirstPersonPlayerObbs() {
        final float yaw = this.fpBodyYawRad;
        final float sinY = (float) Math.sin(yaw);
        final float cosY = (float) Math.cos(yaw);
        // Minecraft yaw basis: Forward F = (-sinY, 0, cosY), Right R = (cosY, 0, sinY), Up U = (0, 1, 0)
        final float rx = cosY, rz = sinY;
        final float fx = -sinY, fz = cosY;

        final float bx = this.fpRelX;
        final float by = this.fpRelY;
        final float bz = this.fpRelZ;
        final int emit4 = this.fpEmit4;

        final int skinIdx = packEntityCustomIndexRgb24(0xC49674, emit4, false);
        final int torsoIdx = packEntityCustomIndexRgb24(0x4C8FA6, emit4, false);
        final int legIdx = packEntityCustomIndexRgb24(0x3E4680, emit4, false);

        if (this.fpProne) {
            // Horizontal torso + head when swimming / elytra flying (primary view is rasterized,
            // so full-size player parts never clip the camera while casting true shadows & reflections).
            emitYawRotatedBox(
                    bx - fx * 0.42f, by + 0.08f, bz - fz * 0.42f,
                    0.47f, 0.28f, 1.15f, yaw, torsoIdx);
            emitYawRotatedBox(
                    bx + fx * 0.34f, by + 0.04f, bz + fz * 0.34f,
                    0.469f, 0.469f, 0.469f, this.fpHeadYawRad, skinIdx);
            return;
        }

        // Exact Minecraft PlayerModel proportions (scale 0.9375, 1 px = 0.05859375 m):
        // legs 4x12x4, torso 8x12x4, arms 4x12x4, head 8x8x8 (0.469^3 m).
        // Add 0.07m ground clearance to leg bottom so upward GI rays from grass beneath the
        // player's unseen 1st-person feet never originate inside the leg OBBs.
        final float legGroundClearance = 0.07f;
        float swing = (float) Math.sin(this.fpWalkPos * 0.6662f) * 0.72f * this.fpWalkSpeed;
        float legH = this.fpCrouching ? 0.62f : 0.703f;
        float legBoxH = legH - legGroundClearance;
        float torsoH = this.fpCrouching ? 0.62f : 0.703f;
        float armH = this.fpCrouching ? 0.62f : 0.703f;

        // Left & right legs pivoted at hips (y = by + legH), swung around local Right axis R.
        emitSwungLimb(bx + rx * 0.117f, by + legH, bz + rz * 0.117f,
                rx, rz, fx, fz, 0.234f, legBoxH, 0.234f, swing, legIdx);
        emitSwungLimb(bx - rx * 0.117f, by + legH, bz - rz * 0.117f,
                rx, rz, fx, fz, 0.234f, legBoxH, 0.234f, -swing, legIdx);

        // Torso
        emitYawRotatedBox(bx, by + legH, bz, 0.469f, torsoH, 0.234f, yaw, torsoIdx);

        // Left & right arms pivoted at shoulders, swung opposite to legs.
        float shoulderY = by + legH + torsoH;
        emitSwungLimb(bx + rx * 0.352f, shoulderY, bz + rz * 0.352f,
                rx, rz, fx, fz, 0.234f, armH, 0.234f, -swing * 0.85f, skinIdx);
        emitSwungLimb(bx - rx * 0.352f, shoulderY, bz - rz * 0.352f,
                rx, rz, fx, fz, 0.234f, armH, 0.234f, swing * 0.85f, skinIdx);

        // Full 8x8x8 (0.469 m) player head pivoted at the neck and rotated by head yaw & pitch.
        // Primary camera view is rasterized (not ray-traced), so full head height casts an accurate
        // humanoid shadow and water/mirror reflection without ever clipping the camera.
        float neckY = by + legH + torsoH - (this.fpCrouching ? 0.04f : 0.0f);
        float neckFwd = this.fpCrouching ? 0.08f : 0.0f;
        emitPivotedHeadBox(
                bx + fx * neckFwd, neckY, bz + fz * neckFwd,
                0.469f, this.fpHeadYawRad, this.fpHeadPitchRad, skinIdx);
    }

    /**
     * Computes a row-major 3x4 affine matrix for a cube of edge {@code size} whose bottom-center
     * {@code (0.5, 0.0, 0.5)} sits at the neck pivot {@code (nx, ny, nz)}, oriented by Minecraft
     * head yaw and pitch ({@code pitch > 0} tilts forward/down).
     */
    public static void computePivotedHeadObbMatrix(
            float nx, float ny, float nz,
            float size,
            float headYawRad,
            float headPitchRad,
            float[] outMat12,
            int offset
    ) {
        float sy = (float) Math.sin(headYawRad);
        float cy = (float) Math.cos(headYawRad);
        float sp = (float) Math.sin(headPitchRad);
        float cp = (float) Math.cos(headPitchRad);

        // Right R = (cy, 0, sy), Up' = (-sy*sp, cp, cy*sp), Forward' = (-sy*cp, -sp, cy*cp)
        // Right-handed: R x Up' == Forward' (det = +size^3).
        float x0 = cy * size,       y0 = 0.0f,      z0 = sy * size;
        float x1 = -sy * sp * size, y1 = cp * size, z1 = cy * sp * size;
        float x2 = -sy * cp * size, y2 = -sp * size, z2 = cy * cp * size;

        float tx = nx - 0.5f * x0 - 0.5f * x2;
        float ty = ny - 0.5f * y0 - 0.5f * y2;
        float tz = nz - 0.5f * z0 - 0.5f * z2;

        outMat12[offset] = x0;
        outMat12[offset + 1] = x1;
        outMat12[offset + 2] = x2;
        outMat12[offset + 3] = tx;
        outMat12[offset + 4] = y0;
        outMat12[offset + 5] = y1;
        outMat12[offset + 6] = y2;
        outMat12[offset + 7] = ty;
        outMat12[offset + 8] = z0;
        outMat12[offset + 9] = z1;
        outMat12[offset + 10] = z2;
        outMat12[offset + 11] = tz;
    }

    private void emitPivotedHeadBox(
            float nx, float ny, float nz,
            float size,
            float headYawRad,
            float headPitchRad,
            int customIdx
    ) {
        if (this.currCount >= MAX_OBBS) {
            return;
        }
        float sy = (float) Math.sin(headYawRad);
        float cy = (float) Math.cos(headYawRad);
        float sp = (float) Math.sin(headPitchRad);
        float cp = (float) Math.cos(headPitchRad);

        float x0 = cy * size,       y0 = 0.0f,      z0 = sy * size;
        float x1 = -sy * sp * size, y1 = cp * size, z1 = cy * sp * size;
        float x2 = -sy * cp * size, y2 = -sp * size, z2 = cy * cp * size;

        float tx = nx - 0.5f * x0 - 0.5f * x2;
        float ty = ny - 0.5f * y0 - 0.5f * y2;
        float tz = nz - 0.5f * z0 - 0.5f * z2;

        appendRawObb(x0, x1, x2, tx, y0, y1, y2, ty, z0, z1, z2, tz, customIdx);
    }

    /**
     * Emits a limb OBB hanging downward from pivot {@code (px, py, pz)} with local X along {@code R=(rx,0,rz)},
     * local Y along swung-up {@code U'}, and local Z along swung-forward {@code F'}.
     */
    private void emitSwungLimb(
            float px, float py, float pz,
            float rx, float rz,
            float fx, float fz,
            float width, float length, float depth,
            float pitchRad,
            int customIdx
    ) {
        if (this.currCount >= MAX_OBBS) {
            return;
        }
        float cp = (float) Math.cos(pitchRad);
        float sp = (float) Math.sin(pitchRad);
        // Rotated limb axes:
        //   X = (rx, 0, rz) * width
        //   Y (from bottom to pivot) = (fx * sp, cp, fz * sp) * length
        //   Z = (fx * cp, -sp, fz * cp) * depth
        float x0 = rx * width, y0 = 0.0f, z0 = rz * width;
        float x1 = fx * sp * length, y1 = cp * length, z1 = fz * sp * length;
        float x2 = fx * cp * depth, y2 = -sp * depth, z2 = fz * cp * depth;

        // Corner (0, 0, 0) sits at pivot - 0.5*X - 1.0*Y - 0.5*Z so top-center (0.5, 1.0, 0.5) == pivot.
        float tx = px - 0.5f * x0 - x1 - 0.5f * x2;
        float ty = py - 0.5f * y0 - y1 - 0.5f * y2;
        float tz = pz - 0.5f * z0 - z1 - 0.5f * z2;

        appendRawObb(x0, x1, x2, tx, y0, y1, y2, ty, z0, z1, z2, tz, customIdx);
    }

    private void emitYawRotatedBox(
            float cx, float minY, float cz,
            float width, float height, float depth,
            float yawRad,
            int customIdx
    ) {
        emitYawRotatedBox(cx, minY, cz, width, height, depth, yawRad, customIdx, false);
    }

    private void emitYawRotatedBox(
            float cx, float minY, float cz,
            float width, float height, float depth,
            float yawRad,
            int customIdx,
            boolean translucent
    ) {
        if (this.currCount >= MAX_OBBS) {
            return;
        }
        float sinY = (float) Math.sin(yawRad);
        float cosY = (float) Math.cos(yawRad);
        float x0 = cosY * width, x2 = -sinY * depth;
        float z0 = sinY * width, z2 = cosY * depth;
        float tx = cx - 0.5f * (x0 + x2);
        float tz = cz - 0.5f * (z0 + z2);
        appendRawObb(
                x0, 0.0f, x2, tx,
                0.0f, height, 0.0f, minY,
                z0, 0.0f, z2, tz,
                customIdx,
                translucent
        );
    }

    private void appendRawObb(
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23,
            int customIdx
    ) {
        appendRawObb(r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, customIdx, false);
    }

    private void appendRawObb(
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23,
            int customIdx,
            boolean translucent
    ) {
        if (this.currCount >= MAX_OBBS) {
            return;
        }
        int idx = this.currCount;
        int off = idx * 12;
        this.currMats[off] = r00;
        this.currMats[off + 1] = r01;
        this.currMats[off + 2] = r02;
        this.currMats[off + 3] = r03;
        this.currMats[off + 4] = r10;
        this.currMats[off + 5] = r11;
        this.currMats[off + 6] = r12;
        this.currMats[off + 7] = r13;
        this.currMats[off + 8] = r20;
        this.currMats[off + 9] = r21;
        this.currMats[off + 10] = r22;
        this.currMats[off + 11] = r23;
        ensurePositiveDeterminant(this.currMats, off);
        this.currCustomIndices[idx] = customIdx;
        this.currTranslucent[idx] = translucent;
        this.currCount = idx + 1;
    }

    /**
     * Ensures the 3x3 linear part of a row-major 3x4 unit-cube OBB matrix has positive determinant
     * so outward unit-cube triangle winding stays outward-facing under RT backface culling.
     * When {@code det < 0}, negates the X-axis column and shifts translation by {@code +xCol},
     * preserving the exact 3D box image of {@code [0,1]^3}.
     */
    private static void ensurePositiveDeterminant(float[] mats, int off) {
        float r00 = mats[off],     r01 = mats[off + 1], r02 = mats[off + 2];
        float r10 = mats[off + 4], r11 = mats[off + 5], r12 = mats[off + 6];
        float r20 = mats[off + 8], r21 = mats[off + 9], r22 = mats[off + 10];
        float det = r00 * (r11 * r22 - r12 * r21)
                - r01 * (r10 * r22 - r12 * r20)
                + r02 * (r10 * r21 - r11 * r20);
        if (det < 0.0f) {
            mats[off + 3] += r00;
            mats[off + 7] += r10;
            mats[off + 11] += r20;
            mats[off] = -r00;
            mats[off + 4] = -r10;
            mats[off + 8] = -r20;
        }
    }

    private void appendFallbackBlockEntities(ClientLevel level) {
        WorldRenderer worldRenderer = WorldRenderer.getInstance();
        SectionGrid sectionGrid = (worldRenderer != null) ? worldRenderer.getSectionGrid() : null;
        if (sectionGrid == null) {
            return;
        }
        int levelMinY = level.getMinY();
        int levelHash = System.identityHashCode(level);
        int camSecX = Mth.floor(this.currCamX) >> 4;
        int camSecY = (Mth.floor(this.currCamY) - levelMinY) >> 4;
        int camSecZ = Mth.floor(this.currCamZ) >> 4;
        long voxelGen = VoxelSectionData.getVoxelChangeGeneration();

        boolean hardInvalidate = sectionGrid != this.cachedBeGrid
                || levelHash != this.cachedBeLevelHash
                || levelMinY != this.cachedBeLevelMinY
                || this.cachedBeCamSecX == Integer.MIN_VALUE;

        boolean camSecChanged = !hardInvalidate && (camSecX != this.cachedBeCamSecX
                || camSecY != this.cachedBeCamSecY
                || camSecZ != this.cachedBeCamSecZ);

        boolean teleported = false;
        if (camSecChanged) {
            if (!this.hasPrevSnapshot) {
                teleported = true;
            } else {
                double stepX = this.currCamX - this.prevCamX;
                double stepY = this.currCamY - this.prevCamY;
                double stepZ = this.currCamZ - this.prevCamZ;
                if (stepX * stepX + stepY * stepY + stepZ * stepZ > BE_REBUILD_TELEPORT_SQ) {
                    teleported = true;
                }
            }
            if (!teleported) {
                int dsx = Math.abs(camSecX - this.cachedBeCamSecX);
                int dsy = Math.abs(camSecY - this.cachedBeCamSecY);
                int dsz = Math.abs(camSecZ - this.cachedBeCamSecZ);
                if (dsx > 2 || dsy > 2 || dsz > 2) {
                    teleported = true;
                }
            }
        }

        boolean needRebuild = hardInvalidate || teleported;
        if (!needRebuild && camSecChanged) {
            if (!this.deferredBeRebuild) {
                // Defer the 9x9x9=729-section BlockEntity scan off the chunk-border frame by 1 frame;
                // cached fallback OBBs remain accurately re-anchored via (cachedBeAnchor - currCam).
                this.deferredBeRebuild = true;
            } else {
                needRebuild = true;
            }
        } else if (!camSecChanged) {
            this.deferredBeRebuild = false;
        }

        if (!needRebuild && !this.deferredBeRebuild && voxelGen != this.cachedBeVoxelGen) {
            // Global voxelGen increments for ANY chunk upload anywhere in RD=32 (up to 512 m away).
            // Verify whether any local 9x9x9 BlockEntity section actually changed before rebuilding
            // BlockState/MapColor/VoxelShape caches.
            int gridHalf = (sectionGrid.getGridWidth() - 1) >> 1;
            int gridHeight = sectionGrid.getGridHeight();
            int minSecX = Math.max(camSecX - gridHalf, camSecX - LOCAL_BE_WINDOW_RADIUS);
            int maxSecX = Math.min(camSecX + gridHalf, camSecX + LOCAL_BE_WINDOW_RADIUS);
            int minSecZ = Math.max(camSecZ - gridHalf, camSecZ - LOCAL_BE_WINDOW_RADIUS);
            int maxSecZ = Math.min(camSecZ + gridHalf, camSecZ + LOCAL_BE_WINDOW_RADIUS);
            int minSecY = Math.max(0, camSecY - LOCAL_BE_WINDOW_RADIUS);
            int maxSecY = Math.min(gridHeight - 1, camSecY + LOCAL_BE_WINDOW_RADIUS);
            int baseX = camSecX - LOCAL_BE_WINDOW_RADIUS;
            int baseY = camSecY - LOCAL_BE_WINDOW_RADIUS;
            int baseZ = camSecZ - LOCAL_BE_WINDOW_RADIUS;

            for (int sx = minSecX; sx <= maxSecX && !needRebuild; sx++) {
                int expectedX = sx << 4;
                int dxOff = (sx - baseX) * LOCAL_BE_WINDOW_DIM * LOCAL_BE_WINDOW_DIM;
                for (int sz = minSecZ; sz <= maxSecZ && !needRebuild; sz++) {
                    int expectedZ = sz << 4;
                    int dzOff = dxOff + (sz - baseZ) * LOCAL_BE_WINDOW_DIM;
                    for (int sy = minSecY; sy <= maxSecY; sy++) {
                        RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                        CompiledSection cur = (section != null
                                && section.containsBlockEntities()
                                && section.xOffset == expectedX
                                && section.zOffset == expectedZ
                                && section.yOffset == (levelMinY + (sy << 4)))
                                ? section.getCompiledSection()
                                : null;
                        if (cur != this.cachedLocalBeSections[dzOff + (sy - baseY)]) {
                            needRebuild = true;
                            break;
                        }
                    }
                }
            }
            if (!needRebuild) {
                this.cachedBeVoxelGen = voxelGen;
            }
        }

        if (needRebuild) {
            int gridHalf = (sectionGrid.getGridWidth() - 1) >> 1;
            int gridHeight = sectionGrid.getGridHeight();
            int minSecX = Math.max(camSecX - gridHalf, camSecX - LOCAL_BE_WINDOW_RADIUS);
            int maxSecX = Math.min(camSecX + gridHalf, camSecX + LOCAL_BE_WINDOW_RADIUS);
            int minSecZ = Math.max(camSecZ - gridHalf, camSecZ - LOCAL_BE_WINDOW_RADIUS);
            int maxSecZ = Math.min(camSecZ + gridHalf, camSecZ + LOCAL_BE_WINDOW_RADIUS);
            int minSecY = Math.max(0, camSecY - LOCAL_BE_WINDOW_RADIUS);
            int maxSecY = Math.min(gridHeight - 1, camSecY + LOCAL_BE_WINDOW_RADIUS);
            int baseX = camSecX - LOCAL_BE_WINDOW_RADIUS;
            int baseY = camSecY - LOCAL_BE_WINDOW_RADIUS;
            int baseZ = camSecZ - LOCAL_BE_WINDOW_RADIUS;
            Arrays.fill(this.cachedLocalBeSections, null);

            double anchorX = (double) (camSecX << 4);
            double anchorY = (double) (levelMinY + (camSecY << 4));
            double anchorZ = (double) (camSecZ << 4);
            this.cachedBeAnchorX = anchorX;
            this.cachedBeAnchorY = anchorY;
            this.cachedBeAnchorZ = anchorZ;

            int staticCount = 0;
            int prevDynCount = this.cachedDynamicBeCount;
            int dynCount = 0;
            double[] bounds = this.beBoundsScratch;

            for (int sx = minSecX; sx <= maxSecX; sx++) {
                int expectedX = sx << 4;
                int dxOff = (sx - baseX) * LOCAL_BE_WINDOW_DIM * LOCAL_BE_WINDOW_DIM;
                for (int sz = minSecZ; sz <= maxSecZ; sz++) {
                    int expectedZ = sz << 4;
                    int dzOff = dxOff + (sz - baseZ) * LOCAL_BE_WINDOW_DIM;
                    for (int sy = minSecY; sy <= maxSecY; sy++) {
                        RenderSection section = sectionGrid.getSectionAtSectionPos(sx, sy, sz);
                        if (section == null
                                || !section.containsBlockEntities()
                                || section.xOffset != expectedX
                                || section.zOffset != expectedZ
                                || section.yOffset != (levelMinY + (sy << 4))) {
                            continue;
                        }
                        CompiledSection compiled = section.getCompiledSection();
                        this.cachedLocalBeSections[dzOff + (sy - baseY)] = compiled;
                        if (compiled == null || compiled == CompiledSection.UNCOMPILED) {
                            continue;
                        }
                        List<BlockEntity> blockEntities = compiled.getBlockEntities();
                        for (int bi = 0, n = blockEntities.size(); bi < n; bi++) {
                            BlockEntity be = blockEntities.get(bi);
                            if (be == null || be.isRemoved()) {
                                continue;
                            }
                            BlockState state = be.getBlockState();
                            if (state.isSolidRender()) {
                                continue;
                            }
                            if (state.getBlock().hasDynamicShape()
                                    || state.hasOffsetFunction()
                                    || state.getBlock() instanceof ShulkerBoxBlock) {
                                if (dynCount < MAX_CACHED_DYNAMIC_BES) {
                                    this.cachedDynamicBes[dynCount++] = be;
                                }
                                continue;
                            }
                            if (staticCount >= MAX_CACHED_FALLBACK_BES) {
                                continue;
                            }
                            BlockPos pos = be.getBlockPos();
                            if (!resolveBlockEntityBounds(level, pos, state, bounds)) {
                                continue;
                            }
                            float sxLen = (float) (bounds[3] - bounds[0]);
                            float syLen = (float) (bounds[4] - bounds[1]);
                            float szLen = (float) (bounds[5] - bounds[2]);
                            if (sxLen <= 0.04f || syLen <= 0.04f || szLen <= 0.04f) {
                                continue;
                            }
                            int mapCol = state.getMapColor(level, pos).col;
                            int rgb24 = (mapCol != 0) ? (mapCol & 0x00FFFFFF) : DEFAULT_BLOCK_ENTITY_RGB;
                            int emit4 = Math.clamp(state.getLightEmission(), 0, 15);
                            this.cachedBeBlockX[staticCount] = pos.getX();
                            this.cachedBeBlockY[staticCount] = pos.getY();
                            this.cachedBeBlockZ[staticCount] = pos.getZ();
                            this.cachedBeMinX[staticCount] = (float) (pos.getX() + bounds[0] - anchorX);
                            this.cachedBeMinY[staticCount] = (float) (pos.getY() + bounds[1] - anchorY);
                            this.cachedBeMinZ[staticCount] = (float) (pos.getZ() + bounds[2] - anchorZ);
                            this.cachedBeLenX[staticCount] = sxLen;
                            this.cachedBeLenY[staticCount] = syLen;
                            this.cachedBeLenZ[staticCount] = szLen;
                            this.cachedBeCustomIdx[staticCount] = packEntityCustomIndexRgb24(rgb24, emit4, false);
                            staticCount++;
                        }
                    }
                }
            }
            if (dynCount < prevDynCount) {
                Arrays.fill(this.cachedDynamicBes, dynCount, prevDynCount, null);
            }
            this.cachedBeCount = staticCount;
            this.cachedDynamicBeCount = dynCount;
            this.cachedBeCamSecX = camSecX;
            this.cachedBeCamSecY = camSecY;
            this.cachedBeCamSecZ = camSecZ;
            this.cachedBeLevelMinY = levelMinY;
            this.cachedBeLevelHash = levelHash;
            this.cachedBeVoxelGen = voxelGen;
            this.cachedBeGrid = sectionGrid;
            this.deferredBeRebuild = false;
        }

        // Fast re-anchor of cached static BlockEntities (zero getBlockState/getShape/getMapColor calls).
        float shiftX = (float) (this.cachedBeAnchorX - this.currCamX);
        float shiftY = (float) (this.cachedBeAnchorY - this.currCamY);
        float shiftZ = (float) (this.cachedBeAnchorZ - this.currCamZ);
        for (int i = 0; i < this.cachedBeCount && this.currCount < MAX_OBBS; i++) {
            float sxLen = this.cachedBeLenX[i];
            float syLen = this.cachedBeLenY[i];
            float szLen = this.cachedBeLenZ[i];
            float minX = this.cachedBeMinX[i] + shiftX;
            float minY = this.cachedBeMinY[i] + shiftY;
            float minZ = this.cachedBeMinZ[i] + shiftZ;
            float cx = minX + 0.5f * sxLen;
            float cy = minY + 0.5f * syLen;
            float cz = minZ + 0.5f * szLen;
            if (cx * cx + cy * cy + cz * cz > MAX_ENTITY_DIST_SQ) {
                continue;
            }
            if (isBlockAlreadyCaptured(this.cachedBeBlockX[i], this.cachedBeBlockY[i], this.cachedBeBlockZ[i])) {
                continue;
            }
            appendRawObb(
                    sxLen, 0.0f, 0.0f, minX,
                    0.0f, syLen, 0.0f, minY,
                    0.0f, 0.0f, szLen, minZ,
                    this.cachedBeCustomIdx[i]
            );
        }

        // Live resolution for rare dynamic-shape BlockEntities (e.g. opening ShulkerBoxes).
        if (this.cachedDynamicBeCount > 0 && this.currCount < MAX_OBBS) {
            double[] bounds = this.beBoundsScratch;
            for (int di = 0; di < this.cachedDynamicBeCount && this.currCount < MAX_OBBS; di++) {
                BlockEntity be = this.cachedDynamicBes[di];
                if (be == null || be.isRemoved()) {
                    continue;
                }
                BlockPos pos = be.getBlockPos();
                double dx = (pos.getX() + 0.5) - this.currCamX;
                double dy = (pos.getY() + 0.5) - this.currCamY;
                double dz = (pos.getZ() + 0.5) - this.currCamZ;
                if (dx * dx + dy * dy + dz * dz > MAX_ENTITY_DIST_SQ) {
                    continue;
                }
                if (isBlockAlreadyCaptured(pos.getX(), pos.getY(), pos.getZ())) {
                    continue;
                }
                BlockState state = be.getBlockState();
                if (state.isSolidRender() || !resolveBlockEntityBounds(level, pos, state, bounds)) {
                    continue;
                }
                float minX = (float) (pos.getX() + bounds[0] - this.currCamX);
                float minY = (float) (pos.getY() + bounds[1] - this.currCamY);
                float minZ = (float) (pos.getZ() + bounds[2] - this.currCamZ);
                float sxLen = (float) (bounds[3] - bounds[0]);
                float syLen = (float) (bounds[4] - bounds[1]);
                float szLen = (float) (bounds[5] - bounds[2]);
                if (sxLen <= 0.04f || syLen <= 0.04f || szLen <= 0.04f) {
                    continue;
                }
                int mapCol = state.getMapColor(level, pos).col;
                int rgb24 = (mapCol != 0) ? (mapCol & 0x00FFFFFF) : DEFAULT_BLOCK_ENTITY_RGB;
                int emit4 = Math.clamp(state.getLightEmission(), 0, 15);
                int customIdx = packEntityCustomIndexRgb24(rgb24, emit4, false);
                appendRawObb(
                        sxLen, 0.0f, 0.0f, minX,
                        0.0f, syLen, 0.0f, minY,
                        0.0f, 0.0f, szLen, minZ,
                        customIdx
                );
            }
        }
    }

    private void clearCapturedBeKeys() {
        this.capturedBeKeyCount = 0;
        int nextGen = this.capturedBeGen + 1;
        if (nextGen == 0) {
            Arrays.fill(this.capturedBeGenTable, 0);
            nextGen = 1;
        }
        this.capturedBeGen = nextGen;
    }

    private static int hashBlockKey(long key) {
        long h = key ^ (key >>> 33);
        h *= 0xff51afd7ed558ccdL;
        h ^= (h >>> 33);
        return (int) h & BE_HASH_MASK;
    }

    private void recordCapturedBlockKey(int bx, int by, int bz) {
        if (this.capturedBeKeyCount >= MAX_CAPTURED_PARTS) {
            return;
        }
        long key = packBlockKey(bx, by, bz);
        int gen = this.capturedBeGen;
        int idx = hashBlockKey(key);
        while (this.capturedBeGenTable[idx] == gen) {
            if (this.capturedBeKeysTable[idx] == key) {
                return;
            }
            idx = (idx + 1) & BE_HASH_MASK;
        }
        this.capturedBeGenTable[idx] = gen;
        this.capturedBeKeysTable[idx] = key;
        this.capturedBeKeyCount++;
    }

    /** Package-private test harness initializer (avoids needing a live ClientLevel). */
    void beginFrameForTest(double camX, double camY, double camZ) {
        this.currCount = 0;
        this.nearbyEntityCount = 0;
        this.nearbyMinX = Float.POSITIVE_INFINITY;
        this.nearbyMinY = Float.POSITIVE_INFINITY;
        this.nearbyMinZ = Float.POSITIVE_INFINITY;
        this.nearbyMaxX = Float.NEGATIVE_INFINITY;
        this.nearbyMaxY = Float.NEGATIVE_INFINITY;
        this.nearbyMaxZ = Float.NEGATIVE_INFINITY;
        this.entityIdToSnapshotIdx.clear();
        clearCapturedBeKeys();
        this.currCamX = camX;
        this.currCamY = camY;
        this.currCamZ = camZ;
        this.hasFpPlayer = false;
        this.frameActive = true;
    }

    /** Package-private test helper mirroring nearby entity insertion. */
    void addNearbyEntityForTest(int entityId, float cx, float cy, float cz, float halfExtent) {
        addNearbyEntityForTest(entityId, cx, cy, cz, halfExtent, DEFAULT_ENTITY_RGB, false);
    }

    /** Package-private test helper supporting translucent entities (e.g. Slimes). */
    void addNearbyEntityForTest(
            int entityId, float cx, float cy, float cz, float halfExtent, int baseRgb24, boolean translucent
    ) {
        if (this.nearbyEntityCount >= MAX_NEARBY_ENTITIES) {
            return;
        }
        double distSq = (double) cx * cx + (double) cy * cy + (double) cz * cz;
        int idx = this.nearbyEntityCount++;
        EntitySnapshot e = this.nearbyEntities[idx];
        e.set(
                entityId, distSq,
                cx - halfExtent, cy - halfExtent, cz - halfExtent,
                cx + halfExtent, cy + halfExtent, cz + halfExtent,
                (float) ENTITY_MATCH_PAD_XZ, (float) ENTITY_MATCH_PAD_Y_MIN, (float) ENTITY_MATCH_PAD_Y_MAX,
                0.0f, baseRgb24, 0, false, translucent, false, false
        );
        if (e.matchMinX < this.nearbyMinX) this.nearbyMinX = e.matchMinX;
        if (e.matchMinY < this.nearbyMinY) this.nearbyMinY = e.matchMinY;
        if (e.matchMinZ < this.nearbyMinZ) this.nearbyMinZ = e.matchMinZ;
        if (e.matchMaxX > this.nearbyMaxX) this.nearbyMaxX = e.matchMaxX;
        if (e.matchMaxY > this.nearbyMaxY) this.nearbyMaxY = e.matchMaxY;
        if (e.matchMaxZ > this.nearbyMaxZ) this.nearbyMaxZ = e.matchMaxZ;
        this.entityIdToSnapshotIdx.put(entityId, idx);
    }

    boolean isBlockAlreadyCaptured(int bx, int by, int bz) {
        if (this.capturedBeKeyCount == 0) {
            return false;
        }
        long key = packBlockKey(bx, by, bz);
        int gen = this.capturedBeGen;
        int idx = hashBlockKey(key);
        while (this.capturedBeGenTable[idx] == gen) {
            if (this.capturedBeKeysTable[idx] == key) {
                return true;
            }
            idx = (idx + 1) & BE_HASH_MASK;
        }
        return false;
    }

    int getCapturedBeKeyCount() {
        return this.capturedBeKeyCount;
    }

    private static long packBlockKey(int bx, int by, int bz) {
        return (((long) bx & 0x3FFFFFL) << 42)
                | (((long) by & 0xFFFFFL) << 22)
                | ((long) bz & 0x3FFFFFL);
    }

    private boolean resolveBlockEntityBounds(ClientLevel level, BlockPos pos, BlockState state, double[] out6) {
        int stateId = Block.BLOCK_STATE_REGISTRY.getId(state);
        boolean canCache = stateId >= 0
                && !state.getBlock().hasDynamicShape()
                && !state.hasOffsetFunction()
                && !(state.getBlock() instanceof ShulkerBoxBlock);
        if (canCache) {
            if (stateId >= this.beBoundsCache.length) {
                int newLen = Math.max(Block.BLOCK_STATE_REGISTRY.size(), stateId + 1);
                this.beBoundsCache = Arrays.copyOf(this.beBoundsCache, newLen);
            }
            AABB cached = this.beBoundsCache[stateId];
            if (cached == null) {
                VoxelShape shape = state.getShape(level, pos);
                cached = shape.isEmpty() ? EMPTY_AABB_SENTINEL
                        : (shape == Shapes.block() ? UNIT_CUBE_AABB : shape.bounds());
                this.beBoundsCache[stateId] = cached;
            }
            if (cached == EMPTY_AABB_SENTINEL) {
                return false;
            }
            out6[0] = cached.minX;
            out6[1] = cached.minY;
            out6[2] = cached.minZ;
            out6[3] = cached.maxX;
            out6[4] = cached.maxY;
            out6[5] = cached.maxZ;
            return true;
        }
        VoxelShape shape = state.getShape(level, pos);
        if (shape.isEmpty()) {
            return false;
        }
        if (shape == Shapes.block()) {
            out6[0] = 0.0;
            out6[1] = 0.0;
            out6[2] = 0.0;
            out6[3] = 1.0;
            out6[4] = 1.0;
            out6[5] = 1.0;
            return true;
        }
        out6[0] = shape.min(Direction.Axis.X);
        out6[1] = shape.min(Direction.Axis.Y);
        out6[2] = shape.min(Direction.Axis.Z);
        out6[3] = shape.max(Direction.Axis.X);
        out6[4] = shape.max(Direction.Axis.Y);
        out6[5] = shape.max(Direction.Axis.Z);
        return true;
    }

    private static boolean writeCsmObbIfVisible(
            long dstBasePtr, int index,
            float r00, float r01, float r02, float r03,
            float r10, float r11, float r12, float r13,
            float r20, float r21, float r22, float r23,
            float m00, float m10, float m20, float m30,
            float m01, float m11, float m21, float m31,
            float m02, float m12, float m22, float m32,
            float absM00, float absM10, float absM20,
            float absM01, float absM11, float absM21,
            float absM02, float absM12, float absM22
    ) {
        float cx = 0.5f * (r00 + r01 + r02) + r03;
        float cy = 0.5f * (r10 + r11 + r12) + r13;
        float cz = 0.5f * (r20 + r21 + r22) + r23;
        float hx = 0.5f * (Math.abs(r00) + Math.abs(r01) + Math.abs(r02));
        float hy = 0.5f * (Math.abs(r10) + Math.abs(r11) + Math.abs(r12));
        float hz = 0.5f * (Math.abs(r20) + Math.abs(r21) + Math.abs(r22));

        float ndcX = m00 * cx + m10 * cy + m20 * cz + m30;
        float ex = absM00 * hx + absM10 * hy + absM20 * hz + 0.001f;
        if (ndcX + ex < -1.0f || ndcX - ex > 1.0f) {
            return false;
        }
        float ndcY = m01 * cx + m11 * cy + m21 * cz + m31;
        float ey = absM01 * hx + absM11 * hy + absM21 * hz + 0.001f;
        if (ndcY + ey < -1.0f || ndcY - ey > 1.0f) {
            return false;
        }
        float ndcZ = m02 * cx + m12 * cy + m22 * cz + m32;
        float ez = absM02 * hx + absM12 * hy + absM22 * hz + 0.001f;
        if (ndcZ + ez < 0.0f || ndcZ - ez > 1.0f) {
            return false;
        }

        long ptr = dstBasePtr + (long) index * 48L;
        MemoryUtil.memPutFloat(ptr, r00);
        MemoryUtil.memPutFloat(ptr + 4L, r01);
        MemoryUtil.memPutFloat(ptr + 8L, r02);
        MemoryUtil.memPutFloat(ptr + 12L, r03);
        MemoryUtil.memPutFloat(ptr + 16L, r10);
        MemoryUtil.memPutFloat(ptr + 20L, r11);
        MemoryUtil.memPutFloat(ptr + 24L, r12);
        MemoryUtil.memPutFloat(ptr + 28L, r13);
        MemoryUtil.memPutFloat(ptr + 32L, r20);
        MemoryUtil.memPutFloat(ptr + 36L, r21);
        MemoryUtil.memPutFloat(ptr + 40L, r22);
        MemoryUtil.memPutFloat(ptr + 44L, r23);
        return true;
    }

    private static float computeEntityYawDeg(Entity entity, float partialTick) {
        if (entity instanceof LivingEntity living) {
            return lerpAngleDeg(partialTick, living.yBodyRotO, living.yBodyRot);
        }
        return lerpAngleDeg(partialTick, entity.yRotO, entity.getYRot());
    }

    private static float lerpAngleDeg(float t, float startDeg, float endDeg) {
        float diff = (endDeg - startDeg) % 360.0f;
        if (diff >= 180.0f) {
            diff -= 360.0f;
        }
        if (diff < -180.0f) {
            diff += 360.0f;
        }
        return startDeg + t * diff;
    }
}
