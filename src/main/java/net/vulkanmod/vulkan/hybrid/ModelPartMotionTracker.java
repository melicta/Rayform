package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.TickRateManager;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.phys.AABB;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.joml.Matrix4f;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/**
 * Tracks per-{@code ModelPart} previous-frame poses with zero steady-state heap allocations to emit
 * exact per-limb affine motion transforms ({@code prevCamRelPose * invert(currCamRelPose)}) for
 * articulated mobs/entities and animated BlockEntities, while classifying stationary BlockEntities
 * (chests, beds, signs, banners) as static geometry ({@link #SLOT_STATIC_BLOCK_ENTITY}).
 */
public final class ModelPartMotionTracker {

    public static final int MAX_PART_SLOTS = 192;
    public static final int SLOT_NONE = 0;
    public static final int SLOT_FIRST_FRAME = 253;
    public static final int SLOT_STATIC_BLOCK_ENTITY = 254;
    public static final int ENTITY_ID_NONE = Integer.MIN_VALUE;
    private static final int MAX_ENTITY_ID_STACK_DEPTH = 16;

    /**
     * Mixin duck interface implemented by {@code EntityRenderState} so {@code EntityRenderDispatcher.extractEntity}
     * tags each extracted render state with its exact {@link Entity#getId()} and
     * {@code ModelFeatureRenderer.renderModel} / {@code EntityRenderDispatcher.submit} push it onto the
     * thread-local stack with zero allocations.
     */
    public interface EntityRenderStateIdHolder {
        int vulkanmod$getEntityId();
        void vulkanmod$setEntityId(int entityId);
    }

    private static final class EntityIdStack {
        final int[] ids = new int[MAX_ENTITY_ID_STACK_DEPTH];
        int depth = 0;

        int current() {
            if (this.depth <= 0) {
                return ENTITY_ID_NONE;
            }
            int idx = this.depth - 1;
            return (idx < MAX_ENTITY_ID_STACK_DEPTH) ? this.ids[idx] : ENTITY_ID_NONE;
        }

        void push(int entityId) {
            if (this.depth < MAX_ENTITY_ID_STACK_DEPTH) {
                this.ids[this.depth] = entityId;
            }
            this.depth++;
        }

        void pop() {
            if (this.depth > 0) {
                this.depth--;
            }
        }

        void clear() {
            this.depth = 0;
        }
    }

    private static final ThreadLocal<EntityIdStack> RENDER_ENTITY_ID_STACK =
            ThreadLocal.withInitial(EntityIdStack::new);

    public static void pushCurrentRenderEntityId(int entityId) {
        RENDER_ENTITY_ID_STACK.get().push(entityId);
    }

    public static void popCurrentRenderEntityId() {
        RENDER_ENTITY_ID_STACK.get().pop();
    }

    public static int getCurrentRenderEntityId() {
        return RENDER_ENTITY_ID_STACK.get().current();
    }

    public static void clearCurrentRenderEntityId() {
        RENDER_ENTITY_ID_STACK.get().clear();
    }

    /** 192 slots * 3 vec4s (row-major 3x4 affine) = 576 vec4s = 2304 floats = 9216 bytes. */
    public static final int PART_MATS_FLOAT_COUNT = MAX_PART_SLOTS * 12;
    /** 3 vec4s = 12 floats = 48 bytes; each float holds 16 exact bits (192 bits for slots 1..192). */
    public static final int PART_FLAGS_VEC4_COUNT = 3;

    private static final int MAX_NEARBY_ENTITIES = 128;
    private static final double ENTITY_MAX_DIST_SQ = 64.0 * 64.0;
    private static final double ENTITY_PAD_XZ = 0.75;
    private static final double ENTITY_PAD_Y_MIN = 0.40;
    private static final double ENTITY_PAD_Y_MAX = 0.75;
    // Squid/GlowSquid tentacle padding sourced from EntityVisualTraits (kept package-private for JUnit tests).
    static final double SQUID_ENTITY_PAD_XZ = EntityVisualTraits.SQUID_MATCH_PAD_XZ;
    static final double SQUID_ENTITY_PAD_Y_MIN = EntityVisualTraits.SQUID_MATCH_PAD_Y_MIN;
    static final double SQUID_ENTITY_PAD_Y_MAX = EntityVisualTraits.SQUID_MATCH_PAD_Y_MAX;
    private static final double ANCHOR_SNAP = 256.0;
    private static final double ANCHOR_RECENTER_DIST = 128.0;
    private static final double CAM_TELEPORT_SQ = 64.0 * 64.0;
    public static final float PART_TELEPORT_DIST_SQ = 16.0f; // 4.0 m jump guard
    private static final float STATIC_BE_EPS = 1e-5f;
    private static final float MULTI_LAYER_POSE_EPS = 0.25f;
    private static final float MULTI_LAYER_CENTER_EPS_SQ = 0.06f * 0.06f;
    private static final float MIN_DETERMINANT = 1e-10f;
    private static final int INITIAL_POSE_POOL = 256;

    private static final class EntityBox {
        int entityId;
        double distSq;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        float cx, cy, cz;
        boolean selfLit;
        boolean metallic;

        void set(
                int entityId,
                double distSq,
                float minX, float minY, float minZ,
                float maxX, float maxY, float maxZ,
                float cx, float cy, float cz,
                boolean selfLit,
                boolean metallic
        ) {
            this.entityId = entityId;
            this.distSq = distSq;
            this.minX = minX;
            this.minY = minY;
            this.minZ = minZ;
            this.maxX = maxX;
            this.maxY = maxY;
            this.maxZ = maxZ;
            this.cx = cx;
            this.cy = cy;
            this.cz = cz;
            this.selfLit = selfLit;
            this.metallic = metallic;
        }
    }

    private static final class PoseEntry {
        final Matrix4f worldPose = new Matrix4f();
        float worldCenterX;
        float worldCenterY;
        float worldCenterZ;
        int frameSlot;
        int activeIdx = -1;
    }

    private final EntityBox[] nearbyEntities = new EntityBox[MAX_NEARBY_ENTITIES];
    private final Int2IntOpenHashMap entityIdToNearbyIdx = new Int2IntOpenHashMap(MAX_NEARBY_ENTITIES);
    private int nearbyEntityCount = 0;

    private Long2ObjectOpenHashMap<PoseEntry> prevPoses = new Long2ObjectOpenHashMap<>(INITIAL_POSE_POOL);
    private Long2ObjectOpenHashMap<PoseEntry> currPoses = new Long2ObjectOpenHashMap<>(INITIAL_POSE_POOL);
    private PoseEntry[] prevActive = new PoseEntry[INITIAL_POSE_POOL];
    private int prevActiveCount = 0;
    private PoseEntry[] currActive = new PoseEntry[INITIAL_POSE_POOL];
    private int currActiveCount = 0;
    private PoseEntry[] freeStack = new PoseEntry[INITIAL_POSE_POOL];
    private int freeTop = 0;

    private final Matrix4f scratchCurrWorld = new Matrix4f();
    private final Matrix4f scratchPrevCamRel = new Matrix4f();
    private final Matrix4f scratchInvCurr = new Matrix4f();
    private final Matrix4f scratchCurrToPrev = new Matrix4f();
    private final int[] selfLitBitWords = new int[PART_FLAGS_VEC4_COUNT * 4];
    private final int[] metallicBitWords = new int[PART_FLAGS_VEC4_COUNT * 4];

    private MappedBuffer partMatsBuf;
    private MappedBuffer partSelfLitBuf;
    private MappedBuffer partMetallicBuf;

    private boolean frameActive = false;
    private boolean hasAnchor = false;
    private double anchorX;
    private double anchorY;
    private double anchorZ;
    private double currCamX;
    private double currCamY;
    private double currCamZ;
    private float currCamOffX;
    private float currCamOffY;
    private float currCamOffZ;
    private float prevCamOffX;
    private float prevCamOffY;
    private float prevCamOffZ;
    private int usedSlots = 0;
    private int lastMatchedEntityId = ENTITY_ID_NONE;

    public ModelPartMotionTracker() {
        this.entityIdToNearbyIdx.defaultReturnValue(-1);
        for (int i = 0; i < MAX_NEARBY_ENTITIES; i++) {
            this.nearbyEntities[i] = new EntityBox();
        }
        for (int i = 0; i < INITIAL_POSE_POOL; i++) {
            this.freeStack[i] = new PoseEntry();
        }
        this.freeTop = INITIAL_POSE_POOL;
    }

    public static boolean isMetallicEntity(Entity entity) {
        return EntityVisualTraits.isMetallic(entity);
    }

    public void reset() {
        releasePrevAll();
        releaseCurrAll();
        this.nearbyEntityCount = 0;
        this.entityIdToNearbyIdx.clear();
        clearCurrentRenderEntityId();
        this.usedSlots = 0;
        this.lastMatchedEntityId = ENTITY_ID_NONE;
        this.hasAnchor = false;
        this.frameActive = false;
        Arrays.fill(this.selfLitBitWords, 0);
        Arrays.fill(this.metallicBitWords, 0);
        if (this.partSelfLitBuf != null) {
            clearFlagBuffer(this.partSelfLitBuf);
        }
        if (this.partMetallicBuf != null) {
            clearFlagBuffer(this.partMetallicBuf);
        }
    }

    public void beginFrame(
            ClientLevel level,
            double camX, double camY, double camZ,
            double prevCamX, double prevCamY, double prevCamZ,
            boolean hasPrevFrame,
            float partialTick,
            boolean firstPerson,
            Entity cameraEntity,
            MappedBuffer partMatsBuf,
            MappedBuffer partSelfLitBuf
    ) {
        beginFrame(level, camX, camY, camZ, prevCamX, prevCamY, prevCamZ, hasPrevFrame,
                partialTick, firstPerson, cameraEntity, partMatsBuf, partSelfLitBuf, null);
    }

    public void beginFrame(
            ClientLevel level,
            double camX, double camY, double camZ,
            double prevCamX, double prevCamY, double prevCamZ,
            boolean hasPrevFrame,
            float partialTick,
            boolean firstPerson,
            Entity cameraEntity,
            MappedBuffer partMatsBuf,
            MappedBuffer partSelfLitBuf,
            MappedBuffer partMetallicBuf
    ) {
        this.partMatsBuf = partMatsBuf;
        this.partSelfLitBuf = partSelfLitBuf;
        this.partMetallicBuf = partMetallicBuf;
        this.usedSlots = 0;
        this.nearbyEntityCount = 0;
        this.entityIdToNearbyIdx.clear();
        clearCurrentRenderEntityId();
        releaseCurrAll();
        Arrays.fill(this.selfLitBitWords, 0);
        Arrays.fill(this.metallicBitWords, 0);
        if (partSelfLitBuf != null) {
            clearFlagBuffer(partSelfLitBuf);
        }
        if (partMetallicBuf != null) {
            clearFlagBuffer(partMetallicBuf);
        }

        if (level == null || !HybridConfig.ENABLED || partMatsBuf == null || partSelfLitBuf == null) {
            releasePrevAll();
            releaseCurrAll();
            this.frameActive = false;
            return;
        }

        // Discard stale poses on first frame or large camera teleport.
        double camJumpX = camX - prevCamX;
        double camJumpY = camY - prevCamY;
        double camJumpZ = camZ - prevCamZ;
        if (!hasPrevFrame || (camJumpX * camJumpX + camJumpY * camJumpY + camJumpZ * camJumpZ) > CAM_TELEPORT_SQ) {
            releasePrevAll();
            this.hasAnchor = false;
        }

        // Keep float32 precision crisp even at x = 1_000_000+ via 256m snapped anchor.
        if (!this.hasAnchor
                || Math.abs(camX - this.anchorX) > ANCHOR_RECENTER_DIST
                || Math.abs(camY - this.anchorY) > ANCHOR_RECENTER_DIST
                || Math.abs(camZ - this.anchorZ) > ANCHOR_RECENTER_DIST) {
            double newAnchorX = Math.floor(camX / ANCHOR_SNAP) * ANCHOR_SNAP;
            double newAnchorY = Math.floor(camY / ANCHOR_SNAP) * ANCHOR_SNAP;
            double newAnchorZ = Math.floor(camZ / ANCHOR_SNAP) * ANCHOR_SNAP;
            if (this.hasAnchor && this.prevActiveCount > 0) {
                float shiftX = (float) (this.anchorX - newAnchorX);
                float shiftY = (float) (this.anchorY - newAnchorY);
                float shiftZ = (float) (this.anchorZ - newAnchorZ);
                for (int i = 0; i < this.prevActiveCount; i++) {
                    PoseEntry entry = this.prevActive[i];
                    entry.worldPose.m30(entry.worldPose.m30() + shiftX);
                    entry.worldPose.m31(entry.worldPose.m31() + shiftY);
                    entry.worldPose.m32(entry.worldPose.m32() + shiftZ);
                    entry.worldCenterX += shiftX;
                    entry.worldCenterY += shiftY;
                    entry.worldCenterZ += shiftZ;
                }
            }
            this.anchorX = newAnchorX;
            this.anchorY = newAnchorY;
            this.anchorZ = newAnchorZ;
            this.hasAnchor = true;
        }

        this.currCamX = camX;
        this.currCamY = camY;
        this.currCamZ = camZ;
        this.currCamOffX = (float) (camX - this.anchorX);
        this.currCamOffY = (float) (camY - this.anchorY);
        this.currCamOffZ = (float) (camZ - this.anchorZ);
        this.prevCamOffX = (float) (prevCamX - this.anchorX);
        this.prevCamOffY = (float) (prevCamY - this.anchorY);
        this.prevCamOffZ = (float) (prevCamZ - this.anchorZ);

        // Snapshot nearest 128 entities into flat array (zero heap allocations).
        // Evicting the farthest slot avoids dropping nearby mobs when >128 entities exist within 64m.
        Minecraft mc = Minecraft.getInstance();
        DeltaTracker deltaTracker = (mc != null) ? mc.getDeltaTracker() : null;
        TickRateManager tickRateManager = level.tickRateManager();

        int count = 0;
        int farthestIdx = 0;
        double farthestDistSq = -1.0;
        ObjectArrayList<Entity> frameEntities = MovingEntityTracker.getFrameEntities(level, camX, camY, camZ, cameraEntity);
        for (int ei = 0, en = frameEntities.size(); ei < en; ei++) {
            Entity entity = frameEntities.get(ei);
            if (EntityVisualTraits.isExcludedFromTracking(entity, firstPerson, cameraEntity)) {
                continue;
            }
            float entPartialTick = (deltaTracker != null && tickRateManager != null)
                    ? deltaTracker.getGameTimeDeltaPartialTick(!tickRateManager.isEntityFrozen(entity))
                    : partialTick;

            double ex = Mth.lerp(entPartialTick, entity.xOld, entity.getX());
            double ey = Mth.lerp(entPartialTick, entity.yOld, entity.getY());
            double ez = Mth.lerp(entPartialTick, entity.zOld, entity.getZ());
            double rx = ex - camX;
            double ry = ey - camY;
            double rz = ez - camZ;
            double distSq = rx * rx + ry * ry + rz * rz;
            if (distSq > ENTITY_MAX_DIST_SQ) {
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
            double bxOff = ex - entity.getX();
            double byOff = ey - entity.getY();
            double bzOff = ez - entity.getZ();
            double padXZ = EntityVisualTraits.getMatchPadXZ(entity, ENTITY_PAD_XZ);
            double padYMin = EntityVisualTraits.getMatchPadYMin(entity, ENTITY_PAD_Y_MIN);
            double padYMax = EntityVisualTraits.getMatchPadYMax(entity, ENTITY_PAD_Y_MAX);
            float minX = (float) (bb.minX + bxOff - camX - padXZ);
            float minY = (float) (bb.minY + byOff - camY - padYMin);
            float minZ = (float) (bb.minZ + bzOff - camZ - padXZ);
            float maxX = (float) (bb.maxX + bxOff - camX + padXZ);
            float maxY = (float) (bb.maxY + byOff - camY + padYMax);
            float maxZ = (float) (bb.maxZ + bzOff - camZ + padXZ);
            float cx = 0.5f * (minX + maxX);
            float cy = 0.5f * (minY + maxY);
            float cz = 0.5f * (minZ + maxZ);

            this.nearbyEntities[slot].set(
                    entity.getId(),
                    distSq,
                    minX, minY, minZ,
                    maxX, maxY, maxZ,
                    cx, cy, cz,
                    EntityVisualTraits.isSelfLit(entity),
                    EntityVisualTraits.isMetallic(entity)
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
        this.nearbyEntityCount = count;
        for (int i = 0; i < count; i++) {
            this.entityIdToNearbyIdx.put(this.nearbyEntities[i].entityId, i);
        }
        this.frameActive = true;
    }

    /** Package-private test harness initializer (avoids needing a live ClientLevel). */
    void beginFrameForTest(
            double camX, double camY, double camZ,
            double prevCamX, double prevCamY, double prevCamZ,
            boolean hasPrevFrame,
            MappedBuffer partMatsBuf,
            MappedBuffer partSelfLitBuf
    ) {
        beginFrameForTest(camX, camY, camZ, prevCamX, prevCamY, prevCamZ, hasPrevFrame,
                partMatsBuf, partSelfLitBuf, null);
    }

    /** Package-private test harness initializer with metallic bitset buffer. */
    void beginFrameForTest(
            double camX, double camY, double camZ,
            double prevCamX, double prevCamY, double prevCamZ,
            boolean hasPrevFrame,
            MappedBuffer partMatsBuf,
            MappedBuffer partSelfLitBuf,
            MappedBuffer partMetallicBuf
    ) {
        this.partMatsBuf = partMatsBuf;
        this.partSelfLitBuf = partSelfLitBuf;
        this.partMetallicBuf = partMetallicBuf;
        this.usedSlots = 0;
        this.nearbyEntityCount = 0;
        this.entityIdToNearbyIdx.clear();
        clearCurrentRenderEntityId();
        releaseCurrAll();
        Arrays.fill(this.selfLitBitWords, 0);
        Arrays.fill(this.metallicBitWords, 0);
        if (partSelfLitBuf != null) {
            clearFlagBuffer(partSelfLitBuf);
        }
        if (partMetallicBuf != null) {
            clearFlagBuffer(partMetallicBuf);
        }
        if (!hasPrevFrame) {
            releasePrevAll();
            this.hasAnchor = false;
        }
        if (!this.hasAnchor) {
            this.anchorX = Math.floor(camX / ANCHOR_SNAP) * ANCHOR_SNAP;
            this.anchorY = Math.floor(camY / ANCHOR_SNAP) * ANCHOR_SNAP;
            this.anchorZ = Math.floor(camZ / ANCHOR_SNAP) * ANCHOR_SNAP;
            this.hasAnchor = true;
        }
        this.currCamX = camX;
        this.currCamY = camY;
        this.currCamZ = camZ;
        this.currCamOffX = (float) (camX - this.anchorX);
        this.currCamOffY = (float) (camY - this.anchorY);
        this.currCamOffZ = (float) (camZ - this.anchorZ);
        this.prevCamOffX = (float) (prevCamX - this.anchorX);
        this.prevCamOffY = (float) (prevCamY - this.anchorY);
        this.prevCamOffZ = (float) (prevCamZ - this.anchorZ);
        this.frameActive = true;
    }

    /** Package-private test helper mirroring nearest-128 entity box insertion. */
    void addNearbyEntityForTest(int entityId, float cx, float cy, float cz, float halfExtent) {
        addNearbyEntityForTest(
                entityId, cx, cy, cz, halfExtent,
                (float) ENTITY_PAD_XZ, (float) ENTITY_PAD_Y_MIN, (float) ENTITY_PAD_Y_MAX,
                false, false);
    }

    /** Package-private test helper with explicit match padding and self-lit/metallic flags. */
    void addNearbyEntityForTest(
            int entityId, float cx, float cy, float cz, float halfExtent,
            float padXZ, float padYMin, float padYMax,
            boolean selfLit, boolean metallic
    ) {
        double distSq = (double) cx * cx + (double) cy * cy + (double) cz * cz;
        if (distSq > ENTITY_MAX_DIST_SQ) {
            return;
        }
        int slot;
        if (this.nearbyEntityCount < MAX_NEARBY_ENTITIES) {
            slot = this.nearbyEntityCount++;
        } else {
            int farthestIdx = 0;
            double farthestDistSq = this.nearbyEntities[0].distSq;
            for (int i = 1; i < MAX_NEARBY_ENTITIES; i++) {
                double d = this.nearbyEntities[i].distSq;
                if (d > farthestDistSq) {
                    farthestDistSq = d;
                    farthestIdx = i;
                }
            }
            if (distSq >= farthestDistSq) {
                return;
            }
            slot = farthestIdx;
            this.entityIdToNearbyIdx.remove(this.nearbyEntities[slot].entityId);
        }
        this.nearbyEntities[slot].set(
                entityId, distSq,
                cx - halfExtent - padXZ,
                cy - halfExtent - padYMin,
                cz - halfExtent - padXZ,
                cx + halfExtent + padXZ,
                cy + halfExtent + padYMax,
                cz + halfExtent + padXZ,
                cx, cy, cz, selfLit, metallic
        );
        this.entityIdToNearbyIdx.put(entityId, slot);
    }

    static long makeEntityOwnerKey(int entityId, int partId) {
        return (1L << 62)
                | (((long) entityId & 0xFFFFFFFFL) << 20)
                | ((long) partId & 0xFFFFFL);
    }

    /**
     * Records a {@code ModelPart}'s current camera-relative pose and returns its packed normal tag slot:
     * <ul>
     *   <li>{@code 1..192}: exact per-part affine matrix slot in {@code HybridPartPrevMats}</li>
     *   <li>{@link #SLOT_FIRST_FRAME} ({@code 253}): newly visible or teleported dynamic entity part</li>
     *   <li>{@link #SLOT_STATIC_BLOCK_ENTITY} ({@code 254}): stationary BlockEntity (render as static {@code matId=1u})</li>
     *   <li>{@link #SLOT_NONE} ({@code 0}): fallback to rigid {@link MovingEntityTracker}</li>
     * </ul>
     */
    public int recordPartPose(
            int partId,
            Matrix4f currCamRelPose,
            float localCenterX,
            float localCenterY,
            float localCenterZ
    ) {
        this.lastMatchedEntityId = ENTITY_ID_NONE;
        if (!this.frameActive || currCamRelPose == null || this.partMatsBuf == null) {
            return SLOT_NONE;
        }

        // Transform local cube center into camera-relative world coordinates without allocation.
        float cx = currCamRelPose.m00() * localCenterX
                + currCamRelPose.m10() * localCenterY
                + currCamRelPose.m20() * localCenterZ
                + currCamRelPose.m30();
        float cy = currCamRelPose.m01() * localCenterX
                + currCamRelPose.m11() * localCenterY
                + currCamRelPose.m21() * localCenterZ
                + currCamRelPose.m31();
        float cz = currCamRelPose.m02() * localCenterX
                + currCamRelPose.m12() * localCenterY
                + currCamRelPose.m22() * localCenterZ
                + currCamRelPose.m32();

        // Convert camera-relative pose into anchor-relative world space for float32 precision
        // before entity matching so crowded-mob multi-layer checks can distinguish distinct poses.
        this.scratchCurrWorld.set(currCamRelPose);
        this.scratchCurrWorld.m30(this.scratchCurrWorld.m30() + this.currCamOffX);
        this.scratchCurrWorld.m31(this.scratchCurrWorld.m31() + this.currCamOffY);
        this.scratchCurrWorld.m32(this.scratchCurrWorld.m32() + this.currCamOffZ);
        float worldCenterX = cx + this.currCamOffX;
        float worldCenterY = cy + this.currCamOffY;
        float worldCenterZ = cz + this.currCamOffZ;

        // Prefer exact Minecraft Entity.getId() bound by EntityRenderDispatcher / ModelFeatureRenderer
        // (O(1) lookup, eliminates crowded-mob AABB mis-attribution). Fall back to AABB matching only
        // when no active render entity ID is bound (e.g. BlockEntities, ModelPartSubmit, or direct callers).
        EntityBox matchedEntity = null;
        int directEntityId = getCurrentRenderEntityId();
        if (directEntityId != ENTITY_ID_NONE) {
            int idx = this.entityIdToNearbyIdx.get(directEntityId);
            if (idx >= 0 && idx < this.nearbyEntityCount) {
                EntityBox directBox = this.nearbyEntities[idx];
                long directKey = makeEntityOwnerKey(directBox.entityId, partId);
                PoseEntry existing = this.currPoses.get(directKey);
                if (existing != null) {
                    float cdx = worldCenterX - existing.worldCenterX;
                    float cdy = worldCenterY - existing.worldCenterY;
                    float cdz = worldCenterZ - existing.worldCenterZ;
                    float cDistSq = cdx * cdx + cdy * cdy + cdz * cdz;
                    this.lastMatchedEntityId = directBox.entityId;
                    if (cDistSq < MULTI_LAYER_CENTER_EPS_SQ
                            && maxMatrixDiff(this.scratchCurrWorld, existing.worldPose) < MULTI_LAYER_POSE_EPS) {
                        return existing.frameSlot;
                    }
                    // Same entity reusing one ModelPart at a distinct pose (e.g. EnderDragon tail segments):
                    // preserve the first segment's slot and fall back cleanly to rigid entity motion.
                    return SLOT_NONE;
                }
                matchedEntity = directBox;
            } else {
                // Known dynamic entity excluded from nearbyEntities (first-person cameraEntity, >64m, or >128th):
                // never steal a neighbor's slot or misclassify as SLOT_STATIC_BLOCK_ENTITY.
                this.lastMatchedEntityId = directEntityId;
                return SLOT_NONE;
            }
        } else {
            // Fallback AABB matching when no direct entityId is bound (BlockEntities, ModelPartSubmit, tests).
            // If an entity already recorded this partId this frame with a matching pose (armor/eyes/wool
            // multi-layer pass), reuse its slot immediately; if its recorded pose differs significantly,
            // skip it so a crowded neighbor of the same species never steals another mob's motion matrix.
            float bestDistSq = Float.MAX_VALUE;
            for (int i = 0; i < this.nearbyEntityCount; i++) {
                EntityBox box = this.nearbyEntities[i];
                if (cx >= box.minX && cx <= box.maxX
                        && cy >= box.minY && cy <= box.maxY
                        && cz >= box.minZ && cz <= box.maxZ) {
                    long candKey = makeEntityOwnerKey(box.entityId, partId);
                    PoseEntry existing = this.currPoses.get(candKey);
                    if (existing != null) {
                        float cdx = worldCenterX - existing.worldCenterX;
                        float cdy = worldCenterY - existing.worldCenterY;
                        float cdz = worldCenterZ - existing.worldCenterZ;
                        float cDistSq = cdx * cdx + cdy * cdy + cdz * cdz;
                        if (cDistSq < MULTI_LAYER_CENTER_EPS_SQ
                                && maxMatrixDiff(this.scratchCurrWorld, existing.worldPose) < MULTI_LAYER_POSE_EPS) {
                            this.lastMatchedEntityId = box.entityId;
                            return existing.frameSlot;
                        }
                        continue;
                    }
                    float dx = cx - box.cx;
                    float dy = cy - box.cy;
                    float dz = cz - box.cz;
                    float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < bestDistSq) {
                        bestDistSq = d2;
                        matchedEntity = box;
                    }
                }
            }
        }

        boolean isDynamicEntity = (matchedEntity != null);
        if (isDynamicEntity) {
            this.lastMatchedEntityId = matchedEntity.entityId;
        }
        boolean isSelfLit = isDynamicEntity && matchedEntity.selfLit;
        boolean isMetallic = isDynamicEntity && matchedEntity.metallic;
        long ownerKey;
        if (isDynamicEntity) {
            ownerKey = makeEntityOwnerKey(matchedEntity.entityId, partId);
        } else {
            long bx = (long) Math.floor(this.currCamX + cx) & 0x3FFFL;
            long by = (long) Math.floor(this.currCamY + cy) & 0x3FFFL;
            long bz = (long) Math.floor(this.currCamZ + cz) & 0x3FFFL;
            ownerKey = ((bx << 28) | (by << 14) | bz) << 20 | ((long) partId & 0xFFFFFL);
            PoseEntry existingBe = this.currPoses.get(ownerKey);
            if (existingBe != null) {
                return existingBe.frameSlot;
            }
        }

        PoseEntry prev = removePrevPose(ownerKey);
        int assignedSlot;

        if (!isDynamicEntity) {
            if (prev == null || maxMatrixDiff(this.scratchCurrWorld, prev.worldPose) < STATIC_BE_EPS) {
                assignedSlot = SLOT_STATIC_BLOCK_ENTITY;
            } else {
                assignedSlot = tryAllocatePartMatrix(currCamRelPose, prev, worldCenterX, worldCenterY, worldCenterZ, false, false);
                if (assignedSlot == SLOT_FIRST_FRAME) {
                    assignedSlot = SLOT_STATIC_BLOCK_ENTITY;
                }
            }
        } else {
            if (prev == null) {
                assignedSlot = SLOT_FIRST_FRAME;
            } else {
                assignedSlot = tryAllocatePartMatrix(currCamRelPose, prev, worldCenterX, worldCenterY, worldCenterZ, isSelfLit, isMetallic);
            }
        }

        PoseEntry store = (prev != null) ? prev : acquirePoseEntry();
        store.worldPose.set(this.scratchCurrWorld);
        store.worldCenterX = worldCenterX;
        store.worldCenterY = worldCenterY;
        store.worldCenterZ = worldCenterZ;
        store.frameSlot = assignedSlot;
        putCurrPose(ownerKey, store);
        return assignedSlot;
    }

    private int tryAllocatePartMatrix(
            Matrix4f currCamRelPose,
            PoseEntry prev,
            float worldCenterX,
            float worldCenterY,
            float worldCenterZ,
            boolean isSelfLit,
            boolean isMetallic
    ) {
        float dx = worldCenterX - prev.worldCenterX;
        float dy = worldCenterY - prev.worldCenterY;
        float dz = worldCenterZ - prev.worldCenterZ;
        if (isTeleportJump(dx, dy, dz)) {
            return SLOT_FIRST_FRAME;
        }
        if (this.usedSlots >= MAX_PART_SLOTS) {
            return SLOT_NONE;
        }

        // Convert stored anchor-relative previous pose into previous-camera-relative space.
        this.scratchPrevCamRel.set(prev.worldPose);
        this.scratchPrevCamRel.m30(this.scratchPrevCamRel.m30() - this.prevCamOffX);
        this.scratchPrevCamRel.m31(this.scratchPrevCamRel.m31() - this.prevCamOffY);
        this.scratchPrevCamRel.m32(this.scratchPrevCamRel.m32() - this.prevCamOffZ);

        if (!computeCurrToPrev(currCamRelPose, this.scratchPrevCamRel, this.scratchInvCurr, this.scratchCurrToPrev)) {
            return SLOT_FIRST_FRAME;
        }

        int slot = ++this.usedSlots;
        writeAffineRowMajor3x4(this.partMatsBuf.ptr + (long) (slot - 1) * 48L, this.scratchCurrToPrev);
        if (isSelfLit && this.partSelfLitBuf != null) {
            int bitIdx = slot - 1;
            int wordIdx = bitIdx >> 4; // 16 bits per float
            this.selfLitBitWords[wordIdx] |= (1 << (bitIdx & 15));
            MemoryUtil.memPutFloat(this.partSelfLitBuf.ptr + (long) wordIdx * 4L, (float) this.selfLitBitWords[wordIdx]);
        }
        if (isMetallic && this.partMetallicBuf != null) {
            int bitIdx = slot - 1;
            int wordIdx = bitIdx >> 4; // 16 bits per float
            this.metallicBitWords[wordIdx] |= (1 << (bitIdx & 15));
            MemoryUtil.memPutFloat(this.partMetallicBuf.ptr + (long) wordIdx * 4L, (float) this.metallicBitWords[wordIdx]);
        }
        return slot;
    }

    public void endFrame() {
        clearCurrentRenderEntityId();
        if (!this.frameActive) {
            return;
        }
        releasePrevAll();
        Long2ObjectOpenHashMap<PoseEntry> tmp = this.prevPoses;
        this.prevPoses = this.currPoses;
        this.currPoses = tmp;
        PoseEntry[] tmpActive = this.prevActive;
        this.prevActive = this.currActive;
        this.currActive = tmpActive;
        this.prevActiveCount = this.currActiveCount;
        this.currActiveCount = 0;
        this.frameActive = false;
    }

    public int getUsedSlots() {
        return this.usedSlots;
    }

    /** Returns the entity ID matched by the most recent {@link #recordPartPose} call, or {@link #ENTITY_ID_NONE}. */
    public int getLastMatchedEntityId() {
        return this.lastMatchedEntityId;
    }

    public static boolean isTeleportJump(float dx, float dy, float dz) {
        float distSq = dx * dx + dy * dy + dz * dz;
        return !Float.isFinite(distSq) || distSq > PART_TELEPORT_DIST_SQ;
    }

    /**
     * Computes {@code outCurrToPrev = prevCamRelPose * invert(currCamRelPose)}.
     * Returns {@code false} if {@code currCamRelPose} is singular/degenerate or yields non-finite values.
     */
    public static boolean computeCurrToPrev(
            Matrix4f currCamRelPose,
            Matrix4f prevCamRelPose,
            Matrix4f scratchInvCurr,
            Matrix4f outCurrToPrev
    ) {
        float det = currCamRelPose.determinant();
        if (!Float.isFinite(det) || Math.abs(det) < MIN_DETERMINANT) {
            return false;
        }
        currCamRelPose.invert(scratchInvCurr);
        prevCamRelPose.mul(scratchInvCurr, outCurrToPrev);
        return Float.isFinite(outCurrToPrev.m00()) && Float.isFinite(outCurrToPrev.m10())
                && Float.isFinite(outCurrToPrev.m20()) && Float.isFinite(outCurrToPrev.m30())
                && Float.isFinite(outCurrToPrev.m01()) && Float.isFinite(outCurrToPrev.m11())
                && Float.isFinite(outCurrToPrev.m21()) && Float.isFinite(outCurrToPrev.m31())
                && Float.isFinite(outCurrToPrev.m02()) && Float.isFinite(outCurrToPrev.m12())
                && Float.isFinite(outCurrToPrev.m22()) && Float.isFinite(outCurrToPrev.m32());
    }

    /** Writes the top 3 rows of a JOML column-major {@link Matrix4f} as 3 {@code vec4}s (48 bytes). */
    public static void writeAffineRowMajor3x4(long dstPtr, Matrix4f m) {
        MemoryUtil.memPutFloat(dstPtr, m.m00());
        MemoryUtil.memPutFloat(dstPtr + 4L, m.m10());
        MemoryUtil.memPutFloat(dstPtr + 8L, m.m20());
        MemoryUtil.memPutFloat(dstPtr + 12L, m.m30());

        MemoryUtil.memPutFloat(dstPtr + 16L, m.m01());
        MemoryUtil.memPutFloat(dstPtr + 20L, m.m11());
        MemoryUtil.memPutFloat(dstPtr + 24L, m.m21());
        MemoryUtil.memPutFloat(dstPtr + 28L, m.m31());

        MemoryUtil.memPutFloat(dstPtr + 32L, m.m02());
        MemoryUtil.memPutFloat(dstPtr + 36L, m.m12());
        MemoryUtil.memPutFloat(dstPtr + 40L, m.m22());
        MemoryUtil.memPutFloat(dstPtr + 44L, m.m32());
    }

    private static float maxMatrixDiff(Matrix4f a, Matrix4f b) {
        float d = Math.abs(a.m00() - b.m00());
        d = Math.max(d, Math.abs(a.m01() - b.m01()));
        d = Math.max(d, Math.abs(a.m02() - b.m02()));
        d = Math.max(d, Math.abs(a.m10() - b.m10()));
        d = Math.max(d, Math.abs(a.m11() - b.m11()));
        d = Math.max(d, Math.abs(a.m12() - b.m12()));
        d = Math.max(d, Math.abs(a.m20() - b.m20()));
        d = Math.max(d, Math.abs(a.m21() - b.m21()));
        d = Math.max(d, Math.abs(a.m22() - b.m22()));
        d = Math.max(d, Math.abs(a.m30() - b.m30()));
        d = Math.max(d, Math.abs(a.m31() - b.m31()));
        d = Math.max(d, Math.abs(a.m32() - b.m32()));
        return d;
    }

    private static void clearFlagBuffer(MappedBuffer buf) {
        long ptr = buf.ptr;
        int floats = PART_FLAGS_VEC4_COUNT * 4;
        for (int i = 0; i < floats; i++) {
            MemoryUtil.memPutFloat(ptr + (long) i * 4L, 0.0f);
        }
    }

    private PoseEntry acquirePoseEntry() {
        PoseEntry entry = (this.freeTop > 0) ? this.freeStack[--this.freeTop] : new PoseEntry();
        if (this.freeTop >= 0 && this.freeTop < this.freeStack.length && this.freeStack[this.freeTop] == entry) {
            this.freeStack[this.freeTop] = null;
        }
        return entry;
    }

    private PoseEntry removePrevPose(long key) {
        PoseEntry entry = this.prevPoses.remove(key);
        if (entry != null) {
            int idx = entry.activeIdx;
            if (idx >= 0 && idx < this.prevActiveCount) {
                int last = --this.prevActiveCount;
                if (idx != last) {
                    PoseEntry moved = this.prevActive[last];
                    this.prevActive[idx] = moved;
                    moved.activeIdx = idx;
                }
                this.prevActive[last] = null;
            }
            entry.activeIdx = -1;
        }
        return entry;
    }

    private void putCurrPose(long key, PoseEntry entry) {
        this.currPoses.put(key, entry);
        if (this.currActiveCount >= this.currActive.length) {
            this.currActive = Arrays.copyOf(this.currActive, this.currActive.length * 2);
        }
        entry.activeIdx = this.currActiveCount;
        this.currActive[this.currActiveCount++] = entry;
    }

    private void releasePoseEntry(PoseEntry entry) {
        if (entry == null) {
            return;
        }
        entry.activeIdx = -1;
        if (this.freeTop >= this.freeStack.length) {
            this.freeStack = Arrays.copyOf(this.freeStack, this.freeStack.length * 2);
        }
        this.freeStack[this.freeTop++] = entry;
    }

    private void releasePrevAll() {
        if (this.prevActiveCount == 0 && this.prevPoses.isEmpty()) {
            return;
        }
        for (int i = 0; i < this.prevActiveCount; i++) {
            releasePoseEntry(this.prevActive[i]);
            this.prevActive[i] = null;
        }
        this.prevActiveCount = 0;
        this.prevPoses.clear();
    }

    private void releaseCurrAll() {
        if (this.currActiveCount == 0 && this.currPoses.isEmpty()) {
            return;
        }
        for (int i = 0; i < this.currActiveCount; i++) {
            releasePoseEntry(this.currActive[i]);
            this.currActive[i] = null;
        }
        this.currActiveCount = 0;
        this.currPoses.clear();
    }
}
