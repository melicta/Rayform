package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.TickRateManager;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.AABB;
import net.vulkanmod.vulkan.util.MappedBuffer;
import org.lwjgl.system.MemoryUtil;

import java.util.Arrays;

/**
 * Tracks moving entities near the camera across frames to emit per-entity rigid motion vectors
 * (translation + yaw rotation) and self-lit entity flags with zero steady-state heap allocations.
 * Acts as fallback for non-{@code ModelPart} entities and entities exceeding the per-part slot cap.
 */
public final class MovingEntityTracker {

    public static final int MAX_TRACKED_ENTITIES = 32;
    private static final double MAX_DIST_SQ = 48.0 * 48.0;
    private static final double MIN_MOVE_SQ = 1e-8;
    private static final float MIN_YAW_RAD = 1e-4f;
    private static final double TELEPORT_DIST_SQ = 16.0;
    private static final double AABB_PAD_XZ = 0.45;
    private static final double AABB_PAD_Y_MIN = 0.25;
    private static final double AABB_PAD_Y_MAX = 0.45;
    private static final int INITIAL_POS_POOL = 64;
    /** Shared per-frame entity snapshot radius (104 m covers 96 m proxy/part trackers + interpolation margin). */
    private static final double FRAME_SNAPSHOT_MAX_DIST_SQ = 104.0 * 104.0;

    // T5-T1: Unified zero-alloc per-frame entity snapshot populated once in update() and reused by
    // ModelPartMotionTracker, EntityPartProxyCollector, and DynamicEntityLightManager.
    private static final ObjectArrayList<Entity> FRAME_ENTITIES = new ObjectArrayList<>(256);
    private static ClientLevel cachedEntitiesLevel = null;
    private static double cachedEntitiesCamX = Double.NaN;
    private static double cachedEntitiesCamY = Double.NaN;
    private static double cachedEntitiesCamZ = Double.NaN;
    private static boolean cachedEntitiesValid = false;

    private static final class PrevState {
        double x;
        double y;
        double z;
        float yawDeg;
        int activeIdx = -1;

        void set(double x, double y, double z, float yawDeg) {
            this.x = x;
            this.y = y;
            this.z = z;
            this.yawDeg = yawDeg;
        }
    }

    private static final class MovingEntityEntry {
        double dist2;
        float minX, minY, minZ;
        float maxX, maxY, maxZ;
        float dx, dy, dz;
        float dYawRad;
        float selfLit;

        void set(
                double dist2,
                float minX, float minY, float minZ,
                float maxX, float maxY, float maxZ,
                float dx, float dy, float dz,
                float dYawRad,
                boolean selfLit
        ) {
            this.dist2 = dist2;
            this.minX = minX;
            this.minY = minY;
            this.minZ = minZ;
            this.maxX = maxX;
            this.maxY = maxY;
            this.maxZ = maxZ;
            this.dx = dx;
            this.dy = dy;
            this.dz = dz;
            this.dYawRad = dYawRad;
            this.selfLit = selfLit ? 1.0f : 0.0f;
        }
    }

    private final MovingEntityEntry[] topEntries = new MovingEntityEntry[MAX_TRACKED_ENTITIES];
    private Int2ObjectOpenHashMap<PrevState> prevEntityStates = new Int2ObjectOpenHashMap<>(INITIAL_POS_POOL);
    private Int2ObjectOpenHashMap<PrevState> currEntityStates = new Int2ObjectOpenHashMap<>(INITIAL_POS_POOL);
    private PrevState[] prevActive = new PrevState[INITIAL_POS_POOL];
    private int prevActiveCount = 0;
    private PrevState[] currActive = new PrevState[INITIAL_POS_POOL];
    private int currActiveCount = 0;
    private PrevState[] freeStack = new PrevState[INITIAL_POS_POOL];
    private int freeTop = 0;

    public MovingEntityTracker() {
        for (int i = 0; i < MAX_TRACKED_ENTITIES; i++) {
            this.topEntries[i] = new MovingEntityEntry();
        }
        for (int i = 0; i < INITIAL_POS_POOL; i++) {
            this.freeStack[i] = new PrevState();
        }
        this.freeTop = INITIAL_POS_POOL;
    }

    public static boolean isSelfLitEntity(Entity entity) {
        return EntityVisualTraits.isSelfLit(entity);
    }

    public void reset() {
        releasePrevAll();
        releaseCurrAll();
        invalidateFrameEntities();
    }

    /** Clears the shared per-frame entity snapshot so no Entity/Level references linger across resets. */
    static void invalidateFrameEntities() {
        FRAME_ENTITIES.clear();
        cachedEntitiesLevel = null;
        cachedEntitiesValid = false;
    }

    /**
     * Populates the shared zero-alloc {@link #FRAME_ENTITIES} list once per frame from
     * {@code level.entitiesForRendering()}, filtering out null/removed entities and those
     * strictly beyond {@code 104 m} (while retaining {@code cameraEntity} unconditionally).
     */
    static ObjectArrayList<Entity> refreshFrameEntities(
            ClientLevel level,
            double camX, double camY, double camZ,
            Entity cameraEntity
    ) {
        FRAME_ENTITIES.clear();
        if (level == null) {
            cachedEntitiesLevel = null;
            cachedEntitiesValid = false;
            return FRAME_ENTITIES;
        }
        for (Entity entity : level.entitiesForRendering()) {
            if (entity == null || entity.isRemoved()) {
                continue;
            }
            if (entity != cameraEntity) {
                double dx = entity.getX() - camX;
                double dy = entity.getY() - camY;
                double dz = entity.getZ() - camZ;
                if (dx * dx + dy * dy + dz * dz > FRAME_SNAPSHOT_MAX_DIST_SQ) {
                    continue;
                }
            }
            FRAME_ENTITIES.add(entity);
        }
        cachedEntitiesLevel = level;
        cachedEntitiesCamX = camX;
        cachedEntitiesCamY = camY;
        cachedEntitiesCamZ = camZ;
        cachedEntitiesValid = true;
        return FRAME_ENTITIES;
    }

    /**
     * Returns the current frame's shared entity list if already populated for {@code (level, camX, camY, camZ)},
     * otherwise falls back to populating it safely (e.g. if called out of order or in isolation).
     */
    static ObjectArrayList<Entity> getFrameEntities(
            ClientLevel level,
            double camX, double camY, double camZ,
            Entity cameraEntity
    ) {
        if (cachedEntitiesValid
                && cachedEntitiesLevel == level
                && cachedEntitiesCamX == camX
                && cachedEntitiesCamY == camY
                && cachedEntitiesCamZ == camZ) {
            return FRAME_ENTITIES;
        }
        return refreshFrameEntities(level, camX, camY, camZ, cameraEntity);
    }

    public void update(
            ClientLevel level,
            double camX,
            double camY,
            double camZ,
            MappedBuffer metaBuf,
            MappedBuffer entitiesBuf
    ) {
        Minecraft mc = Minecraft.getInstance();
        float partialTick = (mc != null && mc.getDeltaTracker() != null)
                ? mc.getDeltaTracker().getGameTimeDeltaPartialTick(true)
                : 0.0f;
        boolean firstPerson = mc != null && mc.options != null && mc.options.getCameraType().isFirstPerson();
        Entity cameraEntity = mc != null ? mc.getCameraEntity() : null;
        update(level, camX, camY, camZ, partialTick, firstPerson, cameraEntity, metaBuf, entitiesBuf);
    }

    public void update(
            ClientLevel level,
            double camX,
            double camY,
            double camZ,
            float partialTick,
            boolean firstPerson,
            Entity cameraEntity,
            MappedBuffer metaBuf,
            MappedBuffer entitiesBuf
    ) {
        if (metaBuf == null || entitiesBuf == null) {
            return;
        }
        if (level == null || !HybridConfig.ENABLED) {
            releasePrevAll();
            MemoryUtil.memPutFloat(metaBuf.ptr, 0.0f);
            return;
        }

        Minecraft mc = Minecraft.getInstance();
        DeltaTracker deltaTracker = (mc != null) ? mc.getDeltaTracker() : null;
        TickRateManager tickRateManager = level.tickRateManager();

        int count = 0;
        int farthestIdx = 0;
        double farthestDist2 = -1.0;

        ObjectArrayList<Entity> frameEntities = refreshFrameEntities(level, camX, camY, camZ, cameraEntity);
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
            double dist2 = rx * rx + ry * ry + rz * rz;
            if (dist2 > MAX_DIST_SQ) {
                continue;
            }

            float yawDeg = computeEntityYawDeg(entity, entPartialTick);
            boolean selfLit = isSelfLitEntity(entity);

            int id = entity.getId();
            PrevState prev = removePrevState(id);
            double dx = 0.0;
            double dy = 0.0;
            double dz = 0.0;
            float dYawRad = 0.0f;
            if (prev == null) {
                if (!this.currEntityStates.containsKey(id)) {
                    putCurrState(id, acquirePrevState(ex, ey, ez, yawDeg));
                }
                if (!selfLit) {
                    continue;
                }
            } else {
                dx = ex - prev.x;
                dy = ey - prev.y;
                dz = ez - prev.z;
                float dYawDeg = wrapDegrees(yawDeg - prev.yawDeg);
                dYawRad = (float) Math.toRadians(dYawDeg);
                prev.set(ex, ey, ez, yawDeg);
                putCurrState(id, prev);

                double moveSq = dx * dx + dy * dy + dz * dz;
                if (moveSq > TELEPORT_DIST_SQ) {
                    dx = 0.0;
                    dy = 0.0;
                    dz = 0.0;
                    dYawRad = 0.0f;
                    if (!selfLit) {
                        continue;
                    }
                } else if (moveSq < MIN_MOVE_SQ && Math.abs(dYawRad) < MIN_YAW_RAD && !selfLit) {
                    continue;
                }
            }

            int slot;
            if (count < MAX_TRACKED_ENTITIES) {
                slot = count++;
            } else if (dist2 < farthestDist2) {
                slot = farthestIdx;
            } else {
                continue;
            }

            AABB bb = entity.getBoundingBox();
            double bxOff = ex - entity.getX();
            double byOff = ey - entity.getY();
            double bzOff = ez - entity.getZ();
            double padXZ = EntityVisualTraits.getMatchPadXZ(entity, AABB_PAD_XZ);
            double padYMin = EntityVisualTraits.getMatchPadYMin(entity, AABB_PAD_Y_MIN);
            double padYMax = EntityVisualTraits.getMatchPadYMax(entity, AABB_PAD_Y_MAX);
            this.topEntries[slot].set(
                    dist2,
                    (float) (bb.minX + bxOff - camX - padXZ),
                    (float) (bb.minY + byOff - camY - padYMin),
                    (float) (bb.minZ + bzOff - camZ - padXZ),
                    (float) (bb.maxX + bxOff - camX + padXZ),
                    (float) (bb.maxY + byOff - camY + padYMax),
                    (float) (bb.maxZ + bzOff - camZ + padXZ),
                    (float) dx,
                    (float) dy,
                    (float) dz,
                    dYawRad,
                    selfLit
            );

            if (count == MAX_TRACKED_ENTITIES) {
                farthestIdx = 0;
                farthestDist2 = this.topEntries[0].dist2;
                for (int i = 1; i < MAX_TRACKED_ENTITIES; i++) {
                    double d = this.topEntries[i].dist2;
                    if (d > farthestDist2) {
                        farthestDist2 = d;
                        farthestIdx = i;
                    }
                }
            }
        }

        // Insertion-sort topEntries ascending by distance so closer entities always win FS AABB lookup.
        for (int i = 1; i < count; i++) {
            MovingEntityEntry key = this.topEntries[i];
            int j = i - 1;
            while (j >= 0 && this.topEntries[j].dist2 > key.dist2) {
                this.topEntries[j + 1] = this.topEntries[j];
                j--;
            }
            this.topEntries[j + 1] = key;
        }

        long entPtr = entitiesBuf.ptr;
        for (int i = 0; i < count; i++) {
            MovingEntityEntry e = this.topEntries[i];
            long base = entPtr + (long) i * 48L;
            MemoryUtil.memPutFloat(base, e.minX);
            MemoryUtil.memPutFloat(base + 4L, e.minY);
            MemoryUtil.memPutFloat(base + 8L, e.minZ);
            MemoryUtil.memPutFloat(base + 12L, e.dYawRad);
            MemoryUtil.memPutFloat(base + 16L, e.maxX);
            MemoryUtil.memPutFloat(base + 20L, e.maxY);
            MemoryUtil.memPutFloat(base + 24L, e.maxZ);
            MemoryUtil.memPutFloat(base + 28L, e.selfLit);
            MemoryUtil.memPutFloat(base + 32L, e.dx);
            MemoryUtil.memPutFloat(base + 36L, e.dy);
            MemoryUtil.memPutFloat(base + 40L, e.dz);
            MemoryUtil.memPutFloat(base + 44L, 0.0f);
        }

        long metaPtr = metaBuf.ptr;
        MemoryUtil.memPutFloat(metaPtr, (float) count);
        MemoryUtil.memPutFloat(metaPtr + 4L, 0.0f);
        MemoryUtil.memPutFloat(metaPtr + 8L, 0.0f);
        MemoryUtil.memPutFloat(metaPtr + 12L, 0.0f);

        // Return any expired / out-of-range previous entity states to the free stack.
        releasePrevAll();

        Int2ObjectOpenHashMap<PrevState> tmp = this.prevEntityStates;
        this.prevEntityStates = this.currEntityStates;
        this.currEntityStates = tmp;
        PrevState[] tmpActive = this.prevActive;
        this.prevActive = this.currActive;
        this.currActive = tmpActive;
        this.prevActiveCount = this.currActiveCount;
        this.currActiveCount = 0;
    }

    private static float computeEntityYawDeg(Entity entity, float partialTick) {
        if (entity instanceof LivingEntity living) {
            return lerpAngleDeg(partialTick, living.yBodyRotO, living.yBodyRot);
        }
        return lerpAngleDeg(partialTick, entity.yRotO, entity.getYRot());
    }

    static float wrapDegrees(float deg) {
        float r = deg % 360.0f;
        if (r >= 180.0f) {
            r -= 360.0f;
        }
        if (r < -180.0f) {
            r += 360.0f;
        }
        return r;
    }

    private static float lerpAngleDeg(float t, float startDeg, float endDeg) {
        return startDeg + t * wrapDegrees(endDeg - startDeg);
    }

    private PrevState acquirePrevState(double x, double y, double z, float yawDeg) {
        PrevState state = (this.freeTop > 0) ? this.freeStack[--this.freeTop] : new PrevState();
        if (this.freeTop >= 0 && this.freeTop < this.freeStack.length && this.freeStack[this.freeTop] == state) {
            this.freeStack[this.freeTop] = null;
        }
        state.set(x, y, z, yawDeg);
        return state;
    }

    private PrevState removePrevState(int id) {
        PrevState state = this.prevEntityStates.remove(id);
        if (state != null) {
            int idx = state.activeIdx;
            if (idx >= 0 && idx < this.prevActiveCount) {
                int last = --this.prevActiveCount;
                if (idx != last) {
                    PrevState moved = this.prevActive[last];
                    this.prevActive[idx] = moved;
                    moved.activeIdx = idx;
                }
                this.prevActive[last] = null;
            }
            state.activeIdx = -1;
        }
        return state;
    }

    private void putCurrState(int id, PrevState state) {
        this.currEntityStates.put(id, state);
        if (this.currActiveCount >= this.currActive.length) {
            this.currActive = Arrays.copyOf(this.currActive, this.currActive.length * 2);
        }
        state.activeIdx = this.currActiveCount;
        this.currActive[this.currActiveCount++] = state;
    }

    private void releasePrevState(PrevState state) {
        if (state == null) {
            return;
        }
        state.activeIdx = -1;
        if (this.freeTop >= this.freeStack.length) {
            this.freeStack = Arrays.copyOf(this.freeStack, this.freeStack.length * 2);
        }
        this.freeStack[this.freeTop++] = state;
    }

    private void releasePrevAll() {
        if (this.prevActiveCount == 0 && this.prevEntityStates.isEmpty()) {
            return;
        }
        for (int i = 0; i < this.prevActiveCount; i++) {
            releasePrevState(this.prevActive[i]);
            this.prevActive[i] = null;
        }
        this.prevActiveCount = 0;
        this.prevEntityStates.clear();
    }

    private void releaseCurrAll() {
        if (this.currActiveCount == 0 && this.currEntityStates.isEmpty()) {
            return;
        }
        for (int i = 0; i < this.currActiveCount; i++) {
            releasePrevState(this.currActive[i]);
            this.currActive[i] = null;
        }
        this.currActiveCount = 0;
        this.currEntityStates.clear();
    }
}
