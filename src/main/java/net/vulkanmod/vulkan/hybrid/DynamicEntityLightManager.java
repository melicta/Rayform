package net.vulkanmod.vulkan.hybrid;

import it.unimi.dsi.fastutil.objects.ObjectArrayList;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.util.Mth;
import net.minecraft.world.TickRateManager;
import net.minecraft.world.entity.AreaEffectCloud;
import net.minecraft.world.entity.Display;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.entity.HumanoidArm;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.entity.animal.allay.Allay;
import net.minecraft.world.entity.animal.squid.GlowSquid;
import net.minecraft.world.entity.boss.enderdragon.EndCrystal;
import net.minecraft.world.entity.boss.wither.WitherBoss;
import net.minecraft.world.entity.decoration.ArmorStand;
import net.minecraft.world.entity.decoration.GlowItemFrame;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.item.PrimedTnt;
import net.minecraft.world.entity.monster.Blaze;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.monster.EnderMan;
import net.minecraft.world.entity.monster.MagmaCube;
import net.minecraft.world.entity.monster.Phantom;
import net.minecraft.world.entity.monster.Slime;
import net.minecraft.world.entity.monster.Vex;
import net.minecraft.world.entity.monster.breeze.Breeze;
import net.minecraft.world.entity.monster.spider.CaveSpider;
import net.minecraft.world.entity.monster.spider.Spider;
import net.minecraft.world.entity.monster.warden.Warden;
import net.minecraft.world.entity.monster.zombie.Drowned;
import net.minecraft.world.entity.projectile.arrow.AbstractArrow;
import net.minecraft.world.entity.projectile.arrow.SpectralArrow;
import net.minecraft.world.entity.projectile.hurtingprojectile.AbstractHurtingProjectile;
import net.minecraft.world.entity.projectile.hurtingprojectile.DragonFireball;
import net.minecraft.world.entity.projectile.hurtingprojectile.LargeFireball;
import net.minecraft.world.entity.projectile.hurtingprojectile.WitherSkull;
import net.minecraft.world.entity.vehicle.boat.AbstractBoat;
import net.minecraft.world.entity.vehicle.minecart.AbstractMinecart;
import net.minecraft.world.item.BlockItem;
import net.minecraft.world.item.Item;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.vulkanmod.api.RayformDynamicLightProvider;
import net.vulkanmod.vulkan.memory.MemoryTypes;
import net.vulkanmod.vulkan.memory.buffer.StorageBuffer;
import org.lwjgl.system.MemoryUtil;

import java.util.List;

/**
 * Zero-allocation per-frame manager owning two ring-buffered host-mapped SSBO arrays:
 * <ul>
 *     <li>{@code DynamicLightsBuf} ({@value #LIGHTS_BUFFER_BYTES} B/frame): up to {@value #MAX_DYNAMIC_LIGHTS}
 *         score-sorted dynamic lights from held emissive items, burning entities, self-lit mobs,
 *         projectiles, and dropped emissive items. Calibrated to match {@link LightGridManager} placed torches.</li>
 *     <li>{@code EntityCapsulesBuf} ({@value #CAPSULES_BUFFER_BYTES} B/frame): up to {@value #MAX_CAPSULES}
 *         nearest solid/living entity bounding capsules ({@code <= 40 m}, including the first-person player)
 *         for analytical indirect AO and volumetric god-ray shadows.</li>
 * </ul>
 */
public final class DynamicEntityLightManager {

    public static final int MAX_DYNAMIC_LIGHTS = 32;
    public static final int MAX_SHADOW_LIGHTS = 2;
    public static final int LIGHT_STRIDE_BYTES = 48; // 3 * vec4 (std430)
    public static final int LIGHTS_BUFFER_BYTES = 16 + MAX_DYNAMIC_LIGHTS * LIGHT_STRIDE_BYTES; // 1552 B

    public static final int MAX_CAPSULES = 32;
    public static final int CAPSULE_STRIDE_BYTES = 32; // 2 * vec4 (std430)
    public static final int CAPSULES_BUFFER_BYTES = 16 + MAX_CAPSULES * CAPSULE_STRIDE_BYTES; // 1040 B

    public static final int FLAG_PLAYER_HELD = 1;
    public static final int FLAG_ENTITY_EMITTER = 2;

    /** Fixed zero-alloc capacity for auto-captured glowing modded entities and BlockEntities (F-10). */
    public static final int MAX_AUTO_CAPTURED_EMITTERS = 64;
    /** Minimum packed blockLight UV2 (0..240) that qualifies an entity/BE draw as auto-emissive (14 * 16). */
    public static final int AUTO_EMISSIVE_UV2_THRESHOLD = 224;

    private static final RayformDynamicLightProvider[] EMPTY_PROVIDERS = new RayformDynamicLightProvider[0];
    private static volatile RayformDynamicLightProvider[] cachedProviders;
    private static volatile DynamicEntityLightManager activeInstance;

    public static final float SLIME_CAPSULE_STRENGTH = 0.28f;
    public static final float FIRST_PERSON_RT_CAPSULE_STRENGTH = 0.25f;
    public static final float ITEM_CLUSTER_RADIUS = 1.25f;
    private static final float ITEM_CLUSTER_RADIUS_SQ = ITEM_CLUSTER_RADIUS * ITEM_CLUSTER_RADIUS;
    private static final float MAX_CLUSTERED_ITEM_EMISSION = 22.0f;
    public static final float NEAR_FIELD_SCORE_WEIGHT = 0.25f;
    public static final float EMISSIVE_BODY_SCORE_WEIGHT = 0.50f;

    private static final double MAX_LIGHT_DIST = 48.0;
    private static final double MAX_LIGHT_DIST_SQ = MAX_LIGHT_DIST * MAX_LIGHT_DIST;
    private static final double MAX_CAPSULE_DIST = 40.0;
    private static final double MAX_CAPSULE_DIST_SQ = MAX_CAPSULE_DIST * MAX_CAPSULE_DIST;

    private static final float[] SRGB_TO_LINEAR_LUT = new float[256];
    static {
        for (int i = 0; i < 256; i++) {
            double c = i / 255.0;
            SRGB_TO_LINEAR_LUT[i] = (float) (c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4));
        }
    }

    private StorageBuffer[] lightsBuffers;
    private StorageBuffer[] capsulesBuffers;

    // Pre-allocated zero-alloc working arrays for score-sorted dynamic lights (descending score)
    private final float[] lightPosX = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightPosY = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightPosZ = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightRadius = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightColR = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightColG = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightColB = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightPower = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightFogStr = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightFogRad = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightShadowPrio = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightFlags = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] lightScore = new float[MAX_DYNAMIC_LIGHTS];
    private int lightCount = 0;

    // Pre-allocated zero-alloc working arrays for distance-sorted entity capsules (ascending distSq)
    private final float[] capP0X = new float[MAX_CAPSULES];
    private final float[] capP0Y = new float[MAX_CAPSULES];
    private final float[] capP0Z = new float[MAX_CAPSULES];
    private final float[] capRadius = new float[MAX_CAPSULES];
    private final float[] capP1X = new float[MAX_CAPSULES];
    private final float[] capP1Y = new float[MAX_CAPSULES];
    private final float[] capP1Z = new float[MAX_CAPSULES];
    private final float[] capStrength = new float[MAX_CAPSULES];
    private final double[] capDistSq = new double[MAX_CAPSULES];
    private int capsuleCount = 0;

    // Zero-alloc scratch buffers for item emission lookup, iridescent shimmer, and camera basis
    private final int[] blockEmissiveScratch = new int[2];
    private final float[] itemEmitScratch = new float[7]; // [0]=em, [1]=r, [2]=g, [3]=b, [4]=fogStr, [5]=fogRad, [6]=shadowPrio
    private final float[] iridRgbScratch = new float[3];
    private final float[] camBasisScratch = new float[9]; // fwd(0..2), right(3..5), up(6..8)

    // Zero-alloc working arrays for clustering nearby dropped ItemEntity lights within 1.25 m
    private final float[] itemClusPosX = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusPosY = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusPosZ = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusWeight = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusColR = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusColG = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusColB = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusMaxEm = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusFogStr = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusFogRad = new float[MAX_DYNAMIC_LIGHTS];
    private final float[] itemClusShadowPrio = new float[MAX_DYNAMIC_LIGHTS];
    private int itemClusterCount = 0;

    // Zero-alloc double-buffered auto-capture bucket for modded glowing mobs & BlockEntities (F-10).
    // "recording" collects during GBUFFER/forward draws; "ready" feeds DynamicLightsBuf & EntityVisualTraits.
    private final int[] autoRecOwner = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoRecX = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoRecY = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoRecZ = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final int[] autoRecRgb = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private final int[] autoRecEmit4 = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private int autoRecCount = 0;

    private final int[] autoReadyOwner = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoReadyX = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoReadyY = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final double[] autoReadyZ = new double[MAX_AUTO_CAPTURED_EMITTERS];
    private final int[] autoReadyRgb = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private final int[] autoReadyEmit4 = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private int autoReadyCount = 0;
    private boolean autoCaptureSwappedThisFrame = false;

    // Entity IDs that already emitted an explicit vanilla dynamic light this frame (prevents double-emission)
    private final int[] explicitEmittedIds = new int[MAX_AUTO_CAPTURED_EMITTERS];
    private int explicitEmittedCount = 0;

    // Reusable camera position & zero-alloc sink for RayformDynamicLightProvider entrypoints
    private double sinkCamX;
    private double sinkCamY;
    private double sinkCamZ;
    private final RayformDynamicLightProvider.DynamicLightSink providerSink = this::acceptProviderLight;

    public void init(int framesNum) {
        activeInstance = this;
        allocateBuffers(Math.max(1, framesNum));
    }

    public void recreateForFrames(int newFramesNum) {
        freeBuffers();
        allocateBuffers(Math.max(1, newFramesNum));
    }

    private void allocateBuffers(int framesNum) {
        this.lightsBuffers = new StorageBuffer[framesNum];
        this.capsulesBuffers = new StorageBuffer[framesNum];
        for (int i = 0; i < framesNum; i++) {
            this.lightsBuffers[i] = new StorageBuffer(
                    "Hybrid DynamicLights_" + i, LIGHTS_BUFFER_BYTES, MemoryTypes.HOST_MEM);
            this.capsulesBuffers[i] = new StorageBuffer(
                    "Hybrid EntityCapsules_" + i, CAPSULES_BUFFER_BYTES, MemoryTypes.HOST_MEM);
            zeroBufferHeader(this.lightsBuffers[i], MAX_SHADOW_LIGHTS);
            zeroBufferHeader(this.capsulesBuffers[i], 0);
        }
    }

    private static void zeroBufferHeader(StorageBuffer buf, int metaY) {
        if (buf == null || buf.getDataPtr() == 0L) {
            return;
        }
        long ptr = buf.getDataPtr();
        MemoryUtil.memPutInt(ptr, 0);
        MemoryUtil.memPutInt(ptr + 4L, metaY);
        MemoryUtil.memPutInt(ptr + 8L, 0);
        MemoryUtil.memPutInt(ptr + 12L, 0);
    }

    public void reset() {
        this.lightCount = 0;
        this.capsuleCount = 0;
        this.itemClusterCount = 0;
        this.autoRecCount = 0;
        this.autoReadyCount = 0;
        this.autoCaptureSwappedThisFrame = false;
        this.explicitEmittedCount = 0;
        // Do NOT CPU-write ring-buffered SSBOs here: other frame slots may still be in flight on the GPU.
        // update(frameIndex, ...) unconditionally overwrites the fence-synchronized slot every frame.
    }

    /**
     * Promotes newly recorded emissive entity/BlockEntity draws into the ready bucket and clears the
     * recording bucket for the upcoming frame. Zero allocations.
     */
    public void beginAutoCaptureFrame() {
        int n = this.autoRecCount;
        if (n > 0) {
            System.arraycopy(this.autoRecOwner, 0, this.autoReadyOwner, 0, n);
            System.arraycopy(this.autoRecX, 0, this.autoReadyX, 0, n);
            System.arraycopy(this.autoRecY, 0, this.autoReadyY, 0, n);
            System.arraycopy(this.autoRecZ, 0, this.autoReadyZ, 0, n);
            System.arraycopy(this.autoRecRgb, 0, this.autoReadyRgb, 0, n);
            System.arraycopy(this.autoRecEmit4, 0, this.autoReadyEmit4, 0, n);
        }
        this.autoReadyCount = n;
        this.autoRecCount = 0;
        this.autoCaptureSwappedThisFrame = true;
    }

    /**
     * Records a rendered glowing entity or BlockEntity draw into the zero-allocation auto-emitter
     * bucket when rendered at full-bright {@code blockLight240 >= 224} or on an emissive render layer,
     * enabling modded glowing mobs and BlockEntities to cast dynamic light automatically ({@code F-10}).
     *
     * @param ownerKey        stable entity ID (positive) or hashed BlockPos key (negative) for deduplication
     * @param worldX          world-space center X
     * @param worldY          world-space center Y
     * @param worldZ          world-space center Z
     * @param rgb24           approximate sRGB24 emitter color ({@code 0xRRGGBB})
     * @param blockLight240   packed block light {@code 0..240} ({@code LightTexture.block(uv2) << 4})
     * @param isEmissiveLayer {@code true} if rendered with an emissive / eyes render layer
     */
    public void recordRenderedEmissiveEntityOrBe(
            int ownerKey,
            double worldX, double worldY, double worldZ,
            int rgb24,
            int blockLight240,
            boolean isEmissiveLayer
    ) {
        if (!isEmissiveLayer && blockLight240 < AUTO_EMISSIVE_UV2_THRESHOLD) {
            return;
        }
        if (!Double.isFinite(worldX) || !Double.isFinite(worldY) || !Double.isFinite(worldZ)) {
            return;
        }
        int emit4 = isEmissiveLayer
                ? Math.max(9, Math.min(15, blockLight240 >> 4))
                : Math.clamp(blockLight240 >> 4, 8, 15);
        int safeRgb = (rgb24 & 0x00FFFFFF);
        if (safeRgb == 0) {
            safeRgb = 0xFFE4B8;
        }

        // Deduplicate by ownerKey so multi-part mobs/BEs contribute 1 clean dynamic emitter
        for (int i = 0; i < this.autoRecCount; i++) {
            if (this.autoRecOwner[i] == ownerKey) {
                if (emit4 >= this.autoRecEmit4[i]) {
                    this.autoRecEmit4[i] = emit4;
                    this.autoRecRgb[i] = safeRgb;
                }
                this.autoRecX[i] = 0.5 * (this.autoRecX[i] + worldX);
                this.autoRecY[i] = 0.5 * (this.autoRecY[i] + worldY);
                this.autoRecZ[i] = 0.5 * (this.autoRecZ[i] + worldZ);
                return;
            }
        }
        if (this.autoRecCount < MAX_AUTO_CAPTURED_EMITTERS) {
            int slot = this.autoRecCount++;
            this.autoRecOwner[slot] = ownerKey;
            this.autoRecX[slot] = worldX;
            this.autoRecY[slot] = worldY;
            this.autoRecZ[slot] = worldZ;
            this.autoRecRgb[slot] = safeRgb;
            this.autoRecEmit4[slot] = emit4;
        }
    }

    /** Convenience static hook for entity/BE submitters that do not hold a direct manager reference. */
    public static void recordRenderedEmissiveEntityOrBeGlobal(
            int ownerKey,
            double worldX, double worldY, double worldZ,
            int rgb24,
            int blockLight240,
            boolean isEmissiveLayer
    ) {
        DynamicEntityLightManager inst = activeInstance;
        if (inst != null) {
            inst.recordRenderedEmissiveEntityOrBe(ownerKey, worldX, worldY, worldZ, rgb24, blockLight240, isEmissiveLayer);
        }
    }

    /** Fast zero-alloc query used by {@link EntityVisualTraits} to recognize auto-captured modded glowing mobs. */
    public static boolean isAutoEmissiveEntity(int entityId) {
        DynamicEntityLightManager inst = activeInstance;
        if (inst == null || inst.autoReadyCount == 0) {
            return false;
        }
        int n = inst.autoReadyCount;
        int[] owners = inst.autoReadyOwner;
        for (int i = 0; i < n; i++) {
            if (owners[i] == entityId) {
                return true;
            }
        }
        return false;
    }

    public static int getAutoEmissiveEntityRgb24(int entityId) {
        DynamicEntityLightManager inst = activeInstance;
        if (inst == null || inst.autoReadyCount == 0) {
            return 0;
        }
        int n = inst.autoReadyCount;
        int[] owners = inst.autoReadyOwner;
        for (int i = 0; i < n; i++) {
            if (owners[i] == entityId) {
                return inst.autoReadyRgb[i];
            }
        }
        return 0;
    }

    public static int getAutoEmissiveEntityEmit4(int entityId) {
        DynamicEntityLightManager inst = activeInstance;
        if (inst == null || inst.autoReadyCount == 0) {
            return 0;
        }
        int n = inst.autoReadyCount;
        int[] owners = inst.autoReadyOwner;
        for (int i = 0; i < n; i++) {
            if (owners[i] == entityId) {
                return inst.autoReadyEmit4[i];
            }
        }
        return 0;
    }

    private void markExplicitEmitted(int entityId) {
        if (this.explicitEmittedCount < this.explicitEmittedIds.length) {
            this.explicitEmittedIds[this.explicitEmittedCount++] = entityId;
        }
    }

    private boolean wasExplicitlyEmitted(int ownerKey) {
        for (int i = 0; i < this.explicitEmittedCount; i++) {
            if (this.explicitEmittedIds[i] == ownerKey) {
                return true;
            }
        }
        return false;
    }

    private static RayformDynamicLightProvider[] getProviders() {
        RayformDynamicLightProvider[] providers = cachedProviders;
        if (providers != null) {
            return providers;
        }
        RayformDynamicLightProvider[] discovered = EMPTY_PROVIDERS;
        try {
            FabricLoader loader = FabricLoader.getInstance();
            if (loader != null) {
                List<RayformDynamicLightProvider> list = loader.getEntrypoints(
                        RayformDynamicLightProvider.ENTRYPOINT_KEY,
                        RayformDynamicLightProvider.class);
                if (list != null && !list.isEmpty()) {
                    discovered = list.toArray(new RayformDynamicLightProvider[0]);
                }
            }
        } catch (Throwable ignored) {
            discovered = EMPTY_PROVIDERS;
        }
        cachedProviders = discovered;
        return discovered;
    }

    private void acceptProviderLight(
            double x, double y, double z,
            float nx, float ny, float nz,
            float hx, float hy,
            float r, float g, float b,
            float flux, float radius,
            int flags
    ) {
        if (!Double.isFinite(x) || !Double.isFinite(y) || !Double.isFinite(z)
                || !Float.isFinite(flux) || !Float.isFinite(radius)
                || flux <= 0.0f || radius <= 0.0f) {
            return;
        }
        double rx = x - this.sinkCamX;
        double ry = y - this.sinkCamY;
        double rz = z - this.sinkCamZ;
        double distSq = rx * rx + ry * ry + rz * rz;
        if (distSq > MAX_LIGHT_DIST_SQ) {
            return;
        }
        float linR = (Float.isFinite(r) && r > 0.0f) ? r : 0.0f;
        float linG = (Float.isFinite(g) && g > 0.0f) ? g : 0.0f;
        float linB = (Float.isFinite(b) && b > 0.0f) ? b : 0.0f;
        if (linR + linG + linB <= 1e-5f) {
            return;
        }
        // Normalize flux into DynamicLight power scale (torch flux ~= 3.5 -> power ~= 3.5)
        float clampedRadius = Math.clamp(radius, 1.5f, 32.0f);
        float power = Math.clamp(flux, 0.05f, 12.0f);
        float area = (Float.isFinite(hx) && Float.isFinite(hy) && hx > 0.0f && hy > 0.0f)
                ? (4.0f * hx * hy)
                : 0.25f;
        int approxEm = Math.clamp(Math.round(power * 4.0f), 2, 15);
        int fogPacked = VoxelBlockClassifier.computeFluxDerivedFogParams(approxEm, area);
        float fogStr = VoxelSectionData.unpackFogStrength(fogPacked);
        float fogRad = Math.min(clampedRadius, VoxelSectionData.unpackFogRadius(fogPacked));
        int mappedFlags = ((flags & RayformDynamicLightProvider.DynamicLightSink.FLAG_PLAYER_HELD) != 0 ? FLAG_PLAYER_HELD : 0)
                | ((flags & RayformDynamicLightProvider.DynamicLightSink.FLAG_ENTITY_EMITTER) != 0 ? FLAG_ENTITY_EMITTER : 0);
        if (mappedFlags == 0) {
            mappedFlags = FLAG_ENTITY_EMITTER;
        }
        float shadowPrio = (power >= 1.5f) ? 1.0f : 0.0f;
        float score = power / ((float) distSq + 1.0f);
        if ((mappedFlags & FLAG_PLAYER_HELD) != 0) {
            score *= 1.25f;
        }
        insertLight(
                (float) rx, (float) ry, (float) rz,
                clampedRadius,
                linR, linG, linB,
                power,
                fogStr, fogRad,
                shadowPrio, (float) mappedFlags,
                score
        );
    }

    public void update(
            int frameIndex,
            ClientLevel level,
            double camX, double camY, double camZ,
            float camYawDeg, float camPitchDeg,
            boolean firstPerson,
            Entity cameraEntity,
            int dimMode
    ) {
        update(frameIndex, level, camX, camY, camZ, camYawDeg, camPitchDeg, firstPerson, cameraEntity, dimMode, 0.0f);
    }

    public void update(
            int frameIndex,
            ClientLevel level,
            double camX, double camY, double camZ,
            float camYawDeg, float camPitchDeg,
            boolean firstPerson,
            Entity cameraEntity,
            int dimMode,
            float timeSec
    ) {
        this.lightCount = 0;
        this.capsuleCount = 0;
        this.itemClusterCount = 0;
        this.explicitEmittedCount = 0;

        if (this.lightsBuffers == null || this.capsulesBuffers == null
                || frameIndex < 0
                || frameIndex >= this.lightsBuffers.length
                || frameIndex >= this.capsulesBuffers.length) {
            return;
        }

        if (!this.autoCaptureSwappedThisFrame) {
            beginAutoCaptureFrame();
        }
        this.autoCaptureSwappedThisFrame = false;

        if (level != null && HybridConfig.ENABLED) {
            collectFromLevel(level, camX, camY, camZ, camYawDeg, camPitchDeg, firstPerson, cameraEntity, timeSec);
            collectAutoCapturedEmitters(camX, camY, camZ);
            collectProviderLights(level, camX, camY, camZ);
        }

        writeLightsBuffer(this.lightsBuffers[frameIndex], dimMode);
        writeCapsulesBuffer(this.capsulesBuffers[frameIndex]);
    }

    private void collectFromLevel(
            ClientLevel level,
            double camX, double camY, double camZ,
            float camYawDeg, float camPitchDeg,
            boolean firstPerson,
            Entity cameraEntity,
            float timeSec
    ) {
        Minecraft mc = Minecraft.getInstance();
        DeltaTracker deltaTracker = (mc != null) ? mc.getDeltaTracker() : null;
        TickRateManager tickRateManager = level.tickRateManager();
        final boolean hasTracker = deltaTracker != null && tickRateManager != null;
        final boolean runsNormally = !hasTracker || tickRateManager.runsNormally();
        final float ptNormal = hasTracker ? deltaTracker.getGameTimeDeltaPartialTick(true) : 1.0f;
        final float ptFrozen = (!runsNormally) ? deltaTracker.getGameTimeDeltaPartialTick(false) : ptNormal;

        // Camera basis for 1st-person held item light positioning (MC: yaw=0 -> +Z, yaw=90 -> -X, pitch>0 -> down)
        float[] basis = this.camBasisScratch;
        computeCameraBasis(camYawDeg, camPitchDeg, basis);
        float camFwdX = basis[0], camFwdY = basis[1], camFwdZ = basis[2];
        float camRightX = basis[3], camRightZ = basis[5];
        float camUpX = basis[6], camUpY = basis[7], camUpZ = basis[8];

        ObjectArrayList<Entity> frameEntities = MovingEntityTracker.getFrameEntities(level, camX, camY, camZ, cameraEntity);
        for (int ei = 0, en = frameEntities.size(); ei < en; ei++) {
            Entity entity = frameEntities.get(ei);
            if (entity == null || entity.isRemoved()) {
                continue;
            }
            float pt = (runsNormally || !tickRateManager.isEntityFrozen(entity)) ? ptNormal : ptFrozen;

            double ex = Mth.lerp(pt, entity.xOld, entity.getX());
            double ey = Mth.lerp(pt, entity.yOld, entity.getY());
            double ez = Mth.lerp(pt, entity.zOld, entity.getZ());
            double rx = ex - camX;
            double ry = ey - camY;
            double rz = ez - camZ;
            double distSq = rx * rx + ry * ry + rz * rz;
            if (distSq > MAX_LIGHT_DIST_SQ) {
                continue;
            }

            boolean isCameraEntity = (entity == cameraEntity);
            boolean isFirstPersonCam = firstPerson && isCameraEntity;

            // 1. Collect dynamic lights from held items (LivingEntity main/offhand)
            float heldMaxEm = 0.0f;
            if (!entity.isSpectator() && entity instanceof LivingEntity living) {
                ItemStack mainStack = living.getMainHandItem();
                ItemStack offStack = living.getOffhandItem();
                boolean mainNonEmpty = !mainStack.isEmpty();
                boolean offNonEmpty = !offStack.isEmpty();
                boolean hasMain = mainNonEmpty && resolveItemEmission(mainStack, this.itemEmitScratch);
                float mainEm = hasMain ? this.itemEmitScratch[0] : 0.0f;
                float mainR = hasMain ? this.itemEmitScratch[1] : 0.0f;
                float mainG = hasMain ? this.itemEmitScratch[2] : 0.0f;
                float mainB = hasMain ? this.itemEmitScratch[3] : 0.0f;
                float mainFogS = hasMain ? this.itemEmitScratch[4] : 0.0f;
                float mainFogR = hasMain ? this.itemEmitScratch[5] : 0.0f;
                float mainShad = hasMain ? this.itemEmitScratch[6] : 0.0f;

                boolean hasOff = offNonEmpty && resolveItemEmission(offStack, this.itemEmitScratch);
                float offEm = hasOff ? this.itemEmitScratch[0] : 0.0f;
                float offR = hasOff ? this.itemEmitScratch[1] : 0.0f;
                float offG = hasOff ? this.itemEmitScratch[2] : 0.0f;
                float offB = hasOff ? this.itemEmitScratch[3] : 0.0f;
                float offFogS = hasOff ? this.itemEmitScratch[4] : 0.0f;
                float offFogR = hasOff ? this.itemEmitScratch[5] : 0.0f;
                float offShad = hasOff ? this.itemEmitScratch[6] : 0.0f;

                heldMaxEm = Math.max(mainEm, offEm);
                if (hasMain || hasOff) {
                    float handSign = (living.getMainArm() == HumanoidArm.LEFT) ? -1.0f : 1.0f;
                    int handFlags = isFirstPersonCam ? FLAG_PLAYER_HELD : FLAG_ENTITY_EMITTER;
                    if (isFirstPersonCam) {
                        if (hasMain) {
                            float lx = camFwdX * 0.35f + camRightX * (0.26f * handSign) - camUpX * 0.20f;
                            float ly = camFwdY * 0.35f - camUpY * 0.20f;
                            float lz = camFwdZ * 0.35f + camRightZ * (0.26f * handSign) - camUpZ * 0.20f;
                            addEmissionLight(lx, ly, lz, mainEm, mainR, mainG, mainB, mainFogS, mainFogR, mainShad, handFlags);
                        }
                        if (hasOff) {
                            float lx = camFwdX * 0.35f - camRightX * (0.26f * handSign) - camUpX * 0.20f;
                            float ly = camFwdY * 0.35f - camUpY * 0.20f;
                            float lz = camFwdZ * 0.35f - camRightZ * (0.26f * handSign) - camUpZ * 0.20f;
                            addEmissionLight(lx, ly, lz, offEm, offR, offG, offB, offFogS, offFogR, offShad, handFlags);
                        }
                    } else {
                        float bodyYawRad = (float) Math.toRadians(Mth.rotLerp(pt, living.yBodyRotO, living.yBodyRot));
                        float fX = -Mth.sin(bodyYawRad);
                        float fZ = Mth.cos(bodyYawRad);
                        float rX = -Mth.cos(bodyYawRad);
                        float rZ = -Mth.sin(bodyYawRad);
                        float handY = (float) ry + entity.getEyeHeight() * 0.72f;
                        if (hasMain) {
                            addEmissionLight(
                                    (float) rx + fX * 0.34f + rX * (0.24f * handSign), handY, (float) rz + fZ * 0.34f + rZ * (0.24f * handSign),
                                    mainEm, mainR, mainG, mainB, mainFogS, mainFogR, mainShad, handFlags);
                        }
                        if (hasOff) {
                            addEmissionLight(
                                    (float) rx + fX * 0.34f - rX * (0.24f * handSign), handY, (float) rz + fZ * 0.34f - rZ * (0.24f * handSign),
                                    offEm, offR, offG, offB, offFogS, offFogR, offShad, handFlags);
                        }
                    }
                } else if (!entity.displayFireAnimation()) {
                    // Subtle shimmering iridescent light when holding or wearing enchanted gear
                    // (only when not already holding a stronger emissive item or burning).
                    boolean mainFoil = mainNonEmpty && mainStack.hasFoil();
                    boolean offFoil = offNonEmpty && offStack.hasFoil();
                    boolean armorFoil = hasWornEnchantedArmor(living);
                    if (mainFoil || offFoil || armorFoil) {
                        float phase = (entity.getId() & 0xFF) * 0.37f;
                        evalEnchantedIridescentRgb(timeSec, phase, this.iridRgbScratch);
                        float lx, ly, lz;
                        float radius, power;
                        int enchantFlags;
                        if (isFirstPersonCam && (mainFoil || offFoil)) {
                            float handSign = (living.getMainArm() == HumanoidArm.LEFT) ? -1.0f : 1.0f;
                            float side = mainFoil ? handSign : -handSign;
                            lx = camFwdX * 0.35f + camRightX * (0.26f * side) - camUpX * 0.20f;
                            ly = camFwdY * 0.35f - camUpY * 0.20f;
                            lz = camFwdZ * 0.35f + camRightZ * (0.26f * side) - camUpZ * 0.20f;
                            radius = 3.2f;
                            power = 0.28f;
                            enchantFlags = FLAG_PLAYER_HELD;
                        } else {
                            lx = (float) rx;
                            ly = (float) ry + entity.getEyeHeight() * 0.68f;
                            lz = (float) rz;
                            radius = (mainFoil || offFoil) ? 3.2f : 2.8f;
                            power = (mainFoil || offFoil) ? 0.28f : 0.22f;
                            enchantFlags = FLAG_ENTITY_EMITTER;
                        }
                        addNearFieldLight(
                                lx, ly, lz, radius,
                                this.iridRgbScratch[0], this.iridRgbScratch[1], this.iridRgbScratch[2],
                                power, 0.03f, radius, NEAR_FIELD_SCORE_WEIGHT, enchantFlags);
                    }
                }
            }

            // 2. Collect entity occlusion capsule (<= 40 m, solid/living entities, includes 1st-person player;
            //    skip dark AO capsules for actively glowing self-lit mobs so they never darken the floor
            //    directly beneath their own glow, and attenuate burning/torch-holding/Slime capsules).
            if (distSq <= MAX_CAPSULE_DIST_SQ && isCapsuleEntity(entity)) {
                float glowSquidFactor = (entity instanceof GlowSquid glowSquid)
                        ? evalGlowSquidGlowFactor(glowSquid.getDarkTicksRemaining())
                        : 0.0f;
                boolean skipDarkCapsule = EntityVisualTraits.skipsDarkAoCapsule(entity);
                if (!skipDarkCapsule) {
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
                    float w = bbMaxX - bbMinX;
                    float h = bbMaxY - bbMinY;
                    float d = bbMaxZ - bbMinZ;
                    if (w > 0.08f && h > 0.10f && d > 0.08f) {
                        float r = Math.clamp(0.5f * Math.min(w, d) * 0.92f, 0.14f, 1.50f);
                        float cx = 0.5f * (bbMinX + bbMaxX);
                        float cz = 0.5f * (bbMinZ + bbMaxZ);
                        float capEnd = Math.min(r, h * 0.45f);
                        float p0y = bbMinY + capEnd;
                        float p1y = Math.max(p0y, bbMaxY - capEnd);
                        float strength;
                        if (EntityVisualTraits.isTranslucentGel(entity)) {
                            // Translucent gel body: keep capsule AO gentle so Slimes never cast a solid dark base.
                            strength = SLIME_CAPSULE_STRENGTH;
                        } else {
                            strength = (w >= 0.52f && h >= 0.90f) ? 0.85f : 0.65f;
                            // When RT is active, RT already traces player shadows; keep 1st-person capsule AO subtle
                            // so looking down at the ground never paints a dark halo around the player's feet.
                            if (isFirstPersonCam && HybridConfig.isRtActive()) {
                                strength = Math.min(strength, FIRST_PERSON_RT_CAPSULE_STRENGTH);
                            }
                            if (entity instanceof GlowSquid) {
                                strength *= (1.0f - glowSquidFactor);
                            } else if (entity.displayFireAnimation() || (isFirstPersonCam && heldMaxEm >= 6.0f)) {
                                strength *= 0.25f;
                            }
                        }
                        if (strength > 0.02f) {
                            insertCapsule(cx, p0y, cz, r, cx, p1y, cz, strength, distSq);
                        }
                    }
                }
            }

            // 3. Burning entities (warm fire)
            if (entity.displayFireAnimation()) {
                float fireY = (float) ry + Math.max(0.35f, entity.getBbHeight() * 0.55f);
                int fireFlags = isFirstPersonCam ? FLAG_PLAYER_HELD : FLAG_ENTITY_EMITTER;
                addEmissionLight(
                        (float) rx, fireY, (float) rz,
                        13.0f, 1.0f, 0.42f, 0.12f,
                        0.55f, 11.0f, 1.0f, fireFlags);
                markExplicitEmitted(entity.getId());
            }

            // 4. Self-lit mobs, projectiles, and dropped emissive items
            int beforeEntityLights = this.lightCount;
            float centerY = (float) ry + Math.max(0.20f, entity.getBbHeight() * 0.50f);
            if (entity instanceof Blaze) {
                addRgb24Light((float) rx, centerY, (float) rz, 14.0f, 0xFF9428, 0.50f, 12.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof MagmaCube) {
                addRgb24Light((float) rx, centerY, (float) rz, 11.0f, 0xFF5410, 0.40f, 10.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof GlowSquid glowSquid) {
                float glowFactor = evalGlowSquidGlowFactor(glowSquid.getDarkTicksRemaining());
                if (glowFactor > 0.01f) {
                    // Raise light slightly into upper mantle for a soft, organic bioluminescent pool
                    // without a harsh bright pancake ring under its belly.
                    float squidY = (float) ry + Math.max(0.55f, entity.getBbHeight() * 0.72f);
                    addRgb24Light(
                            (float) rx, squidY, (float) rz,
                            8.5f * glowFactor, 0x32E8D8,
                            0.38f * glowFactor, 10.0f,
                            1.0f, FLAG_ENTITY_EMITTER);
                }
            } else if (entity instanceof Allay) {
                addRgb24Light((float) rx, centerY, (float) rz, 9.0f, 0x68D8FF, 0.25f, 9.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof Vex) {
                addRgb24Light((float) rx, centerY, (float) rz, 7.0f, 0x8FAEC4, 0.15f, 7.0f, 0.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof EndCrystal) {
                addRgb24Light((float) rx, (float) ry + 1.05f, (float) rz, 13.0f, 0xE870FF, 0.55f, 13.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof PrimedTnt) {
                addRgb24Light((float) rx, centerY, (float) rz, 11.0f, 0xFFB038, 0.35f, 10.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof DragonFireball) {
                addRgb24Light((float) rx, centerY, (float) rz, 14.0f, 0xD048FF, 0.65f, 13.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof WitherSkull) {
                addRgb24Light((float) rx, centerY, (float) rz, 11.0f, 0x60A8FF, 0.35f, 10.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof LargeFireball) {
                addRgb24Light((float) rx, centerY, (float) rz, 14.0f, 0xFF7A1C, 0.65f, 13.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof AbstractHurtingProjectile) {
                addRgb24Light((float) rx, centerY, (float) rz, 13.0f, 0xFF8020, 0.55f, 12.0f, 1.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof SpectralArrow) {
                addRgb24Light((float) rx, (float) ry, (float) rz, 9.0f, 0xFFE058, 0.18f, 8.0f, 0.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof ExperienceOrb) {
                int orbId = entity.getId();
                // Match vanilla ExperienceOrbRenderer.submit() timing: ageInTicks = tickCount + pt (20 ticks/s)
                float orbAgeSec = (entity.tickCount + pt) * 0.05f;
                evalXpOrbShimmerRgb(orbAgeSec, orbId, this.iridRgbScratch);
                float shimmerMul = evalXpOrbShimmerMultiplier(orbAgeSec, orbId);
                addEmissionLight(
                        (float) rx, (float) ry + 0.18f, (float) rz,
                        6.2f * shimmerMul,
                        this.iridRgbScratch[0], this.iridRgbScratch[1], this.iridRgbScratch[2],
                        0.10f * shimmerMul, 5.5f, 0.0f, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof ItemEntity itemEntity) {
                ItemStack stack = itemEntity.getItem();
                if (!stack.isEmpty()) {
                    if (resolveItemEmission(stack, this.itemEmitScratch)) {
                        float em = this.itemEmitScratch[0];
                        addClusteredItemEmission(
                                (float) rx, (float) ry + 0.22f, (float) rz,
                                em,
                                this.itemEmitScratch[1], this.itemEmitScratch[2], this.itemEmitScratch[3],
                                this.itemEmitScratch[4], this.itemEmitScratch[5],
                                1.0f);
                        markExplicitEmitted(entity.getId());
                    } else if (stack.hasFoil()) {
                        float phase = (entity.getId() & 0xFF) * 0.37f;
                        evalEnchantedIridescentRgb(timeSec, phase, this.iridRgbScratch);
                        addNearFieldLight(
                                (float) rx, (float) ry + 0.22f, (float) rz,
                                3.0f,
                                this.iridRgbScratch[0], this.iridRgbScratch[1], this.iridRgbScratch[2],
                                0.26f, 0.03f, 3.0f, NEAR_FIELD_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
                    }
                }
            } else if (entity instanceof GlowItemFrame) {
                addNearFieldLight(
                        (float) rx, (float) ry, (float) rz,
                        3.0f, 0.45f, 0.92f, 0.85f,
                        0.26f, 0.03f, 3.0f, NEAR_FIELD_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof CaveSpider caveSpider) {
                addMobEyeLight(caveSpider, pt, rx, ry, rz, 0.36f, 2.6f, 1.0f, 0.18f, 0.14f, 0.24f);
            } else if (entity instanceof Spider spider) {
                addMobEyeLight(spider, pt, rx, ry, rz, 0.62f, 2.8f, 1.0f, 0.12f, 0.09f, 0.24f);
            } else if (entity instanceof EnderMan enderMan) {
                addMobEyeLight(enderMan, pt, rx, ry, rz, 0.28f, 3.2f, 0.82f, 0.24f, 1.0f, 0.28f);
            } else if (entity instanceof Phantom phantom) {
                addMobEyeLight(phantom, pt, rx, ry, rz, 0.42f, 3.0f, 0.28f, 1.0f, 0.42f, 0.24f);
            } else if (entity instanceof Warden) {
                float phase = (entity.getId() & 0xFF) * 0.53f;
                float wardenPower = evalWardenPulsePower(timeSec, phase);
                addNearFieldLight(
                        (float) rx, centerY, (float) rz,
                        4.5f, 0.14f, 0.85f, 0.92f,
                        wardenPower, 0.08f, 4.5f, EMISSIVE_BODY_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof Creeper creeper) {
                if (creeper.isPowered()) {
                    addNearFieldLight(
                            (float) rx, centerY, (float) rz,
                            4.5f, 0.35f, 0.78f, 1.0f,
                            0.55f, 0.10f, 4.5f, EMISSIVE_BODY_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
                } else if (creeper.isIgnited()) {
                    float ignitePower = evalCreeperIgnitedPower(timeSec);
                    addNearFieldLight(
                            (float) rx, centerY, (float) rz,
                            4.2f, 1.0f, 0.82f, 0.48f,
                            ignitePower, 0.09f, 4.2f, EMISSIVE_BODY_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
                }
            } else if (entity instanceof Drowned) {
                addNearFieldLight(
                        (float) rx, centerY, (float) rz,
                        2.4f, 0.24f, 0.86f, 0.78f,
                        0.16f, 0.02f, 2.4f, NEAR_FIELD_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof Breeze) {
                addNearFieldLight(
                        (float) rx, centerY, (float) rz,
                        2.8f, 0.55f, 0.82f, 1.0f,
                        0.20f, 0.03f, 2.8f, NEAR_FIELD_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
            } else if (entity instanceof WitherBoss wither && wither.isPowered()) {
                addNearFieldLight(
                        (float) rx, centerY, (float) rz,
                        4.5f, 0.55f, 0.75f, 1.0f,
                        0.45f, 0.08f, 4.5f, EMISSIVE_BODY_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
            }
            if (this.lightCount != beforeEntityLights) {
                markExplicitEmitted(entity.getId());
            }
        }
        flushClusteredItemLights();
    }

    /**
     * Merges dropped emissive {@link ItemEntity} lights within {@value #ITEM_CLUSTER_RADIUS} m into
     * a single emission-weighted cluster (zero allocations), preventing a dropped stack from spawning
     * dozens of redundant shadowed dynamic lights.
     */
    private void addClusteredItemEmission(
            float x, float y, float z,
            float emission,
            float linR, float linG, float linB,
            float fogStrength, float fogRadius,
            float shadowPriority
    ) {
        if (emission <= 0.0f) {
            return;
        }
        int bestCluster = -1;
        float bestDistSq = ITEM_CLUSTER_RADIUS_SQ;
        int n = this.itemClusterCount;
        for (int c = 0; c < n; c++) {
            float invW = 1.0f / Math.max(this.itemClusWeight[c], 1e-4f);
            float dx = x - this.itemClusPosX[c] * invW;
            float dy = y - this.itemClusPosY[c] * invW;
            float dz = z - this.itemClusPosZ[c] * invW;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= bestDistSq) {
                bestDistSq = d2;
                bestCluster = c;
            }
        }
        if (bestCluster >= 0) {
            this.itemClusPosX[bestCluster] += x * emission;
            this.itemClusPosY[bestCluster] += y * emission;
            this.itemClusPosZ[bestCluster] += z * emission;
            this.itemClusWeight[bestCluster] += emission;
            this.itemClusColR[bestCluster] += linR * emission;
            this.itemClusColG[bestCluster] += linG * emission;
            this.itemClusColB[bestCluster] += linB * emission;
            if (emission > this.itemClusMaxEm[bestCluster]) {
                this.itemClusMaxEm[bestCluster] = emission;
            }
            if (fogStrength > this.itemClusFogStr[bestCluster]) {
                this.itemClusFogStr[bestCluster] = fogStrength;
            }
            if (fogRadius > this.itemClusFogRad[bestCluster]) {
                this.itemClusFogRad[bestCluster] = fogRadius;
            }
            if (shadowPriority > this.itemClusShadowPrio[bestCluster]) {
                this.itemClusShadowPrio[bestCluster] = shadowPriority;
            }
            return;
        }
        if (n < MAX_DYNAMIC_LIGHTS) {
            this.itemClusPosX[n] = x * emission;
            this.itemClusPosY[n] = y * emission;
            this.itemClusPosZ[n] = z * emission;
            this.itemClusWeight[n] = emission;
            this.itemClusColR[n] = linR * emission;
            this.itemClusColG[n] = linG * emission;
            this.itemClusColB[n] = linB * emission;
            this.itemClusMaxEm[n] = emission;
            this.itemClusFogStr[n] = fogStrength;
            this.itemClusFogRad[n] = fogRadius;
            this.itemClusShadowPrio[n] = shadowPriority;
            this.itemClusterCount = n + 1;
        } else {
            addEmissionLight(x, y, z, emission, linR, linG, linB, fogStrength, fogRadius, shadowPriority, FLAG_ENTITY_EMITTER);
        }
    }

    private void flushClusteredItemLights() {
        int n = this.itemClusterCount;
        for (int c = 0; c < n; c++) {
            float wSum = this.itemClusWeight[c];
            float invW = 1.0f / Math.max(wSum, 1e-4f);
            float cx = this.itemClusPosX[c] * invW;
            float cy = this.itemClusPosY[c] * invW;
            float cz = this.itemClusPosZ[c] * invW;
            float avgR = this.itemClusColR[c] * invW;
            float avgG = this.itemClusColG[c] * invW;
            float avgB = this.itemClusColB[c] * invW;
            float maxEm = this.itemClusMaxEm[c];
            float ratio = Math.max(wSum / Math.max(maxEm, 1e-4f), 1.0f);
            float combinedEm = Math.min(maxEm * (1.0f + 0.25f * (float) Math.log(ratio)), MAX_CLUSTERED_ITEM_EMISSION);
            addEmissionLight(
                    cx, cy, cz,
                    combinedEm,
                    avgR, avgG, avgB,
                    this.itemClusFogStr[c], this.itemClusFogRad[c],
                    this.itemClusShadowPrio[c],
                    FLAG_ENTITY_EMITTER);
        }
        this.itemClusterCount = 0;
    }

    private void collectAutoCapturedEmitters(double camX, double camY, double camZ) {
        int n = this.autoReadyCount;
        if (n == 0) {
            return;
        }
        for (int i = 0; i < n; i++) {
            int owner = this.autoReadyOwner[i];
            if (wasExplicitlyEmitted(owner)) {
                continue;
            }
            double rx = this.autoReadyX[i] - camX;
            double ry = this.autoReadyY[i] - camY;
            double rz = this.autoReadyZ[i] - camZ;
            if (rx * rx + ry * ry + rz * rz > MAX_LIGHT_DIST_SQ) {
                continue;
            }
            int em = this.autoReadyEmit4[i];
            int rgb24 = this.autoReadyRgb[i];
            int fogPacked = VoxelBlockClassifier.computeFluxDerivedFogParams(em, 0.35f);
            addRgb24Light(
                    (float) rx, (float) ry, (float) rz,
                    (float) em,
                    rgb24,
                    VoxelSectionData.unpackFogStrength(fogPacked),
                    VoxelSectionData.unpackFogRadius(fogPacked),
                    1.0f,
                    FLAG_ENTITY_EMITTER
            );
        }
    }

    private void collectProviderLights(ClientLevel level, double camX, double camY, double camZ) {
        RayformDynamicLightProvider[] providers = getProviders();
        if (providers.length == 0) {
            return;
        }
        this.sinkCamX = camX;
        this.sinkCamY = camY;
        this.sinkCamZ = camZ;
        for (int i = 0; i < providers.length; i++) {
            RayformDynamicLightProvider provider = providers[i];
            if (provider != null) {
                try {
                    provider.collectDynamicLights(level, this.providerSink);
                } catch (Throwable ignored) {
                }
            }
        }
    }

    private static boolean hasWornEnchantedArmor(LivingEntity living) {
        ItemStack head = living.getItemBySlot(EquipmentSlot.HEAD);
        if (!head.isEmpty() && head.hasFoil()) return true;
        ItemStack chest = living.getItemBySlot(EquipmentSlot.CHEST);
        if (!chest.isEmpty() && chest.hasFoil()) return true;
        ItemStack legs = living.getItemBySlot(EquipmentSlot.LEGS);
        if (!legs.isEmpty() && legs.hasFoil()) return true;
        ItemStack feet = living.getItemBySlot(EquipmentSlot.FEET);
        return !feet.isEmpty() && feet.hasFoil();
    }

    private void addMobEyeLight(
            LivingEntity living,
            float partialTick,
            double rx, double ry, double rz,
            float forwardOffset,
            float radius,
            float r, float g, float b,
            float power
    ) {
        float headYawRad = (float) Math.toRadians(Mth.rotLerp(partialTick, living.yHeadRotO, living.yHeadRot));
        float fwdX = -Mth.sin(headYawRad);
        float fwdZ = Mth.cos(headYawRad);
        float ex = (float) rx + fwdX * forwardOffset;
        float ey = (float) ry + living.getEyeHeight();
        float ez = (float) rz + fwdZ * forwardOffset;
        addNearFieldLight(ex, ey, ez, radius, r, g, b, power, 0.02f, radius, NEAR_FIELD_SCORE_WEIGHT, FLAG_ENTITY_EMITTER);
    }

    /**
     * Adds a delicate near-field, zero-shadow-ray dynamic light ({@code shadowPriority = 0.0})
     * with reduced sort priority so real torches/Blazes/burning mobs are never evicted when
     * more than {@value #MAX_DYNAMIC_LIGHTS} lights are nearby.
     */
    private void addNearFieldLight(
            float x, float y, float z,
            float radius,
            float linR, float linG, float linB,
            float power,
            float fogStrength, float fogRadius,
            float scoreWeight,
            int flags
    ) {
        if (power <= 0.0f || radius <= 0.0f) {
            return;
        }
        float dist2 = x * x + y * y + z * z;
        float score = (power / (dist2 + 1.0f)) * scoreWeight;
        insertLight(x, y, z, radius, linR, linG, linB, power, fogStrength, fogRadius, 0.0f, (float) flags, score);
    }

    private static boolean isCapsuleEntity(Entity entity) {
        if (entity.isInvisible() || entity.isSpectator()) {
            return false;
        }
        if (entity instanceof ItemEntity
                || entity instanceof ExperienceOrb
                || entity instanceof AreaEffectCloud
                || entity instanceof AbstractArrow
                || entity instanceof AbstractHurtingProjectile
                || entity instanceof Display) {
            return false;
        }
        return entity instanceof LivingEntity
                || entity instanceof ArmorStand
                || entity instanceof AbstractBoat
                || entity instanceof AbstractMinecart
                || entity instanceof PrimedTnt;
    }

    /**
     * Resolves emissive item parameters into {@code out}:
     * {@code [0]=emission(1..15), [1..3]=linearRGB, [4]=fogStrength, [5]=fogRadius, [6]=shadowPriority}.
     */
    private boolean resolveItemEmission(ItemStack stack, float[] out) {
        Item item = stack.getItem();
        if (item instanceof BlockItem blockItem) {
            Block block = blockItem.getBlock();
            BlockState defaultState = block.defaultBlockState();
            int em = defaultState.getLightEmission();
            if (em <= 0) {
                return false;
            }
            VoxelBlockClassifier.lookupDynamicBlockEmissive(block, defaultState, this.blockEmissiveScratch);
            int rgb24 = this.blockEmissiveScratch[0];
            int fogParams = this.blockEmissiveScratch[1];
            out[0] = Math.min(15, em);
            out[1] = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
            out[2] = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
            out[3] = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];
            out[4] = VoxelSectionData.unpackFogStrength(fogParams);
            out[5] = VoxelSectionData.unpackFogRadius(fogParams);
            out[6] = 1.0f;
            return true;
        }

        int em;
        int rgb24;
        float fogStr;
        float fogRad;
        float shadowPrio = 1.0f;
        if (item == Items.LAVA_BUCKET) {
            em = 15; rgb24 = 0xFF5A10; fogStr = 0.85f; fogRad = 16.0f;
        } else if (item == Items.BLAZE_ROD) {
            em = 11; rgb24 = 0xFF9828; fogStr = 0.28f; fogRad = 11.0f;
        } else if (item == Items.BLAZE_POWDER) {
            em = 8; rgb24 = 0xFF8820; fogStr = 0.16f; fogRad = 8.0f;
        } else if (item == Items.GLOWSTONE_DUST) {
            em = 9; rgb24 = 0xFFD478; fogStr = 0.22f; fogRad = 9.0f;
        } else if (item == Items.NETHER_STAR) {
            em = 13; rgb24 = 0xFFF6D8; fogStr = 0.45f; fogRad = 14.0f;
        } else if (item == Items.SPECTRAL_ARROW) {
            em = 9; rgb24 = 0xFFE060; fogStr = 0.16f; fogRad = 9.0f;
        } else if (item == Items.GLOW_INK_SAC) {
            em = 8; rgb24 = 0x38E0D4; fogStr = 0.18f; fogRad = 8.0f;
        } else if (item == Items.END_CRYSTAL) {
            em = 11; rgb24 = 0xE060FF; fogStr = 0.35f; fogRad = 12.0f;
        } else if (item == Items.GLOW_BERRIES) {
            em = 8; rgb24 = 0xFFB840; fogStr = 0.15f; fogRad = 8.0f;
        } else {
            return false;
        }

        out[0] = em;
        out[1] = SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF];
        out[2] = SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF];
        out[3] = SRGB_TO_LINEAR_LUT[rgb24 & 0xFF];
        out[4] = fogStr;
        out[5] = fogRad;
        out[6] = shadowPrio;
        return true;
    }

    private void addRgb24Light(
            float x, float y, float z,
            float emission, int rgb24,
            float fogStrength, float fogRadius,
            float shadowPriority, int flags
    ) {
        addEmissionLight(
                x, y, z, emission,
                SRGB_TO_LINEAR_LUT[(rgb24 >> 16) & 0xFF],
                SRGB_TO_LINEAR_LUT[(rgb24 >> 8) & 0xFF],
                SRGB_TO_LINEAR_LUT[rgb24 & 0xFF],
                fogStrength, fogRadius, shadowPriority, flags);
    }

    private void addEmissionLight(
            float x, float y, float z,
            float emission,
            float linR, float linG, float linB,
            float fogStrength, float fogRadius,
            float shadowPriority, int flags
    ) {
        if (emission <= 0.0f) {
            return;
        }
        // Calibrated to match placed torch/lantern brightness under HYBRID_EMISSIVE_RADIANCE_SCALE = 7.0
        float power = emission * 0.14f;
        float radius = Math.clamp(8.0f + emission * (10.0f / 15.0f), 10.0f, 18.0f);
        float dist2 = x * x + y * y + z * z;
        float score = power / (dist2 + 1.0f);
        if ((flags & FLAG_PLAYER_HELD) != 0) {
            score *= 1.25f;
        }
        insertLight(x, y, z, radius, linR, linG, linB, power, fogStrength, fogRadius, shadowPriority, (float) flags, score);
    }

    /** Insertion-sort descending by {@code score}, keeping top {@value #MAX_DYNAMIC_LIGHTS} lights (0 alloc). */
    private void insertLight(
            float x, float y, float z, float radius,
            float r, float g, float b, float power,
            float fogStr, float fogRad, float shadowPrio, float flags,
            float score
    ) {
        int count = this.lightCount;
        if (count == MAX_DYNAMIC_LIGHTS && score <= this.lightScore[MAX_DYNAMIC_LIGHTS - 1]) {
            return;
        }
        int insertAt = count;
        if (count < MAX_DYNAMIC_LIGHTS) {
            this.lightCount = count + 1;
        } else {
            insertAt = MAX_DYNAMIC_LIGHTS - 1;
        }
        while (insertAt > 0 && score > this.lightScore[insertAt - 1]) {
            int prev = insertAt - 1;
            this.lightPosX[insertAt] = this.lightPosX[prev];
            this.lightPosY[insertAt] = this.lightPosY[prev];
            this.lightPosZ[insertAt] = this.lightPosZ[prev];
            this.lightRadius[insertAt] = this.lightRadius[prev];
            this.lightColR[insertAt] = this.lightColR[prev];
            this.lightColG[insertAt] = this.lightColG[prev];
            this.lightColB[insertAt] = this.lightColB[prev];
            this.lightPower[insertAt] = this.lightPower[prev];
            this.lightFogStr[insertAt] = this.lightFogStr[prev];
            this.lightFogRad[insertAt] = this.lightFogRad[prev];
            this.lightShadowPrio[insertAt] = this.lightShadowPrio[prev];
            this.lightFlags[insertAt] = this.lightFlags[prev];
            this.lightScore[insertAt] = this.lightScore[prev];
            insertAt = prev;
        }
        this.lightPosX[insertAt] = x;
        this.lightPosY[insertAt] = y;
        this.lightPosZ[insertAt] = z;
        this.lightRadius[insertAt] = radius;
        this.lightColR[insertAt] = r;
        this.lightColG[insertAt] = g;
        this.lightColB[insertAt] = b;
        this.lightPower[insertAt] = power;
        this.lightFogStr[insertAt] = fogStr;
        this.lightFogRad[insertAt] = fogRad;
        this.lightShadowPrio[insertAt] = shadowPrio;
        this.lightFlags[insertAt] = flags;
        this.lightScore[insertAt] = score;
    }

    /** Insertion-sort ascending by {@code distSq}, keeping nearest {@value #MAX_CAPSULES} capsules (0 alloc). */
    private void insertCapsule(
            float p0x, float p0y, float p0z, float radius,
            float p1x, float p1y, float p1z, float strength,
            double distSq
    ) {
        int count = this.capsuleCount;
        if (count == MAX_CAPSULES && distSq >= this.capDistSq[MAX_CAPSULES - 1]) {
            return;
        }
        int insertAt = count;
        if (count < MAX_CAPSULES) {
            this.capsuleCount = count + 1;
        } else {
            insertAt = MAX_CAPSULES - 1;
        }
        while (insertAt > 0 && distSq < this.capDistSq[insertAt - 1]) {
            int prev = insertAt - 1;
            this.capP0X[insertAt] = this.capP0X[prev];
            this.capP0Y[insertAt] = this.capP0Y[prev];
            this.capP0Z[insertAt] = this.capP0Z[prev];
            this.capRadius[insertAt] = this.capRadius[prev];
            this.capP1X[insertAt] = this.capP1X[prev];
            this.capP1Y[insertAt] = this.capP1Y[prev];
            this.capP1Z[insertAt] = this.capP1Z[prev];
            this.capStrength[insertAt] = this.capStrength[prev];
            this.capDistSq[insertAt] = this.capDistSq[prev];
            insertAt = prev;
        }
        this.capP0X[insertAt] = p0x;
        this.capP0Y[insertAt] = p0y;
        this.capP0Z[insertAt] = p0z;
        this.capRadius[insertAt] = radius;
        this.capP1X[insertAt] = p1x;
        this.capP1Y[insertAt] = p1y;
        this.capP1Z[insertAt] = p1z;
        this.capStrength[insertAt] = strength;
        this.capDistSq[insertAt] = distSq;
    }

    private void writeLightsBuffer(StorageBuffer buf, int dimMode) {
        if (buf == null || buf.getDataPtr() == 0L) {
            return;
        }
        long base = buf.getDataPtr();
        int n = this.lightCount;
        MemoryUtil.memPutInt(base, n);
        MemoryUtil.memPutInt(base + 4L, MAX_SHADOW_LIGHTS);
        MemoryUtil.memPutInt(base + 8L, dimMode);
        MemoryUtil.memPutInt(base + 12L, 0);

        long p = base + 16L;
        for (int i = 0; i < n; i++) {
            MemoryUtil.memPutFloat(p, this.lightPosX[i]);
            MemoryUtil.memPutFloat(p + 4L, this.lightPosY[i]);
            MemoryUtil.memPutFloat(p + 8L, this.lightPosZ[i]);
            MemoryUtil.memPutFloat(p + 12L, this.lightRadius[i]);

            MemoryUtil.memPutFloat(p + 16L, this.lightColR[i]);
            MemoryUtil.memPutFloat(p + 20L, this.lightColG[i]);
            MemoryUtil.memPutFloat(p + 24L, this.lightColB[i]);
            MemoryUtil.memPutFloat(p + 28L, this.lightPower[i]);

            MemoryUtil.memPutFloat(p + 32L, this.lightFogStr[i]);
            MemoryUtil.memPutFloat(p + 36L, this.lightFogRad[i]);
            MemoryUtil.memPutFloat(p + 40L, this.lightShadowPrio[i]);
            MemoryUtil.memPutFloat(p + 44L, this.lightFlags[i]);
            p += LIGHT_STRIDE_BYTES;
        }
    }

    private void writeCapsulesBuffer(StorageBuffer buf) {
        if (buf == null || buf.getDataPtr() == 0L) {
            return;
        }
        long base = buf.getDataPtr();
        int n = this.capsuleCount;
        MemoryUtil.memPutInt(base, n);
        MemoryUtil.memPutInt(base + 4L, 0);
        MemoryUtil.memPutInt(base + 8L, 0);
        MemoryUtil.memPutInt(base + 12L, 0);

        long p = base + 16L;
        for (int i = 0; i < n; i++) {
            MemoryUtil.memPutFloat(p, this.capP0X[i]);
            MemoryUtil.memPutFloat(p + 4L, this.capP0Y[i]);
            MemoryUtil.memPutFloat(p + 8L, this.capP0Z[i]);
            MemoryUtil.memPutFloat(p + 12L, this.capRadius[i]);

            MemoryUtil.memPutFloat(p + 16L, this.capP1X[i]);
            MemoryUtil.memPutFloat(p + 20L, this.capP1Y[i]);
            MemoryUtil.memPutFloat(p + 24L, this.capP1Z[i]);
            MemoryUtil.memPutFloat(p + 28L, this.capStrength[i]);
            p += CAPSULE_STRIDE_BYTES;
        }
    }

    public StorageBuffer getLightsBuffer(int frameIndex) {
        if (this.lightsBuffers == null || frameIndex < 0 || frameIndex >= this.lightsBuffers.length) {
            return null;
        }
        return this.lightsBuffers[frameIndex];
    }

    public StorageBuffer getCapsulesBuffer(int frameIndex) {
        if (this.capsulesBuffers == null || frameIndex < 0 || frameIndex >= this.capsulesBuffers.length) {
            return null;
        }
        return this.capsulesBuffers[frameIndex];
    }

    public int getActiveLightCount() {
        return this.lightCount;
    }

    public boolean hasDominantLight() {
        return this.lightCount > 0;
    }

    public float getDominantLightPosX() {
        return this.lightCount > 0 ? this.lightPosX[0] : 0.0f;
    }

    public float getDominantLightPosY() {
        return this.lightCount > 0 ? this.lightPosY[0] : 0.0f;
    }

    public float getDominantLightPosZ() {
        return this.lightCount > 0 ? this.lightPosZ[0] : 0.0f;
    }

    public float getDominantLightRadius() {
        return this.lightCount > 0 ? this.lightRadius[0] : 0.0f;
    }

    public float getDominantLightColorR() {
        return this.lightCount > 0 ? this.lightColR[0] : 0.0f;
    }

    public float getDominantLightColorG() {
        return this.lightCount > 0 ? this.lightColG[0] : 0.0f;
    }

    public float getDominantLightColorB() {
        return this.lightCount > 0 ? this.lightColB[0] : 0.0f;
    }

    public float getDominantLightPower() {
        return this.lightCount > 0 ? this.lightPower[0] : 0.0f;
    }

    public int getActiveCapsuleCount() {
        return this.capsuleCount;
    }

    private void freeBuffers() {
        if (this.lightsBuffers != null) {
            for (StorageBuffer buf : this.lightsBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.lightsBuffers = null;
        }
        if (this.capsulesBuffers != null) {
            for (StorageBuffer buf : this.capsulesBuffers) {
                if (buf != null) {
                    buf.scheduleFree();
                }
            }
            this.capsulesBuffers = null;
        }
    }

    public void cleanUp() {
        freeBuffers();
        this.lightCount = 0;
        this.capsuleCount = 0;
        this.itemClusterCount = 0;
        this.autoRecCount = 0;
        this.autoReadyCount = 0;
        this.autoCaptureSwappedThisFrame = false;
        this.explicitEmittedCount = 0;
        if (activeInstance == this) {
            activeInstance = null;
        }
    }

    // -------------------------------------------------------------------------
    // Pure static math mirrors of entity_lighting.glsl for JUnit verification
    // -------------------------------------------------------------------------

    /**
     * Vanilla-accurate GlowSquid bioluminescence factor matching {@code GlowSquidRenderer.getBlockLightLevel}:
     * {@code 1.0} when unhurt ({@code darkTicksRemaining <= 0}), {@code 0.0} while darkened ({@code >= 10} ticks),
     * and smoothly fading back in over the final 10 ticks.
     */
    public static float evalGlowSquidGlowFactor(int darkTicksRemaining) {
        if (darkTicksRemaining <= 0) {
            return 1.0f;
        }
        return Math.clamp(1.0f - darkTicksRemaining / 10.0f, 0.0f, 1.0f);
    }

    /**
     * Pure static, zero-allocation chaotic color shimmer for {@link ExperienceOrb} dynamic lights,
     * tempo-synchronized with vanilla {@code ExperienceOrbRenderer.submit()} ({@code f = ageInTicks / 2.0f},
     * i.e. {@code 10.0 rad/s} at 20 TPS, full cycle {@code ~0.628 s}).
     * Combines the vanilla {@code 10.0 rad/s} carrier with incommensurate irrational harmonics and
     * per-entity phase hashes so adjacent XP orbs shimmer independently at vanilla speed across:
     * vivid bright green {@code (0.14, 1.00, 0.08)} ↔ luminous yellow-lime {@code (0.75, 1.00, 0.06)}
     * ↔ warm yellow-orange {@code (1.00, 0.56, 0.04)} (linear RGB).
     */
    public static void evalXpOrbShimmerRgb(float timeSec, int entityId, float[] outRgb) {
        float safeTime = Float.isFinite(timeSec) ? timeSec : 0.0f;
        int h1 = (entityId * 0x9E3779B9) ^ (entityId >>> 16);
        h1 = (h1 ^ (h1 >>> 15)) * 0x85EBCA6B;
        int h2 = (h1 ^ (h1 >>> 13)) * 0xC2B2AE35;
        int h3 = (h2 ^ (h2 >>> 16)) * 0x27D4EB2D;
        int h4 = (h3 ^ (h3 >>> 15)) * 0x165667B1;

        float p0 = ((((h1 >>> 16) & 0xFFFF) * (1.0f / 65536.0f)) - 0.5f) * 1.5f;
        float p1 = ((h1 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        float p2 = ((h2 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        float p3 = ((h3 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        float p4 = ((h4 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        // Exact vanilla ExperienceOrbRenderer angular rate: ageInTicks / 2.0 = ageSec * 10.0 rad/s
        float vanillaPhase = safeTime * 10.0f;

        // Primary vanilla carrier (10.0 rad/s, slight per-orb phase spread) + 3 irrational harmonics
        // scaled to vanilla tempo so orbs pulse at vanilla speed while shimmering chaotically
        float s = 0.36f * (float) Math.sin(vanillaPhase + p0)
                + 0.34f * (float) Math.sin(safeTime * 14.1421356f + p1)
                + 0.20f * (float) Math.sin(safeTime * 6.1803399f + p2)
                + 0.10f * (float) Math.sin(safeTime * 17.3205081f + p3);

        float u = Math.clamp(s * 0.78f + 0.5f, 0.0f, 1.0f);
        float uSmooth = u * u * (3.0f - 2.0f * u);
        float flutter = 0.06f * (float) Math.sin(safeTime * 22.3606798f + p4);
        float mixT = Math.clamp(uSmooth + flutter, 0.0f, 1.0f);

        if (mixT < 0.5f) {
            float k = mixT * 2.0f;
            outRgb[0] = 0.14f + (0.75f - 0.14f) * k;
            outRgb[1] = 1.00f;
            outRgb[2] = 0.08f + (0.06f - 0.08f) * k;
        } else {
            float k = (mixT - 0.5f) * 2.0f;
            outRgb[0] = 0.75f + (1.00f - 0.75f) * k;
            outRgb[1] = 1.00f + (0.56f - 1.00f) * k;
            outRgb[2] = 0.06f + (0.04f - 0.06f) * k;
        }
    }

    /**
     * Chaotic brightness modulation in {@code [0.80, 1.25]} synchronized to vanilla's {@code 10.0 rad/s}
     * XP orb shimmer tempo so nearby cave surfaces pulse in lockstep with the orb sprite.
     */
    public static float evalXpOrbShimmerMultiplier(float timeSec, int entityId) {
        if (!Float.isFinite(timeSec)) {
            return 1.0f;
        }
        int h1 = (entityId * 0x9E3779B9) ^ (entityId >>> 16);
        h1 = (h1 ^ (h1 >>> 15)) * 0x85EBCA6B;
        int h2 = (h1 ^ (h1 >>> 13)) * 0xC2B2AE35;
        int h3 = (h2 ^ (h2 >>> 16)) * 0x27D4EB2D;

        float p1 = ((h1 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        float p2 = ((h2 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;
        float p3 = ((h3 & 0xFFFF) * (1.0f / 65536.0f)) * 6.2831853f;

        float wave = 0.55f * (float) Math.sin(timeSec * 10.0f + p1 * 0.25f)
                + 0.45f * (float) Math.sin(timeSec * 16.1803399f + p2);
        float flareRaw = Math.max(0.0f,
                (float) Math.sin(timeSec * 14.1421356f + p3) * (float) Math.sin(timeSec * 7.3205081f + p1));
        float flare = flareRaw * flareRaw;
        return Math.clamp(0.95f + 0.15f * wave + 0.22f * flare, 0.80f, 1.25f);
    }

    /**
     * Pure static shimmering iridescent RGB palette for enchanted items/gear, smoothly cycling
     * between royal violet {@code (0.58, 0.24, 1.0)}, arcane magenta {@code (0.86, 0.30, 0.94)},
     * and soft cyan-indigo {@code (0.30, 0.62, 1.0)}.
     */
    public static void evalEnchantedIridescentRgb(float timeSec, float phaseOffset, float[] outRgb3) {
        float t = timeSec * 1.35f + phaseOffset;
        float w1 = 0.5f + 0.5f * (float) Math.sin(t);
        float w2 = 0.5f + 0.5f * (float) Math.cos(t * 0.71f + 1.15f);
        float r = 0.58f + (0.86f - 0.58f) * w1;
        float g = 0.24f + (0.30f - 0.24f) * w1;
        float b = 1.00f + (0.94f - 1.00f) * w1;
        float cyanBlend = w2 * 0.35f;
        outRgb3[0] = r + (0.30f - r) * cyanBlend;
        outRgb3[1] = g + (0.62f - g) * cyanBlend;
        outRgb3[2] = b + (1.00f - b) * cyanBlend;
    }

    /** Gentle heartbeat pulse around {@code 0.45} for Warden sculk-cyan near-field glow. */
    public static float evalWardenPulsePower(float timeSec, float phaseOffset) {
        float wave = 0.5f + 0.5f * (float) Math.sin(timeSec * 3.2f + phaseOffset);
        return 0.45f * (0.76f + 0.34f * wave);
    }

    /** Rapid warm amber-white pulse for an ignited Creeper. */
    public static float evalCreeperIgnitedPower(float timeSec) {
        float wave = 0.5f + 0.5f * (float) Math.sin(timeSec * 16.0f);
        return 0.42f + 0.36f * wave;
    }

    /**
     * Computes Minecraft right-handed camera basis vectors into {@code outBasis9}:
     * {@code [0..2]=forward, [3..5]=right, [6..8]=up} for {@code yawDeg} (0=+Z, 90=-X)
     * and {@code pitchDeg} (+pitch = looking down toward -Y).
     */
    public static void computeCameraBasis(float yawDeg, float pitchDeg, float[] outBasis9) {
        double yawRad = Math.toRadians(yawDeg);
        double pitchRad = Math.toRadians(pitchDeg);
        float sinYaw = (float) Math.sin(yawRad);
        float cosYaw = (float) Math.cos(yawRad);
        float sinPitch = (float) Math.sin(pitchRad);
        float cosPitch = (float) Math.cos(pitchRad);
        outBasis9[0] = -sinYaw * cosPitch;
        outBasis9[1] = -sinPitch;
        outBasis9[2] = cosYaw * cosPitch;
        outBasis9[3] = -cosYaw;
        outBasis9[4] = 0.0f;
        outBasis9[5] = -sinYaw;
        outBasis9[6] = -sinYaw * sinPitch;
        outBasis9[7] = cosPitch;
        outBasis9[8] = cosYaw * sinPitch;
    }

    /** Smooth-windowed inverse-square attenuation matching {@code evalDynamicLightAtten} in GLSL. */
    public static float evalDynamicLightAtten(float dist2, float radius) {
        float r2 = radius * radius;
        if (dist2 >= r2 || r2 <= 1e-4f) {
            return 0.0f;
        }
        float ratio2 = dist2 / r2;
        float win = Math.max(0.0f, 1.0f - ratio2 * ratio2);
        return (win * win) / (dist2 + 0.35f);
    }

    /** Smoothstep matching GLSL {@code smoothstep(edge0, edge1, x)} (supports {@code edge0 > edge1}). */
    private static float glslSmoothstep(float edge0, float edge1, float x) {
        float t = Math.clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    /**
     * Analytical solid-angle capsule indirect visibility matching {@code evalCapsuleIndirectVisibility}
     * in {@code entity_lighting.glsl} for a single capsule (or multiple packed capsules: 8 floats/capsule).
     */
    public static float evalCapsuleIndirectVisibility(
            float px, float py, float pz,
            float nx, float ny, float nz,
            boolean isEntity,
            float[] capsules8,
            int count
    ) {
        int n = Math.min(count, MAX_CAPSULES);
        float camDist2 = px * px + py * py + pz * pz;
        if (n <= 0 || camDist2 > 1764.0f) {
            return 1.0f;
        }
        float sumOcc = 0.0f;
        for (int i = 0; i < n; i++) {
            int off = i * 8;
            float p0x = capsules8[off], p0y = capsules8[off + 1], p0z = capsules8[off + 2];
            float r = capsules8[off + 3];
            float p1x = capsules8[off + 4], p1y = capsules8[off + 5], p1z = capsules8[off + 6];
            float strength = capsules8[off + 7];

            float abx = p1x - p0x, aby = p1y - p0y, abz = p1z - p0z;
            float ab2 = abx * abx + aby * aby + abz * abz;
            float tSeg = (ab2 > 1e-6f)
                    ? Math.clamp(((px - p0x) * abx + (py - p0y) * aby + (pz - p0z) * abz) / ab2, 0.0f, 1.0f)
                    : 0.0f;
            float cx = p0x + abx * tSeg;
            float cy = p0y + aby * tSeg;
            float cz = p0z + abz * tSeg;

            float dix = cx - px, diy = cy - py, diz = cz - pz;
            float d2 = dix * dix + diy * diy + diz * diz;
            float r2 = r * r;
            if (isEntity && d2 < (r * 1.35f) * (r * 1.35f)) {
                continue;
            }
            if (d2 > r2 * 49.0f) {
                continue;
            }
            float invD = 1.0f / (float) Math.sqrt(Math.max(d2, 1e-4f));
            float nl = Math.max(0.0f, nx * (dix * invD) + ny * (diy * invD) + nz * (diz * invD));
            if (nl <= 0.0f) {
                continue;
            }
            float fade = 1.0f - glslSmoothstep(r2 * 9.0f, r2 * 49.0f, d2);
            float occ = nl * (r2 / Math.max(d2 + r2 * 0.35f, 1e-4f)) * strength * fade;
            sumOcc += occ;
        }
        float camFade = 1.0f - glslSmoothstep(1024.0f, 1764.0f, camDist2);
        return 1.0f - Math.min(sumOcc * camFade, 0.72f);
    }

    /**
     * Wright (SIGGRAPH 2015) directional cone-capsule shadow matching {@code evalCapsuleDirectionalShadow}
     * in {@code entity_lighting.glsl}.
     */
    public static float evalCapsuleDirectionalShadow(
            float px, float py, float pz,
            float ldx, float ldy, float ldz,
            float tanHalfAngle,
            float[] capsules8,
            int count
    ) {
        int n = Math.min(count, MAX_CAPSULES);
        float camDist2 = px * px + py * py + pz * pz;
        if (n <= 0 || camDist2 > 1764.0f) {
            return 1.0f;
        }
        float vis = 1.0f;
        for (int i = 0; i < n; i++) {
            int off = i * 8;
            float p0x = capsules8[off], p0y = capsules8[off + 1], p0z = capsules8[off + 2];
            float r = capsules8[off + 3];
            float p1x = capsules8[off + 4], p1y = capsules8[off + 5], p1z = capsules8[off + 6];
            float strength = capsules8[off + 7];

            float abx = p1x - p0x, aby = p1y - p0y, abz = p1z - p0z;
            float aox = px - p0x, aoy = py - p0y, aoz = pz - p0z;
            float ab2 = abx * abx + aby * aby + abz * abz;
            float dAb = ldx * abx + ldy * aby + ldz * abz;
            float dAo = ldx * aox + ldy * aoy + ldz * aoz;
            float abAo = abx * aox + aby * aoy + abz * aoz;
            float denom = ab2 - dAb * dAb;
            float s;
            if (ab2 <= 1e-6f) {
                s = 0.0f;
            } else if (denom <= 1e-4f) {
                s = (dAb >= 0.0f) ? 1.0f : 0.0f;
            } else {
                s = Math.clamp((abAo - dAb * dAo) / denom, 0.0f, 1.0f);
            }
            float cx = p0x + abx * s;
            float cy = p0y + aby * s;
            float cz = p0z + abz * s;
            float ocx = cx - px, ocy = cy - py, ocz = cz - pz;
            float t = ocx * ldx + ocy * ldy + ocz * ldz;
            if (t <= 0.15f) {
                continue;
            }
            float perpx = ocx - ldx * t;
            float perpy = ocy - ldy * t;
            float perpz = ocz - ldz * t;
            float distToRay = (float) Math.sqrt(perpx * perpx + perpy * perpy + perpz * perpz);
            float coneR = t * tanHalfAngle;
            float shadowTerm = glslSmoothstep(-r, r, distToRay - coneR);
            float capVis = 1.0f + (shadowTerm - 1.0f) * strength;
            vis *= capVis;
            if (vis <= 0.25f) {
                vis = 0.25f;
                break;
            }
        }
        float camFade = 1.0f - glslSmoothstep(1024.0f, 1764.0f, camDist2);
        return 1.0f + (Math.max(vis, 0.25f) - 1.0f) * camFade;
    }
}
