package net.vulkanmod.vulkan.hybrid;

import net.minecraft.client.Minecraft;
import net.minecraft.world.level.Level;
import net.vulkanmod.vulkan.hybrid.atmosphere.CelestialState;
import org.joml.Matrix4f;

/**
 * Reusable zero-allocation per-frame lighting context shared across hybrid rendering passes.
 * All matrices and scratch arrays are pre-allocated and mutated in-place each frame.
 */
public final class FrameLightingContext {

    // Frame identity
    public int frameIndex;
    public int frameCounter;
    public float timeSec;
    public boolean cameraCut;

    // Dimensions
    public int renderWidth;
    public int renderHeight;
    public int displayWidth;
    public int displayHeight;
    public int giWidth;
    public int giHeight;

    // Camera & jitter
    public double camX, camY, camZ;
    public float camDeltaX, camDeltaY, camDeltaZ;
    public float jitterX, jitterY, prevJitterX, prevJitterY;
    public float jitterDeltaX, jitterDeltaY;

    // Matrices (copied in-place)
    public final Matrix4f currUnjitteredVP = new Matrix4f();
    public final Matrix4f invCurrUnjitteredVP = new Matrix4f();
    public final Matrix4f prevUnjitteredVP = new Matrix4f();
    public final Matrix4f invCurrMVP = new Matrix4f();
    public final Matrix4f currJitteredVP = new Matrix4f();
    public final Matrix4f shadowVP = new Matrix4f();
    public final Matrix4f farShadowVP = new Matrix4f();

    // Voxel & LightGrid origins/offsets
    public int voxelOriginBlockX, voxelOriginBlockY, voxelOriginBlockZ;
    public int voxelOriginSecX, voxelOriginSecY, voxelOriginSecZ;
    public int voxelOriginModX, voxelOriginModY, voxelOriginModZ;
    public float voxelCamOffsetX, voxelCamOffsetY, voxelCamOffsetZ;
    public int gridOriginBlockX, gridOriginBlockY, gridOriginBlockZ;
    public int gridOriginCellX, gridOriginCellY, gridOriginCellZ;
    public float gridCamOffsetX, gridCamOffsetY, gridCamOffsetZ;
    public int activeLightCount;

    // Sun & environment
    public float sunDirX, sunDirY, sunDirZ;
    public float rawSunElevation;
    public float sunColorR, sunColorG, sunColorB;
    public float sunIntensity;
    public int dimMode;
    public int fogMode;
    public float nightVisionScale;
    public float rainWetness;
    public float rainLevel;
    public float thunderLevel;
    public float weatherHumidity = 0.5f;
    public float biomeTemperature = 0.65f;
    public float biomeHumidity = 0.5f;
    public float coldBiomeWeight = 0.0f;
    public boolean biomeHasRain = true;
    public float dtSec = 0.016f;
    public CelestialState celestial;
    public final float[] envFogRgb = new float[3];
    public float renderDistanceBlocks = 256.0f;
    public float eyeSkyLight;
    public boolean isUnderwater;
    public float waterSurfaceY;
    public boolean hasSkyLight;
    public boolean hasColoredShadow;
    public boolean farCascadeActive;
    public float farShadowCamOffX, farShadowCamOffY, farShadowCamOffZ;

    public void reset() {
        this.frameIndex = 0;
        this.frameCounter = 0;
        this.timeSec = 0.0f;
        this.cameraCut = false;

        this.renderWidth = 0;
        this.renderHeight = 0;
        this.displayWidth = 0;
        this.displayHeight = 0;
        this.giWidth = 0;
        this.giHeight = 0;

        this.camX = 0.0;
        this.camY = 0.0;
        this.camZ = 0.0;
        this.camDeltaX = 0.0f;
        this.camDeltaY = 0.0f;
        this.camDeltaZ = 0.0f;
        this.jitterX = 0.0f;
        this.jitterY = 0.0f;
        this.prevJitterX = 0.0f;
        this.prevJitterY = 0.0f;
        this.jitterDeltaX = 0.0f;
        this.jitterDeltaY = 0.0f;

        this.currUnjitteredVP.identity();
        this.invCurrUnjitteredVP.identity();
        this.prevUnjitteredVP.identity();
        this.invCurrMVP.identity();
        this.currJitteredVP.identity();
        this.shadowVP.identity();
        this.farShadowVP.identity();

        this.voxelOriginBlockX = 0;
        this.voxelOriginBlockY = 0;
        this.voxelOriginBlockZ = 0;
        this.voxelOriginSecX = 0;
        this.voxelOriginSecY = 0;
        this.voxelOriginSecZ = 0;
        this.voxelOriginModX = 0;
        this.voxelOriginModY = 0;
        this.voxelOriginModZ = 0;
        this.voxelCamOffsetX = 0.0f;
        this.voxelCamOffsetY = 0.0f;
        this.voxelCamOffsetZ = 0.0f;
        this.gridOriginBlockX = 0;
        this.gridOriginBlockY = 0;
        this.gridOriginBlockZ = 0;
        this.gridOriginCellX = 0;
        this.gridOriginCellY = 0;
        this.gridOriginCellZ = 0;
        this.gridCamOffsetX = 0.0f;
        this.gridCamOffsetY = 0.0f;
        this.gridCamOffsetZ = 0.0f;
        this.activeLightCount = 0;

        this.sunDirX = 0.0f;
        this.sunDirY = 0.0f;
        this.sunDirZ = 0.0f;
        this.rawSunElevation = 0.0f;
        this.sunColorR = 0.0f;
        this.sunColorG = 0.0f;
        this.sunColorB = 0.0f;
        this.sunIntensity = 0.0f;
        this.dimMode = EnvironmentState.DIM_OVERWORLD;
        this.fogMode = EnvironmentState.FOG_NONE;
        this.nightVisionScale = 0.0f;
        this.rainWetness = 0.0f;
        this.rainLevel = 0.0f;
        this.thunderLevel = 0.0f;
        this.weatherHumidity = 0.5f;
        this.biomeTemperature = 0.65f;
        this.biomeHumidity = 0.5f;
        this.coldBiomeWeight = 0.0f;
        this.biomeHasRain = true;
        this.dtSec = 0.016f;
        this.celestial = null;
        this.envFogRgb[0] = 0.0f;
        this.envFogRgb[1] = 0.0f;
        this.envFogRgb[2] = 0.0f;
        this.renderDistanceBlocks = 256.0f;
        this.eyeSkyLight = 0.0f;
        this.isUnderwater = false;
        this.waterSurfaceY = 0.0f;
        this.hasSkyLight = false;
        this.hasColoredShadow = false;
        this.farCascadeActive = false;
        this.farShadowCamOffX = 0.0f;
        this.farShadowCamOffY = 0.0f;
        this.farShadowCamOffZ = 0.0f;
    }

    /**
     * Populates dimension, fog, night-vision, environment fog color, render distance,
     * skylight, and underwater flags once from {@link EnvironmentState}.
     */
    public void populateEnvironment(Minecraft mc, Level level) {
        this.dimMode = EnvironmentState.getDimensionMode(level);
        this.fogMode = EnvironmentState.getFogMode(mc);
        this.nightVisionScale = EnvironmentState.getNightVisionScale(mc);
        this.rainWetness = EnvironmentState.getRainWetness(level, this.dimMode);
        this.rainLevel = EnvironmentState.getRainLevel(level, this.dimMode, 1.0f);
        this.thunderLevel = EnvironmentState.getThunderLevel(level, this.dimMode, 1.0f);
        EnvironmentState.readEnvFogColor(this.dimMode, this.envFogRgb);
        this.renderDistanceBlocks = (mc != null && mc.options != null)
                ? (mc.options.getEffectiveRenderDistance() * 16.0f)
                : 256.0f;
        this.hasSkyLight = (level != null && this.dimMode == EnvironmentState.DIM_OVERWORLD);
        this.isUnderwater = EnvironmentState.isCameraInWater(mc);
    }

    /**
     * Phase 1 (pre-shadow, invoked in {@link HybridWorldRenderer#beginShadowAndGbuffer} before
     * {@link ShadowMap#render}): populates frame identity, render/display/GI dimensions, camera
     * coordinates &amp; jitter, all camera matrices, voxel &amp; lightGrid origins/offsets,
     * celestial reference, weather humidity, and environment state.
     */
    public void populatePreShadow(
            int frameIndex,
            int frameCounter,
            int renderWidth,
            int renderHeight,
            int displayWidth,
            int displayHeight,
            int giWidth,
            int giHeight,
            double camX,
            double camY,
            double camZ,
            float camDeltaX,
            float camDeltaY,
            float camDeltaZ,
            float jitterX,
            float jitterY,
            float prevJitterX,
            float prevJitterY,
            boolean hasPrevFrame,
            Matrix4f currUnjitteredVP,
            Matrix4f invCurrUnjitteredVP,
            Matrix4f prevUnjitteredVP,
            Matrix4f invCurrMVP,
            Matrix4f currJitteredVP,
            VoxelWorldManager voxelWorld,
            LightGridManager lightGrid,
            CelestialState celestial,
            float weatherHumidity,
            Minecraft mc,
            Level level
    ) {
        this.frameIndex = frameIndex;
        this.frameCounter = frameCounter;

        this.renderWidth = renderWidth;
        this.renderHeight = renderHeight;
        this.displayWidth = displayWidth;
        this.displayHeight = displayHeight;
        this.giWidth = giWidth;
        this.giHeight = giHeight;

        this.camX = camX;
        this.camY = camY;
        this.camZ = camZ;
        this.camDeltaX = camDeltaX;
        this.camDeltaY = camDeltaY;
        this.camDeltaZ = camDeltaZ;
        this.jitterX = jitterX;
        this.jitterY = jitterY;
        this.prevJitterX = prevJitterX;
        this.prevJitterY = prevJitterY;
        this.jitterDeltaX = hasPrevFrame ? (jitterX - prevJitterX) : 0.0f;
        this.jitterDeltaY = hasPrevFrame ? (jitterY - prevJitterY) : 0.0f;

        this.currUnjitteredVP.set(currUnjitteredVP);
        this.invCurrUnjitteredVP.set(invCurrUnjitteredVP);
        this.prevUnjitteredVP.set(prevUnjitteredVP);
        this.invCurrMVP.set(invCurrMVP);
        this.currJitteredVP.set(currJitteredVP);

        if (voxelWorld != null) {
            this.voxelOriginBlockX = voxelWorld.getOriginBlockX();
            this.voxelOriginBlockY = voxelWorld.getOriginBlockY();
            this.voxelOriginBlockZ = voxelWorld.getOriginBlockZ();
            this.voxelOriginSecX = voxelWorld.getOriginSecX();
            this.voxelOriginSecY = voxelWorld.getOriginSecY();
            this.voxelOriginSecZ = voxelWorld.getOriginSecZ();
            this.voxelOriginModX = this.voxelOriginBlockX & 127;
            this.voxelOriginModY = this.voxelOriginBlockY & 127;
            this.voxelOriginModZ = this.voxelOriginBlockZ & 127;
            this.voxelCamOffsetX = (float) (camX - this.voxelOriginBlockX);
            this.voxelCamOffsetY = (float) (camY - this.voxelOriginBlockY);
            this.voxelCamOffsetZ = (float) (camZ - this.voxelOriginBlockZ);
        } else {
            this.voxelOriginBlockX = 0;
            this.voxelOriginBlockY = 0;
            this.voxelOriginBlockZ = 0;
            this.voxelOriginSecX = 0;
            this.voxelOriginSecY = 0;
            this.voxelOriginSecZ = 0;
            this.voxelOriginModX = 0;
            this.voxelOriginModY = 0;
            this.voxelOriginModZ = 0;
            this.voxelCamOffsetX = 0.0f;
            this.voxelCamOffsetY = 0.0f;
            this.voxelCamOffsetZ = 0.0f;
        }

        if (lightGrid != null) {
            this.gridOriginBlockX = lightGrid.getGridOriginBlockX();
            this.gridOriginBlockY = lightGrid.getGridOriginBlockY();
            this.gridOriginBlockZ = lightGrid.getGridOriginBlockZ();
            this.gridOriginCellX = lightGrid.getGridOriginCellX();
            this.gridOriginCellY = lightGrid.getGridOriginCellY();
            this.gridOriginCellZ = lightGrid.getGridOriginCellZ();
            this.gridCamOffsetX = (float) (camX - this.gridOriginBlockX);
            this.gridCamOffsetY = (float) (camY - this.gridOriginBlockY);
            this.gridCamOffsetZ = (float) (camZ - this.gridOriginBlockZ);
            this.activeLightCount = lightGrid.getActiveLightCount();
        } else {
            this.gridOriginBlockX = 0;
            this.gridOriginBlockY = 0;
            this.gridOriginBlockZ = 0;
            this.gridOriginCellX = 0;
            this.gridOriginCellY = 0;
            this.gridOriginCellZ = 0;
            this.gridCamOffsetX = 0.0f;
            this.gridCamOffsetY = 0.0f;
            this.gridCamOffsetZ = 0.0f;
            this.activeLightCount = 0;
        }

        this.celestial = celestial;
        this.weatherHumidity = weatherHumidity;
        populateEnvironment(mc, level);
    }

    /**
     * Phase 2a (post-shadow, invoked immediately after {@link ShadowMap#render}):
     * copies sun/moon direction, color, intensity, shadow matrices, far-cascade offset,
     * and colored-shadow presence so every downstream pass observes fresh shadow data.
     */
    public void populateShadowOutputs(ShadowMap shadowMap) {
        if (shadowMap == null) {
            this.shadowVP.identity();
            this.farShadowVP.identity();
            this.farShadowCamOffX = 0.0f;
            this.farShadowCamOffY = 0.0f;
            this.farShadowCamOffZ = 0.0f;
            this.farCascadeActive = false;
            this.hasColoredShadow = false;
            this.sunDirX = 0.0f;
            this.sunDirY = 1.0f;
            this.sunDirZ = 0.0f;
            this.rawSunElevation = 0.0f;
            this.sunColorR = 0.0f;
            this.sunColorG = 0.0f;
            this.sunColorB = 0.0f;
            this.sunIntensity = 0.0f;
            return;
        }
        this.shadowVP.set(shadowMap.getShadowVPMatrix());
        this.farShadowVP.set(shadowMap.getFarShadowVPMatrix());
        var farOff = shadowMap.getFarCamOffset();
        this.farShadowCamOffX = farOff.x;
        this.farShadowCamOffY = farOff.y;
        this.farShadowCamOffZ = farOff.z;
        this.farCascadeActive = shadowMap.getFarDepthImage() != null && !HybridConfig.skipFarShadowMap();
        this.hasColoredShadow = shadowMap.hasColoredShadow();
        var sDir = shadowMap.getSunDirection();
        var sCol = shadowMap.getSunColor();
        this.sunDirX = sDir.x;
        this.sunDirY = sDir.y;
        this.sunDirZ = sDir.z;
        this.rawSunElevation = shadowMap.getRawSunElevation();
        this.sunColorR = sCol.x;
        this.sunColorG = sCol.y;
        this.sunColorB = sCol.z;
        this.sunIntensity = shadowMap.getSunIntensity();
    }

    /**
     * Phase 2b (post-GBuffer, invoked before compute Windows A/B): finalizes frame timing,
     * camera-cut flag, jitter delta, smoothed eye sky-light, rain wetness, water surface Y,
     * and biome temperature/humidity so all 50+ fields are valid across every compute,
     * translucent, rain, and post-process pass.
     */
    public void populatePostGbuffer(
            int frameIndex,
            float timeSec,
            float dtSec,
            boolean cameraCut,
            float jitterDeltaX,
            float jitterDeltaY,
            float eyeSkyLight,
            float rainWetness,
            float waterSurfaceY,
            float biomeTemperature,
            float biomeHumidity,
            float coldBiomeWeight,
            boolean biomeHasRain
    ) {
        this.frameIndex = frameIndex;
        this.timeSec = timeSec;
        this.dtSec = dtSec;
        this.cameraCut = cameraCut;
        this.jitterDeltaX = jitterDeltaX;
        this.jitterDeltaY = jitterDeltaY;
        this.eyeSkyLight = eyeSkyLight;
        this.rainWetness = rainWetness;
        this.waterSurfaceY = waterSurfaceY;
        this.biomeTemperature = biomeTemperature;
        this.biomeHumidity = biomeHumidity;
        this.coldBiomeWeight = coldBiomeWeight;
        this.biomeHasRain = biomeHasRain;
    }
}
