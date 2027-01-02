package net.vulkanmod.vulkan.hybrid;

import java.util.Locale;
import net.vulkanmod.Initializer;
import net.vulkanmod.config.Config;
import net.vulkanmod.vulkan.Renderer;
import net.vulkanmod.vulkan.device.DeviceManager;

/**
 * Runtime configuration for the hybrid G-Buffer / path-tracer pipeline.
 * Values load from {@link Initializer#CONFIG} (when available) and are always
 * overridden by {@code -Dvulkanmod.hybrid.*} JVM system properties.
 */
public final class HybridConfig {

	public enum DebugView {
		LIT,
		QUAD,
		ALBEDO,
		NORMAL,
		MOTION,
		EMISSIVE,
		SHADOW,
		VOXEL,
		GI,
		SUN;

		public static DebugView parse(String value) {
			if (value == null || value.isBlank()) {
				return LIT;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "quad" -> QUAD;
				case "albedo" -> ALBEDO;
				case "normal" -> NORMAL;
				case "motion" -> MOTION;
				case "emissive" -> EMISSIVE;
				case "shadow" -> SHADOW;
				case "voxel" -> VOXEL;
				case "gi" -> GI;
				case "sun" -> SUN;
				default -> LIT;
			};
		}
	}

	public enum UpscalerMode {
		FSR3,
		DLSS,
		NONE;

		public static UpscalerMode parse(String value) {
			if (value == null || value.isBlank()) {
				return FSR3;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "dlss", "dlss3" -> DLSS;
				case "none", "off", "bilinear" -> NONE;
				default -> FSR3;
			};
		}
	}

	public enum RtMode {
		OFF,
		HYBRID,
		FULL;

		public static RtMode parse(String value) {
			if (value == null || value.isBlank()) {
				return HYBRID;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "off", "false", "none", "disabled" -> OFF;
				case "full", "all", "rt_sun" -> FULL;
				default -> HYBRID;
			};
		}
	}

	public enum RtOmmMode {
		AUTO,
		ON,
		OFF;

		public static RtOmmMode parse(String value) {
			if (value == null || value.isBlank()) {
				return AUTO;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "on", "true", "force" -> ON;
				case "off", "false", "disabled" -> OFF;
				default -> AUTO;
			};
		}
	}

	public enum RtPosFetchMode {
		AUTO,
		ON,
		OFF;

		public static RtPosFetchMode parse(String value) {
			if (value == null || value.isBlank()) {
				return AUTO;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "on", "true", "1", "yes", "force" -> ON;
				case "off", "false", "0", "no", "disabled" -> OFF;
				default -> AUTO;
			};
		}
	}

	public enum CloudQuality {
		PERFORMANCE(2, 2, 24, false),
		BALANCED(1, 2, 32, true),
		// F-01: HIGH keeps full-res clouds but re-enables the 2x2 checkerboard (SMEM fast-path in
		// cloud_temporal_resolve) and spends the saved march budget on 48 steps.
		HIGH(1, 2, 48, true);

		public final int scaleDiv;
		public final int checkerDim;
		public final boolean useCheckerboard;
		public final int maxSteps;
		public final boolean enableCongestus;

		CloudQuality(int scaleDiv, int checkerDim, int maxSteps, boolean enableCongestus) {
			this.scaleDiv = scaleDiv;
			this.checkerDim = checkerDim;
			this.useCheckerboard = checkerDim > 1;
			this.maxSteps = maxSteps;
			this.enableCongestus = enableCongestus;
		}

		public static CloudQuality parse(String value) {
			if (value == null || value.isBlank()) {
				return BALANCED;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "perf", "performance", "low" -> PERFORMANCE;
				case "high", "ultra" -> HIGH;
				default -> BALANCED;
			};
		}
	}

	public enum SkyPalette {
		NATURAL,
		CLASSIC;

		public static SkyPalette parse(String value) {
			if (value == null || value.isBlank()) {
				return NATURAL;
			}
			return switch (value.trim().toLowerCase(Locale.ROOT)) {
				case "classic", "legacy", "old" -> CLASSIC;
				default -> NATURAL;
			};
		}
	}

	private static final Config STARTUP_CONFIG = Initializer.CONFIG;

	public static volatile boolean ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridEnabled
	);
	public static volatile float RENDER_SCALE = parseScale(
		"vulkanmod.hybrid.scale",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridRenderScale : 0.5f
	);
	public static volatile DebugView DEBUG_VIEW = DebugView.parse(
		resolveString(
			"vulkanmod.hybrid.debugView",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridDebugView : "LIT",
			"LIT"
		)
	);
	public static volatile UpscalerMode UPSCALER_MODE = UpscalerMode.parse(
		resolveString(
			"vulkanmod.hybrid.upscaler",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridUpscaler : "fsr3",
			"fsr3"
		)
	);
	public static volatile String DLSS_PRESET = resolveString(
		"vulkanmod.hybrid.dlssPreset",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridDlssPreset : "auto",
		"auto"
	);
	public static final String DLSS_LIB_DIR = resolveString(
		"vulkanmod.hybrid.dlssLibDir",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridDlssLibDir : "",
		""
	);
	public static final boolean NGX_DEBUG_LOGGING = parseBooleanProperty(
		"vulkanmod.hybrid.ngxDebugLogging",
		false
	);
	public static final String DLSS_PLUGIN_PATH = resolveString(
		"vulkanmod.hybrid.dlssPluginPath",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridDlssPluginPath : "",
		""
	);
	public static final String NATIVE_LIB_PATH = System.getProperty(
		"vulkanmod.hybrid.nativeLibPath",
		""
	);
	public static volatile float SHARPNESS = parseFloatProperty(
		"vulkanmod.hybrid.sharpness",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridSharpness : 0.2f,
		0.2f,
		0.0f,
		1.0f
	);
	public static volatile boolean JITTER_ENABLED = parseJitterEnabled(STARTUP_CONFIG);
	public static final String AUTO_SCREENSHOT = System.getProperty(
		"vulkanmod.hybrid.autoScreenshot",
		""
	);
	public static final int AUTO_SCREENSHOT_FRAMES = Math.max(
		1,
		Integer.getInteger("vulkanmod.hybrid.autoScreenshotFrames", 180)
	);
	public static final String AUTO_SCREENSHOT_2 = System.getProperty(
		"vulkanmod.hybrid.autoScreenshot2",
		""
	);
	public static final int AUTO_SCREENSHOT_FRAMES_2 = Math.max(
		AUTO_SCREENSHOT_FRAMES + 1,
		Integer.getInteger(
			"vulkanmod.hybrid.autoScreenshotFrames2",
			AUTO_SCREENSHOT_FRAMES + 10
		)
	);
	public static final int AUTO_SCREENSHOT_BURST_COUNT = parseBurstCount(
		System.getProperty("vulkanmod.hybrid.autoScreenshotBurst", "")
	);
	public static final String AUTO_SCREENSHOT_BURST_PREFIX = parseBurstPrefix(
		System.getProperty("vulkanmod.hybrid.autoScreenshotBurst", "")
	);
	public static final float TEST_PITCH = parseOptionalFloat(
		System.getProperty("vulkanmod.hybrid.testPitch", "")
	);
	public static final float TEST_YAW = parseOptionalFloat(
		System.getProperty("vulkanmod.hybrid.testYaw", "")
	);
	public static final long TEST_DAY_TIME = Long.getLong(
		"vulkanmod.hybrid.testDayTime",
		-1L
	);
	public static volatile float TEST_RAIN = parseFloatProperty(
		"vulkanmod.hybrid.testRain",
		-1.0f,
		-1.0f,
		-1.0f,
		1.0f
	);
	public static volatile float TEST_THUNDER = parseFloatProperty(
		"vulkanmod.hybrid.testThunder",
		-1.0f,
		-1.0f,
		-1.0f,
		1.0f
	);
	public static final boolean RAIN_SPLASHES_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.rainSplashes",
		true
	);
	public static final int TEST_WINDOW_WIDTH = parseWindowDim(
		System.getProperty("vulkanmod.hybrid.testWindowSize", ""),
		0
	);
	public static final int TEST_WINDOW_HEIGHT = parseWindowDim(
		System.getProperty("vulkanmod.hybrid.testWindowSize", ""),
		1
	);
	public static final String BENCH_SCENE = System.getProperty(
		"vulkanmod.hybrid.benchScene",
		""
	)
		.trim()
		.toLowerCase(Locale.ROOT);
	public static final boolean BENCH_LOG_FRAMES = Boolean.getBoolean(
		"vulkanmod.hybrid.benchLogFrames"
	);
	public static final boolean AUTO_QUIT = Boolean.getBoolean(
		"vulkanmod.hybrid.autoQuit"
	);
	public static final String AUTO_LOAD_WORLD = System.getProperty(
		"vulkanmod.hybrid.autoLoadWorld",
		""
	).trim();

	/**
	 * World-anchored near-field block-light volumetric light field (replaces the old froxel
	 * block scattering). {@code -Dvulkanmod.hybrid.blockFog=false} disables the update/march
	 * passes entirely and contributes zero to the final image.
	 */
	public static volatile boolean BLOCK_FOG_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.blockFog",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridBlockFog
	);
	public static final float BLOCK_FOG_CALIBRATION_MIN = 0.0f;
	public static final float BLOCK_FOG_CALIBRATION_MAX = 1024.0f;

	/**
	 * Single global calibration scalar for the block-fog in-scatter (radiance per unit density).
	 * Clear air stays visually clean; raise for a stronger lamp glow, lower to fade it out.
	 */
	public static volatile float BLOCK_FOG_CALIBRATION = parseFloatProperty(
		"vulkanmod.hybrid.blockFogCalibration",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridBlockFogCalibration : 40.0f,
		40.0f,
		BLOCK_FOG_CALIBRATION_MIN,
		BLOCK_FOG_CALIBRATION_MAX
	);

	public static volatile RtMode RT_MODE = RtMode.parse(
		resolveString(
			"vulkanmod.hybrid.rtMode",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridRtMode : "hybrid",
			"hybrid"
		)
	);
	/** {@code Config.hybridShadowResolution == 0} selects the RT-mode-dependent auto default. */
	public static final int AUTO_SHADOW_RESOLUTION = 0;
	/** Near-CSM default with {@code RT_MODE == OFF} (raster shadows carry the full sun term). */
	public static final int LEGACY_DEFAULT_SHADOW_RESOLUTION = 4096;
	/** F-06: default near-CSM resolution when RT shadows are active (RT_MODE != OFF). */
	public static final int RT_DEFAULT_SHADOW_RESOLUTION = 2048;
	// Declared after RT_MODE: the auto default depends on the resolved RT mode (static init order).
	public static volatile boolean SHADOW_RESOLUTION_AUTO = isShadowResolutionAuto(STARTUP_CONFIG);
	public static volatile int SHADOW_RESOLUTION = parseShadowResolution(
		STARTUP_CONFIG,
		RT_MODE
	);
	public static final float SHADOW_DISTANCE = 64.0f;
	public static volatile int RT_RADIUS_CHUNKS = parseIntClamped(
		"vulkanmod.hybrid.rtRadius",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridRtRadius : 12,
		12,
		6,
		20
	);
	public static volatile boolean FAR_SHADOWS_IN_RT = parseBooleanProperty(
		"vulkanmod.hybrid.farShadowsInRt",
		STARTUP_CONFIG != null && STARTUP_CONFIG.hybridFarShadowsInRt
	);
	/**
	 * P2-A: Split-overlap 1-SPP physical 0.2666 deg Cone-RT sun (0..320 m) + Stage-10 SIGMA denoiser
	 * + 1/32-amortized Far CSM beyond RT radius (skipped when render distance &lt;= RT radius),
	 * eliminating Near CSM + Colored SM rasterization in RT mode.
	 * Default ON in RT mode ({@code -Dvulkanmod.hybrid.rtConeSun=false} restores legacy Near CSM).
	 */
	public static volatile boolean RT_CONE_SUN = parseBooleanProperty(
		"vulkanmod.hybrid.rtConeSun",
		true
	);
	/**
	 * Minimum device-local VRAM required for {@link RtPosFetchMode#AUTO} to enable
	 * {@code VK_KHR_ray_tracing_position_fetch} (12 GiB). On 8 GiB GPUs (e.g. RTX 2070 Super),
	 * disabling position fetch saves 200-350 MiB of BLAS VRAM while normals are fetched from
	 * {@code SectionVertexMetaBuffer} in the same vertex cache line.
	 */
	public static final long RT_POS_FETCH_AUTO_MIN_VRAM_BYTES = 12L * 1024L * 1024L * 1024L;
	public static volatile RtPosFetchMode RT_POS_FETCH_MODE = parseRtPosFetchMode(STARTUP_CONFIG);
	public static volatile boolean RT_POSITION_FETCH = (RT_POS_FETCH_MODE != RtPosFetchMode.OFF);
	public static volatile RtOmmMode RT_OMM_MODE = RtOmmMode.parse(
		resolveString(
			"vulkanmod.hybrid.rtOmm",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridRtOmm : "auto",
			"auto"
		)
	);
	public static volatile boolean RT_ASYNC_BUILD = parseBooleanProperty(
		"vulkanmod.hybrid.rtAsyncBuild",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridRtAsyncBuild
	);
	public static volatile boolean RT_SPECULAR_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.rtSpecular",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridRtSpecular
	);
	public static volatile boolean RT_SHARC_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.rtSharc",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridRtSharc
	);
	public static volatile boolean RT_RAIN_PUDDLES_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.rtRainPuddles",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridRtRainPuddles
	);
	public static volatile boolean GPU_RAIN_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.gpuRain",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridGpuRain
	);
	public static volatile float RAIN_DENSITY = parseFloatProperty(
		"vulkanmod.hybrid.rainDensity",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridRainDensity : 1.0f,
		1.0f,
		0.25f,
		1.5f
	);
	public static volatile CloudQuality CLOUD_QUALITY = CloudQuality.parse(
		resolveString(
			"vulkanmod.hybrid.cloudQuality",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridCloudQuality : "balanced",
			"balanced"
		)
	);
	public static volatile SkyPalette SKY_PALETTE = SkyPalette.parse(
		resolveString(
			"vulkanmod.hybrid.skyPalette",
			STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridSkyPalette : "natural",
			"natural"
		)
	);
	public static volatile boolean DYNAMIC_WEATHER_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.dynamicWeather",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridDynamicWeather
	);
	public static volatile float CLOUD_COVERAGE_BIAS = parseFloatProperty(
		"vulkanmod.hybrid.cloudCoverageBias",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridCloudCoverageBias : 0.0f,
		0.0f,
		-0.5f,
		0.5f
	);
	public static volatile float SUN_ANGULAR_SCALE = parseFloatProperty(
		"vulkanmod.hybrid.sunAngularScale",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridSunAngularScale : 1.8f,
		1.8f,
		1.0f,
		3.0f
	);
	public static volatile boolean CLOUD_SHADOWS_ENABLED = parseBooleanProperty(
		"vulkanmod.hybrid.cloudShadows",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridCloudShadows
	);
	public static volatile float VOLUMETRIC_RAYS_INTENSITY = parseFloatProperty(
		"vulkanmod.hybrid.volumetricRaysIntensity",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridVolumetricRaysIntensity : 1.5f,
		1.5f,
		0.0f,
		3.0f
	);
	public static final float AERIAL_PERSPECTIVE_SCALE_MIN = 1.0f;
	public static final float AERIAL_PERSPECTIVE_SCALE_MAX = 60.0f;
	public static volatile float AERIAL_PERSPECTIVE_SCALE = parseFloatProperty(
		"vulkanmod.hybrid.aerialPerspectiveScale",
		STARTUP_CONFIG != null ? STARTUP_CONFIG.hybridAerialPerspectiveScale : 44.0f,
		44.0f,
		AERIAL_PERSPECTIVE_SCALE_MIN,
		AERIAL_PERSPECTIVE_SCALE_MAX
	);
	/**
	 * Opt-in scenic tonemap. {@code false} (default) = pure physical {@code agxTonemap};
	 * {@code true} = artistic scenic grade. {@code -Dvulkanmod.hybrid.scenicTonemap}.
	 */
	public static volatile boolean SCENIC_TONEMAP = parseBooleanProperty(
		"vulkanmod.hybrid.scenicTonemap",
		STARTUP_CONFIG != null && STARTUP_CONFIG.hybridScenicTonemap
	);
	/**
	 * {@code true} (default) = physical celestial discs (Sun 0.2666 deg / Moon 0.2590 deg angular radius);
	 * {@code false} = legacy enlarged Minecraft discs. {@code -Dvulkanmod.hybrid.physicalCelestialScale}.
	 */
	public static volatile boolean PHYSICAL_CELESTIAL_SCALE = parseBooleanProperty(
		"vulkanmod.hybrid.physicalCelestialScale",
		STARTUP_CONFIG == null || STARTUP_CONFIG.hybridPhysicalCelestialScale
	);
	public static final float PHYSICAL_SUN_ANGULAR_RADIUS_DEG = 0.2666f;
	public static final float PHYSICAL_MOON_ANGULAR_RADIUS_DEG = 0.2590f;
	/**
	 * Reserved no-op flag retained for {@code vulkanmod_settings.json} and {@code HybridConfigTest}
	 * compatibility; atmosphere LUT dispatches currently run inline on the graphics queue.
	 */
	@Deprecated(forRemoval = false)
	public static volatile boolean ATMO_ASYNC_COMPUTE = parseBooleanProperty(
		"vulkanmod.hybrid.atmoAsync",
		STARTUP_CONFIG != null && STARTUP_CONFIG.hybridAtmoAsync
	);
	public static final int TEST_MOON_PHASE = parseIntClamped(
		"vulkanmod.hybrid.testMoonPhase",
		-1,
		-1,
		-1,
		7
	);
	public static final float TEST_CLOUD_COVERAGE = parseFloatProperty(
		"vulkanmod.hybrid.testCloudCoverage",
		-1.0f,
		-1.0f,
		-1.0f,
		1.0f
	);
	public static final float TEST_CLOUD_TYPE = parseFloatProperty(
		"vulkanmod.hybrid.testCloudType",
		-1.0f,
		-1.0f,
		-1.0f,
		1.0f
	);
	public static final float TEST_CLOUD_BANKS = parseFloatProperty(
		"vulkanmod.hybrid.testCloudBanks",
		-1.0f,
		-1.0f,
		-1.0f,
		1.0f
	);
	public static final float TEST_WIND_SPEED = parseFloatProperty(
		"vulkanmod.hybrid.testWindSpeed",
		-1.0f,
		-1.0f,
		-1.0f,
		50.0f
	);
	public static final boolean PROFILE_ATMO_DETAIL = parseBooleanProperty(
		"vulkanmod.hybrid.profileAtmoDetail",
		false
	);
	public static volatile boolean PROFILE_OVERLAP_DETAIL = parseBooleanProperty(
		"vulkanmod.hybrid.profileOverlapDetail",
		false
	);

	// 4-bit material IDs (slots 1..15; slot 0 is reserved for particles).
	// Slots 9, 10, 11, and 15 are intentionally reused across disjoint passes:
	//   - Vertex-encoded translucent IDs (terrain_translucent.fsh / shadow_colored.fsh / ColoredGlassBlasBuffer;
	//     never written to opaque gNormalMat):
	//       MAT_WATER (3), MAT_STAINED_GLASS (6), MAT_TRANSLUCENT_GEL (7), MAT_SLIME (9), MAT_HONEY (10).
	//   - Vertex-encoded opaque-terrain pre-remap IDs (consumed and remapped by terrain_gbuffer*.fsh
	//     before packing gNormalMat.a):
	//       MAT_EMISSIVE_LAVA (10, reuses translucent-only MAT_HONEY slot) -> remapped to MAT_EMISSIVE (4).
	//       MAT_EMISSIVE_WARM (11), MAT_EMISSIVE_WARM_FOLIAGE (12), MAT_EMISSIVE_CYAN (13),
	//       MAT_EMISSIVE_PURPLE (14) -> remapped to MAT_FOLIAGE (5), MAT_EMISSIVE (4), or MAT_SOLID (1).
	//       MAT_SPECULAR (15) + high-nibble subtype (SPEC_SUBTYPE_POLISHED=1 / SPEC_SUBTYPE_METAL=2)
	//         -> remapped to MAT_GBUF_POLISHED (11) or MAT_GBUF_METAL (15).
	//   - Opaque G-Buffer output IDs (stored in gNormalMat.a and read by lighting/specular compute passes):
	//       MAT_SOLID (1), MAT_LEAVES (2), MAT_EMISSIVE (4), MAT_FOLIAGE (5), MAT_ENTITY (8),
	//       MAT_ENTITY_METAL (9, reuses translucent-only MAT_SLIME slot),
	//       MAT_GBUF_POLISHED (11, reuses pre-remap MAT_EMISSIVE_WARM slot),
	//       MAT_GBUF_METAL (15, resolved metallic surface from MAT_SPECULAR + SPEC_SUBTYPE_METAL).
	public static final int MAT_SOLID = 1;
	public static final int MAT_LEAVES = 2;
	public static final int MAT_WATER = 3;
	public static final int MAT_EMISSIVE = 4;
	public static final int MAT_FOLIAGE = 5;
	public static final int MAT_STAINED_GLASS = 6;
	public static final int MAT_TRANSLUCENT_GEL = 7;
	public static final int MAT_ENTITY = 8;
	public static final int MAT_ENTITY_METAL = 9; // Opaque G-Buffer only (reuses translucent-only MAT_SLIME = 9)
	public static final int MAT_SLIME = 9; // Translucent vertex/pass only
	public static final int MAT_HONEY = 10; // Translucent vertex/pass only
	public static final int MAT_EMISSIVE_LAVA = 10; // Opaque vertex input only (reuses translucent-only MAT_HONEY = 10; remapped to MAT_EMISSIVE)
	public static final int MAT_EMISSIVE_WARM = 11; // Opaque vertex input only (remapped before gNormalMat)
	public static final int MAT_EMISSIVE_WARM_FOLIAGE = 12; // Opaque vertex input only (remapped to MAT_FOLIAGE)
	public static final int MAT_EMISSIVE_CYAN = 13; // Opaque vertex input only (remapped before gNormalMat)
	public static final int MAT_EMISSIVE_PURPLE = 14; // Opaque vertex input only (remapped before gNormalMat)
	public static final int MAT_SPECULAR = 15; // Opaque vertex input only (remapped via SPEC_SUBTYPE_*)
	public static final int SPEC_SUBTYPE_POLISHED = 1;
	public static final int SPEC_SUBTYPE_METAL = 2;
	public static final int MAT_GBUF_POLISHED = 11; // Opaque G-Buffer only (reuses pre-remap MAT_EMISSIVE_WARM = 11)
	public static final int MAT_GBUF_METAL = 15; // Opaque G-Buffer only (resolved from MAT_SPECULAR + SPEC_SUBTYPE_METAL)

	// Step 3: 128^3 toroidal voxel volume (+-64 blocks) and 64x32x64 2m-cell LightGrid
	public static final int VOXEL_SECTION_SIZE = 16;
	public static final int VOXEL_WINDOW_SECTIONS = 8;
	public static final int VOXEL_VOLUME_DIM =
		VOXEL_SECTION_SIZE * VOXEL_WINDOW_SECTIONS;
	public static final int VOXEL_SUPERMASK_DIM = VOXEL_VOLUME_DIM / 4;

	public static final int VOXEL_TYPE_AIR = 0;
	public static final int VOXEL_TYPE_SOLID = 1;
	public static final int VOXEL_TYPE_LEAVES = 2;
	public static final int VOXEL_TYPE_TRANSPARENT = 3;
	public static final int VOXEL_TYPE_EMISSIVE = 4;
	public static final int VOXEL_TYPE_PARTIAL = 5;
	public static final int VOXEL_TYPE_PARTIAL_EMISSIVE = 6;
	public static final int VOXEL_TYPE_COLORED_GLASS = 7;
	public static final int VOXEL_TYPE_PARTIAL_OCTANT = 8;

	public static final int LIGHT_GRID_XZ = 64;
	public static final int LIGHT_GRID_Y = 32;
	public static final int LIGHT_GRID_CELL_SIZE = 2;
	public static final int LIGHT_GRID_CELL_COUNT =
		LIGHT_GRID_XZ * LIGHT_GRID_Y * LIGHT_GRID_XZ;
	public static final int LIGHT_GRID_CELL_INTS = 16;
	public static final int MAX_EMISSIVE_LIGHTS = 16384;

	private HybridConfig() {}

	public static void setEnabled(boolean enabled) {
		Renderer renderer = Renderer.getInstance();
		boolean effective = renderer != null ? (enabled && DeviceManager.hybridSupported) : enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridEnabled = effective;
		}
		if (renderer != null) {
			renderer.scheduleHybridToggle(effective);
		} else {
			ENABLED = effective;
		}
	}

	public static void setUpscalerMode(UpscalerMode mode) {
		UpscalerMode resolved = mode != null ? mode : UpscalerMode.FSR3;
		UPSCALER_MODE = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridUpscaler = resolved.name().toLowerCase(Locale.ROOT);
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleUpscalerReinit();
		}
	}

	public static void setDlssPreset(String preset) {
		String normalized = (preset != null && !preset.isBlank())
			? preset.trim().toLowerCase(Locale.ROOT)
			: "auto";
		DLSS_PRESET = normalized;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridDlssPreset = normalized;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null && UPSCALER_MODE == UpscalerMode.DLSS) {
			hwr.scheduleUpscalerReinit();
		}
	}

	public static void setShadowResolution(int resolution) {
		if (resolution <= AUTO_SHADOW_RESOLUTION) {
			SHADOW_RESOLUTION_AUTO = true;
			SHADOW_RESOLUTION = defaultShadowResolution(RT_MODE);
			if (Initializer.CONFIG != null) {
				Initializer.CONFIG.hybridShadowResolution = AUTO_SHADOW_RESOLUTION;
			}
		} else {
			SHADOW_RESOLUTION_AUTO = false;
			int clamped = Math.clamp(resolution, 1024, 8192);
			SHADOW_RESOLUTION = clamped;
			if (Initializer.CONFIG != null) {
				Initializer.CONFIG.hybridShadowResolution = clamped;
			}
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleShadowResolutionResize();
		}
	}

	public static void setRenderScale(float scale) {
		float clamped = Float.isFinite(scale)
			? Math.max(0.25f, Math.min(1.0f, scale))
			: 0.5f;
		RENDER_SCALE = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRenderScale = clamped;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRenderScaleResize();
		}
	}

	public static void setSharpness(float sharpness) {
		float clamped = Float.isFinite(sharpness)
			? Math.max(0.0f, Math.min(1.0f, sharpness))
			: 0.2f;
		SHARPNESS = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridSharpness = clamped;
		}
	}

	public static void setDebugView(DebugView view) {
		DebugView resolved = view != null ? view : DebugView.LIT;
		DEBUG_VIEW = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridDebugView = resolved.name();
		}
	}

	public static void setJitterEnabled(boolean enabled) {
		JITTER_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridJitter = enabled;
		}
	}

	public static void setBlockFogEnabled(boolean enabled) {
		BLOCK_FOG_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridBlockFog = enabled;
		}
	}

	public static void setBlockFogCalibration(float calibration) {
		float clamped = Float.isFinite(calibration)
			? Math.max(BLOCK_FOG_CALIBRATION_MIN, Math.min(BLOCK_FOG_CALIBRATION_MAX, calibration))
			: 40.0f;
		BLOCK_FOG_CALIBRATION = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridBlockFogCalibration = clamped;
		}
	}

	public static boolean isRtActive() {
		return ENABLED && DeviceManager.rayQuerySupported && RT_MODE != RtMode.OFF;
	}

	public static boolean isSpecularPassActive() {
		return ENABLED && RT_SPECULAR_ENABLED;
	}

	public static boolean isRtSpecularActive() {
		return isRtActive() && RT_SPECULAR_ENABLED;
	}

	public static boolean isRtSharcActive() {
		return isRtActive() && RT_SHARC_ENABLED;
	}

	public static boolean isRtFullSun() {
		return isRtActive() && RT_MODE == RtMode.FULL;
	}

	public static boolean isRtConeSunActive() {
		return isRtActive() && RT_CONE_SUN;
	}

	public static boolean skipFarShadowMap() {
		return isRtActive() && !FAR_SHADOWS_IN_RT && !RT_CONE_SUN;
	}

	public static boolean skipColoredShadowMap() {
		return isRtActive();
	}

	public static boolean skipFarAndColoredShadows() {
		return skipFarShadowMap() && skipColoredShadowMap();
	}

	public static boolean skipNearShadowMap() {
		return isRtFullSun() || isRtConeSunActive();
	}

	/**
	 * Returns {@code true} when hardware RT sun rays already cover the full loaded render distance
	 * ({@code renderDistanceChunks * 16 <= (effectiveRtRadiusChunks + 1) * 16}), allowing
	 * {@link ShadowMap} to skip Far CSM rendering cleanly while keeping allocation intact if
	 * render distance is later raised above the RT radius.
	 */
	public static boolean isFarShadowCoveredByRt(int renderDistanceChunks, int effectiveRtRadiusChunks) {
		if (!isRtActive() || !skipNearShadowMap()) {
			return false;
		}
		int rtMaxDistBlocks = (effectiveRtRadiusChunks + 1) * 16;
		return renderDistanceChunks * 16 <= rtMaxDistBlocks;
	}

	public static boolean useRtPositionFetch() {
		return useRtPositionFetch(DeviceManager.getDeviceLocalVramBytes());
	}

	static boolean useRtPositionFetch(long deviceLocalVramBytes) {
		if (!isRtActive() || !DeviceManager.rtCapabilities.positionFetchSupported()) {
			return false;
		}
		return switch (RT_POS_FETCH_MODE) {
			case ON -> true;
			case OFF -> false;
			case AUTO -> RT_POSITION_FETCH && deviceLocalVramBytes >= RT_POS_FETCH_AUTO_MIN_VRAM_BYTES;
		};
	}

	public static boolean useRtOmm() {
		return isRtActive()
			&& DeviceManager.rtCapabilities.ommSupported()
			&& (RT_OMM_MODE == RtOmmMode.ON
				|| (RT_OMM_MODE == RtOmmMode.AUTO && DeviceManager.rtCapabilities.ommHardwarePreferred()));
	}

	public static boolean useRtAsyncBuild() {
		return isRtActive()
			&& RT_ASYNC_BUILD
			&& DeviceManager.rtCapabilities.hasDedicatedComputeQueue()
			&& DeviceManager.timelineSemaphoreEnabled;
	}

	public static void setRtMode(RtMode mode) {
		RtMode prevMode = RT_MODE;
		boolean prevOff = (prevMode == RtMode.OFF);
		RtMode resolved = mode != null ? mode : RtMode.HYBRID;
		RT_MODE = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtMode = resolved.name().toLowerCase(Locale.ROOT);
		}
		boolean shadowResChanged = false;
		if (SHADOW_RESOLUTION_AUTO) {
			int autoRes = defaultShadowResolution(resolved);
			if (SHADOW_RESOLUTION != autoRes) {
				SHADOW_RESOLUTION = autoRes;
				shadowResChanged = true;
			}
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			if (shadowResChanged) {
				hwr.scheduleShadowResolutionResize();
			}
			if (prevOff != (resolved == RtMode.OFF)) {
				hwr.scheduleRtReinit();
			} else if (resolved != prevMode) {
				hwr.scheduleRtPipelineReinit();
			}
		}
	}

	public static void setRtRadiusChunks(int chunks) {
		int clamped = Math.clamp(chunks, 6, 20);
		RT_RADIUS_CHUNKS = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtRadius = clamped;
		}
	}

	public static void setFarShadowsInRt(boolean enabled) {
		boolean prev = FAR_SHADOWS_IN_RT;
		FAR_SHADOWS_IN_RT = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridFarShadowsInRt = enabled;
		}
		if (prev != enabled) {
			HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
			if (hwr != null) {
				hwr.scheduleRtPipelineReinit();
			}
		}
	}

	public static void setRtRainPuddlesEnabled(boolean enabled) {
		RT_RAIN_PUDDLES_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtRainPuddles = enabled;
		}
	}

	public static void setGpuRainEnabled(boolean enabled) {
		GPU_RAIN_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridGpuRain = enabled;
		}
	}

	public static void setRainDensity(float density) {
		float clamped = Float.isFinite(density) ? Math.clamp(density, 0.25f, 1.5f) : 1.0f;
		RAIN_DENSITY = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRainDensity = clamped;
		}
	}

	public static void setCloudQuality(CloudQuality quality) {
		CloudQuality resolved = quality != null ? quality : CloudQuality.BALANCED;
		CLOUD_QUALITY = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridCloudQuality = resolved.name().toLowerCase(Locale.ROOT);
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleCloudResize();
		}
	}

	public static void setSkyPalette(SkyPalette palette) {
		SkyPalette resolved = palette != null ? palette : SkyPalette.NATURAL;
		SKY_PALETTE = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridSkyPalette = resolved.name().toLowerCase(Locale.ROOT);
		}
	}

	public static void setDynamicWeatherEnabled(boolean enabled) {
		DYNAMIC_WEATHER_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridDynamicWeather = enabled;
		}
	}

	public static void setCloudCoverageBias(float bias) {
		float clamped = Float.isFinite(bias) ? Math.clamp(bias, -0.5f, 0.5f) : 0.0f;
		CLOUD_COVERAGE_BIAS = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridCloudCoverageBias = clamped;
		}
	}

	public static void setSunAngularScale(float scale) {
		float clamped = Float.isFinite(scale) ? Math.clamp(scale, 1.0f, 3.0f) : 1.8f;
		SUN_ANGULAR_SCALE = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridSunAngularScale = clamped;
		}
	}

	public static void setCloudShadowsEnabled(boolean enabled) {
		CLOUD_SHADOWS_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridCloudShadows = enabled;
		}
	}

	public static void setVolumetricRaysIntensity(float intensity) {
		float clamped = Float.isFinite(intensity) ? Math.clamp(intensity, 0.0f, 3.0f) : 1.5f;
		VOLUMETRIC_RAYS_INTENSITY = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridVolumetricRaysIntensity = clamped;
		}
	}

	public static void setAerialPerspectiveScale(float scale) {
		float clamped = Float.isFinite(scale)
			? Math.clamp(scale, AERIAL_PERSPECTIVE_SCALE_MIN, AERIAL_PERSPECTIVE_SCALE_MAX)
			: 44.0f;
		AERIAL_PERSPECTIVE_SCALE = clamped;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridAerialPerspectiveScale = clamped;
		}
	}

	/** @deprecated Reserved no-op flag retained for config/test compatibility. */
	@Deprecated(forRemoval = false)
	public static void setAtmoAsyncCompute(boolean enabled) {
		ATMO_ASYNC_COMPUTE = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridAtmoAsync = enabled;
		}
	}

	public static void setRtPositionFetch(boolean enabled) {
		RT_POSITION_FETCH = enabled;
		RT_POS_FETCH_MODE = enabled ? RtPosFetchMode.ON : RtPosFetchMode.OFF;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtPositionFetch = enabled;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtReinit();
		}
	}

	public static void setRtPosFetchMode(RtPosFetchMode mode) {
		RtPosFetchMode resolved = mode != null ? mode : RtPosFetchMode.AUTO;
		RT_POS_FETCH_MODE = resolved;
		RT_POSITION_FETCH = (resolved != RtPosFetchMode.OFF);
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtPositionFetch = RT_POSITION_FETCH;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtReinit();
		}
	}

	public static void setRtOmmMode(RtOmmMode mode) {
		RtOmmMode resolved = mode != null ? mode : RtOmmMode.AUTO;
		RT_OMM_MODE = resolved;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtOmm = resolved.name().toLowerCase(Locale.ROOT);
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtReinit();
		}
	}

	public static void setRtAsyncBuild(boolean enabled) {
		RT_ASYNC_BUILD = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtAsyncBuild = enabled;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtReinit();
		}
	}

	public static void setRtSpecularEnabled(boolean enabled) {
		RT_SPECULAR_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtSpecular = enabled;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtPipelineReinit();
		}
	}

	public static void setRtSharcEnabled(boolean enabled) {
		RT_SHARC_ENABLED = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridRtSharc = enabled;
		}
		HybridWorldRenderer hwr = HybridWorldRenderer.getInstance();
		if (hwr != null) {
			hwr.scheduleRtPipelineReinit();
		}
	}

	public static void logStartupConfig() {
		if (ENABLED) {
			Initializer.LOGGER.info(
				"[HybridConfig] Hybrid pipeline ENABLED (scale={}, upscaler={}, dlssPreset={}, sharpness={}, debugView={}, jitter={}, shadowRes={}, voxelVolume={}x{}x{}, lightGrid={}x{}x{}, blockFog={}, blockFogCalibration={}, rtMode={}, rtRadius={}, rtPosFetch={}, rtOmm={}, rtAsync={}, rtSpecular={}, rtSharc={}, rtRainPuddles={}, gpuRain={}, rainDensity={}, rainSplashes={}, cloudQuality={}, skyPalette={}, dynamicWeather={}, cloudCoverageBias={}, sunAngularScale={}, cloudShadows={}, volumetricRaysIntensity={}, aerialPerspectiveScale={}, atmoAsync={})",
				String.format(Locale.ROOT, "%.2f", RENDER_SCALE),
				UPSCALER_MODE.name(),
				DLSS_PRESET,
				String.format(Locale.ROOT, "%.2f", SHARPNESS),
				DEBUG_VIEW.name(),
				JITTER_ENABLED,
				SHADOW_RESOLUTION,
				VOXEL_VOLUME_DIM,
				VOXEL_VOLUME_DIM,
				VOXEL_VOLUME_DIM,
				LIGHT_GRID_XZ,
				LIGHT_GRID_Y,
				LIGHT_GRID_XZ,
				BLOCK_FOG_ENABLED,
				String.format(Locale.ROOT, "%.1f", BLOCK_FOG_CALIBRATION),
				RT_MODE.name(),
				RT_RADIUS_CHUNKS,
				RT_POS_FETCH_MODE.name() + "(" + useRtPositionFetch() + ")",
				RT_OMM_MODE.name(),
				RT_ASYNC_BUILD,
				RT_SPECULAR_ENABLED,
				RT_SHARC_ENABLED,
				RT_RAIN_PUDDLES_ENABLED,
				GPU_RAIN_ENABLED,
				String.format(Locale.ROOT, "%.2f", RAIN_DENSITY),
				RAIN_SPLASHES_ENABLED,
				CLOUD_QUALITY.name(),
				SKY_PALETTE.name(),
				DYNAMIC_WEATHER_ENABLED,
				String.format(Locale.ROOT, "%.2f", CLOUD_COVERAGE_BIAS),
				String.format(Locale.ROOT, "%.2f", SUN_ANGULAR_SCALE),
				CLOUD_SHADOWS_ENABLED,
				String.format(Locale.ROOT, "%.2f", VOLUMETRIC_RAYS_INTENSITY),
				String.format(Locale.ROOT, "%.1f", AERIAL_PERSPECTIVE_SCALE),
				ATMO_ASYNC_COMPUTE
			);
		}
	}

	public static int computeRenderWidth(int swapWidth) {
		return computeEvenRenderDim(swapWidth);
	}

	public static int computeRenderHeight(int swapHeight) {
		return computeEvenRenderDim(swapHeight);
	}

	private static int computeEvenRenderDim(int swapDim) {
		int safeSwap = Math.max(2, swapDim);
		int maxEven = safeSwap & ~1;
		int scaled = (int) Math.floor(safeSwap * RENDER_SCALE);
		int rounded = (scaled + 1) & ~1;
		return Math.clamp(rounded, 2, maxEven);
	}

	private static int parseBurstCount(String spec) {
		if (spec == null || spec.isBlank()) {
			return 0;
		}
		int sep = spec.indexOf(':');
		if (sep <= 0) {
			return 0;
		}
		try {
			return Math.clamp(
				Integer.parseInt(spec.substring(0, sep).trim()),
				1,
				16
			);
		} catch (NumberFormatException e) {
			return 0;
		}
	}

	private static String parseBurstPrefix(String spec) {
		if (spec == null || spec.isBlank()) {
			return "";
		}
		int sep = spec.indexOf(':');
		return sep >= 0 && sep + 1 < spec.length()
			? spec.substring(sep + 1).trim()
			: "";
	}

	private static float parseOptionalFloat(String raw) {
		if (raw == null || raw.isBlank()) {
			return Float.NaN;
		}
		try {
			return Float.parseFloat(raw.trim());
		} catch (NumberFormatException e) {
			return Float.NaN;
		}
	}

	private static String resolveString(
		String key,
		String cfgValue,
		String fallback
	) {
		String raw = System.getProperty(key);
		if (raw != null && !raw.isBlank()) {
			return raw.trim();
		}
		if (cfgValue != null && !cfgValue.isBlank()) {
			return cfgValue.trim();
		}
		return fallback;
	}

	private static float parseScale(String key, float cfgValue) {
		String raw = System.getProperty(key);
		if (raw == null || raw.isBlank()) {
			return Float.isFinite(cfgValue)
				? Math.max(0.25f, Math.min(1.0f, cfgValue))
				: 0.5f;
		}
		try {
			float scale = Float.parseFloat(raw.trim());
			if (!Float.isFinite(scale)) {
				Initializer.LOGGER.warn(
					"[HybridConfig] Invalid non-finite scale '{}'; using default 0.5",
					raw
				);
				return 0.5f;
			}
			return Math.max(0.25f, Math.min(1.0f, scale));
		} catch (NumberFormatException ignored) {
			Initializer.LOGGER.warn(
				"[HybridConfig] Invalid scale '{}'; using default 0.5",
				raw
			);
			return 0.5f;
		}
	}

	private static boolean parseJitterEnabled(Config cfg) {
		if (System.getProperty("vulkanmod.hybrid.jitter") != null) {
			return Boolean.getBoolean("vulkanmod.hybrid.jitter");
		}
		return cfg == null || cfg.hybridJitter;
	}

	private static boolean isShadowResolutionAuto(Config cfg) {
		String raw = System.getProperty("vulkanmod.hybrid.shadowResolution");
		if (raw != null && !raw.isBlank()) {
			try {
				return Integer.parseInt(raw.trim()) <= AUTO_SHADOW_RESOLUTION;
			} catch (NumberFormatException ignored) {
				// Fall through to JSON config
			}
		}
		return cfg == null || cfg.hybridShadowResolution <= AUTO_SHADOW_RESOLUTION;
	}

	/**
	 * Resolves the near-CSM resolution: CLI {@code -Dvulkanmod.hybrid.shadowResolution} wins, then an
	 * explicit (non-zero) JSON value; otherwise ({@code 0} = auto) the default is
	 * {@value #RT_DEFAULT_SHADOW_RESOLUTION} when hardware RT shadows are supported and active, and
	 * {@value #LEGACY_DEFAULT_SHADOW_RESOLUTION} with {@code RT_MODE == OFF} or on non-RT GPUs.
	 */
	static int parseShadowResolution(Config cfg, RtMode rtMode) {
		return parseShadowResolution(cfg, rtMode, DeviceManager.rayQuerySupported);
	}

	static int parseShadowResolution(Config cfg, RtMode rtMode, boolean rayQuerySupported) {
		String raw = System.getProperty("vulkanmod.hybrid.shadowResolution");
		int res = defaultShadowResolution(rtMode, rayQuerySupported);
		if (cfg != null && cfg.hybridShadowResolution > AUTO_SHADOW_RESOLUTION) {
			res = cfg.hybridShadowResolution;
		}
		if (raw != null && !raw.isBlank()) {
			try {
				int parsed = Integer.parseInt(raw.trim());
				res = (parsed <= AUTO_SHADOW_RESOLUTION)
					? defaultShadowResolution(rtMode, rayQuerySupported)
					: parsed;
			} catch (NumberFormatException ignored) {
				Initializer.LOGGER.warn(
					"[HybridConfig] Invalid shadowResolution '{}'; using {}",
					raw,
					res
				);
			}
		}
		return Math.clamp(res, 1024, 8192);
	}

	public static int defaultShadowResolution(RtMode rtMode) {
		return defaultShadowResolution(rtMode, DeviceManager.rayQuerySupported);
	}

	public static int defaultShadowResolution(RtMode rtMode, boolean rayQuerySupported) {
		return (!rayQuerySupported || rtMode == null || rtMode == RtMode.OFF)
			? LEGACY_DEFAULT_SHADOW_RESOLUTION
			: RT_DEFAULT_SHADOW_RESOLUTION;
	}

	/**
	 * Resolves the effective near-CSM resolution after {@link DeviceManager#rayQuerySupported} has
	 * been initialized, updating {@link #SHADOW_RESOLUTION} when Auto mode is active.
	 */
	public static int resolveEffectiveShadowResolution() {
		if (SHADOW_RESOLUTION_AUTO) {
			int autoRes = defaultShadowResolution(RT_MODE);
			SHADOW_RESOLUTION = autoRes;
			return autoRes;
		}
		return SHADOW_RESOLUTION;
	}

	public static void setScenicTonemap(boolean enabled) {
		SCENIC_TONEMAP = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridScenicTonemap = enabled;
		}
	}

	public static void setPhysicalCelestialScale(boolean enabled) {
		PHYSICAL_CELESTIAL_SCALE = enabled;
		if (Initializer.CONFIG != null) {
			Initializer.CONFIG.hybridPhysicalCelestialScale = enabled;
		}
	}

	private static int parseIntClamped(
		String key,
		int cfgValue,
		int fallback,
		int minVal,
		int maxVal
	) {
		String raw = System.getProperty(key);
		int value = cfgValue;
		if (raw != null && !raw.isBlank()) {
			try {
				value = Integer.parseInt(raw.trim());
			} catch (NumberFormatException ignored) {
				Initializer.LOGGER.warn(
					"[HybridConfig] Invalid integer '{}' for {}; using {}",
					raw,
					key,
					fallback
				);
				value = fallback;
			}
		}
		return Math.clamp(value, minVal, maxVal);
	}

	private static RtPosFetchMode parseRtPosFetchMode(Config cfg) {
		String raw = System.getProperty("vulkanmod.hybrid.rtPosFetch");
		if (raw != null && !raw.isBlank()) {
			return RtPosFetchMode.parse(raw);
		}
		String legacyRaw = System.getProperty("vulkanmod.hybrid.rtPositionFetch");
		if (legacyRaw != null && !legacyRaw.isBlank()) {
			return RtPosFetchMode.parse(legacyRaw);
		}
		if (cfg != null && !cfg.hybridRtPositionFetch) {
			return RtPosFetchMode.OFF;
		}
		return RtPosFetchMode.AUTO;
	}

	private static boolean parseBooleanProperty(String key, boolean fallback) {
		String raw = System.getProperty(key);
		if (raw == null || raw.isBlank()) {
			return fallback;
		}
		return switch (raw.trim().toLowerCase(Locale.ROOT)) {
			case "true", "1", "yes", "on" -> true;
			case "false", "0", "no", "off" -> false;
			default -> fallback;
		};
	}

	private static float parseFloatProperty(
		String key,
		float cfgValue,
		float fallback,
		float minVal,
		float maxVal
	) {
		String raw = System.getProperty(key);
		if (raw == null || raw.isBlank()) {
			float base = Float.isFinite(cfgValue) ? cfgValue : fallback;
			return Math.max(minVal, Math.min(maxVal, base));
		}
		return parseFloatClamped(raw, fallback, minVal, maxVal);
	}

	private static float parseFloatClamped(
		String raw,
		float fallback,
		float minVal,
		float maxVal
	) {
		if (raw == null || raw.isBlank()) {
			return fallback;
		}
		try {
			float value = Float.parseFloat(raw.trim());
			if (!Float.isFinite(value)) {
				Initializer.LOGGER.warn(
					"[HybridConfig] Invalid non-finite float '{}'; using default {}",
					raw,
					fallback
				);
				return fallback;
			}
			return Math.max(minVal, Math.min(maxVal, value));
		} catch (NumberFormatException ignored) {
			Initializer.LOGGER.warn(
				"[HybridConfig] Invalid float '{}'; using default {}",
				raw,
				fallback
			);
			return fallback;
		}
	}

	private static int parseWindowDim(String spec, int index) {
		if (spec == null || spec.isBlank()) {
			return 0;
		}
		String[] parts = spec.trim().toLowerCase(Locale.ROOT).split("x");
		if (parts.length != 2 || index < 0 || index > 1) {
			return 0;
		}
		try {
			return Math.max(0, Integer.parseInt(parts[index].trim()));
		} catch (NumberFormatException ignored) {
			return 0;
		}
	}
}
