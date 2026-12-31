package net.vulkanmod.config;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonElement;
import com.google.gson.JsonParser;
import net.vulkanmod.config.video.VideoModeSet;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.lang.reflect.Modifier;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Config {
    private static final int CURRENT_CONFIG_VERSION = 1;
    public int configVersion = CURRENT_CONFIG_VERSION;

    public VideoModeSet.VideoMode videoMode = VideoModeSet.getDummy().getVideoMode();
    public int windowMode = 0;

    public int advCulling = 2;
    public boolean indirectDraw = true;

    public boolean uniqueOpaqueLayer = true;
    public boolean entityCulling = true;
    public int device = -1;
    public boolean useWayland = false;

    public int ambientOcclusion = 1;
    public int frameQueueSize = 2;
    public int builderThreads = 0;

    public boolean backFaceCulling = true;
    public boolean textureAnimations = true;

    public boolean hybridEnabled = true;
    public float hybridRenderScale = 0.5f;
    public String hybridUpscaler = "fsr3";
    public String hybridDlssPreset = "auto";
    public String hybridDlssPluginPath = "";
    public String hybridDlssLibDir = "";
    public float hybridSharpness = 0.2f;
    public boolean hybridJitter = true;
    /** Near-CSM resolution; {@code 0} = auto (2048 with RT shadows, 4096 with RT off). Any other value is an explicit override. */
    public int hybridShadowResolution = 0;
    public boolean hybridBlockFog = true;
    public float hybridBlockFogCalibration = 40.0f;
    public String hybridDebugView = "LIT";
    public String hybridRtMode = "hybrid";
    public int hybridRtRadius = 12;
    public boolean hybridFarShadowsInRt = false;
    public boolean hybridRtPositionFetch = true;
    public String hybridRtOmm = "auto";
    public boolean hybridRtAsyncBuild = true;
    public boolean hybridRtSpecular = true;
    public boolean hybridRtSharc = true;
    public boolean hybridRtRainPuddles = true;
    public boolean hybridGpuRain = true;
    public float hybridRainDensity = 1.0f;
    public String hybridCloudQuality = "balanced";
    public String hybridSkyPalette = "natural";
    public boolean hybridDynamicWeather = true;
    public float hybridCloudCoverageBias = 0.0f;
    public float hybridSunAngularScale = 1.8f;
    public boolean hybridCloudShadows = true;
    public float hybridVolumetricRaysIntensity = 1.5f;
    public float hybridAerialPerspectiveScale = 44.0f;
    public boolean hybridAtmoAsync = false;
    /** Opt-in artistic scenic tonemap; {@code false} = pure physical AgX. */
    public boolean hybridScenicTonemap = false;
    /** {@code true} = physical Sun/Moon angular size; {@code false} = legacy enlarged Minecraft discs. */
    public boolean hybridPhysicalCelestialScale = true;

    public String perfHudMode = "OFF";
    public String perfHudCorner = "TOP_LEFT";
    public int perfHudOpacity = 75;
    public int perfHudScale = 85;
    public int perfHudRefreshMs = 200;
    public boolean perfHudShowInF3 = false;

    public void write() {
        if (CONFIG_PATH == null) {
            return;
        }
        Path parent = CONFIG_PATH.getParent();
        if (parent != null && !Files.exists(parent)) {
            try {
                Files.createDirectories(parent);
            } catch (IOException e) {
                e.printStackTrace();
            }
        }

        try (BufferedWriter writer = Files.newBufferedWriter(CONFIG_PATH, StandardCharsets.UTF_8)) {
            writer.write(GSON.toJson(this));
            writer.newLine();
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    private static Path CONFIG_PATH;

    private static final Gson GSON = new GsonBuilder()
            .setPrettyPrinting()
            .excludeFieldsWithModifiers(Modifier.PRIVATE)
            .create();

    public static Config load(Path path) {
        Config config;
        Config.CONFIG_PATH = path;

        if (Files.exists(path)) {
            boolean migrated = false;
            try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
                JsonElement root = JsonParser.parseReader(reader);
                if (root != null && root.isJsonObject()) {
                    boolean hasConfigVersion = root.getAsJsonObject().has("configVersion");
                    config = GSON.fromJson(root, Config.class);
                    if (config != null && !hasConfigVersion) {
                        config.configVersion = 0;
                    }
                } else {
                    config = null;
                }
            } catch (IOException exception) {
                throw new RuntimeException(exception.getMessage());
            }
            if (config == null) {
                config = new Config();
            } else if (config.configVersion < CURRENT_CONFIG_VERSION) {
                if (config.hybridShadowResolution == 4096) {
                    config.hybridShadowResolution = 0;
                }
                config.configVersion = CURRENT_CONFIG_VERSION;
                migrated = true;
            }
            if (migrated) {
                config.write();
            }
        }
        else {
            config = new Config();
            config.write();
        }

        return config;
    }
}
