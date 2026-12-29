package net.vulkanmod.vulkan.hybrid;

import net.minecraft.SharedConstants;
import net.minecraft.core.HolderSet;
import net.minecraft.server.Bootstrap;
import net.minecraft.tags.BlockTags;
import net.minecraft.util.valueproviders.ConstantInt;
import net.minecraft.world.attribute.EnvironmentAttributeMap;
import net.minecraft.world.level.dimension.DimensionType;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class EnvironmentStateTest {

    @BeforeAll
    static void bootstrapRegistries() {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
    }

    private static DimensionType makeDimensionType(
            boolean hasSkyLight,
            boolean hasCeiling,
            DimensionType.Skybox skybox,
            DimensionType.CardinalLightType cardinalLightType
    ) {
        return new DimensionType(
                false,
                hasSkyLight,
                hasCeiling,
                1.0,
                -64,
                384,
                384,
                BlockTags.INFINIBURN_OVERWORLD,
                0.0f,
                new DimensionType.MonsterSettings(ConstantInt.ZERO, 0),
                skybox,
                cardinalLightType,
                EnvironmentAttributeMap.EMPTY,
                HolderSet.empty()
        );
    }

    @Test
    void classifyDimensionTypeHandlesVanillaOverworldNetherAndEndSkylightTrap() {
        DimensionType overworld = makeDimensionType(
                true, false, DimensionType.Skybox.OVERWORLD, DimensionType.CardinalLightType.DEFAULT
        );
        assertEquals(EnvironmentState.DIM_OVERWORLD, EnvironmentState.classifyDimensionType(overworld));

        DimensionType nether = makeDimensionType(
                false, true, DimensionType.Skybox.NONE, DimensionType.CardinalLightType.NETHER
        );
        assertEquals(EnvironmentState.DIM_NETHER, EnvironmentState.classifyDimensionType(nether));

        // MC 1.21.11 sets has_skylight=true on minecraft:the_end; must still classify as DIM_END.
        DimensionType endWithSkylightTrap = makeDimensionType(
                true, false, DimensionType.Skybox.END, DimensionType.CardinalLightType.DEFAULT
        );
        assertEquals(EnvironmentState.DIM_END, EnvironmentState.classifyDimensionType(endWithSkylightTrap));
    }

    @Test
    void classifyDimensionTypeHandlesModdedCaveSpaceAndVoidDimensions() {
        // Modded subterranean/cave dimension with hasCeiling=true (even if hasSkyLight=true & OVERWORLD skybox)
        DimensionType moddedCave = makeDimensionType(
                true, true, DimensionType.Skybox.OVERWORLD, DimensionType.CardinalLightType.DEFAULT
        );
        assertEquals(EnvironmentState.DIM_NETHER, EnvironmentState.classifyDimensionType(moddedCave));

        // Modded Nether-style cardinal lighting without ceiling
        DimensionType moddedNetherLight = makeDimensionType(
                true, false, DimensionType.Skybox.OVERWORLD, DimensionType.CardinalLightType.NETHER
        );
        assertEquals(EnvironmentState.DIM_NETHER, EnvironmentState.classifyDimensionType(moddedNetherLight));

        // Modded space/void dimension with Skybox.NONE (must not get Earth Rayleigh sky/clouds)
        DimensionType moddedSpace = makeDimensionType(
                true, false, DimensionType.Skybox.NONE, DimensionType.CardinalLightType.DEFAULT
        );
        assertEquals(EnvironmentState.DIM_END, EnvironmentState.classifyDimensionType(moddedSpace));

        // Modded skylightless dimension (!hasSkyLight)
        DimensionType moddedDarkVoid = makeDimensionType(
                false, false, DimensionType.Skybox.OVERWORLD, DimensionType.CardinalLightType.DEFAULT
        );
        assertEquals(EnvironmentState.DIM_END, EnvironmentState.classifyDimensionType(moddedDarkVoid));

        // Null fallback defaults safely to Overworld
        assertEquals(EnvironmentState.DIM_OVERWORLD, EnvironmentState.classifyDimensionType(null));
    }

    @Test
    void readEnvFogColorProvidesSafeFallbackWhenShaderFogBufferUnavailable() {
        float[] rgb = new float[3];

        EnvironmentState.readEnvFogColor(EnvironmentState.DIM_OVERWORLD, rgb);
        assertEquals(0.0f, rgb[0], 1e-6f);
        assertEquals(0.0f, rgb[1], 1e-6f);
        assertEquals(0.0f, rgb[2], 1e-6f);

        EnvironmentState.readEnvFogColor(EnvironmentState.DIM_NETHER, rgb);
        assertEquals(0.24f, rgb[0], 1e-6f);
        assertEquals(0.055f, rgb[1], 1e-6f);
        assertEquals(0.04f, rgb[2], 1e-6f);

        EnvironmentState.readEnvFogColor(EnvironmentState.DIM_END, rgb);
        assertEquals(0.09f, rgb[0], 1e-6f);
        assertEquals(0.07f, rgb[1], 1e-6f);
        assertEquals(0.13f, rgb[2], 1e-6f);
    }
}
