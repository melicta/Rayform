package net.vulkanmod.vulkan.hybrid;

import net.minecraft.world.entity.AreaEffectCloud;
import net.minecraft.world.entity.Display;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.ExperienceOrb;
import net.minecraft.world.entity.animal.allay.Allay;
import net.minecraft.world.entity.animal.chicken.Chicken;
import net.minecraft.world.entity.animal.cow.AbstractCow;
import net.minecraft.world.entity.animal.cow.MushroomCow;
import net.minecraft.world.entity.animal.golem.IronGolem;
import net.minecraft.world.entity.animal.pig.Pig;
import net.minecraft.world.entity.animal.sheep.Sheep;
import net.minecraft.world.entity.animal.squid.GlowSquid;
import net.minecraft.world.entity.animal.squid.Squid;
import net.minecraft.world.entity.boss.enderdragon.EndCrystal;
import net.minecraft.world.entity.decoration.ArmorStand;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.entity.monster.Blaze;
import net.minecraft.world.entity.monster.Creeper;
import net.minecraft.world.entity.monster.EnderMan;
import net.minecraft.world.entity.monster.MagmaCube;
import net.minecraft.world.entity.monster.Slime;
import net.minecraft.world.entity.monster.Vex;
import net.minecraft.world.entity.monster.skeleton.AbstractSkeleton;
import net.minecraft.world.entity.monster.spider.Spider;
import net.minecraft.world.entity.monster.zombie.Zombie;
import net.minecraft.world.entity.npc.villager.AbstractVillager;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.vehicle.boat.AbstractBoat;
import net.minecraft.world.entity.vehicle.minecart.AbstractMinecart;
import net.minecraft.world.item.DyeColor;

/**
 * Zero-allocation single source of truth for entity visual & spatial-matching traits shared across
 * {@link MovingEntityTracker}, {@link ModelPartMotionTracker}, {@link EntityPartProxyCollector},
 * and {@link DynamicEntityLightManager} ({@code ARCH-09}).
 *
 * <p>Combines vanilla entity classifications with automatic runtime detection of modded emissive
 * entities recorded via {@link DynamicEntityLightManager#recordRenderedEmissiveEntityOrBe}.</p>
 */
public final class EntityVisualTraits {

    public static final int DEFAULT_ENTITY_RGB = 0x9E8B7A;

    // Squid/GlowSquid tentacles (18/16 = 1.125 m long, offset -1.2 m from pivot) sweep up to ~1.76 m
    // outside their 0.8^3 AABB across all body pitch orientations (upright, horizontal, flopping).
    public static final double SQUID_MATCH_PAD_XZ = 1.65;
    public static final double SQUID_MATCH_PAD_Y_MIN = 1.45;
    public static final double SQUID_MATCH_PAD_Y_MAX = 1.45;

    private EntityVisualTraits() {
    }

    /**
     * Common entity exclusion check shared by motion trackers and RT proxy collectors.
     */
    public static boolean isExcludedFromTracking(Entity entity, boolean firstPerson, Entity cameraEntity) {
        return entity == null
                || entity.isRemoved()
                || entity.isSpectator()
                || entity instanceof ExperienceOrb
                || entity instanceof AreaEffectCloud
                || entity instanceof Display
                || (firstPerson && entity == cameraEntity);
    }

    /**
     * Returns {@code true} if {@code entity} should be treated as self-illuminated (skipping shadow
     * darkening and emitting in {@code gEmissive} / RT proxies). Automatically includes modded
     * glowing entities detected by {@link DynamicEntityLightManager}.
     */
    public static boolean isSelfLit(Entity entity) {
        if (entity == null) {
            return false;
        }
        if (entity.displayFireAnimation()) {
            return true;
        }
        if (entity instanceof GlowSquid glowSquid) {
            return DynamicEntityLightManager.evalGlowSquidGlowFactor(glowSquid.getDarkTicksRemaining()) > 0.0f;
        }
        if (entity instanceof Blaze
                || entity instanceof MagmaCube
                || entity instanceof Allay
                || entity instanceof Vex
                || entity instanceof EndCrystal) {
            return true;
        }
        return DynamicEntityLightManager.isAutoEmissiveEntity(entity.getId());
    }

    /**
     * Returns {@code true} if {@code entity}'s entire body glows strongly enough that an opaque
     * dark AO capsule underneath it would create an unnatural dark ring beneath its own glow.
     */
    public static boolean skipsDarkAoCapsule(Entity entity) {
        if (entity == null) {
            return false;
        }
        if (entity instanceof Blaze
                || entity instanceof MagmaCube
                || entity instanceof Allay
                || entity instanceof Vex) {
            return true;
        }
        if (entity instanceof GlowSquid glowSquid) {
            return DynamicEntityLightManager.evalGlowSquidGlowFactor(glowSquid.getDarkTicksRemaining()) >= 0.95f;
        }
        return DynamicEntityLightManager.isAutoEmissiveEntity(entity.getId());
    }

    /**
     * Returns {@code true} for metallic entities receiving {@code MAT_ENTITY_METAL} specular reflections.
     */
    public static boolean isMetallic(Entity entity) {
        return entity instanceof IronGolem
                || entity instanceof AbstractMinecart
                || entity instanceof ArmorStand;
    }

    /**
     * Returns {@code true} for RT entity OBB proxies that should set the glossy reflection bit.
     */
    public static boolean isGlossyProxy(Entity entity) {
        return isMetallic(entity)
                || entity instanceof EndCrystal
                || entity instanceof ItemEntity;
    }

    /**
     * Returns {@code true} for translucent gel entities (Slimes, excluding MagmaCube which subclasses Slime).
     */
    public static boolean isTranslucentGel(Entity entity) {
        return entity instanceof Slime && !(entity instanceof MagmaCube);
    }

    /**
     * Writes zero-allocation AABB match padding {@code [padXZ, padYMin, padYMax]} into {@code outPad3}
     * (length &gt;= 3), automatically widening for Squid/GlowSquid tentacle sweep.
     */
    public static void getMatchPadding(
            Entity entity,
            double defaultPadXZ,
            double defaultPadYMin,
            double defaultPadYMax,
            double[] outPad3
    ) {
        if (entity instanceof Squid) {
            outPad3[0] = SQUID_MATCH_PAD_XZ;
            outPad3[1] = SQUID_MATCH_PAD_Y_MIN;
            outPad3[2] = SQUID_MATCH_PAD_Y_MAX;
        } else {
            outPad3[0] = defaultPadXZ;
            outPad3[1] = defaultPadYMin;
            outPad3[2] = defaultPadYMax;
        }
    }

    public static double getMatchPadXZ(Entity entity, double defaultPadXZ) {
        return (entity instanceof Squid) ? SQUID_MATCH_PAD_XZ : defaultPadXZ;
    }

    public static double getMatchPadYMin(Entity entity, double defaultPadYMin) {
        return (entity instanceof Squid) ? SQUID_MATCH_PAD_Y_MIN : defaultPadYMin;
    }

    public static double getMatchPadYMax(Entity entity, double defaultPadYMax) {
        return (entity instanceof Squid) ? SQUID_MATCH_PAD_Y_MAX : defaultPadYMax;
    }

    /**
     * Resolves the approximate sRGB24 base color for an entity's RT proxy OBBs, falling back to
     * auto-captured emissive color for modded glowing entities when available.
     */
    public static int resolveProxyBaseRgb24(Entity entity) {
        if (entity == null) {
            return DEFAULT_ENTITY_RGB;
        }
        if (entity.displayFireAnimation()) {
            return 0xF58A28;
        }
        if (entity instanceof Blaze) {
            return 0xF2A922;
        } else if (entity instanceof MagmaCube) {
            return 0xB83C12;
        } else if (isTranslucentGel(entity)) {
            return 0x76BE68;
        } else if (entity instanceof GlowSquid) {
            return 0x38D6C4;
        } else if (entity instanceof Allay) {
            return 0x68D8FF;
        } else if (entity instanceof Vex) {
            return 0x8FAEC4;
        } else if (entity instanceof EndCrystal) {
            return 0xE890FF;
        } else if (entity instanceof IronGolem) {
            return 0xC8C4BC;
        } else if (entity instanceof AbstractMinecart) {
            return 0x6E7278;
        } else if (entity instanceof AbstractBoat) {
            return 0x9C784C;
        } else if (entity instanceof Sheep sheep) {
            if (sheep.isSheared()) {
                return 0xD4B094;
            }
            DyeColor dc = sheep.getColor();
            return (dc != null) ? (dc.getTextureDiffuseColor() & 0x00FFFFFF) : 0xE8E8E8;
        } else if (entity instanceof Creeper) {
            return 0x4DA844;
        } else if (entity instanceof Zombie) {
            return 0x527A4E;
        } else if (entity instanceof AbstractSkeleton) {
            return 0xC8C8C4;
        } else if (entity instanceof Spider) {
            return 0x3A3236;
        } else if (entity instanceof EnderMan) {
            return 0x1C1824;
        } else if (entity instanceof Pig) {
            return 0xE49B9B;
        } else if (entity instanceof MushroomCow) {
            return 0x9C2824;
        } else if (entity instanceof AbstractCow) {
            return 0x6B4B36;
        } else if (entity instanceof Chicken) {
            return 0xEAE6DC;
        } else if (entity instanceof AbstractVillager) {
            return 0x966B4E;
        } else if (entity instanceof Player) {
            return 0x5A88A8;
        } else if (entity instanceof ArmorStand) {
            return 0xB08E5C;
        } else if (entity instanceof ItemEntity) {
            return 0xB8A890;
        }
        int autoRgb = DynamicEntityLightManager.getAutoEmissiveEntityRgb24(entity.getId());
        return autoRgb != 0 ? autoRgb : DEFAULT_ENTITY_RGB;
    }

    /**
     * Resolves the 4-bit RT proxy emission level {@code [0..15]} for an entity, automatically
     * propagating modded emissive entities detected via full-bright lightmaps or emissive layers.
     */
    public static int resolveProxyEmit4(Entity entity) {
        if (entity == null) {
            return 0;
        }
        int emit4 = 0;
        if (entity instanceof Blaze) {
            emit4 = 12;
        } else if (entity instanceof MagmaCube) {
            emit4 = 10;
        } else if (entity instanceof GlowSquid glowSquid) {
            emit4 = Math.round(9.0f * DynamicEntityLightManager.evalGlowSquidGlowFactor(glowSquid.getDarkTicksRemaining()));
        } else if (entity instanceof Allay) {
            emit4 = 8;
        } else if (entity instanceof Vex) {
            emit4 = 6;
        } else if (entity instanceof EndCrystal) {
            emit4 = 14;
        } else {
            emit4 = DynamicEntityLightManager.getAutoEmissiveEntityEmit4(entity.getId());
        }
        if (entity.displayFireAnimation()) {
            emit4 = Math.max(emit4, 10);
        }
        return Math.clamp(emit4, 0, 15);
    }
}
