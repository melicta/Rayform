package net.vulkanmod.vulkan.hybrid;

import net.vulkanmod.render.profiling.hud.FrameMetricsRing;
import net.vulkanmod.render.profiling.hud.MetricsSnapshot;
import net.vulkanmod.vulkan.GpuPassProfiler;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.lang.reflect.Method;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GpuPassProfilerMathTest {

    @Test
    void maskFor36And64BitsMatchesExpectedBitWidths() {
        long mask36 = GpuPassProfiler.timestampValidMask(36);
        assertEquals(0x0000_000F_FFFF_FFFFL, mask36);

        long mask64 = GpuPassProfiler.timestampValidMask(64);
        assertEquals(-1L, mask64);
    }

    @Test
    void deltaHandlesNormalAndWrapAroundFor36BitMask() {
        long mask36 = GpuPassProfiler.timestampValidMask(36);

        // Normal forward delta
        assertEquals(250_000L, GpuPassProfiler.computeTimestampDelta(1_000L, 251_000L, mask36));

        // Wrap across the 36-bit boundary: (2^36 - 10) -> 15 == 25 ticks
        long startNearMax = mask36 - 9L;
        long endAfterWrap = 15L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(startNearMax, endAfterWrap, mask36));

        // Dirty upper bits beyond bit 35 must be masked out cleanly
        long dirtyStart = startNearMax | 0xFFFF_FFF0_0000_0000L;
        long dirtyEnd = endAfterWrap | 0x1234_5670_0000_0000L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(dirtyStart, dirtyEnd, mask36));

        // Identical timestamps produce zero
        assertEquals(0L, GpuPassProfiler.computeTimestampDelta(startNearMax, startNearMax, mask36));
    }

    @Test
    void deltaHandlesNormalAndWrapAroundFor64BitMask() {
        long mask64 = GpuPassProfiler.timestampValidMask(64);

        // Normal forward delta
        assertEquals(500_000L, GpuPassProfiler.computeTimestampDelta(10_000L, 510_000L, mask64));

        // Wrap across unsigned 64-bit boundary: 0xFFFFFFFFFFFFFFF6 -> 15 == 25 ticks
        long startNearUnsignedMax = -10L;
        long endAfterUnsignedWrap = 15L;
        assertEquals(25L, GpuPassProfiler.computeTimestampDelta(startNearUnsignedMax, endAfterUnsignedWrap, mask64));

        // Cross signed Long.MAX_VALUE -> Long.MIN_VALUE boundary: 10 ticks
        assertEquals(10L, GpuPassProfiler.computeTimestampDelta(Long.MAX_VALUE - 5L, Long.MIN_VALUE + 4L, mask64));

        // Identical timestamps produce zero
        assertEquals(0L, GpuPassProfiler.computeTimestampDelta(Long.MAX_VALUE, Long.MAX_VALUE, mask64));
    }

    @Test
    void passEnumFits32BitMaskAndContainsOverlapPasses() {
        GpuPassProfiler.Pass[] passes = GpuPassProfiler.Pass.values();
        assertTrue(passes.length <= 32, "Pass count must fit in 32-bit query masks");
        assertEquals(25, passes.length);
        assertEquals(GpuPassProfiler.Pass.RT_AS_BUILD.ordinal() + 1, GpuPassProfiler.Pass.TLAS_BUILD.ordinal());
        assertEquals(GpuPassProfiler.Pass.DIRECT_LIGHT.ordinal() + 1, GpuPassProfiler.Pass.WINDOW_A.ordinal());
        assertEquals(GpuPassProfiler.Pass.WINDOW_A.ordinal() + 1, GpuPassProfiler.Pass.WINDOW_B.ordinal());
        assertEquals(GpuPassProfiler.Pass.WINDOW_B.ordinal() + 1, GpuPassProfiler.Pass.SIGMA_SUN.ordinal());
        assertEquals(FrameMetricsRing.GpuPassGroup.DIRECT_ATMO,
                MetricsSnapshot.groupForPass(GpuPassProfiler.Pass.SIGMA_SUN));
        assertEquals("SIGMA Sun", MetricsSnapshot.displayNameForPass(GpuPassProfiler.Pass.SIGMA_SUN));
        assertEquals(FrameMetricsRing.GpuPassGroup.GEOMETRY,
                MetricsSnapshot.groupForPass(GpuPassProfiler.Pass.FORWARD_ENTITY));
        assertEquals(FrameMetricsRing.GpuPassGroup.GEOMETRY,
                MetricsSnapshot.groupForPass(GpuPassProfiler.Pass.HAND_PASS));
        assertEquals("Fwd Entity", MetricsSnapshot.displayNameForPass(GpuPassProfiler.Pass.FORWARD_ENTITY));
        assertEquals("Hand Pass", MetricsSnapshot.displayNameForPass(GpuPassProfiler.Pass.HAND_PASS));
    }

    @Test
    void isPassFreshTracksRollingWindowAndResetRollingStatsClearsAverages() throws Exception {
        GpuPassProfiler profiler = new GpuPassProfiler();

        // Initially empty and not fresh
        assertFalse(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));
        assertEquals(0.0, profiler.getAverageMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);
        assertEquals(0.0, profiler.getLastSampleMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);

        Method recordSample = GpuPassProfiler.class.getDeclaredMethod("recordSample", int.class, double.class, long.class);
        recordSample.setAccessible(true);
        Field completedFramesField = GpuPassProfiler.class.getDeclaredField("completedFrames");
        completedFramesField.setAccessible(true);

        int directIdx = GpuPassProfiler.Pass.DIRECT_LIGHT.ordinal();
        recordSample.invoke(profiler, directIdx, 2.5, 10L);
        recordSample.invoke(profiler, directIdx, 3.5, 11L);
        completedFramesField.setLong(profiler, 11L);

        assertEquals(3.0, profiler.getAverageMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);
        assertEquals(3.5, profiler.getLastSampleMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);
        assertTrue(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));
        assertFalse(profiler.isPassFresh(GpuPassProfiler.Pass.SHADOW_MAP));

        // Exactly at ROLLING_WINDOW frames elapsed -> still fresh
        completedFramesField.setLong(profiler, 11L + GpuPassProfiler.ROLLING_WINDOW);
        assertTrue(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));

        // Past ROLLING_WINDOW -> stale
        completedFramesField.setLong(profiler, 11L + GpuPassProfiler.ROLLING_WINDOW + 1L);
        assertFalse(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));

        // Reset clears stale averages, last samples, and summary cleanly
        completedFramesField.setLong(profiler, 11L);
        assertTrue(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));
        profiler.resetRollingStats();

        assertFalse(profiler.isPassFresh(GpuPassProfiler.Pass.DIRECT_LIGHT));
        assertEquals(0.0, profiler.getAverageMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);
        assertEquals(0.0, profiler.getLastSampleMs(GpuPassProfiler.Pass.DIRECT_LIGHT), 1e-6);
        assertEquals(0.0, profiler.getLastWallMs(), 1e-6);
        assertEquals("", profiler.getSummary());
    }
}
