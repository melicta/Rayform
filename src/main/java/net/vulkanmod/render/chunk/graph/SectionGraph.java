package net.vulkanmod.render.chunk.graph;

import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.culling.Frustum;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.util.Mth;
import net.minecraft.util.profiling.ProfilerFiller;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;
import net.vulkanmod.Initializer;
import net.vulkanmod.interfaces.FrustumMixed;
import net.vulkanmod.render.chunk.*;
import net.vulkanmod.render.chunk.build.RenderRegionBuilder;
import net.vulkanmod.render.chunk.build.task.TaskDispatcher;
import net.vulkanmod.render.chunk.frustum.VFrustum;
import net.vulkanmod.render.chunk.util.AreaSetQueue;
import net.vulkanmod.render.chunk.util.ResettableQueue;
import net.vulkanmod.render.profiling.Profiler;
import org.joml.FrustumIntersection;

public class SectionGraph {
    private static final int MAX_REBUILDS_INITIAL_LOAD = 24;
    private static final int MAX_REBUILDS_STATIC = 12;
    private static final int MAX_REBUILDS_MOVING = 8;
    private static final int MAX_REBUILDS_RAPID_ROTATION = 6;
    private static final int MAX_PLAYER_PRIORITY_EXTRA = 4;
    private static final int INITIAL_LOAD_NON_EMPTY_THRESHOLD = 128;
    private static final long MAX_REBUILD_SCHEDULE_INITIAL_NS = 1_500_000L; // 1.50 ms during initial world load / post-TP
    private static final long MAX_REBUILD_SCHEDULE_STATIC_NS = 850_000L;    // 0.85 ms when camera stationary
    private static final long MAX_REBUILD_SCHEDULE_MOVING_NS = 750_000L;    // 0.75 ms when walking/flying (caps 27-container copies)
    private static final long MAX_REBUILD_SCHEDULE_RAPID_NS = 500_000L;     // 0.50 ms during rapid camera pan
    private static final long MAX_PLAYER_PRIORITY_DEADLINE_NS = 1_500_000L; // hard ceiling for player-edit priority
    private static final float RAPID_ROTATION_DEG_PER_FRAME = 3.5f;
    private static final float CAMERA_ROT_MOVING_DEG = 0.35f;
    private static final double CAMERA_POS_MOVING_SQ = 0.0004D; // 0.02 blocks/frame

    Minecraft minecraft;
    private final Level level;

    private final SectionGrid sectionGrid;
    private final ChunkAreaManager chunkAreaManager;
    private final TaskDispatcher taskDispatcher;
    private final ResettableQueue<RenderSection> sectionQueue = new ResettableQueue<>(4096);
    private AreaSetQueue chunkAreaQueue;
    private short lastFrame = 0;
    private double prevCameraX = 0.0D;
    private double prevCameraY = 0.0D;
    private double prevCameraZ = 0.0D;
    private float prevCameraYaw = 0.0f;
    private float prevCameraPitch = 0.0f;
    private boolean hasPrevCameraPose = false;
    private boolean rapidRotationThisFrame = false;
    private boolean cameraMovingThisFrame = false;

    private final ResettableQueue<RenderSection> blockEntitiesSections = new ResettableQueue<>(256);
    private final ResettableQueue<RenderSection> rebuildQueue = new ResettableQueue<>(512);
    private int rebuildQueueCursor = 0;

    private VFrustum frustum;

    public RenderRegionBuilder renderRegionCache;
    int nonEmptyChunks;


    public SectionGraph(Level level, SectionGrid sectionGrid, TaskDispatcher taskDispatcher) {
        this.level = level;
        this.sectionGrid = sectionGrid;
        this.chunkAreaManager = sectionGrid.getChunkAreaManager();
        this.taskDispatcher = taskDispatcher;

        this.chunkAreaQueue = new AreaSetQueue(sectionGrid.getChunkAreaManager().size);
        this.minecraft = Minecraft.getInstance();
        this.renderRegionCache = WorldRenderer.getInstance().renderRegionCache;
    }

    private void updateCameraMotion(Camera camera) {
        Vec3 pos = camera.position();
        float camYaw = camera.yRot();
        float camPitch = camera.xRot();
        if (this.hasPrevCameraPose) {
            float dYaw = Math.abs(Mth.wrapDegrees(camYaw - this.prevCameraYaw));
            float dPitch = Math.abs(camPitch - this.prevCameraPitch);
            float rotDelta = dYaw + dPitch;
            double dx = pos.x - this.prevCameraX;
            double dy = pos.y - this.prevCameraY;
            double dz = pos.z - this.prevCameraZ;
            double moveSq = dx * dx + dy * dy + dz * dz;
            this.rapidRotationThisFrame = rotDelta > RAPID_ROTATION_DEG_PER_FRAME;
            this.cameraMovingThisFrame = this.rapidRotationThisFrame
                    || rotDelta > CAMERA_ROT_MOVING_DEG
                    || moveSq > CAMERA_POS_MOVING_SQ;
        } else {
            this.rapidRotationThisFrame = false;
            this.cameraMovingThisFrame = false;
            this.hasPrevCameraPose = true;
        }
        this.prevCameraX = pos.x;
        this.prevCameraY = pos.y;
        this.prevCameraZ = pos.z;
        this.prevCameraYaw = camYaw;
        this.prevCameraPitch = camPitch;
    }

    public boolean hasPendingRebuilds() {
        return this.rebuildQueueCursor < this.rebuildQueue.size();
    }

    /**
     * Drains remaining queued section rebuilds from the previous full BFS without re-running
     * the full RD=32 frustum + visibility graph traversal.
     */
    public void drainPendingRebuilds(Camera camera) {
        if (this.rebuildQueueCursor >= this.rebuildQueue.size()) {
            return;
        }
        this.updateCameraMotion(camera);
        this.scheduleRebuilds();
    }

    public void update(Camera camera, Frustum frustum, boolean spectator) {
        update(camera, frustum, spectator, true);
    }

    public void update(Camera camera, Frustum frustum, boolean spectator, boolean scheduleRebuildsNow) {
        Profiler profiler = Profiler.getMainProfiler();
        ProfilerFiller mcProfiler = net.minecraft.util.profiling.Profiler.get();

        BlockPos blockpos = camera.blockPosition();
        this.updateCameraMotion(camera);

        mcProfiler.popPush("update");

        boolean flag = this.minecraft.smartCull;
        if (spectator && this.level.getBlockState(blockpos).isSolidRender()) {
            flag = false;
        }

        profiler.push("frustum");
        this.frustum = (((FrustumMixed) (frustum)).customFrustum()).offsetToFullyIncludeCameraCube(8);
        this.sectionGrid.updateFrustumVisibility(this.frustum);
        profiler.pop();

        mcProfiler.push("partial_update");

        this.initUpdate();
        this.initializeQueueForFullUpdate(camera);

        if (flag)
            this.updateRenderChunks();
        else
            this.updateRenderChunksSpectator();

        if (scheduleRebuildsNow) {
            this.scheduleRebuilds();
        } else if (this.taskDispatcher != null) {
            boolean initialLoad = this.nonEmptyChunks < INITIAL_LOAD_NON_EMPTY_THRESHOLD;
            boolean throttle = !initialLoad && (this.rapidRotationThisFrame || this.cameraMovingThisFrame);
            this.taskDispatcher.noteRebuildScheduleCostNs(0L, throttle);
        }

        mcProfiler.pop();
    }

    private void initializeQueueForFullUpdate(Camera camera) {
        Vec3 vec3 = camera.position();
        BlockPos blockpos = camera.blockPosition();
        RenderSection renderSection = this.sectionGrid.getSectionAtBlockPos(blockpos);

        if (renderSection == null) {
            boolean flag = blockpos.getY() > this.level.getMinY();
            int y = flag ? this.level.getMaxY() - 8 : this.level.getMinY() + 8;
            int x = Mth.floor(vec3.x / 16.0D) * 16;
            int z = Mth.floor(vec3.z / 16.0D) * 16;

            int renderDistance = WorldRenderer.getInstance().getRenderDistance();
            int diameter = renderDistance * 2 + 1;
            this.sectionQueue.ensureCapacity(diameter * diameter);

            for (int x1 = -renderDistance; x1 <= renderDistance; ++x1) {
                int bx = x + SectionPos.sectionToBlockCoord(x1, 8);
                for (int z1 = -renderDistance; z1 <= renderDistance; ++z1) {
                    RenderSection renderSection1 = this.sectionGrid.getSectionAtBlockPos(bx, y, z + SectionPos.sectionToBlockCoord(z1, 8));
                    if (renderSection1 != null) {
                        initFirstNode(renderSection1, this.lastFrame);
                        this.sectionQueue.add(renderSection1);
                    }
                }
            }

        } else {
            initFirstNode(renderSection, this.lastFrame);

            this.sectionQueue.add(renderSection);
        }

    }

    private static void initFirstNode(RenderSection renderSection, short frame) {
        renderSection.mainDir = 7;
        renderSection.sourceDirs = (byte) (1 << 7);
        renderSection.directions = (byte) 0xFF;
        renderSection.setLastFrame(frame);
        renderSection.visibility |= initVisibility();
        renderSection.directionChanges = 0;
        renderSection.steps = 0;
    }

    // Init special value used by first graph node
    private static long initVisibility() {
        long vis = 0;
        for (int dir = 0; dir < 6; dir++) {
            vis |= 1L << ((6 << 3) + dir);
            vis |= 1L << ((7 << 3) + dir);
        }

        return vis;
    }

    private void initUpdate() {
        this.resetUpdateQueues();

        this.lastFrame++;
        this.nonEmptyChunks = 0;
    }

    private void resetUpdateQueues() {
        this.chunkAreaQueue.clear();
        this.sectionGrid.getChunkAreaManager().resetQueues();
        this.sectionQueue.clear();
        this.blockEntitiesSections.clear();
        this.rebuildQueue.clear();
        this.rebuildQueueCursor = 0;
    }

    private void updateRenderChunks() {
        final int maxDirectionsChanges = Initializer.CONFIG.advCulling - 1;
        final ResettableQueue<RenderSection> queue = this.sectionQueue;
        final AreaSetQueue areaQueue = this.chunkAreaQueue;
        final ResettableQueue<RenderSection> beSections = this.blockEntitiesSections;
        final ResettableQueue<RenderSection> rebuilds = this.rebuildQueue;

        while (queue.hasNext()) {
            RenderSection renderSection = queue.poll();

            if (renderSection.directionChanges > maxDirectionsChanges)
                continue;

            ChunkArea chunkArea = renderSection.getChunkArea();
            if (notInFrustum(renderSection, chunkArea))
                continue;

            if (!renderSection.isCompletelyEmpty()) {
                chunkArea.sectionQueue.add(renderSection);
                areaQueue.add(chunkArea);
                this.nonEmptyChunks++;
            }

            if (renderSection.containsBlockEntities()) {
                beSections.ensureCapacity(1);
                beSections.add(renderSection);
            }

            if (renderSection.isDirty()) {
                rebuilds.ensureCapacity(1);
                rebuilds.add(renderSection);
            }

            byte dirs = (byte) (renderSection.getVisibilityDirs() & renderSection.getDirections());
            if (dirs != 0) {
                visitAdjacentNodes(renderSection, dirs);
            }
        }
    }

    private void scheduleRebuilds() {
        int size = this.rebuildQueue.size();
        boolean initialLoad = this.nonEmptyChunks < INITIAL_LOAD_NON_EMPTY_THRESHOLD;
        boolean throttle = !initialLoad && (this.rapidRotationThisFrame || this.cameraMovingThisFrame);
        if (this.rebuildQueueCursor >= size) {
            this.rebuildQueue.clear();
            this.rebuildQueueCursor = 0;
            if (this.taskDispatcher != null) {
                this.taskDispatcher.noteRebuildScheduleCostNs(0L, throttle);
            }
            return;
        }

        var cameraPos = WorldRenderer.getCameraPos();
        final int maxRebuilds;
        final long budgetNs;
        if (initialLoad) {
            maxRebuilds = MAX_REBUILDS_INITIAL_LOAD;
            budgetNs = MAX_REBUILD_SCHEDULE_INITIAL_NS;
        } else if (this.rapidRotationThisFrame) {
            maxRebuilds = MAX_REBUILDS_RAPID_ROTATION;
            budgetNs = MAX_REBUILD_SCHEDULE_RAPID_NS;
        } else if (this.cameraMovingThisFrame) {
            maxRebuilds = MAX_REBUILDS_MOVING;
            budgetNs = MAX_REBUILD_SCHEDULE_MOVING_NS;
        } else {
            maxRebuilds = MAX_REBUILDS_STATIC;
            budgetNs = MAX_REBUILD_SCHEDULE_STATIC_NS;
        }

        long startNs = System.nanoTime();
        long deadlineNs = startNs + budgetNs;
        long playerHardDeadlineNs = startNs + Math.max(budgetNs, MAX_PLAYER_PRIORITY_DEADLINE_NS);
        int scheduled = 0;
        int checked = 0;

        while (this.rebuildQueueCursor < size) {
            RenderSection section = this.rebuildQueue.get(this.rebuildQueueCursor);
            boolean playerDirty = section.isDirtyFromPlayer();
            if (!playerDirty) {
                if (scheduled >= maxRebuilds) {
                    break;
                }
                if ((scheduled > 0 || (checked & 15) == 15) && System.nanoTime() >= deadlineNs) {
                    break;
                }
            } else if (scheduled >= maxRebuilds + MAX_PLAYER_PRIORITY_EXTRA
                    || (scheduled > 0 && System.nanoTime() >= playerHardDeadlineNs)) {
                break;
            }

            this.rebuildQueueCursor++;
            checked++;
            if (!section.isDirty()) {
                continue;
            }
            if (section.rebuildChunkAsync(this.taskDispatcher, this.renderRegionCache, cameraPos)) {
                scheduled++;
            }
            section.setNotDirty();
        }

        if (this.rebuildQueueCursor >= size) {
            this.rebuildQueue.clear();
            this.rebuildQueueCursor = 0;
        }

        if (this.taskDispatcher != null) {
            this.taskDispatcher.noteRebuildScheduleCostNs(System.nanoTime() - startNs, throttle);
        }
    }

    private boolean notInFrustum(RenderSection renderSection, ChunkArea chunkArea) {
        byte frustumRes = chunkArea.inFrustum(renderSection.frustumIndex);
        if (frustumRes > FrustumIntersection.INTERSECT) {
            return true;
        } else if (frustumRes == FrustumIntersection.INTERSECT) {
            return !frustum.testFrustum(renderSection.xOffset, renderSection.yOffset, renderSection.zOffset,
                    renderSection.xOffset + 16, renderSection.yOffset + 16, renderSection.zOffset + 16);
        }
        return false;
    }

    private void visitAdjacentNodes(RenderSection renderSection, byte dirs) {
        dirs &= renderSection.adjDirs;
        if (dirs == 0) {
            return;
        }

        final ResettableQueue<RenderSection> queue = this.sectionQueue;
        queue.ensureCapacity(6);

        final short frame = this.lastFrame;
        final boolean notEmpty = !renderSection.isCompletelyEmpty();
        final byte parentSourceDirs = renderSection.sourceDirs;
        final byte parentDirChanges = renderSection.directionChanges;
        final byte nextSteps = (byte) (renderSection.steps + 1);
        final byte parentDirections = renderSection.directions;

        if ((dirs & (1 << GraphDirections.DOWN)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjDown, (byte) GraphDirections.DOWN, (byte) GraphDirections.UP);
        }
        if ((dirs & (1 << GraphDirections.UP)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjUp, (byte) GraphDirections.UP, (byte) GraphDirections.DOWN);
        }
        if ((dirs & (1 << GraphDirections.NORTH)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjNorth, (byte) GraphDirections.NORTH, (byte) GraphDirections.SOUTH);
        }
        if ((dirs & (1 << GraphDirections.SOUTH)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjSouth, (byte) GraphDirections.SOUTH, (byte) GraphDirections.NORTH);
        }
        if ((dirs & (1 << GraphDirections.WEST)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjWest, (byte) GraphDirections.WEST, (byte) GraphDirections.EAST);
        }
        if ((dirs & (1 << GraphDirections.EAST)) != 0) {
            addNode(queue, frame, notEmpty, parentSourceDirs, parentDirChanges, nextSteps, parentDirections,
                    renderSection.adjEast, (byte) GraphDirections.EAST, (byte) GraphDirections.WEST);
        }
    }

    private void updateRenderChunksSpectator() {
        final ResettableQueue<RenderSection> queue = this.sectionQueue;
        final AreaSetQueue areaQueue = this.chunkAreaQueue;
        final ResettableQueue<RenderSection> beSections = this.blockEntitiesSections;
        final ResettableQueue<RenderSection> rebuilds = this.rebuildQueue;

        while (queue.hasNext()) {
            RenderSection renderSection = queue.poll();

            ChunkArea chunkArea = renderSection.getChunkArea();
            if (notInFrustum(renderSection, chunkArea))
                continue;

            if (!renderSection.isCompletelyEmpty()) {
                chunkArea.sectionQueue.add(renderSection);
                areaQueue.add(chunkArea);
                this.nonEmptyChunks++;
            }

            if (renderSection.containsBlockEntities()) {
                beSections.ensureCapacity(1);
                beSections.add(renderSection);
            }

            if (renderSection.isDirty()) {
                rebuilds.ensureCapacity(1);
                rebuilds.add(renderSection);
            }

            byte dirs = (byte) (renderSection.adjDirs & renderSection.getDirections());
            if (dirs != 0) {
                visitAdjacentNodes(renderSection, dirs);
            }
        }
    }

    private static void addNode(ResettableQueue<RenderSection> queue, short frame, boolean parentNotEmpty,
                                byte parentSourceDirs, byte parentDirChanges, byte nextSteps, byte parentDirections,
                                RenderSection relativeSection, byte direction, byte opposite) {
        if (relativeSection.getLastFrame() != frame) {
            if (relativeSection.getChunkArea().inFrustum(relativeSection.frustumIndex) > FrustumIntersection.INTERSECT) {
                return;
            }
            relativeSection.setLastFrame(frame);

            relativeSection.mainDir = direction;
            relativeSection.sourceDirs = (byte) (1 << direction);

            relativeSection.directionChanges = (byte) (nextSteps < 10 ? 0 : 127);
            relativeSection.steps = nextSteps;

            relativeSection.directions = (byte) (parentDirections & ~(1 << opposite));
            queue.add(relativeSection);
        }

        relativeSection.addDir(direction);

        boolean increase = parentNotEmpty && (parentSourceDirs & (1 << direction)) == 0;
        byte dc = increase ? (byte) (parentDirChanges + 1) : parentDirChanges;

        if (dc < relativeSection.directionChanges) {
            relativeSection.directionChanges = dc;
        }
    }

    public AreaSetQueue getChunkAreaQueue() {
        return this.chunkAreaQueue;
    }

    public ResettableQueue<RenderSection> getSectionQueue() {
        return this.sectionQueue;
    }

    public ResettableQueue<RenderSection> getBlockEntitiesSections() {
        return this.blockEntitiesSections;
    }

    public short getLastFrame() {
        return lastFrame;
    }

    public String getStatistics() {
        int totalSections = this.sectionGrid.getSectionCount();
        int sections = this.sectionQueue.size();
        int renderDistance = WorldRenderer.getInstance().getRenderDistance();
        String tasksInfo = this.taskDispatcher == null ? "null" : this.taskDispatcher.getStats();

        return String.format("Chunks: %d(%d)/%d D: %d, %s", this.nonEmptyChunks, sections, totalSections, renderDistance, tasksInfo);
    }
}

