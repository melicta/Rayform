package net.vulkanmod.render.chunk.build.task;

import com.google.common.collect.Queues;
import net.minecraft.util.Mth;
import net.vulkanmod.render.chunk.ChunkArea;
import net.vulkanmod.render.chunk.ChunkAreaManager;
import net.vulkanmod.render.chunk.RenderSection;
import net.vulkanmod.render.chunk.WorldRenderer;
import net.vulkanmod.render.chunk.buffer.DrawBuffers;
import net.vulkanmod.render.chunk.build.UploadBuffer;
import net.vulkanmod.render.chunk.build.thread.BuilderResources;
import net.vulkanmod.render.chunk.build.thread.ThreadBuilderPack;
import net.vulkanmod.render.vertex.TerrainRenderType;
import net.vulkanmod.vulkan.hybrid.VoxelSectionData;
import org.jetbrains.annotations.Nullable;
import org.joml.Vector3d;

import java.util.Queue;

public class TaskDispatcher {
    private static final int MAX_SECTION_UPDATES_PER_FRAME = 32;
    private static final int MAX_SECTION_UPDATES_RAPID_ROTATION = 16;
    private static final long COMBINED_CHUNK_CPU_BUDGET_NS = 3_000_000L; // 3.0 ms combined w/ SectionGraph
    private static final long DEFAULT_SECTION_UPDATE_BUDGET_NS = 2_000_000L; // 2.0 ms
    private static final long RAPID_SECTION_UPDATE_BUDGET_NS = 1_000_000L; // 1.0 ms
    private static final long MIN_SECTION_UPDATE_BUDGET_NS = 800_000L; // 0.8 ms
    private static final long SCHEDULE_SAMPLE_STALE_NS = 20_000_000L;

    private final Queue<CompileResult> compileResults = Queues.newLinkedBlockingDeque();
    public final ThreadBuilderPack fixedBuffers;

    private long lastRebuildScheduleCostNs = 0L;
    private long lastRebuildScheduleStampNs = 0L;
    private boolean lastRapidRotation = false;

    private volatile boolean stopThreads;
    private Thread[] threads;
    private BuilderResources[] resources;
    private volatile int idleThreads;
    private final Queue<ChunkTask> highPriorityTasks = Queues.newConcurrentLinkedQueue();
    private final Queue<ChunkTask> lowPriorityTasks = Queues.newConcurrentLinkedQueue();

    public TaskDispatcher() {
        this.fixedBuffers = new ThreadBuilderPack();

        this.stopThreads = true;
        elevateRenderThreadPriority();
    }

    private static void elevateRenderThreadPriority() {
        Thread current = Thread.currentThread();
        if ("Render thread".equals(current.getName())) {
            int targetPriority = Math.min(Thread.MAX_PRIORITY, Thread.NORM_PRIORITY + 2);
            if (current.getPriority() < targetPriority) {
                try {
                    current.setPriority(targetPriority);
                } catch (SecurityException ignored) {
                }
            }
        }
    }

    private static int autoThreadCount() {
        int cores = Runtime.getRuntime().availableProcessors();
        return Math.min(4, Math.max((cores - 1) / 2, 1));
    }

    public void createThreads() {
        createThreads(autoThreadCount());
    }

    public void createThreads(int n) {
        if (!this.stopThreads) {
            this.stopThreads();
        }

        this.stopThreads = false;

        if (this.resources != null) {
            for (BuilderResources resources : this.resources) {
                resources.free();
            }
        }

        // Auto select thread count (capped at 4 to prevent oversubscription alongside MC Worker-Main + ZGC)
        if (n == 0) {
            n = autoThreadCount();
        }

        this.threads = new Thread[n];
        this.resources = new BuilderResources[n];

        for (int i = 0; i < n; i++) {
            BuilderResources builderResources = new BuilderResources();
            Thread thread = new Thread(() -> runTaskThread(builderResources),
                                       "Builder-" + i);
            thread.setDaemon(true);
            thread.setPriority(Thread.MIN_PRIORITY + 1);

            this.threads[i] = thread;
            this.resources[i] = builderResources;
            thread.start();
        }
    }

    private void runTaskThread(BuilderResources builderResources) {
        while (!this.stopThreads) {
            ChunkTask task = this.pollTask();

            if (task == null)
                synchronized (this) {
                    try {
                        this.idleThreads++;
                        this.wait();
                    } catch (InterruptedException e) {
                        throw new RuntimeException(e);
                    }
                    this.idleThreads--;
                }

            if (task == null)
                continue;

            task.runTask(builderResources);
        }
    }

    public void schedule(ChunkTask chunkTask) {
        if (chunkTask == null)
            return;

        if (chunkTask.highPriority) {
            this.highPriorityTasks.offer(chunkTask);
        }
        else {
            this.lowPriorityTasks.offer(chunkTask);
        }

        synchronized (this) {
            this.notify();
        }
    }

    @Nullable
    private ChunkTask pollTask() {
        ChunkTask task = this.highPriorityTasks.poll();

        if (task == null)
            task = this.lowPriorityTasks.poll();

        return task;
    }

    public void stopThreads() {
        if (this.stopThreads)
            return;

        this.stopThreads = true;

        synchronized (this) {
            this.notifyAll();
        }

        if (this.threads != null) {
            for (Thread thread : this.threads) {
                try {
                    thread.join();
                } catch (InterruptedException e) {
                    throw new RuntimeException(e);
                }
            }
        }

    }

    public void noteRebuildScheduleCostNs(long elapsedNs, boolean rapidRotation) {
        this.lastRebuildScheduleCostNs = Math.max(0L, elapsedNs);
        this.lastRebuildScheduleStampNs = System.nanoTime();
        this.lastRapidRotation = rapidRotation;
    }

    public boolean updateSections() {
        CompileResult result;
        boolean flag = false;
        int uploaded = 0;
        long nowNs = System.nanoTime();
        boolean recentSchedule = this.lastRebuildScheduleStampNs != 0L
                && (nowNs - this.lastRebuildScheduleStampNs) <= SCHEDULE_SAMPLE_STALE_NS;
        long scheduleCostNs = recentSchedule ? this.lastRebuildScheduleCostNs : 0L;
        boolean rapidRotation = recentSchedule && this.lastRapidRotation;
        this.lastRebuildScheduleCostNs = 0L;

        long baseBudget = rapidRotation ? RAPID_SECTION_UPDATE_BUDGET_NS : DEFAULT_SECTION_UPDATE_BUDGET_NS;
        long remainingBudget = COMBINED_CHUNK_CPU_BUDGET_NS - scheduleCostNs;
        long budgetNs = Math.max(MIN_SECTION_UPDATE_BUDGET_NS, Math.min(baseBudget, remainingBudget));
        int maxUploads = rapidRotation ? MAX_SECTION_UPDATES_RAPID_ROTATION : MAX_SECTION_UPDATES_PER_FRAME;
        long deadline = nowNs + budgetNs;
        while (uploaded < maxUploads && (result = this.compileResults.poll()) != null) {
            flag = true;
            uploaded++;
            doSectionUpdate(result);
            if (System.nanoTime() >= deadline) {
                break;
            }
        }

        return flag;
    }

    public void scheduleSectionUpdate(CompileResult compileResult) {
        this.compileResults.add(compileResult);
    }

    private void doSectionUpdate(CompileResult compileResult) {
        RenderSection section = compileResult.renderSection;
        if (section == null || !compileResult.matchesOrigin(section)) {
            compileResult.free();
            return;
        }

        ChunkArea renderArea = section.getChunkArea();
        ChunkAreaManager chunkAreaManager = WorldRenderer.getInstance().getChunkAreaManager();
        if (renderArea == null || chunkAreaManager == null || chunkAreaManager.getChunkArea(renderArea.index) != renderArea) {
            compileResult.free();
            return;
        }

        DrawBuffers drawBuffers = renderArea.getDrawBuffers();
        if (drawBuffers == null) {
            compileResult.free();
            return;
        }

        if (compileResult.fullUpdate) {
            boolean hasColoredGlass = compileResult.voxelSectionData != null
                    && compileResult.voxelSectionData.hasColoredGlass;
            var renderLayers = compileResult.renderedLayers;
            for (TerrainRenderType renderType : TerrainRenderType.VALUES) {
                UploadBuffer uploadBuffer = renderLayers.get(renderType);

                if (uploadBuffer != null) {
                    drawBuffers.upload(section, uploadBuffer, renderType, hasColoredGlass);
                    section.markRtLayerUploaded(renderType);
                }
                else {
                    section.resetDrawParameters(renderType);
                }
            }

            compileResult.updateSection();

            VoxelSectionData vox = compileResult.voxelSectionData;
            if (vox != null && vox.hasDenseData()) {
                Vector3d camPos = WorldRenderer.getCameraPos();
                if (camPos != null) {
                    int dx = Math.abs((section.xOffset >> 4) - (Mth.floor(camPos.x) >> 4));
                    int dy = Math.abs((section.yOffset >> 4) - (Mth.floor(camPos.y) >> 4));
                    int dz = Math.abs((section.zOffset >> 4) - (Mth.floor(camPos.z) >> 4));
                    if (Math.max(dx, Math.max(dy, dz)) > VoxelSectionData.DENSE_VOXEL_EVICT_RADIUS_CHUNKS) {
                        vox.evictDenseData();
                    }
                }
            }
        }
        else {
            UploadBuffer uploadBuffer = compileResult.renderedLayers.get(TerrainRenderType.TRANSLUCENT);
            if (uploadBuffer != null) {
                boolean indexOnly = uploadBuffer.indexOnly;
                drawBuffers.upload(section, uploadBuffer, TerrainRenderType.TRANSLUCENT);
                if (!indexOnly) {
                    section.markRtLayerUploaded(TerrainRenderType.TRANSLUCENT);
                }
            }
        }
    }

    public synchronized boolean isIdle() {
        if (this.stopThreads || this.threads == null) {
            return this.compileResults.isEmpty();
        }
        return this.idleThreads == this.threads.length
                && this.highPriorityTasks.isEmpty()
                && this.lowPriorityTasks.isEmpty()
                && this.compileResults.isEmpty();
    }

    public void clearCompileResults() {
        CompileResult result;
        while ((result = this.compileResults.poll()) != null) {
            result.free();
        }
    }

    public void clearBatchQueue() {
        while (!this.highPriorityTasks.isEmpty()) {
            ChunkTask chunkTask = this.highPriorityTasks.poll();
            if (chunkTask != null) {
                chunkTask.cancel();
            }
        }

        while (!this.lowPriorityTasks.isEmpty()) {
            ChunkTask chunkTask = this.lowPriorityTasks.poll();
            if (chunkTask != null) {
                chunkTask.cancel();
            }
        }

        this.clearCompileResults();
    }

    public String getStats() {
        int taskCount = highPriorityTasks.size() + lowPriorityTasks.size();
        return String.format("iT: %d Ts: %d", this.idleThreads, taskCount);
    }

    public BuilderResources[] getResourcesArray() {
        return resources;
    }
}
