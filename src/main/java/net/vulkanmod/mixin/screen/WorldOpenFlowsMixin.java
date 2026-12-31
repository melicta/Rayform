package net.vulkanmod.mixin.screen;

import net.minecraft.client.gui.screens.worldselection.WorldOpenFlows;
import net.minecraft.server.WorldStem;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.world.level.storage.LevelStorageSource;
import net.minecraft.world.level.storage.LevelSummary;
import net.vulkanmod.Initializer;
import net.vulkanmod.vulkan.hybrid.HybridBenchmarkHelper;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.Redirect;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Bypasses interactive backup, experimental, and low-disk-space confirmation screens strictly
 * while an automated benchmark world load is in progress ({@link HybridBenchmarkHelper#isAutoLoadInProgress()}).
 * Normal manual player world loads are unaffected.
 */
@Mixin(WorldOpenFlows.class)
public class WorldOpenFlowsMixin {

    @Inject(method = "createWorldAccess", at = @At("RETURN"))
    private void vulkanmod$clearAutoLoadOnNullAccess(
            String levelName,
            CallbackInfoReturnable<LevelStorageSource.LevelStorageAccess> cir
    ) {
        if (HybridBenchmarkHelper.isAutoLoadInProgress() && cir.getReturnValue() == null) {
            HybridBenchmarkHelper.setAutoLoadInProgress(false);
        }
    }

    @Redirect(
            method = "openWorldCheckVersionCompatibility",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/world/level/storage/LevelSummary$BackupStatus;shouldBackup()Z"
            )
    )
    private boolean vulkanmod$skipVersionBackupPrompt(LevelSummary.BackupStatus backupStatus) {
        if (HybridBenchmarkHelper.isAutoLoadInProgress()) {
            Initializer.LOGGER.info(
                    "[HybridBench] Auto-load bypassing world version backup confirmation (status={}).",
                    backupStatus
            );
            return false;
        }
        return backupStatus.shouldBackup();
    }

    @Inject(method = "askForBackup", at = @At("HEAD"), cancellable = true)
    private void vulkanmod$skipExperimentalBackupPrompt(
            LevelStorageSource.LevelStorageAccess storageAccess,
            boolean customized,
            Runnable onProceed,
            Runnable onCancel,
            CallbackInfo ci
    ) {
        if (HybridBenchmarkHelper.isAutoLoadInProgress()) {
            Initializer.LOGGER.info(
                    "[HybridBench] Auto-load bypassing {} world confirmation prompt.",
                    customized ? "customized" : "experimental"
            );
            onProceed.run();
            ci.cancel();
        }
    }

    @Redirect(
            method = "openWorldCheckDiskSpace",
            at = @At(
                    value = "INVOKE",
                    target = "Lnet/minecraft/world/level/storage/LevelStorageSource$LevelStorageAccess;checkForLowDiskSpace()Z"
            )
    )
    private boolean vulkanmod$skipLowDiskSpacePrompt(LevelStorageSource.LevelStorageAccess storageAccess) {
        if (HybridBenchmarkHelper.isAutoLoadInProgress()) {
            Initializer.LOGGER.warn("[HybridBench] Auto-load bypassing low disk space confirmation prompt.");
            return false;
        }
        return storageAccess.checkForLowDiskSpace();
    }

    @Inject(method = "openWorldDoLoad", at = @At("HEAD"))
    private void vulkanmod$clearAutoLoadOnDoLoad(
            LevelStorageSource.LevelStorageAccess storageAccess,
            WorldStem worldStem,
            PackRepository packRepository,
            CallbackInfo ci
    ) {
        HybridBenchmarkHelper.setAutoLoadInProgress(false);
    }
}
