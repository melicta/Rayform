package net.vulkanmod.render.chunk;

import it.unimi.dsi.fastutil.longs.Long2ByteOpenHashMap;
import net.minecraft.world.level.ChunkPos;

public class ChunkStatusMap {
    public static final byte DATA_READY = 0b1;
    public static final byte LIGHT_READY = 0b10;
    public static final byte NEIGHBOURS_READY = 0b100;
    public static final byte CHUNK_READY = DATA_READY | LIGHT_READY;
    public static final byte ALL_FLAGS = CHUNK_READY | NEIGHBOURS_READY;

    public static ChunkStatusMap INSTANCE;

    public static void createInstance(int renderDistance) {
        INSTANCE = new ChunkStatusMap(renderDistance);
    }

    private final Long2ByteOpenHashMap map;

    public ChunkStatusMap(int renderDistance) {
        int diameter = renderDistance * 2 + 1;
        map = new Long2ByteOpenHashMap(diameter * diameter);
        map.defaultReturnValue((byte) 0);
    }

    public void updateDistance(int renderDistance) {
        int diameter = renderDistance * 2 + 1;
        this.map.ensureCapacity(diameter * diameter);
    }

    // 3x3 neighborhood bit template within a 5x5 local grid (bit = dx * 5 + dz, dx/dz in 0..4).
    private static final int NEIGHBOUR_3X3_MASK = 0b111 | (0b111 << 5) | (0b111 << 10);

    public void setChunkStatus(int x, int z, byte flag) {
        long l = ChunkPos.asLong(x, z);

        byte prev = map.get(l);
        byte current = (byte) (prev | flag);
        if (current == prev) {
            return;
        }
        map.put(l, current);

        if ((current & CHUNK_READY) == CHUNK_READY)
            updateNeighbours(x, z);
    }

    public void resetChunkStatus(int x, int z, byte flag) {
        long l = ChunkPos.asLong(x, z);

        byte prev = map.get(l);
        byte current = (byte) (prev & ~flag);
        if (current == prev) {
            return;
        }

        if ((current & CHUNK_READY) != CHUNK_READY) {
            current = (byte) (current & ~NEIGHBOURS_READY);
            if (current == 0b0) {
                map.remove(l);
            } else {
                map.put(l, current);
            }
            // (x, z) is no longer CHUNK_READY, so no chunk in its 3x3 neighborhood can have ALL_FLAGS.
            for (int x1 = x - 1; x1 <= x + 1; ++x1) {
                for (int z1 = z - 1; z1 <= z + 1; ++z1) {
                    if (x1 == x && z1 == z) {
                        continue;
                    }
                    long nl = ChunkPos.asLong(x1, z1);
                    byte nCur = map.get(nl);
                    if ((nCur & NEIGHBOURS_READY) != 0) {
                        map.put(nl, (byte) (nCur & ~NEIGHBOURS_READY));
                    }
                }
            }
        } else {
            map.put(l, current);
            updateNeighbours(x, z);
        }
    }

    public void updateNeighbours(int x, int z) {
        // Probe the 5x5 neighborhood once (25 map lookups vs 9x9=81) into a 25-bit stack bitmask.
        int readyMask = 0;
        int hadNeighboursMask = 0;
        int baseX = x - 2;
        int baseZ = z - 2;
        for (int dx = 0; dx < 5; ++dx) {
            int cx = baseX + dx;
            int rowShift = dx * 5;
            boolean innerX = dx >= 1 && dx <= 3;
            int innerRowShift = (dx - 1) * 3;
            for (int dz = 0; dz < 5; ++dz) {
                byte status = map.get(ChunkPos.asLong(cx, baseZ + dz));
                if ((status & CHUNK_READY) == CHUNK_READY) {
                    readyMask |= 1 << (rowShift + dz);
                }
                if (innerX && dz >= 1 && dz <= 3 && (status & NEIGHBOURS_READY) != 0) {
                    hadNeighboursMask |= 1 << (innerRowShift + (dz - 1));
                }
            }
        }

        for (int ox = 1; ox <= 3; ++ox) {
            int cx = baseX + ox;
            int maskRowShift = (ox - 1) * 5;
            int innerRowShift = (ox - 1) * 3;
            for (int oz = 1; oz <= 3; ++oz) {
                int reqMask = NEIGHBOUR_3X3_MASK << (maskRowShift + (oz - 1));
                boolean allReady = (readyMask & reqMask) == reqMask;
                boolean hadNeighbours = (hadNeighboursMask & (1 << (innerRowShift + (oz - 1)))) != 0;
                if (allReady) {
                    if (!hadNeighbours) {
                        map.put(ChunkPos.asLong(cx, baseZ + oz), ALL_FLAGS);
                    }
                } else if (hadNeighbours) {
                    long nl = ChunkPos.asLong(cx, baseZ + oz);
                    byte nCur = (byte) (map.get(nl) & ~NEIGHBOURS_READY);
                    if (nCur == 0b0) {
                        map.remove(nl);
                    } else {
                        map.put(nl, nCur);
                    }
                }
            }
        }
    }

    public boolean checkNeighbours(int x, int z) {
        byte flags = CHUNK_READY;
        for (int x1 = x - 1; x1 <= x + 1; ++x1) {
            for (int z1 = z - 1; z1 <= z + 1; ++z1) {
                flags &= map.get(ChunkPos.asLong(x1, z1));

                if (flags != CHUNK_READY)
                    return false;
            }
        }
        return true;

//        return flags == CHUNK_READY;
    }

    public boolean chunkRenderReady(int x, int z) {
        byte status = map.get(ChunkPos.asLong(x, z));
        return status == ALL_FLAGS;
    }

    public void reset() {

    }

}
