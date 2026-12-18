#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH 512
#define HEIGHT 512
#define ELEMENT_SIZE 4
#define LINE_SIZE 64
#define MAX_CACHE_SIZE (32 * 1024)
#define MAX_CACHE_LINES (MAX_CACHE_SIZE / LINE_SIZE)

#define IMAGE_BYTES ((uint64_t)WIDTH * HEIGHT * ELEMENT_SIZE)
#define TILE_SIZE 32
#define TILE_BYTES ((uint64_t)TILE_SIZE * TILE_SIZE * ELEMENT_SIZE)
#define DCT_BLOCK_SIZE 8
#define SVD_SWEEPS 6

typedef struct {
    uint64_t tags[MAX_CACHE_LINES];
    size_t line_count;
    uint64_t hits;
    uint64_t misses;
} DirectMappedCache;

typedef struct {
    uint64_t hits;
    uint64_t misses;
} CacheStats;

typedef struct {
    int row;
    int column;
} BlockCoordinate;

typedef CacheStats (*SimulationFunction)(size_t cache_size);

typedef struct {
    const char *name;
    SimulationFunction simulate;
} Workload;

static void cache_init(DirectMappedCache *cache, size_t cache_size) {
    cache->line_count = cache_size / LINE_SIZE;
    cache->hits = 0;
    cache->misses = 0;
    for (size_t i = 0; i < cache->line_count; ++i) {
        cache->tags[i] = UINT64_MAX;
    }
}

static void cache_access(DirectMappedCache *cache, uint64_t address) {
    uint64_t line_address = address / LINE_SIZE;
    size_t index = (size_t)(line_address % cache->line_count);
    uint64_t tag = line_address / cache->line_count;

    if (cache->tags[index] == tag) {
        ++cache->hits;
    } else {
        ++cache->misses;
        cache->tags[index] = tag;
    }
}

static CacheStats cache_stats(const DirectMappedCache *cache) {
    CacheStats result;
    result.hits = cache->hits;
    result.misses = cache->misses;
    return result;
}

static uint64_t pixel_address(int row, int column) {
    return ((uint64_t)row * WIDTH + (uint64_t)column) * ELEMENT_SIZE;
}

static uint64_t tile_address(uint64_t base, int row, int column) {
    return base + ((uint64_t)row * TILE_SIZE + (uint64_t)column) * ELEMENT_SIZE;
}

static uint32_t next_xorshift32(uint32_t *state) {
    uint32_t value = *state;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

/* 1. Raster LSB: read and write every pixel sequentially in row-major order. */
static CacheStats simulate_raster_lsb(size_t cache_size) {
    DirectMappedCache cache;
    cache_init(&cache, cache_size);

    for (int row = 0; row < HEIGHT; ++row) {
        for (int col = 0; col < WIDTH; ++col) {
            uint64_t addr = pixel_address(row, col);
            cache_access(&cache, addr);
            cache_access(&cache, addr);
        }
    }

    return cache_stats(&cache);
}

/* 2. Sequential 8x8 DCT: read block, transform/embed, write block in row-major block order. */
static CacheStats simulate_dct_sequential(size_t cache_size) {
    DirectMappedCache cache;
    cache_init(&cache, cache_size);

    for (int by = 0; by < HEIGHT; by += DCT_BLOCK_SIZE) {
        for (int bx = 0; bx < WIDTH; bx += DCT_BLOCK_SIZE) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int r = by; r < by + DCT_BLOCK_SIZE; ++r) {
                    for (int c = bx; c < bx + DCT_BLOCK_SIZE; ++c) {
                        cache_access(&cache, pixel_address(r, c));
                    }
                }
            }
        }
    }

    return cache_stats(&cache);
}

/* 3. Randomized 8x8 DCT: Fisher-Yates shuffled block traversal (seed = 42). */
static CacheStats simulate_dct_randomized(size_t cache_size) {
    enum {
        BLOCK_COUNT = (WIDTH / DCT_BLOCK_SIZE) * (HEIGHT / DCT_BLOCK_SIZE)
    };

    DirectMappedCache cache;
    BlockCoordinate blocks[BLOCK_COUNT];
    uint32_t rng_state = 42U;
    int idx = 0;

    cache_init(&cache, cache_size);

    for (int by = 0; by < HEIGHT; by += DCT_BLOCK_SIZE) {
        for (int bx = 0; bx < WIDTH; bx += DCT_BLOCK_SIZE) {
            blocks[idx].row = by;
            blocks[idx].column = bx;
            ++idx;
        }
    }

    for (int i = BLOCK_COUNT - 1; i > 0; --i) {
        int j = (int)(next_xorshift32(&rng_state) % (uint32_t)(i + 1));
        BlockCoordinate tmp = blocks[i];
        blocks[i] = blocks[j];
        blocks[j] = tmp;
    }

    for (int i = 0; i < BLOCK_COUNT; ++i) {
        int by = blocks[i].row;
        int bx = blocks[i].column;
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = by; r < by + DCT_BLOCK_SIZE; ++r) {
                for (int c = bx; c < bx + DCT_BLOCK_SIZE; ++c) {
                    cache_access(&cache, pixel_address(r, c));
                }
            }
        }
    }

    return cache_stats(&cache);
}

/* 4. Row-column Haar-DWT: full horizontal pass followed by full vertical pass. */
static CacheStats simulate_row_column_dwt(size_t cache_size) {
    DirectMappedCache cache;
    uint64_t temp_base = IMAGE_BYTES;

    cache_init(&cache, cache_size);

    /* Horizontal pass: read pairs along rows, write L and H halves into temp. */
    for (int row = 0; row < HEIGHT; ++row) {
        for (int col = 0; col < WIDTH; col += 2) {
            cache_access(&cache, pixel_address(row, col));
            cache_access(&cache, pixel_address(row, col + 1));
            cache_access(&cache, temp_base + pixel_address(row, col / 2));
            cache_access(&cache, temp_base + pixel_address(row, WIDTH / 2 + col / 2));
        }
    }

    /* Vertical pass: column-major traversal over temp, write LL/HL and LH/HH back. */
    for (int col = 0; col < WIDTH; ++col) {
        for (int row = 0; row < HEIGHT; row += 2) {
            cache_access(&cache, temp_base + pixel_address(row, col));
            cache_access(&cache, temp_base + pixel_address(row + 1, col));
            cache_access(&cache, pixel_address(row / 2, col));
            cache_access(&cache, pixel_address(HEIGHT / 2 + row / 2, col));
        }
    }

    return cache_stats(&cache);
}

static void copy_subband_row(
    DirectMappedCache *cache,
    uint64_t scratch_base,
    int scratch_row,
    int scratch_col,
    int out_row,
    int out_col
) {
    for (int i = 0; i < TILE_SIZE / 2; ++i) {
        cache_access(cache, tile_address(scratch_base, scratch_row, scratch_col + i));
    }
    for (int i = 0; i < TILE_SIZE / 2; ++i) {
        cache_access(cache, pixel_address(out_row, out_col + i));
    }
}

/* 5. Tiled 32x32 Haar-DWT: pack tile, horizontal & vertical passes in scratch, unpack subbands. */
static CacheStats simulate_tiled_dwt(size_t cache_size) {
    DirectMappedCache cache;
    uint64_t tile_in_base = IMAGE_BYTES;
    uint64_t tile_tmp_base = IMAGE_BYTES + TILE_BYTES;

    cache_init(&cache, cache_size);

    for (int ty = 0; ty < HEIGHT; ty += TILE_SIZE) {
        for (int tx = 0; tx < WIDTH; tx += TILE_SIZE) {
            /* Pack 32x32 tile into contiguous scratch buffer tile_in. */
            for (int r = 0; r < TILE_SIZE; ++r) {
                for (int c = 0; c < TILE_SIZE; ++c) {
                    cache_access(&cache, pixel_address(ty + r, tx + c));
                    cache_access(&cache, tile_address(tile_in_base, r, c));
                }
            }

            /* Horizontal Haar pass within tile_in -> tile_tmp. */
            for (int r = 0; r < TILE_SIZE; ++r) {
                for (int c = 0; c < TILE_SIZE; c += 2) {
                    cache_access(&cache, tile_address(tile_in_base, r, c));
                    cache_access(&cache, tile_address(tile_in_base, r, c + 1));
                    cache_access(&cache, tile_address(tile_tmp_base, r, c / 2));
                    cache_access(&cache, tile_address(tile_tmp_base, r, TILE_SIZE / 2 + c / 2));
                }
            }

            /* Vertical Haar pass within tile_tmp -> tile_in. */
            for (int c = 0; c < TILE_SIZE; ++c) {
                for (int r = 0; r < TILE_SIZE; r += 2) {
                    cache_access(&cache, tile_address(tile_tmp_base, r, c));
                    cache_access(&cache, tile_address(tile_tmp_base, r + 1, c));
                    cache_access(&cache, tile_address(tile_in_base, r / 2, c));
                    cache_access(&cache, tile_address(tile_in_base, TILE_SIZE / 2 + r / 2, c));
                }
            }

            /* Unpack LL, HL, LH, HH subband rows back to image. */
            for (int r = 0; r < TILE_SIZE / 2; ++r) {
                copy_subband_row(&cache, tile_in_base, r, 0, ty / 2 + r, tx / 2);
                copy_subband_row(&cache, tile_in_base, r, TILE_SIZE / 2, ty / 2 + r, WIDTH / 2 + tx / 2);
                copy_subband_row(&cache, tile_in_base, r + TILE_SIZE / 2, 0, HEIGHT / 2 + ty / 2 + r, tx / 2);
                copy_subband_row(&cache, tile_in_base, r + TILE_SIZE / 2, TILE_SIZE / 2, HEIGHT / 2 + ty / 2 + r, WIDTH / 2 + tx / 2);
            }
        }
    }

    return cache_stats(&cache);
}

/* 6. Tile-SVD 32x32: pack tile, perform repeated iterative sweeps, write tile back. */
static CacheStats simulate_tiled_svd(size_t cache_size) {
    DirectMappedCache cache;
    uint64_t tile_buf_base = IMAGE_BYTES;

    cache_init(&cache, cache_size);

    for (int ty = 0; ty < HEIGHT; ty += TILE_SIZE) {
        for (int tx = 0; tx < WIDTH; tx += TILE_SIZE) {
            /* Pack strided image tile into contiguous tile buffer. */
            for (int r = 0; r < TILE_SIZE; ++r) {
                for (int c = 0; c < TILE_SIZE; ++c) {
                    cache_access(&cache, pixel_address(ty + r, tx + c));
                    cache_access(&cache, tile_address(tile_buf_base, r, c));
                }
            }

            /* Repeated sweeps over packed tile (iterative SVD / rank-1 update). */
            for (int sweep = 0; sweep < SVD_SWEEPS; ++sweep) {
                for (int r = 0; r < TILE_SIZE; ++r) {
                    for (int c = 0; c < TILE_SIZE; ++c) {
                        cache_access(&cache, tile_address(tile_buf_base, r, c));
                    }
                }
            }

            /* Write watermarked tile back to output image. */
            for (int r = 0; r < TILE_SIZE; ++r) {
                for (int c = 0; c < TILE_SIZE; ++c) {
                    cache_access(&cache, tile_address(tile_buf_base, r, c));
                    cache_access(&cache, pixel_address(ty + r, tx + c));
                }
            }
        }
    }

    return cache_stats(&cache);
}

static const Workload WORKLOADS[] = {
    {"Raster LSB", simulate_raster_lsb},
    {"DCT 8x8 Sequential", simulate_dct_sequential},
    {"DCT 8x8 Randomized", simulate_dct_randomized},
    {"Row-column Haar-DWT", simulate_row_column_dwt},
    {"Tiled 32x32 DWT", simulate_tiled_dwt},
    {"Tile-SVD 32x32", simulate_tiled_svd},
};

static const unsigned long CACHE_SIZES_KIB[] = {4, 8, 16, 32};

static bool is_supported_cache_size(unsigned long cache_kib) {
    for (size_t i = 0; i < sizeof(CACHE_SIZES_KIB) / sizeof(CACHE_SIZES_KIB[0]); ++i) {
        if (CACHE_SIZES_KIB[i] == cache_kib) {
            return true;
        }
    }
    return false;
}

static void format_percentage(char *buf, size_t buf_size, uint64_t part, uint64_t total) {
    double pct = total == 0 ? 0.0 : (100.0 * (double)part) / (double)total;
    snprintf(buf, buf_size, "%.2f%%", pct);
}

static void run_table_for_cache(unsigned long cache_kib) {
    size_t cache_size = (size_t)cache_kib * 1024U;
    printf("=== DIRECT-MAPPED CACHE SIMULATOR ===\n");
    printf("Image       : %d x %d grayscale\n", WIDTH, HEIGHT);
    printf("Element size: %d bytes\n", ELEMENT_SIZE);
    printf("Cache       : %lu KiB (%zu lines)\n", cache_kib, cache_size / LINE_SIZE);
    printf("Line size   : %d bytes\n\n", LINE_SIZE);

    printf("%-22s %10s %10s %10s %12s %12s\n",
           "Algorithm", "Accesses", "Miss Rate", "Hit Rate", "Line Fills", "Traffic MiB");
    printf("--------------------------------------------------------------------------------\n");

    size_t count = sizeof(WORKLOADS) / sizeof(WORKLOADS[0]);
    for (size_t i = 0; i < count; ++i) {
        CacheStats stats = WORKLOADS[i].simulate(cache_size);
        uint64_t total = stats.hits + stats.misses;
        char miss_buf[32];
        char hit_buf[32];
        format_percentage(miss_buf, sizeof(miss_buf), stats.misses, total);
        format_percentage(hit_buf, sizeof(hit_buf), stats.hits, total);
        double traffic_mib = (double)(stats.misses * LINE_SIZE) / (1024.0 * 1024.0);

        printf("%-22s %10" PRIu64 " %10s %10s %12" PRIu64 " %12.2f\n",
               WORKLOADS[i].name, total, miss_buf, hit_buf, stats.misses, traffic_mib);
    }
    printf("\n");
}

static void run_csv_all(void) {
    printf("cache_kib,workload,accesses,hits,misses,hit_rate_percent,miss_rate_percent,line_fill_bytes,traffic_mib\n");
    size_t n_sizes = sizeof(CACHE_SIZES_KIB) / sizeof(CACHE_SIZES_KIB[0]);
    size_t n_workloads = sizeof(WORKLOADS) / sizeof(WORKLOADS[0]);

    for (size_t s = 0; s < n_sizes; ++s) {
        unsigned long cache_kib = CACHE_SIZES_KIB[s];
        size_t cache_size = (size_t)cache_kib * 1024U;
        for (size_t w = 0; w < n_workloads; ++w) {
            CacheStats stats = WORKLOADS[w].simulate(cache_size);
            uint64_t total = stats.hits + stats.misses;
            double hit_pct = (100.0 * (double)stats.hits) / (double)total;
            double miss_pct = (100.0 * (double)stats.misses) / (double)total;
            uint64_t fill_bytes = stats.misses * LINE_SIZE;
            double traffic_mib = (double)fill_bytes / (1024.0 * 1024.0);

            printf("%lu,%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%.4f,%.4f,%" PRIu64 ",%.4f\n",
                   cache_kib, WORKLOADS[w].name, total, stats.hits, stats.misses,
                   hit_pct, miss_pct, fill_bytes, traffic_mib);
        }
    }
}

int main(int argc, char **argv) {
    if (argc == 1) {
        run_table_for_cache(16);
        return EXIT_SUCCESS;
    }

    if (argc == 2 && strcmp(argv[1], "--all") == 0) {
        for (size_t i = 0; i < sizeof(CACHE_SIZES_KIB) / sizeof(CACHE_SIZES_KIB[0]); ++i) {
            run_table_for_cache(CACHE_SIZES_KIB[i]);
        }
        return EXIT_SUCCESS;
    }

    if (argc == 2 && strcmp(argv[1], "--csv") == 0) {
        run_csv_all();
        return EXIT_SUCCESS;
    }

    if (argc == 2) {
        char *end = NULL;
        unsigned long cache_kib = strtoul(argv[1], &end, 10);
        if (end == argv[1] || *end != '\0' || !is_supported_cache_size(cache_kib)) {
            fprintf(stderr, "Usage: %s [4|8|16|32|--all|--csv]\n", argv[0]);
            return EXIT_FAILURE;
        }
        run_table_for_cache(cache_kib);
        return EXIT_SUCCESS;
    }

    fprintf(stderr, "Usage: %s [4|8|16|32|--all|--csv]\n", argv[0]);
    return EXIT_FAILURE;
}
