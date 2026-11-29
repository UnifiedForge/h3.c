#include "h3_dit.h"

#include "h3_dit_schedule.h"
#include "h3_weights.h"

#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum {
    TEXT_DIM = 5120,
    HIDDEN = 5376,
    HEADS = 56,
    HEAD_DIM = 128,
    INNER = HEADS * HEAD_DIM,
    FFN = 14336,
    VIDEO_CHANNELS = 24,
    VIDEO_PATCH = 96,
    AUDIO_CHANNELS = 32,
    AUDIO_STREAMS = 2,
    ROPE_FREQS = 16,
    ROPE_HALF = 48,
    SLOTS = 6,
    FINAL_SLOTS = 2
};

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *q_norm;
    h3_gpu_tensor *k_norm;
    h3_gpu_tensor *out;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *fc2;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
    /* one site per targeted projection. Zeroed unless the active
     * set carries a pair for this block, so a block with no LoRA costs
     * nothing and dispatches nothing (H4). */
    h3_lora_site lora_qkv;
    h3_lora_site lora_out;
    h3_lora_site lora_fc1;
    h3_lora_site lora_fc2;
    /* quant int4: packed nibbles and half group multipliers per matrix
     * (qkv, out, fc1, fc2), raw-byte tensors; NULL for an int8 matrix. */
    h3_gpu_tensor *q4[4];
    h3_gpu_tensor *gmul[4];
    h3_gpu_tensor *gzero[4];   /* asymmetric int4 only */
} h3_dit_block;

enum {
    STREAM_QKV,
    STREAM_OUT,
    STREAM_FC1,
    STREAM_FC2,
    STREAM_MATRICES
};

typedef struct {
    const char *path;
    uint64_t file_offset;
    size_t elements;
    unsigned field;
} h3_dit_stream_source;

/* quant: an int8 layer streams 8 sources (4 weights + 4 f32 scales) from
 * its own transformer_int8 file; field = STREAM_* + STREAM_MATRICES marks a
 * scale. */
enum { STREAM_SOURCES_MAX = 2 * STREAM_MATRICES };

typedef struct {
    h3_dit_stream_source sources[STREAM_SOURCES_MAX];
    unsigned count;
    char quant_path[1024];
} h3_dit_stream_layer;

struct h3_dit {
    h3_gpu *gpu;
    h3_weight_store *weights;
    h3_dit_schedule *schedule;
    int fused_mlp;
    int nax_mlp;
    int int8_mlp;
    int int8_qkv;
    int lora_merge;  /* accel-lora-merge: LoRA folded into bf16 weights before int8 */
    int lora_fused;  /* quant-fused: offline int8 folder already holds the merged LoRA */
    size_t fused_count;      /* leading entries of the set that the folder holds */
    h3_lora_set block_rest;  /* H3_FUSED_PARTIAL: the other entries, as a branch */
    char fused_label[64];
    int int8_attention_out;
    int keep_bf16_qkv;
    int keep_bf16_attention_out;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    int ssd_streaming;
    /* quant: offline int8 weights (transformer_int8/block-NN.safetensors). */
    int quantized;
    int stream_int8;
    int quant_bits;
    unsigned int4_group;
    unsigned int4_slot;
    h3_dit_block int4_slots[2];
    char quantized_dir[4096];
    int keep_bf16_mlp;
    int activation_aliases;
    int fused_patch_projection;
    int fused_patch_pack;
    int token_reduction;
    int token_reduction_active;
    unsigned token_reduction_begin;
    unsigned token_reduction_end;
    unsigned token_reduction_early_steps;
    unsigned token_reduction_early_end;
    float token_reduction_scale;
    float spatial_rope_scale;
    int bf16_final;
    unsigned core_reuse_interval;
    unsigned core_forward_count;
    int core_residual_ready;
    unsigned active_block_count;
    uint8_t block_active[H3_DIT_BLOCKS];
    h3_layout layout;
    h3_sigma_schedule sigmas;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    uint32_t text_rows;
    uint32_t video_condition_rows;
    uint32_t audio_condition_rows;
    uint32_t audio_rows;
    uint32_t video_rows;
    uint32_t video_total_rows;
    uint32_t audio_total_rows;
    uint32_t audio_target_start;
    uint32_t video_target_start;
    uint32_t sequence;
    uint32_t reduced_sequence;
    uint32_t reduced_video_rows;
    uint32_t token_baseline_rows;
    h3_gpu_tensor *refined_text;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *reduced_rope_cos;
    h3_gpu_tensor *reduced_rope_sin;
    h3_gpu_tensor **row_maps;
    h3_gpu_tensor **reduced_row_maps;
    h3_gpu_tensor **final_audio_maps;
    h3_gpu_tensor **final_video_maps;
    h3_gpu_tensor *video_patch_w;
    h3_gpu_tensor *video_patch_b;
    h3_gpu_tensor *audio_patch_w;
    h3_gpu_tensor *audio_patch_b;
    h3_dit_block blocks[H3_DIT_BLOCKS];
    h3_dit_block stream_slots[2];
    /* UnifiedForge controlnet (MiniMax-H3-Fun-Controlnet-Union-2.0, port of
     * VideoX-Fun's MiniMaxH3ControlTransformer3DModel, Apache-2.0). */
    h3_weight_store *control_store;
    unsigned control_count;
    unsigned control_places[H3_DIT_CONTROL_MAX];
    h3_dit_block control_blocks[H3_DIT_CONTROL_MAX];
    h3_gpu_tensor *control_before_w, *control_before_b;
    h3_gpu_tensor *control_after_w[H3_DIT_CONTROL_MAX];
    h3_gpu_tensor *control_after_b[H3_DIT_CONTROL_MAX];
    h3_gpu_tensor *control_embeds;  /* [video_rows, HIDDEN], fixed per run */
    h3_gpu_tensor *control_stream;  /* c: [sequence, HIDDEN] */
    h3_gpu_tensor *control_hint;    /* after_proj(c) / before_proj scratch */
    const h3_gpu_tensor *control_modulation; /* run_block override */
    float control_scale;
    int control_steps;              /* steps 0..control_steps-1 run it */
    /* H3_CONTROL_DUMP=<dir>: step-0 tensors for the reference check
     * (Claude_outputs/controlnet/reference_check.py). */
    uint32_t *dump_row_map;
    int control_dumping, control_dumped;
    h3_dit_stream_layer stream_layers[H3_DIT_BLOCKS];
    unsigned stream_ready_layer;
    unsigned stream_ready_slot;
    uint64_t stream_bytes;
    double stream_read_seconds;
    double stream_wait_seconds;
    h3_gpu_tensor *final_norm;
    h3_gpu_tensor *final_video_w;
    h3_gpu_tensor *final_video_b;
    h3_gpu_tensor *final_audio_w;
    h3_gpu_tensor *final_audio_b;
    h3_gpu_tensor *video_input;
    h3_gpu_tensor *audio_input;
    h3_gpu_tensor *video_projected_f32;
    h3_gpu_tensor *audio_projected_f32;
    h3_gpu_tensor *video_projected;
    h3_gpu_tensor *audio_projected;
    h3_gpu_tensor *video_projection_map;
    h3_gpu_tensor *audio_projection_map;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *core_input;
    h3_gpu_tensor *core_residual;
    h3_gpu_tensor *mod_attention;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *attention_heads;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *token_pool_pairs;
    h3_gpu_tensor *token_baseline_indices;
    h3_gpu_tensor *token_expand_parents;
    h3_gpu_tensor *token_original;
    int token_original_in_qkv;
    size_t token_original_offset;
    size_t token_baseline_offset;
    h3_gpu_tensor *mod_mlp;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *mlp_output;
    /* UnifiedForge: row-chunk scratch for the MLP (see run_block) */
    h3_gpu_tensor *mlp_chunk_in;
    h3_gpu_tensor *mlp_chunk_out;
    uint32_t mlp_chunk_rows;
    h3_gpu_tensor *int8_activation;
    h3_gpu_tensor *int8_activation_scales;
    h3_gpu_tensor *final_audio_input;
    h3_gpu_tensor *final_video_input;
    h3_gpu_tensor *final_audio_inverse;
    h3_gpu_tensor *final_video_inverse;
    h3_gpu_tensor *final_audio_norm;
    h3_gpu_tensor *final_video_norm;
    h3_gpu_tensor *final_audio_f32;
    h3_gpu_tensor *final_video_f32;
    h3_gpu_tensor *audio_output;
    h3_gpu_tensor *video_output;
    h3_gpu_tensor *audio_output_bf16;
    h3_gpu_tensor *video_output_bf16;
    h3_gpu_tensor *previous_audio_velocity;
    h3_gpu_tensor *previous_video_velocity;
    /* h3image: MiniMax-H3-Image has no audio stream (audio_t == 0) and one
     * output head per distilled sampling step (PDD). When pdd_steps > 0,
     * step i projects with pdd_w[i]/pdd_b[i] instead of final_video_w/b. */
    int no_audio;
    int pdd_steps;
    h3_gpu_tensor *pdd_w[16];
    h3_gpu_tensor *pdd_b[16];
    /* one shared bf16 intermediate for every branch of every
     * projection of every block, sized on the active set's maximum rank, plus
     * one shared delta of the widest targeted output. Both are allocated at
     * load, so the denoise loop still allocates nothing. */
    h3_gpu_tensor *lora_hidden;
    h3_gpu_tensor *lora_delta;
    /* Borrowed from the caller and valid only while load_dit runs: the set is
     * consumed into the sites above and the pointer is dropped before the
     * loaded DiT outlives the caller's set. */
    const h3_lora_set *loras;
    /* Gate 2 of the G4 guardrail, armed by the caller after the load. A zero
     * ceiling is a DiT nobody armed, and costs one comparison per run. */
    h3_memory_ceiling memory_ceiling;
    int memory_gate_done;
    /* Crash resume. Path and key are owned; the state is borrowed and cleared
     * as soon as the sampler has read it, so it cannot outlive the caller's
     * copy when a prepared DiT is cached across generations. */
    char *resume_path;
    char *resume_key;
    const h3_resume_state *resume_from;
    /* UnifiedForge: renoise sampler (Pika H3 Flex) instead of Euler. */
    int renoise;
    uint64_t renoise_seed;
};

void h3_dit_set_renoise(h3_dit *dit, int enabled, uint64_t seed) {
    if (!dit) return;
    dit->renoise = enabled ? 1 : 0;
    dit->renoise_seed = seed;
}

int h3_dit_set_resume(h3_dit *dit, const char *path, const char *key,
                      const h3_resume_state *state) {
    if (!dit) return 0;
    free(dit->resume_path);
    free(dit->resume_key);
    dit->resume_path = NULL;
    dit->resume_key = NULL;
    dit->resume_from = NULL;
    if (!path || !key) return 1;
    dit->resume_path = strdup(path);
    dit->resume_key = strdup(key);
    if (!dit->resume_path || !dit->resume_key) {
        free(dit->resume_path);
        free(dit->resume_key);
        dit->resume_path = NULL;
        dit->resume_key = NULL;
        return 0;
    }
    dit->resume_from = state;
    return 1;
}

void h3_dit_arm_memory_gate(h3_dit *dit, const h3_memory_ceiling *ceiling) {
    if (!dit || !ceiling) return;
    dit->memory_ceiling = *ceiling;
    dit->memory_gate_done = 0;
}

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static unsigned command_block_interval(const h3_dit *dit) {
    const char *value = getenv("H3_DIT_COMMAND_BLOCKS");
    if (value && *value) {
        char *end = NULL;
        long parsed = strtol(value, &end, 10);
        return end != value && !*end && parsed >= 0 &&
               parsed <= H3_DIT_BLOCKS ? (unsigned)parsed : 0;
    }
    if (h3_gpu_is_m5(dit->gpu))
        return dit->active_block_count * 3 / 5;
    return dit->active_block_count == H3_DIT_BLOCKS ? 30u : 0u;
}

static int gpu_op(h3_dit *dit, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(dit->gpu));
    return 0;
}

/* accel-profiling: H3_OPPROF=1 splits every DiT block into GPU-timed
 * segments (submit + wait at each cut, so the totals are slightly inflated by
 * lost overlap, but each bucket is the real GPU time of its kernels).
 * Off by default: with the variable unset nothing here executes. */
enum { PROF_OTHER, PROF_QKV, PROF_ATTN, PROF_OUT, PROF_MLP, PROF_BUCKETS };
static const char *const prof_names[PROF_BUCKETS] = {
    "other", "adaln+qkv+rope", "sdpa", "attn_out", "gate+adaln+mlp"};
static int prof_state = -1;
static double prof_bucket[PROF_BUCKETS];
static double prof_total[PROF_BUCKETS];
static double prof_last_gpu;
static double prof_last_wall;
static double prof_gpu_bucket[PROF_BUCKETS];
static double prof_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}
static unsigned prof_evals;
static int prof_enabled(void) {
    if (prof_state < 0) {
        const char *v = getenv("H3_OPPROF");
        prof_state = v && *v && strcmp(v, "0");
    }
    return prof_state;
}
static int prof_cut(h3_dit *dit, int bucket) {
    if (!prof_enabled()) return 1;
    if (!h3_gpu_submit(dit->gpu)) return 0;
    h3_gpu_stats stats;
    h3_gpu_get_stats(dit->gpu, &stats);
    /* Wall time between two synchronised cuts: MPSGraph runs SDPA on child
     * command buffers whose time the root GPUStart/End stamps do not see, so
     * root gpu_seconds reads ~0 for attention. Each cut waits for the GPU, so
     * the wall interval is that segment's encode + GPU execution. */
    double now = prof_now();
    prof_bucket[bucket] += now - prof_last_wall;
    prof_gpu_bucket[bucket] += stats.gpu_seconds - prof_last_gpu;
    prof_last_gpu = stats.gpu_seconds;
    prof_last_wall = prof_now();
    return h3_gpu_begin(dit->gpu);
}
static void prof_sync_baseline(h3_dit *dit) {
    h3_gpu_stats stats;
    h3_gpu_get_stats(dit->gpu, &stats);
    prof_last_gpu = stats.gpu_seconds;
    prof_last_wall = prof_now();
}

static void report(h3_dit_progress progress, void *opaque, const char *phase,
                   int completed, int total) {
    if (progress) progress(phase, completed, total, opaque);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *bf1(h3_dit *dit, const char *name, uint64_t width,
                          char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 1, shape,
                               error, error_size);
}

static h3_gpu_tensor *bf2(h3_dit *dit, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 2, shape,
                               error, error_size);
}

static h3_gpu_tensor *f1(h3_dit *dit, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 1, shape,
                              error, error_size);
}

static h3_gpu_tensor *f2(h3_dit *dit, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 2, shape,
                              error, error_size);
}

static int copy_layout(h3_dit *dit, const h3_layout *layout,
                       char *error, size_t error_size) {
    dit->layout = *layout;
    dit->layout.segments = NULL;
    dit->layout.positions = NULL;
    if (layout->segment_count) {
        dit->layout.segments = malloc(layout->segment_count *
                                      sizeof(*layout->segments));
        if (!dit->layout.segments) goto oom;
        memcpy(dit->layout.segments, layout->segments,
               layout->segment_count * sizeof(*layout->segments));
    }
    if (layout->seq_len) {
        dit->layout.positions = malloc(layout->seq_len *
                                       sizeof(*layout->positions));
        if (!dit->layout.positions) goto oom;
        memcpy(dit->layout.positions, layout->positions,
               layout->seq_len * sizeof(*layout->positions));
    }
    return 1;
oom:
    fail(error, error_size, "out of memory copying packed H3 layout");
    h3_layout_free(&dit->layout);
    return 0;
}

static int validate_layout(h3_dit *dit, const h3_text_embedding *text,
                           char *error, size_t error_size) {
    const h3_layout *layout = &dit->layout;
    if (!text || !text->values || text->width != TEXT_DIM || !text->tokens ||
        layout->signature[0] != (int)text->tokens ||
        !layout->segments || layout->segment_count < 3 ||
        layout->segments[0].kind != H3_SEG_TEXT ||
        layout->segments[layout->segment_count - 1].kind != H3_SEG_VIDEO ||
        layout->signature[1] < 1 || layout->signature[2] < 2 ||
        layout->signature[3] < 2 || layout->signature[4] < 0 ||
        layout->signature[2] % 2 || layout->signature[3] % 2 ||
        layout->seq_len > UINT32_MAX || text->tokens > UINT32_MAX ||
        layout->img_cond_rows > UINT32_MAX ||
        layout->audio_cond_rows > UINT32_MAX ||
        layout->audio_target_rows > UINT32_MAX ||
        layout->img_target_rows > UINT32_MAX) {
        fail(error, error_size,
             "DiT requires a valid contiguous H3 packed layout");
        return 0;
    }
    size_t cursor = 0, text_rows = 0, video_condition = 0;
    size_t audio_condition = 0, video_target = 0, audio_target = 0;
    unsigned target_video_segments = 0, target_audio_segments = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > layout->seq_len) {
            fail(error, error_size, "DiT layout segments are not contiguous");
            return 0;
        }
        size_t rows = segment->stop - segment->start;
        switch (segment->kind) {
        case H3_SEG_TEXT: text_rows += rows; break;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE: video_condition += rows; break;
        case H3_SEG_REF_AUDIO: audio_condition += rows; break;
        case H3_SEG_AUDIO:
            audio_target += rows;
            target_audio_segments++;
            dit->audio_target_start = (uint32_t)segment->start;
            break;
        case H3_SEG_VIDEO:
            video_target += rows;
            target_video_segments++;
            dit->video_target_start = (uint32_t)segment->start;
            break;
        default:
            fail(error, error_size, "DiT layout contains an unknown segment");
            return 0;
        }
        cursor = segment->stop;
    }
    if (cursor != layout->seq_len || text_rows != text->tokens ||
        video_condition != layout->img_cond_rows ||
        audio_condition != layout->audio_cond_rows ||
        video_target != layout->img_target_rows ||
        audio_target != layout->audio_target_rows ||
        target_video_segments != 1 || target_audio_segments != 1 ||
        video_condition > UINT32_MAX - video_target ||
        audio_condition > UINT32_MAX - audio_target) {
        fail(error, error_size, "DiT layout row-source counts are inconsistent");
        return 0;
    }
    if (text->tags) {
        for (size_t index = 0; index < text->tokens; index++) {
            if (text->tags[index] >= H3_DIT_MODALITIES) {
                fail(error, error_size, "DiT text presentation has an invalid tag");
                return 0;
            }
        }
    }
    dit->latent_t = layout->signature[1];
    dit->latent_h = layout->signature[2];
    dit->latent_w = layout->signature[3];
    dit->audio_t = layout->signature[4];
    dit->text_rows = (uint32_t)text->tokens;
    dit->video_condition_rows = (uint32_t)video_condition;
    dit->audio_condition_rows = (uint32_t)audio_condition;
    dit->audio_rows = (uint32_t)layout->audio_target_rows;
    dit->video_rows = (uint32_t)layout->img_target_rows;
    dit->video_total_rows = (uint32_t)(video_condition + video_target);
    dit->audio_total_rows = (uint32_t)(audio_condition + audio_target);
    dit->sequence = (uint32_t)layout->seq_len;
    return 1;
}

static int configure_token_reduction(h3_dit *dit, int requested,
                                     char *error, size_t error_size) {
    const char *enabled = getenv("H3_TOKEN_REDUCTION");
    if (!requested &&
        (!enabled || !*enabled || !strcmp(enabled, "0"))) return 1;
    unsigned begin = 4, end = 30;
    const char *range = getenv("H3_TOKEN_REDUCTION_BLOCKS");
    if (range && *range) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(range, &middle, 10);
        if (middle == range || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_BLOCKS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "token-reduction block range must satisfy 0 <= BEGIN < END <= 50");
            return 0;
        }
        begin = (unsigned)parsed_begin;
        end = (unsigned)parsed_end;
    }
    /* Coarse structure is tolerant of a deeper reduced stack while the first
     * noisy samples form. Restore earlier once fine detail starts resolving. */
    unsigned early_steps = end < 40 ? 10 : 0;
    unsigned early_end = end < 40 ? 40 : end;
    const char *early = getenv("H3_TOKEN_REDUCTION_EARLY");
    if (early && *early) {
        if (!strcmp(early, "0")) {
            early_steps = 0;
            early_end = end;
        } else {
            char *middle = NULL;
            unsigned long parsed_steps = strtoul(early, &middle, 10);
            if (middle == early || *middle != ':') {
                fail(error, error_size,
                     "H3_TOKEN_REDUCTION_EARLY must be STEPS:END");
                return 0;
            }
            char *tail = NULL;
            unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
            if (tail == middle + 1 || *tail || !parsed_steps ||
                parsed_steps > 1000 || parsed_end <= end ||
                parsed_end > H3_DIT_BLOCKS) {
                fail(error, error_size,
                     "early token reduction requires STEPS > 0 and "
                     "base END < END <= 50");
                return 0;
            }
            early_steps = (unsigned)parsed_steps;
            early_end = (unsigned)parsed_end;
        }
    }
    float scale = 1.0f;
    const char *scale_text = getenv("H3_TOKEN_REDUCTION_SCALE");
    if (scale_text && *scale_text) {
        char *tail = NULL;
        scale = strtof(scale_text, &tail);
        if (tail == scale_text || *tail || !isfinite(scale) ||
            scale < 0.0f || scale > 2.0f) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCALE must be in [0, 2]");
            return 0;
        }
    }
    uint32_t spatial_height = (uint32_t)dit->latent_h / 2;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint64_t reduced_video =
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * reduced_width;
    if (!spatial_height || !spatial_width ||
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * spatial_width !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence ||
        reduced_video > UINT32_MAX ||
        reduced_video > UINT32_MAX - dit->video_target_start) {
        fail(error, error_size,
             "token reduction requires the target video to end the packed layout");
        return 0;
    }
    dit->token_reduction = 1;
    dit->token_reduction_begin = begin;
    dit->token_reduction_end = end;
    dit->token_reduction_early_steps = early_steps;
    dit->token_reduction_early_end = early_end;
    dit->token_reduction_scale = scale;
    dit->reduced_video_rows = (uint32_t)reduced_video;
    dit->token_baseline_rows = dit->video_rows - dit->reduced_video_rows;
    dit->reduced_sequence = dit->video_target_start +
                            dit->reduced_video_rows;
    return 1;
}

static void token_pool_sources(const h3_dit *dit, uint32_t reduced_row,
                               uint32_t *first, uint32_t *second) {
    if (reduced_row < dit->video_target_start) {
        *first = reduced_row;
        *second = reduced_row;
        return;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t source = dit->video_target_start +
        (local / reduced_width) * spatial_width +
        (local % reduced_width) * 2;
    *first = source;
    *second = source + ((source - dit->video_target_start) % spatial_width + 1 <
                        spatial_width ? 1u : 0u);
}

static uint32_t token_reduced_parent(const h3_dit *dit, uint32_t full_row) {
    if (full_row < dit->video_target_start) return full_row;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = full_row - dit->video_target_start;
    return dit->video_target_start + (local / spatial_width) * reduced_width +
           (local % spatial_width) / 2;
}

/* The four sites of one block, resolved by target name. Both weight paths go
 * through here, and so do the two token-refiner blocks. */
static int load_block_loras(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    if (!dit->loras || !dit->loras->count) return 1;
    /* quant-fused: the four projections of the transformer blocks come
     * from a folder that already holds them merged; the token refiner and
     * the AdaLN pairs still take the LoRA exactly as before. */
    const h3_lora_set *set = dit->loras;
    if (dit->lora_fused && !strncmp(prefix, "blocks.", 7)) {
        if (!dit->block_rest.count) return 1;
        set = &dit->block_rest;
    }
    char name[160];
#define SITE(field, suffix) do {                                               \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                      \
    if (!h3_lora_site_build(set, dit->gpu, name, &block->field,                \
                            error, error_size)) return 0;                      \
} while (0)
    SITE(lora_qkv, "attn.qkv_proj");
    SITE(lora_out, "attn.out_proj");
    SITE(lora_fc1, "mlp.fc1");
    SITE(lora_fc2, "mlp.fc2");
#undef SITE
    return 1;
}

static int load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define LOAD2(field, suffix, rows, columns) do {                               \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf2(dit, name, rows, columns, error, error_size);            \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD2(qkv, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
    LOAD2(out, "attn.out_proj.weight", HIDDEN, INNER);
    LOAD2(fc1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    LOAD2(fc2, "mlp.fc2.weight", HIDDEN, FFN);
#undef LOAD1
#undef LOAD2
    return load_block_loras(dit, block, prefix, error, error_size);
}

static int load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1
    return load_block_loras(dit, block, prefix, error, error_size);
}

static void free_block(h3_dit_block *block) {
    free_tensor(&block->norm1);
    free_tensor(&block->norm2);
    free_tensor(&block->qkv);
    free_tensor(&block->qkv_int8);
    free_tensor(&block->qkv_scales);
    free_tensor(&block->q_norm);
    free_tensor(&block->k_norm);
    free_tensor(&block->out);
    free_tensor(&block->out_int8);
    free_tensor(&block->out_scales);
    free_tensor(&block->fc1);
    free_tensor(&block->fc2);
    free_tensor(&block->fc1_int8);
    free_tensor(&block->fc1_scales);
    free_tensor(&block->fc2_int8);
    free_tensor(&block->fc2_scales);
    h3_lora_site_free(&block->lora_qkv);
    h3_lora_site_free(&block->lora_out);
    h3_lora_site_free(&block->lora_fc1);
    h3_lora_site_free(&block->lora_fc2);
    for (unsigned which = 0; which < 4; which++) {
        free_tensor(&block->q4[which]);
        free_tensor(&block->gmul[which]);
        free_tensor(&block->gzero[which]);
    }
}

static double stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->path, b->path);
    if (path) return path;
    if (a->file_offset < b->file_offset) return -1;
    return a->file_offset > b->file_offset;
}

static int prepare_stream_source(h3_dit *dit,
                                 h3_dit_stream_source *source,
                                 const char *name, uint64_t rows,
                                 uint64_t columns, unsigned field,
                                 char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
    if (!tensor) {
        fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    if (!header || tensor->dtype != H3_DTYPE_BF16 || tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns ||
        rows > SIZE_MAX / columns) {
        fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->path = header->path;
    source->file_offset = tensor->file_offset;
    source->elements = (size_t)(rows * columns);
    source->field = field;
    return 1;
}

static int prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
#define SOURCE(index, suffix, rows, columns, field) do {                        \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix);              \
    if (!prepare_stream_source(dit, &stream->sources[index], name,             \
                               rows, columns, field, error, error_size))        \
        return 0;                                                               \
} while (0)
    SOURCE(0, "attn.qkv_proj.weight", INNER * 3, HIDDEN, STREAM_QKV);
    SOURCE(1, "attn.out_proj.weight", HIDDEN, INNER, STREAM_OUT);
    SOURCE(2, "mlp.fc1.weight", FFN * 2, HIDDEN, STREAM_FC1);
    SOURCE(3, "mlp.fc2.weight", HIDDEN, FFN, STREAM_FC2);
#undef SOURCE
    stream->count = STREAM_MATRICES;
    qsort(stream->sources, STREAM_MATRICES, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

static int allocate_stream_slot(h3_dit *dit, h3_dit_block *slot,
                                char *error, size_t error_size) {
    if (dit->stream_int8) {
        slot->qkv_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)INNER * 3 * HIDDEN);
        slot->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
        slot->out_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)HIDDEN * INNER);
        slot->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
        slot->fc1_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)FFN * 2 * HIDDEN);
        slot->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
        slot->fc2_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)HIDDEN * FFN);
        slot->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
        if (!slot->qkv_int8 || !slot->qkv_scales || !slot->out_int8 ||
            !slot->out_scales || !slot->fc1_int8 || !slot->fc1_scales ||
            !slot->fc2_int8 || !slot->fc2_scales) {
            fail(error, error_size, "cannot allocate int8 SSD layer slot: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
        return 1;
    }
    slot->qkv = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    slot->out = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * INNER);
    slot->fc1 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    slot->fc2 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * FFN);
    if (!slot->qkv || !slot->out || !slot->fc1 || !slot->fc2) {
        fail(error, error_size, "cannot allocate BF16 SSD layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static h3_gpu_tensor *stream_slot_target(h3_dit_block *slot,
                                         unsigned field) {
    if (slot->qkv_int8) {
        h3_gpu_tensor *int8[STREAM_SOURCES_MAX] = {
            slot->qkv_int8, slot->out_int8, slot->fc1_int8, slot->fc2_int8,
            slot->qkv_scales, slot->out_scales, slot->fc1_scales,
            slot->fc2_scales};
        return field < STREAM_SOURCES_MAX ? int8[field] : NULL;
    }
    if (field == STREAM_QKV) return slot->qkv;
    if (field == STREAM_OUT) return slot->out;
    if (field == STREAM_FC1) return slot->fc1;
    if (field == STREAM_FC2) return slot->fc2;
    return NULL;
}

typedef struct {
    h3_dit *dit;
    unsigned layer;
    unsigned slot;
    int ok;
    uint64_t bytes;
    double seconds;
    char error[512];
} h3_dit_stream_job;

static int read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    h3_dit_block *slot = &job->dit->stream_slots[job->slot];
    double started = stream_now();
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    int int8 = job->dit->stream_int8;
    for (unsigned index = 0; index < layer->count; index++) {
        const h3_dit_stream_source *source = &layer->sources[index];
        h3_gpu_tensor *target = stream_slot_target(slot, source->field);
        size_t item = !int8 ? sizeof(uint16_t) :
            source->field >= STREAM_MATRICES ? sizeof(float) : 1;
        if (!target || !(int8 ?
                h3_gpu_tensor_stream_file(
                    target, source->path, source->file_offset,
                    source->elements, job->error, sizeof(job->error)) :
                h3_gpu_tensor_stream_file_bf16(
                    target, source->path, source->file_offset,
                    source->elements, job->error, sizeof(job->error)))) {
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error),
                         "invalid BF16 streaming destination");
            job->ok = 0;
            break;
        }
        job->bytes += (uint64_t)source->elements * item;
    }
    job->seconds = stream_now() - started;
    return job->ok;
}

static void *read_stream_layer_thread(void *opaque) {
    read_stream_layer(opaque);
    return NULL;
}

static int quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->fc1_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
    block->fc2_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    }
    return 1;
}

static int quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->qkv_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_qkv) free_tensor(&block->qkv);
    return 1;
}

static int quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_attention_out) free_tensor(&block->out);
    return 1;
}

/* the delta path, shared with the AdaLN precompute
 * (h3_dit_schedule.c) through h3_lora_dispatch_branch. This wrapper only
 * supplies this DiT's own scratch tensors and the "LoRA" label that keeps its
 * dispatch failures distinguishable from the AdaLN ones. */
static int lora_branch(h3_dit *dit, const h3_lora_site *site,
                       h3_gpu_tensor *y, const h3_gpu_tensor *x,
                       uint32_t rows, uint32_t input_dim, uint32_t output_dim,
                       char *error, size_t error_size) {
    /* air-int4: the scratch may be sized on text rows (see lora_flags_done);
     * a dispatch that does not fit must fail loudly, never write past it. */
    if (site && site->count && (!dit->lora_delta || !dit->lora_hidden ||
        (size_t)rows * output_dim > h3_gpu_tensor_elements(dit->lora_delta))) {
        fail(error, error_size, "LoRA branch scratch too small (%u rows x %u)",
             rows, output_dim);
        return 0;
    }
    for (unsigned b = 0; site && b < site->count; b++)
        if ((size_t)rows * site->branches[b].rank >
            h3_gpu_tensor_elements(dit->lora_hidden)) {
            fail(error, error_size, "LoRA branch scratch too small (%u rows,"
                 " rank %u)", rows, site->branches[b].rank);
            return 0;
        }
    return h3_lora_dispatch_branch(dit->gpu, site, y, x, dit->lora_hidden,
                                   dit->lora_delta, rows, input_dim,
                                   output_dim, "LoRA", error, error_size);
}

/* UnifiedForge debug: H3_LORA_PROBE=1 measures, once per label, how much the
 * LoRA branch actually changes y (submit/readback around the branch). */
static int lora_branch_probe(h3_dit *dit, const h3_lora_site *site,
                             h3_gpu_tensor *y, const h3_gpu_tensor *x,
                             uint32_t rows, uint32_t input_dim,
                             uint32_t output_dim, const char *label,
                             char *error, size_t error_size) {
    static char done[8][48];
    static int done_count = 0;
    int want = getenv("H3_LORA_PROBE") && site->count && done_count < 8;
    for (int i = 0; want && i < done_count; i++)
        if (!strcmp(done[i], label)) want = 0;
    if (!want)
        return lora_branch(dit, site, y, x, rows, input_dim, output_dim,
                           error, error_size);
    snprintf(done[done_count++], sizeof(done[0]), "%s", label);
    size_t n = (size_t)rows * output_dim;
    if (n > ((size_t)1 << 22)) n = (size_t)1 << 22;
    float *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    float *d = malloc(n * sizeof(float));
    uint16_t *raw = malloc(n * sizeof(uint16_t));
    int st[6] = {0};
    int ok = a && b && d && raw &&
             (st[0] = h3_gpu_submit(dit->gpu)) &&
             (st[1] = h3_gpu_tensor_read_bf16(y, raw, n)) &&
             (st[2] = h3_gpu_begin(dit->gpu)) &&
             lora_branch(dit, site, y, x, rows, input_dim, output_dim,
                         error, error_size);
    if (ok) for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)raw[i] << 16; memcpy(&a[i], &u, 4); }
    ok = ok && (st[3] = h3_gpu_submit(dit->gpu)) &&
         (st[4] = h3_gpu_tensor_read_bf16(y, raw, n));
    if (ok) for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)raw[i] << 16; memcpy(&b[i], &u, 4); }
    ok = ok && h3_gpu_tensor_read_bf16(dit->lora_delta, raw, n);
    if (ok) for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)raw[i] << 16; memcpy(&d[i], &u, 4); }
    ok = ok && (st[5] = h3_gpu_begin(dit->gpu));
    if (!ok) fprintf(stderr, "h3 probe steps: %d %d %d %d %d %d (%s)\n",
                     st[0], st[1], st[2], st[3], st[4], st[5],
                     h3_gpu_error(dit->gpu));
    free(raw);
    if (ok) {
        double ya = 0, dy = 0, dd = 0;
        for (size_t i = 0; i < n; i++) {
            ya += (double)a[i] * a[i];
            dy += (double)(b[i] - a[i]) * (b[i] - a[i]);
            dd += (double)d[i] * d[i];
        }
        fprintf(stderr, "h3 probe %s: |y|=%.4g |y_after-y_before|=%.4g "
                "|delta buffer|=%.4g (n=%zu)\n", label, sqrt(ya), sqrt(dy),
                sqrt(dd), n);
    } else {
        fprintf(stderr, "h3 probe %s: failed\n", label);
    }
    free(a); free(b); free(d);
    return ok;
}

static int run_refiner_block(h3_dit *dit, const h3_dit_block *weight,
                             h3_gpu_tensor *hidden, h3_gpu_tensor *norm,
                             h3_gpu_tensor *qkv, h3_gpu_tensor *query,
                             h3_gpu_tensor *key, h3_gpu_tensor *value,
                             h3_gpu_tensor *heads, h3_gpu_tensor *branch,
                             h3_gpu_tensor *fc1, h3_gpu_tensor *activated,
                             char *error, size_t error_size) {
    uint32_t rows = dit->text_rows;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm1, rows,
                             HIDDEN, 1e-5f), "refiner attention norm");
    OP(h3_gpu_linear_bf16(dit->gpu, qkv, norm, weight->qkv, NULL, rows,
                           HIDDEN, INNER * 3), "refiner QKV");
    if (!lora_branch(dit, &weight->lora_qkv, qkv, norm, rows, HIDDEN,
                     INNER * 3, error, error_size)) return 0;
    OP(h3_gpu_grouped_qkv_rope_bf16(
                             dit->gpu, query, key, value, qkv, weight->q_norm,
                             weight->k_norm, weight->q_norm, weight->q_norm,
                             rows, HEADS, HEAD_DIM, 0, 1e-5f),
       "refiner QK norm");
    OP(h3_gpu_sdpa_bf16(dit->gpu, heads, query, key, value, rows, HEADS,
                         HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "refiner attention");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, heads, weight->out, NULL, rows,
                           INNER, HIDDEN), "refiner attention output");
    if (!lora_branch(dit, &weight->lora_out, branch, heads, rows, INNER,
                     HIDDEN, error, error_size)) return 0;
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner attention residual");
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm2, rows,
                             HIDDEN, 1e-5f), "refiner MLP norm");
    OP(h3_gpu_linear_bf16(dit->gpu, fc1, norm, weight->fc1, NULL, rows,
                           HIDDEN, FFN * 2), "refiner MLP input");
    if (!lora_branch(dit, &weight->lora_fc1, fc1, norm, rows, HIDDEN,
                     FFN * 2, error, error_size)) return 0;
    OP(h3_gpu_swiglu_bf16(dit->gpu, activated, fc1, rows, FFN),
       "refiner SwiGLU");
    OP(h3_gpu_linear_bf16(dit->gpu, branch, activated, weight->fc2, NULL,
                           rows, FFN, HIDDEN), "refiner MLP output");
    if (!lora_branch(dit, &weight->lora_fc2, branch, activated, rows, FFN,
                     HIDDEN, error, error_size)) return 0;
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner MLP residual");
#undef OP
    return 1;
}

static int refine_text(h3_dit *dit, const h3_text_embedding *text,
                       char *error, size_t error_size) {
    h3_gpu_tensor *source = h3_gpu_tensor_from_bf16(
        dit->gpu, text->values, text->tokens * TEXT_DIM);
    h3_gpu_tensor *condition_w = bf2(dit, "condition_proj.weight", HIDDEN,
                                     TEXT_DIM, error, error_size);
    h3_gpu_tensor *condition_b = bf1(dit, "condition_proj.bias", HIDDEN,
                                     error, error_size);
    h3_dit_block refiner[2];
    memset(refiner, 0, sizeof(refiner));
    h3_gpu_tensor *final_norm = NULL;
    h3_gpu_tensor *norm = NULL, *qkv = NULL, *query = NULL, *key = NULL;
    h3_gpu_tensor *value = NULL, *heads = NULL, *branch = NULL, *fc1 = NULL;
    h3_gpu_tensor *activated = NULL;
    int ok = source && condition_w && condition_b &&
        load_block(dit, &refiner[0], "token_refiner.blocks.0.",
                   error, error_size) &&
        load_block(dit, &refiner[1], "token_refiner.blocks.1.",
                   error, error_size);
    if (ok) final_norm = bf1(dit, "token_refiner.final_norm.weight", HIDDEN,
                             error, error_size);
    size_t rows = dit->text_rows;
    if (ok && final_norm) {
        dit->refined_text = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        norm = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        qkv = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER * 3);
        query = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        key = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        value = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        heads = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        branch = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        fc1 = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN * 2);
        activated = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN);
        ok = dit->refined_text && norm && qkv && query && key && value &&
             heads && branch && fc1 && activated;
    }
    if (!ok) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate token-refiner tensors: %s",
                 h3_gpu_error(dit->gpu));
        goto cleanup;
    }
    ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                "begin token refinement") &&
         gpu_op(dit, h3_gpu_linear_bf16(
             dit->gpu, dit->refined_text, source, condition_w, condition_b,
             dit->text_rows, TEXT_DIM, HIDDEN), error, error_size,
             "condition projection") &&
         run_refiner_block(dit, &refiner[0], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         run_refiner_block(dit, &refiner[1], dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size) &&
         gpu_op(dit, h3_gpu_rms_norm_bf16(
             dit->gpu, dit->refined_text, dit->refined_text, final_norm,
             dit->text_rows, HIDDEN, 1e-5f), error, error_size,
             "refiner final norm") &&
         gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "submit token refinement");
cleanup:
    free_tensor(&source);
    free_tensor(&condition_w);
    free_tensor(&condition_b);
    free_block(&refiner[0]);
    free_block(&refiner[1]);
    free_tensor(&final_norm);
    free_tensor(&norm);
    free_tensor(&qkv);
    free_tensor(&query);
    free_tensor(&key);
    free_tensor(&value);
    free_tensor(&heads);
    free_tensor(&branch);
    free_tensor(&fc1);
    free_tensor(&activated);
    return ok;
}

static int prepare_rope(h3_dit *dit, char *error, size_t error_size) {
    h3_gpu_tensor *inverse_tensor = f1(dit, "rope.inv_freq", ROPE_FREQS,
                                       error, error_size);
    float inverse[ROPE_FREQS];
    if (!inverse_tensor ||
        !h3_gpu_tensor_read_f32(inverse_tensor, inverse, ROPE_FREQS)) {
        free_tensor(&inverse_tensor);
        if (!error || !*error) fail(error, error_size, "cannot read RoPE frequencies");
        return 0;
    }
    free_tensor(&inverse_tensor);
    float spatial_scale = dit->spatial_rope_scale;
    size_t count = (size_t)dit->sequence * ROPE_HALF;
    size_t reduced_count = dit->token_reduction ?
        (size_t)dit->reduced_sequence * ROPE_HALF : 0;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    float *reduced_cosines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_cosines)) : NULL;
    float *reduced_sines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_sines)) : NULL;
    if (!cosines || !sines ||
        (reduced_count && (!reduced_cosines || !reduced_sines))) {
        free(cosines);
        free(sines);
        free(reduced_cosines);
        free(reduced_sines);
        fail(error, error_size, "out of memory allocating DiT RoPE tables");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++) {
        float axes[] = {(float)dit->layout.positions[row].t,
                        (float)dit->layout.positions[row].h * spatial_scale,
                        (float)dit->layout.positions[row].w * spatial_scale};
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                cosines[index] = cosf(angle);
                sines[index] = sinf(angle);
            }
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        uint32_t first, second;
        token_pool_sources(dit, row, &first, &second);
        float axes[] = {
            (float)((dit->layout.positions[first].t +
                     dit->layout.positions[second].t) * 0.5),
            (float)((dit->layout.positions[first].h +
                     dit->layout.positions[second].h) * 0.5) * spatial_scale,
            (float)((dit->layout.positions[first].w +
                     dit->layout.positions[second].w) * 0.5) * spatial_scale
        };
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                reduced_cosines[index] = cosf(angle);
                reduced_sines[index] = sinf(angle);
            }
        }
    }
    h3_gpu_tensor *cos_f32 = h3_gpu_tensor_from_f32(dit->gpu, cosines, count);
    h3_gpu_tensor *sin_f32 = h3_gpu_tensor_from_f32(dit->gpu, sines, count);
    h3_gpu_tensor *reduced_cos_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_cosines, reduced_count) : NULL;
    h3_gpu_tensor *reduced_sin_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_sines, reduced_count) : NULL;
    free(cosines);
    free(sines);
    free(reduced_cosines);
    free(reduced_sines);
    dit->rope_cos = h3_gpu_tensor_new_bf16(dit->gpu, count);
    dit->rope_sin = h3_gpu_tensor_new_bf16(dit->gpu, count);
    if (reduced_count) {
        dit->reduced_rope_cos = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
        dit->reduced_rope_sin = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
    }
    int ok = cos_f32 && sin_f32 && dit->rope_cos && dit->rope_sin &&
        (!reduced_count || (reduced_cos_f32 && reduced_sin_f32 &&
                            dit->reduced_rope_cos &&
                            dit->reduced_rope_sin));
    if (ok) {
        ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "begin RoPE setup") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_cos, cos_f32, (uint32_t)count),
                 error, error_size, "RoPE cosine cast") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_sin, sin_f32, (uint32_t)count),
                 error, error_size, "RoPE sine cast");
        if (ok && reduced_count) {
            ok = gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_cos, reduced_cos_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE cosine cast") &&
                 gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_sin, reduced_sin_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE sine cast");
        }
        if (ok) ok =
             gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit RoPE setup");
    } else if (!error || !*error) {
        fail(error, error_size, "cannot allocate DiT RoPE buffers: %s",
             h3_gpu_error(dit->gpu));
    }
    free_tensor(&cos_f32);
    free_tensor(&sin_f32);
    free_tensor(&reduced_cos_f32);
    free_tensor(&reduced_sin_f32);
    return ok;
}

static int prepare_maps(h3_dit *dit, const h3_text_embedding *text,
                        char *error, size_t error_size) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    dit->row_maps = calloc((size_t)steps, sizeof(*dit->row_maps));
    if (dit->token_reduction)
        dit->reduced_row_maps = calloc((size_t)steps,
                                       sizeof(*dit->reduced_row_maps));
    dit->final_audio_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_audio_maps));
    dit->final_video_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_video_maps));
    uint32_t *rows = malloc((size_t)dit->sequence * sizeof(*rows));
    uint32_t *reduced = dit->token_reduction ?
        malloc((size_t)dit->reduced_sequence * sizeof(*reduced)) : NULL;
    uint32_t audio_map_rows = dit->audio_rows ? dit->audio_rows : 1;
    uint32_t *audio = malloc((size_t)audio_map_rows * sizeof(*audio));
    uint32_t *video = malloc((size_t)dit->video_rows * sizeof(*video));
    if (!dit->row_maps || !dit->final_audio_maps || !dit->final_video_maps ||
        (dit->token_reduction && (!dit->reduced_row_maps || !reduced)) ||
        !rows || !audio || !video) {
        fail(error, error_size, "out of memory allocating modulation row maps");
        free(rows); free(reduced); free(audio); free(video);
        return 0;
    }
    for (int step = 0; step < steps; step++) {
        if (!h3_dit_schedule_row_map(dit->schedule, step, &dit->layout,
                                     text->tags, text->tokens, rows,
                                     dit->sequence)) {
            fail(error, error_size, "cannot construct modulation row map");
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
        if (step == 0 && getenv("H3_CONTROL_DUMP") && !dit->dump_row_map) {
            dit->dump_row_map = malloc((size_t)dit->sequence * sizeof(*rows));
            if (dit->dump_row_map)
                memcpy(dit->dump_row_map, rows,
                       (size_t)dit->sequence * sizeof(*rows));
        }
        if (dit->token_reduction) {
            for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
                uint32_t first, second;
                token_pool_sources(dit, row, &first, &second);
                (void)second;
                reduced[row] = rows[first];
            }
            dit->reduced_row_maps[step] = h3_gpu_tensor_from_u32(
                dit->gpu, reduced, dit->reduced_sequence);
        }
        uint32_t audio_row = h3_dit_schedule_audio_row(dit->schedule, step);
        uint32_t video_row = h3_dit_schedule_video_row(dit->schedule, step);
        for (uint32_t index = 0; index < audio_map_rows; index++)
            audio[index] = audio_row;
        for (uint32_t index = 0; index < dit->video_rows; index++)
            video[index] = video_row;
        dit->row_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, rows, dit->sequence);
        dit->final_audio_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, audio, audio_map_rows);
        dit->final_video_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_rows);
        if (!dit->row_maps[step] ||
            (dit->token_reduction && !dit->reduced_row_maps[step]) ||
            !dit->final_audio_maps[step] ||
            !dit->final_video_maps[step]) {
            fail(error, error_size, "cannot allocate modulation row maps: %s",
                 h3_gpu_error(dit->gpu));
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
    }
    free(rows); free(reduced); free(audio); free(video);
    return 1;
}

static int prepare_projection_maps(h3_dit *dit, char *error,
                                   size_t error_size) {
    unsigned video_segments = 0, audio_segments = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        h3_segment_kind kind = dit->layout.segments[index].kind;
        if (kind == H3_SEG_COND || kind == H3_SEG_REF_IMAGE ||
            kind == H3_SEG_VIDEO)
            video_segments++;
        else if (kind != H3_SEG_TEXT)
            audio_segments++;
    }
    uint32_t *video = video_segments > 1 ?
        malloc((size_t)dit->video_total_rows * sizeof(*video)) : NULL;
    uint32_t *audio = audio_segments > 1 ?
        malloc((size_t)dit->audio_total_rows * sizeof(*audio)) : NULL;
    if ((video_segments > 1 && !video) || (audio_segments > 1 && !audio)) {
        free(video); free(audio);
        fail(error, error_size, "out of memory allocating projection maps");
        return 0;
    }
    size_t video_offset = 0, audio_offset = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        const h3_segment *segment = &dit->layout.segments[index];
        size_t rows = segment->stop - segment->start;
        if (segment->kind == H3_SEG_COND ||
            segment->kind == H3_SEG_REF_IMAGE ||
            segment->kind == H3_SEG_VIDEO) {
            for (size_t row = 0; video && row < rows; row++)
                video[video_offset + row] = (uint32_t)(segment->start + row);
            video_offset += rows;
        } else if (segment->kind != H3_SEG_TEXT) {
            for (size_t row = 0; audio && row < rows; row++)
                audio[audio_offset + row] = (uint32_t)(segment->start + row);
            audio_offset += rows;
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        free(video); free(audio);
        fail(error, error_size, "projection map rows are inconsistent");
        return 0;
    }
    if (video)
        dit->video_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_total_rows);
    if (audio)
        dit->audio_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_total_rows);
    free(video); free(audio);
    if ((video_segments > 1 && !dit->video_projection_map) ||
        (audio_segments > 1 && !dit->audio_projection_map)) {
        fail(error, error_size, "cannot allocate projection map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int prepare_token_reduction_maps(h3_dit *dit, char *error,
                                        size_t error_size) {
    if (!dit->token_reduction) return 1;
    size_t pair_count = (size_t)dit->reduced_sequence * 2;
    uint32_t *pairs = malloc(pair_count * sizeof(*pairs));
    uint32_t *baseline_indices = malloc(
        (size_t)dit->reduced_sequence * sizeof(*baseline_indices));
    uint32_t *parents = malloc((size_t)dit->sequence * sizeof(*parents));
    if (!pairs || !baseline_indices || !parents) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size,
             "out of memory allocating token-reduction maps");
        return 0;
    }
    uint32_t baseline_row = 0;
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        token_pool_sources(dit, row, &pairs[(size_t)row * 2],
                           &pairs[(size_t)row * 2 + 1]);
        baseline_indices[row] =
            row >= dit->video_target_start &&
            pairs[(size_t)row * 2] != pairs[(size_t)row * 2 + 1] ?
                baseline_row++ : UINT32_MAX;
    }
    if (baseline_row != dit->token_baseline_rows) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size, "token-reduction baseline map is inconsistent");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++)
        parents[row] = token_reduced_parent(dit, row);
    dit->token_pool_pairs = h3_gpu_tensor_from_u32(
        dit->gpu, pairs, pair_count);
    dit->token_baseline_indices = h3_gpu_tensor_from_u32(
        dit->gpu, baseline_indices, dit->reduced_sequence);
    dit->token_expand_parents = h3_gpu_tensor_from_u32(
        dit->gpu, parents, dit->sequence);
    free(pairs);
    free(baseline_indices);
    free(parents);
    if (!dit->token_pool_pairs || !dit->token_baseline_indices ||
        !dit->token_expand_parents) {
        fail(error, error_size,
             "cannot allocate token-reduction map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void configure_active_blocks(h3_dit *dit, unsigned active) {
    memset(dit->block_active, 1, sizeof(dit->block_active));
    dit->active_block_count = active;
    unsigned skipped = H3_DIT_BLOCKS - active;
    for (unsigned index = 0; index < skipped; index++) {
        unsigned block = ((2 * index + 1) * H3_DIT_BLOCKS) / (2 * skipped);
        if (block == 0) block = 1;
        if (block >= H3_DIT_BLOCKS - 1) block = H3_DIT_BLOCKS - 2;
        dit->block_active[block] = 0;
    }
}

static unsigned first_active_block(const h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static unsigned next_active_block(const h3_dit *dit, unsigned current) {
    for (unsigned block = current + 1; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static void configure_gate_ranked_blocks(h3_dit *dit) {
    const char *policy = getenv("H3_DIT_LAYER_POLICY");
    if ((policy && !strcmp(policy, "uniform")) ||
        dit->active_block_count == H3_DIT_BLOCKS) return;
    typedef struct { unsigned block; double score; } block_score;
    /* The first two and final blocks establish/close the residual stream.
     * Block 1 has a small gate but proved structurally essential in decoded
     * A/B renders, so magnitude ranking must not treat it as disposable. */
    block_score scores[H3_DIT_BLOCKS - 3];
    for (unsigned block = 2; block + 1 < H3_DIT_BLOCKS; block++) {
        double score = h3_dit_schedule_gate_score(dit->schedule, block);
        if (score < 0.0) return;
        scores[block - 2] = (block_score){block, score};
    }
    unsigned count = H3_DIT_BLOCKS - 3;
    for (unsigned left = 0; left < count; left++) {
        unsigned least = left;
        for (unsigned right = left + 1; right < count; right++)
            if (scores[right].score < scores[least].score) least = right;
        block_score temporary = scores[left];
        scores[left] = scores[least];
        scores[least] = temporary;
    }
    memset(dit->block_active, 1, sizeof(dit->block_active));
    unsigned skipped = H3_DIT_BLOCKS - dit->active_block_count;
    for (unsigned index = 0; index < skipped; index++)
        dit->block_active[scores[index].block] = 0;
    if (getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: gate-ranked DiT skips");
        for (unsigned index = 0; index < skipped; index++)
            fprintf(stderr, " %u(%.4g)", scores[index].block,
                    scores[index].score);
        fputc('\n', stderr);
    }
}

/* accel-lora-merge (default on, H3_LORA_MERGE=0 disables): fold every branch of a site into its
 * resident bf16 base weight, W[out,in] += B[out,r] * A[r,in] (A already
 * carries strength * alpha/rank), before the weight is quantized to int8.
 * Exactly the arithmetic of an offline fused checkpoint, done at load for the
 * strength in this run. The branch is then dropped, so the denoise loop takes
 * the no-LoRA fused int8 paths. Only for resident weights: streaming
 * overwrites the weight buffers every evaluation. */
static h3_gpu_tensor *merge_scratch;
static int merge_site(h3_dit *dit, h3_lora_site *site, h3_gpu_tensor *weight,
                      uint32_t out_dim, uint32_t in_dim, const char *label,
                      char *error, size_t error_size) {
    if (!site->count) return 1;
    size_t elements = (size_t)out_dim * in_dim;
    if (!merge_scratch) {
        merge_scratch = h3_gpu_tensor_new_bf16(dit->gpu, (size_t)FFN * 2 * HIDDEN);
        if (!merge_scratch) {
            fail(error, error_size, "LoRA merge scratch: %s", h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    for (unsigned index = 0; index < site->count; index++) {
        h3_lora_branch *branch = &site->branches[index];
        uint32_t rank = branch->rank;
        size_t a_elements = (size_t)rank * in_dim;
        uint16_t *a = malloc(a_elements * sizeof(*a));
        uint16_t *at = malloc(a_elements * sizeof(*at));
        if (!a || !at || !h3_gpu_tensor_read_bf16(branch->a, a, a_elements)) {
            free(a); free(at);
            fail(error, error_size, "LoRA merge %s: cannot read A", label);
            return 0;
        }
        for (uint32_t r = 0; r < rank; r++)
            for (uint32_t c = 0; c < in_dim; c++)
                at[(size_t)c * rank + r] = a[(size_t)r * in_dim + c];
        h3_gpu_tensor *a_t = h3_gpu_tensor_new_bf16(dit->gpu, a_elements);
        int ok = a_t && h3_gpu_tensor_write_bf16(a_t, at, a_elements) &&
            h3_gpu_begin(dit->gpu) &&
            /* rows = out_dim: delta[o, :] = B[o, :] * A, as a linear whose
             * weight is A^T laid out [in_dim, rank] */
            h3_gpu_linear_bf16(dit->gpu, merge_scratch, branch->b, a_t, NULL,
                               out_dim, rank, in_dim) &&
            h3_gpu_add_bf16(dit->gpu, weight, weight, merge_scratch, (uint32_t)elements) &&
            h3_gpu_submit(dit->gpu);
        free(a); free(at);
        h3_gpu_tensor_free(a_t);
        if (!ok) {
            fail(error, error_size, "LoRA merge %s: %s", label, h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    h3_lora_site_free(site);
    return 1;
}

static int merge_block_loras(h3_dit *dit, h3_dit_block *block,
                             char *error, size_t error_size) {
    return merge_site(dit, &block->lora_qkv, block->qkv, INNER * 3, HIDDEN,
                      "qkv", error, error_size) &&
           merge_site(dit, &block->lora_out, block->out, HIDDEN, INNER,
                      "out", error, error_size) &&
           merge_site(dit, &block->lora_fc1, block->fc1, FFN * 2, HIDDEN,
                      "fc1", error, error_size) &&
           merge_site(dit, &block->lora_fc2, block->fc2, HIDDEN, FFN,
                      "fc2", error, error_size);
}

/* quant: offline int8 checkpoint.
 *
 * <component>/transformer_int8/block-NN.safetensors holds, per block, the four
 * projections exactly as the runtime quantizer produces them (row-wise
 * symmetric int8, f32 scale per output row):
 *   blocks.N.attn.qkv_proj.weight  I8 [21504, 5376]  + .weight_scale F32
 *   blocks.N.attn.out_proj.weight  I8 [5376, 7168]   + .weight_scale F32
 *   blocks.N.mlp.fc1.weight        I8 [28672, 5376]  + .weight_scale F32
 *   blocks.N.mlp.fc2.weight        I8 [5376, 14336]  + .weight_scale F32
 * Everything else (norms, refiner, embedders) still comes from the original
 * checkpoint. Metadata: h3_quant=int8-row, h3_quant_version=1 and
 * source_fnv64, a fingerprint of the original BF16 tensors (FNV-1a 64 over
 * name, first 64 KiB and last 64 KiB of each of the four), so a file made from
 * another checkpoint is refused instead of silently used.
 * H3_QUANTIZED=0 disables, H3_QUANTIZED_DIR overrides the directory.
 * H3_EXPORT_INT8_DIR=DIR writes the runtime-quantized blocks in this format
 * (diagnostic: proves the offline quantizer bit-exact). */

static const char *const QUANT_SUFFIX[4] = {
    "attn.qkv_proj.weight", "attn.out_proj.weight",
    "mlp.fc1.weight", "mlp.fc2.weight"
};

static void quant_shape(unsigned which, uint64_t *rows, uint64_t *columns) {
    static const uint64_t r[4] = {INNER * 3, HIDDEN, FFN * 2, HIDDEN};
    static const uint64_t c[4] = {HIDDEN, INNER, HIDDEN, FFN};
    *rows = r[which];
    *columns = c[which];
}

static uint64_t quant_fnv64(uint64_t hash, const void *data, size_t bytes) {
    const unsigned char *p = data;
    for (size_t i = 0; i < bytes; i++) {
        hash ^= p[i];
        hash *= UINT64_C(0x100000001b3);
    }
    return hash;
}

static int quant_source_fingerprint(h3_dit *dit, unsigned block,
                                    char out[17]) {
    enum { SAMPLE = 64 * 1024 };
    unsigned char *buffer = malloc(SAMPLE);
    if (!buffer) return 0;
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    int ok = 1;
    for (unsigned which = 0; ok && which < 4; which++) {
        char name[160];
        snprintf(name, sizeof(name), "blocks.%u.%s", block,
                 QUANT_SUFFIX[which]);
        const h3_st_header *header = NULL;
        const h3_st_tensor *tensor = h3_weight_find(dit->weights, name,
                                                    &header);
        if (!tensor || !header) { ok = 0; break; }
        hash = quant_fnv64(hash, name, strlen(name));
        uint64_t size = tensor->data_end - tensor->data_begin;
        uint64_t take = size < SAMPLE ? size : SAMPLE;
        uint64_t offsets[2] = {tensor->file_offset,
                               tensor->file_offset + size - take};
        int fd = open(header->path, O_RDONLY);
        if (fd < 0) { ok = 0; break; }
        for (int part = 0; ok && part < 2; part++) {
            if (pread(fd, buffer, (size_t)take, (off_t)offsets[part]) !=
                (ssize_t)take) ok = 0;
            else hash = quant_fnv64(hash, buffer, (size_t)take);
        }
        close(fd);
    }
    free(buffer);
    snprintf(out, 17, "%016llx", (unsigned long long)hash);
    return ok;
}

/* Finds the offline checkpoint: H3_QUANTIZED_DIR, or <component>/
 * transformer_int8 / transformer_int4 next to transformer/. H3_QUANT=int8 or
 * int4 picks one; unset prefers int8 and falls back to int4. Reads the kind
 * (and int4 group) from the first active block's metadata. */
static int quant_find_dir(h3_dit *dit) {
    const char *flag = getenv("H3_QUANTIZED");
    if (flag && !strcmp(flag, "0")) return 0;
    const char *want = getenv("H3_QUANT");
    if (want && (!strcmp(want, "bf16") || !strcmp(want, "0"))) return 0;
    const char *override = getenv("H3_QUANTIZED_DIR");
    char candidates[2][4096];
    int count = 0;
    if (override && *override) {
        snprintf(candidates[count++], sizeof(candidates[0]), "%s", override);
    } else {
        const h3_st_header *header = NULL;
        if (!h3_weight_find(dit->weights, "blocks.0.attn.qkv_proj.weight",
                            &header) || !header || !header->path) return 0;
        char path[4000];
        snprintf(path, sizeof(path), "%s", header->path);
        char *slash = strrchr(path, '/');
        if (!slash) return 0;
        *slash = '\0';               /* .../transformer */
        int int4_first = want && !strcmp(want, "int4");
        int only = want && (!strcmp(want, "int4") || !strcmp(want, "int8"));
        snprintf(candidates[count++], sizeof(candidates[0]), "%s_%s", path,
                 int4_first ? "int4" : "int8");
        if (!only)
            snprintf(candidates[count++], sizeof(candidates[0]), "%s_int4",
                     path);
    }
    for (int index = 0; index < count; index++) {
        char first[4200];
        snprintf(first, sizeof(first), "%s/block-%02u.safetensors",
                 candidates[index], first_active_block(dit));
        h3_st_header header;
        char error[256];
        if (!h3_st_read_header(first, &header, error, sizeof(error)))
            continue;
        const char *kind = h3_st_metadata(&header, "h3_quant");
        int found = 0;
        if (kind && !strcmp(kind, "int8-row")) {
            dit->quant_bits = 8;
            dit->int4_group = 0;
            found = 1;
        } else if (kind && (!strcmp(kind, "int4-g64") ||
                            !strcmp(kind, "int4-g128"))) {
            dit->quant_bits = 4;
            dit->int4_group = !strcmp(kind, "int4-g64") ? 64 : 128;
            found = 1;
        }
        h3_st_free_header(&header);
        if (found) {
            snprintf(dit->quantized_dir, sizeof(dit->quantized_dir), "%s",
                     candidates[index]);
            return 1;
        }
    }
    return 0;
}

/* quant-fused: offline int8 folders with speed LoRAs merged in.
 *
 * <component>/transformer_int8__<label>/ holds the same files as
 * transformer_int8/, written by the runtime export (H3_EXPORT_INT8_DIR) of a
 * run whose ungated LoRA set was merged at load: the bytes the merge +
 * runtime int8 path produces, so a run with the same set gives the same
 * video. Extra metadata: fused_lora_key (what is matched), fused_loras (the
 * readable list), fused_label. The key lists, in order, each LoRA file by
 * content (size + FNV-1a 64 over its first and last MiB, not its path) and
 * its strength. Order matters: the merge adds the deltas in BF16 one after
 * another. H3_FUSED=0 disables. */
static int lora_file_fingerprint(const char *path, char *out, size_t size) {
    enum { SAMPLE = 1024 * 1024 };
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat info;
    if (fstat(fd, &info) != 0) { close(fd); return 0; }
    uint64_t length = (uint64_t)info.st_size;
    uint64_t take = length < SAMPLE ? length : SAMPLE;
    unsigned char *buffer = malloc(SAMPLE);
    int ok = buffer != NULL;
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    uint64_t offsets[2] = {0, length - take};
    for (int part = 0; ok && part < 2; part++) {
        if (pread(fd, buffer, (size_t)take, (off_t)offsets[part]) !=
            (ssize_t)take) ok = 0;
        else hash = quant_fnv64(hash, buffer, (size_t)take);
    }
    free(buffer);
    close(fd);
    if (ok) snprintf(out, size, "%llx-%016llx", (unsigned long long)length,
                     (unsigned long long)hash);
    return ok;
}

/* key = "<fingerprint>*<strength>;..." in set order; 0 when the set is
 * empty, gated (from_sigma) or unreadable. readable = "name*strength; ...". */
static int fused_lora_key(const h3_lora_set *loras, size_t count,
                          char *key, size_t size,
                          char *readable, size_t readable_size) {
    if (!loras || !count || count > loras->count) return 0;
    size_t used = 0, shown = 0;
    key[0] = '\0';
    if (readable && readable_size) readable[0] = '\0';
    for (size_t e = 0; e < count; e++) {
        const h3_lora_entry *entry = &loras->entries[e];
        if (entry->from_sigma > 0.0f || !entry->adapter ||
            !entry->adapter->path) return 0;
        char print[64];
        if (!lora_file_fingerprint(entry->adapter->path, print,
                                   sizeof(print))) return 0;
        int n = snprintf(key + used, size - used, "%s%s*%.6g",
                         e ? ";" : "", print, (double)entry->strength);
        if (n < 0 || (size_t)n >= size - used) return 0;
        used += (size_t)n;
        if (readable && readable_size) {
            const char *base = strrchr(entry->adapter->path, '/');
            base = base ? base + 1 : entry->adapter->path;
            n = snprintf(readable + shown, readable_size - shown, "%s%s*%.6g",
                         e ? "; " : "", base, (double)entry->strength);
            if (n > 0 && (size_t)n < readable_size - shown) shown += (size_t)n;
        }
    }
    return 1;
}

/* Looks for <component>/transformer_int8__<label> whose fused_lora_key matches
 * this run's LoRA set. The first match in name order wins. */
static int fused_find_dir(h3_dit *dit, const h3_lora_set *loras) {
    dit->lora_fused = 0;
    dit->fused_label[0] = '\0';
    if (!loras || !loras->count) return 0;
    const char *flag = getenv("H3_FUSED");
    if (flag && !strcmp(flag, "0")) return 0;
    flag = getenv("H3_QUANTIZED");
    if (flag && !strcmp(flag, "0")) return 0;
    const char *want = getenv("H3_QUANT");
    /* air-int4: H3_QUANT=int4 looks for transformer_int4__<label> instead —
     * int4 blocks (attention int8 + MLP int4) with the preset LoRA merged in
     * BF16 before quantizing (fuse_int4.py, the same merge arithmetic). */
    int want_int4 = want && !strcmp(want, "int4");
    if (want && *want && strcmp(want, "int8") && !want_int4) return 0;
    const char *prefix = want_int4 ? "transformer_int4__" : "transformer_int8__";
    unsigned best_group = 0;
    const char *quant_lora = getenv("H3_QUANT_LORA");
    if (quant_lora && !strcmp(quant_lora, "branch")) return 0;
    if (getenv("H3_EXPORT_INT8_DIR") || getenv("H3_QUANTIZED_DIR")) return 0;
    /* exact set first; H3_FUSED_PARTIAL=1 also takes a folder that holds
     * the leading entries (the preset comes first in Pro's argv) and runs
     * the rest as a branch on top of it. */
    const char *partial = getenv("H3_FUSED_PARTIAL");
    size_t lowest = partial && !strcmp(partial, "1") ? 1 : loras->count;
    char keys[8][2048];
    size_t counts[8], key_count = 0;
    for (size_t n = loras->count; n >= lowest && key_count < 8; n--)
        if (fused_lora_key(loras, n, keys[key_count], sizeof(keys[0]), NULL, 0))
            counts[key_count++] = n;
    if (!key_count) return 0;
    const h3_st_header *header = NULL;
    if (!h3_weight_find(dit->weights, "blocks.0.attn.qkv_proj.weight",
                        &header) || !header || !header->path) return 0;
    char component[4000];
    snprintf(component, sizeof(component), "%s", header->path);
    for (int up = 0; up < 2; up++) {          /* file, then transformer/ */
        char *slash = strrchr(component, '/');
        if (!slash) return 0;
        *slash = '\0';
    }
    DIR *directory = opendir(component);
    if (!directory) return 0;
    char best[256] = "";
    size_t best_count = 0;
    struct dirent *item;
    while ((item = readdir(directory)) != NULL) {
        const char *name = item->d_name;
        if (strncmp(name, prefix, 18) || strchr(name, '.'))
            continue;
        char first[4400];
        snprintf(first, sizeof(first), "%s/%s/block-%02u.safetensors",
                 component, name, first_active_block(dit));
        h3_st_header block;
        char error[256];
        if (!h3_st_read_header(first, &block, error, sizeof(error))) continue;
        const char *kind = h3_st_metadata(&block, "h3_quant");
        const char *fused = h3_st_metadata(&block, "fused_lora_key");
        size_t n = 0;
        unsigned group = kind && !strcmp(kind, "int4-g64") ? 64 :
                         kind && !strcmp(kind, "int4-g128") ? 128 : 0;
        int kind_ok = kind && (want_int4 ? group != 0 :
                               !strcmp(kind, "int8-row"));
        for (size_t k = 0; kind_ok && fused && k < key_count; k++)
            if (!strcmp(fused, keys[k])) { n = counts[k]; break; }
        /* the most entries wins, then the first name */
        if (n && (n > best_count ||
                  (n == best_count && strcmp(name, best) < 0))) {
            best_count = n;
            best_group = group;
            snprintf(best, sizeof(best), "%s", name);
            const char *label = h3_st_metadata(&block, "fused_label");
            snprintf(dit->fused_label, sizeof(dit->fused_label), "%s",
                     label && *label ? label : name + 18);
        }
        h3_st_free_header(&block);
    }
    closedir(directory);
    if (!*best) return 0;
    snprintf(dit->quantized_dir, sizeof(dit->quantized_dir), "%s/%s",
             component, best);
    dit->quant_bits = want_int4 ? 4 : 8;
    dit->int4_group = want_int4 ? best_group : 0;
    dit->lora_fused = 1;
    dit->fused_count = best_count;
    dit->block_rest.entries = loras->entries + best_count;
    dit->block_rest.count = loras->count - best_count;
    return 1;
}

/* Reads and validates block-NN.safetensors: kind, version, source
 * fingerprint and every matrix. Per matrix either int8 (w[i] I8 + s[i] F32)
 * or, in an int4 file, int4 (q4[i] U8 [rows, cols/2] + g[i] F16
 * [rows, cols/group] + s[i] F32); w[i] is NULL for an int4 matrix. */
static int quant_open_block(h3_dit *dit, unsigned index, char *path,
                            size_t path_size, h3_st_header *header,
                            const h3_st_tensor *w[4],
                            const h3_st_tensor *s[4],
                            const h3_st_tensor *q4[4],
                            const h3_st_tensor *g[4],
                            const h3_st_tensor *z[4],
                            char *error, size_t error_size) {
    snprintf(path, path_size, "%s/block-%02u.safetensors",
             dit->quantized_dir, index);
    if (!h3_st_read_header(path, header, error, error_size)) return 0;
    char expected[17];
    char want_kind[32];
    if (dit->quant_bits == 4)
        snprintf(want_kind, sizeof(want_kind), "int4-g%u", dit->int4_group);
    else
        snprintf(want_kind, sizeof(want_kind), "int8-row");
    const char *kind = h3_st_metadata(header, "h3_quant");
    const char *version = h3_st_metadata(header, "h3_quant_version");
    const char *source = h3_st_metadata(header, "source_fnv64");
    if (!kind || strcmp(kind, want_kind) || !version ||
        strcmp(version, "1")) {
        fail(error, error_size, "%s: not an h3 %s v1 file", path, want_kind);
        goto failed;
    }
    if (!quant_source_fingerprint(dit, index, expected) || !source ||
        strcmp(source, expected)) {
        fail(error, error_size, "%s was made from a different checkpoint "
             "(source_fnv64 %s, expected %s); re-run the quantizer or set "
             "H3_QUANTIZED=0", path, source ? source : "missing", expected);
        goto failed;
    }
    for (unsigned which = 0; which < 4; which++) {
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        char name[192], extra[208];
        snprintf(name, sizeof(name), "blocks.%u.%s", index,
                 QUANT_SUFFIX[which]);
        snprintf(extra, sizeof(extra), "%s_scale", name);
        s[which] = h3_st_find(header, extra);
        w[which] = h3_st_find(header, name);
        q4[which] = g[which] = z[which] = NULL;
        int scale_ok = s[which] && s[which]->dtype == H3_DTYPE_F32 &&
                       h3_st_tensor_elements(s[which]) == rows;
        if (w[which]) {
            if (w[which]->dtype != H3_DTYPE_I8 || w[which]->ndim != 2 ||
                w[which]->shape[0] != rows || w[which]->shape[1] != columns ||
                !scale_ok) {
                fail(error, error_size, "%s: misshapen %s", path, name);
                goto failed;
            }
            continue;
        }
        if (dit->quant_bits != 4) {
            fail(error, error_size, "%s: missing %s", path, name);
            goto failed;
        }
        uint64_t group = dit->int4_group;
        snprintf(extra, sizeof(extra), "%s_q4", name);
        q4[which] = h3_st_find(header, extra);
        snprintf(extra, sizeof(extra), "%s_gmul", name);
        g[which] = h3_st_find(header, extra);
        snprintf(extra, sizeof(extra), "%s_gzero", name);
        z[which] = h3_st_find(header, extra);
        if (z[which] && (z[which]->dtype != H3_DTYPE_U8 ||
                         h3_st_tensor_elements(z[which]) !=
                             rows * (columns / group))) {
            fail(error, error_size, "%s: misshapen %s", path, extra);
            goto failed;
        }
        if (!q4[which] || q4[which]->dtype != H3_DTYPE_U8 ||
            h3_st_tensor_elements(q4[which]) != rows * columns / 2 ||
            !g[which] || g[which]->dtype != H3_DTYPE_F16 ||
            h3_st_tensor_elements(g[which]) != rows * (columns / group) ||
            !scale_ok) {
            fail(error, error_size, "%s: missing or misshapen int4 %s",
                 path, name);
            goto failed;
        }
    }
    return 1;
failed:
    h3_st_free_header(header);
    return 0;
}

static int prepare_stream_layer_int8(h3_dit *dit, unsigned layer,
                                     char *error, size_t error_size) {
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
    h3_st_header header;
    const h3_st_tensor *w[4], *s[4], *q4[4], *g[4], *z[4];
    if (!quant_open_block(dit, layer, stream->quant_path,
                          sizeof(stream->quant_path), &header, w, s, q4, g,
                          z, error, error_size)) return 0;
    for (unsigned which = 0; which < 4; which++) {
        if (!w[which]) {
            fail(error, error_size, "%s: int4 blocks cannot be streamed yet",
                 stream->quant_path);
            h3_st_free_header(&header);
            return 0;
        }
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        stream->sources[which] = (h3_dit_stream_source){
            stream->quant_path, w[which]->file_offset,
            (size_t)(rows * columns), which};
        stream->sources[4 + which] = (h3_dit_stream_source){
            stream->quant_path, s[which]->file_offset, (size_t)rows,
            STREAM_MATRICES + which};
    }
    stream->count = STREAM_SOURCES_MAX;
    qsort(stream->sources, stream->count, sizeof(stream->sources[0]),
          compare_stream_sources);
    h3_st_free_header(&header);
    return 1;
}

static h3_gpu_tensor *quant_read_bytes(h3_dit *dit, const char *path,
                                       const h3_st_tensor *tensor,
                                       char *error, size_t error_size) {
    size_t bytes = (size_t)(tensor->data_end - tensor->data_begin);
    h3_gpu_tensor *result = h3_gpu_tensor_new_i8(dit->gpu, bytes);
    if (!result) {
        fail(error, error_size, "cannot allocate %s: %s", tensor->name,
             h3_gpu_error(dit->gpu));
        return NULL;
    }
    if (!h3_gpu_tensor_stream_file(result, path, tensor->file_offset, bytes,
                                   error, error_size)) {
        h3_gpu_tensor_free(result);
        return NULL;
    }
    return result;
}

static int load_block_quantized(h3_dit *dit, h3_dit_block *block,
                                unsigned index, char *error,
                                size_t error_size) {
    char path[4200];
    h3_st_header header;
    const h3_st_tensor *wt[4], *st[4], *q4t[4], *gt[4], *zt[4];
    if (!quant_open_block(dit, index, path, sizeof(path), &header, wt, st,
                          q4t, gt, zt, error, error_size)) return 0;
    int ok = 0;
    h3_gpu_tensor **weights[4] = {&block->qkv_int8, &block->out_int8,
                                  &block->fc1_int8, &block->fc2_int8};
    h3_gpu_tensor **scales[4] = {&block->qkv_scales, &block->out_scales,
                                 &block->fc1_scales, &block->fc2_scales};
    for (unsigned which = 0; which < 4; which++) {
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        /* Uncached reads: the GPU copy is the only one worth keeping, so a
         * 32 GB Mac never holds the weights twice (file cache + buffer). */
        *scales[which] = h3_gpu_tensor_new_f32(dit->gpu, (size_t)rows);
        if (!*scales[which] ||
            !h3_gpu_tensor_stream_file(*scales[which], path,
                                       st[which]->file_offset, (size_t)rows,
                                       error, error_size)) {
            if (!error[0])
                fail(error, error_size, "cannot load %s scales: %s", path,
                     h3_gpu_error(dit->gpu));
            goto done;
        }
        if (!wt[which]) {
            block->q4[which] = quant_read_bytes(dit, path, q4t[which],
                                                error, error_size);
            block->gmul[which] = quant_read_bytes(dit, path, gt[which],
                                                  error, error_size);
            if (!block->q4[which] || !block->gmul[which]) goto done;
            if (zt[which]) {
                block->gzero[which] = quant_read_bytes(dit, path, zt[which],
                                                       error, error_size);
                if (!block->gzero[which]) goto done;
            }
            continue;
        }
        *weights[which] = quant_read_bytes(dit, path, wt[which],
                                           error, error_size);
        if (!*weights[which]) goto done;
    }
    ok = 1;
done:
    h3_st_free_header(&header);
    return ok;
}

/* int4: expands the block's int4 matrices into the alternating int8 slot and
 * points `weight` at them. Encoded on the ordered stream right before the
 * block, so the int8 kernels read finished data; the two slots let the next
 * expansion overlap the current block. */
static int expand_block_int4(h3_dit *dit, unsigned block,
                             h3_dit_block *weight, char *error,
                             size_t error_size) {
    h3_dit_block *slot = &dit->int4_slots[dit->int4_slot];
    dit->int4_slot ^= 1u;
    h3_gpu_tensor *targets[4] = {slot->qkv_int8, slot->out_int8,
                                 slot->fc1_int8, slot->fc2_int8};
    h3_gpu_tensor **fields[4] = {&weight->qkv_int8, &weight->out_int8,
                                 &weight->fc1_int8, &weight->fc2_int8};
    const h3_dit_block *source = &dit->blocks[block];
    for (unsigned which = 0; which < 4; which++) {
        if (!source->q4[which]) continue;
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        if (!h3_gpu_expand_int4_int8(dit->gpu, targets[which],
                                     source->q4[which], source->gmul[which],
                                     source->gzero[which],
                                     (uint32_t)rows, (uint32_t)columns,
                                     dit->int4_group)) {
            fail(error, error_size, "int4 expansion of block %u failed: %s",
                 block, h3_gpu_error(dit->gpu));
            return 0;
        }
        *fields[which] = targets[which];
    }
    return 1;
}

static int allocate_int4_slots(h3_dit *dit, char *error,
                               size_t error_size) {
    for (unsigned index = 0; index < 2; index++) {
        h3_dit_block *slot = &dit->int4_slots[index];
        slot->qkv_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)INNER * 3 * HIDDEN);
        slot->out_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)HIDDEN * INNER);
        slot->fc1_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)FFN * 2 * HIDDEN);
        slot->fc2_int8 = h3_gpu_tensor_new_i8(dit->gpu,
                                              (size_t)HIDDEN * FFN);
        if (!slot->qkv_int8 || !slot->out_int8 || !slot->fc1_int8 ||
            !slot->fc2_int8) {
            fail(error, error_size, "cannot allocate int4 expansion slot: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

/* Diagnostic: dump the runtime-quantized block in the offline format. */
static void export_block_int8(h3_dit *dit, h3_dit_block *block,
                              unsigned index) {
    const char *directory = getenv("H3_EXPORT_INT8_DIR");
    if (!directory || !*directory) return;
    const char *only = getenv("H3_EXPORT_INT8_BLOCKS");
    if (only && *only) {
        char token[16];
        snprintf(token, sizeof(token), ",%u,", index);
        char list[512];
        snprintf(list, sizeof(list), ",%s,", only);
        if (!strstr(list, token)) return;
    }
    const h3_gpu_tensor *weights[4] = {block->qkv_int8, block->out_int8,
                                       block->fc1_int8, block->fc2_int8};
    const h3_gpu_tensor *scales[4] = {block->qkv_scales, block->out_scales,
                                      block->fc1_scales, block->fc2_scales};
    for (unsigned which = 0; which < 4; which++)
        if (!weights[which] || !scales[which]) return;
    char source[17];
    if (!quant_source_fingerprint(dit, index, source)) return;
    char json[8192];
    size_t used = (size_t)snprintf(json, sizeof(json),
        "{\"__metadata__\":{\"h3_quant\":\"int8-row\",\"h3_quant_version\":"
        "\"1\",\"source_fnv64\":\"%s\",\"producer\":\"h3 runtime export\"",
        source);
    /* quant-fused: a merged LoRA set makes this a fused folder. */
    char key[2048], readable[2048];
    if (dit->lora_merge &&
        fused_lora_key(dit->loras, dit->loras ? dit->loras->count : 0,
                       key, sizeof(key), readable,
                       sizeof(readable))) {
        const char *label = getenv("H3_FUSED_LABEL");
        used += (size_t)snprintf(json + used, sizeof(json) - used,
            ",\"fused_lora_key\":\"%s\",\"fused_loras\":\"%s\","
            "\"fused_label\":\"%s\"", key, readable,
            label ? label : "");
    }
    used += (size_t)snprintf(json + used, sizeof(json) - used, "}");
    uint64_t offset = 0;
    for (unsigned which = 0; which < 4; which++) {
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        used += (size_t)snprintf(json + used, sizeof(json) - used,
            ",\"blocks.%u.%s\":{\"dtype\":\"I8\",\"shape\":[%llu,%llu],"
            "\"data_offsets\":[%llu,%llu]}"
            ",\"blocks.%u.%s_scale\":{\"dtype\":\"F32\",\"shape\":[%llu],"
            "\"data_offsets\":[%llu,%llu]}",
            index, QUANT_SUFFIX[which], (unsigned long long)rows,
            (unsigned long long)columns, (unsigned long long)offset,
            (unsigned long long)(offset + rows * columns),
            index, QUANT_SUFFIX[which], (unsigned long long)rows,
            (unsigned long long)(offset + rows * columns),
            (unsigned long long)(offset + rows * columns + rows * 4));
        offset += rows * columns + rows * 4;
    }
    used += (size_t)snprintf(json + used, sizeof(json) - used, "}");
    while (used % 8) json[used++] = ' ';
    char path[4200];
    snprintf(path, sizeof(path), "%s/block-%02u.safetensors", directory,
             index);
    FILE *file = fopen(path, "wb");
    if (!file) return;
    uint64_t header_size = used;
    fwrite(&header_size, sizeof(header_size), 1, file);
    fwrite(json, 1, used, file);
    for (unsigned which = 0; which < 4; which++) {
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        fwrite(h3_gpu_tensor_contents(weights[which]), 1,
               (size_t)(rows * columns), file);
        fwrite(h3_gpu_tensor_contents(scales[which]), 4, (size_t)rows, file);
    }
    fclose(file);
}

static int load_core(h3_dit *dit, h3_dit_progress progress, void *opaque,
                     char *error, size_t error_size) {
    /* quant: offline int8 only where the runtime would quantize all four
     * projections itself and nothing needs their BF16 form (merge, A/B). */
    dit->quantized = 0;
    if (dit->lora_fused || quant_find_dir(dit)) {
        int usable = dit->int8_mlp && dit->int8_qkv &&
            dit->int8_attention_out && !dit->keep_bf16_mlp &&
            !dit->keep_bf16_qkv && !dit->keep_bf16_attention_out &&
            !dit->lora_merge && !getenv("H3_EXPORT_INT8_DIR");
        fprintf(stderr, "h3: offline %s weights %s: %s\n",
                dit->lora_fused ? (dit->quant_bits == 4 ? "fused int4" :
                                   "fused int8") :
                dit->quant_bits == 4 ? (dit->int4_group == 64 ?
                    "int4-g64" : "int4-g128") : "int8",
                dit->quantized_dir, usable ? "on" :
                "off (BF16 needed: int8 path disabled, LoRA merge or A/B)");
        dit->quantized = usable;
        if (usable && dit->quant_bits == 4 &&
            !allocate_int4_slots(dit, error, error_size)) return 0;
    }
    for (unsigned index = 0; index < H3_DIT_BLOCKS; index++) {
        if (!dit->block_active[index]) {
            report(progress, opaque, "load transformer core", (int)index + 1,
                   H3_DIT_BLOCKS);
            continue;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
        if (dit->ssd_streaming) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !(dit->stream_int8 ?
                  prepare_stream_layer_int8(dit, index, error, error_size) :
                  prepare_stream_layer(dit, index, error, error_size)))
                return 0;
        } else if (dit->quantized) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !load_block_quantized(dit, &dit->blocks[index], index,
                                      error, error_size)) return 0;
        } else {
            if (!load_block(dit, &dit->blocks[index], prefix,
                            error, error_size)) return 0;
            if (dit->lora_merge &&
                !merge_block_loras(dit, &dit->blocks[index],
                                   error, error_size)) return 0;
            if (dit->int8_mlp &&
                !quantize_block_mlp(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_qkv &&
                !quantize_block_qkv(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (dit->int8_attention_out &&
                !quantize_block_attention_out(
                    dit, &dit->blocks[index], error, error_size)) return 0;
            export_block_int8(dit, &dit->blocks[index], index);
        }
        report(progress, opaque, "load transformer core", (int)index + 1,
               H3_DIT_BLOCKS);
    }
    h3_gpu_tensor_free(merge_scratch);
    merge_scratch = NULL;
    if (dit->ssd_streaming) {
        if (!allocate_stream_slot(dit, &dit->stream_slots[0],
                                  error, error_size) ||
            !allocate_stream_slot(dit, &dit->stream_slots[1],
                                  error, error_size)) return 0;
        unsigned first = first_active_block(dit);
        if (first == H3_DIT_BLOCKS) {
            fail(error, error_size, "SSD stream has no active DiT block");
            return 0;
        }
        h3_dit_stream_job job = {
            .dit = dit, .layer = first, .slot = 0
        };
        if (!read_stream_layer(&job)) {
            fail(error, error_size, "cannot prime DiT SSD stream: %s",
                 job.error);
            return 0;
        }
        dit->stream_ready_layer = first;
        dit->stream_ready_slot = 0;
        dit->stream_bytes += job.bytes;
        dit->stream_read_seconds += job.seconds;
    }
    dit->video_patch_w = f2(dit, "video_patch_proj.weight", HIDDEN,
                            VIDEO_PATCH, error, error_size);
    dit->video_patch_b = f1(dit, "video_patch_proj.bias", HIDDEN,
                            error, error_size);
    if (!dit->no_audio) {
    dit->audio_patch_w = f2(dit, "audio_patch_proj.weight", HIDDEN,
                            AUDIO_CHANNELS, error, error_size);
    dit->audio_patch_b = f1(dit, "audio_patch_proj.bias", HIDDEN,
                            error, error_size);
    }
    dit->final_norm = bf1(dit, "final_layer.norm.weight", HIDDEN,
                          error, error_size);
    dit->final_video_w = f2(dit, "final_layer.video_out.weight", VIDEO_PATCH,
                            HIDDEN, error, error_size);
    dit->final_video_b = f1(dit, "final_layer.video_out.bias", VIDEO_PATCH,
                            error, error_size);
    if (!dit->no_audio) {
    dit->final_audio_w = f2(dit, "final_layer.audio_out.weight", AUDIO_CHANNELS,
                            HIDDEN, error, error_size);
    dit->final_audio_b = f1(dit, "final_layer.audio_out.bias", AUDIO_CHANNELS,
                            error, error_size);
    }
    if (dit->bf16_final && !dit->no_audio && dit->final_video_w &&
        dit->final_video_b && dit->final_audio_w && dit->final_audio_b) {
        h3_gpu_tensor *source[4] = {
            dit->final_video_w, dit->final_video_b,
            dit->final_audio_w, dit->final_audio_b
        };
        size_t elements[4] = {
            (size_t)VIDEO_PATCH * HIDDEN, VIDEO_PATCH,
            (size_t)AUDIO_CHANNELS * HIDDEN, AUDIO_CHANNELS
        };
        h3_gpu_tensor *target[4] = {0};
        int ok = 1;
        for (unsigned index = 0; index < 4; index++) {
            target[index] = h3_gpu_tensor_new_bf16(dit->gpu,
                                                    elements[index]);
            if (!target[index]) ok = 0;
        }
        if (ok) ok = h3_gpu_begin(dit->gpu);
        for (unsigned index = 0; ok && index < 4; index++)
            ok = h3_gpu_cast_f32_to_bf16(dit->gpu, target[index],
                                         source[index],
                                         (uint32_t)elements[index]);
        if (ok) ok = h3_gpu_submit(dit->gpu);
        if (ok) {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(source[index]);
            dit->final_video_w = target[0];
            dit->final_video_b = target[1];
            dit->final_audio_w = target[2];
            dit->final_audio_b = target[3];
        } else {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(target[index]);
            fail(error, error_size, "cannot convert DiT final weights: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return dit->video_patch_w && dit->video_patch_b && dit->final_norm &&
           dit->final_video_w && dit->final_video_b &&
           (dit->no_audio || (dit->audio_patch_w && dit->audio_patch_b &&
                              dit->final_audio_w && dit->final_audio_b));
}

static int allocate_activations(h3_dit *dit, char *error, size_t error_size) {
    size_t sequence = dit->sequence;
    /* h3image: an audio-free layout has zero audio rows; keep one dummy row
     * so every buffer still exists (Metal refuses zero-length buffers). */
    size_t audio = dit->audio_rows ? dit->audio_rows : 1;
    size_t video = dit->video_rows;
    size_t audio_total = dit->audio_total_rows ? dit->audio_total_rows : 1;
    size_t video_total = dit->video_total_rows;
    dit->activation_aliases = !getenv("H3_DISABLE_DIT_ACTIVATION_ALIAS");
    dit->fused_patch_projection =
        !getenv("H3_DISABLE_FUSED_PATCH_CAST") && !getenv("H3_SCALAR_PATCH");
    dit->fused_patch_pack = dit->fused_patch_projection &&
        !getenv("H3_DISABLE_FUSED_PATCH_PACK");
#define BF(field, elements) (dit->field = h3_gpu_tensor_new_bf16(dit->gpu, (elements)))
#define F32(field, elements) (dit->field = h3_gpu_tensor_new_f32(dit->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        F32(video_input, video_total * VIDEO_PATCH),
        F32(audio_input, audio_total * AUDIO_CHANNELS),
        BF(hidden, sequence * HIDDEN),
        BF(mod_attention, sequence * HIDDEN),
        BF(qkv, sequence * INNER * 3),
        BF(query, sequence * INNER),
        BF(key, sequence * INNER),
        BF(value, sequence * INNER),
        BF(attention_output, sequence * HIDDEN),
        F32(final_audio_inverse, audio),
        F32(final_video_inverse, video),
        BF(audio_output_bf16, audio * AUDIO_CHANNELS),
        BF(video_output_bf16, video * VIDEO_PATCH)
    };
#undef BF
#undef F32
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            fail(error, error_size, "cannot allocate DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_pack) {
        dit->video_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected || !dit->audio_projected) {
            fail(error, error_size,
                 "cannot allocate packed patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_projection) {
        dit->video_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected_f32 || !dit->audio_projected_f32) {
            fail(error, error_size,
                 "cannot allocate separate patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->activation_aliases) {
        dit->attention_heads = dit->qkv;
        dit->mod_mlp = dit->qkv;
        dit->mlp_output = NULL;
    } else {
        dit->attention_heads = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * INNER);
        dit->mod_mlp = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->mlp_output = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
    }
    if (!dit->attention_heads || !dit->mod_mlp ||
        (!dit->activation_aliases && !dit->mlp_output)) {
        fail(error, error_size,
             "cannot allocate DiT activation buffers: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_input = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_input = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_input || !dit->final_video_input) {
            fail(error, error_size,
                 "cannot allocate separate final DiT slices: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final || getenv("H3_DISABLE_FUSED_FINAL_HEAD") ||
        getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_norm || !dit->final_video_norm) {
            fail(error, error_size,
                 "cannot allocate separate final DiT normalization: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final) {
        dit->final_audio_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio * HIDDEN);
        dit->final_video_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video * HIDDEN);
        dit->audio_output = h3_gpu_tensor_new_f32(
            dit->gpu, audio * AUDIO_CHANNELS);
        dit->video_output = h3_gpu_tensor_new_f32(
            dit->gpu, video * VIDEO_PATCH);
        if (!dit->final_audio_f32 || !dit->final_video_f32 ||
            !dit->audio_output || !dit->video_output) {
            fail(error, error_size,
                 "cannot allocate F32 DiT final activations: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_mlp) {
        dit->fc1 = h3_gpu_tensor_new_bf16(dit->gpu, sequence * FFN * 2);
    }
    if (!dit->fused_mlp || dit->nax_mlp || dit->int8_mlp) {
        dit->activated = h3_gpu_tensor_new_bf16(dit->gpu, sequence * FFN);
        if ((!dit->fused_mlp && !dit->fc1) || !dit->activated) {
            fail(error, error_size,
                 "cannot allocate diagnostic DiT MLP tensors: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out) {
        size_t padded_sequence = (sequence + 127) & ~(size_t)127;
        dit->int8_activation = h3_gpu_tensor_new_i8(
            dit->gpu, padded_sequence * FFN);
        dit->int8_activation_scales = h3_gpu_tensor_new_f32(
            dit->gpu, padded_sequence * (FFN / 1024));
        if (!dit->int8_activation || !dit->int8_activation_scales) {
            fail(error, error_size,
                 "cannot allocate int8 DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->token_reduction) {
        size_t full_elements = sequence * HIDDEN;
        size_t qkv_capacity = sequence * INNER * 3;
        size_t qkv_used = (size_t)dit->reduced_sequence * INNER * 3;
        size_t baseline_elements =
            (size_t)dit->token_baseline_rows * HIDDEN;
        size_t attention_capacity = sequence * HIDDEN;
        size_t attention_used =
            (size_t)dit->reduced_sequence * HIDDEN;
        dit->token_original_in_qkv =
            qkv_used <= qkv_capacity &&
            full_elements <= qkv_capacity - qkv_used &&
            qkv_used <= UINT32_MAX &&
            full_elements <= UINT32_MAX - qkv_used;
        if (dit->token_original_in_qkv)
            dit->token_original_offset = qkv_used;
        else
            dit->token_original = h3_gpu_tensor_new_bf16(
                dit->gpu, full_elements);
        dit->token_baseline_offset = attention_used;
        if (attention_used > attention_capacity ||
            baseline_elements > attention_capacity - attention_used ||
            attention_used > UINT32_MAX ||
            baseline_elements > UINT32_MAX - attention_used ||
            (!dit->token_original_in_qkv && !dit->token_original)) {
            fail(error, error_size,
                 "cannot allocate token-reduction residual state: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->core_reuse_interval > 1) {
        dit->core_input = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->core_residual = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        if (!dit->core_input || !dit->core_residual) {
            fail(error, error_size,
                 "cannot allocate DiT core residual cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} schedule_progress;

static void schedule_report(int completed, int total, void *opaque) {
    schedule_progress *state = opaque;
    report(state->callback, state->opaque, "precompute AdaLN", completed, total);
}

static h3_dit *load_dit(const char *weight_directory,
                        const char *shader_source_path,
                        const h3_text_embedding *text,
                        const h3_layout *layout,
                        const h3_sigma_schedule *sigmas,
                        unsigned active_blocks,
                        unsigned core_reuse_interval,
                        int token_reduction,
                        int ssd_streaming,
                        float spatial_rope_scale,
                        int use_slower_bf16_mlp,
                        int use_slower_bf16_qkv,
                        int use_slower_bf16_attention_output,
                        int use_slower_row_major_attention_output,
                        int use_slower_unfused_int8_inputs,
                        int use_slower_unfused_qkv_rope,
                        int use_slower_scalar_qkv_rms,
                        int use_slower_uncached_int8_scales,
                        int use_slower_dynamic_fc1_k,
                        int use_slower_grouped_quantizer,
                        int use_int8_row_fc2,
                        const float *condition_video_rows,
                        size_t condition_video_elements,
                        const float *condition_audio_rows,
                        size_t condition_audio_elements,
                        const h3_lora_set *loras,
                        h3_dit_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !layout || !sigmas ||
        (ssd_streaming != 0 && ssd_streaming != 1) ||
        !isfinite(spatial_rope_scale) || spatial_rope_scale <= 0.0f ||
        active_blocks < H3_DIT_BLOCKS / 2 ||
        active_blocks > H3_DIT_BLOCKS || core_reuse_interval < 1 ||
        core_reuse_interval > 6) {
        fail(error, error_size, "invalid DiT load arguments");
        return NULL;
    }
    h3_dit *dit = calloc(1, sizeof(*dit));
    if (!dit) {
        fail(error, error_size, "out of memory creating DiT model");
        return NULL;
    }
    dit->fused_mlp = getenv("H3_DISABLE_FUSED_MLP") == NULL;
    /* The released final heads are F32, but their inputs are already BF16.
     * Converting these small weights once selects the Iris-derived tiled
     * linear and eliminates two full-width casts plus the scalar F32 kernel.
     * Keep the old path available for close-reference diagnosis. */
    dit->bf16_final = getenv("H3_DIT_F32_FINAL") == NULL;
    dit->core_reuse_interval = core_reuse_interval;
    dit->ssd_streaming = ssd_streaming;
    dit->spatial_rope_scale = spatial_rope_scale;
    configure_active_blocks(dit, active_blocks);
    if (!copy_layout(dit, layout, error, error_size) ||
        !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, token_reduction,
                                   error, error_size)) goto failed;
    /* h3image: an audio-free layout (MiniMax-H3-Image). Its released output
     * heads are F32 and the reference runs them in F32, so keep the F32 head
     * unless H3_IMAGE_BF16_FINAL asks for the faster BF16 one. */
    dit->no_audio = dit->audio_t == 0 && dit->audio_total_rows == 0;
    if (dit->no_audio && !getenv("H3_IMAGE_BF16_FINAL")) dit->bf16_final = 0;
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video_condition ||
        condition_audio_elements != wanted_audio_condition ||
        (wanted_video_condition && !condition_video_rows) ||
        (wanted_audio_condition && !condition_audio_rows)) {
        fail(error, error_size,
             "condition row elements do not match the packed DiT layout");
        goto failed;
    }
    dit->sigmas = *sigmas;
    dit->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!dit->weights) goto failed;
    dit->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!dit->gpu) goto failed;
    dit->nax_mlp = dit->fused_mlp && h3_gpu_has_nax_mlp(dit->gpu);
    /* quant: streaming may keep the int8 path when offline int8 blocks
     * exist, because then nothing has to be quantized per evaluation. */
    int quant_available = fused_find_dir(dit, loras) || quant_find_dir(dit);
    dit->stream_int8 = dit->ssd_streaming && quant_available &&
                       dit->quant_bits == 8;
    dit->int8_mlp = (!dit->ssd_streaming || dit->stream_int8) &&
                    dit->fused_mlp &&
                    !use_slower_bf16_mlp &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_qkv = (!dit->ssd_streaming || dit->stream_int8) &&
                    !use_slower_bf16_qkv &&
                    dit->sequence >= 128 &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_attention_out = (!dit->ssd_streaming || dit->stream_int8) &&
                              !use_slower_bf16_attention_output &&
                              dit->sequence >= 128 &&
                              h3_gpu_has_int8_mlp(dit->gpu);
    dit->use_slower_row_major_attention_output =
        use_slower_row_major_attention_output;
    dit->use_slower_unfused_int8_inputs =
        use_slower_unfused_int8_inputs;
    dit->use_slower_unfused_qkv_rope =
        use_slower_unfused_qkv_rope;
    dit->use_slower_scalar_qkv_rms = use_slower_scalar_qkv_rms;
    dit->use_slower_uncached_int8_scales =
        use_slower_uncached_int8_scales;
    dit->use_slower_dynamic_fc1_k = use_slower_dynamic_fc1_k;
    dit->keep_bf16_attention_out = dit->int8_attention_out &&
        (getenv("H3_INT8_KEEP_BF16_ATTENTION_OUT") ||
         getenv("H3_BENCH_INT8_ATTENTION_OUT_AB"));
    dit->keep_bf16_qkv = dit->int8_qkv &&
        (getenv("H3_INT8_KEEP_BF16_QKV") ||
         getenv("H3_BENCH_INT8_QKV_AB"));
    dit->use_slower_grouped_quantizer = use_slower_grouped_quantizer;
    dit->use_int8_row_fc2 = dit->int8_mlp && use_int8_row_fc2;
    dit->keep_bf16_mlp = dit->int8_mlp &&
        (getenv("H3_INT8_KEEP_BF16_MLP") ||
         getenv("H3_BENCH_INT8_MLP_AB") ||
         getenv("H3_INT8_MLP_STAGE"));
    if (dit->stream_int8 &&
        (!dit->int8_mlp || !dit->int8_qkv || !dit->int8_attention_out ||
         dit->keep_bf16_mlp || dit->keep_bf16_qkv ||
         dit->keep_bf16_attention_out || dit->use_int8_row_fc2 ||
         getenv("H3_EXPORT_INT8_DIR"))) {
        /* Streamed int8 needs all four projections int8 and no BF16 copy:
         * otherwise stream BF16 exactly as before. */
        dit->stream_int8 = 0;
        dit->int8_mlp = dit->int8_qkv = dit->int8_attention_out = 0;
        dit->keep_bf16_mlp = dit->keep_bf16_qkv = 0;
        dit->keep_bf16_attention_out = 0;
        dit->use_int8_row_fc2 = 0;
    }
    /* The delta is added to the output of a bf16 op, so the op has to be
     * there: the MPSGraph MLP hides the raw fc1 output and the int8 paths hide
     * every projection the branch targets. G5 leaves int8 out of scope, so an
     * active set selects the unfused bf16 path instead of silently applying no
     * delta. With an empty set nothing here runs and the dispatch loop is the
     * one h3 had before (H4). */
    if (loras && loras->count) {
        /* UnifiedForge (M5): keep the int8 tensor-op projections and add the
         * LoRA delta after each UNFUSED int8 linear. The fused kernels hide
         * the raw projection, so they are bypassed; the heavy matmul stays
         * int8. H3_LORA_BF16=1 restores the upstream all-bf16 branch. */
        int lora_int8 = getenv("H3_LORA_BF16") == NULL &&
            (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out);
        /* accel-lora-merge: every entry ungated and weights resident -> fold
         * the deltas into the weights at load and keep the fused paths. */
        /* On by default; H3_LORA_MERGE=0 keeps the runtime branches. */
        /* quant-fused: the folder already holds this LoRA set merged into
         * the four block projections -> load it as plain int8, build no
         * block sites, keep the fused int8 paths (as after a merge). */
        if (dit->lora_fused) {
            int usable = lora_int8 && dit->int8_mlp && dit->int8_qkv &&
                dit->int8_attention_out && !dit->keep_bf16_mlp &&
                !dit->keep_bf16_qkv && !dit->keep_bf16_attention_out &&
                !dit->use_int8_row_fc2;
            if (usable && !dit->block_rest.count) {
                fprintf(stderr, "h3: fused %s %s (%s): on, LoRA in the "
                        "transformer blocks skipped (already merged)\n",
                        dit->quant_bits == 4 ? "int4" : "int8",
                        dit->quantized_dir, dit->fused_label);
                dit->lora_merge = 0;
                goto lora_flags_done;
            }
            if (usable) {
                fprintf(stderr, "h3: fused int8 %s (%s): on for the first %zu "
                        "LoRA, the other %zu as a runtime branch "
                        "(H3_FUSED_PARTIAL)\n", dit->quantized_dir,
                        dit->fused_label, dit->fused_count,
                        dit->block_rest.count);
                dit->lora_merge = 0;
                goto lora_branch_flags;
            }
            fprintf(stderr, "h3: fused int8 %s: off (int8 path disabled)\n",
                    dit->quantized_dir);
            dit->lora_fused = 0;
            dit->block_rest.count = 0;
            quant_available = quant_find_dir(dit);
        }
        const char *merge_env = getenv("H3_LORA_MERGE");
        int merge_wanted = !(merge_env && !strcmp(merge_env, "0"));
        /* quant: merging needs the BF16 weights; with offline int8 blocks
         * the runtime branch on the int8 projections is used instead. */
        /* quant-video: a delta folded into offline int8 is lost wherever it
         * is under half a quantization step (the weight already sits on the
         * grid), measured: 0.14% of fc2 elements changed vs 100% for the
         * BF16 merge. So with an ungated LoRA the blocks are read in BF16,
         * merged and quantized exactly as without offline files (same bytes
         * as before, only the load reads BF16). H3_QUANT_LORA=branch keeps
         * the offline int8 blocks and applies the LoRA as a runtime branch
         * (accurate, but slower steps and more memory). */
        const char *quant_lora = getenv("H3_QUANT_LORA");
        int keep_offline = quant_available && quant_lora &&
                           !strcmp(quant_lora, "branch");
        int mergeable = merge_wanted && !dit->ssd_streaming && lora_int8 &&
                        !keep_offline &&
                        !(quant_available && dit->quant_bits == 4);
        for (size_t e = 0; mergeable && e < loras->count; e++)
            if (loras->entries[e].from_sigma > 0.0f) mergeable = 0;
        fprintf(stderr, "h3: LoRA merge into weights at load: %s\n",
                mergeable ? (quant_available ?
                    "on (BF16 blocks, offline int8 not used for this run)" :
                    "on") :
                !merge_wanted ? "off (H3_LORA_MERGE=0)" :
                quant_available && lora_int8 && !dit->ssd_streaming ?
                "off (offline quantized weights: runtime branch)" :
                "off (streaming, bf16 path or a time-gated LoRA)");
        dit->lora_merge = mergeable;
        if (mergeable) goto lora_flags_done;
lora_branch_flags:
        dit->fused_mlp = 0;
        dit->nax_mlp = 0;
        dit->keep_bf16_qkv = 0;
        dit->keep_bf16_attention_out = 0;
        dit->keep_bf16_mlp = 0;
        dit->use_int8_row_fc2 = 0;
        if (lora_int8) {
            dit->use_slower_unfused_int8_inputs = 1;
            dit->use_slower_row_major_attention_output = 1;
        } else {
            dit->int8_mlp = 0;
            dit->int8_qkv = 0;
            dit->int8_attention_out = 0;
        }
lora_flags_done:
        dit->loras = loras;
        uint64_t max_rank = 0, max_out_dim = 0;
        h3_lora_set_extents(loras, &max_rank, &max_out_dim);
        /* one shared intermediate on the maximum rank, because
         * the rank is a property of the pair, plus one shared delta. Allocated
         * here, at load, so the denoise loop keeps reporting alloc=0.000GiB. */
        /* air-int4: with every transformer-block projection merged (load-
         * time merge, or a fused folder with nothing left as a branch) the
         * only branches left are the token refiner's and the AdaLN pairs',
         * whose rows are the text tokens (AdaLN: fewer), so the scratch is
         * sized on text rows instead of the whole video+audio sequence —
         * S x 28672 bf16 is ~1.1 GB at 544x960 5 s that no dispatch used.
         * Same arithmetic, only a smaller buffer. */
        size_t scratch_rows = dit->sequence;
        if ((dit->lora_merge || (dit->lora_fused && !dit->block_rest.count)) &&
            dit->text_rows && dit->text_rows < scratch_rows)
            scratch_rows = dit->text_rows;
        if (max_rank) {
            dit->lora_hidden = h3_gpu_tensor_new_bf16(
                dit->gpu, scratch_rows * max_rank);
            dit->lora_delta = h3_gpu_tensor_new_bf16(
                dit->gpu, scratch_rows * max_out_dim);
            if (!dit->lora_hidden || !dit->lora_delta) {
                fail(error, error_size,
                     "cannot allocate the LoRA branch scratch: %s",
                     h3_gpu_error(dit->gpu));
                goto failed;
            }
        }
    }
    h3_gpu_profile_set_label(dit->gpu, "H3 DiT");
    report(progress, progress_opaque, "refine text", 0, 1);
    if (!refine_text(dit, text, error, error_size)) goto failed;
    report(progress, progress_opaque, "refine text", 1, 1);
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->weights, dit->gpu, sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, dit->loras, schedule_report,
        &schedule_state, error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active,
                              H3_DIT_BLOCKS);
    }
    if (!dit->schedule || !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size) ||
        !load_core(dit, progress, progress_opaque, error, error_size) ||
        !allocate_activations(dit, error, error_size)) goto failed;
    if ((wanted_video_condition && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows,
             wanted_video_condition)) ||
        (wanted_audio_condition && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows,
             wanted_audio_condition))) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        goto failed;
    }
    /* Every branch is materialised: the caller is free to drop its set. */
    dit->loras = NULL;
    h3_gpu_profile_mark(dit->gpu, "load");
    return dit;
failed:
    h3_dit_free(dit);
    return NULL;
}

h3_dit *h3_dit_load_t2va(const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const h3_lora_set *loras,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    NULL, 0, NULL, 0, loras, progress, progress_opaque,
                    error, error_size);
}

h3_dit *h3_dit_load_conditioned(
                         const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const float *condition_video_rows,
                         size_t condition_video_elements,
                         const float *condition_audio_rows,
                         size_t condition_audio_elements,
                         const h3_lora_set *loras,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    loras, progress, progress_opaque, error, error_size);
}

static int enter_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_pool_bf16(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_pool_pairs, dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN),
            error, error_size, "snapshot and pool video tokens")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int enter_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_pool_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_pool_pairs,
            weight->norm1, modulation, dit->reduced_row_maps[step],
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, SLOTS, 0, 1, 1e-5f), error, error_size,
            "snapshot, pool, and apply attention AdaLN")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int leave_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_expand_delta_bf16(
            dit->gpu, dit->mod_attention, original,
            dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            dit->video_target_start,
            dit->token_reduction_scale), error, error_size,
            "restore full video-token grid")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->mod_attention;
    dit->mod_attention = swap;
    dit->token_reduction_active = 0;
    return 1;
}

static int leave_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_expand_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            original, dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, weight->norm1, modulation,
            dit->row_maps[step], dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN, dit->video_target_start,
            dit->token_reduction_scale, SLOTS, 0, 1, 1e-5f),
            error, error_size, "restore tokens and apply attention AdaLN"))
        return 0;
    h3_gpu_tensor *reduced = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = reduced;
    dit->token_reduction_active = 0;
    return 1;
}

static int run_block(h3_dit *dit, unsigned index, int step,
                     h3_dit_block *weight,
                     int attention_adaln_ready,
                     int attention_input_quantized,
                     int fuse_next_attention, unsigned next_index,
                     int *next_attention_adaln_ready,
                     int *next_attention_input_quantized,
                     char *error, size_t error_size) {
    const h3_gpu_tensor *modulation = dit->control_modulation ?
        dit->control_modulation :
        h3_dit_schedule_block(dit->schedule, index);
    h3_gpu_tensor *row_map = dit->token_reduction_active ?
        dit->reduced_row_maps[step] : dit->row_maps[step];
    h3_gpu_tensor *rope_cos = dit->token_reduction_active ?
        dit->reduced_rope_cos : dit->rope_cos;
    h3_gpu_tensor *rope_sin = dit->token_reduction_active ?
        dit->reduced_rope_sin : dit->rope_sin;
    uint32_t rows = dit->token_reduction_active ?
        dit->reduced_sequence : dit->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (!attention_adaln_ready)
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->mod_attention, dit->hidden,
            weight->norm1, modulation, row_map, rows, HIDDEN, SLOTS,
            0, 1, 1e-5f), "DiT attention AdaLN");
    if (dit->int8_qkv && weight->lora_qkv.count) {
        OP(h3_gpu_linear_int8_bf16(
            dit->gpu, dit->qkv, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_attention,
            weight->qkv_int8, weight->qkv_scales, rows, HIDDEN, INNER * 3,
            dit->use_slower_uncached_int8_scales),
           "DiT int8 QKV projection (LoRA)");
        if (!lora_branch_probe(dit, &weight->lora_qkv, dit->qkv, dit->mod_attention,
                         rows, HIDDEN, INNER * 3, "int8 qkv", error, error_size)) return 0;
        OP(h3_gpu_grouped_qkv_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin, rows, HEADS,
            HEAD_DIM, ROPE_HALF, 1e-5f), "DiT QKV norm/RoPE (LoRA)");
    } else if (dit->int8_qkv && !getenv("H3_DISABLE_INT8_QKV")) {
        OP(h3_gpu_grouped_qkv_linear_rope_int8(
            dit->gpu, dit->query, dit->key, dit->value,
            dit->int8_activation, dit->int8_activation_scales,
            dit->mod_attention, weight->qkv_int8, weight->qkv_scales,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f,
            attention_input_quantized,
            dit->use_slower_unfused_qkv_rope,
            dit->use_slower_scalar_qkv_rms,
            dit->use_slower_uncached_int8_scales),
           "DiT int8 QKV projection/norm/RoPE");
    } else if (weight->lora_qkv.count) {
        /* the wrapper's own two halves, spelled out, because the
         * delta belongs between them and dit->qkv is the raw projection. The
         * M5-only fused kernel is not touched: on this device the wrapper
         * takes exactly this fallback anyway (h3_gpu.m:3805-3810). */
        OP(h3_gpu_linear_bf16(dit->gpu, dit->qkv, dit->mod_attention,
            weight->qkv, NULL, rows, HIDDEN, INNER * 3),
           "DiT QKV projection");
        if (!lora_branch_probe(dit, &weight->lora_qkv, dit->qkv, dit->mod_attention,
                         rows, HIDDEN, INNER * 3, "bf16 qkv", error, error_size)) return 0;
        OP(h3_gpu_grouped_qkv_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin, rows, HEADS,
            HEAD_DIM, ROPE_HALF, 1e-5f), "DiT QKV norm/RoPE");
    } else {
        OP(h3_gpu_grouped_qkv_linear_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            dit->mod_attention, weight->qkv, weight->q_norm, weight->k_norm,
            rope_cos, rope_sin, rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF,
            1e-5f), "DiT QKV projection/norm/RoPE");
    }
    OP(prof_cut(dit, PROF_QKV), "opprof cut qkv");
    int int8_attention_output = dit->int8_attention_out &&
        !getenv("H3_DISABLE_INT8_ATTENTION_OUT");
    int head_major_attention_output = int8_attention_output &&
        !dit->use_slower_row_major_attention_output &&
        !dit->use_slower_uncached_int8_scales &&
        !getenv("H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT");
    if (head_major_attention_output)
        OP(h3_gpu_sdpa_bf16_head_major_output(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT head-major full attention");
    else
        OP(h3_gpu_sdpa_bf16(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT full attention");
    OP(prof_cut(dit, PROF_ATTN), "opprof cut sdpa");
    if (int8_attention_output) {
        if (head_major_attention_output)
            OP(h3_gpu_linear_int8_head_major_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, HEADS, HEAD_DIM,
                HIDDEN), "DiT head-major int8 attention output");
        else
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, INNER, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 attention output");
        /* row-major input is forced while a LoRA set is active */
        if (!head_major_attention_output &&
            !lora_branch_probe(dit, &weight->lora_out, dit->attention_output,
                         dit->attention_heads, rows, INNER, HIDDEN,
                         "int8 out", error, error_size)) return 0;
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->attention_output,
            dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
           "DiT attention output");
        if (!lora_branch(dit, &weight->lora_out, dit->attention_output,
                         dit->attention_heads, rows, INNER, HIDDEN,
                         error, error_size)) return 0;
    }
    OP(prof_cut(dit, PROF_OUT), "opprof cut attention output");
    /* UnifiedForge: rows × FFN×2 past 2^31 → the MLP runs in row chunks (32-bit kernel indexing) */
    int mlp_chunked = (uint64_t)rows * FFN * 2 > 0x7fffffffull;
    int fused_int8_mlp_input = !mlp_chunked && dit->int8_mlp &&
        !dit->use_slower_unfused_int8_inputs &&
        !getenv("H3_DISABLE_FUSED_INT8_MLP_INPUT") &&
        !getenv("H3_INT8_MLP_STAGE");
    if (fused_int8_mlp_input) {
        uint32_t padded_rows = (rows + 127u) & ~127u;
        OP(h3_gpu_gate_adaln_quantize_int8(
            dit->gpu, dit->hidden, dit->int8_activation,
            dit->int8_activation_scales, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate, MLP AdaLN and int8 quantization");
    } else if (!getenv("H3_DISABLE_FUSED_GATE_ADALN")) {
        OP(h3_gpu_gate_adaln_bf16(
            dit->gpu, dit->hidden, dit->mod_mlp, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map,
            rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate and MLP AdaLN");
    } else {
        OP(h3_gpu_gate_bf16(dit->gpu, dit->hidden, dit->hidden,
            dit->attention_output, modulation, row_map, rows, HIDDEN,
            SLOTS, 2), "DiT attention gate");
        OP(h3_gpu_adaln_bf16(
            dit->gpu, dit->mod_mlp, dit->hidden, weight->norm2,
            modulation, row_map, rows, HIDDEN, SLOTS, 3, 4, 1e-5f),
           "DiT MLP AdaLN");
    }
    h3_gpu_tensor *mlp_output = dit->activation_aliases ?
        dit->attention_output : dit->mlp_output;
    uint32_t mlp_step = rows;
    if (mlp_chunked) {
        mlp_step = (uint32_t)(0x7fffffffull / ((uint64_t)FFN * 2)) & ~127u;
        if (!dit->mlp_chunk_in || dit->mlp_chunk_rows < mlp_step) {
            h3_gpu_tensor_free(dit->mlp_chunk_in);
            h3_gpu_tensor_free(dit->mlp_chunk_out);
            dit->mlp_chunk_in = h3_gpu_tensor_new_bf16(dit->gpu, (size_t)mlp_step * HIDDEN);
            dit->mlp_chunk_out = h3_gpu_tensor_new_bf16(dit->gpu, (size_t)mlp_step * HIDDEN);
            dit->mlp_chunk_rows = mlp_step;
            if (!dit->mlp_chunk_in || !dit->mlp_chunk_out) {
                fail(error, error_size, "cannot allocate MLP row-chunk scratch: %s",
                     h3_gpu_error(dit->gpu));
                return 0;
            }
            fprintf(stderr, "h3: MLP in %u-row chunks (UnifiedForge 32-bit index fix, %u rows)\n",
                    mlp_step, rows);
        }
    }
    for (uint32_t mlp_start = 0; mlp_start < rows; mlp_start += mlp_step) {
        uint32_t mlp_rows = rows - mlp_start < mlp_step ? rows - mlp_start : mlp_step;
        h3_gpu_tensor *mlp_in = dit->mod_mlp;
        h3_gpu_tensor *mlp_out = mlp_output;
        if (mlp_chunked) {
            OP(h3_gpu_copy_bf16(dit->gpu, dit->mlp_chunk_in, 0, dit->mod_mlp,
                                (size_t)mlp_start * HIDDEN, (size_t)mlp_rows * HIDDEN),
               "DiT MLP chunk input");
            mlp_in = dit->mlp_chunk_in;
            mlp_out = dit->mlp_chunk_out;
        }
        if (dit->int8_mlp &&
            (weight->lora_fc1.count || weight->lora_fc2.count)) {
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->fc1, dit->int8_activation,
                dit->int8_activation_scales, mlp_in,
                weight->fc1_int8, weight->fc1_scales, mlp_rows, HIDDEN, FFN * 2,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 MLP input (LoRA)");
            if (!lora_branch_probe(dit, &weight->lora_fc1, dit->fc1, mlp_in, mlp_rows,
                             HIDDEN, FFN * 2, "int8 fc1", error, error_size)) return 0;
            OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, mlp_rows, FFN),
               "DiT SwiGLU (LoRA)");
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, mlp_out, dit->int8_activation,
                dit->int8_activation_scales, dit->activated,
                weight->fc2_int8, weight->fc2_scales, mlp_rows, FFN, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 MLP output (LoRA)");
            if (!lora_branch_probe(dit, &weight->lora_fc2, mlp_out, dit->activated,
                             mlp_rows, FFN, HIDDEN, "int8 fc2", error, error_size)) return 0;
        } else if (dit->int8_mlp &&
            (!getenv("H3_DISABLE_INT8_MLP") ||
             !weight->fc1 || !weight->fc2)) {
            OP(h3_gpu_mlp_int8_bf16(
                dit->gpu, mlp_out, dit->activated, dit->int8_activation,
                dit->int8_activation_scales, mlp_in,
                weight->fc1_int8, weight->fc1_scales,
                weight->fc2_int8, weight->fc2_scales,
                weight->fc1, weight->fc2,
                mlp_rows, HIDDEN, FFN, HIDDEN,
                dit->use_slower_grouped_quantizer,
                dit->use_slower_dynamic_fc1_k, dit->use_int8_row_fc2,
                fused_int8_mlp_input),
               "DiT int8 fused MLP");
        } else if (dit->nax_mlp && !getenv("H3_DISABLE_NAX_MLP")) {
            OP(h3_gpu_mlp_nax_bf16(dit->gpu, mlp_out, dit->activated,
                mlp_in, weight->fc1, weight->fc2, mlp_rows, HIDDEN, FFN,
                HIDDEN), "DiT NAX fused MLP");
        } else if (dit->fused_mlp) {
            OP(h3_gpu_mlp_bf16(dit->gpu, mlp_out, mlp_in,
                weight->fc1, weight->fc2, mlp_rows, HIDDEN, FFN, HIDDEN),
               "DiT fused MLP");
        } else {
            OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, mlp_in, weight->fc1,
                NULL, mlp_rows, HIDDEN, FFN * 2), "DiT MLP input");
            if (!lora_branch(dit, &weight->lora_fc1, dit->fc1, mlp_in, mlp_rows,
                             HIDDEN, FFN * 2, error, error_size)) return 0;
            OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, mlp_rows, FFN),
               "DiT SwiGLU");
            OP(h3_gpu_linear_bf16(dit->gpu, mlp_out, dit->activated,
                weight->fc2, NULL, mlp_rows, FFN, HIDDEN), "DiT MLP output");
            if (!lora_branch(dit, &weight->lora_fc2, mlp_out, dit->activated,
                             mlp_rows, FFN, HIDDEN, error, error_size)) return 0;
        }
        if (mlp_chunked)
            OP(h3_gpu_copy_bf16(dit->gpu, mlp_output, (size_t)mlp_start * HIDDEN,
                                dit->mlp_chunk_out, 0, (size_t)mlp_rows * HIDDEN),
               "DiT MLP chunk output");
    }
    if (fuse_next_attention) {
        h3_dit_block *next_weight = &dit->blocks[next_index];
        const h3_gpu_tensor *next_modulation = h3_dit_schedule_block(
            dit->schedule, next_index);
        int fuse_int8_qkv_input = dit->int8_qkv &&
            !dit->use_slower_unfused_int8_inputs &&
            !getenv("H3_DISABLE_INT8_QKV") &&
            !getenv("H3_DISABLE_FUSED_INT8_QKV_INPUT");
        if (fuse_int8_qkv_input) {
            uint32_t padded_rows = (rows + 127u) & ~127u;
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden, mlp_output,
                next_weight->norm1, modulation, next_modulation, row_map,
                rows, padded_rows, HIDDEN, SLOTS, 5, 0, 1, 1e-5f),
               "DiT fused MLP gate, next attention AdaLN and int8 quantization");
            *next_attention_input_quantized = 1;
        } else {
            OP(h3_gpu_gate_adaln_bf16(
                dit->gpu, dit->hidden, dit->mod_attention, dit->hidden,
                mlp_output, next_weight->norm1, modulation,
                next_modulation, row_map, rows, HIDDEN, SLOTS, 5, 0, 1,
                1e-5f), "DiT fused MLP gate and next attention AdaLN");
            *next_attention_input_quantized = 0;
        }
        *next_attention_adaln_ready = 1;
    } else {
        OP(h3_gpu_gate_bf16(
            dit->gpu, dit->hidden, dit->hidden, mlp_output,
            modulation, row_map, rows, HIDDEN, SLOTS, 5), "DiT MLP gate");
    }
#undef OP
    return 1;
}

/* ---- UnifiedForge controlnet ---------------------------------------------
 * Port of VideoX-Fun MiniMaxH3ControlTransformer3DModel (Apache-2.0,
 * aigc-apps/VideoX-Fun, see NOTICE.controlnet). The control stream c is the
 * packed input with control_proj_in(control latent) in the target video rows;
 * control block 0 re-bases it as c = before_proj(c) + x, every control block
 * n is a plain DiT block with its own weights and AdaLN table, and its
 * after_proj(c) is added to the main hidden state right after main block
 * control_places[n]. control_apply_audio=false: no skip on audio rows; ours,
 * on top: none on condition/reference rows either (VideoX-Fun trained t2va,
 * which has none), so the references stay what Ref2VA saw. */
static void control_free(h3_dit *dit) {
    for (unsigned n = 0; n < H3_DIT_CONTROL_MAX; n++) {
        free_block(&dit->control_blocks[n]);
        free_tensor(&dit->control_after_w[n]);
        free_tensor(&dit->control_after_b[n]);
    }
    free_tensor(&dit->control_before_w);
    free_tensor(&dit->control_before_b);
    free_tensor(&dit->control_embeds);
    free_tensor(&dit->control_stream);
    free_tensor(&dit->control_hint);
    if (dit->control_store) h3_weight_store_free(dit->control_store);
    dit->control_store = NULL;
    dit->control_count = 0;
    dit->control_steps = 0;
    dit->control_modulation = NULL;
    if (dit->schedule)
        (void)h3_dit_schedule_set_control(dit->schedule, NULL, 0, NULL, 0);
}

static int control_dump_host(const char *name, const void *data,
                             size_t bytes) {
    const char *dir = getenv("H3_CONTROL_DUMP");
    if (!dir || !data) return 1;
    char path[1200];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *file = fopen(path, "wb");
    if (!file) return 0;
    int ok = fwrite(data, 1, bytes, file) == bytes;
    return fclose(file) == 0 && ok;
}

/* Read a BF16 tensor back mid-forward: submit (waits), read, begin again. */
static int control_dump(h3_dit *dit, const char *name,
                        const h3_gpu_tensor *tensor, size_t elements,
                        char *error, size_t error_size) {
    if (!dit->control_dumping || !tensor) return 1;
    if (!gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "control dump submit")) return 0;
    uint16_t *host = malloc(elements * sizeof(*host));
    int ok = host && h3_gpu_tensor_read_bf16(tensor, host, elements) &&
             control_dump_host(name, host, elements * sizeof(*host));
    free(host);
    if (!ok) {
        fail(error, error_size, "cannot dump %s", name);
        return 0;
    }
    return gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                  "control dump begin");
}

static int control_place_index(const h3_dit *dit, unsigned block) {
    for (unsigned n = 0; n < dit->control_count; n++)
        if (dit->control_places[n] == block) return (int)n;
    return -1;
}

/* H3_CONTROL_EXPORT_INT8=<dir>: write the runtime-quantized control
 * matrices (same quantizer as the main stack, so loading them back is
 * bit-identical) to <dir>/control-int8.safetensors. The small tensors (norms,
 * AdaLN projections, before/after_proj, control_proj_in) go next to it in
 * control-rest.safetensors (tools/convert_controlnet.py --int8-rest). */
static void control_export_int8(h3_dit *dit, unsigned count) {
    const char *directory = getenv("H3_CONTROL_EXPORT_INT8");
    if (!directory || !*directory) return;
    static const char *names[4] = {"attn.qkv_proj.weight",
                                   "attn.out_proj.weight", "mlp.fc1.weight",
                                   "mlp.fc2.weight"};
    size_t capacity = 65536, used = 0;
    char *json = malloc(capacity);
    if (!json) return;
    used += (size_t)snprintf(json, capacity,
        "{\"__metadata__\":{\"h3_quant\":\"int8-row\",\"h3_quant_version\":"
        "\"1\",\"producer\":\"h3 controlnet export\"}");
    uint64_t offset = 0;
    for (unsigned n = 0; n < count; n++) {
        h3_dit_block *b = &dit->control_blocks[n];
        const h3_gpu_tensor *w[4] = {b->qkv_int8, b->out_int8, b->fc1_int8,
                                     b->fc2_int8};
        const h3_gpu_tensor *sc[4] = {b->qkv_scales, b->out_scales,
                                      b->fc1_scales, b->fc2_scales};
        for (unsigned which = 0; which < 4; which++) {
            if (!w[which] || !sc[which]) { free(json); return; }
            uint64_t rows, columns;
            quant_shape(which, &rows, &columns);
            used += (size_t)snprintf(json + used, capacity - used,
                ",\"control_blocks.%u.%s\":{\"dtype\":\"I8\",\"shape\":[%llu,%llu],"
                "\"data_offsets\":[%llu,%llu]},\"control_blocks.%u.%s_scale\":{"
                "\"dtype\":\"F32\",\"shape\":[%llu],\"data_offsets\":[%llu,%llu]}",
                n, names[which], (unsigned long long)rows,
                (unsigned long long)columns, (unsigned long long)offset,
                (unsigned long long)(offset + rows * columns), n, names[which],
                (unsigned long long)rows,
                (unsigned long long)(offset + rows * columns),
                (unsigned long long)(offset + rows * columns + rows * 4));
            offset += rows * columns + rows * 4;
        }
    }
    used += (size_t)snprintf(json + used, capacity - used, "}");
    while (used % 8) json[used++] = ' ';
    char path[4200];
    snprintf(path, sizeof(path), "%s/control-int8.safetensors", directory);
    FILE *file = fopen(path, "wb");
    if (file) {
        uint64_t header_size = used;
        fwrite(&header_size, sizeof(header_size), 1, file);
        fwrite(json, 1, used, file);
        for (unsigned n = 0; n < count; n++) {
            h3_dit_block *b = &dit->control_blocks[n];
            const h3_gpu_tensor *w[4] = {b->qkv_int8, b->out_int8,
                                         b->fc1_int8, b->fc2_int8};
            const h3_gpu_tensor *sc[4] = {b->qkv_scales, b->out_scales,
                                          b->fc1_scales, b->fc2_scales};
            for (unsigned which = 0; which < 4; which++) {
                uint64_t rows, columns;
                quant_shape(which, &rows, &columns);
                fwrite(h3_gpu_tensor_contents(w[which]), 1,
                       (size_t)(rows * columns), file);
                fwrite(h3_gpu_tensor_contents(sc[which]), 4, (size_t)rows,
                       file);
            }
        }
        fclose(file);
        fprintf(stderr, "h3: control int8 exported to %s\n", path);
    }
    free(json);
}

/* Offline int8 control block: norms from the store, the four matrices and
 * their row scales streamed straight into GPU buffers (no BF16 copy). */
static int control_load_int8_block(h3_dit *dit, h3_dit_block *block,
                                   unsigned n, char *error,
                                   size_t error_size) {
    static const char *names[4] = {"attn.qkv_proj.weight",
                                   "attn.out_proj.weight", "mlp.fc1.weight",
                                   "mlp.fc2.weight"};
    h3_gpu_tensor **weights[4] = {&block->qkv_int8, &block->out_int8,
                                  &block->fc1_int8, &block->fc2_int8};
    h3_gpu_tensor **scales[4] = {&block->qkv_scales, &block->out_scales,
                                 &block->fc1_scales, &block->fc2_scales};
    char prefix[64];
    snprintf(prefix, sizeof(prefix), "control_blocks.%u.", n);
    if (!load_block_norms(dit, block, prefix, error, error_size)) return 0;
    for (unsigned which = 0; which < 4; which++) {
        uint64_t rows, columns;
        quant_shape(which, &rows, &columns);
        char name[128], scale_name[160];
        snprintf(name, sizeof(name), "%s%s", prefix, names[which]);
        snprintf(scale_name, sizeof(scale_name), "%s_scale", name);
        const h3_st_header *header = NULL, *scale_header = NULL;
        const h3_st_tensor *w = h3_weight_find(dit->control_store, name,
                                               &header);
        const h3_st_tensor *s = h3_weight_find(dit->control_store, scale_name,
                                               &scale_header);
        if (!w || !s || w->dtype != H3_DTYPE_I8 || s->dtype != H3_DTYPE_F32 ||
            (uint64_t)(w->data_end - w->data_begin) != rows * columns ||
            h3_st_tensor_elements(s) != rows) {
            fail(error, error_size, "bad int8 control tensor %s", name);
            return 0;
        }
        *weights[which] = quant_read_bytes(dit, header->path, w, error,
                                           error_size);
        *scales[which] = h3_gpu_tensor_new_f32(dit->gpu, (size_t)rows);
        if (!*weights[which] || !*scales[which] ||
            !h3_gpu_tensor_stream_file(*scales[which], scale_header->path,
                                       s->file_offset, (size_t)rows,
                                       error, error_size)) {
            if (!error[0]) fail(error, error_size, "cannot load %s", name);
            return 0;
        }
    }
    return 1;
}

int h3_dit_set_control(h3_dit *dit, const char *weights_path,
                       const float *control_rows, size_t control_elements,
                       float scale, float end_fraction,
                       char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) return 0;
    control_free(dit);
    if (!control_rows) return 1;
    if (!weights_path) {
        fail(error, error_size, "control video needs control weights");
        return 0;
    }
    if (dit->token_reduction) {
        fail(error, error_size, "control cannot run with token reduction");
        return 0;
    }
    size_t target_rows = 0;
    for (size_t i = 0; i < dit->layout.segment_count; i++)
        if (dit->layout.segments[i].kind == H3_SEG_VIDEO)
            target_rows += dit->layout.segments[i].stop -
                           dit->layout.segments[i].start;
    if (target_rows != dit->video_rows ||
        control_elements != (size_t)dit->video_rows * VIDEO_PATCH) {
        fail(error, error_size, "control rows (%zu) do not cover the %u "
             "target video rows", control_elements / VIDEO_PATCH,
             dit->video_rows);
        return 0;
    }
    /* The store opens a directory: the native file's own folder. */
    char directory[1024];
    snprintf(directory, sizeof(directory), "%s", weights_path);
    struct stat status;
    if (stat(directory, &status) == 0 && !S_ISDIR(status.st_mode)) {
        char *slash = strrchr(directory, '/');
        if (slash) *slash = '\0'; else snprintf(directory, sizeof(directory), ".");
    }
    h3_gpu_stats before_stats;
    memset(&before_stats, 0, sizeof(before_stats));
    (void)h3_gpu_get_stats(dit->gpu, &before_stats);
    char detail[512];
    dit->control_store = h3_weight_store_open(directory, detail,
                                              sizeof(detail));
    if (!dit->control_store) {
        fail(error, error_size, "control weights %s: %s", directory, detail);
        return 0;
    }
    unsigned count = 0;
    while (count < H3_DIT_CONTROL_MAX) {
        char name[96];
        snprintf(name, sizeof(name), "control_blocks.%u.attn.qkv_proj.weight",
                 count);
        if (!h3_weight_find(dit->control_store, name, NULL)) break;
        count++;
    }
    if (!count || !h3_weight_find(dit->control_store,
                                  "control_blocks.0.before_proj.weight", NULL)) {
        fail(error, error_size, "%s holds no native control blocks (run "
             "convert_controlnet.py)", directory);
        control_free(dit);
        return 0;
    }
    /* Union-2.0 places: 0,5,...,45 (control_blocks_places of the v2
     * post_norm config); n-th block feeds the n-th place. */
    for (unsigned n = 0; n < count; n++)
        dit->control_places[n] = n * (H3_DIT_BLOCKS / count);
    /* Load through the main helpers: swap in the control store, no LoRA
     * (adapters target the main stack only). */
    h3_weight_store *main_store = dit->weights;
    const h3_lora_set *main_loras = dit->loras;
    dit->weights = dit->control_store;
    dit->loras = NULL;
    int ok = 1;
    const h3_st_header *first_header = NULL;
    const h3_st_tensor *first = h3_weight_find(
        dit->control_store, "control_blocks.0.attn.qkv_proj.weight",
        &first_header);
    int offline_int8 = first && first->dtype == H3_DTYPE_I8;
    if (offline_int8 && !(dit->int8_mlp && dit->int8_qkv &&
                          dit->int8_attention_out && !dit->keep_bf16_mlp &&
                          !dit->keep_bf16_qkv &&
                          !dit->keep_bf16_attention_out)) {
        fail(error, error_size, "int8 control weights need the int8 DiT "
             "path; pass the native BF16 control file instead");
        ok = 0;
    }
    for (unsigned n = 0; ok && n < count; n++) {
        char prefix[64], name[96];
        snprintf(prefix, sizeof(prefix), "control_blocks.%u.", n);
        ok = offline_int8 ? control_load_int8_block(
                dit, &dit->control_blocks[n], n, error, error_size) :
            load_block(dit, &dit->control_blocks[n], prefix,
                        error, error_size) &&
            (!dit->int8_mlp || quantize_block_mlp(
                dit, &dit->control_blocks[n], error, error_size)) &&
            (!dit->int8_qkv || quantize_block_qkv(
                dit, &dit->control_blocks[n], error, error_size)) &&
            (!dit->int8_attention_out || quantize_block_attention_out(
                dit, &dit->control_blocks[n], error, error_size));
        if (!ok) break;
        /* offline_int8: the ?: above already holds the whole load. */
        snprintf(name, sizeof(name), "%safter_proj.weight", prefix);
        dit->control_after_w[n] = bf2(dit, name, HIDDEN, HIDDEN,
                                      error, error_size);
        snprintf(name, sizeof(name), "%safter_proj.bias", prefix);
        dit->control_after_b[n] = dit->control_after_w[n] ?
            bf1(dit, name, HIDDEN, error, error_size) : NULL;
        ok = dit->control_after_w[n] && dit->control_after_b[n];
    }
    h3_gpu_tensor *proj_w = NULL, *proj_b = NULL, *input = NULL;
    if (ok) {
        dit->control_before_w = bf2(dit, "control_blocks.0.before_proj.weight",
                                    HIDDEN, HIDDEN, error, error_size);
        dit->control_before_b = dit->control_before_w ?
            bf1(dit, "control_blocks.0.before_proj.bias", HIDDEN,
                error, error_size) : NULL;
        proj_w = dit->control_before_b ?
            f2(dit, "control_proj_in.weight", HIDDEN, VIDEO_PATCH,
               error, error_size) : NULL;
        proj_b = proj_w ? f1(dit, "control_proj_in.bias", HIDDEN,
                             error, error_size) : NULL;
        ok = proj_b != NULL;
    }
    if (ok && !offline_int8) control_export_int8(dit, count);
    h3_gpu_stats blocks_stats;
    memset(&blocks_stats, 0, sizeof(blocks_stats));
    (void)h3_gpu_get_stats(dit->gpu, &blocks_stats);
    dit->weights = main_store;
    dit->loras = main_loras;
    if (ok) {
        input = h3_gpu_tensor_from_f32(dit->gpu, control_rows,
                                       control_elements);
        dit->control_embeds = h3_gpu_tensor_new_bf16(
            dit->gpu, (size_t)dit->video_rows * HIDDEN);
        dit->control_stream = h3_gpu_tensor_new_bf16(
            dit->gpu, (size_t)dit->sequence * HIDDEN);
        dit->control_hint = h3_gpu_tensor_new_bf16(
            dit->gpu, (size_t)dit->sequence * HIDDEN);
        ok = input && dit->control_embeds && dit->control_stream &&
             dit->control_hint;
        if (!ok)
            fail(error, error_size, "cannot allocate control buffers: %s",
                 h3_gpu_error(dit->gpu));
    }
    /* control_proj_in runs in F32 and rounds to BF16, as VideoX-Fun keeps it
     * in fp32 (_keep_in_fp32_modules) and casts to the packed dtype. */
    ok = ok &&
        gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
               "begin control projection") &&
        gpu_op(dit, h3_gpu_patch_linear_bf16(
            dit->gpu, dit->control_embeds, input, proj_w, proj_b,
            dit->video_rows, VIDEO_PATCH, HIDDEN), error, error_size,
            "control patch projection") &&
        gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
               "control patch projection");
    free_tensor(&input);
    free_tensor(&proj_w);
    free_tensor(&proj_b);
    if (ok) {
        dit->control_count = count;
        ok = h3_dit_schedule_set_control(dit->schedule, dit->control_store,
                                         count, error, error_size);
    }
    if (!ok) {
        control_free(dit);
        return 0;
    }
    int steps = h3_dit_schedule_steps(dit->schedule);
    int control_steps = (int)ceil((double)end_fraction * steps - 1e-6);
    if (control_steps < 1) control_steps = 1;
    if (control_steps > steps) control_steps = steps;
    dit->control_steps = control_steps;
    dit->control_scale = scale;
    h3_gpu_stats after_stats;
    memset(&after_stats, 0, sizeof(after_stats));
    (void)h3_gpu_get_stats(dit->gpu, &after_stats);
    fprintf(stderr, "h3: control GPU memory: blocks +%.2f GB, all +%.2f GB "
            "(live %.2f GB, peak %.2f GB)\n",
            ((double)blocks_stats.live_bytes - before_stats.live_bytes) / 1e9,
            ((double)after_stats.live_bytes - before_stats.live_bytes) / 1e9,
            after_stats.live_bytes / 1e9, after_stats.peak_live_bytes / 1e9);
    if (getenv("H3_CONTROL_DUMP")) {
        double *positions = malloc((size_t)dit->sequence * 3 * sizeof(*positions));
        for (uint32_t row = 0; positions && row < dit->sequence; row++) {
            positions[row * 3] = dit->layout.positions[row].t;
            positions[row * 3 + 1] = dit->layout.positions[row].h;
            positions[row * 3 + 2] = dit->layout.positions[row].w;
        }
        char meta[4096];
        int length = snprintf(meta, sizeof(meta),
            "sequence %u\nvideo_rows %u\nscale %.9g\nspatial_rope_scale %.9g\n"
            "time_rows %u\ncontrol_count %u\nint8 %d %d %d\nsegments",
            dit->sequence, dit->video_rows, scale, dit->spatial_rope_scale,
            h3_dit_schedule_time_rows(dit->schedule), count, dit->int8_mlp,
            dit->int8_qkv, dit->int8_attention_out);
        for (size_t i = 0; i < dit->layout.segment_count &&
                           length < (int)sizeof(meta) - 64; i++)
            length += snprintf(meta + length, sizeof(meta) - length,
                               " %d:%zu:%zu", (int)dit->layout.segments[i].kind,
                               dit->layout.segments[i].start,
                               dit->layout.segments[i].stop);
        length += snprintf(meta + length, sizeof(meta) - length,
                           "\nkinds text=%d video=%d\n", (int)H3_SEG_TEXT,
                           (int)H3_SEG_VIDEO);
        if (!control_dump_host("meta.txt", meta, (size_t)length) ||
            !control_dump_host("positions.f64", positions,
                               (size_t)dit->sequence * 3 * sizeof(*positions)) ||
            !control_dump_host("rowmap.u32", dit->dump_row_map,
                               (size_t)dit->sequence * sizeof(uint32_t)) ||
            !control_dump_host("control_rows.f32", control_rows,
                               control_elements * sizeof(float)))
            fprintf(stderr, "h3: warning: control dump failed\n");
        free(positions);
        dit->control_dumped = 0;
    }
    fprintf(stderr, "h3: control: %u blocks at layers 0..%u step %u, scale "
            "%.3g, steps 1-%d of %d%s\n", count, dit->control_places[count - 1],
            H3_DIT_BLOCKS / count, scale, control_steps, steps,
            offline_int8 ? ", offline int8" :
            dit->int8_mlp ? ", int8 (quantized at load)" : ", BF16");
    return 1;
}

/* c = before_proj(c) + x, with c = x outside the target video rows. */
static int control_prepare(h3_dit *dit, char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    size_t elements = (size_t)dit->sequence * HIDDEN;
    if (dit->control_dumping) {
        char name[64];
        if (!control_dump(dit, "x.bf16", dit->hidden, elements, error,
                          error_size) ||
            !control_dump(dit, "time.bf16", h3_dit_schedule_time(dit->schedule),
                          (size_t)h3_dit_schedule_time_rows(dit->schedule) *
                          H3_DIT_TIME_DIM, error, error_size)) return 0;
        for (unsigned n = 0; n < dit->control_count; n++) {
            snprintf(name, sizeof(name), "table_%u.bf16", n);
            if (!control_dump(dit, name, h3_dit_schedule_control(dit->schedule, n),
                    (size_t)h3_dit_schedule_time_rows(dit->schedule) *
                    H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS * HIDDEN,
                    error, error_size)) return 0;
        }
    }
    OP(h3_gpu_copy_bf16(dit->gpu, dit->control_stream, 0, dit->hidden, 0,
                        elements), "control stream from packed input");
    size_t offset = 0;
    for (size_t i = 0; i < dit->layout.segment_count; i++) {
        const h3_segment *segment = &dit->layout.segments[i];
        if (segment->kind != H3_SEG_VIDEO) continue;
        size_t rows = segment->stop - segment->start;
        OP(h3_gpu_copy_bf16(dit->gpu, dit->control_stream,
                            segment->start * HIDDEN, dit->control_embeds,
                            offset * HIDDEN, rows * HIDDEN),
           "control rows into the stream");
        offset += rows;
    }
    OP(h3_gpu_linear_bf16(dit->gpu, dit->control_hint, dit->control_stream,
                          dit->control_before_w, NULL, dit->sequence, HIDDEN,
                          HIDDEN), "control before_proj");
    OP(h3_gpu_add_scaled_bias_bf16(dit->gpu, dit->control_stream, dit->hidden,
                                   dit->control_hint, dit->control_before_b,
                                   0, elements, HIDDEN, 1.0f),
       "control re-base on the packed input");
    if (!control_dump(dit, "c_in.bf16", dit->control_stream, elements,
                      error, error_size)) return 0;
    return 1;
#undef OP
}

/* Run control block n on c, then hidden += scale * after_proj(c) on the text
 * and target video rows. Called right after main block control_places[n]. */
static int control_inject(h3_dit *dit, unsigned n, int step,
                          char *error, size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    h3_gpu_tensor *main_hidden = dit->hidden;
    int carried_adaln = 0, carried_quantized = 0;
    dit->hidden = dit->control_stream;
    dit->control_modulation = h3_dit_schedule_control(dit->schedule, n);
    int ok = dit->control_modulation && run_block(
        dit, dit->control_places[n], step, &dit->control_blocks[n], 0, 0, 0,
        0, &carried_adaln, &carried_quantized, error, error_size);
    dit->control_modulation = NULL;
    dit->hidden = main_hidden;
    if (!ok) {
        if (!error || !*error) fail(error, error_size, "control block %u", n);
        return 0;
    }
    OP(h3_gpu_linear_bf16(dit->gpu, dit->control_hint, dit->control_stream,
                          dit->control_after_w[n], NULL, dit->sequence, HIDDEN,
                          HIDDEN), "control after_proj");
    size_t elements = (size_t)dit->sequence * HIDDEN;
    char name[64];
    snprintf(name, sizeof(name), "c_%u.bf16", n);
    if (!control_dump(dit, name, dit->control_stream, elements, error,
                      error_size)) return 0;
    snprintf(name, sizeof(name), "hint_%u.bf16", n);
    if (!control_dump(dit, name, dit->control_hint, elements, error,
                      error_size)) return 0;
    snprintf(name, sizeof(name), "hpre_%u.bf16", n);
    if ((n == 0 || n + 1 == dit->control_count) &&
        !control_dump(dit, name, dit->hidden, elements, error,
                      error_size)) return 0;
    for (size_t i = 0; i < dit->layout.segment_count; i++) {
        const h3_segment *segment = &dit->layout.segments[i];
        if (segment->kind != H3_SEG_TEXT && segment->kind != H3_SEG_VIDEO)
            continue;
        OP(h3_gpu_add_scaled_bias_bf16(
            dit->gpu, dit->hidden, dit->hidden, dit->control_hint,
            dit->control_after_b[n], segment->start * HIDDEN,
            (segment->stop - segment->start) * HIDDEN, HIDDEN,
            dit->control_scale), "control skip");
    }
    snprintf(name, sizeof(name), "hpost_%u.bf16", n);
    if ((n == 0 || n + 1 == dit->control_count) &&
        !control_dump(dit, name, dit->hidden, elements, error,
                      error_size)) return 0;
    return 1;
#undef OP
}

static int encode_forward(h3_dit *dit, int step, int begin, int submit,
                          int disable_command_split, char *error,
                          size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (begin) OP(h3_gpu_begin(dit->gpu), "begin DiT forward");
    double prof_wall0 = 0.0;
    if (prof_enabled()) {
        OP(prof_cut(dit, PROF_OTHER), "opprof cut forward start");
        memset(prof_bucket, 0, sizeof(prof_bucket));
        memset(prof_gpu_bucket, 0, sizeof(prof_gpu_bucket));
        prof_sync_baseline(dit);
        prof_wall0 = stream_now();
        if (!prof_evals) {
            size_t kinds[6] = {0};
            for (size_t i = 0; i < dit->layout.segment_count; i++) {
                const h3_segment *g = &dit->layout.segments[i];
                if ((unsigned)g->kind < 6) kinds[g->kind] += g->stop - g->start;
            }
            fprintf(stderr, "h3 opprof layout: seq=%u text=%zu cond=%zu "
                    "ref_image=%zu ref_audio=%zu audio=%zu video=%zu "
                    "segments=%zu heads=%d head_dim=%d hidden=%d ffn=%d "
                    "active_blocks=%u\n",
                    dit->sequence, kinds[H3_SEG_TEXT], kinds[H3_SEG_COND],
                    kinds[H3_SEG_REF_IMAGE], kinds[H3_SEG_REF_AUDIO],
                    kinds[H3_SEG_AUDIO], kinds[H3_SEG_VIDEO],
                    dit->layout.segment_count, HEADS, HEAD_DIM, HIDDEN, FFN,
                    dit->active_block_count);
        }
    }
    /* UnifiedForge: time-gated LoRA branches read this while encoding. */
    h3_lora_set_step_sigma(dit->sigmas.video[step]);
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (dit->fused_patch_pack) {
        if (dit->video_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->video_input, dit->video_patch_w,
                dit->video_patch_b, dit->video_projection_map, dit->sequence,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "project mapped video sources");
        if (dit->audio_projection_map && dit->audio_total_rows)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->audio_input, dit->audio_patch_w,
                dit->audio_patch_b, dit->audio_projection_map, dit->sequence,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "project mapped audio sources");
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                if (!dit->video_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->video_input,
                        video_offset * VIDEO_PATCH, dit->video_patch_w,
                        dit->video_patch_b, (uint32_t)segment_rows,
                        VIDEO_PATCH, HIDDEN), "project packed video source");
                video_offset += segment_rows;
            } else if (segment_rows) {
                if (!dit->audio_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->audio_input,
                        audio_offset * AUDIO_CHANNELS, dit->audio_patch_w,
                        dit->audio_patch_b, (uint32_t)segment_rows,
                        AUDIO_CHANNELS, HIDDEN),
                       "project packed audio source");
                audio_offset += segment_rows;
            }
        }
    } else {
        if (dit->fused_patch_projection) {
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->video_projected, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "fused video patch projection");
            if (dit->audio_total_rows)
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->audio_projected, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "fused audio patch projection");
        } else {
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->video_projected_f32, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "video patch projection");
            if (dit->audio_total_rows)
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->audio_projected_f32, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "audio patch projection");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->video_projected, dit->video_projected_f32,
                dit->video_total_rows * HIDDEN), "video BF16 cast");
            if (dit->audio_total_rows)
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->audio_projected, dit->audio_projected_f32,
                dit->audio_total_rows * HIDDEN), "audio BF16 cast");
        }
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->video_projected,
                    video_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack video source");
                video_offset += segment_rows;
            } else if (segment_rows) {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->audio_projected,
                    audio_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack audio source");
                audio_offset += segment_rows;
            }
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        fail(error, error_size, "DiT segment packing did not consume row sources");
        return 0;
    }
    int evaluate_core = dit->core_reuse_interval == 1 ||
        !dit->core_residual_ready ||
        dit->core_forward_count % dit->core_reuse_interval == 0 ||
        step == h3_dit_schedule_steps(dit->schedule) - 1;
    int use_token_reduction = evaluate_core && dit->token_reduction &&
        !getenv("H3_DISABLE_TOKEN_REDUCTION");
    unsigned token_reduction_end =
        dit->token_reduction_early_steps &&
        (unsigned)step < dit->token_reduction_early_steps ?
            dit->token_reduction_early_end : dit->token_reduction_end;
    uint32_t hidden_elements = dit->sequence * HIDDEN;
    if (evaluate_core && dit->core_reuse_interval > 1)
        OP(h3_gpu_copy_bf16(dit->gpu, dit->core_input, 0, dit->hidden, 0,
                            hidden_elements), "save DiT core input");
    if (evaluate_core) {
        int control_now = dit->control_count && step < dit->control_steps &&
            dit->control_scale > 0.0f;
        dit->control_dumping = control_now && !dit->control_dumped &&
            getenv("H3_CONTROL_DUMP") && !dit->ssd_streaming;
        if (control_now && !control_prepare(dit, error, error_size)) return 0;
        unsigned command_blocks = disable_command_split
            ? 0 : command_block_interval(dit);
        if (dit->ssd_streaming) command_blocks = 0;
        unsigned completed_blocks = 0;
        int carried_attention_adaln = 0;
        int carried_attention_input_quantized = 0;
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            int fused_token_adaln = carried_attention_adaln;
            int fused_attention_input_quantized =
                carried_attention_input_quantized;
            carried_attention_adaln = 0;
            carried_attention_input_quantized = 0;
            if (use_token_reduction &&
                block == dit->token_reduction_begin) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_POOL_ADALN");
                if (fused_token_adaln) {
                    if (!enter_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!enter_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (use_token_reduction && block == token_reduction_end) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_ADALN");
                if (fused_token_adaln) {
                    if (!leave_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!leave_token_reduction(
                               dit, error, error_size)) return 0;
            }
            int control_n = control_now ? control_place_index(dit, block) : -1;
            if (!dit->block_active[block]) {
                if (control_n >= 0 && !control_inject(
                        dit, (unsigned)control_n, step, error, error_size))
                    return 0;
                continue;
            }
            unsigned next_block = block + 1;
            int next_is_token_boundary = use_token_reduction &&
                (next_block == dit->token_reduction_begin ||
                 next_block == token_reduction_end);
            /* A control skip lands between this block and the next one's
             * AdaLN, so that pair cannot be fused. */
            int fuse_next_attention = control_n < 0 &&
                !getenv("H3_DISABLE_FUSED_CROSS_BLOCK_ADALN") &&
                next_block < H3_DIT_BLOCKS &&
                dit->block_active[next_block] && !next_is_token_boundary;
            h3_dit_block streamed_weight;
            h3_dit_block *weight = &dit->blocks[block];
            h3_dit_stream_job stream_job;
            pthread_t stream_thread;
            int stream_started = 0;
            if (dit->ssd_streaming) {
                if (dit->stream_ready_layer != block ||
                    dit->stream_ready_slot > 1) {
                    fail(error, error_size,
                         "DiT SSD stream expected block %u, has block %u",
                         block, dit->stream_ready_layer);
                    return 0;
                }
                h3_dit_block *slot =
                    &dit->stream_slots[dit->stream_ready_slot];
                streamed_weight = dit->blocks[block];
                streamed_weight.qkv = slot->qkv;
                streamed_weight.out = slot->out;
                streamed_weight.fc1 = slot->fc1;
                streamed_weight.fc2 = slot->fc2;
                if (dit->stream_int8) {
                    streamed_weight.qkv_int8 = slot->qkv_int8;
                    streamed_weight.qkv_scales = slot->qkv_scales;
                    streamed_weight.out_int8 = slot->out_int8;
                    streamed_weight.out_scales = slot->out_scales;
                    streamed_weight.fc1_int8 = slot->fc1_int8;
                    streamed_weight.fc1_scales = slot->fc1_scales;
                    streamed_weight.fc2_int8 = slot->fc2_int8;
                    streamed_weight.fc2_scales = slot->fc2_scales;
                }
                weight = &streamed_weight;

                unsigned future = next_active_block(dit, block);
                if (future == H3_DIT_BLOCKS)
                    future = first_active_block(dit);
                stream_job = (h3_dit_stream_job){
                    .dit = dit,
                    .layer = future,
                    .slot = dit->stream_ready_slot ^ 1u
                };
                int thread_error = pthread_create(
                    &stream_thread, NULL, read_stream_layer_thread,
                    &stream_job);
                if (thread_error) {
                    fail(error, error_size,
                         "cannot start DiT SSD prefetch for block %u: %s",
                         future, strerror(thread_error));
                    return 0;
                }
                stream_started = 1;
            }
            if (!dit->ssd_streaming && dit->quantized &&
                dit->quant_bits == 4) {
                streamed_weight = dit->blocks[block];
                if (!expand_block_int4(dit, block, &streamed_weight,
                                       error, error_size)) return 0;
                weight = &streamed_weight;
            }
            if (!prof_cut(dit, PROF_OTHER)) {
                fail(error, error_size, "opprof cut: %s", h3_gpu_error(dit->gpu));
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            int block_ok = run_block(
                dit, block, step, weight, fused_token_adaln,
                fused_attention_input_quantized,
                fuse_next_attention, next_block,
                &carried_attention_adaln,
                &carried_attention_input_quantized,
                error, error_size);
            if (!block_ok) {
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            if (!prof_cut(dit, PROF_MLP)) {
                fail(error, error_size, "opprof cut: %s", h3_gpu_error(dit->gpu));
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            completed_blocks++;
            if (command_blocks &&
                completed_blocks < dit->active_block_count &&
                completed_blocks % command_blocks == 0)
                OP(h3_gpu_continue(dit->gpu), "continue DiT command chain");
            if (stream_started) {
                int gpu_ok = gpu_op(dit, h3_gpu_submit(dit->gpu),
                                    error, error_size,
                                    "submit streamed DiT block");
                double wait_started = stream_now();
                int join_error = pthread_join(stream_thread, NULL);
                dit->stream_wait_seconds += stream_now() - wait_started;
                if (!gpu_ok) return 0;
                if (join_error) {
                    fail(error, error_size,
                         "cannot join DiT SSD prefetch: %s",
                         strerror(join_error));
                    return 0;
                }
                dit->stream_bytes += stream_job.bytes;
                dit->stream_read_seconds += stream_job.seconds;
                if (!stream_job.ok) {
                    fail(error, error_size,
                         "cannot stream DiT block %u: %s",
                         stream_job.layer, stream_job.error);
                    return 0;
                }
                dit->stream_ready_layer = stream_job.layer;
                dit->stream_ready_slot = stream_job.slot;
                OP(h3_gpu_begin(dit->gpu),
                   "continue after streamed DiT block");
            }
            if (control_n >= 0 && !control_inject(
                    dit, (unsigned)control_n, step, error, error_size))
                return 0;
        }
        if (dit->control_dumping) {
            dit->control_dumping = 0;
            dit->control_dumped = 1;
        }
        if (use_token_reduction &&
            token_reduction_end == H3_DIT_BLOCKS &&
            !leave_token_reduction(dit, error, error_size)) return 0;
        if (dit->core_reuse_interval > 1) {
            OP(h3_gpu_sub_bf16(dit->gpu, dit->core_residual, dit->hidden,
                               dit->core_input, hidden_elements),
               "cache DiT core residual");
            dit->core_residual_ready = 1;
        }
    } else {
        OP(h3_gpu_add_bf16(dit->gpu, dit->hidden, dit->hidden,
                           dit->core_residual, hidden_elements),
           "reuse DiT core residual");
    }
    dit->core_forward_count++;
    const h3_gpu_tensor *final = h3_dit_schedule_final(dit->schedule);
    /* h3image: per-step PDD output head when loaded. */
    h3_gpu_tensor *video_head_w = dit->pdd_steps && step < dit->pdd_steps ?
        dit->pdd_w[step] : dit->final_video_w;
    h3_gpu_tensor *video_head_b = dit->pdd_steps && step < dit->pdd_steps ?
        dit->pdd_b[step] : dit->final_video_b;
    int fused_final_head = dit->bf16_final &&
        !getenv("H3_DISABLE_FUSED_FINAL_HEAD") &&
        !getenv("H3_DISABLE_FUSED_FINAL_SLICE");
    if (fused_final_head) {
        if (!dit->no_audio) OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->audio_output_bf16, dit->final_audio_inverse,
            dit->hidden, (size_t)dit->audio_target_start * HIDDEN,
            dit->final_norm, final, dit->final_audio_maps[step],
            dit->final_audio_w, dit->final_audio_b, dit->audio_rows, HIDDEN,
            AUDIO_CHANNELS, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final audio AdaLN/head");
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->video_output_bf16, dit->final_video_inverse,
            dit->hidden, (size_t)dit->video_target_start * HIDDEN,
            dit->final_norm, final, dit->final_video_maps[step],
            video_head_w, video_head_b, dit->video_rows, HIDDEN,
            VIDEO_PATCH, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final video AdaLN/head");
    } else if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        if (!dit->no_audio) OP(h3_gpu_copy_bf16(dit->gpu, dit->final_audio_input, 0, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN,
            (size_t)dit->audio_rows * HIDDEN), "slice final audio");
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_video_input, 0, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN,
            (size_t)dit->video_rows * HIDDEN), "slice final video");
        if (!dit->no_audio) OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_audio_norm,
            dit->final_audio_input, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final audio AdaLN");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_video_norm,
            dit->final_video_input, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final video AdaLN");
    } else {
        if (!dit->no_audio) OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_audio_norm, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final audio slice/AdaLN");
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_video_norm, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final video slice/AdaLN");
    }
    if (dit->bf16_final && !fused_final_head) {
        if (!dit->no_audio) OP(h3_gpu_linear_bf16(dit->gpu, dit->audio_output_bf16,
            dit->final_audio_norm, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS),
           "BF16 final audio head");
        OP(h3_gpu_linear_bf16(dit->gpu, dit->video_output_bf16,
            dit->final_video_norm, video_head_w, video_head_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH),
           "BF16 final video head");
    } else if (!dit->bf16_final) {
        if (!dit->no_audio) OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_audio_f32,
            dit->final_audio_norm, dit->audio_rows * HIDDEN),
           "final audio F32 cast");
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_video_f32,
            dit->final_video_norm, dit->video_rows * HIDDEN),
           "final video F32 cast");
        if (!dit->no_audio) OP(h3_gpu_linear_f32(dit->gpu, dit->audio_output,
            dit->final_audio_f32, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS), "final audio head");
        OP(h3_gpu_linear_f32(dit->gpu, dit->video_output,
            dit->final_video_f32, video_head_w, video_head_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH), "final video head");
        if (!dit->no_audio) OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->audio_output_bf16,
            dit->audio_output, dit->audio_rows * AUDIO_CHANNELS),
           "final audio output cast");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->video_output_bf16,
            dit->video_output, dit->video_rows * VIDEO_PATCH),
           "final video output cast");
    }
    if (prof_enabled()) {
        OP(prof_cut(dit, PROF_OTHER), "opprof cut forward end");
        double sum = 0.0;
        for (int b = 0; b < PROF_BUCKETS; b++) {
            sum += prof_bucket[b];
            prof_total[b] += prof_bucket[b];
        }
        prof_evals++;
        fprintf(stderr, "h3 opprof eval=%u step=%d core=%d rows=%u wall=%.3fs sum=%.3fs",
                prof_evals, step, evaluate_core, dit->sequence,
                stream_now() - prof_wall0, sum);
        for (int b = 0; b < PROF_BUCKETS; b++)
            fprintf(stderr, " %s=%.3fs(%.1f%%,rootgpu=%.3f)", prof_names[b],
                    prof_bucket[b],
                    sum > 0 ? 100.0 * prof_bucket[b] / sum : 0.0,
                    prof_gpu_bucket[b]);
        fprintf(stderr, "\n");
    }
    if (submit) OP(h3_gpu_submit(dit->gpu), "submit DiT forward");
#undef OP
    /* Gate 2 of the G4 guardrail, here because this is the one function both
     * samplers route an evaluation through: after the first one the footprint
     * is at steady state by measurement (alloc=0.000GiB across the loop), so
     * the reading is the run's, not a warm-up's. A zero ceiling is a DiT
     * nobody armed. */
    if (dit->memory_ceiling.ceiling && !dit->memory_gate_done) {
        dit->memory_gate_done = 1;
        if (!h3_memory_gate_steady_state(&dit->memory_ceiling, error,
                                         error_size)) return 0;
    }
    return 1;
}

size_t h3_dit_video_elements(const h3_dit *dit) {
    return dit ? (size_t)VIDEO_CHANNELS * (size_t)dit->latent_t *
        (size_t)dit->latent_h * (size_t)dit->latent_w : 0;
}

size_t h3_dit_audio_elements(const h3_dit *dit) {
    return dit ? (size_t)AUDIO_CHANNELS * AUDIO_STREAMS *
        (size_t)dit->audio_t : 0;
}

int h3_dit_reset_run(h3_dit *dit,
                     const float *condition_video_rows,
                     size_t condition_video_elements,
                     const float *condition_audio_rows,
                     size_t condition_audio_elements,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) {
        fail(error, error_size, "prepared DiT is absent");
        return 0;
    }
    size_t wanted_video =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video ||
        condition_audio_elements != wanted_audio ||
        (wanted_video && !condition_video_rows) ||
        (wanted_audio && !condition_audio_rows)) {
        fail(error, error_size, "prepared DiT condition rows do not match");
        return 0;
    }
    if ((wanted_video && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows, wanted_video)) ||
        (wanted_audio && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows, wanted_audio))) {
        fail(error, error_size, "cannot refresh prepared DiT conditions");
        return 0;
    }
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    return 1;
}

/* h3image: one evaluation of the audio-free image model. The velocity is
 * read back in F32 when the F32 head ran (the reference keeps it F32). */
static int forward_image(h3_dit *dit, int step, const float *video_latent,
                         float *video_velocity, char *error,
                         size_t error_size) {
    size_t elements = (size_t)dit->video_rows * VIDEO_PATCH;
    float *rows = malloc(elements * sizeof(*rows));
    float *out = malloc(elements * sizeof(*out));
    uint16_t *out_bf16 = dit->bf16_final ?
        malloc(elements * sizeof(*out_bf16)) : NULL;
    int ok = rows && out && (!dit->bf16_final || out_bf16);
    if (!ok) fail(error, error_size, "out of memory packing image latents");
    if (ok) ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
            dit->latent_t, dit->latent_h, dit->latent_w, rows, elements) &&
        h3_gpu_tensor_write_f32_range(dit->video_input,
            (size_t)dit->video_condition_rows * VIDEO_PATCH, rows, elements);
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot pack/write image latents");
    if (ok) ok = encode_forward(dit, step, 1, 1, 0, error, error_size);
    if (ok) {
        if (dit->bf16_final) {
            ok = h3_gpu_tensor_read_bf16(dit->video_output_bf16, out_bf16,
                                         elements);
            for (size_t index = 0; ok && index < elements; index++) {
                uint32_t bits = (uint32_t)out_bf16[index] << 16;
                memcpy(&out[index], &bits, sizeof(bits));
            }
        } else {
            ok = h3_gpu_tensor_read_f32(dit->video_output, out, elements);
        }
        if (!ok && (!error || !*error))
            fail(error, error_size, "cannot read image velocity");
    }
    if (ok) ok = h3_dit_unpatchify_video(out, VIDEO_CHANNELS, dit->latent_t,
            dit->latent_h, dit->latent_w, video_velocity,
            h3_dit_video_elements(dit));
    free(rows); free(out); free(out_bf16);
    return ok;
}

int h3_dit_load_step_heads(h3_dit *dit, const char *path,
                           char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    h3_st_header header;
    memset(&header, 0, sizeof(header));
    if (!dit || !path || !h3_st_read_header(path, &header, error, error_size))
        return 0;
    const h3_st_tensor *w = h3_st_find(&header, "video_out.weight");
    const h3_st_tensor *b = h3_st_find(&header, "video_out.bias");
    int steps = w ? (int)w->shape[0] : 0;
    int ok = w && b && w->dtype == H3_DTYPE_F32 && b->dtype == H3_DTYPE_F32 &&
        w->ndim == 3 && b->ndim == 2 && steps >= 1 && steps <= 16 &&
        steps == h3_dit_schedule_steps(dit->schedule) &&
        w->shape[1] == VIDEO_PATCH && w->shape[2] == HIDDEN &&
        b->shape[0] == (uint64_t)steps && b->shape[1] == VIDEO_PATCH;
    if (!ok) {
        fail(error, error_size, "%s: expected F32 video_out.weight [steps=%d,"
             "%d,%d] and video_out.bias", path,
             h3_dit_schedule_steps(dit->schedule), VIDEO_PATCH, HIDDEN);
        h3_st_free_header(&header);
        return 0;
    }
    size_t we = (size_t)steps * VIDEO_PATCH * HIDDEN;
    size_t be = (size_t)steps * VIDEO_PATCH;
    float *wv = malloc(we * sizeof(*wv));
    float *bv = malloc(be * sizeof(*bv));
    ok = wv && bv &&
        h3_st_read_data(&header, w, wv, we * sizeof(*wv), error, error_size) &&
        h3_st_read_data(&header, b, bv, be * sizeof(*bv), error, error_size);
    for (int i = 0; ok && i < steps; i++) {
        dit->pdd_w[i] = h3_gpu_tensor_from_f32(dit->gpu,
            wv + (size_t)i * VIDEO_PATCH * HIDDEN, (size_t)VIDEO_PATCH * HIDDEN);
        dit->pdd_b[i] = h3_gpu_tensor_from_f32(dit->gpu,
            bv + (size_t)i * VIDEO_PATCH, VIDEO_PATCH);
        if (!dit->pdd_w[i] || !dit->pdd_b[i]) ok = 0;
        if (ok && dit->bf16_final) {
            h3_gpu_tensor *wb = h3_gpu_tensor_new_bf16(dit->gpu,
                (size_t)VIDEO_PATCH * HIDDEN);
            h3_gpu_tensor *bb = h3_gpu_tensor_new_bf16(dit->gpu, VIDEO_PATCH);
            ok = wb && bb && h3_gpu_begin(dit->gpu) &&
                h3_gpu_cast_f32_to_bf16(dit->gpu, wb, dit->pdd_w[i],
                                        (uint32_t)VIDEO_PATCH * HIDDEN) &&
                h3_gpu_cast_f32_to_bf16(dit->gpu, bb, dit->pdd_b[i],
                                        (uint32_t)VIDEO_PATCH) &&
                h3_gpu_submit(dit->gpu);
            h3_gpu_tensor_free(dit->pdd_w[i]);
            h3_gpu_tensor_free(dit->pdd_b[i]);
            dit->pdd_w[i] = wb;
            dit->pdd_b[i] = bb;
        }
    }
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot load PDD output heads from %s", path);
    if (ok) dit->pdd_steps = steps;
    free(wv); free(bv);
    h3_st_free_header(&header);
    return ok;
}

int h3_dit_forward(h3_dit *dit, int step,
                   const float *video_latent, const float *audio_latent,
                   float *video_velocity, float *audio_velocity,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || step < 0 || step >= h3_dit_schedule_steps(dit->schedule) ||
        !video_latent || !video_velocity ||
        (!dit->no_audio && (!audio_latent || !audio_velocity))) {
        fail(error, error_size, "invalid DiT forward arguments");
        return 0;
    }
    if (dit->no_audio) return forward_image(dit, step, video_latent,
                                            video_velocity, error, error_size);
    size_t video_row_elements = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_row_elements = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    float *video_rows = malloc(video_row_elements * sizeof(*video_rows));
    float *audio_rows = malloc(audio_row_elements * sizeof(*audio_rows));
    uint16_t *video_out = malloc(video_row_elements * sizeof(*video_out));
    uint16_t *audio_out = malloc(audio_row_elements * sizeof(*audio_out));
    float *video_f32 = malloc(video_row_elements * sizeof(*video_f32));
    float *audio_f32 = malloc(audio_row_elements * sizeof(*audio_f32));
    if (!video_rows || !audio_rows || !video_out || !audio_out ||
        !video_f32 || !audio_f32) {
        fail(error, error_size, "out of memory packing DiT latents");
        free(video_rows); free(audio_rows); free(video_out); free(audio_out);
        free(video_f32); free(audio_f32);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows,
        video_row_elements) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->video_input,
            (size_t)dit->video_condition_rows * VIDEO_PATCH,
            video_rows, video_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->audio_input,
            (size_t)dit->audio_condition_rows * AUDIO_CHANNELS,
            audio_rows, audio_row_elements);
    if (!ok) fail(error, error_size, "cannot pack/write DiT input latents");
    if (ok) ok = encode_forward(dit, step, 1, 1, 0, error, error_size);
    if (ok) ok = h3_gpu_tensor_read_bf16(dit->video_output_bf16, video_out,
                                         video_row_elements) &&
                 h3_gpu_tensor_read_bf16(dit->audio_output_bf16, audio_out,
                                         audio_row_elements);
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot read DiT output");
    if (ok) {
        for (size_t index = 0; index < video_row_elements; index++) {
            uint32_t bits = (uint32_t)video_out[index] << 16;
            memcpy(&video_f32[index], &bits, sizeof(bits));
        }
        for (size_t index = 0; index < audio_row_elements; index++) {
            uint32_t bits = (uint32_t)audio_out[index] << 16;
            memcpy(&audio_f32[index], &bits, sizeof(bits));
        }
    }
    if (ok) ok = h3_dit_unpatchify_video(video_f32, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_velocity,
        h3_dit_video_elements(dit)) &&
        h3_dit_unpack_audio(audio_f32, AUDIO_CHANNELS, dit->audio_t,
                            audio_velocity, h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot unpack DiT output");
    free(video_rows); free(audio_rows); free(video_out); free(audio_out);
    free(video_f32); free(audio_f32);
    return ok;
}

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats) {
    return dit && h3_gpu_get_stats(dit->gpu, stats);
}

static float extrapolation_ratio(float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) return 0.0f;
    float denominator = last_sigma - previous_sigma;
    float ratio = denominator != 0.0f
        ? (current_sigma - last_sigma) / denominator : 0.0f;
    /* Reuse intervals are deliberately small. This guard prevents malformed
     * custom schedules from turning one cached evaluation into an explosion. */
    if (ratio < -2.0f) ratio = -2.0f;
    if (ratio > 2.0f) ratio = 2.0f;
    return ratio;
}

static void extrapolate_velocity(float *output, const float *last,
                                 const float *previous, size_t count,
                                 float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) {
        memcpy(output, last, count * sizeof(*output));
        return;
    }
    float ratio = extrapolation_ratio(current_sigma, last_sigma,
                                      previous_sigma, have_previous);
    for (size_t index = 0; index < count; index++)
        output[index] = last[index] +
                        ratio * (last[index] - previous[index]);
}

int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count) {
    if (steps < 1 || reuse_interval < 1 || reuse_interval > 32 || !selected ||
        selected_count < (size_t)steps) return -1;
    memset(selected, 0, (size_t)steps);

    int count = 0;
    for (int step = 0; step < steps; step++) {
        if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
            step % reuse_interval == 0) {
            selected[step] = 1;
            count++;
        }
    }
    return count;
}

static int parse_reuse_steps(int steps, uint8_t *selected) {
    const char *text = getenv("H3_REUSE_STEPS");
    if (!text || !*text) return 0;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    int previous = -1;
    while (*text) {
        char *end = NULL;
        long value = strtol(text, &end, 10);
        if (end == text || value < 0 || value >= steps ||
            value <= previous) return -1;
        selected[value] = 1;
        previous = (int)value;
        count++;
        if (!*end) break;
        if (*end != ',') return -1;
        text = end + 1;
        if (!*text) return -1;
    }
    return selected[0] && selected[steps - 1] ? count : -1;
}

static int gpu_sampler_requested(const h3_dit *dit) {
    const char *cpu = getenv("H3_CPU_SAMPLER");
    if (cpu && *cpu && strcmp(cpu, "0")) return 0;
    const char *value = getenv("H3_GPU_SAMPLER");
    if (value) return *value && strcmp(value, "0");
    return h3_gpu_is_m5(dit->gpu);
}

static unsigned gpu_sampler_window(void) {
    const char *value = getenv("H3_GPU_SAMPLER_WINDOW");
    if (!value || !*value) return 1;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return end != value && !*end && parsed >= 0 && parsed <= H3_MAX_STEPS
        ? (unsigned)parsed : 1;
}

static int ensure_previous_velocities(h3_dit *dit, char *error,
                                      size_t error_size) {
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    dit->previous_video_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH);
    dit->previous_audio_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS);
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    fail(error, error_size, "cannot allocate GPU Euler velocity cache: %s",
         h3_gpu_error(dit->gpu));
    return 0;
}

static int denoise_euler_gpu(h3_dit *dit, float *video_latent,
                             float *audio_latent, int reuse_interval,
                             h3_dit_progress progress, void *progress_opaque,
                             h3_dit_preview preview, void *preview_opaque,
                             char *error, size_t error_size) {
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s GPU reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    unsigned window = gpu_sampler_window();
    int disable_command_split = window == 1 &&
                                getenv("H3_DIT_COMMAND_BLOCKS") == NULL;
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: GPU sampler encode window is %s; internal split "
                "%s\n", window ? "bounded" : "unbounded",
                disable_command_split ? "disabled" : "enabled");

    size_t video_count = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_count = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    size_t video_offset = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t audio_offset = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (video_count > UINT32_MAX || audio_count > UINT32_MAX ||
        video_offset > UINT32_MAX - video_count ||
        audio_offset > UINT32_MAX - audio_count ||
        (reuse_interval > 1 &&
         !ensure_previous_velocities(dit, error, error_size))) return 0;

    float *video_rows = malloc(video_count * sizeof(*video_rows));
    float *audio_rows = malloc(audio_count * sizeof(*audio_rows));
    if (!video_rows || !audio_rows) {
        fail(error, error_size, "out of memory packing GPU Euler latents");
        free(video_rows);
        free(audio_rows);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows, video_count) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_count) &&
        h3_gpu_tensor_write_f32_range(dit->video_input, video_offset,
                                      video_rows, video_count) &&
        h3_gpu_tensor_write_f32_range(dit->audio_input, audio_offset,
                                      audio_rows, audio_count);
    if (!ok) fail(error, error_size, "cannot pack/write GPU Euler latents");

    int last_evaluated = -1;
    int previous_evaluated = -1;
    unsigned pending_evaluations = 0;
    int command_active = 0;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise enqueue", step,
               dit->sigmas.steps);
        if (!command_active) {
            ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                        "begin GPU Euler command chain");
            command_active = ok;
        }
        if (!ok) break;
        int evaluate = selected[step];
        if (evaluate) {
            if (last_evaluated >= 0 && reuse_interval > 1) {
                ok = gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_video_velocity, 0,
                    dit->video_output_bf16, 0, video_count),
                    error, error_size, "cache previous video velocity") &&
                    gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_audio_velocity, 0,
                    dit->audio_output_bf16, 0, audio_count),
                    error, error_size, "cache previous audio velocity");
                if (ok) previous_evaluated = last_evaluated;
            }
            if (ok) ok = encode_forward(dit, step, 0, 0,
                                        disable_command_split,
                                        error, error_size);
            if (ok) {
                last_evaluated = step;
                pending_evaluations++;
            }
        }
        if (!ok) break;

        float video_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.video[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        float audio_ratio = evaluate ? 0.0f : extrapolation_ratio(
            dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.audio[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        const h3_gpu_tensor *previous_video = previous_evaluated >= 0
            ? dit->previous_video_velocity : dit->video_output_bf16;
        const h3_gpu_tensor *previous_audio = previous_evaluated >= 0
            ? dit->previous_audio_velocity : dit->audio_output_bf16;
        ok = gpu_op(dit, h3_gpu_euler_bf16(
                dit->gpu, dit->video_input, video_offset,
                dit->video_output_bf16, previous_video, (uint32_t)video_count,
                dit->sigmas.video[step] - dit->sigmas.video[step + 1],
                video_ratio), error, error_size, "GPU video Euler step") &&
             gpu_op(dit, h3_gpu_euler_bf16(
                dit->gpu, dit->audio_input, audio_offset,
                dit->audio_output_bf16, previous_audio, (uint32_t)audio_count,
                dit->sigmas.audio[step] - dit->sigmas.audio[step + 1],
                audio_ratio), error, error_size, "GPU audio Euler step");
        if (ok && (evaluate || preview)) {
            int finish = preview || step + 1 == dit->sigmas.steps ||
                         (window && pending_evaluations >= window);
            ok = gpu_op(dit, finish ? h3_gpu_submit(dit->gpu)
                                    : h3_gpu_continue(dit->gpu),
                        error, error_size,
                        finish ? "submit GPU Euler window"
                               : "continue GPU Euler command chain");
            if (ok && finish) {
                command_active = 0;
                pending_evaluations = 0;
            }
        }
        if (ok && preview) {
            ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent,
                     h3_dit_video_elements(dit));
            if (!ok) {
                fail(error, error_size,
                     "cannot read GPU Euler preview latent at step %d", step);
            } else if (preview(step + 1, dit->sigmas.steps, video_latent,
                               h3_dit_video_elements(dit), preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
            }
        }
        if (ok) report(progress, progress_opaque, "denoise enqueue", step + 1,
                       dit->sigmas.steps);
    }
    if (ok && command_active)
        ok = gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit GPU Euler denoise");
    if (ok) ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_gpu_tensor_read_f32_range(
                     dit->audio_input, audio_offset, audio_rows, audio_count);
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot read GPU Euler latents");
    if (ok) ok = h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent, h3_dit_video_elements(dit)) &&
                 h3_dit_unpack_audio(audio_rows, AUDIO_CHANNELS, dit->audio_t,
                                     audio_latent,
                                     h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot unpack GPU Euler latents");
    free(video_rows);
    free(audio_rows);
    if (ok) report(progress, progress_opaque, "denoise", dit->sigmas.steps,
                   dit->sigmas.steps);
    h3_gpu_profile_mark(dit->gpu, "GPU Euler denoise");
    return ok;
}

int h3_dit_denoise(h3_dit *dit, float *video_latent, float *audio_latent,
                   h3_dit_progress progress, void *progress_opaque,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid DiT denoising arguments");
        return 0;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *video_denoised = malloc(video_count * sizeof(*video_denoised));
    float *audio_denoised = malloc(audio_count * sizeof(*audio_denoised));
    float *old_video = malloc(video_count * sizeof(*old_video));
    float *old_audio = malloc(audio_count * sizeof(*old_audio));
    float *video_next = malloc(video_count * sizeof(*video_next));
    float *audio_next = malloc(audio_count * sizeof(*audio_next));
    if (!video_velocity || !audio_velocity || !video_denoised ||
        !audio_denoised || !old_video || !old_audio || !video_next ||
        !audio_next) {
        fail(error, error_size, "out of memory allocating RES solver state");
        free(video_velocity); free(audio_velocity); free(video_denoised);
        free(audio_denoised); free(old_video); free(old_audio);
        free(video_next); free(audio_next);
        return 0;
    }
    int ok = 1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                            video_velocity, audio_velocity,
                            error, error_size);
        float sigma = dit->sigmas.video[step];
        float timestep = 1.0f - sigma;
        float sigma_from_timestep = 1.0f - timestep;
        float audio_slope = (float)h3_time_shift_slope(
            sigma, h3_video_sigma_shift(), h3_audio_sigma_shift());
        if (ok) {
            for (size_t index = 0; index < video_count; index++)
                video_denoised[index] = video_latent[index] +
                    sigma_from_timestep * video_velocity[index];
            for (size_t index = 0; index < audio_count; index++)
                audio_denoised[index] = audio_latent[index] +
                    sigma_from_timestep * audio_velocity[index] * audio_slope;
            ok = h3_res_step(video_next, video_latent, video_denoised,
                             step ? old_video : NULL, video_count,
                             dit->sigmas.video, step, dit->sigmas.steps) &&
                 h3_res_step(audio_next, audio_latent, audio_denoised,
                             step ? old_audio : NULL, audio_count,
                             dit->sigmas.video, step, dit->sigmas.steps);
            if (!ok) fail(error, error_size, "RES solver rejected step %d", step);
        }
        if (ok) {
            memcpy(video_latent, video_next,
                   video_count * sizeof(*video_latent));
            memcpy(audio_latent, audio_next,
                   audio_count * sizeof(*audio_latent));
            memcpy(old_video, video_denoised,
                   video_count * sizeof(*old_video));
            memcpy(old_audio, audio_denoised,
                   audio_count * sizeof(*old_audio));
            report(progress, progress_opaque, "denoise", step + 1,
                   dit->sigmas.steps);
        }
    }
    free(video_velocity); free(audio_velocity); free(video_denoised);
    free(audio_denoised); free(old_video); free(old_audio);
    free(video_next); free(audio_next);
    h3_gpu_profile_mark(dit->gpu, "RES denoise");
    return ok;
}

int h3_dit_denoise_euler_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent || reuse_interval < 1 ||
        reuse_interval > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid Euler denoising arguments");
        return 0;
    }
    /* Consumed on entry, whichever sampler runs: the caller's state is only
     * guaranteed to live across one denoise, and a prepared DiT can outlive it
     * in the cache. */
    const h3_resume_state *from = dit->resume_from;
    dit->resume_from = NULL;
    /* The one piece of sampler state that is NOT on the host at an evaluation
     * boundary: with --core-reuse N the transformer core is skipped on
     * evaluations that are not a multiple of N, and what stands in for it is
     * dit->core_residual, a hidden-sized BF16 GPU buffer (~350 MiB at
     * 1280x704/124) plus the evaluation counter whose phase selects it. A
     * resume restarts that counter with no residual, so the first resumed
     * evaluation computes a full core and the cycle lands on different steps
     * from there on. Storing the residual would multiply the checkpoint by
     * ten to save nothing, so the combination is refused instead of
     * approximated. --core-reuse 1, the exact default, has no such state. */
    if (dit->resume_path && dit->core_reuse_interval > 1) {
        fail(error, error_size, "resume does not cover --core-reuse %u: the "
             "cached core residual crosses evaluations in a GPU buffer, and "
             "restarting its cycle would change the trajectory",
             dit->core_reuse_interval);
        return 0;
    }
    if (!dit->renoise && gpu_sampler_requested(dit)) {
        /* The GPU sampler keeps the latents and the whole velocity history in
         * device buffers, the history in BF16. Checkpointing it would mean
         * reading back and rounding exactly the state a resume must restore
         * exactly, so it is refused rather than approximated. The path is
         * inert on anything but an M5 anyway. */
        if (dit->resume_path) {
            fail(error, error_size, "resume needs the host Euler sampler; the "
                 "GPU sampler holds its velocity history in BF16 device "
                 "buffers (unset H3_GPU_SAMPLER)");
            return 0;
        }
        return denoise_euler_gpu(dit, video_latent, audio_latent,
                                 reuse_interval, progress, progress_opaque,
                                 preview, preview_opaque,
                                 error, error_size);
    }
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *last_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*last_video)) : NULL;
    float *previous_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*previous_video)) : NULL;
    float *last_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*last_audio)) : NULL;
    float *previous_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*previous_audio)) : NULL;
    if (!video_velocity || !audio_velocity ||
        (reuse_interval > 1 &&
         (!last_video || !previous_video || !last_audio || !previous_audio))) {
        fail(error, error_size, "out of memory allocating Euler velocities");
        free(video_velocity);
        free(audio_velocity);
        free(last_video);
        free(previous_video);
        free(last_audio);
        free(previous_audio);
        return 0;
    }
    int ok = 1;
    int last_evaluated = -1;
    int previous_evaluated = -1;
    int start_step = 0;
    if (from) {
        start_step = from->step;
        last_evaluated = from->last_evaluated;
        previous_evaluated = from->previous_evaluated;
        /* The schedule position is the field that is silently wrong when it is
         * wrong, so it is printed rather than trusted: at the sigma pair below
         * the latent's noise level either matches what the model is told or
         * the output is garbage. */
        fprintf(stderr, "h3: resume enters step %d/%d at video sigma %.9g, "
                "audio sigma %.9g, last evaluated %d, previous %d\n",
                start_step, dit->sigmas.steps,
                (double)dit->sigmas.video[start_step],
                (double)dit->sigmas.audio[start_step],
                last_evaluated, previous_evaluated);
        /* The reuse setting is part of the checkpoint's identity, so these
         * arrays exist on both sides or on neither. */
        if (last_video && from->last_video) {
            memcpy(last_video, from->last_video,
                   video_count * sizeof(*last_video));
            memcpy(last_audio, from->last_audio,
                   audio_count * sizeof(*last_audio));
        }
        if (previous_video && from->previous_video) {
            memcpy(previous_video, from->previous_video,
                   video_count * sizeof(*previous_video));
            memcpy(previous_audio, from->previous_audio,
                   audio_count * sizeof(*previous_audio));
        }
    }
    for (int step = start_step; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        int evaluate = selected[step];
        if (evaluate) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok && reuse_interval > 1) {
                if (last_evaluated >= 0) {
                    memcpy(previous_video, last_video,
                           video_count * sizeof(*previous_video));
                    memcpy(previous_audio, last_audio,
                           audio_count * sizeof(*previous_audio));
                    previous_evaluated = last_evaluated;
                }
                memcpy(last_video, video_velocity,
                       video_count * sizeof(*last_video));
                memcpy(last_audio, audio_velocity,
                       audio_count * sizeof(*last_audio));
                last_evaluated = step;
            }
        } else {
            extrapolate_velocity(
                video_velocity, last_video, previous_video, video_count,
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            extrapolate_velocity(
                audio_velocity, last_audio, previous_audio, audio_count,
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        }
        if (ok && dit->renoise) {
            /* fresh noise per step, seeded by run seed and step: a resumed run
             * draws the same noise as an uninterrupted one */
            uint64_t s = dit->renoise_seed * 0x9E3779B97F4A7C15ull +
                         (uint64_t)(step + 1) * 0xBF58476D1CE4E5B9ull;
            ok = h3_renoise_step(
                     video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], dit->sigmas.video[step + 1], s) &&
                 h3_renoise_step(
                     audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], dit->sigmas.audio[step + 1],
                     s ^ 0x94D049BB133111EBull);
            if (!ok) fail(error, error_size,
                          "renoise sampler rejected step %d", step);
        } else if (ok) {
            ok = h3_euler_velocity_step(
                     video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], dit->sigmas.video[step + 1]) &&
                 h3_euler_velocity_step(
                     audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], dit->sigmas.audio[step + 1]);
            if (!ok) fail(error, error_size,
                          "Euler solver rejected step %d", step);
        }
        if (ok && preview &&
            preview(step + 1, dit->sigmas.steps, video_latent, video_count,
                    preview_opaque)) {
            fail(error, error_size, "denoising preview stopped at step %d",
                 step + 1);
            ok = 0;
        }
        /* The Euler transition above has already moved both latents to their
         * step+1 value, and nothing else in the loop carries state, so this is
         * the seam. Reused steps are not checkpointed: they cost no evaluation
         * and are redone from here for free. */
        if (ok && dit->resume_path && evaluate) {
            h3_resume_state save = {
                .key = dit->resume_key,
                .step = step + 1,
                .steps = dit->sigmas.steps,
                .last_evaluated = last_evaluated,
                .previous_evaluated = previous_evaluated,
                .video_elements = video_count,
                .audio_elements = audio_count,
                .video_latent = video_latent,
                .audio_latent = audio_latent,
                .last_video = last_evaluated >= 0 ? last_video : NULL,
                .last_audio = last_evaluated >= 0 ? last_audio : NULL,
                .previous_video = previous_evaluated >= 0
                    ? previous_video : NULL,
                .previous_audio = previous_evaluated >= 0
                    ? previous_audio : NULL
            };
            ok = h3_resume_write(dit->resume_path, &save, error, error_size);
        }
        if (ok) report(progress, progress_opaque, "denoise", step + 1,
                       dit->sigmas.steps);
    }
    free(video_velocity);
    free(audio_velocity);
    free(last_video);
    free(previous_video);
    free(last_audio);
    free(previous_audio);
    h3_gpu_profile_mark(dit->gpu, "Euler denoise");
    return ok;
}

int h3_dit_denoise_euler(h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return h3_dit_denoise_euler_preview(
        dit, video_latent, audio_latent, reuse_interval,
        progress, progress_opaque, NULL, NULL, error, error_size);
}

void h3_dit_free(h3_dit *dit) {
    if (!dit) return;
    control_free(dit);
    free(dit->dump_row_map);
    for (int i = 0; i < dit->pdd_steps; i++) {
        h3_gpu_tensor_free(dit->pdd_w[i]);
        h3_gpu_tensor_free(dit->pdd_b[i]);
    }
    int steps = h3_dit_schedule_steps(dit->schedule);
    if (dit->row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->row_maps[step]);
    if (dit->reduced_row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->reduced_row_maps[step]);
    if (dit->final_audio_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_audio_maps[step]);
    if (dit->final_video_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_video_maps[step]);
    free(dit->row_maps);
    free(dit->reduced_row_maps);
    free(dit->final_audio_maps);
    free(dit->final_video_maps);
    free_tensor(&dit->refined_text);
    free_tensor(&dit->rope_cos);
    free_tensor(&dit->rope_sin);
    free_tensor(&dit->reduced_rope_cos);
    free_tensor(&dit->reduced_rope_sin);
    free_tensor(&dit->video_patch_w); free_tensor(&dit->video_patch_b);
    free_tensor(&dit->audio_patch_w); free_tensor(&dit->audio_patch_b);
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        free_block(&dit->blocks[block]);
    free_block(&dit->stream_slots[0]);
    free_block(&dit->stream_slots[1]);
    free_block(&dit->int4_slots[0]);
    free_block(&dit->int4_slots[1]);
    free_tensor(&dit->final_norm);
    free_tensor(&dit->final_video_w); free_tensor(&dit->final_video_b);
    free_tensor(&dit->final_audio_w); free_tensor(&dit->final_audio_b);
    free_tensor(&dit->lora_hidden);
    free_tensor(&dit->lora_delta);
#define FREE(field) free_tensor(&dit->field)
    if (dit->activation_aliases) {
        dit->attention_heads = NULL;
        dit->mod_mlp = NULL;
    }
    FREE(video_input); FREE(audio_input);
    FREE(video_projected_f32); FREE(audio_projected_f32);
    FREE(video_projected); FREE(audio_projected);
    FREE(video_projection_map); FREE(audio_projection_map); FREE(hidden);
    FREE(core_input); FREE(core_residual);
    FREE(mod_attention); FREE(qkv); FREE(query); FREE(key); FREE(value);
    FREE(attention_heads); FREE(attention_output);
    FREE(token_pool_pairs); FREE(token_baseline_indices);
    FREE(token_expand_parents); FREE(token_original); FREE(mod_mlp); FREE(fc1); FREE(mlp_chunk_in); FREE(mlp_chunk_out);
    FREE(activated); FREE(mlp_output); FREE(int8_activation);
    FREE(int8_activation_scales); FREE(final_audio_input);
    FREE(final_video_input); FREE(final_audio_inverse);
    FREE(final_video_inverse); FREE(final_audio_norm); FREE(final_video_norm);
    FREE(final_audio_f32); FREE(final_video_f32); FREE(audio_output);
    FREE(video_output);
    FREE(audio_output_bf16); FREE(video_output_bf16);
    FREE(previous_audio_velocity); FREE(previous_video_velocity);
#undef FREE
    free(dit->resume_path);
    free(dit->resume_key);
    h3_dit_schedule_free(dit->schedule);
    if (dit->ssd_streaming && getenv("H3_PROFILE")) {
        double gib = (double)dit->stream_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "h3: %s SSD stream %.3f GiB read in %.3fs (%.3f GiB/s), "
                "unhidden wait %.3fs\n",
                dit->stream_int8 ? "int8" : "BF16", gib, dit->stream_read_seconds,
                dit->stream_read_seconds > 0.0
                    ? gib / dit->stream_read_seconds : 0.0,
                dit->stream_wait_seconds);
    }
    h3_gpu_free(dit->gpu);
    h3_weight_store_free(dit->weights);
    h3_layout_free(&dit->layout);
    free(dit);
}

static int video_shape(int channels, int time, int height, int width,
                       size_t *latent_count, size_t *row_count) {
    if (channels < 1 || time < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2) return 0;
    size_t c = (size_t)channels, t = (size_t)time;
    size_t h = (size_t)height, w = (size_t)width;
    if (c > SIZE_MAX / t || c * t > SIZE_MAX / h ||
        c * t * h > SIZE_MAX / w) return 0;
    *latent_count = c * t * h * w;
    *row_count = t * (h / 2) * (w / 2) * c * 4;
    return 1;
}

int h3_dit_patchify_video(const float *latent, int channels, int time,
                          int height, int width, float *rows,
                          size_t row_elements) {
    size_t latent_count, expected;
    if (!latent || !rows ||
        !video_shape(channels, time, height, width, &latent_count, &expected) ||
        row_elements != expected || latent_count != expected) return 0;
    size_t output = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t input = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            rows[output++] = latent[input];
                        }
    return output == row_elements;
}

int h3_dit_unpatchify_video(const float *rows, int channels, int time,
                            int height, int width, float *latent,
                            size_t latent_elements) {
    size_t expected, row_count;
    if (!rows || !latent ||
        !video_shape(channels, time, height, width, &expected, &row_count) ||
        latent_elements != expected || row_count != expected) return 0;
    size_t input = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t output = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            latent[output] = rows[input++];
                        }
    return input == row_count;
}

int h3_dit_pack_audio(const float *latent, int channels, int time,
                      float *rows, size_t row_elements) {
    if (!latent || !rows || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        row_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t output = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t input = ((size_t)channel * 2 + (size_t)stream) *
                               (size_t)time + (size_t)t;
                rows[output++] = latent[input];
            }
    return output == row_elements;
}

int h3_dit_unpack_audio(const float *rows, int channels, int time,
                        float *latent, size_t latent_elements) {
    if (!rows || !latent || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        latent_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t input = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t output = ((size_t)channel * 2 + (size_t)stream) *
                                (size_t)time + (size_t)t;
                latent[output] = rows[input++];
            }
    return input == latent_elements;
}
