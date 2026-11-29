#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_ffmpeg.h"
#include "h3_lora.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_resume.h"
#include "h3_safetensors.h"
#include "h3_te_cache.h"
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_video_vae.h"
#include "h3_vision_encoder.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static char h3_global_error[512];

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

static void h3_conditioning_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
}

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_clear(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL;
    info->video_decoder = ctx->video_decoder != NULL;
}

static int h3_key_append(h3_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

static int h3_key_file(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    if (!ref2va && !params->first_frame && !params->last_frame &&
        !params->guide_video && !params->history_video &&
        !params->init_video && !params->init_latent &&
        !params->custom_sigmas && !params->control_video) return key.text;
    if (!h3_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d",
                       render_width, render_height, params->frames,
                       params->reference_image_size) ||
        !h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame) ||
        !h3_key_file(&key, "guide", params->guide_video) ||
        !h3_key_file(&key, "history", params->history_video) ||
        !h3_key_file(&key, "init", params->init_video) ||
        !h3_key_file(&key, "initlat", params->init_latent) ||
        !h3_key_append(&key, "|sigmas=%s",
                       params->custom_sigmas ? params->custom_sigmas : "")) goto failed;
    /* UnifiedForge controlnet: only a control run extends the key, so every
     * existing key (te_cache, pinned characters, resume files) stays valid. */
    if (params->control_video &&
        (!h3_key_file(&key, "control", params->control_video) ||
         !h3_key_file(&key, "controlw", params->control_weights) ||
         !h3_key_append(&key, "|control-scale=%.6g|control-end=%.6g",
                        params->control_scale, params->control_end)))
        goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

static char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height,
                             const h3_lora_set *loras) {
    h3_key key = {0};
    if (!h3_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d"
            "|slow=%d%d%d%d%d%d%d%d%d%d",
            conditioning, render_width, render_height, params->frames,
            params->steps, params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer)) {
        free(key.text);
        return NULL;
    }
    /* The active set is part of the prepared-DiT identity: a different key
     * frees and reloads it, which is what redoes refine_text and the AdaLN
     * precompute. Order is significant and never sorted. */
    for (size_t index = 0; index < loras->count; index++) {
        if (!h3_key_file(&key, "lora", loras->entries[index].adapter->path) ||
            !h3_key_append(&key, "|strength=%.9g|from=%.6g",
                           (double)loras->entries[index].strength,
                           (double)loras->entries[index].from_sigma)) {
            free(key.text);
            return NULL;
        }
    }
    return key.text;
}

static int h3_text_embedding_copy(h3_text_embedding *destination,
                                  const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

static int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    return 1;
}

static int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(&rng);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(params->first_frame != NULL) +
                       (size_t)(params->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        for (size_t index = 0; index < count; index++) {
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
        !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
        !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
        !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer) ||
        !h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index);
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    h3_lora_release_all(ctx);
    free(ctx->model_dir);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_params(h3_ctx *ctx, const h3_params *params) {
    if (!params) {
        h3_set_error(ctx, "generation parameters are required");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE ||
        params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    /* A refine pass (--init-video) redraws an existing clip at a higher
     * resolution with a LoRA trained for it (Open-H3-Regenerate goes to 4K);
     * plain generation keeps the released limit. */
    int refine = params->init_video || params->init_latent;
    if (params->init_video && params->init_latent) {
        h3_set_error(ctx, "use --init-video or --init-latent, not both");
        return 0;
    }
    if ((int64_t)params->width * params->height >
        (refine ? (int64_t)3840 * 2176 : (int64_t)H3_MAX_PIXELS)) {
        h3_set_error(ctx, refine ?
            "refine canvas exceeds 3840*2176" :
            "canvas exceeds the released 768*1344 pixel limit");
        return 0;
    }
    /* First/last-frame anchors stay allowed: on a refine they pin the
     * subject's identity (e.g. a sharp still of the clip's own first frame). */
    /* UnifiedForge 2026-11-05: references are allowed (Ref2VA refine — the
     * photos pin identity); a guide is not (it owns the target timeline). */
    if (refine && params->guide_video) {
        h3_set_error(ctx, "an init video is a refine pass: no guide video");
        return 0;
    }
    if ((params->render_width == 0) != (params->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (params->render_width) {
        if (params->render_width < 32 || params->render_height < 32 ||
            params->render_width % H3_CANVAS_MULTIPLE ||
            params->render_height % H3_CANVAS_MULTIPLE ||
            params->render_width > params->width ||
            params->render_height > params->height ||
            (int64_t)params->render_width * params->height !=
                (int64_t)params->render_height * params->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    /* The released workflow targets 362 frames; longer clips are allowed
     * but not validated. */
    if (params->frames < 5 || h3_align_frame_count(params->frames) > 1450) {
        h3_set_error(ctx, "frames must align within the 5..1450 range");
        return 0;
    }
    if (params->steps < 2 || params->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [2, 1000]");
        return 0;
    }
    if (params->denoise_reuse < 1 || params->denoise_reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    if (params->use_int8_row_fc2 != 0 &&
        params->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (params->use_reference_rope != 0 &&
        params->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (params->ssd_streaming != 0 && params->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (params->ssd_streaming && params->use_int8_row_fc2) {
        h3_set_error(ctx, "SSD streaming uses original BF16 weights and cannot "
                         "be combined with int8 row FC2");
        return 0;
    }
    if (params->use_int8_row_fc2 && params->use_slower_bf16_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the BF16 MLP");
        return 0;
    }
    if (params->use_int8_row_fc2 && !h3_device(ctx)->metal4) {
        h3_set_error(ctx, "int8 row FC2 requires an M5-class Metal 4 GPU");
        return 0;
    }
    if (params->preview_denoise != 0 && params->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (params->preview_denoise && !params->on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    if (params->core_reuse > 1 && params->denoise_reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (params->reference_count && !params->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (params->reference_count > 12) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (params->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        params->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (params->reference_count && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    if (params->guide_video && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "a guide video cannot be combined with frame anchors");
        return 0;
    }
    if (params->history_video && (params->reference_count || params->guide_video ||
                                  params->init_video || params->init_latent)) {
        h3_set_error(ctx, "carried history (--history-video) runs on FL2VA only: "
                          "no references, guide or init");
        return 0;
    }
    if (params->control_video) {
        /* UnifiedForge controlnet: the branch reads the whole packed
         * sequence row for row, so it cannot share it with a guide or
         * carried history (their rows would need control rows the checkpoint
         * never saw) nor with token reduction (blocks 4-30 run on pooled
         * rows). */
        if (params->guide_video || params->history_video) {
            h3_set_error(ctx, "--control-video cannot be combined with "
                              "--guide-video or --history-video");
            return 0;
        }
        if (params->token_reduction) {
            h3_set_error(ctx, "--control-video cannot be combined with "
                              "--token-reduction yet");
            return 0;
        }
        if (!(params->control_scale >= 0.0f && params->control_scale <= 2.0f) ||
            !(params->control_end > 0.0f && params->control_end <= 1.0f)) {
            h3_set_error(ctx, "control scale must be in [0,2] and control "
                              "end in (0,1]");
            return 0;
        }
    }
    size_t images = 0, videos = 0, audio_inputs = 0, visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audio_inputs++;
            break;
        case H3_REFERENCE_AUDIO:
            audio_inputs++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audio_inputs++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > 9 || videos > 3 || audio_inputs > 3) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 images, 3 videos, and 3 audio inputs");
        return 0;
    }
    if (params->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
} h3_generation_progress;

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (ctx->cache_enabled && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (ctx->cache_enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !ctx->cache_enabled) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

/* UnifiedForge: read a clip on the target canvas, crop it to the longest
 * valid 17k+5 length that fits the output, and VAE-encode it the way
 * ComfyUI's MiniMax VAE does (encode_temporal): 17-frame clips, the last one
 * padded by repeating its final frame, each giving 5 latent frames, then the
 * trailing 3 tokens dropped. That makes 17k+5 frames land on exactly the
 * target's 5k+2 latent frames, token for token. Encoding the whole clip
 * causally (as reference videos are) gives (N+3)/4 latents and drifts against
 * the target timeline. Returns a channel-major [24, latent_t, h, w] latent. */
static int h3_encode_clip_aligned(h3_ctx *ctx, const char *what,
                                  const char *path,
                                  h3_generation_progress *progress,
                                  const char *vae_path,
                                  int render_width, int render_height,
                                  int frame_count, int latent_w, int latent_h,
                                  h3_video_latent *out, int *usable_out) {
    char detail[512];
    float *pixels = NULL;
    int frames = 0;
    h3_video_latent latent;
    memset(&latent, 0, sizeof(latent));
    memset(out, 0, sizeof(*out));
    if (!h3_ffmpeg_read_video_f32(path, render_width, render_height,
                                  frame_count, &pixels, &frames,
                                  detail, sizeof(detail))) {
        h3_set_error(ctx, "%s: %s", what, detail);
        return 0;
    }
    int usable = frames;
    if (usable > frame_count) usable = frame_count;
    while (usable >= 5 && usable % 17 != 5) usable--;
    if (usable < 5) {
        free(pixels);
        h3_set_error(ctx, "%s is too short (%d frames, need at least 5)",
                     what, frames);
        return 0;
    }
    const int clip_frames = 17, clip_latents = 5, token_drop = 3;
    int clips = (usable + clip_frames - 1) / clip_frames;
    int latent_t = clips * clip_latents - token_drop;
    size_t area = (size_t)render_height * (size_t)render_width;
    size_t latent_area = (size_t)latent_h * (size_t)latent_w;
    float *chunk = malloc(3 * (size_t)clip_frames * area * sizeof(*chunk));
    float *joined = malloc(24 * (size_t)clips * clip_latents * latent_area *
                           sizeof(*joined));
    if (!chunk || !joined) {
        free(chunk);
        free(joined);
        free(pixels);
        h3_set_error(ctx, "out of memory encoding the %s", what);
        return 0;
    }
    for (int clip = 0; clip < clips; clip++) {
        for (int channel = 0; channel < 3; channel++)
            for (int frame = 0; frame < clip_frames; frame++) {
                int source = clip * clip_frames + frame;
                if (source >= usable) source = usable - 1;
                memcpy(chunk + ((size_t)channel * clip_frames + frame) * area,
                       pixels + ((size_t)channel * frames + source) * area,
                       area * sizeof(*chunk));
            }
        if (!h3_video_vae_encode(vae_path, "h3_shaders.metal", chunk,
                                 clip_frames, render_height, render_width,
                                 h3_video_encoder_progress_bridge, progress,
                                 &latent, detail, sizeof(detail))) {
            free(chunk);
            free(joined);
            free(pixels);
            h3_video_latent_free(&latent);
            h3_set_error(ctx, "%s: %s", what, detail);
            return 0;
        }
        if (latent.time != clip_latents || latent.height != latent_h ||
            latent.width != latent_w) {
            free(chunk);
            free(joined);
            free(pixels);
            h3_video_latent_free(&latent);
            h3_set_error(ctx, "%s VAE produced unexpected latent geometry", what);
            return 0;
        }
        for (int channel = 0; channel < 24; channel++)
            memcpy(joined + ((size_t)channel * clips * clip_latents +
                             (size_t)clip * clip_latents) * latent_area,
                   latent.values + (size_t)channel * clip_latents * latent_area,
                   (size_t)clip_latents * latent_area * sizeof(*joined));
        h3_video_latent_free(&latent);
        if (progress->cancelled) {
            free(chunk);
            free(joined);
            free(pixels);
            return 0;
        }
    }
    free(chunk);
    free(pixels);
    /* Drop the trailing tokens: keep the first latent_t of every channel. */
    for (int channel = 1; channel < 24; channel++)
        memmove(joined + (size_t)channel * latent_t * latent_area,
                joined + (size_t)channel * clips * clip_latents * latent_area,
                (size_t)latent_t * latent_area * sizeof(*joined));
    out->values = joined;
    out->time = latent_t;
    out->height = latent_h;
    out->width = latent_w;
    *usable_out = usable;
    return 1;
}

/* UnifiedForge guide: encode the clip aligned to the target timeline,
 * patchify, augment it like every other condition (same seeded stream,
 * restarted per condition) and prepend its rows: guide rows come before
 * references, both in the packed layout and in the condition buffer. */
static int h3_prepend_guide(h3_ctx *ctx, const h3_params *params,
                            h3_generation_progress *progress,
                            const char *vae_path,
                            int render_width, int render_height,
                            int frame_count, int latent_w, int latent_h,
                            float **rows_io, size_t *elements_io,
                            int *guide_latent_t) {
    h3_video_latent latent;
    int usable = 0;
    if (!h3_encode_clip_aligned(ctx, "guide video", params->guide_video,
                                progress, vae_path, render_width,
                                render_height, frame_count, latent_w,
                                latent_h, &latent, &usable))
        return 0;
    if (usable < frame_count)
        fprintf(stderr, "h3: guide covers %d of %d frames\n", usable, frame_count);
    int latent_t = latent.time;
    size_t span = (size_t)latent_t * (size_t)latent_h * (size_t)latent_w / 4 * 96;
    if (span > SIZE_MAX / sizeof(float) - *elements_io) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "guide row count overflows");
        return 0;
    }
    float *combined = malloc((span + *elements_io) * sizeof(*combined));
    if (!combined) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "out of memory packing the guide video");
        return 0;
    }
    if (!h3_dit_patchify_video(latent.values, 24, latent_t, latent_h, latent_w,
                               combined, span)) {
        h3_video_latent_free(&latent);
        free(combined);
        h3_set_error(ctx, "cannot patchify the guide latent");
        return 0;
    }
    h3_video_latent_free(&latent);
    h3_augment_span(combined, span, params->seed);
    if (*elements_io)
        memcpy(combined + span, *rows_io, *elements_io * sizeof(*combined));
    free(*rows_io);
    *rows_io = combined;
    *elements_io += span;
    *guide_latent_t = latent_t;
    fprintf(stderr, "h3: guide video %d frames -> %d latent frames\n",
            usable, latent_t);
    return 1;
}

/* UnifiedForge controlnet: encode the control clip exactly like a guide
 * (VideoX-Fun encode_control_video: ImageNet-normalized pixels, VAE posterior
 * mean, normalized latents, 17-frame clips) but keep it clean: it is read by
 * the control branch, never noised or packed. A short clip repeats its last
 * latent frame (VideoX-Fun repeats the last pixel frame). Rows are the
 * target's patch rows, [target_t * h/2 * w/2, 96]. */
static int h3_encode_control(h3_ctx *ctx, const h3_params *params,
                             h3_generation_progress *progress,
                             const char *vae_path,
                             int render_width, int render_height,
                             int frame_count, int target_t,
                             int latent_w, int latent_h,
                             float **rows_out, size_t *elements_out) {
    h3_video_latent latent;
    int usable = 0;
    *rows_out = NULL;
    *elements_out = 0;
    if (!h3_encode_clip_aligned(ctx, "control video", params->control_video,
                                progress, vae_path, render_width,
                                render_height, frame_count, latent_w,
                                latent_h, &latent, &usable))
        return 0;
    size_t area = (size_t)latent_h * (size_t)latent_w;
    float *values = latent.values;
    if (latent.time < target_t) {
        fprintf(stderr, "h3: control covers %d of %d frames; repeating its "
                "last latent frame\n", usable, frame_count);
        values = malloc(24 * (size_t)target_t * area * sizeof(*values));
        if (!values) {
            h3_video_latent_free(&latent);
            h3_set_error(ctx, "out of memory padding the control latent");
            return 0;
        }
        for (int channel = 0; channel < 24; channel++)
            for (int t = 0; t < target_t; t++) {
                int source = t < latent.time ? t : latent.time - 1;
                memcpy(values + ((size_t)channel * target_t + t) * area,
                       latent.values + ((size_t)channel * latent.time +
                                        source) * area,
                       area * sizeof(*values));
            }
    } else if (latent.time > target_t) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "control latent is longer than the target");
        return 0;
    }
    size_t span = (size_t)target_t * area / 4 * 96;
    float *rows = malloc(span * sizeof(*rows));
    int ok = rows && h3_dit_patchify_video(values, 24, target_t, latent_h,
                                           latent_w, rows, span);
    if (values != latent.values) free(values);
    h3_video_latent_free(&latent);
    if (!ok) {
        free(rows);
        h3_set_error(ctx, "cannot patchify the control latent");
        return 0;
    }
    *rows_out = rows;
    *elements_out = span;
    fprintf(stderr, "h3: control video %d frames -> %d latent frames\n",
            usable, target_t);
    return 1;
}

/* UnifiedForge extend: encode the carried context (see h3.h history_video)
 * and prepend its video rows to the condition rows (history comes first,
 * before the frame anchors); its sound becomes the clean condition audio
 * rows (FL2VA has no other audio conditions). */
static int h3_prepend_history(h3_ctx *ctx, const h3_params *params,
                              h3_generation_progress *progress,
                              const char *vae_path, const char *audio_vae_path,
                              int render_width, int render_height,
                              int latent_w, int latent_h,
                              float **rows_io, size_t *elements_io,
                              float **audio_io, size_t *audio_elements_io,
                              int *history_latent_t, int *history_audio_t,
                              double *history_audio_offset) {
    const int clip_frames = 17, clip_latents = 5;
    char detail[512];
    float *pixels = NULL;
    int frames = 0;
    /* The shared reader keeps 17n+5 frames: the clip carries 22 (17 history
     * + the hand-over frame + padding); repack the first 17 channel-major. */
    if (!h3_ffmpeg_read_video_f32(params->history_video, render_width,
                                  render_height, 22, &pixels, &frames,
                                  detail, sizeof(detail))) {
        h3_set_error(ctx, "history video: %s", detail);
        return 0;
    }
    if (frames < 22) {
        free(pixels);
        h3_set_error(ctx, "history video needs 22 frames (17 history + hand-over "
                          "+ padding), has %d", frames);
        return 0;
    }
    {
        size_t area = (size_t)render_width * (size_t)render_height;
        for (int channel = 1; channel < 3; channel++)
            memmove(pixels + (size_t)channel * clip_frames * area,
                    pixels + (size_t)channel * frames * area,
                    (size_t)clip_frames * area * sizeof(*pixels));
    }
    h3_video_latent latent;
    memset(&latent, 0, sizeof(latent));
    if (!h3_video_vae_encode(vae_path, "h3_shaders.metal", pixels, clip_frames,
                             render_height, render_width,
                             h3_video_encoder_progress_bridge, progress,
                             &latent, detail, sizeof(detail))) {
        free(pixels);
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "history video: %s", detail);
        return 0;
    }
    free(pixels);
    if (latent.time != clip_latents || latent.height != latent_h ||
        latent.width != latent_w) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "history video VAE produced unexpected latent geometry");
        return 0;
    }
    size_t span = (size_t)clip_latents * (size_t)latent_h * (size_t)latent_w / 4 * 96;
    float *combined = malloc((span + *elements_io) * sizeof(*combined));
    if (!combined) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "out of memory packing the history video");
        return 0;
    }
    if (!h3_dit_patchify_video(latent.values, 24, clip_latents, latent_h,
                               latent_w, combined, span)) {
        h3_video_latent_free(&latent);
        free(combined);
        h3_set_error(ctx, "cannot patchify the history latent");
        return 0;
    }
    h3_video_latent_free(&latent);
    h3_augment_span(combined, span, params->seed);
    if (*elements_io)
        memcpy(combined + span, *rows_io, *elements_io * sizeof(*combined));
    free(*rows_io);
    *rows_io = combined;
    *elements_io += span;
    *history_latent_t = clip_latents;

    /* Carried sound: whole 1/40 s latents ending where the picture hands
     * over; the fractional remainder shifts their start on the clock. */
    float *pcm = NULL;
    int samples = 0;
    *history_audio_t = 0;
    *history_audio_offset = 0.0;
    detail[0] = '\0';
    /* The reader needs >= 2 s: the clip's sound runs longer and ENDS at the
     * end of the hand-over frame; we carry its last (17 + 1) frames. */
    double carried_units = (double)(clip_frames + 1) / 24.0 * 40.0;
    if (!h3_ffmpeg_read_audio_f32(params->history_video, 32000 * 8, 1, &pcm,
                                  &samples, detail, sizeof(detail)) ||
        samples < (int)(carried_units / 40.0 * 32000.0)) {
        fprintf(stderr, "h3: history audio: %s\n", detail);
        free(pcm);
        fprintf(stderr, "h3: history video has no usable audio, sound is not carried\n");
        fprintf(stderr, "h3: carried history %d frames -> %d latent frames\n",
                clip_frames, clip_latents);
        return 1;
    }
    double units = carried_units;
    int wanted = (int)floor(units + 1e-6);
    int take = wanted * 800;
    float *tail = malloc((size_t)2 * (size_t)take * sizeof(*tail));
    if (!tail) {
        free(pcm);
        h3_set_error(ctx, "out of memory reading the history audio");
        return 0;
    }
    for (int channel = 0; channel < 2; channel++)
        memcpy(tail + (size_t)channel * take,
               pcm + (size_t)channel * samples + (size_t)(samples - take),
               (size_t)take * sizeof(*tail));
    free(pcm);
    h3_audio_latent alat;
    memset(&alat, 0, sizeof(alat));
    int ok = h3_audio_vae_encode(audio_vae_path, "h3_shaders.metal", tail, take,
                                 h3_audio_encoder_progress_bridge, progress,
                                 &alat, detail, sizeof(detail));
    free(tail);
    if (!ok || alat.channels != 32 || alat.stereo != 2 || alat.length < 1) {
        h3_audio_latent_free(&alat);
        fprintf(stderr, "h3: history audio could not be encoded, sound is not carried\n");
        return 1;
    }
    int count = alat.length < wanted ? alat.length : wanted;
    size_t elements = (size_t)count * 2 * 32;
    float *grown = realloc(*audio_io,
                           (*audio_elements_io + elements) * sizeof(*grown));
    if (!grown) {
        h3_audio_latent_free(&alat);
        h3_set_error(ctx, "out of memory packing the history audio");
        return 0;
    }
    *audio_io = grown;
    float *rows = grown + *audio_elements_io;
    for (int stereo = 0; stereo < 2; stereo++)
        for (int time = 0; time < count; time++)
            for (int channel = 0; channel < 32; channel++)
                rows[((size_t)stereo * count + (size_t)time) * 32 + (size_t)channel] =
                    alat.values[((size_t)channel * 2 + (size_t)stereo) *
                                alat.length + (size_t)time];
    *audio_elements_io += elements;
    *history_audio_t = count;
    *history_audio_offset = units - wanted;
    h3_audio_latent_free(&alat);
    fprintf(stderr, "h3: carried history %d frames -> %d latent frames, "
                    "sound %d latents (offset %.3f)\n",
            clip_frames, clip_latents, count, *history_audio_offset);
    return 1;
}

static int h3_write_wav16(const char *path, const h3_audio_waveform *wave,
                          char *error, size_t error_size) {
    FILE *file = fopen(path, "wb");
    if (!file) {
        snprintf(error, error_size, "cannot write %s: %s", path, strerror(errno));
        return 0;
    }
    uint32_t channels = (uint32_t)wave->channels, rate = (uint32_t)wave->sample_rate;
    uint32_t data = (uint32_t)wave->samples * channels * 2;
    uint32_t riff = 36 + data, fmt_size = 16, byte_rate = rate * channels * 2;
    uint16_t format = 1, ch16 = (uint16_t)channels, align = (uint16_t)(channels * 2), bits = 16;
    int ok = fwrite("RIFF", 1, 4, file) == 4 && fwrite(&riff, 4, 1, file) == 1 &&
             fwrite("WAVEfmt ", 1, 8, file) == 8 && fwrite(&fmt_size, 4, 1, file) == 1 &&
             fwrite(&format, 2, 1, file) == 1 && fwrite(&ch16, 2, 1, file) == 1 &&
             fwrite(&rate, 4, 1, file) == 1 && fwrite(&byte_rate, 4, 1, file) == 1 &&
             fwrite(&align, 2, 1, file) == 1 && fwrite(&bits, 2, 1, file) == 1 &&
             fwrite("data", 1, 4, file) == 4 && fwrite(&data, 4, 1, file) == 1;
    for (int sample = 0; ok && sample < wave->samples; sample++)
        for (int channel = 0; ok && channel < wave->channels; channel++) {
            float v = wave->pcm[(size_t)channel * (size_t)wave->samples + (size_t)sample];
            v = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
            int16_t pcm16 = (int16_t)lrintf(v * 32767.0f);
            ok = fwrite(&pcm16, 2, 1, file) == 1;
        }
    ok = (fclose(file) == 0) && ok;
    if (!ok) snprintf(error, error_size, "cannot write WAV %s", path);
    return ok;
}

/* UnifiedForge latent files: a small safetensors with "video" F32
 * [24,T,H,W] and optional "audio" F32 [32,2,A] (the engine's own normalized
 * layouts) plus string metadata. Written after a run (--save-latent) or by
 * --encode-latent, read by --init-latent. */
static int h3_write_latent_file(const char *path, const float *video,
                                int video_t, int latent_h, int latent_w,
                                const float *audio, int audio_t,
                                int width, int height, int frames,
                                char *error, size_t error_size) {
    size_t vcount = (size_t)24 * video_t * latent_h * latent_w;
    size_t acount = audio ? (size_t)64 * audio_t : 0;
    char header[1024];
    int n = snprintf(header, sizeof(header),
        "{\"__metadata__\":{\"format\":\"unifiedforge_latent_v1\","
        "\"width\":\"%d\",\"height\":\"%d\",\"frames\":\"%d\"},"
        "\"video\":{\"dtype\":\"F32\",\"shape\":[24,%d,%d,%d],"
        "\"data_offsets\":[0,%zu]}",
        width, height, frames, video_t, latent_h, latent_w,
        vcount * sizeof(float));
    if (audio && n > 0 && (size_t)n < sizeof(header))
        n += snprintf(header + n, sizeof(header) - (size_t)n,
            ",\"audio\":{\"dtype\":\"F32\",\"shape\":[32,2,%d],"
            "\"data_offsets\":[%zu,%zu]}",
            audio_t, vcount * sizeof(float),
            (vcount + acount) * sizeof(float));
    if (n <= 0 || (size_t)n + 9 >= sizeof(header)) {
        snprintf(error, error_size, "latent header too long");
        return 0;
    }
    header[n++] = '}';
    while (n % 8) header[n++] = ' ';
    char tmp[4096];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *file = fopen(tmp, "wb");
    if (!file) {
        snprintf(error, error_size, "cannot write %s: %s", tmp, strerror(errno));
        return 0;
    }
    uint64_t size = (uint64_t)n;
    int ok = fwrite(&size, 8, 1, file) == 1 &&
             fwrite(header, 1, (size_t)n, file) == (size_t)n &&
             fwrite(video, sizeof(float), vcount, file) == vcount &&
             (!audio || fwrite(audio, sizeof(float), acount, file) == acount);
    ok = (fclose(file) == 0) && ok;
    if (!ok || rename(tmp, path) != 0) {
        remove(tmp);
        snprintf(error, error_size, "cannot write latent file %s", path);
        return 0;
    }
    return 1;
}

/* Read a latent file into the run's buffers: the video must match the
 * target latent grid exactly; audio is used when its length matches. */
static int h3_read_latent_file(const char *path, float *video,
                               size_t video_count, int video_t, int latent_h,
                               int latent_w, float **audio_out, int *audio_t_out,
                               char *error, size_t error_size) {
    h3_st_header header;
    memset(&header, 0, sizeof(header));
    *audio_out = NULL;
    *audio_t_out = 0;
    if (!h3_st_read_header(path, &header, error, error_size)) return 0;
    const h3_st_tensor *v = h3_st_find(&header, "video");
    if (!v || v->dtype != H3_DTYPE_F32 || v->ndim != 4 || v->shape[0] != 24 ||
        v->shape[1] != (uint64_t)video_t || v->shape[2] != (uint64_t)latent_h ||
        v->shape[3] != (uint64_t)latent_w) {
        snprintf(error, error_size,
                 "%s: video latent must be F32 [24,%d,%d,%d] for this canvas "
                 "and length", path, video_t, latent_h, latent_w);
        h3_st_free_header(&header);
        return 0;
    }
    if (!h3_st_read_data(&header, v, video, video_count * sizeof(float),
                         error, error_size)) {
        h3_st_free_header(&header);
        return 0;
    }
    const h3_st_tensor *a = h3_st_find(&header, "audio");
    if (a && a->dtype == H3_DTYPE_F32 && a->ndim == 3 && a->shape[0] == 32 &&
        a->shape[1] == 2 && a->shape[2] > 0) {
        size_t count = (size_t)h3_st_tensor_elements(a);
        float *audio = malloc(count * sizeof(float));
        if (audio && h3_st_read_data(&header, a, audio, count * sizeof(float),
                                     error, error_size)) {
            *audio_out = audio;
            *audio_t_out = (int)a->shape[2];
        } else {
            free(audio);
        }
    }
    h3_st_free_header(&header);
    return 1;
}

/* UnifiedForge refine (Open-H3-Regenerate style): replace the pure-noise
 * start with the encoded clip renoised to the first sigma of the schedule,
 * x = (1 - s) * clean + s * noise, per stream. The clip must cover the whole
 * output (the caller sizes the run to it). The soundtrack is encoded too when
 * the clip has one and its length matches; otherwise audio starts from noise
 * (the wrapper replaces it with the original track anyway). */
static int h3_apply_init_clip(h3_ctx *ctx, const h3_params *params,
                              h3_generation_progress *progress,
                              const char *vae_path, const char *audio_vae_path,
                              int render_width, int render_height,
                              const h3_temporal_shape *temporal,
                              int latent_w, int latent_h,
                              const h3_sigma_schedule *sigmas,
                              float *video, size_t video_count,
                              float *audio, size_t audio_count) {
    if (params->init_latent) {
        char detail[512];
        float *clean = malloc(video_count * sizeof(*clean));
        float *alat = NULL;
        int alen = 0;
        if (!clean) {
            h3_set_error(ctx, "out of memory reading the init latent");
            return 0;
        }
        if (!h3_read_latent_file(params->init_latent, clean, video_count,
                                 temporal->video_t, latent_h, latent_w,
                                 &alat, &alen, detail, sizeof(detail))) {
            free(clean);
            h3_set_error(ctx, "%s", detail);
            return 0;
        }
        float s = sigmas->video[0];
        for (size_t index = 0; index < video_count; index++)
            video[index] = (1.0f - s) * clean[index] + s * video[index];
        free(clean);
        fprintf(stderr, "h3: init latent %s renoised to video sigma %.6g\n",
                params->init_latent, (double)s);
        size_t target_t = audio_count / 64;
        if (alat) {
            float sa = sigmas->audio[0];
            size_t copy_t = (size_t)alen < target_t ? (size_t)alen : target_t;
            for (size_t row = 0; row < 64; row++)
                for (size_t time = 0; time < copy_t; time++) {
                    float *dst = &audio[row * target_t + time];
                    *dst = (1.0f - sa) * alat[row * (size_t)alen + time] + sa * *dst;
                }
            fprintf(stderr, "h3: init audio %d/%zu latent frames renoised to "
                    "audio sigma %.6g\n", alen, target_t, (double)sa);
            free(alat);
        }
        return 1;
    }
    h3_video_latent latent;
    int usable = 0;
    if (!h3_encode_clip_aligned(ctx, "init video", params->init_video,
                                progress, vae_path, render_width,
                                render_height, temporal->frame_count,
                                latent_w, latent_h, &latent, &usable))
        return 0;
    if (latent.time != temporal->video_t ||
        (size_t)24 * latent.time * latent_h * latent_w != video_count) {
        h3_video_latent_free(&latent);
        h3_set_error(ctx, "init video covers %d of %d frames: request at most "
                     "%d frames", usable, temporal->frame_count, usable);
        return 0;
    }
    float s = sigmas->video[0];
    for (size_t index = 0; index < video_count; index++)
        video[index] = (1.0f - s) * latent.values[index] + s * video[index];
    h3_video_latent_free(&latent);
    fprintf(stderr, "h3: init video %d frames renoised to video sigma %.6g\n",
            usable, (double)s);

    char detail[512];
    float *pcm = NULL;
    int samples = 0;
    int max_samples = (int)llround((double)temporal->frame_count * 32000.0 / H3_FPS);
    if (max_samples > 32000 * 15) max_samples = 32000 * 15;
    if (!h3_ffmpeg_read_audio_f32(params->init_video, max_samples, 1, &pcm,
                                  &samples, detail, sizeof(detail))) {
        free(pcm);
        fprintf(stderr, "h3: init video has no usable audio, audio starts from noise\n");
        return 1;
    }
    h3_audio_latent alat;
    memset(&alat, 0, sizeof(alat));
    int ok = h3_audio_vae_encode(audio_vae_path, "h3_shaders.metal", pcm,
                                 samples, h3_audio_encoder_progress_bridge,
                                 progress, &alat, detail, sizeof(detail));
    free(pcm);
    if (!ok || alat.channels != 32 || alat.stereo != 2 || alat.length < 1) {
        h3_audio_latent_free(&alat);
        fprintf(stderr, "h3: init audio could not be encoded, audio starts from noise\n");
        return 1;
    }
    size_t target_t = audio_count / 64;
    float sa = sigmas->audio[0];
    size_t copy_t = (size_t)alat.length < target_t ? (size_t)alat.length : target_t;
    for (size_t row = 0; row < 64; row++)
        for (size_t time = 0; time < copy_t; time++) {
            float *dst = &audio[row * target_t + time];
            *dst = (1.0f - sa) * alat.values[row * (size_t)alat.length + time] +
                   sa * *dst;
        }
    fprintf(stderr, "h3: init audio %d/%zu latent frames renoised to audio sigma %.6g\n",
            alat.length, target_t, (double)sa);
    h3_audio_latent_free(&alat);
    return 1;
}

/* "--sigmas a,b,c[,0]": an explicit video schedule. The audio stream follows
 * it through the time shift, as ComfyUI does (t_a = 1 - shift(sigma_v)). */
static int h3_custom_schedule_build(const char *text, h3_sigma_schedule *schedule) {
    double video_shift = h3_video_sigma_shift();
    double audio_shift = h3_audio_sigma_shift();
    if (!text || video_shift <= 0.0 || audio_shift <= 0.0) return 0;
    float values[H3_MAX_STEPS + 1];
    int count = 0;
    const char *cursor = text;
    while (*cursor && count <= H3_MAX_STEPS) {
        char *end = NULL;
        double value = strtod(cursor, &end);
        if (end == cursor || value < 0.0 || value > 1.0) return 0;
        if (count && value >= values[count - 1]) return 0;
        values[count++] = (float)value;
        cursor = end;
        while (*cursor == ',' || *cursor == ' ') cursor++;
    }
    if (*cursor || count < 1) return 0;
    if (values[count - 1] != 0.0f) {
        if (count > H3_MAX_STEPS) return 0;
        values[count++] = 0.0f;
    }
    if (count < 2) return 0;
    memset(schedule, 0, sizeof(*schedule));
    schedule->steps = count - 1;
    for (int index = 0; index < count; index++) {
        schedule->video[index] = values[index];
        schedule->audio[index] = (float)h3_time_shift_sigma(
            values[index], video_shift, audio_shift);
    }
    schedule->video[count - 1] = 0.0f;
    schedule->audio[count - 1] = 0.0f;
    return 1;
}

/* UnifiedForge: encode a clip (video at the requested canvas and frames,
 * plus its soundtrack) into a latent file, without loading the DiT. Cheap at
 * draft size; the latent is then upsampled and refined (H3 Regenerate). */
int h3_encode_latent(h3_ctx *ctx, const h3_params *params, const char *out_path) {
    if (!ctx || !params || !params->init_video || !out_path) {
        h3_set_error(ctx, "encode-latent needs --init-video and an output path");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE || params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32");
        return 0;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(params->width, params->height, &latent_w, &latent_h);
    char *vae_path = h3_path(ctx->model_dir, "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, "FL2VA/audio_vae");
    h3_video_latent latent;
    memset(&latent, 0, sizeof(latent));
    float *audio = NULL;
    int audio_t = 0, usable = 0, ok = 0;
    char detail[512];
    if (!vae_path || !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving model paths");
        goto done;
    }
    if (!h3_encode_clip_aligned(ctx, "init video", params->init_video,
                                &progress, vae_path, params->width,
                                params->height, temporal.frame_count,
                                latent_w, latent_h, &latent, &usable))
        goto done;
    {
        float *pcm = NULL;
        int samples = 0;
        int max_samples = (int)llround((double)usable * 32000.0 / H3_FPS);
        if (max_samples > 32000 * 15) max_samples = 32000 * 15;
        if (h3_ffmpeg_read_audio_f32(params->init_video, max_samples, 1, &pcm,
                                     &samples, detail, sizeof(detail))) {
            h3_audio_latent alat;
            memset(&alat, 0, sizeof(alat));
            if (h3_audio_vae_encode(audio_vae_path, "h3_shaders.metal", pcm,
                                    samples, h3_audio_encoder_progress_bridge,
                                    &progress, &alat, detail, sizeof(detail)) &&
                alat.channels == 32 && alat.stereo == 2 && alat.length > 0) {
                audio = alat.values;
                audio_t = alat.length;
                alat.values = NULL;
            }
            h3_audio_latent_free(&alat);
        }
        free(pcm);
    }
    if (!h3_write_latent_file(out_path, latent.values, latent.time, latent_h,
                              latent_w, audio, audio_t, params->width,
                              params->height, usable, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto done;
    }
    fprintf(stderr, "h3: encoded %d frames at %dx%d -> %s (latent %dx%dx%d, audio %d)\n",
            usable, params->width, params->height, out_path, latent.time,
            latent_h, latent_w, audio_t);
    ok = 1;
done:
    h3_video_latent_free(&latent);
    free(audio);
    free(vae_path);
    free(audio_vae_path);
    return ok;
}

/* H3_TE_WARM=1 (Pro's "warm up" of a character): the references are encoded
 * into te_cache, the run stops before the text encoder and the transformer. */
static int h3_tc_warm_stop(h3_ctx *ctx) {
    const char *warm = getenv("H3_TE_WARM");
    if (!warm || strcmp(warm, "1")) return 0;
    h3_tc_report();
    fprintf(stderr, "h3: te_cache: warm-up done, generation skipped\n");
    h3_set_error(ctx, "te_cache warm-up: references encoded, no generation");
    return 1;
}

/* te_cache pinning: the file visual condition IMAGE was read from. */
static const char *h3_visual_source(const h3_params *params, int ref2va,
                                    const size_t *reference_indices,
                                    size_t image) {
    if (ref2va) return params->references[reference_indices[image]].path;
    if (image == 0 && params->first_frame) return params->first_frame;
    return params->last_frame;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_params(ctx, params)) return NULL;
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    /* A guide runs on the Ref2VA DiT even without references (the guide
     * LoRAs were trained there); text then stays a plain prompt, as t2va. */
    int ref2va_model = ref2va || params->guide_video != NULL;
    if (ref2va_model && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, ref2va ?
            "ordered references require the Ref2VA checkpoint" :
            "a guide video requires the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    int guide_latent_t = 0;
    float *control_rows = NULL;
    size_t control_elements = 0;
    char *control_weights = NULL;
    int history_latent_t = 0, history_audio_t = 0;
    double history_audio_offset = 0.0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    h3_lora_set loras;
    memset(&loras, 0, sizeof(loras));
    h3_memory_ceiling ceiling;
    memset(&ceiling, 0, sizeof(ceiling));
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    char *resume_key = NULL;
    h3_resume_state resume;
    memset(&resume, 0, sizeof(resume));
    int resuming = 0;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    char *tokenizer_path = h3_path(ctx->model_dir, ref2va_model ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref2va_model ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    char *dit_path = h3_path(ctx->model_dir, ref2va_model ?
        "Ref2VA/transformer" : "FL2VA/transformer");
    char *vae_path = h3_path(ctx->model_dir, ref2va_model ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref2va_model ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }
    /* Built fresh for this generation, before anything is loaded: a fatal
     * LoRA stops the run instead of delivering a video without it. */
    if (!h3_lora_set_build(ctx, params, &loras)) goto cleanup;
    h3_tc_begin(ctx->model_dir);
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height, &loras);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path,
                       latent_h, latent_w)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (ctx->cache_enabled && ctx->video_decoder &&
        (!ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    if (ctx->cache_enabled && ctx->dit &&
        (!ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    char detail[512];
    /* Gate 1 of the G4 guardrail: before a byte of the checkpoint is read, and
     * always, empty active set included. Any surviving ctx->dit here is the
     * cache hit for this generation, which keeps the weight slots resident
     * across the decoder instead of serialising them, exactly as --preview
     * does. The ceiling is taken once, and gate 2 compares against this one. */
    h3_memory_ceiling_take(ctx->device.recommended_working_set, &ceiling);
    if (!h3_memory_gate_preflight(&ceiling, &loras,
                                  params->preview_denoise || ctx->dit != NULL,
                                  detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(
                        source_width, source_height,
                        render_width, render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference image %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(
                        source_width, source_height,
                        &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference video %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                /* The audio reader caps references at 15 s (h3_ffmpeg.c),
                 * but frame alignment can make a 15 s clip ask for 15.08 s
                 * and the whole run fails with "invalid FFmpeg audio input
                 * arguments". Truncation is already on for this path, so
                 * clamp instead of failing. */
                if (max_samples > 32000 * 15) max_samples = 32000 * 15;
                if (max_samples < 64000) {
                    h3_set_error(ctx,
                        "video soundtrack %zu requires at least 2 seconds; "
                        "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            h3_tc_source(audio_path);
            int audio_ok = h3_tc_audio_vae_encode(
                    audio_vae_path, "h3_shaders.metal", pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail));
            h3_tc_source(NULL);
            if (!audio_ok) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
            if (!h3_ffmpeg_read_image_f32(
                    params->first_frame, render_width, render_height,
                    H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(
                    params->last_frame, render_width, render_height,
                    H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count) {
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t rows = (size_t)image_latent_t *
                          (size_t)image_latent_h * (size_t)image_latent_w / 4;
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        condition_video_rows = malloc(condition_video_elements *
                                      sizeof(*condition_video_rows));
        if (!condition_video_rows) {
            h3_set_error(ctx, "out of memory allocating visual condition rows");
            goto cleanup;
        }
        size_t condition_offset = 0;
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            h3_tc_source(h3_visual_source(params, ref2va,
                                          visual_reference_indices, image));
            int vae_ok = h3_tc_video_vae_encode(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail));
            h3_tc_source(NULL);
            if (!vae_ok) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            h3_tc_source(h3_visual_source(params, ref2va,
                                          visual_reference_indices, image));
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_tc_vision_encode(
                        text_path, "h3_shaders.metal", condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_tc_vision_encode(
                        text_path, "h3_shaders.metal", pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        h3_tc_source(NULL);
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
        if (h3_tc_warm_stop(ctx)) goto cleanup;
        h3_progress_emit(&progress, "text encoder", 0, 50);
        int text_ok = ref2va ? h3_tc_ref2va(tokenizer_path,
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_tc_fl2va(tokenizer_path,
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
    } else {
        if (h3_tc_warm_stop(ctx)) goto cleanup;
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_tc_text_encode(
                text_path, "h3_shaders.metal", ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    h3_tc_report();
    conditioned = visual_count != 0 || condition_audio_elements != 0;
    if (ctx->cache_enabled) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
    }
    }
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (params->guide_video) {
        if (!h3_prepend_guide(ctx, params, &progress, vae_path,
                              render_width, render_height,
                              temporal.frame_count, latent_w, latent_h,
                              &condition_video_rows,
                              &condition_video_elements,
                              &guide_latent_t)) goto cleanup;
        conditioned = 1;
    }
    if (params->history_video) {
        if (!h3_prepend_history(ctx, params, &progress, vae_path, audio_vae_path,
                                render_width, render_height, latent_w, latent_h,
                                &condition_video_rows, &condition_video_elements,
                                &condition_audio_rows, &condition_audio_elements,
                                &history_latent_t, &history_audio_t,
                                &history_audio_offset)) goto cleanup;
        conditioned = 1;
    }
    if (params->control_video) {
        control_weights = params->control_weights ?
            strdup(params->control_weights) :
            h3_path(ctx->model_dir,
                    "../controlnet/h3_controlnet_union2_native.safetensors");
        if (!control_weights) {
            h3_set_error(ctx, "out of memory naming the control weights");
            goto cleanup;
        }
        if (!h3_encode_control(ctx, params, &progress, vae_path,
                               render_width, render_height,
                               temporal.frame_count, temporal.video_t,
                               latent_w, latent_h, &control_rows,
                               &control_elements)) goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? params->reference_count : 0,
                           guide_latent_t, history_latent_t,
                           history_audio_t, history_audio_offset};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_sigma_schedule sigmas;
    if (params->custom_sigmas ?
            !h3_custom_schedule_build(params->custom_sigmas, &sigmas) :
            !h3_serving_schedule_build(params->steps, &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (conditioned) {
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements,
            &loras,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    } else {
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            &loras,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    /* UnifiedForge controlnet: attached per run, so a cached DiT never
     * carries another run's control (or keeps one this run did not ask for). */
    if (!h3_dit_set_control(dit, control_weights, control_rows,
                            control_elements, params->control_scale,
                            params->control_end, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_dit_arm_memory_gate(dit, &ceiling);
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    video = malloc(video_count * sizeof(*video));
    audio = malloc(audio_count * sizeof(*audio));
    if (!video || !audio) {
        h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    if (params->resume_path && *params->resume_path) {
        /* The prepared-DiT key is already this run's identity for everything
         * baked into the model, down to the prompt and the adapters with
         * their strengths; the seed and the two reuse controls are what it
         * does not cover. */
        char reuse_tag[512];
        snprintf(reuse_tag, sizeof(reuse_tag), "%s|renoise",
                 getenv("H3_REUSE_STEPS") ? getenv("H3_REUSE_STEPS") : "");
        resume_key = h3_resume_key(prepared_key, params->seed,
                                   params->denoise_reuse,
                                   params->sampler_renoise ? reuse_tag
                                                           : getenv("H3_REUSE_STEPS"));
        struct stat resume_status;
        if (!resume_key) {
            h3_set_error(ctx, "out of memory building the resume identity");
            goto cleanup;
        }
        if (stat(params->resume_path, &resume_status) == 0) {
            if (!h3_resume_read(params->resume_path, resume_key, video_count,
                                audio_count, &resume, detail,
                                sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            resuming = 1;
            memcpy(video, resume.video_latent,
                   video_count * sizeof(*video));
            memcpy(audio, resume.audio_latent,
                   audio_count * sizeof(*audio));
            fprintf(stderr, "h3: resuming %s at step %d of %d\n",
                    params->resume_path, resume.step, resume.steps);
        }
        if (!h3_dit_set_resume(dit, params->resume_path, resume_key,
                               resuming ? &resume : NULL)) {
            h3_set_error(ctx, "out of memory arming the resume checkpoint");
            goto cleanup;
        }
    } else if (!h3_dit_set_resume(dit, NULL, NULL, NULL)) {
        h3_set_error(ctx, "cannot disarm the resume checkpoint");
        goto cleanup;
    }
    /* The released server initializes each modality from a separate generator
     * carrying the same requested seed. */
    if (!resuming) {
        h3_rng video_rng, audio_rng;
        h3_rng_seed(&video_rng, params->seed);
        h3_rng_seed(&audio_rng, params->seed);
        h3_rng_fill_normal(&video_rng, video, video_count);
        h3_rng_fill_normal(&audio_rng, audio, audio_count);
        if ((params->init_video || params->init_latent) &&
            !h3_apply_init_clip(ctx, params, &progress, vae_path,
                                audio_vae_path, render_width, render_height,
                                &temporal, latent_w, latent_h, &sigmas,
                                video, video_count, audio, audio_count))
            goto cleanup;
    }
    h3_dit_set_renoise(dit, params->sampler_renoise, params->seed);
    if (params->sampler_renoise)
        fprintf(stderr, "h3: renoise sampler (x0 re-noised each step), %d steps\n",
                sigmas.steps);
    if (!h3_dit_denoise_euler_preview(
            dit, video, audio, params->denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            detail, sizeof(detail))) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    if (!dit_is_cached) h3_dit_free(dit);
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->save_latent) {
        if (!h3_write_latent_file(params->save_latent, video, temporal.video_t,
                                  latent_h, latent_w, audio, temporal.audio_t,
                                  params->width, params->height,
                                  temporal.frame_count, detail, sizeof(detail)))
            fprintf(stderr, "h3: warning: %s\n", detail);
        else
            fprintf(stderr, "h3: saved latent %s\n", params->save_latent);
    }
    h3_progress_emit(&progress, "audio VAE", 0, 7);
    if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                             temporal.audio_t, h3_audio_vae_progress_bridge,
                             &progress, &waveform, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(audio);
    audio = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->skip_video_decode) {
        /* UnifiedForge: the video is decoded outside (fast VAE decoder from
         * the saved latent); write only the soundtrack, as 16-bit WAV. */
        if (params->output_path && *params->output_path &&
            !h3_write_wav16(params->output_path, &waveform, detail,
                            sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        result = calloc(1, sizeof(*result));
        if (!result) {
            h3_set_error(ctx, "out of memory creating generation result");
            goto cleanup;
        }
        result->width = params->width;
        result->height = params->height;
        result->frames = temporal.frame_count;
        result->fps = H3_FPS;
        result->sample_rate = waveform.sample_rate;
        result->seed = params->seed;
        goto cleanup;
    }
    if (!preview_decoder && ctx->cache_enabled) {
        h3_progress_emit(&progress, "video VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "video VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    int video_ok = preview_decoder ?
        h3_video_vae_decoder_decode(
            preview_decoder, video, temporal.video_t, &frames,
            detail, sizeof(detail)) :
        h3_video_vae_decode(
            vae_path, "h3_shaders.metal", video,
            temporal.video_t, latent_h, latent_w,
            h3_vae_progress_bridge, &progress, &frames,
            detail, sizeof(detail));
    if (!video_ok) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(video);
    video = NULL;
    if (progress.cancelled) goto cleanup;
    size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                       (size_t)frames.width * 3;
    rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
    if (!rgb8) {
        h3_set_error(ctx, "out of memory converting generated RGB frames");
        goto cleanup;
    }
    int output_width = frames.width;
    int output_height = frames.height;
    if (output_width != params->width || output_height != params->height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb8, frames.frames, output_width, output_height,
                params->width, params->height, &resized)) {
            h3_set_error(ctx, "cannot resize generated RGB frames");
            goto cleanup;
        }
        free(rgb8);
        rgb8 = resized;
        output_width = params->width;
        output_height = params->height;
    }
    if (params->on_frame) {
        size_t frame_bytes = (size_t)output_width * (size_t)output_height * 3;
        for (int index = 0; index < frames.frames; index++) {
            h3_frame frame = {output_width, output_height, output_width * 3,
                              rgb8 + (size_t)index * frame_bytes,
                              index, frames.frames, -1, 0};
            if (params->on_frame(&frame, params->callback_opaque)) {
                h3_set_error(ctx, "generation cancelled while delivering frame %d",
                             index);
                goto cleanup;
            }
        }
    }
    if (params->output_path && *params->output_path) {
        h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
        if (!h3_ffmpeg_write_av_rgb24_f32(
                params->output_path, rgb8, frames.frames, output_width,
                output_height, H3_FPS, waveform.pcm, waveform.samples,
                waveform.channels, waveform.sample_rate,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "FFmpeg", frames.frames, frames.frames);
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;

cleanup:
    h3_lora_set_free(&loras);
    free(conditioning_key);
    free(prepared_key);
    free(decoder_key);
    free(resume_key);
    h3_resume_release(&resume);
    free(tokenizer_path); free(text_path); free(dit_path); free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(control_rows);
    free(control_weights);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    free(video); free(audio); free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);
    return result;
}

/* ---- h3image: MiniMax-H3-Image text-to-image -------------------------------
 * The image DiT is the H3 transformer without its audio stream, distilled to
 * six sampling steps with one output head per step (PDD). The packed sequence
 * is [text | image]: text rows at rotary t = 0..n-1, image rows at t = n on
 * the same area-normalised (h, w) grid H3 uses, so the existing layout builder
 * produces it with latent_t = 1 and audio_t = 0. The prompt is used verbatim
 * (no template, no special tokens, at most 4096 tokens) and the DiT reads text
 * layer 50, as in the reference pipeline (diffusers MiniMaxH3Image*, Apache-2.0,
 * read for the algorithm, not copied). */

#define H3_IMAGE_MAX_TEXT_TOKENS 4096
#define H3_IMAGE_STEPS 6

static int h3_image_read_sigmas(const char *model_dir, float *sigmas,
                                char *error, size_t error_size) {
    char *path = h3_path(model_dir, "pdd_config.json");
    FILE *file = path ? fopen(path, "rb") : NULL;
    char text[4096];
    size_t length = file ? fread(text, 1, sizeof(text) - 1, file) : 0;
    if (file) fclose(file);
    text[length] = '\0';
    const char *cursor = strstr(text, "\"sigmas\"");
    cursor = cursor ? strchr(cursor, '[') : NULL;
    int count = 0;
    while (cursor && *cursor && *cursor != ']' && count <= H3_IMAGE_STEPS) {
        cursor++;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (*cursor == ']') break;
        char *end = NULL;
        double value = strtod(cursor, &end);
        if (end == cursor) break;
        sigmas[count++] = (float)value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (*cursor != ',') break;
    }
    int ok = count == H3_IMAGE_STEPS + 1 && sigmas[0] == 1.0f &&
             sigmas[H3_IMAGE_STEPS] == 0.0f;
    for (int i = 1; ok && i <= H3_IMAGE_STEPS; i++)
        if (!(sigmas[i] < sigmas[i - 1])) ok = 0;
    if (!ok)
        snprintf(error, error_size, "%s: expected %d decreasing sigmas from 1 "
                 "to 0", path ? path : "pdd_config.json", H3_IMAGE_STEPS + 1);
    free(path);
    return ok;
}

/* H3_IMAGE_DUMP=DIR writes the run's intermediates as raw F32/U32 files for
 * the component checks against the reference. */
static void h3_image_dump(const char *name, const void *data, size_t bytes) {
    const char *dir = getenv("H3_IMAGE_DUMP");
    if (!dir || !*dir || !data) return;
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *file = fopen(path, "wb");
    if (!file) return;
    fwrite(data, 1, bytes, file);
    fclose(file);
}

#define H3_IMAGE_MAX_REFERENCES 16

/* The size a MiniMax-H3-Image reference is resized to for one consumer (the
 * released rule, after diffusers `bound_short_edge`, Apache-2.0): a short
 * edge inside [min_edge, max_edge] keeps the size, otherwise the image is
 * scaled so the short edge lands on the nearer bound and both sides round to
 * `multiple` (round-half-even, as Python's round). */
static void h3_image_bound_short_edge(int width, int height, int min_edge,
                                      int max_edge, int multiple,
                                      int *out_width, int *out_height) {
    int short_edge = width < height ? width : height;
    if (short_edge >= min_edge && short_edge <= max_edge) {
        *out_width = width;
        *out_height = height;
        return;
    }
    double scale = (double)(short_edge < min_edge ? min_edge : max_edge) /
                   (double)short_edge;
    int w = (int)nearbyint((double)width * scale / multiple) * multiple;
    int h = (int)nearbyint((double)height * scale / multiple) * multiple;
    *out_width = w > multiple ? w : multiple;
    *out_height = h > multiple ? h : multiple;
}

/* Qwen's image processor resize (`smart_resize`): both sides to the nearest
 * multiple of 32 inside its pixel budget. */
static void h3_image_qwen_size(int width, int height, int *out_width,
                               int *out_height) {
    const double factor = 32.0, min_pixels = 65536.0, max_pixels = 16777216.0;
    double h = nearbyint(height / factor) * factor;
    double w = nearbyint(width / factor) * factor;
    if (h < factor) h = factor;
    if (w < factor) w = factor;
    if (h * w > max_pixels) {
        double beta = sqrt((double)height * width / max_pixels);
        h = floor(height / beta / factor) * factor;
        w = floor(width / beta / factor) * factor;
        if (h < factor) h = factor;
        if (w < factor) w = factor;
    } else if (h * w < min_pixels) {
        double beta = sqrt(min_pixels / ((double)height * width));
        h = ceil(height * beta / factor) * factor;
        w = ceil(width * beta / factor) * factor;
    }
    *out_width = (int)w;
    *out_height = (int)h;
}

/* Exactly `count` F32 values from DIR/NAME, for runs that must share their
 * noise with the reference. Returns 1 when read, 0 when the file is absent,
 * -1 on a size mismatch. */
static int h3_image_read_f32(const char *dir, const char *name, float *values,
                             size_t count) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *file = fopen(path, "rb");
    if (!file) return 0;
    size_t got = fread(values, sizeof(*values), count, file);
    int extra = fgetc(file) != EOF;
    fclose(file);
    return got == count && !extra ? 1 : -1;
}

/* One edit reference: Qwen vision output at the text-encoder size, and the
 * noised conditioning rows of its VAE latent appended to *rows. */
static int h3_image_encode_reference(
        h3_ctx *ctx, const h3_params *params, h3_generation_progress *progress,
        size_t index, const char *text_path, const char *vae_path,
        h3_rng *rng, h3_vision_output *vision, h3_layout_ref *layout_ref,
        float **rows, size_t *row_elements) {
    char detail[512], name[96];
    const char *path = params->references[index].path;
    const char *noise_dir = getenv("H3_IMAGE_REF_NOISE");
    float *pixels = NULL, *cropped = NULL, *posterior_noise = NULL;
    float *noise = NULL;
    h3_video_latent latent;
    memset(&latent, 0, sizeof(latent));
    int ok = 0;
    int source_w = 0, source_h = 0;
    if (!h3_ffprobe_visual_size(path, &source_w, &source_h, detail,
                                sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        return 0;
    }
    if (source_w < 32 || source_h < 32) {
        h3_set_error(ctx, "reference image %zu needs at least 32 pixels on "
                     "each side, got %dx%d", index + 1, source_w, source_h);
        return 0;
    }

    /* Text-encoder copy: short edge exactly 1024, then Qwen's own rounding. */
    int vision_w, vision_h;
    h3_image_bound_short_edge(source_w, source_h, 1024, 1024, 32,
                              &vision_w, &vision_h);
    h3_image_qwen_size(vision_w, vision_h, &vision_w, &vision_h);
    if (!h3_ffmpeg_read_image_f32(path, vision_w, vision_h,
                                  H3_IMAGE_FIT_STRETCH, &pixels,
                                  detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    snprintf(name, sizeof(name), "ref%zu_vision_pixels.f32", index + 1);
    h3_image_dump(name, pixels,
                  (size_t)3 * vision_w * vision_h * sizeof(*pixels));
    h3_tc_source(path);
    int vision_ok = h3_tc_vision_encode(text_path, "h3_shaders.metal", pixels, 1,
                               vision_h, vision_w, h3_vision_progress_bridge,
                               progress, vision, detail, sizeof(detail));
    h3_tc_source(NULL);
    if (!vision_ok) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(pixels);
    pixels = NULL;
    if (progress->cancelled) goto cleanup;

    /* VAE copy: short edge inside [1024, 2048], own aspect ratio; cropped at
     * the top left to whole VAE cells, and its latent to whole patches. */
    int vae_w, vae_h;
    h3_image_bound_short_edge(source_w, source_h, 1024, 2048, 32,
                              &vae_w, &vae_h);
    if (!h3_ffmpeg_read_image_f32(path, vae_w, vae_h, H3_IMAGE_FIT_STRETCH,
                                  &pixels, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    int crop_w = vae_w / H3_VAE_SPATIAL_RATIO * H3_VAE_SPATIAL_RATIO;
    int crop_h = vae_h / H3_VAE_SPATIAL_RATIO * H3_VAE_SPATIAL_RATIO;
    const float *encoder_pixels = pixels;
    if (crop_w != vae_w || crop_h != vae_h) {
        cropped = malloc((size_t)3 * crop_w * crop_h * sizeof(*cropped));
        if (!cropped) {
            h3_set_error(ctx, "out of memory cropping reference image");
            goto cleanup;
        }
        for (int channel = 0; channel < 3; channel++)
            for (int y = 0; y < crop_h; y++)
                memcpy(cropped + ((size_t)channel * crop_h + y) * crop_w,
                       pixels + ((size_t)channel * vae_h + y) * vae_w,
                       (size_t)crop_w * sizeof(*cropped));
        encoder_pixels = cropped;
    }
    int full_h = crop_h / H3_VAE_SPATIAL_RATIO;
    int full_w = crop_w / H3_VAE_SPATIAL_RATIO;
    int latent_h = full_h / 2 * 2, latent_w = full_w / 2 * 2;
    size_t full_count = (size_t)24 * full_h * full_w;
    size_t count = (size_t)24 * latent_h * latent_w;
    posterior_noise = malloc(full_count * sizeof(*posterior_noise));
    noise = malloc(count * sizeof(*noise));
    if (!posterior_noise || !noise) {
        h3_set_error(ctx, "out of memory allocating reference noise");
        goto cleanup;
    }
    /* Both draws come off the request's reference stream, in order; a file in
     * H3_IMAGE_REF_NOISE replaces a draw (reference checks). */
    h3_rng_fill_normal(rng, posterior_noise, full_count);
    h3_rng_fill_normal(rng, noise, count);
    if (noise_dir && *noise_dir) {
        snprintf(name, sizeof(name), "ref%zu_posterior_noise.f32", index + 1);
        int a = h3_image_read_f32(noise_dir, name, posterior_noise, full_count);
        snprintf(name, sizeof(name), "ref%zu_noise.f32", index + 1);
        int b = h3_image_read_f32(noise_dir, name, noise, count);
        if (a < 0 || b < 0) {
            h3_set_error(ctx, "H3_IMAGE_REF_NOISE: reference %zu noise files "
                         "must hold [24,%d,%d] and [24,%d,%d] F32", index + 1,
                         full_h, full_w, latent_h, latent_w);
            goto cleanup;
        }
        fprintf(stderr, "h3: reference %zu noise from files: posterior %s, "
                "conditioning %s\n", index + 1, a ? "yes" : "no",
                b ? "yes" : "no");
    }
    snprintf(name, sizeof(name), "ref%zu_posterior_noise.f32", index + 1);
    h3_image_dump(name, posterior_noise, full_count * sizeof(*posterior_noise));
    snprintf(name, sizeof(name), "ref%zu_noise.f32", index + 1);
    h3_image_dump(name, noise, count * sizeof(*noise));
    h3_tc_source(path);
    int vae_ok = h3_tc_video_vae_encode_image_sampled(
            vae_path, "h3_shaders.metal", encoder_pixels, crop_h, crop_w,
            posterior_noise, h3_video_encoder_progress_bridge, progress,
            &latent, detail, sizeof(detail));
    h3_tc_source(NULL);
    if (!vae_ok) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (latent.time != 1 || latent.height != full_h || latent.width != full_w) {
        h3_set_error(ctx, "reference VAE produced unexpected latent geometry");
        goto cleanup;
    }
    /* Crop to whole patches, then noise to the conditioning level:
     * t * x + (1 - t) * noise with t = 0.999 and `1 - t` evaluated in
     * float32, as the released model mixes it. */
    float *clean = malloc(count * sizeof(*clean));
    if (!clean) {
        h3_set_error(ctx, "out of memory packing reference latent");
        goto cleanup;
    }
    for (int channel = 0; channel < 24; channel++)
        for (int y = 0; y < latent_h; y++)
            memcpy(clean + ((size_t)channel * latent_h + y) * latent_w,
                   latent.values + ((size_t)channel * full_h + y) * full_w,
                   (size_t)latent_w * sizeof(*clean));
    snprintf(name, sizeof(name), "ref%zu_latent.f32", index + 1);
    h3_image_dump(name, clean, count * sizeof(*clean));
    const float level = 0.999f;
    const float rest = 1.0f - level;
    for (size_t at = 0; at < count; at++)
        clean[at] = level * clean[at] + rest * noise[at];
    size_t elements = (size_t)latent_h * latent_w / 4 * 96;
    float *grown = realloc(*rows, (*row_elements + elements) * sizeof(*grown));
    if (!grown) {
        free(clean);
        h3_set_error(ctx, "out of memory packing reference rows");
        goto cleanup;
    }
    *rows = grown;
    int packed = h3_dit_patchify_video(clean, 24, 1, latent_h, latent_w,
                                       grown + *row_elements, elements);
    free(clean);
    if (!packed) {
        h3_set_error(ctx, "cannot patchify reference latent");
        goto cleanup;
    }
    *row_elements += elements;
    *layout_ref = (h3_layout_ref){H3_LAYOUT_REF_IMAGE, 1, latent_h, latent_w, 0};
    {
        const char *dir = getenv("H3_IMAGE_DUMP");
        if (dir && *dir) {
            char info[4096];
            snprintf(info, sizeof(info), "%s/ref%zu_geometry.txt", dir,
                     index + 1);
            FILE *file = fopen(info, "w");
            if (file) {
                fprintf(file, "source %d %d\nvision %d %d\nvae %d %d\n"
                        "latent_full %d %d\nlatent %d %d\n", source_w, source_h,
                        vision_w, vision_h, vae_w, vae_h, full_w, full_h,
                        latent_w, latent_h);
                fclose(file);
            }
        }
    }
    fprintf(stderr, "h3: reference %zu: %dx%d -> vision %dx%d (%zu tokens), "
            "latent %dx%d (%zu rows)\n", index + 1, source_w, source_h,
            vision_w, vision_h, vision->tokens, latent_w, latent_h,
            (size_t)latent_h * latent_w / 4);
    ok = 1;

cleanup:
    free(pixels); free(cropped); free(posterior_noise); free(noise);
    h3_video_latent_free(&latent);
    return ok;
}

h3_result *h3_generate_image(h3_ctx *ctx, const char *prompt,
                             const h3_params *params) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!prompt || !*prompt || !params || !params->image_model) {
        h3_set_error(ctx, "image generation needs a prompt and --image-model");
        return NULL;
    }
    int width = params->width, height = params->height;
    if (width < 256 || height < 256 || width % 32 || height % 32 ||
        (double)width * height > 25.0 * 1024 * 1024) {
        h3_set_error(ctx, "image size must be multiples of 32, at least 256, "
                     "at most ~26 MP (best 4-20 MP)");
        return NULL;
    }
    if (!params->save_latent) {
        h3_set_error(ctx, "image generation writes a latent: pass --save-latent");
        return NULL;
    }
    if (params->first_frame || params->last_frame ||
        params->guide_video || params->history_video || params->init_video ||
        params->init_latent || params->token_reduction ||
        params->core_reuse > 1 || params->denoise_reuse > 1) {
        h3_set_error(ctx, "image generation takes a prompt and --ref-image "
                     "references only (no frames, guides, reuse or token "
                     "reduction)");
        return NULL;
    }
    size_t reference_count = params->reference_count;
    if (reference_count > H3_IMAGE_MAX_REFERENCES) {
        h3_set_error(ctx, "image editing takes at most %d reference images",
                     H3_IMAGE_MAX_REFERENCES);
        return NULL;
    }
    for (size_t index = 0; index < reference_count; index++)
        if (params->references[index].kind != H3_REFERENCE_IMAGE) {
            h3_set_error(ctx, "image editing references must be images "
                         "(--ref-image)");
            return NULL;
        }
    h3_generation_progress progress = {ctx, params, 0};
    char detail[512];
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_dit *dit = NULL;
    h3_lora_set loras;
    memset(&loras, 0, sizeof(loras));
    h3_memory_ceiling ceiling;
    memset(&ceiling, 0, sizeof(ceiling));
    float *latent = NULL, *velocity = NULL;
    h3_result *result = NULL;
    /* Edit references: Qwen vision outputs, layout entries and the noised
     * conditioning rows, all in request order (= `Picture i`). */
    h3_vision_output visions[H3_IMAGE_MAX_REFERENCES];
    memset(visions, 0, sizeof(visions));
    h3_layout_ref layout_references[H3_IMAGE_MAX_REFERENCES];
    memset(layout_references, 0, sizeof(layout_references));
    float *condition_rows = NULL;
    size_t condition_elements = 0;
    uint32_t *edit_ids = NULL;
    char *vae_path = h3_path(ctx->model_dir, "FL2VA/video_vae/source");
    int latent_w = width / H3_VAE_SPATIAL_RATIO;
    int latent_h = height / H3_VAE_SPATIAL_RATIO;
    char *tokenizer_path = h3_path(params->image_model, "tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, "FL2VA/text_encoder");
    char *dit_path = h3_path(params->image_model, "transformer");
    char *heads_path = h3_path(params->image_model, "pdd_fused_heads.safetensors");
    if (!tokenizer_path || !text_path || !dit_path || !heads_path ||
        !vae_path) {
        h3_set_error(ctx, "out of memory resolving image model paths");
        goto cleanup;
    }
    float pdd_sigmas[H3_IMAGE_STEPS + 1];
    if (!h3_image_read_sigmas(params->image_model, pdd_sigmas, detail,
                              sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (!h3_lora_set_build(ctx, params, &loras)) goto cleanup;
    h3_memory_ceiling_take(ctx->device.recommended_working_set, &ceiling);
    if (!h3_memory_gate_preflight(&ceiling, &loras, 0, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }

    h3_tc_begin(ctx->model_dir);
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    if (reference_count) {
        /* Edit: the image VAE's encoder is the H3 video encoder (identical
         * weights), so the references go through FL2VA/video_vae. The
         * reference noise has its own stream so the target noise of a seed
         * is the same with and without references. */
        h3_rng reference_rng;
        h3_rng_seed(&reference_rng,
                    params->seed ^ UINT64_C(0x9E3779B97F4A7C15));
        for (size_t index = 0; index < reference_count; index++) {
            if (!h3_image_encode_reference(
                    ctx, params, &progress, index, text_path, vae_path,
                    &reference_rng, &visions[index],
                    &layout_references[index], &condition_rows,
                    &condition_elements)) goto cleanup;
            if (progress.cancelled) goto cleanup;
        }
        h3_image_dump("ref_rows.f32", condition_rows,
                      condition_elements * sizeof(*condition_rows));
        if (h3_tc_warm_stop(ctx)) goto cleanup;
        h3_progress_emit(&progress, "tokenizer", 1, 1);
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_tc_image_edit(tokenizer_path,
                tokenizer, text_path, "h3_shaders.metal", prompt,
                H3_IMAGE_MAX_TEXT_TOKENS, visions, reference_count,
                h3_text_progress_bridge, &progress, &text,
                &edit_ids, &token_count, detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_image_dump("tokens.u32", edit_ids, token_count * sizeof(*edit_ids));
        if (text.tags) h3_image_dump("text_tags.u8", text.tags, text.tokens);
        for (size_t index = 0; index < reference_count; index++)
            h3_vision_output_free(&visions[index]);
    } else {
    if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                             detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (token_count > H3_IMAGE_MAX_TEXT_TOKENS) {
        fprintf(stderr, "h3: prompt truncated from %zu to %d tokens\n",
                token_count, H3_IMAGE_MAX_TEXT_TOKENS);
        token_count = H3_IMAGE_MAX_TEXT_TOKENS;
    }
    h3_image_dump("tokens.u32", ids, token_count * sizeof(*ids));
    h3_progress_emit(&progress, "text encoder", 0, 50);
    if (!h3_tc_text_encode(text_path, "h3_shaders.metal", ids, token_count,
                             h3_text_progress_bridge, &progress, &text,
                             detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    }
    h3_tc_report();
    if (getenv("H3_IMAGE_DUMP")) {
        size_t n = text.tokens * text.width;
        float *values = malloc(n * sizeof(*values));
        for (size_t i = 0; values && i < n; i++) {
            uint32_t bits = (uint32_t)text.values[i] << 16;
            memcpy(&values[i], &bits, sizeof(bits));
        }
        h3_image_dump("text.f32", values, n * sizeof(*values));
        free(values);
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, 1, latent_h, latent_w, 0, 5,
                           NULL, 0, reference_count ? layout_references : NULL,
                           reference_count, 0, 0, 0, 0.0};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_image_dump("positions.f64", layout.positions,
                  layout.seq_len * sizeof(*layout.positions));
    h3_sigma_schedule sigmas;
    memset(&sigmas, 0, sizeof(sigmas));
    sigmas.steps = H3_IMAGE_STEPS;
    for (int i = 0; i <= H3_IMAGE_STEPS; i++)
        sigmas.video[i] = sigmas.audio[i] = pdd_sigmas[i];
    /* Edit: the reference rows ride in front of the target rows, held at
     * t = 0.999 for every step (the conditioned schedule); only the target
     * rows are read back and stepped. */
    dit = reference_count ? h3_dit_load_conditioned(
        dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
        (unsigned)params->dit_layers, 1, 0, params->ssd_streaming, 1.0f,
        params->use_slower_bf16_mlp, params->use_slower_bf16_qkv,
        params->use_slower_bf16_attention_output,
        params->use_slower_row_major_attention_output,
        params->use_slower_unfused_int8_inputs,
        params->use_slower_unfused_qkv_rope, params->use_slower_scalar_qkv_rms,
        params->use_slower_uncached_int8_scales,
        params->use_slower_dynamic_fc1_k, params->use_slower_grouped_quantizer,
        params->use_int8_row_fc2, condition_rows, condition_elements, NULL, 0,
        &loras, h3_dit_progress_bridge, &progress, detail, sizeof(detail)) :
        h3_dit_load_t2va(
        dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
        (unsigned)params->dit_layers, 1, 0, params->ssd_streaming, 1.0f,
        params->use_slower_bf16_mlp, params->use_slower_bf16_qkv,
        params->use_slower_bf16_attention_output,
        params->use_slower_row_major_attention_output,
        params->use_slower_unfused_int8_inputs,
        params->use_slower_unfused_qkv_rope, params->use_slower_scalar_qkv_rms,
        params->use_slower_uncached_int8_scales,
        params->use_slower_dynamic_fc1_k, params->use_slower_grouped_quantizer,
        params->use_int8_row_fc2, &loras,
        h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    if (!dit || !h3_dit_load_step_heads(dit, heads_path, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_dit_arm_memory_gate(dit, &ceiling);
    h3_text_embedding_free(&text);

    size_t count = h3_dit_video_elements(dit);
    latent = malloc(count * sizeof(*latent));
    velocity = malloc(count * sizeof(*velocity));
    if (!latent || !velocity) {
        h3_set_error(ctx, "out of memory allocating the image latent");
        goto cleanup;
    }
    if (params->noise_file) {
        FILE *file = fopen(params->noise_file, "rb");
        size_t got = file ? fread(latent, sizeof(*latent), count, file) : 0;
        int extra = file && fgetc(file) != EOF;
        if (file) fclose(file);
        if (got != count || extra) {
            h3_set_error(ctx, "%s: expected exactly %zu F32 values "
                         "([24,1,%d,%d])", params->noise_file, count,
                         latent_h, latent_w);
            goto cleanup;
        }
    } else {
        h3_rng rng;
        h3_rng_seed(&rng, params->seed);
        h3_rng_fill_normal(&rng, latent, count);
    }
    h3_image_dump("noise.f32", latent, count * sizeof(*latent));
    for (int step = 0; step < H3_IMAGE_STEPS; step++) {
        h3_progress_emit(&progress, "denoise", step, H3_IMAGE_STEPS);
        if (progress.cancelled) goto cleanup;
        if (!h3_dit_forward(dit, step, latent, NULL, velocity, NULL,
                            detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        char name[64];
        snprintf(name, sizeof(name), "velocity_%d.f32", step);
        h3_image_dump(name, velocity, count * sizeof(*velocity));
        /* x_next = x + (sigma - sigma_next) * v, in F32 (the "velocity" form
         * the PDD heads were distilled with). */
        if (!h3_euler_velocity_step(latent, velocity, count, pdd_sigmas[step],
                                    pdd_sigmas[step + 1])) {
            h3_set_error(ctx, "invalid image sampler step");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "denoise", H3_IMAGE_STEPS, H3_IMAGE_STEPS);
    if (!h3_write_latent_file(params->save_latent, latent, 1, latent_h,
                              latent_w, NULL, 0, width, height, 1,
                              detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    fprintf(stderr, "h3: saved image latent %s\n", params->save_latent);
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating image result");
        goto cleanup;
    }
    result->width = width;
    result->height = height;
    result->frames = 1;
    result->seed = params->seed;

cleanup:
    free(tokenizer_path); free(text_path); free(dit_path); free(heads_path);
    free(vae_path); free(edit_ids); free(condition_rows);
    for (size_t index = 0; index < H3_IMAGE_MAX_REFERENCES; index++)
        h3_vision_output_free(&visions[index]);
    if (ids) h3_tokenizer_ids_free(ids);
    h3_tokenizer_free(tokenizer);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    h3_dit_free(dit);
    h3_lora_set_free(&loras);
    free(latent); free(velocity);
    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}
