// Image encoding with llama.cpp's mtmd and the model's mmproj, so that Citron
// can place image embeddings in a prompt. The text model given to mtmd is the
// vocabulary-only model that Citron::Vocab already holds.
#include "bindings.h"
#undef DEPRECATED
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <string.h>

static VALUE vision_class;

struct vision {
    mtmd_context *ctx;
    long width; // floats per embedding row: the text model's input width
};

static void free_vision(void *ptr) {
    struct vision *v = ptr;
    if (v->ctx) mtmd_free(v->ctx);
    xfree(ptr);
}

static const rb_data_type_t vision_type = {
    "Citron::Vision", {NULL, free_vision}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static struct vision *vision(VALUE value) {
    struct vision *v;
    TypedData_Get_Struct(value, struct vision, &vision_type, v);
    if (!v->ctx) rb_raise(rb_eIOError, "vision encoder is closed");
    return v;
}

static void free_bitmap(struct mtmd_helper_bitmap_wrapper *w) {
    if (w->bitmap) mtmd_bitmap_free(w->bitmap);
    if (w->video_ctx) mtmd_helper_video_free(w->video_ctx);
}

static VALUE vision_open(VALUE self, VALUE path, VALUE vocab, VALUE width, VALUE threads) {
    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.use_mmap = true;
    params.n_threads = NUM2INT(threads);
    params.print_timings = false;
    params.warmup = false;
    struct vision *v;
    VALUE result = TypedData_Make_Struct(vision_class, struct vision, &vision_type, v);
    const struct llama_model *model = citron_vocab_model(vocab);
    // a vocabulary-only model does not know its width, so the caller gives it
    v->width = NUM2LONG(width);
    v->ctx = mtmd_init_from_file(StringValueCStr(path), model, params);
    if (!v->ctx) rb_raise(rb_eIOError, "could not open the vision encoder");
    if (!mtmd_support_vision(v->ctx)) rb_raise(rb_eArgError, "the mmproj has no vision encoder");
    return result;
}

static VALUE vision_close(VALUE self, VALUE value) {
    struct vision *v;
    TypedData_Get_Struct(value, struct vision, &vision_type, v);
    if (v->ctx) mtmd_free(v->ctx);
    v->ctx = NULL;
    return Qnil;
}

// Returns [embeddings, positions, n_pos, id]: float32 rows of the model's
// input width, one per image token; uint32 (t, y, x) per token relative to
// the image's first position; the positions the image advances; and the
// image's SHA-256 in hex.
static VALUE vision_encode(VALUE self, VALUE value, VALUE bytes) {
    struct vision *v = vision(value);
    mtmd_context *ctx = v->ctx;
    StringValue(bytes);
    struct mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    struct mtmd_helper_bitmap_wrapper bitmap =
        mtmd_helper_bitmap_init_from_buf(ctx, (const unsigned char *)RSTRING_PTR(bytes), RSTRING_LEN(bytes), false, opt);
    if (!bitmap.bitmap) rb_raise(rb_eArgError, "could not decode the image");
    const mtmd_bitmap *bitmaps[] = {bitmap.bitmap};
    mtmd_input_text text = {mtmd_default_marker(), strlen(mtmd_default_marker()), false, true};
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    int32_t status = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    const mtmd_input_chunk *image = NULL;
    for (size_t i = 0; status == 0 && i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) image = chunk;
    }
    if (!image || mtmd_encode_chunk(ctx, image) != 0) {
        mtmd_input_chunks_free(chunks);
        free_bitmap(&bitmap);
        rb_raise(rb_eRuntimeError, "could not encode the image");
    }
    size_t n = mtmd_input_chunk_get_n_tokens(image);
    const mtmd_image_tokens *tokens = mtmd_input_chunk_get_tokens_image(image);
    VALUE embeddings = rb_str_new((const char *)mtmd_get_output_embd(ctx), (long)(n * v->width * sizeof(float)));
    VALUE positions = rb_str_new(NULL, (long)(n * 3 * sizeof(uint32_t)));
    uint32_t *pos = (uint32_t *)RSTRING_PTR(positions);
    for (size_t i = 0; i < n; ++i) {
        struct mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        pos[i * 3] = p.t;
        pos[i * 3 + 1] = p.y;
        pos[i * 3 + 2] = p.x;
    }
    VALUE result = rb_ary_new_from_args(4, embeddings, positions, INT2NUM(mtmd_input_chunk_get_n_pos(image)),
                                        rb_str_new_cstr(mtmd_image_tokens_get_id(tokens)));
    mtmd_input_chunks_free(chunks);
    free_bitmap(&bitmap);
    return result;
}

void citron_init_vision(VALUE citron) {
    vision_class = rb_define_class_under(citron, "Vision", rb_cObject);
    rb_undef_alloc_func(vision_class);
    rb_define_singleton_method(vision_class, "native_open", vision_open, 4);
    rb_define_singleton_method(vision_class, "close", vision_close, 1);
    rb_define_singleton_method(vision_class, "encode", vision_encode, 2);
}
