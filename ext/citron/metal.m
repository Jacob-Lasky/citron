#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <unistd.h>
#include "hybrid.h"
#include <stdatomic.h>
#include <ruby/thread.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// Metal objects are held by a single Ruby-owned session. Only one command
// buffer may be in flight. The CPU can prepare the next row batch meanwhile.
@interface CitronDevice : NSObject {
  @public
    // MTLBuffer.contents returns an inner pointer. Access the owning ivars
    // directly so ARC doesn't autorelease a property getter's result and
    // keep the entire model alive after close on Ruby threads without a pool.
    id<MTLBuffer> weights, arena;
    int transferring;
}
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property id<MTLLibrary> library;
@property NSMutableDictionary *pipelines;
@property id<MTLCommandBuffer> pending;
@end
@implementation CitronDevice
@end

static void destroy(void *ptr) {
    @autoreleasepool {
        CitronDevice *d = CFBridgingRelease(ptr);
        [d.pending waitUntilCompleted];
    }
}
static const rb_data_type_t device_type = {
    "Citron::MetalDevice", {NULL, destroy}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY};

static void *device_ptr(VALUE self) {
    void *ptr = rb_check_typeddata(self, &device_type);
    if (!ptr)
        rb_raise(rb_eIOError, "Metal session closed");
    if (((__bridge CitronDevice *)ptr)->transferring)
        rb_raise(rb_eIOError, "Metal session busy");
    return ptr;
}

static CitronDevice *get_device(VALUE self) {
    return (__bridge CitronDevice *)device_ptr(self);
}

static VALUE close_device(VALUE self) {
    if (RTYPEDDATA_DATA(self)) {
        destroy(device_ptr(self));
        RTYPEDDATA_DATA(self) = NULL;
    }
    return Qnil;
}

static VALUE open_device(VALUE klass, VALUE source, VALUE file, VALUE ranges, VALUE arena) {
    @autoreleasepool {
        CitronDevice *d = [CitronDevice new];
        d.device = MTLCreateSystemDefaultDevice();
        if (!d.device)
            rb_raise(rb_eRuntimeError, "no Metal device available");
        d.queue = [d.device newCommandQueue];
        NSError *error = nil;
        NSString *code = [NSString stringWithUTF8String:StringValueCStr(source)];
        d.library = [d.device newLibraryWithSource:code options:nil error:&error];
        if (!d.library)
            rb_raise(rb_eRuntimeError, "%s", error.localizedDescription.UTF8String);
        d.pipelines = [NSMutableDictionary dictionary];
        Check_Type(ranges, T_ARRAY);
        int fd = NUM2INT(file);
        if (fcntl(fd, F_NOCACHE, 1) < 0)
            rb_sys_fail("F_NOCACHE");
        size_t bytes = 0, scratch = NUM2SIZET(arena);
        for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
            off_t pos = NUM2LL(rb_ary_entry(ranges, i));
            size_t len = NUM2SIZET(rb_ary_entry(ranges, i + 1));
            if (pos < 0 || len > INT64_MAX - pos || len > d.device.maxBufferLength - bytes)
                rb_raise(rb_eRangeError, "invalid weight range");
            bytes += len;
        }
        if (bytes > d.device.maxBufferLength || scratch > d.device.maxBufferLength)
            rb_raise(rb_eRangeError, "model exceeds Metal maxBufferLength");
        d->weights = [d.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        d->arena = [d.device newBufferWithLength:scratch options:MTLResourceStorageModeShared];
        if (!d->weights || !d->arena || !d.queue) {
            d->weights = d->arena = nil;
            rb_raise(rb_eNoMemError, "Metal allocation failed");
        }
        char *dest = d->weights.contents;
        for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
            off_t pos = NUM2LL(rb_ary_entry(ranges, i));
            size_t remaining = NUM2SIZET(rb_ary_entry(ranges, i + 1));
            while (remaining) {
                ssize_t n = pread(fd, dest, MIN(remaining, 8 << 20), pos);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0) {
                    int err = errno;
                    d->weights = d->arena = nil;
                    if (n < 0)
                        rb_syserr_fail(err, "reading weights");
                    rb_raise(rb_eEOFError, "short weight file");
                }
                pos += n;
                dest += n;
                remaining -= n;
            }
        }
        return TypedData_Wrap_Struct(klass, &device_type, (void *)CFBridgingRetain(d));
    }
}

static void *region(CitronDevice *d, VALUE offset, size_t n) {
    size_t pos = NUM2SIZET(offset);
    if (d.pending)
        rb_raise(rb_eRuntimeError, "Metal work in flight");
    if (pos > d->arena.length || n > d->arena.length - pos)
        rb_raise(rb_eRangeError, "outside Metal arena");
    return (char *)d->arena.contents + pos;
}

static VALUE read_arena(VALUE self, VALUE offset, VALUE bytes) {
    size_t n = NUM2SIZET(bytes);
    return rb_str_new(region(get_device(self), offset, n), n);
}
static VALUE copy_arena(VALUE self, VALUE dst, VALUE src, VALUE size) {
    CitronDevice *d = get_device(self);
    size_t n = NUM2SIZET(size);
    memmove(region(d, dst, n), region(d, src, n), n);
    return Qnil;
}

static VALUE write_arena(VALUE self, VALUE offset, VALUE data) {
    StringValue(data);
    size_t n = RSTRING_LEN(data);
    memcpy(region(get_device(self), offset, n), RSTRING_PTR(data), n);
    return Qnil;
}

// Copy session KV directly between the shared arena and the spill file.
// A Ruby string for a full context would temporarily cost several GiB.
static VALUE transfer_arena(VALUE self, VALUE file, VALUE position, VALUE offset, VALUE bytes, VALUE restore) {
    size_t n = NUM2SIZET(bytes);
    __unsafe_unretained CitronDevice *d = (__bridge CitronDevice *)device_ptr(self);
    citron_transfer_file(NUM2INT(file), NUM2LL(position), region(d, offset, n), n, RTEST(restore), &d->transferring);
    return Qnil;
}

// Commands use word offsets into two bound buffers. Batch position is
// separate so that a recorded graph can be reused throughout generation.
// Shared-storage buffers for a CPU decoder attached to this device.
void citron_metal_memory(VALUE self, void **weights, size_t *weight_bytes, void **arena, size_t *arena_bytes) {
    CitronDevice *d = get_device(self);
    *weights = d->weights.contents;
    *weight_bytes = d->weights.length;
    *arena = d->arena.contents;
    *arena_bytes = d->arena.length;
}

// Normally one command buffer covers all 40 layers. Projections write
// disjoint rows of the arena directly, publishing completion via the mailbox.
@interface CitronHybrid : NSObject {
  @public
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLBuffer> weights, arena, scratch, mailbox;
    id<MTLComputePipelineState> projection[2];
    id<MTLComputePipelineState> acquire, publish, signal;
    id<MTLComputePipelineState> quantize, qk, softmax, attend, reduce;
    id<MTLComputePipelineState> gate[40], down[40];
    CitronExpertLayer layer[40];
    int count, dense, rows, pos, head;
}
@end
@implementation CitronHybrid
@end

// Word offsets. Attention reuses the expert scratch and mailbox between
// expert requests. Its input is [queries][selected pool IDs][new KV rows].
enum {
    INPUT = 4, MID = 4160, OUT = MID + 2 * 8 * 512,
    ROW_WORDS = 4096 + 513 + 272, PARTS = 32,
    SCORES = INPUT + 2 * ROW_WORDS + 2, PARTIAL = SCORES + 2 * 16 * 2056,
    MAIL_INPUT = 64, MAIL_OUTPUT = MAIL_INPUT + 2 * ROW_WORDS + 2,
    // Experts use 1..40. Each layer has either attention or a recurrent
    // projection at 81..120. The vocabulary projection follows at 121.
    LAYER_SEQ = 81, HEAD_SEQ = LAYER_SEQ + CITRON_HEAD - 1
};

static void acquire_input(CitronHybrid *h, id<MTLComputeCommandEncoder> enc, uint32_t seq, uint32_t words) {
    uint32_t request[] = {seq, words};
    [enc setComputePipelineState:h->acquire];
    [enc setBuffer:h->mailbox offset:0 atIndex:0];
    [enc setBuffer:h->mailbox offset:MAIL_INPUT * 4 atIndex:1];
    [enc setBuffer:h->scratch offset:0 atIndex:2];
    [enc setBytes:request length:sizeof(request) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
}

static void signal_output(CitronHybrid *h, id<MTLComputeCommandEncoder> enc, uint32_t seq) {
    [enc setComputePipelineState:h->signal];
    [enc setBuffer:h->mailbox offset:0 atIndex:0];
    [enc setBuffer:h->scratch offset:0 atIndex:1];
    [enc setBytes:&seq length:4 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static void encode_attention(CitronHybrid *h, id<MTLComputeCommandEncoder> enc, int l) {
    int rows = h->rows;
    acquire_input(h, enc, LAYER_SEQ + l, rows * ROW_WORDS);
    uint32_t batch[] = {h->pos, rows, PARTS};
    [enc setBuffer:h->scratch offset:INPUT * 4 atIndex:0];
    [enc setBuffer:h->arena offset:(NSUInteger)h->layer[l].kv_offset * 4 atIndex:1];
    [enc setBuffer:h->scratch offset:SCORES * 4 atIndex:2];
    [enc setBuffer:h->scratch offset:PARTIAL * 4 atIndex:3];
    [enc setBytes:batch length:sizeof(batch) atIndex:4];
    [enc setComputePipelineState:h->quantize];
    [enc dispatchThreads:MTLSizeMake(4096, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:h->qk];
    [enc dispatchThreads:MTLSizeMake(2 * 257 * 32, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:h->softmax];
    [enc dispatchThreadgroups:MTLSizeMake(16, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:h->attend];
    [enc dispatchThreadgroups:MTLSizeMake(2 * PARTS, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:h->reduce];
    [enc setBuffer:h->mailbox offset:MAIL_OUTPUT * 4 atIndex:0];
    [enc dispatchThreads:MTLSizeMake(4096, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    signal_output(h, enc, LAYER_SEQ + l);
}

static void encode_projection(CitronHybrid *h, id<MTLComputeCommandEncoder> enc, unsigned seq, int rows) {
    acquire_input(h, enc, seq, 4 + h->rows * CITRON_Q8_WORDS);
    [enc setComputePipelineState:h->projection[h->rows - 1]];
    [enc setBuffer:h->weights offset:0 atIndex:0];
    [enc setBuffer:h->scratch offset:INPUT * 4 atIndex:1];
    [enc setBuffer:h->arena offset:0 atIndex:2];
    // One SIMD group per four output rows.
    int panels = rows / 8 * h->dense / 4;
    [enc dispatchThreads:MTLSizeMake(panels * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    signal_output(h, enc, seq);
}

// Both verifier rows share one layer input request and one expert request.
// Resuming an expert skips the layer input the CPU has already consumed.
static void encode_hybrid(CitronHybrid *h, unsigned resume) {
    int probe = h->rows == 0;
    int rows = probe ? 1 : h->rows;
    memset(h->scratch.contents, 0, INPUT * sizeof(float));
    h->command = [h->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [h->command computeCommandEncoder];
    [enc setBuffer:h->scratch offset:0 atIndex:5];
    uint32_t steps = probe ? 3 : 40;
    uint32_t first = resume ? resume : 1;
    if (resume >= LAYER_SEQ)
        first = resume - LAYER_SEQ + 1;
    for (uint32_t seq = first; seq <= steps; seq++) {
        int l = seq - 1;
        if (!probe && seq != resume) {
            if (h->layer[l].kv_offset)
                encode_attention(h, enc, l);
            else if (h->dense && h->layer[l].qkv)
                encode_projection(h, enc, LAYER_SEQ + l, CITRON_QKV_ROWS);
        }
        if (!h->count)
            continue;
        acquire_input(h, enc, seq, rows * (2048 + h->count));
        if (!probe) {
            const CitronExpertLayer *p = h->layer + l;
            uint32_t ids = INPUT + rows * 2048;
            uint32_t g[] = {p->gate_offset, p->up_offset, INPUT, MID, ids, h->count, rows};
            uint32_t d[] = {p->down_offset, MID, OUT, ids, h->count, rows};
            unsigned gates = !strcmp(p->gate, "moe_gate_iq1_s") ? 16 : 32;
            unsigned downs = !strcmp(p->down, "moe_down_iq2_xxs") ? 8 : 64;
            [enc setBuffer:h->weights offset:0 atIndex:0];
            [enc setBuffer:h->scratch offset:0 atIndex:1];
            [enc setComputePipelineState:h->gate[l]];
            [enc setBytes:g length:sizeof(g) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(gates * h->count, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:h->down[l]];
            [enc setBytes:d length:sizeof(d) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(downs * h->count * rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc setComputePipelineState:h->publish];
        [enc setBuffer:h->scratch offset:(probe ? INPUT : OUT) * 4 atIndex:0];
        [enc setBuffer:h->mailbox offset:MAIL_OUTPUT * 4 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(2048 * (probe ? 1 : rows * h->count), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        signal_output(h, enc, seq);
    }
    if (h->head)
        encode_projection(h, enc, HEAD_SEQ, CITRON_VOCAB_ROWS);
    [enc endEncoding];
    [h->command commit];
}

void citron_hybrid_send(void *hybrid, unsigned seq, const CitronExpertRow *input) {
    CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
    float *mail = h->mailbox.contents;
    int rows = h->rows ? h->rows : 1;
    float *ids = mail + MAIL_INPUT + rows * 2048;
    for (int r = 0; r < rows; r++) {
        memcpy(mail + MAIL_INPUT + r * 2048, input[r].input, 2048 * 4);
        memcpy(ids + r * h->count, input[r].ids, h->count * 4);
        for (int j = 0; j < input[r].skip; j++)
            ids[r * h->count + j] = -1;
    }
    atomic_store((atomic_uint *)mail, seq);
}

static int wait_output(CitronHybrid *h, unsigned seq) {
    atomic_uint *reply = (atomic_uint *)h->mailbox.contents + 32;
    for (;;) {
        for (unsigned i = 0; i < 4096; i++)
            if (atomic_load(reply) == seq)
                return 1;
        if (h->command && h->command.status < MTLCommandBufferStatusCompleted)
            continue;

        // The GPU may have published this result and stopped waiting for
        // the next input before the CPU observed the reply.
        [h->command waitUntilCompleted];
        if (h->command.status != MTLCommandBufferStatusCompleted)
            return 0;
        if (atomic_load(reply) == seq)
            return 1;
        // Only restart if the GPU stopped at this request. Its input and
        // sequence number are already in the mailbox.
        if (*(uint32_t *)h->scratch.contents != seq)
            return 0;
        fprintf(stderr, "citron: Metal worker timed out waiting for request %u, restarting\n", seq);
        @autoreleasepool {
            encode_hybrid(h, seq);
        }
    }
}

int citron_hybrid_receive(void *hybrid, unsigned seq, const CitronExpertRow *input) {
    CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
    if (!wait_output(h, seq))
        return 0;
    const float *mail = h->mailbox.contents;
    int rows = h->rows ? h->rows : 1;
    for (int r = 0; r < rows; r++) {
        int skip = input[r].skip;
        memcpy(input[r].output + skip * 2048, mail + MAIL_OUTPUT + (r * h->count + skip) * 2048,
               (h->count - skip) * 2048 * 4);
    }
    return 1;
}

void citron_hybrid_send_projection(void *hybrid, unsigned task, uint32_t weight, uint32_t first, uint32_t y, uint32_t y2,
                                   const void *a, const void *b) {
    CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
    uint32_t *mail = h->mailbox.contents;
    uint32_t args[] = {weight, first, y, y2};
    memcpy(mail + MAIL_INPUT, args, sizeof(args));
    memcpy(mail + MAIL_INPUT + 4, a, CITRON_Q8_WORDS * 4);
    if (b)
        memcpy(mail + MAIL_INPUT + 4 + CITRON_Q8_WORDS, b, CITRON_Q8_WORDS * 4);
    atomic_store((atomic_uint *)mail, LAYER_SEQ + task - 1);
}

int citron_hybrid_receive_projection(void *hybrid, unsigned task) {
    return wait_output((__bridge CitronHybrid *)hybrid, LAYER_SEQ + task - 1);
}

int citron_hybrid_attention(void *hybrid, unsigned layer, const CitronAttentionRow *input) {
    CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
    float *mail = h->mailbox.contents;
    float *queries = mail + MAIL_INPUT, *selected = queries + h->rows * 4096;
    for (int r = 0; r < h->rows; r++) {
        memcpy(queries + r * 4096, input[r].query, 4096 * 4);
        int pools = (h->pos + r) / 4 + 1;
        memcpy(selected + r * 513, input[r].selected, (pools < 513 ? pools : 513) * 4);
    }
    // Only past KV is immutable for the duration of this command buffer.
    // Publish the rows just written by the CPU along with the queries.
    const float *kv = (const float *)h->arena.contents + h->layer[layer].kv_offset;
    memcpy(selected + h->rows * 513, kv + h->pos * 272, h->rows * 272 * 4);
    atomic_store((atomic_uint *)mail, LAYER_SEQ + layer);
    if (!wait_output(h, LAYER_SEQ + layer))
        return 0;
    for (int r = 0; r < h->rows; r++)
        memcpy(input[r].output, mail + MAIL_OUTPUT + r * 4096, 4096 * 4);
    return 1;
}

void citron_hybrid_begin(void *hybrid, int rows, int pos, int count, int dense, enum CitronHeadMode head) {
    @autoreleasepool {
        CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
        h->rows = rows;
        h->pos = pos;
        h->count = count;
        h->dense = dense;
        h->head = head != CITRON_SKIP_HEAD;
        memset(h->mailbox.contents, 0, MAIL_INPUT * sizeof(float));
        encode_hybrid(h, head == CITRON_HEAD_ONLY ? HEAD_SEQ : 0);
    }
}

int citron_hybrid_end(void *hybrid) {
    @autoreleasepool {
        CitronHybrid *h = (__bridge CitronHybrid *)hybrid;
        [h->command waitUntilCompleted];
        int ok = h->command.status == MTLCommandBufferStatusCompleted;
        h->command = nil;
        return ok;
    }
}

static id<MTLComputePipelineState> hybrid_pipeline(id<MTLLibrary> lib, NSMutableDictionary *cache, const char *kernel) {
    NSString *name = [NSString stringWithUTF8String:kernel];
    id<MTLComputePipelineState> ps = cache[name];
    if (!ps) {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (fn)
            ps = [lib.device newComputePipelineStateWithFunction:fn error:NULL];
        if (ps)
            cache[name] = ps;
    }
    return ps;
}

void *citron_hybrid_open(VALUE metal, VALUE source, const CitronExpertLayer *layers) {
    @autoreleasepool {
        CitronDevice *d = get_device(metal);
        if (d.pending || !d.device.hasUnifiedMemory)
            return NULL;
        NSString *code = [NSString stringWithUTF8String:StringValueCStr(source)];
        id<MTLLibrary> lib = [d.device newLibraryWithSource:code options:nil error:NULL];
        if (!lib)
            return NULL;
        CitronHybrid *h = [CitronHybrid new];
        h->queue = d.queue;
        h->weights = d->weights;
        h->arena = d->arena;
        h->scratch = [d.device newBufferWithLength:(PARTIAL + 2 * PARTS * 4096) * 4 options:MTLResourceStorageModeShared];
        h->mailbox = [d.device newBufferWithLength:(MAIL_OUTPUT + 2 * 8 * 2048) * 4 options:MTLResourceStorageModeShared];
        h->projection[0] = hybrid_pipeline(lib, nil, "hybrid_projection");
        h->projection[1] = hybrid_pipeline(lib, nil, "hybrid_projection_pair");
        if (!h->projection[0] || !h->projection[1])
            return NULL;
        h->acquire = hybrid_pipeline(lib, nil, "acquire_input");
        h->publish = hybrid_pipeline(lib, nil, "return_output");
        h->signal = hybrid_pipeline(lib, nil, "release_output");
        if (!h->scratch || !h->mailbox || h->acquire.maxTotalThreadsPerThreadgroup < 512 || !h->publish || !h->signal)
            return NULL;
        h->quantize = hybrid_pipeline(lib, nil, "quantize_queries");
        h->qk = hybrid_pipeline(lib, nil, "hybrid_qk");
        h->softmax = hybrid_pipeline(lib, nil, "hybrid_softmax");
        h->attend = hybrid_pipeline(lib, nil, "hybrid_attend");
        h->reduce = hybrid_pipeline(lib, nil, "hybrid_reduce");
        if (!h->quantize || !h->qk || !h->softmax || !h->attend || !h->reduce)
            return NULL;
        // The integer kernels share names with the float prefill kernels.
        NSMutableDictionary *cache = [NSMutableDictionary dictionary];
        for (int i = 0; i < 40; i++) {
            h->layer[i] = layers[i];
            h->gate[i] = hybrid_pipeline(lib, cache, layers[i].gate);
            h->down[i] = hybrid_pipeline(lib, cache, layers[i].down);
            if (!h->gate[i] || !h->down[i])
                return NULL;
        }
        // Exercise both directions and mailbox reuse before trusting this compiler/device.
        float x[2048], y[2048], id = 0;
        citron_hybrid_begin((__bridge void *)h, 0, 0, 1, 0, CITRON_SKIP_HEAD);
        int valid = 1;
        for (unsigned seq = 1; seq <= 3; seq++) {
            for (int i = 0; i < 2048; i++)
                x[i] = seq * 2048 + i;
            CitronExpertRow row = {x, &id, y, 0};
            citron_hybrid_send((__bridge void *)h, seq, &row);
            if (!citron_hybrid_receive((__bridge void *)h, seq, &row) || memcmp(x, y, sizeof(x))) {
                valid = 0;
                break;
            }
        }
        if (!citron_hybrid_end((__bridge void *)h) || !valid)
            return NULL;
        return (void *)CFBridgingRetain(h);
    }
}

void citron_hybrid_close(void *hybrid) {
    if (hybrid)
        CFRelease(hybrid);
}

// Convert the listed matrices to the CPU decoder's layout, which every
// Metal kernel reads. Run once, right after loading the weights.
static VALUE pack_weights(VALUE self, VALUE list) {
    CitronDevice *d = get_device(self);
    if (d.pending)
        rb_raise(rb_eRuntimeError, "Metal work in flight");
    citron_pack_weights(d->weights.contents, d->weights.length, list);
    return self;
}

static VALUE submit(VALUE self, VALUE commands, VALUE position, VALUE count, VALUE save) {
    @autoreleasepool {
        CitronDevice *d = get_device(self);
        if (d.pending)
            rb_raise(rb_eRuntimeError, "Metal work in flight");
        Check_Type(commands, T_ARRAY);
        id<MTLCommandBuffer> cb = [d.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:d->weights offset:0 atIndex:0];
        [enc setBuffer:d->arena offset:0 atIndex:1];
        uint32_t batch[] = {NUM2UINT(position), NUM2UINT(count), RTEST(save)};
        uint32_t origin = batch[0];
        [enc setBytes:batch length:sizeof(batch) atIndex:3];
        for (long i = 0; i < RARRAY_LEN(commands); i++) {
            VALUE cmd = rb_ary_entry(commands, i);
            Check_Type(cmd, T_ARRAY);
            // Attention windows share scratch and use local row indices.
            uint32_t pos = origin + (RARRAY_LEN(cmd) > 4 ? NUM2UINT(rb_ary_entry(cmd, 4)) : 0);
            if (batch[0] != pos) {
                batch[0] = pos;
                [enc setBytes:batch length:sizeof(batch) atIndex:3];
            }
            VALUE name = rb_ary_entry(cmd, 0), args = rb_ary_entry(cmd, 3);
            NSString *key = [NSString stringWithUTF8String:StringValueCStr(name)];
            id<MTLComputePipelineState> ps = d.pipelines[key];
            if (!ps) {
                id<MTLFunction> fn = [d.library newFunctionWithName:key];
                if (!fn)
                    rb_raise(rb_eArgError, "unknown kernel %s", key.UTF8String);
                NSError *error = nil;
                ps = [d.device newComputePipelineStateWithFunction:fn error:&error];
                if (!ps)
                    rb_raise(rb_eRuntimeError, "%s", error.localizedDescription.UTF8String);
                d.pipelines[key] = ps;
            }
            StringValue(args);
            [enc setComputePipelineState:ps];
            [enc setBytes:RSTRING_PTR(args) length:RSTRING_LEN(args) atIndex:2];
            unsigned x = NUM2UINT(rb_ary_entry(cmd, 1)), y = NUM2UINT(rb_ary_entry(cmd, 2));
            const char *tag = RSTRING_PTR(name);
            unsigned waves = 1, threads;
            if (!strcmp(tag, "select_pools"))
                threads = 512;
            else if (!strcmp(tag, "rms"))
                threads = 256;
            else if (!strncmp(tag, "tile_", 5))
                threads = 128;
            else {
                if (x % 8 == 0)
                    waves = 8;
                else if (x % 4 == 0 || !strncmp(tag, "mv_", 3) || !strncmp(tag, "mm_", 3))
                    waves = 4;
                threads = waves * 32;
            }
            [enc dispatchThreadgroups:MTLSizeMake((x + waves - 1) / waves, y, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        d.pending = cb;
        return Qnil;
    }
}

static void *wait_gpu(void *ptr) {
    [(__bridge id<MTLCommandBuffer>)ptr waitUntilCompleted];
    return NULL;
}

static VALUE finish(VALUE self) {
    @autoreleasepool {
        CitronDevice *d = get_device(self);
        if (!d.pending)
            return DBL2NUM(0);
        rb_thread_call_without_gvl(wait_gpu, (__bridge void *)d.pending, NULL, NULL);
        NSError *error = d.pending.error;
        double elapsed = d.pending.GPUEndTime - d.pending.GPUStartTime;
        d.pending = nil;
        if (error)
            rb_raise(rb_eRuntimeError, "Metal: %s", error.localizedDescription.UTF8String);
        return DBL2NUM(elapsed);
    }
}

// The output is in unified memory. Scan it directly without materializing
// a vocabulary-sized Ruby array or allocating an extra GPU sort buffer.
typedef struct {
    uint32_t id;
    float logit;
} Candidate;

static VALUE candidates(VALUE self, VALUE offset, VALUE count, VALUE width, VALUE history, VALUE presence,
                        VALUE repetition) {
    unsigned n = NUM2UINT(count), k = NUM2UINT(width);
    if (!k || k > 64 || k > n)
        rb_raise(rb_eArgError, "invalid top-k");
    float *v = region(get_device(self), offset, n * sizeof(float));
    return citron_candidates(v, n, k, history, presence, repetition);
}

VALUE citron_candidates(float *v, unsigned n, unsigned k, VALUE history, VALUE presence, VALUE repetition) {
    float penalty = NUM2DBL(presence), repeat = NUM2DBL(repetition);
    Check_Type(history, T_ARRAY);
    for (long i = 0; i < RARRAY_LEN(history); i++) {
        unsigned id = NUM2UINT(rb_ary_entry(history, i));
        if (id >= n)
            rb_raise(rb_eRangeError, "invalid history");
        v[id] = (v[id] < 0 ? v[id] * repeat : v[id] / repeat) - penalty;
    }
    Candidate best[64];
    unsigned used = 0;
    for (unsigned i = 0; i < n;) {
#ifdef __ARM_NEON
        // Most blocks cannot beat the current cutoff. Propagating NaNs
        // through both extrema keeps the scalar nonfinite check intact.
        if (used == k && n - i >= 32) {
            float32x4_t lo = vld1q_f32(v + i), hi = lo;
            for (unsigned j = 4; j < 32; j += 4) {
                float32x4_t values = vld1q_f32(v + i + j);
                lo = vminq_f32(lo, values);
                hi = vmaxq_f32(hi, values);
            }
            if (vmaxvq_f32(hi) <= best[k - 1].logit && vminvq_f32(lo) > -INFINITY) {
                i += 32;
                continue;
            }
        }
#endif
        unsigned end = i + MIN(32u, n - i);
        for (; i < end; i++) {
            float x = v[i];
            if (!isfinite(x))
                rb_raise(rb_eRuntimeError, "nonfinite logit");
            if (used == k && x <= best[k - 1].logit)
                continue;
            unsigned j = used < k ? used++ : k - 1;
            while (j && best[j - 1].logit < x) {
                best[j] = best[j - 1];
                j--;
            }
            best[j] = (Candidate){i, x};
        }
    }
    return rb_str_new((const char *)best, k * sizeof(Candidate));
}

void citron_init_rows(VALUE);
void citron_init_compute(VALUE citron) {
    VALUE klass = rb_define_class_under(citron, "MetalDevice", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "open", open_device, 4);
    rb_define_method(klass, "pack", pack_weights, 1);
    rb_define_method(klass, "close", close_device, 0);
    rb_define_method(klass, "read", read_arena, 2);
    rb_define_method(klass, "copy", copy_arena, 3);
    rb_define_method(klass, "write", write_arena, 2);
    rb_define_method(klass, "transfer", transfer_arena, 5);
    rb_define_method(klass, "submit", submit, 4);
    rb_define_method(klass, "wait", finish, 0);
    rb_define_method(klass, "candidates", candidates, 6);
    citron_init_rows(citron);
    citron_init_cpu(citron);
}
