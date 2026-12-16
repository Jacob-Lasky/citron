#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <unistd.h>
#include "bindings.h"
#include <ruby/thread.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// Metal objects are held by a single Ruby-owned session. Only one command
// buffer may be in flight. The CPU can prepare the next row batch meanwhile.
@interface CitronDevice : NSObject
@property id<MTLDevice> device;
@property id<MTLCommandQueue> queue;
@property id<MTLLibrary> library;
@property id<MTLBuffer> weights, arena;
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

static CitronDevice *get_device(VALUE self) {
    void *ptr = rb_check_typeddata(self, &device_type);
    if (!ptr)
        rb_raise(rb_eIOError, "Metal session closed");
    return (__bridge CitronDevice *)ptr;
}

static VALUE close_device(VALUE self) {
    if (RTYPEDDATA_DATA(self)) {
        destroy(RTYPEDDATA_DATA(self));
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
        d.weights = [d.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        d.arena = [d.device newBufferWithLength:scratch options:MTLResourceStorageModeShared];
        if (!d.weights || !d.arena || !d.queue) {
            d.weights = d.arena = nil;
            rb_raise(rb_eNoMemError, "Metal allocation failed");
        }
        char *dest = d.weights.contents;
        for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
            off_t pos = NUM2LL(rb_ary_entry(ranges, i));
            size_t remaining = NUM2SIZET(rb_ary_entry(ranges, i + 1));
            while (remaining) {
                ssize_t n = pread(fd, dest, MIN(remaining, 8 << 20), pos);
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0) {
                    int err = errno;
                    d.weights = d.arena = nil;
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
    if (pos > d.arena.length || n > d.arena.length - pos)
        rb_raise(rb_eRangeError, "outside Metal arena");
    return (char *)d.arena.contents + pos;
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
    int fd = NUM2INT(file);
    off_t pos = NUM2LL(position);
    size_t left = NUM2SIZET(bytes);
    char *p = region(get_device(self), offset, left);
    if (pos < 0 || left > (size_t)(INT64_MAX - pos))
        rb_raise(rb_eRangeError, "invalid session file range");
    while (left) {
        size_t size = MIN(left, 8 << 20);
        ssize_t n = RTEST(restore) ? pread(fd, p, size, pos) : pwrite(fd, p, size, pos);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            rb_sys_fail("transferring session KV");
        if (!n)
            rb_raise(rb_eIOError, "short session KV transfer");
        pos += n;
        p += n;
        left -= n;
    }
    return Qnil;
}

// Commands use word offsets into two bound buffers. Batch position is
// separate so that a recorded graph can be reused throughout generation.
// Shared-storage buffers for a CPU decoder attached to this device.
void citron_metal_memory(VALUE self, void **weights, size_t *weight_bytes, void **arena, size_t *arena_bytes) {
    CitronDevice *d = get_device(self);
    *weights = d.weights.contents;
    *weight_bytes = d.weights.length;
    *arena = d.arena.contents;
    *arena_bytes = d.arena.length;
}

// Convert the listed matrices to the CPU decoder's layout, which every
// Metal kernel reads. Run once, right after loading the weights.
static VALUE pack_weights(VALUE self, VALUE list) {
    CitronDevice *d = get_device(self);
    if (d.pending)
        rb_raise(rb_eRuntimeError, "Metal work in flight");
    citron_pack_weights(d.weights.contents, d.weights.length, list);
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
        [enc setBuffer:d.weights offset:0 atIndex:0];
        [enc setBuffer:d.arena offset:0 atIndex:1];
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
