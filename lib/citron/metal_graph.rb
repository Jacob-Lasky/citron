require_relative 'weights'
require_relative 'images'

module Citron
  class MetalGraph
    # Metal's runtime compiler has no include path. Inline the exact block
    # layouts and tile decoders from the ggml revision used by the CPU.
    def self.source
      src = File.expand_path('../../deps/llama.cpp/ggml/src', __dir__)
      kernels = "#{src}/ggml-metal/kernels"
      common = File.read("#{kernels}/common.h").sub('#include "ggml-metal-impl.h"', '')
      File.read("#{kernels}/dequantize.h")
          .sub('#include "common.h"') { common }
          # Keep Q4_K scales in float when shifting the high nibble.
          .gsub("xb->d / 16.h", "float(xb->d) / 16.f")
          .sub('#include "ggml-common.h"') { File.read("#{src}/ggml-common.h") } +
        File.read(File.expand_path('../../shaders/attention.metal', __dir__)) + "\n" +
        File.read(File.expand_path('../../shaders/qwen4.metal', __dir__)) + "\n" +
        File.read(File.expand_path('../../shaders/experts-q8.metal',__dir__))
    end

    def self.expert_source
      source = File.read(File.expand_path('../../shaders/hybrid.metal',__dir__))
      common = File.read(File.expand_path('../../deps/llama.cpp/ggml/src/ggml-common.h',__dir__))
      kernels = File.read(File.expand_path('../../shaders/experts-q8.metal',__dir__))
      source.sub('#include "experts-q8.metal"') { kernels.sub('#include "ggml-common.h"') { common } }
            .sub('#include "attention.metal"') { File.read(File.expand_path('../../shaders/attention.metal',__dir__)) }
    end

    VOCAB = 248320
    DEFAULT_BATCH = 768
    ATTENTION_BATCH = 128
    attr_reader :ranges, :weight_bytes, :arena_bytes, :state_bytes, :input, :ple, :logits, :hidden, :previous, :rollback, :rollback_bytes
    attr_reader :rope_input, :image_mask, :image_rows

    # cpu_decode: Metal prefills and the CPU decodes in the same memory.
    def initialize(model, capacity, batch, mtp:false, cpu:false, cpu_decode:false, vision:false)
      @cpu = cpu
      raise ArgumentError, 'Metal context must be 1..262144' unless capacity.between?(1,262144)
      raise ArgumentError, 'Metal batch must be 1..1024' unless batch.between?(1,1024)
      batch = [2,batch].max if mtp
      @model, @capacity, @batch, @mtp = model, capacity, batch, mtp
      @recurrent = model.metadata.fetch('qwen4exp.attention.recurrent_layers')
      unless @recurrent.first(40)==[1,1,1,0]*10 && (!mtp || @recurrent[40]==0) && model.metadata['qwen4exp.ple.layers']==[1]
        raise ArgumentError, 'expected Qwen4-35B-A3B'
      end
      @ranges, @weights, @weight_bytes = [], {}, 0
      file_size = File.size(model.path)
      # Lay out only the tensors used by this graph, in file order.
      model.tensors.values.sort_by(&:offset).each do |v|
        next if (!mtp && v.name.start_with?('blk.40.')) || v.name=='token_embd.weight'
        bytes = Weights.row_size(v)*v.dims.drop(1).reduce(1,:*)
        raise ArgumentError, "invalid tensor #{v.name}" unless bytes%16==0 && v.offset+bytes<=file_size
        if !@ranges.empty? && @ranges[-2]+@ranges[-1]==v.offset
          @ranges[-1]+=bytes
        else
          @ranges.push(v.offset,bytes)
        end
        @weights[v.name] = @weight_bytes/4
        @weight_bytes+=bytes
      end
      @cursor = 0
      @state = 40.times.map { |i| alloc(@recurrent[i]==1 ? 8192*3+4096*128 : 512) }
      @history = alloc(8192*9)
      @rollback_bytes = @cursor*4
      if mtp
        @state << alloc(512)
        # Contiguous [previous residual, target rows] makes the one-token
        # shift for the MTP hidden input a view even at chunk boundaries.
        @previous = alloc(8192)
      end
      @state_bytes = @cursor*4
      @hidden = alloc(batch*8192)
      @rollback = mtp ? alloc(@rollback_bytes/4) : 0
      @draft_hidden = alloc(batch*8192) if mtp
      @pools = (capacity+3)/4
      @cache = @state.size.times.map { |i| [alloc(capacity*272),alloc(@pools*64)] if @recurrent[i]==0 }
      @input, @ple = alloc(batch*288), alloc(batch*288)
      # Each physical KV slot has a (t,h,w) triple for itself and its pool.
      @rope_input = alloc(capacity*RotaryPositions::GRAPH_WORDS)
      if vision
        @image_mask = alloc(batch)
        @image_rows = alloc(batch*2048)
      end
      @logits = alloc(VOCAB*(mtp ? 2 : 1))
      @base = @cursor
      @peak = @base
      @schedules = {}
      schedule(cpu ? 1 : batch,false)
      schedule(1,true)
      schedule(31,false) if batch>=32 # last width using 32 attention splits
      if mtp && (cpu || cpu_decode)
        # Share weights, recurrent history and KV across the verifier rows.
        # Only activations need a second scratch region.
        schedule(2,true) if cpu_decode
        schedule(batch,false,draft:true) if cpu_decode
        @second_base = @peak
        cpu_schedule(1,true,row:1)
        cpu_schedule(1,true,draft:true)
      elsif mtp
        schedule(2,true)
        schedule(batch,false,draft:true)
        schedule(1,true,draft:true)
      end
      @arena_bytes = @peak*4
    end

    def cpu_mtp(device)
      device.enable_mtp(cpu_schedule(1,true,row:1),cpu_schedule(1,true,draft:true),cpu_schedule(1,false,draft:true).size)
    end

    # The CPU decoder's single-token program, with or without the head.
    def cpu_commands(head) = cpu_schedule(1,head)

    # Matrices the CPU decoder projects with. Their weights are packed into
    # the CPU layout at load, and every Metal kernel reads that layout.
    def packed_matrices
      @packed_matrices ||= begin
        ops = cpu_schedule(1,true)
        ops += cpu_schedule(1,true,draft:true) if @mtp
        ops.select { |c| c.first.start_with?('mv_') }.map do |c|
          p = c[3].unpack('L*')
          [p[0],c.first.delete_prefix('mv_').upcase,p[4],p[3],p[5]==8]
        end.uniq(&:first)
      end
    end

    # A schedule with the CPU kernels over this graph's memory layout.
    def cpu_schedule(n, head, **options)
      saved, @cpu = @cpu, true
      schedule(n,head,cpu:true,**options)
    ensure
      @cpu = saved
    end

    private def schedule(n, head, draft:false, skip:0, row:0, cpu:@cpu)
      @schedules[[n,head,draft,skip,row,cpu]] ||= begin
        # Long-running servers see many different tail lengths. Bound the
        # number of recorded graphs, including their packed argument strings.
        @schedules.shift if @schedules.size >= 12
        @n, @ops = n, []
        @decode = head
        @scratch = row.zero? ? @base : @second_base
        @residual = draft ? @draft_hidden : @hidden+row*8192
        if draft
          @prefix = 'blk.40.'
          @cursor = @scratch
          emb = tmp(2048)
          embedding(skip,emb,1)
          e = norm(emb,'nextn.enorm',2048,1)
          h = norm(@previous+skip*8192,'nextn.hnorm',8192,1)
          joined = tmp(16384)
          op('join_mtp',512,e,h,joined)
          if @cpu
            4.times { |i| matrix('nextn.eh_proj',joined+i*4096,4096,2048,dest:@residual+i*2048) }
          else
            @n *= 4
            matrix('nextn.eh_proj',joined,4096,2048,dest:@residual)
            @n = n
          end
          layer(40,cache_only:!head)
        else
          embedding(row,@residual,4)
          40.times { |i| layer(i,row:row) }
        end
        if head
          @prefix = draft ? 'blk.40.' : ''
          @cursor = @scratch
          x, = mix(draft ? 'nextn.hc_head' : 'output_hc',head:true)
          @prefix = ''
          matrix('output',x,2048,VOCAB,dest:@logits+row*VOCAB)
        end
        raise RangeError, 'Metal scratch exceeded' if @arena_bytes && @peak*4>@arena_bytes
        @ops
      end
    end

    # Keep only the active attention grid. The backing buffers have room
    # for full context, but short prompts touch just the prefix.
    def commands(pos,n,head,**options)
      raise RangeError, 'invalid Metal batch' unless n.between?(1,@batch) && pos>=0 && pos+n<=@capacity
      raise RangeError, 'invalid verifier width' if head && n>(@mtp ? 2 : 1)
      ops = schedule(n,head,**options)
      len = pos+n
      ops.each do |cmd|
        case cmd.first
        when 'pool_matrix' then cmd[1] = [(len/4+15)/16,1].max
        when 'pool_scores' then cmd[1] = [len/4,1].max
        when 'qk' then cmd[1] = 2*(([len,2051].min+7)/8)
        end
      end
      ops
    end

    # Only completed groups of four have pooled keys. The partial group is
    # in the recurrent snapshot. Include the MTP layer when present.
    def kv_ranges(tokens)
      raise RangeError, 'invalid KV length' unless tokens.between?(0,@capacity)
      @cache.compact.flat_map { |kv,keys| [[kv*4,tokens*272*4],[keys*4,tokens/4*64*4]] }
    end

    private

    def layer(i,cache_only:false,row:0)
      @prefix = "blk.#{i}."
      @cursor = @scratch
      if i==1
        ple_layer(row)
        @cursor = @scratch
      end
      x, inject = mix('hc_attn')
      branch = @recurrent[i]==1 ? recurrent(x,@state[i]) : attention(x,i,cache_only)
      return if cache_only
      op('combine',256,@residual,branch,inject)
      @cursor = @scratch
      x, inject = mix('hc_ffn')
      op('combine',256,@residual,experts(x),inject)
    end

    def alloc(words)
      start = @cursor
      @cursor += (words+3)&~3
      @peak = @cursor if @peak && @cursor>@peak
      start
    end

    def tmp(width) = alloc(width*@n)
    def op(kernel,groups,*params,rows:@n)
      @ops << [kernel,groups,rows,params.pack('L*')]
    end

    def weight(name,dims,format='F32')
      key = @prefix+name
      v = @model.tensors.fetch(key)
      raise ArgumentError, "unsupported tensor #{key}" unless v.dims==dims && v.type==format
      @weights.fetch(key)
    end

    def matrix(name,x,cols,rows,ids:nil,down:false,dest:nil)
      key = @prefix+name+'.weight'
      v = @model.tensors.fetch(key)
      dims = rows==1 ? [cols] : [cols,rows]
      dims << 256 if ids
      unless v.dims==dims && %w[Q4_K Q5_K Q8_0 BF16 F32 IQ1_S IQ1_M IQ2_XXS IQ2_XS].include?(v.type)
        raise ArgumentError, "unsupported matrix #{key}"
      end
      slots = ids ? 8 : 1
      dest ||= tmp(rows*slots)
      if ids && @plan && v.type.start_with?('IQ')
        op("tile_group_#{v.type.downcase}",rows/64,@weights.fetch(key),x,dest,cols,rows,ids,@plan,down ? 0 : 3,rows:@groups)
      elsif !ids && @n%32==0 && (rows%64==0 || rows==260) && %w[Q4_K Q5_K Q8_0 BF16].include?(v.type)
        wide = @n%64==0 && rows>=256
        kernel = wide ? 'tile_wide' : 'tile'
        op("#{kernel}_#{v.type.downcase}",(rows+63)/64,@weights.fetch(key),x,dest,cols,rows,rows:@n/(wide ? 64 : 32))
      elsif !ids && @n%4==0 && v.type=='F32' && cols==2048 && rows==256
        op('mm_router',rows/2,@weights.fetch(key),x,dest,cols,rows,rows:@n/4)
      elsif (kernel = small_batch_kernel(v.type,cols,rows,ids))
        # Fewer than 32 tokens on Metal. The count is SIMD groups, eight per
        # threadgroup; grid rows are token panels.
        name, groups, panels = kernel
        op(name,groups,@weights.fetch(key),x,dest,cols,rows,@n,rows:panels)
      elsif !ids && @n==2 && !v.type.start_with?('IQ')
        # One packed weight stream for the anchor and its proposed successor.
        op("mm_pair_#{v.type.downcase}",rows,@weights.fetch(key),x,dest,cols,rows,@n,rows:1)
      elsif !ids && @n>=3 && !v.type.start_with?('IQ')
        op("mm_#{v.type.downcase}",rows,@weights.fetch(key),x,dest,cols,rows,@n,rows:(@n+3)/4)
      else
        op("mv_#{v.type.downcase}",rows*slots,@weights.fetch(key),x,dest,cols,rows,slots,ids||0,down ? 8 : 1)
      end
      dest
    end

    # Kernels that beat the mv_* and mm_* paths for this shape. A threadgroup
    # covers 8*NR/SPLIT rows: streaming matrices keep whole rows per SIMD
    # group, shorter ones split columns across the group. One or two tokens
    # share each weight decode; per-token arithmetic is the same either way.
    def small_batch_kernel(type,cols,rows,ids)
      return if @cpu || @n>=32
      return if ids
      width = @n==1 ? 1 : 2
      sets = ->(nr,split) { (rows+8*nr/split-1)/(8*nr/split)*8 }
      kernel, nr, split = case type
        when 'Q4_K' then rows>=8192 ? ['q4_k_4_1',4,1] : (['q4_k_4_8',4,8] if cols>=2048)
        when 'Q5_K' then rows>=8192 ? ['q5_k_4_1',4,1] : (['q5_k_4_8',4,8] if cols>=4096)
        when 'Q8_0' then cols>=8192 ? ['q8_0_4_8',4,8] : (['q8_0_2_8',2,8] if cols>=2048)
        end
      ["dv#{width}_#{kernel}",sets.(nr,split),(@n+width-1)/width] if kernel
    end

    def norm(x,name,width=2048,heads=4,gate:0,dest:nil)
      y = dest || tmp(width*heads)
      if width==2048 && gate.zero?
        op('rms',heads,x,weight(name+'.weight',[width*heads]),y,heads)
      else
        stride = gate.zero? ? width : 0
        op('norm',heads,x,weight(name+'.weight',[stride.zero? ? width : width*heads]),y,width,heads,stride,gate)
      end
      y
    end

    def mix(name,head:false)
      # Only the injection gates and mixed vector survive the mixer.
      down, x = tmp(head ? 256 : 260),tmp(2048)
      saved = @cursor
      normalized = norm(@residual,name+'_norm')
      matrix(name+(head ? '_down' : '_down_inject'),normalized,8192,head ? 256 : 260,dest:down)
      low = tmp(256)
      op('low_rank',8,down,low,head ? 256 : 260)
      if !@cpu && !head && @n<32 && @model.tensors.fetch(@prefix+name+'_up.weight').type=='Q4_K'
        op('mix_q4',2048,weight(name+'_up.weight',[256,8192],'Q4_K'),low,normalized,x)
      else
        gates = matrix(name+'_up',low,256,8192)
        op('mix_streams',64,normalized,gates,x)
      end
      @cursor = saved
      [x,down]
    end

    def embedding(row,dest,copies)
      op('embedding',copies,@input+row*288,dest,2048*copies,
         @image_mask ? @image_mask+row : 0, @image_rows ? @image_rows+row*2048 : 0)
    end

    def ple_layer(row)
      emb = tmp(2048)
      op('embedding',1,@ple+row*288,emb,2048,0,0)
      raw = matrix('ple_key',emb,2048,8192)
      key = norm(raw,'ple_norm_key')
      query = norm(@residual,'ple_norm_query',dest:raw)
      value = matrix('ple_value',emb,2048,2048)
      op('ple_gate',4,key,query,value)
      normalized = norm(key,'ple_norm_conv',dest:query)
      op('ple_conv',256,@residual,key,normalized,weight('ple_conv1d.weight',[4,8192],'F16'),@history,@rollback,rows:1)
    end

    def recurrent(x,state)
      qkv = matrix('attn_qkv_gate',x,2048,12288)
      coefficients = matrix('ssm_beta_alpha',x,2048,64)
      conv, core = tmp(8192), tmp(4096)
      op('conv',256,qkv,weight('ssm_conv1d.weight',[4,8192]),state,conv,@rollback,rows:1)
      op('delta_prepare',32,conv,coefficients,weight('ssm_dt.bias',[32]),weight('ssm_a',[32]))
      # The two-token verifier saves state after the first token.
      if @n>=4 && @n.even?
        op('delta_prompt',1024,conv,coefficients,state+8192*3,core,rows:1)
      else
        op('delta_net',4096,conv,coefficients,state+8192*3,core,@rollback,rows:1)
      end
      normalized = norm(core,'ssm_norm',128,32,gate:qkv,dest:conv)
      matrix('ssm_out',normalized,4096,2048,dest:core)
    end

    def rope(x,name,dim,heads,stride)
      result = tmp(dim*heads)
      op('rope',heads,x,weight(name+'.weight',[dim]),result,dim,heads,stride,@rope_input)
      result
    end

    def attention(x,i,cache_only)
      kv,keys = @cache[i]
      k = rope(matrix('attn_k',x,2048,512),'attn_k_norm',256,2,256)
      v = matrix('attn_v',x,2048,512)
      op('cache_kv',32,k,v,kv)
      index_k = matrix('indexer.k_proj',x,2048,128)
      op('pool_keys',1,index_k,weight('indexer.k_norm.weight',[128]),@state[i],keys,@rollback,@rope_input,rows:1)
      return if cache_only
      qg = matrix('attn_q',x,2048,8192)
      q = rope(qg,'attn_q_norm',256,16,512)
      index_q = rope(matrix('indexer.q_proj',x,2048,512),'indexer.q_norm',128,4,128)
      # Q, K and V projections span the entire batch. Reuse one bounded
      # score, logit and reduction workspace for successive query windows.
      attended = tmp(4096)
      saved = @cursor
      (0...@n).step(ATTENTION_BATCH) do |first|
        @cursor = saved
        count = [ATTENTION_BATCH,@n-first].min
        start = @ops.size
        selected = alloc(count*513)
        scratch = @cursor
        scores = alloc(count*@pools)
        if @n%16==0
          op('pool_matrix',(@pools+15)/16,index_q+first*512,keys,scores,@pools,rows:count/16)
        else
          op('pool_scores',@pools,index_q+first*512,keys,scores,@pools,rows:count)
        end
        op('select_pools',1,scores,selected,@pools,rows:count)
        @cursor = scratch
        logits = alloc(count*2056*16)
        op('qk',2*257,q+first*4096,selected,kv,logits,rows:count)
        op('softmax',16,logits,rows:count)
        parts = @n<32 ? 32 : 4
        partial = alloc(4096*parts*count)
        op('attend',16*parts,logits,selected,kv,partial,parts,rows:count)
        op('attention_gate',128,partial,qg+first*8192,attended+first*4096,parts,rows:count)
        (start...@ops.size).each { |i| @ops[i] << first } if first>0
      end
      @cursor = saved
      matrix('attn_output',attended,4096,2048)
    end

    # Below 32 tokens Metal runs the shared and routed experts together.
    # moe_gate selects the experts and applies SwiGLU before moe_down.
    def fused_experts(x)
      tensor = ->(name) { @model.tensors.fetch(@prefix+name+'.weight') }
      gate_type, down_type = tensor.('ffn_gate_exps').type, tensor.('ffn_down_exps').type
      return unless tensor.('ffn_up_exps').type==gate_type && %w[IQ1_S IQ1_M IQ2_XXS].include?(gate_type) &&
        %w[IQ2_XXS IQ2_XS].include?(down_type) && %w[gate up down].all? { |m| tensor.("ffn_#{m}_shexp").type=='Q5_K' }
      logits = matrix('ffn_gate_inp',x,2048,256)
      ids, probabilities = tmp(8),tmp(8)
      w = ->(name,dims,format) { weight(name+'.weight',dims,format) }
      routed_gate, shared_gate = tmp(4096),tmp(512)
      coeff, routed, shared = tmp(1),tmp(8*2048),tmp(2048)
      # Only IQ1_S gate/up benefits from integer dot products on Metal.
      # Keep float arithmetic for all prefill widths, including short tails.
      gate = "moe_gate_#{gate_type.downcase}"
      routed_groups = gate_type=='IQ1_S' ? 128 : 256
      if @decode && gate_type=='IQ1_S'
        gate = 'q8_moe_gate_iq1_s'
        routed_groups = 32 # 16 rows per SIMD group, eight groups per threadgroup
      end
      op(gate,(routed_groups+32+1)*8,
         w.('ffn_gate_exps',[2048,512,256],gate_type),w.('ffn_up_exps',[2048,512,256],gate_type),x,
         routed_gate,logits,ids,probabilities,
         w.('ffn_gate_shexp',[2048,512],'Q5_K'),w.('ffn_up_shexp',[2048,512],'Q5_K'),shared_gate,
         w.('ffn_gate_inp_shexp',[2048],'F32'),coeff)
      routed_groups = down_type=='IQ2_XXS' ? 64 : 512
      op("moe_down_#{down_type.downcase}",(64+routed_groups)*8,
         w.('ffn_down_exps',[512,2048,256],down_type),routed_gate,routed,ids,
         w.('ffn_down_shexp',[512,2048],'Q5_K'),shared_gate,shared)
      op('experts',64,routed,probabilities,shared,coeff)
      shared
    end

    def experts(x)
      if !@cpu && @n<32 && (fused = fused_experts(x))
        return fused
      end
      logits = matrix('ffn_gate_inp',x,2048,256)
      ids, probabilities = tmp(8),tmp(8)
      @groups = (@n*8+256*31)/32
      @plan = @n>=32 ? alloc(1+32*@groups) : nil
      op('route',1,logits,ids,probabilities,@plan||0)
      op('plan_experts',256,ids,@plan,rows:1) if @plan
      routed,shared = ['exps','shexp'].map do |suffix|
        selection = suffix=='exps' ? ids : nil
        gate, up = %w[gate up].map { |part| matrix("ffn_#{part}_#{suffix}",x,2048,512,ids:selection) }
        width = selection ? 4096 : 512
        op('swiglu',width/32,gate,up,width)
        # SwiGLU has consumed the up projection. Reuse it for down.
        @cursor = up unless @cpu
        matrix("ffn_down_#{suffix}",gate,512,2048,ids:selection,down:!!selection)
      end
      coeff = matrix('ffn_gate_inp_shexp',x,2048,1)
      op('experts',64,routed,probabilities,shared,coeff)
      shared
    end
  end
end
