require_relative 'metal_graph'
require_relative 'dflash2'

module Citron
  class MetalRows
    def initialize(path,tensor)
      @offset = tensor.offset
      @width, @count = tensor.dims
      raise ArgumentError, 'expected IQ4_NL embeddings' unless tensor.type=='IQ4_NL' && [128,2048].include?(@width)
      @stride = Weights.row_size(tensor)
      raise EOFError if @offset+@stride*@count>File.size(path)
      @cache = "\0"*((@width==128 ? 32 : 4)*1024**2)
      @file = File.open(path,'rb')
    end

    def packed(ids)
      MetalDevice.rows(@file.fileno,@offset,@stride,@count,@cache,ids)
    end

    def close = @file.close
  end

  class MetalEmbedding < Qwen4Embedding
    def initialize(model)
      super(model,rows:MetalRows)
      raise ArgumentError, 'unsupported embedding geometry' unless @heads==16 && @embedding.dims==[2048,MetalGraph::VOCAB] &&
        @table.dims.first==128
    end

    def main(id) = @main.packed([id].pack('L'))

    def tokens(ids)
      packed,rows = ple_rows(ids)
      [@main.packed(packed),@shard.packed(rows)]
    end
  end

  class MetalTarget
    # Keep the search across requests. MTP can commit two tokens per
    # forward, so rank splits by total committed tokens / total decode time.
    class ExpertSplit
      attr_reader :count, :settled

      def initialize
        start_search
      end

      def observe(tokens,elapsed)
        @tokens += tokens
        @elapsed += elapsed
        @forwards += 1
        return if @forwards<32

        if @settled
          monitor(@tokens.fdiv(@elapsed))
        else
          @total_tokens[@count] += @tokens
          @total_time[@count] += @elapsed
          check_split
        end
        @tokens = @elapsed = @forwards = 0
      end

      private

      def start_search
        @count = 0
        @settled = false
        @tokens = @elapsed = @forwards = 0
        @total_tokens = Array.new(9,0)
        @total_time = Array.new(9,0.0)
        @finalists = nil
      end

      def rate(i) = @total_tokens[i].fdiv(@total_time[i])
      def split = "#{8-@count} CPU / #{@count} GPU"

      def check_split
        warn 'Checking expert split %s, %.2f tok/s over %d forwards' % [split,rate(@count),@finalists ? 64 : 32]
        unless @finalists
          # Allow one dip before stopping the scan. Give the three fastest
          # splits another window each and pool both windows for the decision.
          ranked = (0..@count).sort_by { |i| -rate(i) }
          if @count<8 && @count-ranked.first<2
            @count += 1
            return
          end
          @finalists = ranked.first(3)
          @pending = @finalists.dup
        end
        unless @pending.empty?
          @count = @pending.shift
          return
        end
        @count = @finalists.max_by { |i| rate(i) }
        @settled = true
        @rates = []
        warn 'Settled on expert split %s, %.2f tok/s' % [split,rate(@count)]
      end

      def monitor(rate)
        @rates << rate
        return if @rates.size<7
        # Compare the median of the last three windows with the preceding four.
        earlier = @rates.first(4).sort
        baseline = (earlier[1]+earlier[2])*0.5
        recent = @rates.last(3).sort[1]
        @rates.shift
        return if recent>baseline*0.8 && recent<baseline*1.2
        warn 'Restarting expert split search at 8 CPU / 0 GPU, %.2f to %.2f tok/s' % [baseline,recent]
        start_search
      end
    end

    attr_reader :tokens, :state_bytes
    attr_writer :sampling
    def position = @tokens.size

    # Metal always prefills. With cpu_threads the CPU decodes, attached to the
    # Metal device's weights and arena: the handoff copies nothing.
    # CPU and hybrid decode use INT8 queries by default. FP32 skips
    # query quantization on both processors.
    CPU_ATTENTION = {int8: :sdot, fp32: :group}.freeze
    def initialize(model,capacity,batch,sampling,mtp:false,cpu_threads:nil,cpu_attention: :int8,gpu_experts:0)
      if cpu_threads
        raise ArgumentError, 'CPU decoding requires ARM dot product and BF16' unless defined?(CPUDevice)
        qk = CPU_ATTENTION.fetch(cpu_attention.to_sym) { raise ArgumentError, 'expected int8 or fp32 CPU attention' }
        cpu_threads = CPUDevice.performance_cores if cpu_threads == :auto
        raise ArgumentError, 'expected 1..64 CPU threads' unless cpu_threads.between?(1,64)
      end
      if gpu_experts==:auto
        @split = ExpertSplit.new if cpu_threads && cpu_threads>=2
        # A zero argument disables Metal attention too. Enable hybrid
        # decode first, then set the initial split before the first forward.
        gpu_experts = @split ? 8 : 0
      end
      raise ArgumentError, 'expected :auto or 0..8 GPU experts' unless gpu_experts.is_a?(Integer) && gpu_experts.between?(0,8)
      if gpu_experts>0
        raise ArgumentError, '--gpu-experts requires CPU decoding' unless cpu_threads
        raise ArgumentError, '--gpu-experts requires at least 2 CPU threads' if cpu_threads<2
      end
      @mtp, @cpu = mtp, !!cpu_threads
      @sampling, @batch, @capacity = sampling, batch, capacity
      @tokens = []
      @graph = MetalGraph.new(model,capacity,batch,mtp:mtp,cpu_decode:@cpu)
      @state_bytes = @graph.state_bytes
      @embedding = MetalEmbedding.new(model)
      @initial = @embedding.checkpoint
      File.open(model.path,'rb') do |io|
        @gpu = MetalDevice.open(MetalGraph.source,io.fileno,@graph.ranges,@graph.arena_bytes)
      end
      @gpu.pack(@graph.packed_matrices)
      if @cpu
        @cpu_device = CPUDevice.attach(@gpu,capacity,cpu_threads,@graph.cpu_commands(true),@graph.cpu_commands(false).size)
        @cpu_device.attention_mode = qk
        if gpu_experts>0 && !@cpu_device.enable_metal_experts(gpu_experts,MetalGraph.expert_source)
          raise 'Metal handoff unavailable for --gpu-experts' unless @split
          @split = nil
          warn 'Metal handoff unavailable, using CPU decode'
        end
        @cpu_device.metal_experts = @split.count if @split
        @graph.cpu_mtp(@cpu_device) if mtp
      end
      # Single-token steps, drafts and verification run here.
      @device = @cpu_device || @gpu
      backend = @cpu ? "Metal prefill, CPU decode (#{cpu_threads} threads)" : "Metal"
      if @split || (@cpu && @cpu_device.metal_experts>0)
        count = @split ? "auto (starting at #{@split.count})" : @cpu_device.metal_experts
        backend += ", Metal attention (#{cpu_attention} queries), #{count} Metal experts (Q8_K activations)"
      elsif @cpu
        backend += ", #{cpu_attention} attention"
      end
      warn '%s %.3f GiB packed weights, %.1f MiB arena, 36 MiB row caches' %
        [backend,@graph.weight_bytes/1024.0**3,@graph.arena_bytes/1024.0**2]
    rescue StandardError
      close
      raise
    end

    def close
      # The CPU decoder uses the Metal device's memory, so close it first.
      @cpu_device&.close
      @gpu&.close
      @embedding&.close
    end

    # Metal has a single contiguous state range.
    def snapshot = [[@device.read(0,@state_bytes)],@embedding.checkpoint]

    def kv_bytes(tokens) = @graph.kv_ranges(tokens).sum(&:last)

    # A parked session packs layers consecutively. When rewinding, read only
    # the prefix of each layer but advance by its original length on disk.
    def transfer_kv(tokens, kv, stored_tokens = nil)
      pos = 0
      ranges = @graph.kv_ranges(tokens)
      stored = stored_tokens ? @graph.kv_ranges(stored_tokens) : ranges
      ranges.each_with_index do |(offset,bytes),i|
        if kv.is_a?(File)
          @gpu.transfer(kv.fileno, pos, offset, bytes, !!stored_tokens) if bytes > 0
          pos += stored[i].last
        elsif stored_tokens
          @gpu.write(offset,kv.fetch(i).byteslice(0,bytes))
        else
          kv << @gpu.read(offset,bytes)
        end
      end
    end

    def rewind(n,saved)
      raise ArgumentError, 'missing Metal checkpoint' if n>0 && !saved
      ranges,history = saved
      @device.write(0,ranges ? ranges.fetch(0) : "\0"*@state_bytes)
      @embedding.restore(history || @initial)
      @tokens.slice!(n..)
    end

    def prefill(ids)
      offset = 0
      while offset<ids.size
        n = [@batch,ids.size-offset].min
        n -= n%32 if n>=32
        chunk = ids.slice(offset,n)
        offset += n
        # While the GPU processes the previous chunk, read and deduplicate
        # the next chunk's embedding rows into independent CPU staging.
        data = @embedding.tokens(chunk)
        @gpu.wait
        submit(chunk,data,false)
        yield position-chunk.size,chunk.size if block_given?
      end
    ensure
      # A progress callback can cancel the stream with a chunk still in flight.
      @gpu.wait
    end

    def step(id)
      submit([id],@embedding.tokens([id]),true)
      @device.wait
      candidates(0,@tokens)
    end

    # The anchor is already sampled. On rejection the first target row
    # survives, including its recurrent state and embedding hash history.
    def decode(vocab,anchor,limit,sampling,rng,seed)
      draft_rng = Random.new(seed ^ 0x85ebca6b)
      rounds = accepted = emitted = 0
      loop do
        break if Vocab.eog?(vocab,anchor)
        yield anchor
        emitted += 1
        break if emitted==limit
        start = Process.clock_gettime(Process::CLOCK_MONOTONIC_RAW) if @split
        sampling = sampling.after_token(anchor)
        if !@mtp || position+2>@capacity || emitted+1==limit
          anchor = sampling.sample(step(anchor),rng)
          tune_experts(start,1) if @split
          next
        end

        q = propose(anchor,sampling)
        proposal = Sampling.draw(q,draft_rng)
        ids = [anchor,proposal]
        history = @embedding.checkpoint
        submit(ids,@embedding.tokens(ids),true,verify:true)
        @device.wait
        rows = [candidates(0,@tokens.last(Sampling::HISTORY+1)[0...-1]), candidates(1,@tokens)]
        good,following,sampling = DFlash2.accept([[proposal,q]],rows,sampling,rng)
        rounds += 1
        if good==1
          # Add the accepted proposal to MTP's KV using the anchor's target residual.
          draft(position-2,1,false,skip:1)
          remember(1)
          tune_experts(start,2) if @split
          break if Vocab.eog?(vocab,proposal)
          yield proposal
          emitted += 1
          accepted += 1
        else
          @device.copy(0,@graph.rollback*4,@graph.rollback_bytes)
          @tokens.pop
          @embedding.restore(history)
          @embedding.advance_history(anchor)
          remember(0)
          tune_experts(start,1) if @split
        end
        anchor = following
      end
      warn "MTP accepted #{accepted}/#{rounds}" if rounds>0
    end

    private

    def tune_experts(start,tokens)
      @split.observe(tokens,Process.clock_gettime(Process::CLOCK_MONOTONIC_RAW)-start)
      @device.metal_experts = @split.count if @split.count!=@device.metal_experts
    end

    def propose(anchor,sampling)
      @device.write(@graph.input*4,@embedding.main(anchor))
      draft(position-1,1,true)
      sampling.target(candidates(0,@tokens.last(Sampling::HISTORY-1)+[anchor]))
    end

    def candidates(row,tokens)
      @device.candidates((@graph.logits+row*MetalGraph::VOCAB)*4,MetalGraph::VOCAB,@sampling.top_k,
                         @sampling.penalties? ? tokens.last(Sampling::HISTORY).uniq : [],
                         @sampling.presence_penalty,@sampling.repetition_penalty)
    end

    # Prompt chunks draft on Metal; decoding drafts one token on the decoder.
    def draft(pos,n,head,skip:0,prefill:false)
      if @cpu && !prefill
        # Cache an accepted draft against the anchor's target residual.
        if skip==1
          remember(0)
          @device.copy(@graph.input*4,(@graph.input+288)*4,288*4)
        end
        return @device.draft(pos,head)
      end
      @gpu.submit(@graph.commands(pos,n,head,draft:true,skip:skip),pos,n,false)
      @gpu.wait
    end

    def remember(row)
      @device.copy(@graph.previous*4,(@graph.hidden+row*8192)*4,8192*4)
    end

    # Prompt chunks (head false) run on Metal; steps and verification on the
    # decoder, which is the CPU when one is attached.
    def submit(ids,data,head,verify:false)
      raise RangeError, 'context exceeded' if position+ids.size>@capacity
      prefill = !head
      device = prefill ? @gpu : @device
      device.write(@graph.input*4,data.first)
      device.write(@graph.ple*4,data.last)
      if @cpu && !prefill
        verify ? @device.verify(position) : @device.run(position,head)
      else
        @gpu.submit(@graph.commands(position,ids.size,head),position,ids.size,verify)
      end
      if @mtp && !verify
        device.wait
        skip = position.zero? ? 1 : 0
        draft(position+skip-1,ids.size-skip,false,skip:skip,prefill:prefill) if ids.size>skip
        remember(ids.size-1)
      end
      @tokens.concat(ids)
    end
  end
end
