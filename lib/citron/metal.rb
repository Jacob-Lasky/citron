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
      # Image IDs are cache keys. The n-gram history sees <|image_pad|>.
      packed,rows = ple_rows(ids.any?(&:negative?) ? Images.plain(ids) : ids)
      [@main.packed(packed),@shard.packed(rows)]
    end
  end

  class MetalTarget
    # Sweep both GPU shares together, but minimize their times separately.
    # Keep the search across requests and stop timing once both have settled.
    class ExpertSplit
      attr_reader :count, :dense, :settled

      def initialize(mtp:false,experts: :auto,dense: :auto)
        @mtp = mtp
        @experts = [] if experts==:auto
        @projections = [] if dense==:auto
        @count = @experts ? 0 : experts
        @dense = @projections ? 0 : dense
        @forwards = @expert_ns = @dense_ns = 0
        @settled = !@experts && !@projections
      end

      # Return true only when the device needs a new configuration.
      def observe(expert_ns,dense_ns)
        if @forwards>=32
          @expert_ns += expert_ns
          @dense_ns += dense_ns
        end
        @forwards += 1
        return false if @forwards<128

        @experts << @expert_ns if @experts
        @projections << @dense_ns if @projections
        warn 'Checking GPU split %g/8 experts, %d/8 dense, %.3f and %.3f ms per forward' %
          [@count,@dense,@expert_ns/96e6,@dense_ns/96e6]
        @forwards = @expert_ns = @dense_ns = 0
        expert = @experts.index(@experts.min) if @experts
        dense = @projections.index(@projections.min) if @projections
        step = (@experts || @projections).size
        if step<9 && step <= [expert,dense].compact.max+2
          @count = step if @experts
          @dense = step if @projections
        else
          @count = @mtp ? verifier_split(expert) : expert if @experts
          @dense = dense if @projections
          @settled = true
          warn 'Settled on GPU split %g/8 experts, %d/8 dense' % [@count,@dense]
        end
        true
      end

      private

      # Fit the minimum and its immediate neighbors. Each layer rounds
      # the target to an available combination of paired and single jobs.
      def verifier_split(i)
        return i if i.zero? || i==@experts.size-1
        left = @experts[i-1]-@experts[i]
        right = @experts[i+1]-@experts[i]
        return i if left+right==0
        i + 0.5*(left-right).fdiv(left+right)
      end
    end

    attr_reader :tokens, :state_bytes
    attr_writer :sampling
    def position = @tokens.size

    # Metal always prefills. With cpu_threads the CPU decodes, attached to the
    # Metal device's weights and arena: the handoff copies nothing.
    def initialize(model,capacity,batch,sampling,mtp:false,cpu_threads:nil,gpu_experts:0,gpu_dense:nil,images:nil)
      if cpu_threads
        raise ArgumentError, 'CPU decoding requires ARM dot product and BF16' unless defined?(CPUDevice)
        cpu_threads = CPUDevice.performance_cores if cpu_threads == :auto
        raise ArgumentError, 'expected 1..64 CPU threads' unless cpu_threads.between?(1,64)
      end
      # An explicit dense share keeps hybrid attention enabled even when
      # both shares are zero. The CPU backend passes only gpu_experts:0.
      if gpu_dense || gpu_experts!=0
        gpu_dense ||= gpu_experts
        automatic = gpu_experts==:auto && gpu_dense==:auto
        unless gpu_experts==:auto || (gpu_experts.is_a?(Numeric) && gpu_experts.between?(0,8))
          raise ArgumentError, 'expected :auto or 0..8 GPU experts'
        end
        unless gpu_dense==:auto || (gpu_dense.is_a?(Integer) && gpu_dense.between?(0,8))
          raise ArgumentError, 'expected :auto or 0..8 eighths of dense rows'
        end
        if cpu_threads && cpu_threads>=2
          split = ExpertSplit.new(mtp:mtp,experts:gpu_experts,dense:gpu_dense)
        elsif !automatic
          raise ArgumentError, 'a fixed hybrid split requires at least 2 CPU workers'
        end
      end
      @mtp, @cpu = mtp, !!cpu_threads
      @sampling, @batch, @capacity = sampling, batch, capacity
      @tokens = []
      @images = images
      @rope = RotaryPositions.new(images)
      @graph = MetalGraph.new(model,capacity,batch,mtp:mtp,cpu_decode:@cpu,vision:!!images)
      @state_bytes = @graph.state_bytes
      @embedding = MetalEmbedding.new(model)
      @initial = @embedding.checkpoint
      File.open(model.path,'rb') do |io|
        @gpu = MetalDevice.open(MetalGraph.source,io.fileno,@graph.ranges,@graph.arena_bytes)
      end
      @gpu.pack(@graph.packed_matrices)
      if @cpu
        @cpu_device = CPUDevice.attach(@gpu,capacity,cpu_threads,@graph.cpu_commands(true),@graph.cpu_commands(false).size)
        if split
          if @cpu_device.enable_metal_experts(8,MetalGraph.expert_source)
            @split = split unless split.settled
            @cpu_device.configure_split(split.count,split.dense,!split.settled)
          else
            raise 'Metal handoff unavailable for a fixed hybrid split' unless automatic
            split = nil
            warn 'Metal handoff unavailable, using CPU decode'
          end
        end
        @graph.cpu_mtp(@cpu_device) if mtp
      end
      # Single-token steps, drafts and verification run here.
      @device = @cpu_device || @gpu
      backend = @cpu ? "Metal prefill, CPU decode (#{cpu_threads} threads)" : "Metal"
      if split
        backend += ", Metal attention (int8 queries), GPU experts #{gpu_experts}, dense #{gpu_dense} (eighths)"
      elsif @cpu
        backend += ", int8 attention"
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
      # Resuming a parked session replaces the token history before rewind.
      # Rebuild only the changed suffix, including pools crossing its boundary.
      write_positions(@device,@rope.sync(@tokens))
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
        sampling = sampling.after_token(anchor)
        if !@mtp || position+2>@capacity || emitted+1==limit
          anchor = sampling.sample(step(anchor),rng)
          tune_experts if @split && !@mtp
          next
        end

        q = propose(anchor,sampling)
        proposal = Sampling.draw(q,draft_rng)
        ids = [anchor,proposal]
        history = @embedding.checkpoint
        submit(ids,@embedding.tokens(ids),true,verify:true)
        @device.wait
        tune_experts if @split
        rows = [candidates(0,@tokens.last(Sampling::HISTORY+1)[0...-1]), candidates(1,@tokens)]
        good,following,sampling = DFlash2.accept([[proposal,q]],rows,sampling,rng)
        rounds += 1
        if good==1
          # Add the accepted proposal to MTP's KV using the anchor's target residual.
          draft(position-2,1,false,skip:1)
          remember(1)
          break if Vocab.eog?(vocab,proposal)
          yield proposal
          emitted += 1
          accepted += 1
        else
          @device.copy(0,@graph.rollback*4,@graph.rollback_bytes)
          @tokens.pop
          @rope.truncate(position)
          @embedding.restore(history)
          @embedding.advance_history(anchor)
          remember(0)
        end
        anchor = following
      end
      warn "MTP accepted #{accepted}/#{rounds}" if rounds>0
    end

    private

    def tune_experts
      return unless @split.observe(*@device.split_times)
      @device.configure_split(@split.count,@split.dense,!@split.settled)
      @split = nil if @split.settled
    end

    def propose(anchor,sampling)
      @device.write(@graph.image_mask*4,"\0"*4) if @images
      @device.write(@graph.input*4,@embedding.main(anchor))
      draft(position-1,1,true)
      sampling.target(candidates(0,@tokens.last(Sampling::HISTORY-1)+[anchor]))
    end

    def candidates(row,tokens)
      history = @sampling.penalties? ? tokens.last(Sampling::HISTORY) : []
      history = Images.plain(history) if @images && !history.empty?
      @device.candidates((@graph.logits+row*MetalGraph::VOCAB)*4,MetalGraph::VOCAB,@sampling.top_k,
                         history.uniq,@sampling.presence_penalty,@sampling.repetition_penalty)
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

    def write_positions(device,words)
      # Both append and sync return the new suffix ending at the current slot.
      offset = (@graph.rope_input+@rope.size*RotaryPositions::GRAPH_WORDS)*4-words.bytesize
      device.write(offset,words) unless words.empty?
    end

    # Prompt chunks (head false) run on Metal; steps and verification on the
    # decoder, which is the CPU when one is attached.
    def submit(ids,data,head,verify:false)
      raise RangeError, 'context exceeded' if position+ids.size>@capacity
      prefill = !head
      device = prefill ? @gpu : @device
      device.write(@graph.input*4,data.first)
      device.write(@graph.ple*4,data.last)
      if @images
        mask = ids.map.with_index do |id,i|
          next 0 unless id.negative?
          device.write((@graph.image_rows+i*2048)*4,@images.row(id))
          1
        end
        device.write(@graph.image_mask*4,mask.pack('f*'))
      end
      write_positions(device,@rope.append(ids))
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
