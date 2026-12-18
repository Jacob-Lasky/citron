ENV["CITRON_METAL_MODEL"] ||= ARGV.shift if ARGV.first&.end_with?(".gguf")
require 'minitest/autorun'
require 'tempfile'
require_relative '../lib/citron/metal_graph'

class MetalTest < Minitest::Test
  include Citron

  def test_sparse_tiles
    path = ENV["CITRON_METAL_MODEL"]
    skip unless path && defined?(MetalDevice)
    dev = File.open(path,'rb') { |io| MetalDevice.open(MetalGraph.source,io.fileno,[0,4096],2*1024**2) }
    rng = Random.new(11)
    # Exercise a non-multiple of 16 and a different causal boundary for every query.
    pools = 521
    keys, scores, reference = 8192, 65536, 81920
    dev.write(0,Array.new(16*512) { rng.rand-0.5 }.pack('e*'))
    dev.write(keys*4,Array.new(pools*128) { rng.rand(0x3000..0x3c00) }.pack('S*'))
    dev.submit([['pool_matrix',33,1,[0,keys,scores,pools].pack('L*')],
                ['pool_scores',pools,16,[0,keys,reference,pools].pack('L*')]],2068,16,false)
    dev.wait
    got, expected = [scores,reference].map { |base| dev.read(base*4,pools*16*4).unpack('e*') }
    error = expected.each_index.filter_map do |i|
      (got[i]-expected[i]).abs if i%pools<(2069+i/pools)/4
    end.max
    assert_operator error,:<,0.0001

    # Thirteen selected positions with a permuted pool order and a partial tile.
    # Unit Q8 scales keep the reference independent of GGML.
    selected,kv,logits,partial = 4096,8192,16384,65536
    order = [2,0,1,3]
    q = Array.new(4096) { rng.rand(-2..2) }
    cache = Array.new(13*32) { Array.new(32) { rng.rand(-2..2) } }
    dev.write(0,q.pack('e*'))
    dev.write(selected*4,order.pack('L*'))
    dev.write(kv*4,cache.map { |v| [0x3c00,*v].pack('Sc*') }.join)
    dev.submit([['qk',4,1,[0,selected,kv,logits].pack('L*')],
                ['softmax',16,1,[logits].pack('L')],
                ['attend',32,1,[logits,selected,kv,partial,2].pack('L*')]],12,1,false)
    dev.wait
    sums = dev.read(partial*4,8192*4).unpack('e*')
    error = 16.times.map do |h|
      indices = 13.times.map { |i| (order[i/4]*4+i%4)*32+(h/8)*8 }
      probs = indices.map do |k|
        Math.exp(256.times.sum { |i| q[h*256+i]*cache[k+i/32][i%32] }/16.0)
      end
      total = probs.sum
      256.times.map do |i|
        wanted = indices.each_with_index.sum { |k,j| probs[j]*cache[k+16+i/32][i%32] }/total
        (wanted-sums[h*256+i]-sums[4096+h*256+i]).abs
      end.max
    end.max
    assert_operator error,:<,0.00001
  ensure
    dev&.close
  end

  def test_multimodal_rotary_positions
    skip unless defined?(MetalDevice) && defined?(CPUDevice)
    # Slot 7 closes a pool whose first key has different coordinates.
    # With unit weights and inputs, the first 32 outputs are cos - sin.
    input,rotated,hist,keys,positions = 0,128,256,768,896
    ops = [['rope',1,1,[input,0,rotated,128,1,128,positions].pack('L*')],
           ['pool_keys',1,1,[input,0,hist,keys,0,positions].pack('L*')]]
    Tempfile.create('metal-rope') do |f|
      f.write(Array.new(1024,1.0).pack('f*'))
      f.flush
      gpu = MetalDevice.open(MetalGraph.source,f.fileno,[0,f.size],4096)
      cpu = CPUDevice.attach(gpu,8,2,ops,0)
      gpu.write(input*4,Array.new(128,1.0).pack('f*'))
      gpu.write(hist*4,Array.new(512,1.0).pack('f*'))
      [gpu,cpu].each do |device|
        run = lambda do |own,first|
          device.write((positions+7*6)*4,(own+first).pack('L*'))
          device == gpu ? gpu.submit(ops,7,1,false) : cpu.run(7,true)
          device.wait
          [device.read(rotated*4,128*4).unpack('f*'),device.read((keys+64)*4,256)]
        end
        own = [9,12,14]
        first = [5,8,11]
        x,pool = run.call(own,first)
        32.times do |i|
          theta = own[i%3] * 1e7**(-i/32.0)
          assert_in_delta Math.cos(theta)-Math.sin(theta),x[i],1e-5
          assert_in_delta Math.cos(theta)+Math.sin(theta),x[i+32],1e-5
        end
        assert_equal pool,run.call(first,first).last
        refute_equal pool,run.call(own,own).last
      end
    ensure
      cpu&.close
      gpu&.close
    end
  end

  def test_pool_selection
    skip unless defined?(MetalDevice)
    # Up to 16,384 pools the kernel searches registers; beyond 64K
    # positions it switches to radix histograms. Both must select the
    # higher scores in pool order, then the earliest ties.
    rng = Random.new(11)
    Tempfile.create('metal-pools') do |f|
      f.write("\0"*4096)
      f.flush
      [9000,16384,16385,65536].each do |pools|
        dev = File.open(f.path,'rb') { |io| MetalDevice.open(MetalGraph.source,io.fileno,[0,4096],(pools+1024)*4) }
        scores = Array.new(pools) { |i| i%7==0 ? rng.rand(0..3).to_f : rng.rand(0..40)*0.25 }.pack('e*').unpack('e*')
        cutoff = scores.sort.reverse[511]
        above = scores.each_index.select { |i| scores[i]>cutoff }
        ties = scores.each_index.select { |i| scores[i]==cutoff }.first(512-above.size)
        dev.write(0,scores.pack('e*'))
        dev.submit([['select_pools',1,1,[0,pools,0].pack('L*')]],pools*4-1,1,false)
        dev.wait
        assert_equal above+ties+[pools],dev.read(pools*4,513*4).unpack('L*'),"#{pools} pools"
      ensure
        dev&.close
      end
    end
  end

  def test_prefill_router_and_recurrence
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice)
    weight = GGUF.new(path).tensors.fetch('blk.0.ffn_gate_inp.weight')
    dev = File.open(path,'rb') do |io|
      MetalDevice.open(MetalGraph.source,io.fileno,[weight.offset,2048*256*4],4*1024**2)
    end
    # Kernels read the CPU decoder's layout.
    dev.pack([[0,'F32',256,2048,false]])
    rng = Random.new(5)
    n = 12
    dev.write(0,Array.new(n*2048) { rng.rand-0.5 }.pack('e*'))
    args = [0,0,n*2048,2048,256,n].pack('L*')
    scores = [['mm_f32',256],['mm_router',128]].map do |name,groups|
      dev.write(n*2048*4,"\0"*(n*256*4))
      dev.submit([[name,groups,n/4,args]],0,n,false)
      dev.wait
      dev.read(n*2048*4,n*256*4)
    end
    assert scores.first==scores.last,'router scores changed'

    coef = n*8192
    state = coef+n*64
    out = state+4096*128
    dev.write(0,Array.new(coef) { (rng.rand-0.5)*0.2 }.pack('e*'))
    dev.write(coef*4,Array.new(n*64) { rng.rand }.pack('e*'))
    initial = Array.new(4096*128) { rng.rand-0.5 }.pack('e*')
    results = [['delta_net',4096],['delta_prompt',1024]].map do |name,groups|
      dev.write(state*4,initial)
      dev.write(out*4,"\0"*(n*4096*4))
      dev.submit([[name,groups,1,[0,coef,state,out,0].pack('L*')]],0,n,false)
      dev.wait
      dev.read(state*4,initial.bytesize+n*4096*4)
    end
    assert results.first==results.last,'DeltaNet state or outputs changed'
  ensure
    dev&.close
  end

  def test_dot_products
    path = ENV["CITRON_METAL_MODEL"]
    skip 'set CITRON_METAL_MODEL to the first UD-IQ1_S shard' unless path && defined?(MetalDevice)
    model = GGUF.new(path)
    File.open(path,'rb') do |io|
      formats = %w[Q4_K Q5_K Q8_0 IQ1_S IQ1_M IQ2_XXS IQ2_XS BF16 F32]
      require 'tempfile'
      Tempfile.create('citron-metal') do |file|
        samples = formats.map do |fmt|
          tensor = model.tensors.values.find { |v| v.type==fmt && v.dims[0]>=512 && v.dims[1].to_i>=64 }
          n = tensor.dims.first
          data = io.pread(64*Weights.row_size(tensor),tensor.offset)
          offset = file.pos
          file.write(data)
          [fmt,n,offset,data]
        end
        file.flush
        dev = MetalDevice.open(MetalGraph.source,file.fileno,[0,file.size],4*1024**2)
        # Kernels read the CPU decoder's layout. Each sample is 64 rows.
        dev.pack(samples.map { |fmt,n,offset,_| [offset/4,fmt,64,n,false] })
        rng = Random.new(1234)
        samples.each do |fmt,n,offset,data|
          input = Array.new(n) { rng.rand-0.5 }.pack('e*')
          dev.write(0,input)
          cmd = ["mv_#{fmt.downcase}",4,1,[offset/4,0,n,n,4,1,0,1].pack('L*')]
          dev.submit([cmd],0,1,false)
          dev.wait
          got = dev.read(n*4,16).unpack('e*')
          values = "\0"*(64*n*4)
          Weights.decoder(GGUF::Tensor.new(nil,nil,fmt)).call(data,values,64*n)
          x = input.unpack('e*')
          reference = values.unpack('e*').each_slice(n).map { |v| v.zip(x).sum { |a,b| a*b } }
          got.each_with_index { |v,i| assert_in_delta reference[i],v,0.0001,fmt }
          next if fmt=='F32'
          # Feed distinct rows and check both ends of every SIMD tile.
          scales = Array.new(64) { |i| (i+1)/64.0 }
          dev.write(0,scales.flat_map { |s| x.map { |v| v*s } }.pack('e*'))
          dst = 64*n
          commands = if fmt.start_with?('IQ')
                       # One full segment of 32 jobs for the same expert.
                       ids,plan = dst+4096,dst+4128
                       dev.write(ids*4,"\0"*132)
                       [['plan_experts',256,1,[ids,plan].pack('L*')],
                        ["tile_group_#{fmt.downcase}",1,2,[offset/4,0,dst,n,64,ids,plan,0].pack('L*')]]
                     else
                       [["tile_#{fmt.downcase}",1,2,[offset/4,0,dst,n,64].pack('L*')]]
                     end
          dev.submit(commands,0,4,false)
          dev.wait
          count = fmt.start_with?('IQ') ? 32 : 64
          tiled = dev.read(dst*4,count*64*4)
          error = tiled.unpack('e*').each_with_index.map { |v,i| (reference[i%64]*scales[i/64]-v).abs }.max
          assert_operator error,:<,0.002*reference.map(&:abs).max,fmt
          if fmt.start_with?('IQ')
            # Exercise all panel widths with shuffled slots and padding.
            [5,13,23,29].each do |jobs|
              slots = (0...32).to_a.shuffle(random:rng).take(jobs)
              dev.write(plan*4,[1,*slots,*([-1]*(32-jobs))].pack('L*'))
              dev.write(dst*4,"\0"*tiled.bytesize)
              dev.submit([commands.last],0,4,false)
              dev.wait
              expected = Array.new(32) { |i| slots.include?(i) ? tiled.byteslice(i*256,256) : "\0"*256 }.join
              assert_equal expected,dev.read(dst*4,tiled.bytesize),fmt
            end
          else
            dev.write(dst*4,"\0"*tiled.bytesize)
            dev.submit([["tile_wide_#{fmt.downcase}",1,1,commands.first.last]],0,64,false)
            dev.wait
            assert_equal tiled,dev.read(dst*4,tiled.bytesize),fmt
          end
        end
      ensure
        dev&.close
      end
    end
  end
end

class MetalRowTest < Minitest::Test
  def test_packed_rows
    skip unless defined?(Citron::MetalDevice)
    require 'tempfile'
    Tempfile.create('citron-rows') do |file|
      cache = "\0"*640
      data = Random.new(42).bytes(192+72*300)
      file.binmode
      file.write(data)
      file.flush
      [ [54,54,111,0,299], [0,54,299], (0...300).to_a.reverse ].each do |ids|
        output = Citron::MetalDevice.rows(file.fileno,192,72,300,cache,ids.pack('L*'))
        assert_equal ids.map { |i| data.byteslice(192+72*i,72) }.join,output
      end
      assert_raises(RangeError) { Citron::MetalDevice.rows(file.fileno,192,72,300,cache,[300].pack('L')) }
    end
  end
end

class MetalGenerationTest < Minitest::Test
  include Citron

  def test_park_and_restore_partial_and_full_session
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice)
    require_relative '../lib/citron/prompt_cache'
    [:file,:ram].each { |storage| check_session_restore(path,storage) }
  end

  def check_session_restore(path,storage)
    sampling = Sampling.new(temperature:0)
    cache = PromptCache.new(GGUF.new(path),nil,4096,metal:true,mtp:true,sessions:2,storage:storage)
    warm = lambda do |key,ids|
      cache.generate(ids,0,sampling:sampling,seed:1,reuse:true,key:key)
      cache.cached_tokens
    end
    # Leave a partial group after the sparse attention cutoff. B overwrites
    # all of A's rows, including the MTP layer and the pooled indexer keys.
    a = Array.new(2063) { |i| 13+i%351 }
    b = Array.new(2080) { |i| 87+i%257 }
    assert_equal 0,warm.call('a',a+[1])
    target = cache.instance_variable_get(:@target)
    expected = [1,2,3,4].map { |id| target.step(id) }
    assert_equal 0,warm.call('b',b+[7])
    # The rewritten tail restores the checkpoint, skipping four rows
    # per KV layer. The next switch restores the live end of A.
    assert_equal a.size,warm.call('a',a+[9])
    assert_equal expected.first(3),[1,2,3].map { |id| target.step(id) }
    assert_equal b.size,warm.call('b',b+[7])
    assert_equal a.size+3,warm.call('a',a+[1,2,3,4])
    assert_equal expected.last,target.step(4)
  ensure
    cache&.close
  end

  def test_gpu_integer_experts
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice) && defined?(CPUDevice)
    model = GGUF.new(path)
    graph = MetalGraph.new(model,128,16,mtp:true)
    # Only IQ1_S gate/up changes, and only during decode.
    [1,2].each do |n|
      refute graph.commands(0,n,false).any? { |name,*| name.start_with?('q8_moe_') }
      kernels = graph.commands(0,n,true).map(&:first).grep(/^q8_moe_/)
      assert_equal ['q8_moe_gate_iq1_s']*24,kernels
    end

    # Compare both verifier rows with the CPU using the same selected IDs.
    gpu = File.open(path,'rb') { |io| MetalDevice.open(MetalGraph.source,io.fileno,graph.ranges,graph.arena_bytes) }
    gpu.pack(graph.packed_matrices)
    ops = graph.commands(0,2,true)
    first = ops.index { |op| op.first=='q8_moe_gate_iq1_s' }
    gate = ops[first][3].unpack('L*')
    rng = Random.new(13)
    x = Array.new(2) { Array.new(2048) { rng.rand-0.5 }.pack('e*') }
    gpu.write(gate[2]*4,x.join)
    gpu.submit(ops[first-1,2],0,2,false)
    gpu.wait
    ids = gpu.read(gate[5]*4,16*4)
    mid = gpu.read(gate[3]*4,8192*4)
    commands = graph.cpu_commands(true)
    block = commands[commands.index { |op| op.first=='route' }+1,3]
    g = block.first[3].unpack('L*')
    cpu = CPUDevice.attach(gpu,128,1,block,0)
    x.each_with_index do |input,i|
      cpu.write(g[1]*4,input)
      cpu.write(g[6]*4,ids.byteslice(i*32,32))
      cpu.run(0,true)
      assert cpu.read(g[2]*4,16384)==mid.byteslice(i*16384,16384), "gate/up row #{i}"
    end
  ensure
    cpu&.close
    gpu&.close
  end

  def test_auto_falls_back_on_failed_metal_handoff
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice) && defined?(CPUDevice)
    require_relative '../lib/citron/metal'
    original = MetalGraph.method(:expert_source)
    corrupt = original.call.sub('dst[i] = src[i];','dst[i] = 0;')
    MetalGraph.define_singleton_method(:expert_source) { corrupt }
    target = nil
    _, warnings = capture_io do
      target = MetalTarget.new(GGUF.new(path),128,16,Sampling.new(temperature:0),cpu_threads:2,gpu_experts: :auto)
    end
    assert_includes warnings,'Metal handoff unavailable'
    assert_equal 0,target.instance_variable_get(:@device).metal_experts
    refute_empty target.step(1)
  ensure
    MetalGraph.define_singleton_method(:expert_source,original) if original
    target&.close
  end

  def test_metal_expert_handoff
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice) && defined?(CPUDevice)
    require_relative '../lib/citron/metal'
    threads = [CPUDevice.performance_cores+2,64].min
    target = MetalTarget.new(GGUF.new(path),128,16,Sampling.new(temperature:0),cpu_threads:threads,gpu_experts:4,mtp:true)
    dev = target.instance_variable_get(:@device)
    source = MetalGraph.expert_source
    assert_equal 4,dev.metal_experts
    dev.ffn_schedule = 'serial' # Enable per-layer timing with the CPU baseline.
    assert_raises(ArgumentError) { dev.enable_metal_experts(9,source) }
    assert dev.enable_metal_experts(0,source)
    assert_raises(ArgumentError) { dev.metal_experts = 1 }
    graph = target.instance_variable_get(:@graph)
    embedding = target.instance_variable_get(:@embedding)
    dev.write(graph.rope_input*4,RotaryPositions.new.append([1,118,235]))
    forward = lambda do |ids,pos|
      main,ple = embedding.tokens(ids)
      dev.write(graph.input*4,main)
      dev.write(graph.ple*4,ple)
      ids.size==1 ? dev.run(pos,true) : dev.verify(pos)
      dev.read(graph.logits*4,ids.size*MetalGraph::VOCAB*4)
    end
    run = lambda do |counts=nil|
      target.rewind(0,nil)
      [1,118,235].each_with_index.map do |id,i|
        dev.metal_experts = counts[i] if counts
        forward.call([id],i)
      end
    end
    verify = lambda do
      target.rewind(0,nil)
      forward.call([1,118],0)
    end
    cpu = run.call
    times,receive = dev.ffn_layer_ns
    assert_equal 40,times.size
    assert_equal dev.ffn_ns,times.sum
    assert_equal 0,receive.sum
    # At position zero attention returns V exactly. Later, Metal rounds
    # differently from NEON, but the expert split must not change any logit.
    hybrid = nil
    [1,4,8].each do |count|
      assert dev.enable_metal_experts(count,source)
      logits = run.call
      assert cpu.first == logits.first
      hybrid ||= logits
      assert hybrid == logits, "hybrid logits changed with #{count} Metal experts"
      assert_equal count,dev.metal_experts
    end
    times,receive = dev.ffn_layer_ns
    assert_equal dev.ffn_ns,times.sum
    assert_equal 40,receive.size
    assert receive.zip(times).all? { |wait,total| wait>0 && wait<=total }
    [-1,9].each { |n| assert_raises(ArgumentError) { dev.metal_experts = n } }
    assert hybrid == run.call([8,0,5])
    both = verify.call
    assert hybrid.first(2).join == both, 'paired experts changed single-row logits'
    (0..8).each do |count|
      dev.metal_experts = count
      assert both == verify.call, "verifier logits changed with #{count} Metal experts"
    end
    # Exercise both extremes and fractional targets with different overlap counts.
    [0,2,8].each do |dense|
      ((0..16).map { |n| n/2.0 } + [0.1,1.25,3.7,7.9]).each do |n|
        dev.configure_split(n,dense,true)
        assert_equal n,dev.metal_experts
        assert both == verify.call, "verifier logits changed with #{n}/8 experts and #{dense}/8 dense"
        assert dev.split_times.all?(&:positive?)
      end
    end
    [-0.5,Float::NAN,Float::INFINITY,8.5].each { |n| assert_raises(ArgumentError) { dev.configure_split(n,0,false) } }
    [-1,1.5,9].each { |n| assert_raises(ArgumentError) { dev.configure_split(0,n,false) } }
    dev.configure_split(3.5,2,false)
    assert both == verify.call
    assert hybrid == run.call
    # Stop three times on each kind of request. Only the missing work may be replayed.
    restart = source.sub('ready = request == seq;', <<~METAL)
      ready = request == seq;
      if (ready && ((seq == 84 && flags[2]++ < 3) || (seq == 4 && flags[3]++ < 3) ||
                    (seq == 81 && flags[4]++ < 3) || (seq == 121 && flags[5]++ < 3)))
          ready = 0;
    METAL
    assert dev.enable_metal_experts(4,restart)
    dev.ffn_schedule = 'helpers' if threads>CPUDevice.performance_cores
    _, warnings = capture_subprocess_io do
      assert hybrid == run.call([1,8,4]), 'restarting Metal changed logits'
      assert both == verify.call, 'restarting Metal changed verifier logits'
    end
    [81,84,4,121].each do |seq|
      assert_operator warnings.scan("timed out waiting for request #{seq}, restarting").size, :>=, 12
    end
    assert_equal 4,dev.metal_experts
    # Corrupt the startup echo, then drop real replies. A lost reply
    # must fail the forward pass without changing the configured split.
    refute dev.enable_metal_experts(4,source.sub('dst[i] = src[i];','dst[i] = 0;'))
    # Helpers sleeping on the next shared expert must also leave on error.
    {81=>'projection',84=>'attention',4=>'expert',40=>'expert',121=>'projection'}.each do |seq,kind|
      fault = source.sub('flags[32] = seq;', "if (seq != #{seq}) flags[32] = seq;")
      assert dev.enable_metal_experts(4,fault)
      error = assert_raises(RuntimeError) { run.call }
      assert_equal "Metal #{kind} reply missing",error.message
      assert_equal 4,dev.metal_experts
    end
    assert dev.enable_metal_experts(4,source)
    assert hybrid == run.call
  ensure
    target&.close
  end

  def test_chunking_and_rewind
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice)
    require_relative '../lib/citron/metal'
    sampling = Sampling.new(temperature:0)
    model = GGUF.new(path)
    target = MetalTarget.new(model,65536,MetalGraph::DEFAULT_BATCH,sampling)
    ids = Array.new(37) { |i| i*117+1 }
    target.prefill(ids.first(7))
    saved = target.snapshot
    target.prefill(ids.drop(7))
    expected = target.step(333)
    target.rewind(7,saved)
    ids.drop(7).each { |i| target.prefill([i]) }
    assert_equal expected,target.step(333)
    target.rewind(0,nil)
    target.prefill(ids)
    # SIMD matrix prefill rounds tiles to half, unlike scalar decode.
    # Check the greedy decision and then exact repeatability at fixed width.
    tiled = target.step(333)
    assert_equal expected.unpack1('L'),tiled.unpack1('L')
    target.rewind(0,nil)
    target.prefill(ids)
    assert_equal tiled,target.step(333)
    # Enter the sparse path with more than 512 completed pools, then
    # compare batched and scalar execution over the cutoff.
    target.prefill(Array.new(2046-target.position,123))
    prefix = target.snapshot
    tail = (1..12).to_a
    target.prefill(tail)
    sparse = target.step(88)
    target.rewind(2046,prefix)
    tail.each { |i| target.prefill([i]) }
    assert_equal sparse,target.step(88)
    # Cross the sparse cutoff at a nonzero offset. A single large batch
    # uses several attention windows and the wide matrix kernels.
    prompt = Array.new(MetalGraph::DEFAULT_BATCH) { |i| (i*117)%4096+1 }
    target.rewind(2046,prefix)
    target.prefill(prompt)
    wide = target.step(88)
    target.rewind(2046,prefix)
    prompt.each_slice(32) { |chunk| target.prefill(chunk) }
    assert_equal wide,target.step(88)
  ensure
    target&.close
  end
end

class MetalMTPTest < Minitest::Test
  include Citron

  def test_greedy_mtp_matches_target
    path = ENV['CITRON_METAL_MODEL']
    skip unless path && defined?(MetalDevice)
    require_relative '../lib/citron'
    require_relative '../lib/citron/metal'
    sampling = Sampling.new(temperature:0,reasoning:'off')
    model = GGUF.new(path)
    vocab = Vocab.open(path)
    ids = Vocab.tokens(vocab,sampling.format_prompt('Write a Ruby method that adds two numbers. Respond with the code only.'))
    require_relative '../lib/citron/prompt_cache'
    outputs = [false,true].map do |mtp|
      result = []
      cache = PromptCache.new(model,vocab,65536,metal:true,mtp:mtp,sessions:1,ram_mib:64)
      generate = lambda do |output|
        cache.generate(ids,48,sampling:sampling,reuse:true,seed:1) { |id| output << id }
      end
      generate.call(result)
      if mtp
        # Keep evaluating the draft cache, but force an incorrect proposal
        # at every verification to exercise rollback across pool boundaries.
        cache.instance_variable_get(:@target).define_singleton_method(:propose) do |anchor,params|
          super(anchor,params)
          {0=>1.0}
        end
        rejected = []
        generate.call(rejected)
        assert_equal ids.size-1,cache.cached_tokens
        assert_equal result,rejected
      end
      warn result.map { |id| Vocab.piece(vocab,id) }.join
      result
    ensure
      cache&.close
    end
    refute_empty outputs.first
    assert_equal outputs.first, outputs.last
  ensure
    Vocab.close(vocab) if vocab
  end
end
