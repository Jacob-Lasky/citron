require 'minitest/autorun'
require 'digest'
require 'tempfile'
require_relative '../lib/citron/metal'

class CPUDeviceTest < Minitest::Test
  include Citron

  def setup
    skip 'requires the Apple silicon CPU backend' unless defined?(CPUDevice)
  end

  def test_performance_cores
    assert_operator CPUDevice.performance_cores,:>,0
  end

  def test_parallel_rows_and_head
    # 260 rows split unevenly over the workers. Include the single-row
    # projection used by the shared expert, which has no four-row panel.
    rng = Random.new(9)
    x = Array.new(256) { rng.rand(-3..3) }
    rows = Array.new(261) { Array.new(256) { rng.rand(-5..5) } }
    expected = rows.map { |row| x.each_index.sum { |i| x[i] * row[i] } }
    commands = [['mv_f32',260,1,[0,0,256,256,260,1,0,1].pack('L*')],
                ['mv_f32',1,1,[260*256,0,516,256,1,1,0,1].pack('L*')]]
    Tempfile.create('cpu-rows') do |f|
      f.binmode
      f.write(rows.flatten.pack('e*'))
      f.flush
      [1,4,8].each do |threads|
        dev = CPUDevice.open(f.fileno,[0,f.size],517*4,16,threads,commands,1)
        dev.write(0,x.pack('e*'))
        dev.run(0,false)
        assert_equal expected.take(260)+[0],dev.read(256*4,261*4).unpack('e*')
        dev.run(1,true)
        assert_equal expected,dev.read(256*4,261*4).unpack('e*')
        assert_raises(ArgumentError) { dev.run(16,true) }
      ensure
        dev&.close
      end
    end
  end

  def test_worker_barrier
    # Rotate across worker slices at every step. Each projection must see
    # the preceding writes, including when there are more workers than cores.
    rows = Array.new(256) { |i| Array.new(256,0).tap { |r| r[(i+37)%256] = 1 } }.flatten.pack('e*')
    commands = Array.new(8) do |i|
      args = [i*256*256, i%2*256, (i+1)%2*256, 256, 256, 1, 0, 1]
      ['mv_f32',256,1,args.pack('L*')]
    end
    Tempfile.create('cpu-barrier') do |f|
      f.binmode
      f.write(rows*commands.size)
      f.flush
      dev = CPUDevice.open(f.fileno,[0,f.size],512*4,16,16,commands,0)
      values = (0...256).to_a
      dev.write(0,values.pack('e*'))
      16.times do |pos|
        dev.run(pos,true)
        values.rotate!(37*commands.size)
        assert_equal values,dev.read(0,256*4).unpack('e*')
      end
    ensure
      dev&.close
    end
  end

  def test_shared_q8_input
    # Project the same normalized vector twice. Only the first projection
    # can reuse the input packed by the four RMS stream owners.
    rows = 32
    rng = Random.new(3)
    weights = Array.new(rows*256) { [0x2000].pack('S')+rng.bytes(32) }.join
    commands = [['rms',4,1,[0,0,8192,4].pack('L*')]]
    2.times do |i|
      args = [8192+i*weights.size/4,8192,16384+i*rows,8192,rows,1,0,1]
      commands << ['mv_q8_0',rows,1,args.pack('L*')]
    end
    Tempfile.create('cpu-mix') do |f|
      f.binmode
      f.write(([1.0]*8192).pack('e*')+weights*2)
      f.flush
      [1,3,8].each do |threads|
        dev = CPUDevice.open(f.fileno,[0,f.size],(16384+2*rows)*4,2,threads,commands,1)
        2.times do |pos|
          dev.write(0,Array.new(8192) { rng.rand-0.5 }.pack('e*'))
          dev.run(pos,true)
          assert_equal dev.read((16384+rows)*4,rows*4),dev.read(16384*4,rows*4)
        end
      ensure
        dev&.close
      end
    end
  end

  def test_expert_and_token_selection
    cmd = ['route',1,1,[0,256,264,0].pack('L*')]
    Tempfile.create('cpu-top-k') do |f|
      f.write('test')
      f.flush
      dev = CPUDevice.open(f.fileno,[0,4],272*4,1,2,[cmd],0)
      rng = Random.new(19)
      scores = Array.new(256,-5)
      [0,15,16,17,18,31,32,63,64,255].each { |i| scores[i] = 1 }
      scores[255] = 2
      [scores,Array.new(256,0),Array.new(256) { rng.rand(-8..8) }].each do |logits|
        order = logits.each_index.sort_by { |i| [-logits[i],i] }
        dev.write(0,logits.pack('e*'))
        dev.run(0,true)
        assert_equal order.first(8),dev.read(256*4,32).unpack('e*')
        [1,20,64].each do |k|
          dev.write(0,logits.pack('e*'))
          expected = order.first(k).map { |i| [i,logits[i]].pack('Le') }.join
          assert_equal expected,dev.candidates(0,256,k,[],0,1)
        end
      end
      # Include a partial block and a penalty that changes the winner.
      dev.write(0,(Array.new(66,0)+[1]).pack('e*'))
      assert_equal [0,0].pack('Le'),dev.candidates(0,67,1,[66],1,1)
      [Float::NAN,Float::INFINITY,-Float::INFINITY].each do |bad|
        dev.write(0,(Array.new(63,0)+[bad]).pack('e*'))
        assert_raises(RuntimeError) { dev.candidates(0,64,1,[],0,1) }
      end
    ensure
      dev&.close
    end
  end

  def test_pool_scores
    # Small integral inputs give exact products in every reduction order.
    rng = Random.new(71)
    n = 517
    queries = Array.new(4) { Array.new(128) { rng.rand(-3..3) } }
    keys = Array.new(n) { Array.new(128) { rng.rand(2).zero? ? -1 : 1 } }
    expected = keys.map do |key|
      queries.sum { |q| [0,key.each_index.sum { |i| key[i]*q[i] }].max }
    end
    scores = 512+n*64
    cmd = ['pool_scores',n,1,[0,512,scores,n].pack('L*')]
    Tempfile.create('cpu-pool-scores') do |f|
      f.write('test')
      f.flush
      dev = CPUDevice.open(f.fileno,[0,4],(scores+n)*4,n*4,3,[cmd],0)
      dev.write(0,queries.flatten.pack('e*'))
      dev.write(512*4,keys.flatten.map { |v| v>0 ? 0x3c00 : 0xbc00 }.pack('S*'))
      dev.run(n*4-1,true)
      assert_equal expected,dev.read(scores*4,n*4).unpack('e*')
    ensure
      dev&.close
    end
  end

  def test_pool_selection
    # More than 512 complete pools and one incomplete pool. The highest
    # scores come last, and ties at the cutoff should favor earlier pools.
    pools = 520
    cmd = ['select_pools',1,1,[0,pools,pools].pack('L*')]
    Tempfile.create('cpu-pools') do |f|
      f.write('test')
      f.flush
      dev = CPUDevice.open(f.fileno,[0,4],(pools+513)*4,pools*4+1,4,[cmd],0)
      dev.write(0,([0]*510+[1]*10).pack('e*'))
      dev.run(pools*4,true)
      assert_equal (510...520).to_a+(0...502).to_a+[520],dev.read(pools*4,513*4).unpack('L*')
    ensure
      dev&.close
    end
  end

  def test_pool_selection_matches_reference
    # Long contexts with many ties at the cutoff: higher scores in pool
    # order, then the earliest ties.
    rng = Random.new(5)
    [[600,4],[4095,4],[4096,3],[4097,8],[16384,1],[16384,8],[65536,2]].each do |pools,threads|
      [->(_) { rng.rand(0..40)*0.25 }, ->(_) { rng.rand*8 }, ->(i) { i%3==0 ? 0.0 : rng.rand(0..3).to_f },
       ->(_) { 1.0 }, ->(i) { i%31==0 ? 2.0 : 1.0+i%23*2.0**-23 }].each do |gen|
        scores = Array.new(pools) { |i| gen.(i) }.pack('e*').unpack('e*')
        cutoff = scores.sort.reverse[511]
        above = scores.each_index.select { |i| scores[i]>cutoff }
        ties = scores.each_index.select { |i| scores[i]==cutoff }.first(512-above.size)
        cmd = ['select_pools',1,1,[0,pools,pools].pack('L*')]
        Tempfile.create('cpu-pools') do |f|
          f.write('test')
          f.flush
          dev = CPUDevice.open(f.fileno,[0,4],(pools+513)*4,pools*4,threads,[cmd],0)
          dev.write(0,scores.pack('e*'))
          dev.run(pools*4-1,true)
          assert_equal above+ties+[pools],dev.read(pools*4,513*4).unpack('L*')
        ensure
          dev&.close
        end
      end
    end
  end

  def test_grouped_attention
    # Compare the original pair traversal and the blocked one, including
    # partial pools, a sparse selection, and uneven worker assignments.
    cap = 2100
    q,selected,kv = 0,4096,8192
    logits = kv+cap*272
    out = logits+16*2056
    commands = [['qk',514,1,[q,selected,kv,logits].pack('L*')],
                ['softmax',16,1,[logits].pack('L*')],
                ['attend',512,1,[logits,selected,kv,out,32].pack('L*')]]
    random = Random.new(7)
    # Half scale and 32 signed bytes per block.
    bytes = Array.new(cap*32) { [random.rand(0x1900..0x2300)].pack('S')+random.bytes(32) }.join
    Tempfile.create('cpu-attention') do |f|
      f.write('test')
      f.flush
      [1,5,8].each do |threads|
        dev = CPUDevice.open(f.fileno,[0,4],(out+4096)*4,cap,threads,commands,0)
        dev.write(q*4,Array.new(4096) { random.rand*2-1 }.pack('e*'))
        dev.write(kv*4,bytes)
        [63,64,65,130,2048,2099].each do |n|
          pools = (0...n/4).to_a.shuffle(random:random).take(512)
          dev.write(selected*4,(pools+[n/4]).pack('L*'))
          pair,group,sdot = [:pair,:group,:sdot].map do |mode|
            dev.attention_mode = mode
            dev.write(logits*4,"\0"*((out+4096-logits)*4))
            dev.run(n-1,true)
            dev.read(out*4,4096*4)
          end
          assert pair==group,"attention differs at #{n} positions on #{threads} workers"
          diff = group.unpack('e*').zip(sdot.unpack('e*')).map { |a,b| (a-b).abs }.max
          assert_operator diff,:<,0.002
          assert_equal group,sdot if n<64
        end
        # With power-of-two scales, integer queries and keys, the two
        # traversals should agree exactly. Include a zero query block.
        query = Array.new(128) { [127]+Array.new(31) { random.rand(-127..127) } }
        query[0].fill(0)
        dev.write(q*4,query.flatten.map { |x| x/128.0 }.pack('e*'))
        dev.write(kv*4,Array.new(130*32) { [0x2000].pack('S')+random.bytes(32) }.join)
        dev.write(selected*4,(0..32).to_a.pack('L*'))
        group,sdot = [:group,:sdot].map do |mode|
          dev.attention_mode = mode
          dev.run(129,true)
          dev.read(out*4,4096*4)
        end
        assert group==sdot
      ensure
        dev&.close
      end
    end
  end

  def test_cpu_mtp
    path = ENV['CITRON_METAL_MODEL']
    skip 'set CITRON_METAL_MODEL to the first UD-IQ1_S shard' unless path
    require_relative '../lib/citron'
    vocab = Vocab.open(path)
    sampling = Sampling.new(temperature:0,reasoning:'off')
    target = MetalTarget.new(GGUF.new(path),76,1,sampling,cpu_threads:8,mtp:true)
    dev = target.instance_variable_get(:@device)
    assert_equal 0,dev.metal_experts
    assert_raises(ArgumentError) { dev.verify(75) }
    # Cross the 64-position attention threshold and several pool boundaries.
    prompt = Vocab.tokens(vocab,sampling.format_prompt('Write a Ruby function that computes the first 100 prime numbers.'))
    prompt = ([123]*62+prompt).last(62)
    target.prefill(prompt[0...-1])
    anchor = target.step(prompt.last).unpack1('L')
    initial = target.snapshot
    fingerprint = lambda do
      ranges,history = target.snapshot
      [Digest::SHA256.digest(ranges.first),history,target.tokens.dup]
    end
    proposal = nil
    # Capture draft and both verifier rows before acceptance or rollback.
    logits = target.instance_variable_get(:@graph).logits*4
    rows = []
    dev.define_singleton_method(:verify) do |position|
      super(position).tap { rows << Digest::SHA256.digest(read(logits,2*MetalGraph::VOCAB*4)) }
    end
    target.define_singleton_method(:propose) do |id,params|
      actual = super(id,params)
      rows << Digest::SHA256.digest(dev.read(logits,MetalGraph::VOCAB*4))
      proposal ? {proposal.call(position)=>1.0} : actual
    end
    [:group,:sdot].each do |mode|
      dev.attention_mode = mode
      # Compare MTP against single-row decode with the same attention
      # arithmetic. Keep Metal attention active at split zero to compare
      # hybrid projections against NEON without changing attention rounding.
      hybrid_rows = {}
      [nil,0,4,8].each do |count|
        if count
          break unless dev.enable_metal_experts(8,MetalGraph.expert_source)
          dev.metal_experts = count
        end
        target.rewind(prompt.size,initial)
        expected = [anchor]
        13.times { expected << target.step(expected.last).unpack1('L') }
        expected_state = fingerprint.call
        following = target.step(expected.last)
        [:accept,:reject,:natural].each do |trial|
          target.rewind(prompt.size,initial)
          proposal = case trial
                     when :accept then ->(pos) { expected[pos-prompt.size+1] }
                     when :reject then ->(pos) { (expected[pos-prompt.size+1]+1)%MetalGraph::VOCAB }
                     end
          rows.clear
          result = []
          target.decode(vocab,anchor,expected.size,sampling,Random.new(7),7) { |id| result << id }
          assert_equal expected,result
          assert_equal expected_state,fingerprint.call
          assert_equal following,target.step(result.last)
          hybrid_rows[trial] = rows.dup if count==0
          assert_equal hybrid_rows.fetch(trial),rows if count && count>0
          assert_equal count || 0,dev.metal_experts
        end
        dev.enable_metal_experts(0,nil) if count
      end
    end
  ensure
    target&.close
    Vocab.close(vocab) if vocab
  end

  def test_checkpoint_and_rewind
    path = ENV['CITRON_METAL_MODEL']
    skip 'set CITRON_METAL_MODEL to the first UD-IQ1_S shard' unless path
    target = MetalTarget.new(GGUF.new(path),128,1,Sampling.new(temperature:0),cpu_threads:8)
    target.prefill([123,234,345])
    saved = target.snapshot
    device = target.instance_variable_get(:@device)
    device.ffn_schedule = 'serial'
    # Metal prefills and the CPU decodes with different arithmetic, so the
    # reference takes the same single-token steps as the replays.
    target.step(456)
    target.step(567)
    expected = target.step(678)
    # Check every logit so an incorrect row split cannot hide behind
    # an unchanged top candidate.
    logits = target.instance_variable_get(:@graph).logits*4
    fingerprint = -> { Digest::SHA256.hexdigest(device.read(logits,MetalGraph::VOCAB*4)) }
    expected_logits = fingerprint.call
    %w[serial static dynamic rejoin].each do |schedule|
      target.rewind(3,saved)
      device.ffn_schedule = schedule
      target.step(456)
      target.step(567)
      assert_equal expected,target.step(678),schedule
      assert_equal expected_logits,fingerprint.call,schedule
      assert_operator device.ffn_ns,:>,0
    end
    # Replays must leave the recurrent state, KV cache and predictions intact.
    following = target.step(789)
    target.rewind(3,saved)
    device.trace_reset
    target.step(456)
    target.step(567)
    device.trace_reset
    assert_equal expected,target.step(678)
    assert_equal 1_793_867_776,device.trace_data.sum(&:last)
    %i[empty pack scan stream flat_dense flat_iq hot_iq tiled_iq].each { |probe| device.probe(probe) }
    assert_equal following,target.step(789)
  ensure
    target&.close
  end
end
