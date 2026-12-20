require 'minitest/autorun'
require_relative '../lib/citron/engine/qwen4/rx7900xtx/prompt_cache'

# Sessions, parking and the spill file are tested with the citron gem; this
# covers what the Qwen4 cache adds to them.
class PromptCancelTest < Minitest::Test
  Q = Citron::Engine::Qwen4::RX7900XTX

  class Target
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def state_bytes = 16
    def kv_bytes(n) = n*8
    def snapshot = [[[position,@tokens.sum].pack('Q2')],@tokens.last]

    def prefill(ids)
      pos = position
      @rows[pos,ids.size] = ids
      @tokens.concat(ids)
      yield pos,ids.size
    end

    def rewind(n,saved)
      @tokens.slice!(n..)
      raise 'wrong KV' unless @tokens == @rows.first(n)
      raise 'wrong checkpoint' unless n.zero? || saved == snapshot
    end
  end

  def test_cancelled_prefill_discards_incomplete_draft_window
    target = Target.new
    c = Q::PromptCache.new(nil,nil,1 << 20,storage: :file)
    c.instance_variable_set(:@target,target)
    c.define_singleton_method(:bind) { |*| } # Keep the stub target instead of building graphs.
    draft = Struct.new(:position).new(0)
    def draft.state_bytes = 0
    def draft.flush_injection; end
    def draft.rewind(state) = self.position = state
    def draft.inject(*); end
    c.instance_variable_set(:@drafter,draft)
    timings = Object.new
    def timings.start_prompt(*) = nil
    def timings.advance_prompt(*) = raise(Citron::Cancelled)
    assert_raises(Citron::Cancelled) do
      c.generate([1,2,3],0,sampling:Q::Sampling.new,seed:1,reuse:true,timings:timings)
    end
    assert_same target,c.instance_variable_get(:@target)
    assert_equal 0,target.position
    assert_nil draft.position
  ensure
    c&.close
  end
end
