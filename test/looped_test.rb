require 'minitest/autorun'
require_relative '../lib/citron/engine/qwen4/rx7900xtx/qwen4_verifier'

class LoopedTest < Minitest::Test
  # Exercise the production schedule without loading model weights or a GPU.
  class Group < Citron::Engine::Qwen4::RX7900XTX::Qwen4VerifierGraph
    attr_reader :layers, :owner, :start, :pass, :reference, :storage_bytes, :taps

    def initialize(_model, layers, _capacity, start:0, owner:nil, pass:0, taps:, **options)
      @layers, @start, @owner, @pass = layers, start, owner, pass
      @words = start + layers.size*16
      @taps = layers & taps
    end

    def used_bytes = @words*4
  end

  def test_three_pass_schedule_and_state
    model = Struct.new(:metadata).new({'qwen4exp.embedding_length'=>2048, 'qwen4exp.hyper_connection.count'=>4,
                                      'qwen4exp.expert_count'=>256})
    taps = [13,14,20,24,32]
    groups = Group.groups(model,0...40,1024,32,looped:Object.new,taps:taps)
    assert_equal taps, groups.flat_map(&:taps)
    assert_equal (0...12).to_a + (12...28).to_a*3 + (28...40).to_a, groups.flat_map(&:layers)

    anchor = groups.find { |g| g.layers.last == 11 }
    core = groups.select { |g| (12...28).cover?(g.layers.first) }.group_by(&:pass)
    [1,2].each do |pass|
      core.fetch(pass).each_with_index do |g,i|
        assert_same core.fetch(0)[i], g.owner
        assert_equal core.fetch(pass-1)[i].used_bytes, g.start*4
        assert_equal core.fetch(2)[i].used_bytes, g.owner.storage_bytes
        assert_same(g.layers.first == 12 ? anchor : core.fetch(pass-1).last, g.reference)
      end
    end
  end
end
