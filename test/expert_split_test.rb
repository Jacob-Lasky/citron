require 'minitest/autorun'
require_relative '../lib/citron/metal'

class ExpertSplitTest < Minitest::Test
  Split = Citron::MetalTarget::ExpertSplit

  def setup
    @split = Split.new
  end

  def sample(count,forwards,time,tokens=1)
    forwards.times do
      refute @split.settled
      assert_equal count,@split.count
      @split.observe(tokens,time)
    end
  end

  def test_keeps_earlier_measurements_when_checking_the_other_neighbor
    sample(4,16,10)
    sample(5,16,12)
    sample(4,32,10)
    sample(3,32,20)
    sample(4,64,10)
    sample(5,64,15)
    # Three wins the last window alone, but loses over all 96 samples.
    sample(3,64,9)
    assert @split.settled
    assert_equal 4,@split.count
  end

  def test_a_better_neighbor_exposes_one_more_split
    sample(4,16,10)
    sample(5,16,12)
    sample(4,32,10)
    sample(3,32,11)
    sample(4,64,10)
    sample(5,64,12)
    sample(3,64,8)
    sample(2,64,7)
    sample(1,64,8)
    assert @split.settled
    assert_equal 2,@split.count
  end

  def test_counts_mtp_tokens_but_sizes_windows_in_forwards
    sample(4,16,10)
    sample(5,16,15,2)
    assert_equal 6,@split.count
  end

  def test_all_starting_points_and_peaks
    9.times do |start|
      9.times do |peak|
        split = Split.new(start)
        visits = Hash.new(0)
        1200.times do
          break if split.settled
          visits[split.count] += 1
          split.observe(1,1+(split.count-peak).abs)
        end
        assert split.settled
        assert_equal peak,split.count
        (peak-1..peak+1).each do |n|
          assert_operator visits[n],:>=,64 if n.between?(0,8)
        end
      end
    end
  end
end
